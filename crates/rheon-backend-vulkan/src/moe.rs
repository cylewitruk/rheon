//! Fused, per-pick products of leased affine records. All shader offsets are checked before recording.

use std::{iter, sync::Arc};

use half::bf16;
use rheon_core::{
    DType, Dense, DenseLayout, Error, PickId, RecordArithmetic, Records, Result, TensorDesc,
    WeightArithmetic,
    backend::{Batch as _, DeviceBuffer as _},
    records::COPY_BLOCK,
};
use rheon_layers::{
    ffn::{PickWeight, SwigluParams, SwigluRounding},
    moe::{ExpertRows, MoeBlock, MoeExperts, Swiglu, check_experts, swiglu_record},
};
use rheon_quant_mlx::{
    Affine, AffineLayout,
    fused::{
        self,
        task::{self, Matrices, word},
    },
};
use rheon_queue::access::Use;

use crate::{
    Backend, Batch, Buffer, VulkanError,
    device::{Limits, PUSH_BYTES},
    dispatch::Command,
    dispatch::owns,
    i915::Hint,
    memory::Allocation,
    resident,
};

/// Maximum picks in one grouped shader invocation along the row axis.
pub const TILE_PICKS: usize = 8;

/// A dispatch sequence with one validated push block for its four stages.
pub struct Tile {
    /// Use grouped row preparation and both grouped products together.
    pub grouped: bool,
    pub constants: [u8; PUSH_BYTES as usize],
    pub groups: [[u32; 3]; 4],
}

/// Each physical address is backed by a slot held through completion, including indirect reads.
pub struct Call {
    pub hint: Option<Arc<Hint>>,
    pub tiles: Vec<Tile>,
    pub memory: Vec<(Arc<Allocation>, Use)>,
}

/// Logical widths and the maximum number of rows or picks in any one dispatch.
struct Shape {
    hidden: u32,
    inter: u32,
    capacity: usize,
    pre: usize,
    products: usize,
    activated: usize,
}

impl Shape {
    /// Size the shared workspace for the largest window.
    fn scratch(&self, windows: &[Window]) -> usize {
        // A compute barrier before each dispatch allows all windows to use the same scratch.
        windows
            .iter()
            .map(|w| w.rows() * self.pre + w.tasks.len() * (self.products + self.activated))
            .max()
            .unwrap_or(0)
    }

    /// Both projections read the same number of 32-bit weight words, with transposed dimensions.
    fn can_group(&self, limits: &Limits) -> bool {
        self.hidden.max(self.inter) / 8 <= limits.groups[0]
            && self.hidden.checked_mul(self.inter / 8).is_some()
    }

    /// Bound both dispatch axes and all intermediate shader indices. Terms occupy nine words per eight values.
    fn new(params: &SwigluParams, limits: &Limits) -> Result<Self> {
        let (h, i) = (params.hidden, params.intermediate);
        if h == 0 || i == 0 || !h.is_multiple_of(fused::BLOCK) || !i.is_multiple_of(fused::BLOCK) {
            return Err(Error::capability(VulkanError::Tiles));
        }
        let (hidden, inter) = (word(h)?, word(i)?);
        if hidden.max(inter) / 32 > limits.groups[0] || limits.groups[2] < 2 {
            return Err(Error::capability(VulkanError::Width));
        }
        let terms = |width: usize| width / fused::BLOCK * fused::LANES * fused::TERMS * 4;
        let (pre, products, activated) = (terms(h), i * 8, terms(i));
        // Large scratch slots are padded to the copy alignment by the pool.
        let usable = limits.buffer / COPY_BLOCK * COPY_BLOCK;
        let capacity = (limits.groups[1] as usize)
            .min(usable.min(u32::MAX as usize) / (pre + products + activated));
        if capacity == 0 {
            return Err(Error::capability(VulkanError::TileSpace));
        }
        Ok(Self {
            hidden,
            inter,
            capacity,
            pre,
            products,
            activated,
        })
    }
}

/// A contiguous window of input rows and the picks referring to it, in output order.
#[derive(Default)]
struct Window {
    first: usize,
    last: usize,
    tasks: Vec<[u32; task::WORDS]>,
    /// Window-local first pick and count for each tile within a single lease.
    spans: Vec<[u32; 2]>,
}

impl Window {
    /// Keep a sparse route within the scratch budget, even for distant input rows.
    fn fits(&self, row: usize, capacity: usize) -> bool {
        self.tasks.is_empty()
            || (self.tasks.len() < capacity && self.last.max(row) - self.first.min(row) < capacity)
    }

    /// Input row numbers remain global until the window closes.
    fn push(&mut self, row: usize, task: [u32; task::WORDS]) {
        self.first = if self.tasks.is_empty() {
            row
        } else {
            self.first.min(row)
        };
        self.last = self.last.max(row);
        self.tasks.push(task);
    }

    fn rows(&self) -> usize {
        self.last - self.first + 1
    }

    /// Extend the last span only within the same expert and window.
    fn group_pick(&mut self, starts_expert: bool) -> Result<()> {
        if !starts_expert
            && let Some([_, count]) = self.spans.last_mut()
            && (*count as usize) < TILE_PICKS
        {
            *count += 1;
        } else {
            self.spans.push([word(self.tasks.len())?, 1]);
        }
        Ok(())
    }

    /// Discard spare spans if padding the tiles would exceed the chosen cost.
    fn select(&mut self, minimum: Option<usize>) -> bool {
        if let Some(minimum) = minimum
            && !self.spans.is_empty()
            && self.tasks.len() >= self.spans.len().saturating_mul(minimum)
        {
            return true;
        }
        self.spans.clear();
        false
    }

    /// Upload rebased input indices and optional spans. Output indices remain global.
    fn table(self, backend: &Backend) -> Result<Arc<Allocation>> {
        let first = word(self.first)?;
        // At most two extra words per pick. Shape bounds the much larger scratch per pick.
        let bytes = (self.tasks.len() * task::WORDS + self.spans.len() * 2) * 4;
        let table = backend.pool.allocate(&backend.device, bytes, false)?;
        table.write_with(0, bytes, |dest| {
            let tasks = self.tasks.into_iter().flat_map(|mut task| {
                task[task::WORDS - 3] -= first;
                task
            });
            let words = tasks.chain(self.spans.into_iter().flatten());
            for (chunk, value) in dest.as_chunks_mut::<4>().0.iter_mut().zip(words) {
                chunk.copy_from_slice(&value.to_le_bytes());
            }
            Ok(())
        })?;
        Ok(table)
    }
}

impl Backend {
    /// Plan every tile before transferring the leases to the batch.
    fn call(
        &self,
        params: &SwigluParams,
        records: &impl Records<AffineLayout>,
        experts: &[ExpertRows<Self>],
        x: &Buffer,
        out: &Buffer,
    ) -> Result<Call> {
        let shape = Shape::new(params, &self.device.limits)?;
        let minimum = self
            .min_picks_per_tile
            .filter(|_| shape.can_group(&self.device.limits));
        let silu = self.hint.as_ref().map_or(&self.silu, |hint| &hint.table);
        let mut memory = vec![
            (Arc::clone(&x.0), Use::Read),
            (Arc::clone(silu), Use::Read),
            (Arc::clone(&out.0), Use::Write),
        ];
        let mut windows = Vec::new();
        let mut window = Window::default();
        let mut written = 0;
        for expert in experts.iter().filter(|e| !e.picks.is_empty()) {
            let buffer = &expert.lease.buffer().0;
            let record = swiglu_record(params, records.of(expert.lease.key())?)?;
            let matrices = Matrices::new(record, buffer.len)?;
            memory.push((Arc::clone(buffer), Use::Read));

            let weights = expert.weights.iter().copied().chain(iter::repeat(1.0));
            for (at, (&PickId { row, .. }, weight)) in expert.picks.iter().zip(weights).enumerate()
            {
                if !window.fits(row, shape.capacity) {
                    windows.push(window);
                    window = Window::default();
                }
                if minimum.is_some() {
                    window.group_pick(at == 0)?;
                }
                let factor = match params.arithmetic.weight {
                    PickWeight::Activation => weight,
                    PickWeight::Output => 1.0,
                };
                window.push(
                    row,
                    matrices.pick(buffer.address(), word(row)?, factor, word(written)?),
                );
                written += 1;
            }
        }
        windows.push(window);

        let work = self
            .pool
            .allocate(&self.device, shape.scratch(&windows), false)?;
        let limit = params.clamp.map_or(0.0, |v| bf16::from_f32(v).to_f32());
        let mut tiles = Vec::with_capacity(windows.len());
        for mut window in windows {
            let input = x.0.address() + (window.first * params.hidden * 2) as u64;
            let rows = word(window.rows())?;
            let picks = word(window.tasks.len())?;
            let products = work.address() + (window.rows() * shape.pre) as u64;
            let act = products + (window.tasks.len() * shape.products) as u64;
            let grouped = window.select(minimum);
            let (stripe, spans) = if grouped {
                (8, word(window.spans.len())?)
            } else {
                (32, picks)
            };
            let table = window.table(self)?;
            let addresses = [
                table.address(),
                input,
                silu.address(),
                work.address(),
                products,
                act,
                out.0.address(),
            ];
            let mut constants = [0; PUSH_BYTES as usize];
            let (pointers, words) = constants.split_at_mut(7 * 8);
            pointers.copy_from_slice(addresses.map(u64::to_le_bytes).as_flattened());
            let fields = [
                shape.hidden,
                shape.inter,
                u32::from(params.clamp.is_some()),
                limit.to_bits(),
                u32::from(params.arithmetic.rounding == SwigluRounding::Twice),
                picks,
            ];
            words.copy_from_slice(fields.map(u32::to_le_bytes).as_flattened());
            let groups = [
                [shape.hidden / 256, rows, 1],
                [shape.inter / stripe, spans, 2],
                [shape.inter / 256, picks, 1],
                [shape.hidden / stripe, spans, 1],
            ];
            tiles.push(Tile {
                grouped,
                constants,
                groups,
            });
            memory.push((table, Use::Read));
        }
        memory.push((work, Use::Write));
        Ok(Call {
            hint: self.hint.clone(),
            tiles,
            memory,
        })
    }
}

impl MoeExperts<Swiglu, Affine> for Backend {
    fn moe_experts(
        &self,
        batch: &mut Batch,
        params: &SwigluParams,
        records: &impl Records<AffineLayout>,
        arithmetic: &RecordArithmetic,
        x: &Buffer,
        experts: Vec<ExpertRows<Self>>,
        out: &mut Buffer,
    ) -> Result<()> {
        let tiled = params.dtype == DType::BF16
            && params.hidden.is_multiple_of(fused::BLOCK)
            && params.intermediate.is_multiple_of(fused::BLOCK)
            && (0..3).all(|at| arithmetic.at(at) == WeightArithmetic::Fused)
            && records.layouts().iter().all(|r| {
                r.matrices()
                    .iter()
                    .all(|m| task::packing(&m.layout).is_ok())
            });
        if !tiled {
            return resident::general(self, batch, params, records, arithmetic, x, experts, out);
        }
        owns(self, &x.0)?;
        owns(self, &out.0)?;
        for expert in &experts {
            owns(self, &expert.lease.buffer().0)?;
        }
        let rows = TensorDesc::count_rows(params.dtype, params.hidden, x.byte_len())?;
        for layout in records.layouts() {
            swiglu_record(params, layout)?;
        }
        let picks = check_experts(records, rows, &experts)?;
        params.rows(picks).check_bytes(out.byte_len())?;
        word(out.byte_len() / 2)?;
        let call = (picks != 0)
            .then(|| self.call(params, records, &experts, x, out))
            .transpose()?;
        for expert in experts {
            batch.wait(expert.lease.loaded());
            batch.retain(expert.lease);
        }
        if let Some(call) = call {
            batch.launch(Command::Experts(call));
        }
        Ok(())
    }
}

impl MoeExperts<Swiglu, Dense> for Backend {
    fn moe_experts(
        &self,
        batch: &mut Batch,
        params: &SwigluParams,
        records: &impl Records<DenseLayout>,
        arithmetic: &RecordArithmetic,
        x: &Buffer,
        experts: Vec<ExpertRows<Self>>,
        out: &mut Buffer,
    ) -> Result<()> {
        resident::general(self, batch, params, records, arithmetic, x, experts, out)
    }
}

impl MoeBlock<Swiglu, Dense> for Backend {}
impl MoeBlock<Swiglu, Affine> for Backend {}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use half::bf16;
    use rheon_core::{
        Backend as _, BufferWriter as _, DType, ExpertKey, PickId, Slot, prepare::Prepare as _,
    };
    use rheon_layers::{
        ffn::{SwigluArithmetic, SwigluParams},
        moe::ExpertRows,
    };
    use rheon_quant_mlx::{fused::task, testing::experts::record};
    use rheon_settings::Layers;
    use rheon_testing::{device, values};

    use super::{Backend, Command, Limits, Shape, Window};
    use crate::device::Device;

    /// Narrower stripes and scalar weight indices can rule out grouping without ruling out the request.
    #[test]
    fn grouped_limits_do_not_restrict_the_vector_path() {
        let mut limits = Limits {
            buffer: 1 << 30,
            groups: [16, 8, 2],
            allocations: 1,
        };
        let mut params = SwigluParams {
            dtype: DType::BF16,
            hidden: 512,
            intermediate: 256,
            clamp: None,
            stacked: false,
            arithmetic: SwigluArithmetic::DEFAULT,
        };
        let shape = Shape::new(&params, &limits).unwrap();
        assert!(!shape.can_group(&limits));
        limits.groups[0] = 64;
        assert!(shape.can_group(&limits));

        limits.groups[0] = u32::MAX;
        params.hidden = 1 << 18;
        params.intermediate = 1 << 17;
        let shape = Shape::new(&params, &limits).unwrap();
        assert!(!shape.can_group(&limits));
    }

    /// A full span, a tail and a new expert occupy three tiles even when the last two would fit together.
    #[test]
    fn occupancy_counts_padding_and_boundaries() {
        for minimum in [4, 5] {
            let mut window = Window::default();
            for index in 0..12 {
                window.group_pick(index == 0 || index == 9).unwrap();
                window.push(index, [0; task::WORDS]);
            }
            assert_eq!(window.spans, [[0, 8], [8, 1], [9, 3]]);
            assert_eq!(window.select(Some(minimum)), minimum == 4);
            assert_eq!(window.spans.is_empty(), minimum == 5);
        }
    }

    /// Compare the FP32 gate and up before BF16 rounding, plus all output rows. The middle
    /// pick forces a sparse window between two dense windows sharing the same scratch.
    #[test]
    #[ignore = "needs a Vulkan device"]
    fn switching_paths_preserves_products() {
        let mut device = Device::new(0).unwrap();
        Arc::get_mut(&mut device).unwrap().limits.groups[1] = 8;
        let backend = Backend::with_device(device).unwrap();
        let params = SwigluParams {
            dtype: DType::BF16,
            hidden: 4096,
            intermediate: 2048,
            clamp: None,
            stacked: false,
            arithmetic: SwigluArithmetic::DEFAULT,
        };
        let shape = Shape::new(&params, &backend.device.limits).unwrap();
        let (layout, data) = record(
            &params,
            0,
            [(32, true, 1), (64, false, 300), (128, true, 300)],
        );
        let mut slot = Slot::new(&backend, 0, &device::byte_desc(data.len())).unwrap();
        let key = ExpertKey {
            layer: 0,
            expert: 0,
        };
        let fill = Slot::assign(&mut slot, key, &backend).unwrap();
        fill.writer().write(0, &data).unwrap();
        fill.finish(Ok(()));
        let picks = (8..16)
            .chain([0])
            .chain(16..24)
            .enumerate()
            .map(|(position, row)| PickId { row, position })
            .collect();
        let experts = [ExpertRows {
            lease: Slot::lease(&slot).unwrap(),
            picks,
            weights: vec![],
        }];
        let mut values = values::pattern(24 * params.hidden, 17);
        // Use distinct rows in the two dense windows. Include both signs of zero, the
        // smallest BF16 subnormal, and isolated large or exceptional inputs.
        for (row, value) in [0.0, -0.0, bf16::from_bits(1).to_f32()]
            .into_iter()
            .enumerate()
        {
            values[(16 + row) * params.hidden..(17 + row) * params.hidden].fill(value);
        }
        for (row, value) in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 1.0e30]
            .into_iter()
            .enumerate()
        {
            values[(19 + row) * params.hidden + row] = value;
        }
        let x = device::upload(&backend, DType::BF16, &values);
        let run = |backend: &Backend, grouped| {
            let out = backend.alloc(&params.rows(17)).unwrap();
            let call = backend.call(&params, &layout, &experts, &x, &out).unwrap();
            let flags = call.tiles.iter().map(|t| t.grouped).collect::<Vec<_>>();
            assert_eq!(flags, [grouped, false, grouped]);
            let scratch = Arc::clone(&call.memory.last().unwrap().0);
            // The pool may hand back the preceding run's allocation.
            scratch
                .write_with(0, scratch.len, |bytes| {
                    bytes.fill(0xa5);
                    Ok(())
                })
                .unwrap();
            device::run(backend, |batch| {
                batch.launch(Command::Experts(call));
                Ok(())
            })
            .unwrap();
            let start = 8 * shape.pre;
            let products = scratch
                .read_with(|s| s[start..start + 8 * shape.products].to_vec())
                .unwrap();
            (products, out.to_bytes().unwrap())
        };
        let (plain, output) = run(&backend, false);
        let mut settings = Layers::new()
            .change("vulkan.min_picks_per_tile=8")
            .unwrap()
            .settings()
            .unwrap();
        let tuning = Backend::settings(&mut settings, true).unwrap();
        let (backend, ()) = backend.prepare(&tuning).unwrap();
        let (grouped, result) = run(&backend, true);

        // Preserve signed zeros, and compare NaNs by position regardless of payload.
        for (dtype, expected, actual) in
            [(DType::F32, plain, grouped), (DType::BF16, output, result)]
        {
            let expected = values::floats(dtype, &expected);
            let actual = values::floats(dtype, &actual);
            assert_eq!(expected.len(), actual.len());
            for (i, (a, b)) in expected.into_iter().zip(actual).enumerate() {
                assert!(
                    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()),
                    "{dtype:?} at {i}: {a} vs {b}"
                );
            }
        }
    }
}
