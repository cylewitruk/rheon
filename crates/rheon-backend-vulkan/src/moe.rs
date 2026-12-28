//! Fused, per-pick products of leased affine records. All shader offsets are checked before recording.

use std::{iter, ops::Range, sync::Arc};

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
    Backend, Batch, Buffer, TilePicks, VulkanError,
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
    /// Capture addresses for the activation dispatch.
    pub saved: Option<[u64; 2]>,
    /// Whether the down projection has a destination.
    pub down: bool,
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
    fn scratch(&self, windows: &[Window], down: bool) -> usize {
        let per_pick = self.products + if down { self.activated } else { 0 };
        // A compute barrier before each dispatch allows all windows to use the same scratch.
        windows
            .iter()
            .map(|w| w.rows() * self.pre + w.tasks.len() * per_pick)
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
    #[expect(
        clippy::too_many_lines,
        reason = "checked tile layout and its push block"
    )]
    fn call(
        &self,
        params: &SwigluParams,
        records: &impl Records<AffineLayout>,
        experts: &[ExpertRows<Self>],
        x: &Buffer,
        out: Option<&Buffer>,
        saved: Option<[&Buffer; 2]>,
    ) -> Result<Call> {
        let shape = Shape::new(params, &self.device.limits)?;
        let minimum = self
            .min_picks_per_tile
            .map(TilePicks::get)
            .filter(|_| shape.can_group(&self.device.limits));
        let silu = self.hint.as_ref().map_or(&self.silu, |hint| &hint.table);
        let mut memory = vec![(Arc::clone(&x.0), Use::Read), (Arc::clone(silu), Use::Read)];
        if let Some(out) = out {
            memory.push((Arc::clone(&out.0), Use::Write));
        }
        if let Some(saved) = saved {
            memory.extend(saved.map(|buffer| (Arc::clone(&buffer.0), Use::Write)));
        }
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

        let work =
            self.pool
                .allocate(&self.device, shape.scratch(&windows, out.is_some()), false)?;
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
                out.map_or(0, |buffer| buffer.0.address()),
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
            saved: saved.map(|buffers| buffers.map(|b| b.0.address())),
            down: out.is_some(),
            hint: self.hint.clone(),
            tiles,
            memory,
        })
    }
}

/// Whether the affine expert uses the tiled products.
fn tiled(
    p: &SwigluParams,
    records: &impl Records<AffineLayout>,
    arithmetic: &RecordArithmetic,
) -> bool {
    p.dtype == DType::BF16
        && p.hidden.is_multiple_of(fused::BLOCK)
        && p.intermediate.is_multiple_of(fused::BLOCK)
        && (0..3).all(|at| arithmetic.at(at) == WeightArithmetic::Fused)
        && records.layouts().iter().all(|r| {
            r.matrices()
                .iter()
                .all(|m| task::packing(&m.layout).is_ok())
        })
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
        if !tiled(params, records, arithmetic) {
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
            .then(|| self.call(params, records, &experts, x, Some(out), None))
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

/// Transposes a checked record using the native matrix reader.
fn transpose<L: crate::matrix::Stored>(
    backend: &Backend,
    batch: &mut Batch,
    types: (DType, WeightArithmetic),
    (record, lease): (&rheon_core::RecordMatrix<L>, &rheon_core::Lease<Backend>),
    rows: Range<usize>,
    dy: &Buffer,
    rheon_layers::base::Contribution { out, add }: rheon_layers::base::Contribution<'_, Backend>,
) -> Result<()> {
    use crate::dispatch::{Kernel, activation, indirect, read, table, write};
    rheon_gpu_backward::moe::check_transpose_rows(
        [record.rows, record.cols],
        [dy.byte_len(), out.byte_len()],
        &rows,
    )?;
    activation(types.0)?;
    owns(backend, &lease.buffer().0)?;
    let descriptor = crate::matrix::record(lease.buffer(), record)?;
    if descriptor[3] >= 3 {
        return Err(Error::capability(VulkanError::Arithmetic));
    }
    if descriptor[4] != 0
        && types.1 == WeightArithmetic::Rounded
        && (descriptor[3] != 1 || types.0 != DType::BF16)
    {
        return Err(Error::capability(VulkanError::Operand(
            "rounded affine needs BF16",
        )));
    }
    let weights = table(backend, &descriptor)?;
    let cols = word(record.cols)?;
    indirect(
        backend,
        batch,
        Kernel::Matrix,
        rows.len() * record.cols,
        0,
        &[write(out), read(dy), read(&weights)],
        &[
            0,
            word(record.rows)?,
            cols,
            1,
            1,
            crate::matrix::arithmetic_code(types.1),
            0,
            u32::from(add),
            word(rows.start)?,
        ],
        &[read(lease.buffer())],
    )
}

macro_rules! expert_backward {
    ($format:ty, $replay:path) => {
        impl rheon_gpu_backward::moe::ExpertBackProducts<$format> for Backend {
            fn replay_experts(
                &self,
                batch: &mut Batch,
                p: &SwigluParams,
                records: &impl Records<<$format as rheon_core::QuantFormat>::Layout>,
                arithmetic: &RecordArithmetic,
                experts: &[ExpertRows<Self>],
                replay: rheon_gpu_backward::moe::ExpertReplay<'_, Self>,
            ) -> Result<()> {
                $replay(self, batch, p, records, arithmetic, experts, replay)
            }

            fn transpose_record(
                &self,
                batch: &mut Batch,
                types: (DType, WeightArithmetic),
                leased: (
                    &rheon_core::RecordMatrix<<$format as rheon_core::QuantFormat>::Layout>,
                    &rheon_core::Lease<Self>,
                ),
                rows: Range<usize>,
                dy: &Buffer,
                dx: rheon_layers::base::Contribution<'_, Self>,
            ) -> Result<()> {
                transpose(self, batch, types, leased, rows, dy, dx)
            }
        }

        impl rheon_layers::moe::MoeExpertsBack<Swiglu, $format> for Backend {
            fn moe_experts_back(
                &self,
                batch: &mut Batch,
                p: &SwigluParams,
                records: &impl Records<<$format as rheon_core::QuantFormat>::Layout>,
                arithmetic: &RecordArithmetic,
                experts: Vec<ExpertRows<Self>>,
                gradient: rheon_layers::moe::ExpertBackward<'_, Self>,
            ) -> Result<()> {
                rheon_gpu_backward::moe::experts_back::<Self, $format>(
                    self, batch, p, records, arithmetic, experts, gradient,
                )
            }
        }
    };
}

impl<Q: rheon_core::QuantFormat<Layout: crate::matrix::Stored>>
    rheon_layers::moe::terms::LeasedMatrices<Q> for Backend
where
    Self: rheon_layers::base::LinearBack<Q, Matrix = crate::base::Matrix>,
{
    fn leased_matrix(
        &self,
        matrix: &rheon_core::RecordMatrix<Q::Layout>,
        lease: &rheon_core::Lease<Self>,
    ) -> Result<crate::base::Matrix> {
        owns(self, &lease.buffer().0)?;
        crate::matrix::record_matrix(lease.buffer(), matrix)
    }
}

impl rheon_layers::moe::terms::PickedSwiglu for Backend {
    fn picked_swiglu(
        &self,
        batch: &mut Batch,
        p: &SwigluParams,
        gate_up: [&Buffer; 2],
        weights: &[f32],
        out: &mut Buffer,
    ) -> Result<()> {
        let weights = rheon_layers::base::load::f32s(self, weights)?;
        crate::base::swiglu(self, batch, p, gate_up, Some(&weights), out)
    }

    fn expert_output_weight(
        &self,
        batch: &mut Batch,
        p: &SwigluParams,
        out: &Buffer,
        dy: &Buffer,
        dw: &mut Buffer,
    ) -> Result<()> {
        rheon_gpu_backward::moe::output_weight_back(self, batch, p, out, dy, dw)
    }

    fn expert_activation_weight(
        &self,
        batch: &mut Batch,
        p: &SwigluParams,
        gate_up: [&Buffer; 2],
        da: &Buffer,
        dw: &mut Buffer,
    ) -> Result<()> {
        rheon_gpu_backward::moe::activation_weight_back(self, batch, p, gate_up, da, dw)
    }
}

/// Replays the general expert projection path.
fn replay_general<L: crate::matrix::Stored>(
    backend: &Backend,
    batch: &mut Batch,
    p: &SwigluParams,
    records: &impl Records<L>,
    arithmetic: &RecordArithmetic,
    experts: &[ExpertRows<Backend>],
    replay: rheon_gpu_backward::moe::ExpertReplay<'_, Backend>,
) -> Result<()> {
    let saved = replay.gate_up.map(|buffer| &*buffer);
    resident::general_forward(
        backend,
        batch,
        p,
        records,
        arithmetic,
        replay.x,
        experts,
        replay.y.as_deref(),
        Some(saved),
    )
}

/// Replays the tiled affine path when the forward chose it.
fn replay_affine(
    backend: &Backend,
    batch: &mut Batch,
    p: &SwigluParams,
    records: &impl Records<AffineLayout>,
    arithmetic: &RecordArithmetic,
    experts: &[ExpertRows<Backend>],
    replay: rheon_gpu_backward::moe::ExpertReplay<'_, Backend>,
) -> Result<()> {
    if replay.listed.is_some() || !tiled(p, records, arithmetic) {
        return replay_general(backend, batch, p, records, arithmetic, experts, replay);
    }
    let rows = TensorDesc::count_rows(p.dtype, p.hidden, replay.x.byte_len())?;
    let picks = check_experts(records, rows, experts)?;
    let [gate, up] = replay.gate_up.map(|b| &*b);
    for buffer in [gate, up] {
        owns(backend, &buffer.0)?;
        p.inner(picks).check_bytes(buffer.byte_len())?;
        word(buffer.byte_len() / 2)?;
    }
    owns(backend, &replay.x.0)?;
    for expert in experts {
        owns(backend, &expert.lease.buffer().0)?;
    }
    if let Some(out) = replay.y.as_deref() {
        owns(backend, &out.0)?;
        p.rows(picks).check_bytes(out.byte_len())?;
        word(out.byte_len() / 2)?;
    }
    let call = backend.call(
        p,
        records,
        experts,
        replay.x,
        replay.y.as_deref(),
        Some([gate, up]),
    )?;
    batch.launch(Command::Experts(call));
    Ok(())
}

expert_backward!(Dense, replay_general);
expert_backward!(Affine, replay_affine);

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use half::bf16;
    use rheon_core::{Backend as _, BufferWriter as _, DType, ExpertKey, PickId, Slot};
    use rheon_devices::Purpose;
    use rheon_layers::{
        ffn::{SwigluArithmetic, SwigluParams},
        moe::ExpertRows,
    };
    use rheon_quant_mlx::{fused::task, testing::experts::record};
    use rheon_testing::{device, values};

    use super::{Backend, Command, Limits, Shape, TilePicks, Window};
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
    #[expect(
        clippy::too_many_lines,
        reason = "one tile fixture for products, outputs and saved values"
    )]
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
            let gate = backend.alloc(&params.inner(17)).unwrap();
            let up = backend.alloc(&params.inner(17)).unwrap();
            let call = backend
                .call(
                    &params,
                    &layout,
                    &experts,
                    &x,
                    Some(&out),
                    Some([&gate, &up]),
                )
                .unwrap();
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
            // Scratch holds only the last tile. Check its projections in their global pick positions.
            let gate = values::floats(DType::BF16, &gate.to_bytes().unwrap());
            let up = values::floats(DType::BF16, &up.to_bytes().unwrap());
            let raw = values::floats(DType::F32, &products);
            let width = params.intermediate;
            for (pick, pair) in raw.chunks_exact(2 * width).enumerate() {
                let saved = (pick + 9) * width;
                for (source, saved) in [(0, &gate[saved..]), (width, &up[saved..])] {
                    for (&value, &saved) in pair[source..][..width].iter().zip(saved) {
                        let rounded = bf16::from_f32(value).to_f32();
                        assert!(
                            rounded.to_bits() == saved.to_bits()
                                || (rounded.is_nan() && saved.is_nan())
                        );
                    }
                }
            }
            (products, out.to_bytes().unwrap())
        };
        let (plain, output) = run(&backend, false);
        backend.keep_freed(Purpose::Experts.freed_kept());
        let backend = backend.with_min_picks_per_tile(TilePicks::new(8).unwrap());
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
