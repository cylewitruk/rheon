//! Warp products on leased 4-bit affine records, selected explicitly by the expert runner.

use std::sync::Arc;

use half::bf16;
use rheon_core::{
    Backend as Device, Batch as _, DType, DeviceBuffer as _, Error, Experts, RecordArithmetic,
    Records, Result, TensorDesc, WeightArithmetic,
};
use rheon_layers::{
    ffn::{SwigluParams, SwigluRounding, scalar},
    moe::{ExpertRows, RunsExperts, Swiglu, check_experts, swiglu_record},
};
use rheon_quant_mlx::{
    Affine, AffineLayout,
    fused::{
        self,
        task::{self, Matrices, word},
    },
};

use crate::{
    Backend, Batch, Buffer,
    base::{kernel, record, u64_of},
    kernels::{Arg, Launch},
    tables::table,
};

/// A warp expert launch cannot use these settings.
#[derive(Debug, thiserror::Error)]
pub enum WarpError {
    /// All three projections must be fused.
    #[error("warp experts need three fused products")]
    Arithmetic,
    /// The shared scratch space must hold an input and a pick.
    #[error("one pick needs {bytes} bytes, budget is {budget}")]
    Scratch {
        /// Byte count.
        bytes: usize,
        /// Available scratch bytes.
        budget: usize,
    },
    /// The operands must use whole bf16 tiles.
    #[error(
        "warp experts require bf16 tiles of 256, got {dtype:?} widths {hidden} and {intermediate}"
    )]
    Tiles {
        /// Input width.
        hidden: usize,
        /// Intermediate width.
        intermediate: usize,
        /// Element type.
        dtype: DType,
    },
}

/// Experimental BF16 SwiGLU runner. Group up to four picks per expert and/or fuse
/// activation into gate and up. Every combination uses the same fused sum order.
#[derive(Clone, Copy, Debug)]
pub struct WarpExperts<const GROUPED: bool, const FUSE: bool>;

impl<const GROUPED: bool, const FUSE: bool> WarpExperts<GROUPED, FUSE> {
    /// Check the three projections before loading their records.
    ///
    /// # Errors
    ///
    /// Returns an error if any projection has a different sum order.
    pub fn check_arithmetic(arithmetic: &RecordArithmetic) -> Result<()> {
        if (0..3).any(|i| arithmetic.at(i) != WeightArithmetic::Fused) {
            return Err(Error::capability(WarpError::Arithmetic));
        }
        Ok(())
    }
}

/// F32 buffers shared by successive windows of an expert call.
struct Scratch {
    input: Buffer,
    activated: Buffer,
    sums: Option<Buffer>,
}

/// Fit at least one row and one pick. Balance the remaining space between
/// input and output, returning unused space to the other side.
fn capacity(
    params: &SwigluParams,
    fused: bool,
    budget: Option<usize>,
    rows: usize,
    picks: usize,
) -> Result<[usize; 2]> {
    let Some(bytes) = budget else {
        return Ok([rows, picks]);
    };
    let terms = |width| (width / fused::VALUES) * fused::TERMS * size_of::<f32>();
    let input = terms(params.hidden);
    let pick = terms(params.intermediate) + if fused { 0 } else { 8 * params.intermediate };
    if bytes < input + pick {
        return Err(Error::mismatch(WarpError::Scratch {
            bytes: input + pick,
            budget: bytes,
        }));
    }
    let n = rows.min(((bytes - pick).min(bytes / 2) / input).max(1));
    let m = picks.min((bytes - n * input) / pick);
    Ok([rows.min((bytes - m * pick) / input), m])
}

impl Scratch {
    /// Allocate once, before recording any work.
    fn new(
        backend: &Backend,
        params: &SwigluParams,
        fused: bool,
        [rows, picks]: [usize; 2],
    ) -> Result<Self> {
        let terms = |n, width| {
            backend.alloc_unset(&TensorDesc::new(
                DType::F32,
                [n, width / fused::VALUES, fused::TERMS],
            ))
        };
        Ok(Self {
            input: terms(rows, params.hidden)?,
            activated: terms(picks, params.intermediate)?,
            sums: if fused {
                None
            } else {
                Some(backend.alloc_unset(&TensorDesc::new(
                    DType::F32,
                    [picks, 2, params.intermediate],
                ))?)
            },
        })
    }
}

/// A single upload, with one task per pick followed by (first task, count) per tile.
struct Schedule<const GROUPED: bool> {
    words: Vec<u32>,
    picks: usize,
    tiles: usize,
}

impl<const GROUPED: bool> Schedule<GROUPED> {
    /// Check the record accesses and keep tiles within a single lease, even at a short tail.
    fn new<B: Device>(
        params: &SwigluParams,
        records: &impl Records<AffineLayout>,
        experts: &[ExpertRows<B>],
        rows: usize,
        address: impl Fn(&ExpertRows<B>) -> u64,
    ) -> Result<Self> {
        let picks = check_experts(records, rows, experts)?;
        word(picks)?;
        let height = if GROUPED { 4 } else { 1 };
        let tiles = experts
            .iter()
            .map(|e| e.picks.len().div_ceil(height))
            .sum::<usize>();
        let mut words = Vec::with_capacity(picks * task::WORDS + tiles * 2);
        let mut first = 0;
        for expert in experts.iter().filter(|e| !e.picks.is_empty()) {
            let buffer = expert.lease.buffer();
            let record = swiglu_record(params, records.of(expert.lease.key())?)?;
            let matrices = Matrices::new(record, buffer.byte_len())?;
            let base = address(expert);
            for (at, pick) in expert.picks.iter().enumerate() {
                let weight = if params.arithmetic.weighs() {
                    expert.weights.get(at).copied().unwrap_or(1.0)
                } else {
                    1.0
                };
                words.extend(matrices.pick(base, word(pick.row)?, weight, word(first)?));
                first += 1;
            }
        }
        first = 0;
        for expert in experts {
            for chunk in expert.picks.chunks(height) {
                words.extend([word(first)?, word(chunk.len())?]);
                first += chunk.len();
            }
        }
        Ok(Self {
            words,
            picks,
            tiles,
        })
    }

    /// Split consecutive picks, keeping the span of their source rows within
    /// capacity. Rebase both indices and intersect tiles with each window.
    fn windows(
        self,
        rows: usize,
        [height, count]: [usize; 2],
    ) -> Result<Vec<(usize, usize, Self)>> {
        const ROW: usize = task::WORDS - 3;
        if rows <= height && self.picks <= count {
            return Ok(vec![(0, rows, self)]);
        }
        let (tasks, headers) = self.words.split_at(self.picks * task::WORDS);
        let mut tile = 0;
        let mut first = 0;
        let mut windows = Vec::new();
        while first < self.picks {
            let mut low = usize::MAX;
            let mut high = 0;
            let mut end = first;
            while end < self.picks && end - first < count {
                let r = tasks[end * task::WORDS + ROW] as usize;
                if high.max(r) - low.min(r) >= height {
                    break;
                }
                low = low.min(r);
                high = high.max(r);
                end += 1;
            }
            let picks = end - first;
            let mut words = tasks[first * task::WORDS..end * task::WORDS].to_vec();
            for (i, task) in words
                .as_chunks_mut::<{ task::WORDS }>()
                .0
                .iter_mut()
                .enumerate()
            {
                task[ROW] -= word(low)?;
                task[task::WORDS - 1] = word(i)?;
            }
            let mut at = first;
            let mut tiles = 0;
            while at < end {
                let next = (headers[tile] + headers[tile + 1]) as usize;
                words.extend([word(at - first)?, word(end.min(next) - at)?]);
                tiles += 1;
                at = end.min(next);
                if at == next {
                    tile += 2;
                }
            }
            windows.push((
                low,
                high - low + 1,
                Self {
                    words,
                    picks,
                    tiles,
                },
            ));
            first = end;
        }
        Ok(windows)
    }

    /// Build the launches of a window without submitting it.
    fn launches(
        &self,
        backend: &Backend,
        params: &SwigluParams,
        rows: usize,
        experts: &[ExpertRows<Backend>],
        [x, out]: [Arg; 2],
        scratch: &Scratch,
    ) -> Result<(Launch, Launch, Option<Launch>, Launch)> {
        let (hidden, inner) = (params.hidden, params.intermediate);
        let tasks = table(backend, &self.words)?;
        let Scratch {
            input,
            activated,
            sums,
        } = scratch;
        let fuse = sums.is_none();
        let (flags, limit) = activation(params);
        let silu = silu(backend)?;
        let chunks = u64_of(rows * (hidden / fused::VALUES));
        let prep = Launch::over(
            &backend.device,
            kernel(backend, "warp_prepare")?,
            chunks,
            vec![x, Arg::Out(Arc::clone(&input.0)), Arg::U64(chunks)],
        )?;

        // Record every allocation a product reads indirectly, in addition to the task table.
        let product = |name, width, source: &Buffer, target: Arg, extra: &[Arg]| {
            let mut args = vec![
                Arg::In(Arc::clone(&tasks.0)),
                Arg::At(Arc::clone(&tasks.0), self.tile_bytes()),
                Arg::In(Arc::clone(&source.0)),
                target,
                Arg::U32(word(hidden)?),
                Arg::U32(word(inner)?),
            ];
            args.extend_from_slice(extra);
            args.extend(
                experts
                    .iter()
                    .filter(|e| !e.picks.is_empty())
                    .map(|e| Arg::Held(Arc::clone(&e.lease.buffer().0))),
            );
            Launch::blocks(
                &backend.device,
                kernel(backend, name)?,
                u64_of(self.tiles) * u64_of(width / 8),
                256,
                args,
            )
        };
        let gate_name = match (GROUPED, fuse) {
            (false, false) => "warp_gate",
            (true, false) => "warp_gate_grouped",
            (false, true) => "warp_fused",
            (true, true) => "warp_fused_grouped",
        };
        let gate = product(
            gate_name,
            inner,
            input,
            Arg::Out(Arc::clone(&sums.as_ref().unwrap_or(activated).0)),
            &[
                if fuse { silu.clone() } else { Arg::Null },
                Arg::U32(flags),
                Arg::F32(limit),
            ],
        )?;
        let down_name = if GROUPED {
            "warp_down_grouped"
        } else {
            "warp_down"
        };
        let down = product(down_name, hidden, activated, out, &[])?;
        let act = if let Some(sums) = sums {
            let chunks = u64_of(self.picks * (inner / fused::VALUES));
            Some(Launch::over(
                &backend.device,
                kernel(backend, "warp_activate")?,
                chunks,
                vec![
                    Arg::In(tasks.0),
                    Arg::In(Arc::clone(&sums.0)),
                    Arg::Out(Arc::clone(&activated.0)),
                    Arg::U32(word(inner)?),
                    silu,
                    Arg::U32(flags),
                    Arg::F32(limit),
                    Arg::U64(chunks),
                ],
            )?)
        } else {
            None
        };

        Ok((prep, gate, act, down))
    }

    /// Offset of the tile headers within the task buffer.
    const fn tile_bytes(&self) -> usize {
        self.picks * task::WORDS * size_of::<u32>()
    }
}

/// One entry for every possible gate after rounding and clamping.
fn silu_values() -> Vec<f32> {
    (0..=u16::MAX)
        .map(|bits| scalar::silu(bf16::from_bits(bits).to_f32()))
        .collect()
}

/// Upload once per backend. Concurrent initializers may share the winner's allocation.
fn silu(backend: &Backend) -> Result<Arg> {
    let cache = &backend.kernels.silu;
    if let Some(values) = cache.get() {
        return Ok(Arg::In(Arc::clone(values)));
    }
    let values = table(backend, &silu_values())?;
    Ok(Arg::In(Arc::clone(cache.get_or_init(|| values.0))))
}

/// Both stages use the same clamp limit and activation rounding.
fn activation(params: &SwigluParams) -> (u32, f32) {
    let twice = params.arithmetic.rounding == SwigluRounding::Twice;
    let flags = u32::from(params.clamp.is_some()) | (u32::from(twice) << 1);
    (
        flags,
        bf16::from_f32(params.clamp.unwrap_or_default()).to_f32(),
    )
}

impl<X, const GROUPED: bool, const FUSE: bool> RunsExperts<Backend, X>
    for WarpExperts<GROUPED, FUSE>
where
    X: Experts<Kind = Swiglu, Quant = Affine>,
{
    fn check(params: &SwigluParams) -> Result<()> {
        if params.dtype != DType::BF16
            || [params.hidden, params.intermediate]
                .iter()
                .any(|&n| n == 0 || !n.is_multiple_of(fused::BLOCK))
        {
            return Err(Error::capability(WarpError::Tiles {
                hidden: params.hidden,
                intermediate: params.intermediate,
                dtype: params.dtype,
            }));
        }
        word(params.hidden)?;
        word(params.intermediate)?;
        Ok(())
    }

    fn experts(
        backend: &Backend,
        batch: &mut Batch,
        params: &SwigluParams,
        records: &impl Records<AffineLayout>,
        arithmetic: &RecordArithmetic,
        x: &Buffer,
        experts: Vec<ExpertRows<Backend>>,
        out: &mut Buffer,
    ) -> Result<()> {
        <Self as RunsExperts<Backend, X>>::check(params)?;
        Self::check_arithmetic(arithmetic)?;
        let rows = TensorDesc::count_rows(params.dtype, params.hidden, x.byte_len())?;
        let plan = Schedule::<GROUPED>::new(params, records, &experts, rows, |e| {
            e.lease.buffer().0.address()
        })?;
        params.rows(plan.picks).check_bytes(out.byte_len())?;

        let mut launches = Vec::new();
        if plan.picks != 0 {
            let cap = capacity(params, FUSE, backend.packed_scratch, rows, plan.picks)?;
            let scratch = Scratch::new(backend, params, FUSE, cap)?;
            let mut dest = 0;
            let stride = params.hidden * params.dtype.size_bytes();
            // The task table is in expert order. Track only leases whose
            // picks overlap each window, including an expert split across two.
            let mut expert = 0;
            let mut through = 0;
            for (first, n, window) in plan.windows(rows, cap)? {
                let start = expert;
                while through < dest + window.picks {
                    through += experts[expert].picks.len();
                    expert += 1;
                }
                let end = expert;
                if through > dest + window.picks {
                    expert -= 1;
                    through -= experts[expert].picks.len();
                }
                let args = [
                    Arg::At(Arc::clone(&x.0), first * stride),
                    Arg::OutAt(Arc::clone(&out.0), dest * stride),
                ];
                launches.push(window.launches(
                    backend,
                    params,
                    n,
                    &experts[start..end],
                    args,
                    &scratch,
                )?);
                dest += window.picks;
            }
        }

        // No fallible work after the first mutation of the caller's batch.
        for expert in experts {
            batch.wait(expert.lease.loaded());
            batch.retain(expert.lease);
        }
        for (prep, gate, act, down) in launches {
            record(batch, prep);
            record(batch, gate);
            if let Some(act) = act {
                record(batch, act);
            }
            record(batch, down);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
