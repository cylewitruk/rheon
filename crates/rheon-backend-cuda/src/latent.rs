//! Latent reads in Native arithmetic, each head of each row over the latents it reads; and gated pools of blocks of rows.

use std::sync::Arc;

use rheon_core::{DType, Result, TensorDesc, backend::Backend as _};
use rheon_layers::attn::{PoolGated, PoolParams, check_pool_gated};

use crate::{
    Backend, Batch, Buffer, Candidate,
    base::{Element, Family, launch_over, launch_warps, record, u64_of},
    kernels::{Arg, Launch},
    tables::table,
};

const POOL: Family = Family::new("pool_f32", "pool_bf16");
const LATENT_WEIGHTS: Family = Family::new("latent_weights_f32", "latent_weights_bf16");
const LATENT_VALUES: Family = Family::new("latent_values_f32", "latent_values_bf16");

/// Read checked picks from each row's span. The control stores each head's
/// weights at its row's offset. Streaming needs only the span and count.
/// Both retain all allocations addressed through the spans.
#[expect(clippy::too_many_arguments, reason = "the operands of a read")]
pub fn launches(
    backend: &Backend,
    t: Element,
    (heads, width, scale): (usize, usize, f32),
    [queries, out]: [Arg; 2],
    ([spans, counts], picks, picked): ([Buffer; 2], Arg, usize),
    (at, weights): (&[u64], usize),
    held: &[Arg],
    rows: usize,
) -> Result<(Launch, Option<Launch>)> {
    if matches!(backend.candidate, Candidate::Stream | Candidate::Paired) {
        let (family, group) = if backend.candidate == Candidate::Paired {
            (Family::new("paired_f32", "paired_bf16"), 2)
        } else {
            (Family::new("stream_f32", "stream_bf16"), 1)
        };
        let mut args = vec![
            queries,
            Arg::In(spans.0),
            picks,
            Arg::U64(u64_of(picked)),
            Arg::In(counts.0),
            out,
            Arg::U64(u64_of(heads)),
            Arg::U64(u64_of(width)),
            Arg::F32(scale),
        ];
        args.extend(held.iter().cloned());
        // Each lane owns sixteen output channels, revisiting keys for wider heads.
        let blocks = rows * heads.div_ceil(group) * width.div_ceil(512);
        return Ok((launch_warps(backend, t, family, blocks, args)?, None));
    }

    let at = table(backend, at)?;
    let scratch = backend.alloc_unset(&TensorDesc::new(DType::F32, [weights.max(1)]))?;
    let reading = [
        Arg::In(spans.0),
        picks,
        Arg::U64(u64_of(picked)),
        Arg::In(counts.0),
        Arg::In(at.0),
    ];
    let shape = [rows, heads, width].map(|n| Arg::U64(u64_of(n)));
    let mut args = vec![queries];
    args.extend(reading.iter().cloned());
    args.push(Arg::Out(Arc::clone(&scratch.0)));
    args.extend(shape.iter().cloned());
    args.push(Arg::F32(scale));
    args.extend(held.iter().cloned());
    let weighed = launch_over(backend, t, LATENT_WEIGHTS, rows * heads, args)?;

    let mut args = Vec::from(reading);
    args.extend([Arg::In(scratch.0), out]);
    args.extend(shape);
    args.extend(held.iter().cloned());
    let read = launch_over(backend, t, LATENT_VALUES, rows * heads * width, args)?;
    Ok((weighed, Some(read)))
}

impl Backend {
    /// Records the pooled rows of `blocks` whole blocks of `values` and `gates`, as [`PoolGated`] pools them.
    fn pool(
        &self,
        batch: &mut Batch,
        params: &PoolParams,
        blocks: usize,
        [values, gates, out]: [&Buffer; 3],
        offset: Option<&Buffer>,
    ) -> Result<()> {
        let (t, inputs) = (Element::new(params.dtype)?, Element::new(params.inputs)?);
        let mut args = vec![
            Arg::In(Arc::clone(&values.0)),
            Arg::In(Arc::clone(&gates.0)),
            Arg::U32(u32::from(inputs == Element::Bf16)),
            offset.map_or(Arg::Null, |offset| Arg::In(Arc::clone(&offset.0))),
            Arg::F32(params.from.zero()),
            Arg::Out(Arc::clone(&out.0)),
        ];
        args.extend([blocks, params.block, params.width].map(|n| Arg::U64(u64_of(n))));
        record(
            batch,
            launch_over(self, t, POOL, blocks * params.width, args)?,
        );
        Ok(())
    }
}

impl PoolGated for Backend {
    fn pool_gated(
        &self,
        batch: &mut Batch,
        params: &PoolParams,
        values: &Buffer,
        gates: &Buffer,
        offset: Option<&Buffer>,
        out: &mut Buffer,
    ) -> Result<()> {
        let blocks = check_pool_gated::<Self>(params, values, gates, offset, out)?;
        self.pool(batch, params, blocks, [values, gates, out], offset)
    }
}
