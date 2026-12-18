//! Latent reads in Native arithmetic, each head of each row over the latents it reads; and gated pools of blocks of rows.

use std::sync::Arc;

use rheon_core::{DType, Result, TensorDesc, backend::Backend as _};
use rheon_layers::attn::{PoolGated, PoolParams, check_pool_gated};

use crate::{
    Backend, Batch, Buffer,
    base::{Element, Family, launch_over, record, u64_of},
    kernels::{Arg, Launch},
};

const POOL: Family = Family::new("pool_f32", "pool_bf16");
const LATENT_WEIGHTS: Family = Family::new("latent_weights_f32", "latent_weights_bf16");
const LATENT_VALUES: Family = Family::new("latent_values_f32", "latent_values_bf16");

/// The launches of a latent read of `rows` rows in Native arithmetic, as [`Weighting::Once`](rheon_layers::attn::Weighting::Once)
/// says, its weights then its values: `queries` and `out` are rows of `heads` heads `width` wide, and of `tables`, each row's sequence's
/// latents' address, its count of picks, and where its weights start, of `weights` in all; `picks` are rows of `picked`, the places
/// it reads. `held` is what is read through the tables.
#[expect(clippy::too_many_arguments, reason = "the operands of a read")]
pub fn launches(
    backend: &Backend,
    t: Element,
    (heads, width, scale): (usize, usize, f32),
    [queries, out]: [Arg; 2],
    ([spans, counts, at], picks, picked): ([Buffer; 3], Arg, usize),
    weights: usize,
    held: &[Arg],
    rows: usize,
) -> Result<[Launch; 2]> {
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
    Ok([weighed, read])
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
