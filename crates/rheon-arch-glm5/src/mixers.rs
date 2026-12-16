//! What GLM-5's layers read the past by: delta attention, and latent attention with its index, each lowered whole, its products'
//! weights and its rounding chosen by the step's shape. With `testing`, latent attention also by shared parts (`latent_by_parts`).

use std::{num::NonZeroUsize, sync::Arc};

use rheon_core::{
    Error, Profile, QuantFormat, Result,
    ir::{Effect, Passing, StepShape},
};
use rheon_layers::{
    attn::{
        Chunk, IndexState, LatentArithmetic, LatentAttention, LatentState, LatentWeights,
        PooledIndex, Rounding,
    },
    base::{CopyRows, SlotVisit, Term},
    ssm::{DeltaAttention, DeltaWeights},
};
use rheon_mixers::{
    Mixer, MixerLayer, MixerSlots, Passed, UsedStates, delta_state, one_use, one_use_mut,
    passes_nothing,
};
use rheon_states::{
    Both, Held, Place, Pooled, PooledParams, Recurrent, RecurrentParams, RowTensor, Rows,
    RowsParams,
};

use crate::{Choices, Config, limits::DECODE_ROWS};

#[cfg(any(test, feature = "testing"))]
mod parts;

#[cfg(any(test, feature = "testing"))]
pub use parts::{ByParts, LatentParts, latent_by_parts};

/// GLM-5's delta attention, over a [`Recurrent`] state of its window and its recurrence.
#[derive(Clone, Copy, Debug)]
pub struct Delta;

/// Settings of a [`Delta`] layer: the model's, and the ranks its decay and output gate go through.
#[derive(Clone, Debug, PartialEq)]
pub struct DeltaLayer {
    /// The model's settings.
    pub config: Arc<Config>,
    /// The ranks of the decay and of the output gate.
    pub ranks: [usize; 2],
}

/// GLM-5's latent attention, with its index, over its latents beside its index's keys, gates and pooled keys.
#[derive(Clone, Copy, Debug)]
pub struct Latent;

/// Settings of a [`Latent`] layer: the model's, and the rank its query goes down to.
#[derive(Clone, Debug, PartialEq)]
pub struct LatentLayer {
    /// The model's settings.
    pub config: Arc<Config>,
    /// The rank of the query.
    pub rank: usize,
}

/// What a [`Delta`] layer of a model of `config` keeps.
pub fn delta_params(config: &Config) -> RecurrentParams {
    RecurrentParams {
        tensors: vec![config.delta.window(), config.delta.state()],
    }
}

/// What a [`Latent`] layer of a model of `config` keeps: its latents, and its index's keys and gates of each row and pooled keys of
/// each block.
pub fn latent_params(config: &Config) -> Result<(RowsParams, PooledParams)> {
    let index = index(config)?;
    let row = |width| RowTensor {
        dtype: config.dtype,
        width,
    };
    let block = NonZeroUsize::new(index.block)
        .ok_or_else(|| Error::InvalidConfig("an index of empty blocks".into()))?;
    let latents = RowsParams {
        tensors: vec![row(config.latent.latent)],
        window: None,
    };
    let pooled = PooledParams::of(vec![row(index.dim); 2], vec![row(index.dim)], block);
    Ok((latents, pooled))
}

fn index(config: &Config) -> Result<PooledIndex> {
    config
        .latent
        .index
        .ok_or_else(|| Error::InvalidConfig("latent attention without an index".into()))
}

/// Fails unless a layer that passes nothing writes the one state it uses, of `own`'s settings.
fn writes_own<P: PartialEq + std::fmt::Debug>(
    states: &[(&P, Effect)],
    passing: Passing,
    own: &P,
) -> Result<()> {
    let &(state, effect) = one_use(states)?;
    passes_nothing(passing)?;
    if effect != Effect::Writes || state != own {
        return Err(Error::InvalidConfig(format!(
            "attention whose state is {own:?}, given {state:?} to {effect:?}"
        )));
    }
    Ok(())
}

impl<B, Q> Mixer<B, Q> for Delta
where
    B: DeltaAttention<Q>,
    Q: QuantFormat,
{
    type Params = DeltaLayer;
    type State = Recurrent;
    type Weights = DeltaWeights<B::Matrix, B>;
    /// None: one kernel, which takes no terms yet.
    type Terms<R: Send + Sync> = ();

    fn borrow<R: Send + Sync>((): &()) {}

    fn check_terms<T: Term<B>>(
        _: &B,
        _: (&DeltaLayer, &Self::Weights),
        (): &(),
        _: &[Effect],
    ) -> Result<()> {
        Ok(())
    }

    fn check(
        params: &DeltaLayer,
        _: &Self::Weights,
        states: &[(&RecurrentParams, Effect)],
        passing: Passing,
    ) -> Result<()> {
        writes_own(states, passing, &delta_params(&params.config))
    }

    fn encode<T: Term<B>>(
        backend: &B,
        batch: &mut B::Batch,
        params: &DeltaLayer,
        (weights, (), _): MixerLayer<'_, '_, '_, B, Q, Self, T>,
        shape: StepShape,
        x: &B::Buffer,
        states: UsedStates<'_, '_, B, Recurrent>,
        _: &mut Passed<'_, B>,
        out: &mut B::Buffer,
    ) -> Result<()> {
        let c = &*params.config;
        let [decay, gate] = params.ranks;
        let arithmetic = Choices::new(c, shape).delta(decay, gate);
        let mut sequences = one_use_mut(states)?
            .iter_mut()
            .map(|held| delta_state(held.reborrow()))
            .collect::<Result<Vec<_>>>()?;
        backend.delta_attention(
            batch,
            &c.delta,
            weights,
            &arithmetic,
            x,
            &mut sequences,
            out,
        )
    }
}

/// None.
impl<B, Q> MixerSlots<B, Q> for Delta
where
    B: DeltaAttention<Q>,
    Q: QuantFormat,
{
    fn slots<R: Send + Sync>(
        _: (&DeltaLayer, &Self::Weights),
        (): &mut (),
        _: &[Effect],
        _: &mut impl SlotVisit<R>,
    ) -> Result<()> {
        Ok(())
    }
}

impl<B, Q> Mixer<B, Q> for Latent
where
    B: LatentAttention<Q> + CopyRows,
    Q: QuantFormat,
{
    type Params = LatentLayer;
    type State = Both<Rows, Pooled>;
    type Weights = LatentWeights<B::Matrix, B>;
    /// None: one kernel, which takes no terms yet.
    type Terms<R: Send + Sync> = ();

    fn borrow<R: Send + Sync>((): &()) {}

    fn check_terms<T: Term<B>>(
        _: &B,
        _: (&LatentLayer, &Self::Weights),
        (): &(),
        _: &[Effect],
    ) -> Result<()> {
        Ok(())
    }

    fn check(
        params: &LatentLayer,
        _: &Self::Weights,
        states: &[(&(RowsParams, PooledParams), Effect)],
        passing: Passing,
    ) -> Result<()> {
        writes_own(states, passing, &latent_params(&params.config)?)
    }

    fn encode<T: Term<B>>(
        backend: &B,
        batch: &mut B::Batch,
        params: &LatentLayer,
        (weights, (), _): MixerLayer<'_, '_, '_, B, Q, Self, T>,
        shape: StepShape,
        x: &B::Buffer,
        states: UsedStates<'_, '_, B, Both<Rows, Pooled>>,
        _: &mut Passed<'_, B>,
        out: &mut B::Buffer,
    ) -> Result<()> {
        let step = (backend, batch, params, shape);
        latent_step(step, states, |batch, arithmetic, sequences| {
            let latent = &params.config.latent;
            backend.latent_attention(batch, latent, weights, arithmetic, x, sequences, out)
        })
    }
}

/// None.
impl<B, Q> MixerSlots<B, Q> for Latent
where
    B: LatentAttention<Q> + CopyRows,
    Q: QuantFormat,
{
    fn slots<R: Send + Sync>(
        _: (&LatentLayer, &Self::Weights),
        (): &mut (),
        _: &[Effect],
        _: &mut impl SlotVisit<R>,
    ) -> Result<()> {
        Ok(())
    }
}

/// Runs a [`Latent`] layer's step of `shape` by `run`, given the layer's arithmetic for the step and each sequence's caches, as
/// [`latent_cache`] holds them.
fn latent_step<B: CopyRows>(
    (backend, batch, params, shape): (&B, &mut B::Batch, &LatentLayer, StepShape),
    states: UsedStates<'_, '_, B, Both<Rows, Pooled>>,
    run: impl FnOnce(&mut B::Batch, &LatentArithmetic, &mut [LatentState<'_, B>]) -> Result<()>,
) -> Result<()> {
    let c = &*params.config;
    let arithmetic = Choices::new(c, shape).latent(params.rank);
    let mut sequences = Vec::new();
    for held in one_use_mut(states)? {
        let chunks = |at: Place| chunks(c, shape, at.start, at.rows);
        sequences.push(latent_cache(held.reborrow(), (backend, batch), chunks)?);
    }
    run(batch, &arithmetic, &mut sequences)
}

/// Latent attention's caches of a sequence, as the stage that writes them holds them: its latents, and its index's keys and gates of
/// the unfinished block and pooled keys, each kept and the step's to write, the step's rows in the chunks that `chunks` gives for its
/// place. Records the moves of what moves.
pub fn latent_cache<'a, B: CopyRows>(
    held: Held<'a, B, Both<Rows, Pooled>>,
    (backend, batch): (&B, &mut B::Batch),
    chunks: impl FnOnce(Place) -> Vec<Chunk>,
) -> Result<LatentState<'a, B>> {
    let chunks = chunks(held.at);
    let (rows, pooled) = held.split();

    // The kept latents and pooled keys where they are once their moves are recorded, beside the step's; the index's keys and
    // gates of the unfinished block, at most a block's, where they were.
    let [(latents, next_latents)] = <[_; 1]>::try_from(rows.into_written(backend, batch)?)
        .map_err(|_| Error::InvalidConfig("latents of another state".into()))?;
    let (keys, gates) = (pooled.unfinished_of(0)?, pooled.unfinished_of(1)?);
    let kept_pooled = pooled.kept;
    let (raw, completed) = pooled.into_written_each(backend, batch)?;
    let [next_keys, next_gates] = <[_; 2]>::try_from(raw)
        .map_err(|_| Error::InvalidConfig("an index of another state".into()))?;
    let (pooled_keys, next_pooled) = match completed.and_then(|pooled| pooled.into_iter().next()) {
        Some((kept, next)) => (kept, Some(next)),
        None => (kept_pooled.pooled_of(0).collect(), None),
    };
    Ok(LatentState {
        chunks,
        latents,
        next_latents,
        index: Some(IndexState {
            keys,
            gates,
            pooled: pooled_keys,
            next_keys,
            next_gates,
            next_pooled,
        }),
    })
}

/// How the rows of a step of `shape`, from `start` in their sequence, `rows` of them, are taken by a model of `config`.
///
/// In the native profile, every row rounds once. In replays, a decoded or verified row, or one of a short prompt chunk,
/// rounds once if its keys are chosen by the index. Everything else, dense rows and longer prompt chunks, rounds in stages.
fn chunks(config: &Config, shape: StepShape, start: usize, rows: usize) -> Vec<Chunk> {
    if config.profile == Profile::Native {
        return vec![Chunk {
            rows,
            rounding: Rounding::Once,
        }];
    }
    if matches!(shape, StepShape::Prefill { tokens } if tokens > DECODE_ROWS) {
        return vec![Chunk {
            rows,
            rounding: Rounding::Staged,
        }];
    }
    (0..rows)
        .map(|r| {
            let sparse = config.latent.index.is_some_and(|i| start + r + 1 > i.topk);
            Chunk {
                rows: 1,
                rounding: if sparse {
                    Rounding::Once
                } else {
                    Rounding::Staged
                },
            }
        })
        .collect()
}
