//! What GLM-5's layers read the past by: delta attention, lowered whole, and latent attention with its index, by shared parts
//! ([`latent_by_parts`]); each with its products' weights chosen by the profile, and its attention's rounding by the step's rows.
//! Each is described ([`DeltaSpec`], [`LatentSpec`]), apart from any backend or format, and loaded by its description.

use std::{fmt::Debug, num::NonZeroUsize};

use rheon_core::{
    Error, Profile, QuantFormat, Result,
    ir::{Effect, Passing, StepShape},
};
use rheon_layers::{
    attn::{
        Chunk, IndexState, LatentArithmetic, LatentParams, LatentState, LatentWeights, PooledIndex,
        Rounding,
    },
    base::{CopyRows, SlotVisit, Term},
    ssm::{DeltaArithmetic, DeltaAttention, DeltaParams, DeltaWeights},
};
use rheon_mixers::{
    Passed, TokenMixer, TokenMixerLayer, TokenMixerSlots, UsedStates, delta_state, one_use,
    one_use_mut, passes_nothing,
};
use rheon_states::{
    Both, Held, Place, Pooled, PooledParams, Recurrent, RecurrentParams, RowTensor, Rows,
    RowsParams,
};

use crate::config::{fits, sized};

mod described;
mod parts;

pub use described::{DeltaSpec, LatentSpec, attention};
#[cfg(any(test, feature = "testing"))]
pub use parts::latent_places;
pub use parts::{LatentParts, latent_by_parts};

/// GLM attention settings and recurrent state.
#[derive(Debug, thiserror::Error)]
pub enum TokenMixerError {
    /// Latent attention needs an index.
    #[error("latent attention without an index")]
    Index,
    /// A pooled block must contain rows.
    #[error("an index of empty blocks")]
    EmptyBlock,
    /// The index budget must cover whole blocks.
    #[error("an index of {index:?}")]
    Block {
        /// Index pooling settings.
        index: PooledIndex,
    },
    /// Expected a single latent tensor.
    #[error("latents of another state")]
    Latents,
    /// The unfinished index needs keys and gates.
    #[error("an index of another state")]
    Unfinished,
    /// The last, unfinished block must be visible.
    #[error("an index that leaves out the unfinished block")]
    Tail,
    /// The attention cannot read another layer's state.
    #[error("GLM-5's attention requires its own writable state, got {effect:?}")]
    Written {
        /// Declared state access.
        effect: Effect,
    },
    /// The query projection differs from its declaration.
    #[error("{name} has rank {rank}, not {want}")]
    Rank {
        /// Name in the input.
        name: String,
        /// Projection rank.
        rank: usize,
        /// Required value.
        want: usize,
    },
    /// Indexed kernels cannot read this layout.
    #[error("latent attention by parts without an index")]
    ByParts,
    /// Missing index projections.
    #[error("an index without its weights")]
    Weights,
    /// Missing index state.
    #[error("an index without its cache")]
    Cache,
}

/// Tokens of a prompt chunk up to which each row keeps the arithmetic of a decode step.
///
/// The rows of a longer chunk have the arithmetic of the whole chunk. So such a chunk has to be accepted whole: running
/// part of it again, after a checkpoint, is another chunk and may give other bits.
const DECODE_ROWS: usize = 16;

/// GLM-5's delta attention, over a [`Recurrent`] state of its window and its recurrence.
#[derive(Clone, Copy, Debug)]
pub struct Delta;

/// Settings of a [`Delta`] layer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeltaLayer {
    /// Sizes.
    pub params: DeltaParams,
    /// Where it rounds, and which weights its products use.
    pub arithmetic: DeltaArithmetic,
}

impl DeltaLayer {
    /// What it keeps: its window, then its recurrence. Fails if its sizes do ([`DeltaSpec::check`]).
    pub fn state(&self) -> Result<RecurrentParams> {
        let p = &self.params;
        delta_sizes(p.heads, p.dim, p.taps)?;
        Ok(RecurrentParams {
            tensors: vec![p.window(), p.state()],
        })
    }
}

/// Fails unless delta attention of `heads` heads `dim` wide, its convolution of `taps`, has sizes from 1 to 2²⁰, and its
/// convolution's and its recurrence's bytes fit.
fn delta_sizes(heads: usize, dim: usize, taps: usize) -> Result<()> {
    sized("delta attention", &[heads, dim, taps]).map_err(Error::request)?;
    fits(&[3, taps, heads, dim]).map_err(Error::request)?;
    fits(&[heads, dim, dim]).map_err(Error::request)
}

/// GLM-5's latent attention, with its index, over its latents beside its index's keys, gates and pooled keys: each layer run by
/// [`latent_by_parts`].
#[derive(Clone, Copy, Debug)]
pub struct Latent;

/// Settings of a [`Latent`] layer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentLayer {
    /// Sizes, and its index.
    pub params: LatentParams,
    /// Where it rounds, and which weights its products use.
    pub arithmetic: LatentArithmetic,
}

impl LatentLayer {
    /// What it keeps: its latents, and its index's keys and gates of each row and pooled keys of each block. Fails without an index,
    /// or if its sizes do ([`LatentSpec::check`]).
    pub fn state(&self) -> Result<(RowsParams, PooledParams)> {
        let p = &self.params;
        let index = p
            .index
            .ok_or_else(|| Error::request(TokenMixerError::Index))?;
        latent_sizes(p.hidden, [p.heads, p.query, p.value, p.latent], &index)?;

        let row = |width| RowTensor {
            dtype: p.dtype,
            width,
        };
        let block = NonZeroUsize::new(index.block)
            .ok_or_else(|| Error::request(TokenMixerError::EmptyBlock))?;
        let latents = RowsParams {
            tensors: vec![row(p.latent)],
            window: None,
        };
        let pooled = PooledParams::of(vec![row(index.dim); 2], vec![row(index.dim)], block);
        Ok((latents, pooled))
    }

    /// How the rows of a step of `shape`, from `start` in their sequence, `rows` of them, are taken.
    ///
    /// In the native profile, every row rounds once. In replays, a decoded or verified row, or one of a prompt chunk of up to
    /// 16 tokens, rounds once if its keys are chosen by the index. Everything else, dense rows and longer prompt chunks, rounds in
    /// stages.
    pub fn chunks(&self, shape: StepShape, start: usize, rows: usize) -> Vec<Chunk> {
        if self.arithmetic.profile == Profile::Native {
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
                let sparse = (self.params.index).is_some_and(|i| start + r + 1 > i.topk);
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
}

/// Fails unless latent attention of rows `hidden` wide, of `heads` heads of queries, values and latents of those widths, with
/// `index`, has sizes from 1 to 2²⁰, an index that ranks whole blocks, and products and pooled keys whose bytes fit.
fn latent_sizes(
    hidden: usize,
    [heads, query, value, latent]: [usize; 4],
    index: &PooledIndex,
) -> Result<()> {
    let i = index;
    let sizes = [
        hidden, heads, query, value, latent, i.heads, i.dim, i.topk, i.block,
    ];
    sized("latent attention", &sizes).map_err(Error::request)?;
    fits(&[heads, query + value, latent]).map_err(Error::request)?;
    fits(&[i.heads, i.dim, hidden]).map_err(Error::request)?;
    fits(&[i.block, i.dim]).map_err(Error::request)?;
    if !i.topk.is_multiple_of(i.block) {
        return Err(Error::request(TokenMixerError::Block { index: *index }));
    }
    Ok(())
}

/// A mixer must write the state described by its own parameters.
#[derive(Debug, thiserror::Error)]
#[error("attention requires writable state {expected:?}, received {actual:?} with {effect:?}")]
pub struct StateMismatch<P> {
    /// Declared access.
    pub effect: Effect,
    /// Required state parameters.
    pub expected: P,
    /// Parameters declared by the plan.
    pub actual: P,
}

/// Fails unless a layer that passes nothing writes the one state it uses, of `own`'s settings.
fn writes_own<P: PartialEq + Debug + Clone + Send + Sync + 'static>(
    states: &[(&P, Effect)],
    passing: Passing,
    own: &P,
) -> Result<()> {
    let &(state, effect) = one_use(states)?;
    passes_nothing(passing)?;
    if effect != Effect::Writes || state != own {
        return Err(Error::request(StateMismatch {
            effect,
            expected: own.clone(),
            actual: state.clone(),
        }));
    }
    Ok(())
}

impl<B, Q> TokenMixer<B, Q> for Delta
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
        writes_own(states, passing, &params.state()?)
    }

    fn encode<T: Term<B>>(
        backend: &B,
        batch: &mut B::Batch,
        params: &DeltaLayer,
        (weights, (), _): TokenMixerLayer<'_, '_, '_, B, Q, Self, T>,
        _: StepShape,
        x: &B::Buffer,
        states: UsedStates<'_, '_, B, Recurrent>,
        _: &mut Passed<'_, B>,
        out: &mut B::Buffer,
    ) -> Result<()> {
        let mut sequences = one_use_mut(states)?
            .iter_mut()
            .map(|held| delta_state(held.reborrow()))
            .collect::<Result<Vec<_>>>()?;
        backend.delta_attention(
            batch,
            &params.params,
            weights,
            &params.arithmetic,
            x,
            &mut sequences,
            out,
        )
    }
}

/// None.
impl<B, Q> TokenMixerSlots<B, Q> for Delta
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

impl<B, Q> TokenMixer<B, Q> for Latent
where
    B: LatentParts<Q>,
    Q: QuantFormat,
{
    type Params = LatentLayer;
    type State = Both<Rows, Pooled>;
    type Weights = LatentWeights<B::Matrix, B>;
    /// None: its products take no terms yet.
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
        writes_own(states, passing, &params.state()?)
    }

    fn encode<T: Term<B>>(
        backend: &B,
        batch: &mut B::Batch,
        params: &LatentLayer,
        (weights, (), _): TokenMixerLayer<'_, '_, '_, B, Q, Self, T>,
        shape: StepShape,
        x: &B::Buffer,
        states: UsedStates<'_, '_, B, Both<Rows, Pooled>>,
        _: &mut Passed<'_, B>,
        out: &mut B::Buffer,
    ) -> Result<()> {
        // Each sequence's caches, as `latent_cache` holds them, its rows in the chunks the step's shape gives.
        let mut sequences = Vec::new();
        for held in one_use_mut(states)? {
            let chunks = |at: Place| params.chunks(shape, at.start, at.rows);
            sequences.push(latent_cache(held.reborrow(), (backend, batch), chunks)?);
        }
        latent_by_parts(
            backend,
            batch,
            &params.params,
            weights,
            &params.arithmetic,
            x,
            &mut sequences,
            out,
        )
    }
}

/// None.
impl<B, Q> TokenMixerSlots<B, Q> for Latent
where
    B: LatentParts<Q>,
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
        .map_err(|_| Error::contract(TokenMixerError::Latents))?;
    let (keys, gates) = (pooled.unfinished_of(0)?, pooled.unfinished_of(1)?);
    let kept_pooled = pooled.kept;
    let (raw, completed) = pooled.into_written_each(backend, batch)?;
    let [next_keys, next_gates] =
        <[_; 2]>::try_from(raw).map_err(|_| Error::contract(TokenMixerError::Unfinished))?;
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
