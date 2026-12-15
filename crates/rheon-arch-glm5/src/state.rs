//! Per-sequence state, kept by `rheon-states`: each layer's recurrent memory, or its latents beside its index's keys, gates and
//! pooled keys.
//!
//! With [guessing](Config::guessing) on, two more states follow the layers' ([`Paired`]): the cache of the layer that guesses, and the
//! row that waits for its next token. That cache has an entry for each pair of a row and the token after it, so it is a row behind
//! while one waits.

use std::{num::NonZeroUsize, sync::Arc};

use rheon_core::{Backend, Error, Result};
use rheon_layers::{
    attn::{Chunk, IndexState, LatentState, PooledIndex},
    base::CopyRows,
    ssm::DeltaState,
};
use rheon_mixers::delta_state;
use rheon_states::{
    Both, Either, Held, Or, Paired, Pairing, Place, Pooled, PooledParams, Recurrent,
    RecurrentParams, RowTensor, Rows, RowsParams, States, StatesCheckpoint,
};

use crate::{AttentionKind, Config};

/// What one layer keeps: delta attention's window and recurrence, or latent attention's latents beside its index.
pub type LayerState = Either<Recurrent, Both<Rows, Pooled>>;
/// What a sequence keeps of each layer, and of the layer that guesses.
pub type Kept = Paired<LayerState>;
/// Settings of each of a sequence's states.
pub type StateParams = Pairing<Or<RecurrentParams, (RowsParams, PooledParams)>>;
/// State of one sequence.
pub type State<B> = States<B, Kept>;
/// A snapshot of a [`State`], which shares its buffers. Only states of the same model accept it.
pub type StateCheckpoint<B> = StatesCheckpoint<B, Kept>;

/// The states of a sequence of a model of `config`: each layer's, then, with guessing on, the guessing layer's and the row that waits.
pub fn params(config: &Config) -> Result<Arc<[StateParams]>> {
    config.validate()?;
    let mut all = (config.layers.iter())
        .map(|&(attention, _)| layer(config, attention).map(Pairing::Plain))
        .collect::<Result<Vec<_>>>()?;
    if config.guessing {
        let (attention, _) = config.drafts[0];
        all.push(Pairing::Pairs(layer(config, attention)?));
        all.push(Pairing::Waiting(RowTensor {
            dtype: config.dtype,
            width: config.hidden,
        }));
    }
    Ok(all.into())
}

/// What a layer of `attention` keeps.
fn layer(
    config: &Config,
    attention: AttentionKind,
) -> Result<Or<RecurrentParams, (RowsParams, PooledParams)>> {
    match attention {
        AttentionKind::Delta => Ok(Or::First(RecurrentParams {
            tensors: vec![config.delta.window(), config.delta.state()],
        })),
        AttentionKind::Latent => {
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
            // The index's keys and gates of each row; its pooled keys of each block.
            let pooled = PooledParams::of(vec![row(index.dim); 2], vec![row(index.dim)], block);
            Ok(Or::Second((latents, pooled)))
        }
    }
}

fn index(config: &Config) -> Result<PooledIndex> {
    config
        .latent
        .index
        .ok_or_else(|| Error::InvalidConfig("latent attention without an index".into()))
}

/// Delta attention's state of a sequence, as the stage that writes it holds it.
pub fn delta<B: Backend>(held: Held<'_, B, Kept>) -> Result<DeltaState<'_, B>> {
    match held.inner()?.split() {
        Or::First(held) => delta_state(held),
        Or::Second(_) => Err(another()),
    }
}

/// Latent attention's caches of a sequence, as the stage that writes them holds them: its latents, and its index's keys and gates of
/// the unfinished block and pooled keys, each kept and the step's to write, the step's rows in the chunks that `chunks` gives for its
/// place. Records the moves of what moves.
pub fn latent<'a, B: CopyRows>(
    held: Held<'a, B, Kept>,
    (backend, batch): (&B, &mut B::Batch),
    chunks: impl FnOnce(Place) -> Vec<Chunk>,
) -> Result<LatentState<'a, B>> {
    let Or::Second(held) = held.inner()?.split() else {
        return Err(another());
    };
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

/// Whether a row of `state`, a sequence of a model of `config`, waits for the token after it.
pub fn waits<B: Backend>(state: &State<B>, config: &Config) -> Result<bool> {
    if !config.guessing {
        return Ok(false);
    }
    state.waits(config.layers.len() + 1)
}

fn another() -> Error {
    Error::InvalidConfig("a layer's state of another kind".into())
}
