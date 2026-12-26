//! What GLM-5 keeps of a sequence, where its tensors are, what a backend runs of it, and how its layers that guess are checked.

use rheon_core::{Error, QuantFormat, Result};
use rheon_experts::Home;
use rheon_layers::{
    base::{Add, BiasedLinear, CopyRows, Embedding, RmsNorm},
    ffn::FeedForward,
    moe::MoeCombine,
    residual::{HyperConnections, Plain, Residual},
    ssm::DeltaAttention,
};
use rheon_mixers::{Either, Or};
use rheon_states::{
    Both, Paired, Pairing, Pooled, PooledParams, Recurrent, RecurrentParams, Rows, RowsParams,
    States, StatesCheckpoint,
};

use crate::{AttentionKind, Config, ConfigError, FeedForwardKind, mixers::LatentParts};

/// GLM layer numbers and draft layout.
#[derive(Debug, thiserror::Error)]
pub enum LayoutError {
    /// Drafting with delta attention is unsupported.
    #[error("guessing with delta attention")]
    DeltaDraft,
    /// Only one draft layer can run.
    #[error("more than one layer that guesses ({count})")]
    Multiple {
        /// Number of entries.
        count: usize,
    },
    /// The layer index overflows.
    #[error("too many layers (layer {layer})")]
    Depth {
        /// Layer index.
        layer: usize,
    },
}

/// What one layer keeps: delta attention's window and recurrence, or latent attention's latents beside its index.
pub type LayerState = Either<Recurrent, Both<Rows, Pooled>>;
/// What a sequence keeps of each layer, and of the layer that guesses: its pairs, and the row that waits.
pub type Kept = Paired<LayerState>;
/// Settings of each of a sequence's states.
pub type StateParams = Pairing<Or<RecurrentParams, (RowsParams, PooledParams)>>;
/// State of one sequence.
pub type State<B> = States<B, Kept>;
/// A snapshot of a [`State`], which shares its buffers. Only states of the same model accept it.
pub type StateCheckpoint<B> = StatesCheckpoint<B, Kept>;

/// Where its tensors' names are, as its authors have them.
pub const HOME: Home = Home::new("model.language_model.", "lm_head");

/// What a backend runs of GLM-5 beside its routed experts: attention of both kinds, dense layers, the ends, the join of the layer that
/// guesses, and both kinds of residual.
pub trait Glm5Ops<Q: QuantFormat>:
    DeltaAttention<Q>
    + LatentParts<Q>
    + FeedForward<Q>
    + BiasedLinear<Q>
    + Embedding<Q>
    + CopyRows
    + RmsNorm
    + MoeCombine
    + Add
    + Residual<HyperConnections>
    + Residual<Plain>
{
}

impl<B, Q: QuantFormat> Glm5Ops<Q> for B where
    B: DeltaAttention<Q>
        + LatentParts<Q>
        + FeedForward<Q>
        + BiasedLinear<Q>
        + Embedding<Q>
        + CopyRows
        + RmsNorm
        + MoeCombine
        + Add
        + Residual<HyperConnections>
        + Residual<Plain>
{
}

/// What follows the attention of the layer that guesses, if guessing is on: the first after the trunk's, of latent attention. Fails for
/// guessing without one, with delta attention, or with more than one.
pub fn draft_feed(config: &Config) -> Result<Option<FeedForwardKind>> {
    if !config.guessing {
        return Ok(None);
    }
    match config.drafts[..] {
        [(AttentionKind::Latent, feed)] => Ok(Some(feed)),
        [] => Err(Error::request(ConfigError::MissingDraft)),
        [(AttentionKind::Delta, _)] => Err(Error::capability(LayoutError::DeltaDraft)),
        _ => Err(Error::capability(LayoutError::Multiple {
            count: config.drafts.len(),
        })),
    }
}

/// Layer `layer`'s number, as the decoder numbers layers. Fails past `u16`.
pub fn number(layer: usize) -> Result<u16> {
    u16::try_from(layer).map_err(|_| Error::request(LayoutError::Depth { layer }))
}
