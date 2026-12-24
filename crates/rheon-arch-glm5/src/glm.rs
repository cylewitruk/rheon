//! GLM-5 as the decoder's model: its choice for each slot, its layout, and its products' weights by the profile.

use std::marker::PhantomData;

use rheon_core::{
    Activations, Backend, Error, RecordArithmetic, Result,
    ir::{Effect, StateUse, StepShape},
};
use rheon_decoder::{
    ConcatJoin, Copied, DraftLayout, ExactModel, ExactPiece, Gated, Layout, Model, NoTokens,
    ProductsOf, Table, Uses, Work,
};
use rheon_layers::residual::HyperConnections;
use rheon_mixers::{Either, Or};
use rheon_states::{
    Both, Paired, Pairing, Pooled, PooledParams, Recurrent, RecurrentParams, Rows, RowsParams,
    States, StatesCheckpoint,
};

use crate::{
    AttentionKind, Choices, Config, ConfigError, FeedForwardKind, GlmExperts as _, Parts,
    mixers::{Delta, Latent},
    model::Quant,
};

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

/// GLM-5, made of parts `P`: each layer's attention, part `2 · layer`, then its dense layer or experts, part `2 · layer + 1`, joined by
/// hyper-connections; with guessing on, a layer that guesses after them, of plain residuals, fed every row merged.
pub struct Glm<P>(PhantomData<fn() -> P>);

impl<P: Parts> Model for Glm<P> {
    type Config = Config;
    type Quant = Quant<P>;
    type TokenMixer = Either<Delta, Latent>;
    type Feed = Gated;
    type Tokens = NoTokens;
    type Shortcut = HyperConnections;
    type Ends = Table<Copied>;
    type Join = ConcatJoin;

    /// Its routers read the trunk's rows.
    fn rows(config: &Config) -> Option<Activations> {
        Some(Activations {
            dtype: config.dtype,
            width: config.hidden,
        })
    }

    fn layout(config: &Config) -> Result<Layout> {
        config.validate().map_err(ConfigError::into_execution)?;
        let mut layout = Vec::with_capacity(2 * config.layers.len());
        for (layer, &(_, feed)) in config.layers.iter().enumerate() {
            let layer = number(layer)?;
            layout.push(Work::TokenMixer(writes(layer)));
            layout.push(feed_part(config, layer, feed));
        }
        Ok(layout)
    }

    /// The first of the layers that guess, if guessing is on: latent attention over pairs, then its experts.
    fn draft(config: &Config) -> Result<Option<DraftLayout>> {
        let Some(feed) = draft_feed(config)? else {
            return Ok(None);
        };
        let own = number(config.layers.len())?;
        Ok(Some(DraftLayout {
            parts: vec![Work::TokenMixer(writes(own)), feed_part(config, own, feed)],
            waiting: number(config.layers.len() + 1)?,
        }))
    }

    fn ends(config: &Config) -> &[u32] {
        &config.ends
    }

    /// As [`Choices`] has them, whatever the step's shape.
    fn arithmetic(config: &Config, _: StepShape, of: ProductsOf) -> RecordArithmetic {
        let choices = Choices::new(config);
        match of {
            ProductsOf::Feed(_) => choices.swiglu().into(),
            ProductsOf::Experts(_) => P::Experts::arithmetic(choices.swiglu()),
            ProductsOf::Join => [choices.join()].into(),
        }
    }
}

/// Its attention, dense layers, ends and join give each row alone where each claims it.
impl<B, P> ExactModel<B> for Glm<P>
where
    B: Backend,
    P: Parts,
    Either<Delta, Latent>: ExactPiece<B, Quant<P>>,
    Gated: ExactPiece<B, Quant<P>>,
    NoTokens: ExactPiece<B, Quant<P>>,
    Table<Copied>: ExactPiece<B, Quant<P>>,
    ConcatJoin: ExactPiece<B, Quant<P>>,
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

/// Layer `layer`'s attention, which writes its own state, the layer's number.
pub fn writes(layer: u16) -> Uses {
    StateUse {
        state: layer,
        effect: Effect::Writes,
    }
    .into()
}

/// Layer `layer`'s part after its attention, of `kind`: a dense layer, or experts with shared experts beside them if the model has any.
fn feed_part(config: &Config, layer: u16, kind: FeedForwardKind) -> Work<Uses, (), StateUse> {
    match (kind, config.shared_experts) {
        (FeedForwardKind::Dense, _) => Work::Feed(()),
        (FeedForwardKind::Experts, 0) => Work::Experts(layer, None),
        (FeedForwardKind::Experts, _) => Work::Experts(layer, Some(())),
    }
}

pub fn number(layer: usize) -> Result<u16> {
    u16::try_from(layer).map_err(|_| Error::request(LayoutError::Depth { layer }))
}
