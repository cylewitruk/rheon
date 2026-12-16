//! GLM-5 as the decoder's model: its choice for each slot, its layout and its arithmetic by the step's shape.

use std::marker::PhantomData;

use rheon_core::{
    Activations, Error, RecordArithmetic, Result,
    ir::{Effect, StateUse, StepShape},
};
use rheon_decoder::{
    ConcatJoin, Copied, DraftLayout, ExactModel, Gated, Layout, Model, NoTokens, ProductsOf, Table,
    Uses, Work,
};
#[cfg(any(test, feature = "testing"))]
use rheon_layers::base::ExactGroupedLinear;
use rheon_layers::{
    attn::ExactLatentAttention, base::ExactLinear, ffn::ExactFeedForward,
    residual::HyperConnections, ssm::ExactDeltaAttention,
};
use rheon_mixers::{Either, Or};
use rheon_states::{
    Both, Paired, Pairing, Pooled, PooledParams, Recurrent, RecurrentParams, Rows, RowsParams,
    States, StatesCheckpoint,
};

#[cfg(any(test, feature = "testing"))]
use crate::mixers::ByParts;
use crate::{
    AttentionKind, Choices, Config, FeedForwardKind, GlmExperts as _, Parts,
    mixers::{Delta, Latent},
    model::Quant,
};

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
/// hyper-connections; with guessing on, a layer that guesses after them, of plain residuals, fed every row merged. Its latent attention
/// is `L`'s.
pub struct Glm<P, L = Latent>(PhantomData<fn() -> (P, L)>);

impl<P: Parts, L: 'static> Model for Glm<P, L> {
    type Config = Config;
    type Quant = Quant<P>;
    type Mixer = Either<Delta, L>;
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
        config.validate()?;
        let mut layout = Vec::with_capacity(2 * config.layers.len());
        for (layer, &(_, feed)) in config.layers.iter().enumerate() {
            let layer = number(layer)?;
            layout.push(Work::Mixer(writes(layer)));
            layout.push(feed_part(config, layer, feed));
        }
        Ok(layout)
    }

    /// The first of the layers that guess, if guessing is on: latent attention over pairs, then its experts.
    fn draft(config: &Config) -> Result<Option<DraftLayout>> {
        if !config.guessing {
            return Ok(None);
        }
        let feed = match config.drafts[..] {
            [(AttentionKind::Latent, feed)] => feed,
            [] => {
                return Err(Error::InvalidConfig(
                    "guessing without layers that guess".into(),
                ));
            }
            [(AttentionKind::Delta, _)] => {
                return Err(Error::Unsupported("guessing with delta attention"));
            }
            _ => return Err(Error::Unsupported("more than one layer that guesses")),
        };
        let own = number(config.layers.len())?;
        Ok(Some(DraftLayout {
            parts: vec![Work::Mixer(writes(own)), feed_part(config, own, feed)],
            waiting: number(config.layers.len() + 1)?,
        }))
    }

    fn ends(config: &Config) -> &[u32] {
        &config.ends
    }

    /// As [`Choices`] has them for the step's shape.
    fn arithmetic(config: &Config, shape: StepShape, of: ProductsOf) -> RecordArithmetic {
        let choices = Choices::new(config, shape);
        match of {
            ProductsOf::Feed(part) => choices.feed_forward(usize::from(part / 2)).into(),
            ProductsOf::Experts(_) => P::Experts::arithmetic(choices.experts()),
            ProductsOf::Join => [choices.join()].into(),
        }
    }
}

/// Its attention, dense layers, ends and join give each row alone where the backend's do.
impl<B, P> ExactModel<B> for Glm<P>
where
    P: Parts,
    B: ExactLinear<Quant<P>>
        + ExactFeedForward<Quant<P>>
        + ExactDeltaAttention<Quant<P>>
        + ExactLatentAttention<Quant<P>>,
{
}

/// The same, its latent attention by parts: its products give each row alone where the backend's do, and its other parts promise it.
#[cfg(any(test, feature = "testing"))]
impl<B, P> ExactModel<B> for Glm<P, ByParts>
where
    P: Parts,
    B: ExactLinear<Quant<P>>
        + ExactGroupedLinear<Quant<P>>
        + ExactFeedForward<Quant<P>>
        + ExactDeltaAttention<Quant<P>>,
{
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
    u16::try_from(layer).map_err(|_| Error::InvalidConfig("too many layers".into()))
}
