//! The model's pieces, and the names of its tensors.

use rheon_core::{Error, Profile, QuantFormat, Result, Set, TensorSource};
use rheon_decoder::spec::{GatedDeltaNames, GatedDeltaSpec, GatedSpec, ScaledSpec};
use rheon_experts::{Home, Stacks};
use rheon_layers::{
    attn::sources::All,
    ffn::SwigluArithmetic,
    moe::{Best, OfScores, Own, Parted, Swiglu},
    ssm::{GatedDeltaArithmetic, GatedDeltaParams},
};
use rheon_mixers::{Attention, Either, GatedDelta, GatedGrouped, PartialRotary, RmsHeads};

/// Finding the input embedding in a Qwen checkpoint.
#[derive(Debug, thiserror::Error)]
pub enum EmbeddingError {
    /// No supported home has an embedding.
    #[error("no embedding of a Qwen")]
    Missing,
}

/// Attention over all rows: a gate on its output, norms of query and key heads, and heads that turn in part.
pub type FullAttention =
    Attention<GatedGrouped, All, rheon_layers::attn::Softmax, RmsHeads, PartialRotary>;

/// What reads the past: gated delta attention, or attention over all rows.
pub type TokenMixer = Either<GatedDelta, FullAttention>;

/// The routed experts of a layer, in format `Q`.
pub type Experts<Q> = Set<Swiglu, Q, Own>;

/// How rows are routed, as the authors' code does: a softmax of all logits and the best, whose weights are divided by their sum.
pub type Route = Parted<rheon_layers::moe::Softmax, Best, OfScores>;

/// Where `source` keeps the text model's tensors and its head, of those that a Qwen of this family may ([`Home::USUAL`]): where its
/// embedding is, as format `Q` stores it.
pub fn names<Q: QuantFormat>(source: &impl TensorSource) -> Result<Home> {
    (Home::USUAL.into_iter())
        .find(|home| Q::held(source, &format!("{}embed_tokens", home.prefix)).is_some())
        .ok_or_else(|| Error::request(EmbeddingError::Missing))
}

/// Experts whose tensors are stacked: each layer's `mlp.switch_mlp` holds those of all of its `mlp.experts`. Wrap a checkpoint's tensors
/// in [`Stacked`](rheon_experts::Stacked) with these before reading its experts.
pub fn stacks() -> Stacks {
    Stacks::new("experts", "switch_mlp")
}

/// Gated delta attention of the sizes of `params`, as the authors' code rounds it, its tensors named as theirs.
pub fn delta(params: &GatedDeltaParams) -> GatedDeltaSpec {
    GatedDeltaSpec {
        key_heads: params.key_heads,
        value_heads: params.value_heads,
        key_dim: params.key_dim,
        value_dim: params.value_dim,
        taps: params.taps,
        norm_eps: params.norm_eps,
        gate: params.gate,
        arithmetic: GatedDeltaArithmetic {
            profile: Profile::Native,
            ..GatedDeltaArithmetic::default()
        },
        names: GatedDeltaNames::default(),
    }
}

/// The shared expert, `inner` wide inside, scaled by its gate: `shared_expert` and `shared_expert_gate` under a layer's feed.
pub fn shared(inner: usize) -> ScaledSpec<GatedSpec> {
    ScaledSpec {
        feed: GatedSpec::new(inner, SwigluArithmetic::DEFAULT),
        under: "shared_expert".into(),
        gate: "shared_expert_gate".into(),
    }
}
