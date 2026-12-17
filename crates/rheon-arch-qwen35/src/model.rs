//! The model's pieces, and the names of its tensors.

use rheon_core::{
    CombineOrder, DType, Error, Expert as _, LayerNames, Profile, QuantFormat, Result, Set,
    TensorSource,
};
use rheon_decoder::spec::{GatedDeltaNames, GatedDeltaSpec, GatedSpec, ScaledSpec};
use rheon_experts::{Home, Stacks};
use rheon_layers::{
    attn::sources::All,
    base::{Linear, Loader},
    ffn::{SwigluArithmetic, SwigluParams},
    moe::{
        Best, Normalize, OfScores, OfScoresParams, Own, Parted, PartedParams, PartedWeights,
        Swiglu, router_values,
    },
    ssm::{GatedDeltaArithmetic, GatedDeltaParams},
};
use rheon_mixers::{Attention, Either, GatedDelta, GatedGrouped, PartialRotary, RmsHeads};

/// Attention over all rows: a gate on its output, norms of query and key heads, and heads that turn in part.
pub type FullAttention =
    Attention<GatedGrouped, All, rheon_layers::attn::Softmax, RmsHeads, PartialRotary>;

/// What reads the past: gated delta attention, or attention over all rows.
pub type Mixer = Either<GatedDelta, FullAttention>;

/// The routed experts of a layer, in format `Q`.
pub type Experts<Q> = Set<Swiglu, Q, Own>;

/// How rows are routed, as the authors' code does: a softmax of all logits and the best, whose weights are divided by their sum.
pub type Route = Parted<rheon_layers::moe::Softmax, Best, OfScores>;

/// Where `source` keeps the text model's tensors and its head, of those that a Qwen of this family may ([`Home::USUAL`]): where its
/// embedding is, as format `Q` stores it.
pub fn names<Q: QuantFormat>(source: &impl TensorSource) -> Result<Home> {
    (Home::USUAL.into_iter())
        .find(|home| Q::held(source, &format!("{}embed_tokens", home.prefix)).is_some())
        .ok_or_else(|| Error::InvalidConfig("no embedding of a Qwen".into()))
}

/// Experts whose tensors are stacked: each layer's `mlp.switch_mlp` holds those of all of its `mlp.experts`. Wrap a checkpoint's tensors
/// in [`Stacked`](rheon_experts::Stacked) with these before reading its experts.
pub fn stacks() -> Stacks {
    Stacks::new("experts", "switch_mlp")
}

/// The matrices of the routed experts of `layers` layers of `experts` each, of settings `params`, whose tensors are named after
/// `prefix`.
pub fn expert_names_of(
    prefix: &str,
    layers: usize,
    experts: usize,
    params: &SwigluParams,
) -> Result<Vec<LayerNames>> {
    (0..layers)
        .map(|layer| {
            let at =
                u16::try_from(layer).map_err(|_| Error::InvalidConfig("too many layers".into()))?;
            let experts = (0..experts)
                .map(|e| {
                    ["gate", "up", "down"]
                        .map(|part| format!("{prefix}layers.{layer}.mlp.experts.{e}.{part}_proj"))
                        .into()
                })
                .collect();
            Ok(LayerNames {
                layer: at,
                experts,
                shapes: Swiglu::shapes(params),
                optional: false,
            })
        })
        .collect()
}

/// How a Qwen's rows of type `dtype`, `hidden` wide, are routed to `top` of `experts`, as the authors round it, their weights divided
/// by their sum as `normalize` says.
pub const fn route_of(
    dtype: DType,
    hidden: usize,
    [experts, top]: [usize; 2],
    normalize: Normalize,
) -> PartedParams<OfScoresParams> {
    PartedParams {
        dtype,
        logits: dtype,
        hidden,
        experts,
        top,
        weigh: OfScoresParams {
            normalize,
            epsilon: 0.0,
            scale: 1.0,
            to: Some(dtype),
        },
        order: CombineOrder::ExpertId,
    }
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

/// A layer's router, `[experts, hidden]`, its matrix widened to `f32`: each weight as the model holds it, in its activations' type
/// `dtype`, as a checkpoint of the authors' stores it.
pub fn router<B: Linear<Q>, Q: QuantFormat, T: TensorSource>(
    loader: &Loader<'_, B, Q, T>,
    dtype: DType,
    shape: [usize; 2],
    name: &str,
) -> Result<PartedWeights<B, Vec<f32>>> {
    Ok(PartedWeights {
        matrix: loader.f32s(&router_values(
            loader.format,
            loader.source,
            name,
            shape,
            Some(dtype),
        )?)?,
        bias: None,
        pick: Vec::new(),
        eligible: Vec::new(),
    })
}

/// The shared expert, `inner` wide inside, scaled by its gate: `shared_expert` and `shared_expert_gate` under a layer's feed.
pub fn shared(inner: usize) -> ScaledSpec<GatedSpec> {
    ScaledSpec {
        feed: GatedSpec::new(inner, SwigluArithmetic::DEFAULT),
        under: "shared_expert".into(),
        gate: "shared_expert_gate".into(),
    }
}
