//! GLM-5 as a spec: hyper-connected layers of delta or latent attention, each followed by a dense layer or routed experts beside shared
//! ones; a layer that guesses, joined by two rows side by side, where the config guesses; under the names its checkpoints give them.

use std::collections::BTreeMap;

use rheon_core::{Expert, ExpertCatalog, QuantFormat, Result, Set, TensorSource};
use rheon_decoder::{
    ConcatJoin, Copied, Gated, NoTokens, Table, part_number,
    spec::{
        Built, Composed, ConcatJoinSpec, Desc, Describe, DescribesExpert, ExpertsSpec, GateUp,
        GatedSpec, HyperSpec, Layer, Name, OfScoresSpec, RouteSpec, RoutedExperts, RouterSpec,
        RoutesSpec, Spec, TableSpec,
    },
};
use rheon_experts::Home;
use rheon_layers::{
    ffn::SwigluArithmetic,
    moe::{Fused, OnHost, Own, ROUTER_EPSILON, Swiglu},
    residual::HyperConnections,
};
use rheon_mixers::Either;

use crate::{
    Choices, Config, ConfigError, FeedForwardKind, HOME,
    glm::{draft_feed, number},
    mixers::{self, Delta, Latent},
};

/// How its rows are routed by default: by the backend's own router, finished on the device.
pub type Route = Fused;

/// GLM-5's pieces: delta or latent attention, a gated feed, hyper-connections, table ends and a join of two rows side by side; routed
/// experts of kind `K`, routed by `R`, run as `W` says where routes stay on the device and as `E` says of their records.
pub type Glm5Choices<R = Route, W = OnHost, K = Swiglu, E = Own> = Composed<
    Either<Delta, Latent>,
    Gated,
    HyperConnections,
    Table<Copied>,
    NoTokens,
    ConcatJoin,
    RoutedExperts<K, R, W, E>,
>;

/// GLM-5 of choices `C` on backend `B`, with weights in format `Q`, whose routed experts come from store `S`, built of its spec.
///
/// With its own choices, it is exact on the CPU:
///
/// ```
/// use rheon_arch_glm5::spec::Glm5;
/// use rheon_backend_cpu::Backend;
/// use rheon_core::{Dense, capability::ExactOn};
/// use rheon_experts::Resident;
///
/// fn exact<A: ExactOn<Backend>>() {}
/// exact::<Glm5<Backend, Dense, Resident<Backend>>>();
/// ```
///
/// Routed by a route that the CPU runs but that claims nothing, it isn't:
///
/// ```compile_fail,E0277
/// use rheon_arch_glm5::spec::{Glm5, Glm5Choices};
/// use rheon_backend_cpu::Backend;
/// use rheon_core::{Dense, capability::ExactOn};
/// use rheon_experts::Resident;
/// use rheon_layers::moe::{Best, OfScores, Parted, RoundedSoftmax};
///
/// type Rounding = Glm5Choices<Parted<RoundedSoftmax, Best, OfScores>>;
///
/// fn exact<A: ExactOn<Backend>>() {}
/// exact::<Glm5<Backend, Dense, Resident<Backend>, Rounding>>();
/// ```
pub type Glm5<B, Q, S, C = Glm5Choices> = Built<C, B, Q, S>;

/// Its hyper-connections. A sublayer `attn` or `ffn` enters by `hc_{}_{fn,base,scale}` beside it, and by its own norm:
/// `input_layernorm` and `post_attention_layernorm`.
pub fn hyper(c: &Config) -> HyperSpec {
    let norms = [
        ("attn", "input_layernorm"),
        ("ffn", "post_attention_layernorm"),
    ];
    HyperSpec {
        norms: BTreeMap::from(norms.map(|(entry, norm)| (entry.into(), norm.into()))),
        ..HyperSpec::new(c.streams, c.rounds, c.norm_eps, c.mix_eps)
    }
}

/// The feed of a layer of kind `kind`: a dense layer, or the shared experts, as wide as all of them, if it has any.
pub fn feed(c: &Config, kind: FeedForwardKind) -> Option<GatedSpec> {
    let intermediate = match kind {
        FeedForwardKind::Dense => c.intermediate,
        FeedForwardKind::Experts if c.shared_experts == 0 => return None,
        FeedForwardKind::Experts => c.expert_intermediate * c.shared_experts,
    };
    Some(gated(c, intermediate))
}

/// Its routed experts: each a SwiGLU whose gate and up are apart, `gate_proj`, `up_proj` and `down_proj` under `experts.{e}`, its
/// products using the profile's weights; routed by `gate`, which picks by its `e_score_correction_bias` too.
pub fn experts(c: &Config) -> ExpertsSpec<GatedSpec> {
    let expert = GatedSpec {
        gate_up: GateUp::Apart,
        ..gated(c, c.expert_intermediate)
    };
    ExpertsSpec {
        router: RouterSpec {
            pick: Some("e_score_correction_bias".into()),
            ..RouterSpec::default()
        },
        ..ExpertsSpec::new(expert)
    }
}

/// How its rows are routed: by logits and weights of `f32`, the weights divided by their sum as its router normalizes in its profile,
/// plus the fused route's epsilon, then scaled; the picks added up in its router's order.
pub fn route(c: &Config) -> RouteSpec<OfScoresSpec> {
    let r = &c.router;
    RouteSpec {
        rounded: false,
        order: r.order,
        weigh: OfScoresSpec {
            normalize: r.normalize,
            epsilon: ROUTER_EPSILON,
            scale: r.scale,
            rounded: false,
        },
        pick: (),
    }
}

/// The model of `c`, its tensors where `home` says, of its own experts and route: its layer that guesses runs where `c` guesses
/// ([`spec_of`]).
pub fn spec(c: &Config, home: Home) -> Result<Spec<Glm5Choices>> {
    spec_of::<Swiglu, Route>(c, home, experts(c), route(c))
}

/// The model of `c` without guessing, its tensors where `home` says: the experts of each layer that guesses declared for their records
/// alone, and nothing else of such a layer described or checked, whatever its kind. What a migration takes.
pub fn records(c: &Config, home: Home) -> Result<Spec<Glm5Choices>> {
    let trunk = Config {
        guessing: false,
        ..c.clone()
    };
    spec(&trunk, home)
}

/// The routed experts of a checkpoint, whose tensors `source` names as the authors do, with gaps for those it lacks: those of the
/// layers that guess too, which it may lack ([`records`]). Reads only their descriptors.
pub fn catalog<Q: QuantFormat>(
    c: &Config,
    format: &Q,
    source: &impl TensorSource,
) -> Result<ExpertCatalog<Set<Swiglu, Q, Own>>> {
    let experts = records(c, HOME)?.resolve()?.experts()?;
    ExpertCatalog::held(
        format,
        source,
        (experts.iter()).map(|(names, params)| (names, *params)),
    )
}

/// The model of `c`, its tensors where `home` says, its routed experts described by `experts` and routed as `route` describes:
/// layer `n`'s attention, part `2n`, then its dense layer or experts, part `2n + 1`, the experts numbered as the layer is; where `c`
/// guesses, a layer that guesses after them; where it doesn't, the experts of each layer that guesses, declared for their records
/// alone and numbered as the layer is. A checkpoint may lack a layer that guesses' experts, which one that runs needs. Other ways to
/// run come by [`Spec::chosen`]. Fails for settings that don't make sense together ([`Config::validate`]), or for guessing without
/// one layer that guesses, of latent attention.
pub fn spec_of<K, R>(
    c: &Config,
    home: Home,
    experts: ExpertsSpec<Desc<K>>,
    route: Desc<R>,
) -> Result<Spec<Glm5Choices<R, OnHost, K>>>
where
    K: Expert + Describe,
    Desc<K>: DescribesExpert<K> + Clone,
    R: Describe,
{
    c.validate().map_err(ConfigError::into_execution)?;
    let drafted = draft_feed(c)?;
    let layers = c.layers.len();
    let attended = layers + usize::from(drafted.is_some());

    // Every part the decoder numbers fits, and each layer's attention is described, before anything is declared.
    if let Some(last) = (2 * attended).checked_sub(1) {
        part_number(last)?;
    }
    let mut attention = (0..attended)
        .map(|layer| mixers::attention(c, layer))
        .collect::<Result<Vec<_>>>()?
        .into_iter();
    let mut feeds = c.layers.iter().map(|&(_, feed)| feed);

    let mut spec = Spec::new(c.hidden)
        .rows(c.dtype)
        .routes(RoutesSpec {
            experts: c.router.experts,
            top: c.router.top,
            route,
        })
        .joins(hyper(c))
        .ends(TableSpec {
            vocab: c.vocab,
            logits: None,
            embedding: Name::under("embed_tokens"),
            head: Name::root(home.head),
            tied: false,
        })
        .layers(layers, |layer| {
            let (Some(mixer), Some(feed)) = (attention.next(), feeds.next()) else {
                return;
            };
            layer.token_mixer(mixer, "self_attn").after("attn");
            follows(layer, c, feed, &experts).after("ffn");
        })
        .last("norm")
        .stops(&c.ends);

    // Where it guesses, the layer that guesses, after the trunk's layers, of plain residuals entering by its norms, and its own norm
    // before the head; else the experts of each layer that guesses, for their records alone.
    let optional = ExpertsSpec {
        optional: true,
        ..experts
    };
    if let (Some(feed), Some(mixer)) = (drafted, attention.next()) {
        let join = ConcatJoinSpec {
            weights: Choices::new(c).join(),
            ..ConcatJoinSpec::new(c.norm_eps)
        };
        let name = Name::under(&format!("layers.{layers}"));
        spec = spec.draft(join, name, |draft| {
            draft.layer("", |layer| {
                layer
                    .token_mixer(mixer, "self_attn")
                    .after("input_layernorm");
                follows(layer, c, feed, &optional).after("post_attention_layernorm");
            });
            draft.last("shared_head.norm");
        });
    } else {
        let routed = (layers..).zip(&c.drafts);
        for (n, _) in routed.filter(|(_, (_, feed))| *feed == FeedForwardKind::Experts) {
            let name = Name::under(&format!("layers.{n}.mlp"));
            spec.declare_records(optional.clone(), name, number(n)?);
        }
    }

    // `within` joins names to the prefix with a dot of its own; a checkpoint whose names start at the root has none.
    let prefix = home.prefix.strip_suffix('.').unwrap_or(home.prefix);
    Ok(if prefix.is_empty() {
        spec
    } else {
        spec.within(prefix)
    })
}

/// Declares what follows `layer`'s attention, of `kind`, under `mlp`: a dense layer, or `experts` with the shared experts beside them
/// where the model has any.
fn follows<'a, 's, K, R>(
    layer: &'a mut Layer<'s, Glm5Choices<R, OnHost, K>>,
    c: &Config,
    kind: FeedForwardKind,
    experts: &ExpertsSpec<Desc<K>>,
) -> &'a mut Layer<'s, Glm5Choices<R, OnHost, K>>
where
    K: Expert + Describe,
    Desc<K>: DescribesExpert<K> + Clone,
    R: Describe,
{
    match kind {
        FeedForwardKind::Dense => layer.feed(gated(c, c.intermediate), "mlp"),
        FeedForwardKind::Experts => {
            layer.experts(experts.clone(), "mlp");
            match feed(c, kind) {
                Some(shared) => layer.beside(shared, "mlp.shared_experts"),
                None => layer,
            }
        }
    }
}

/// A SwiGLU of the model, `intermediate` wide. Its gate and up are stacked where the checkpoint stores them in one layout, as the
/// authors' code stacks them; its products use the profile's weights.
fn gated(c: &Config, intermediate: usize) -> GatedSpec {
    // The profile chooses one kind of weights for every product of a feed.
    let weights = Choices::new(c).swiglu().gate;
    GatedSpec {
        clamp: c.clamp,
        gate_up: GateUp::AsLaidOut,
        weights,
        ..GatedSpec::new(intermediate, SwigluArithmetic::DEFAULT)
    }
}
