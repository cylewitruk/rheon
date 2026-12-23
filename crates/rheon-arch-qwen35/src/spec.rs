//! Qwen3.5 as a spec: its layers' mixers of two kinds, then routed experts with a shared one beside them, under the names its checkpoints
//! give them.

use std::sync::Arc;

use rheon_core::{
    CombineOrder, Error, ExpertCatalog, ExpertStore, QuantFormat, Result, TensorSource,
};
use rheon_decoder::{
    Copied, Gated, NoDraft, NoTokens, Scaled, Table, part_number,
    spec::{
        AttentionSpec, Built, Composed, ExpertsSpec, GateUp, GatedGroupedSpec, GatedSpec,
        HeadSizes, Name, OfScoresSpec, PlainSpec, RmsHeadsSpec, RouteSpec, RoutedExperts,
        RouterSpec, RoutesSpec, Spec, TableSpec, build_with,
    },
};
use rheon_experts::Home;
use rheon_layers::{
    attn::{Attend, Frequencies, Rotate, sources::All},
    base::{Add, BiasedLinear, CopyRows, Elementwise, Embedding, RmsNormOnce},
    ffn::{FeedForward, SwigluArithmetic},
    moe::{MoeBlock, Normalize, RouteSteps, Swiglu},
    residual::{NormRounding, Plain, Residual},
    ssm::GatedDelta,
};
use rheon_mixers::Or;

use crate::{Config, Experts, LayerKind, Mixer, Route, delta, names, shared};

/// Qwen3.5's pieces: gated delta attention or attention over all rows, routed experts with a shared one scaled by its gate beside
/// them, plain residuals rounded once, and table ends.
pub type Qwen35Choices = Composed<
    Mixer,
    Scaled<Gated>,
    Plain,
    Table<Copied>,
    NoTokens,
    NoDraft,
    RoutedExperts<Swiglu, Route>,
>;

/// A Qwen3.5 with experts on backend `B`, with weights in format `Q`, whose experts come from store `S`, built of its spec.
pub type Qwen35<B, Q, S> = Built<Qwen35Choices, B, Q, S>;

/// Qwen3.5 of `config`, its tensors where `home` says. When the ends are tied, the head is the embedding, whatever else is stored.
/// Fails for settings that don't make sense together ([`Config::validate`]), or for more layers than the decoder numbers parts for.
pub fn spec(c: &Config, home: Home) -> Result<Spec<Qwen35Choices>> {
    c.validate()?;
    // Two parts a layer, each numbered by the decoder.
    let parts = c.layers.len().checked_mul(2);
    let parts = parts.ok_or_else(|| Error::InvalidConfig(format!("{} layers", c.layers.len())))?;
    if let Some(last) = parts.checked_sub(1) {
        part_number(last)?;
    }

    // Each kind of mixer's description, the experts' and the shared one's: the same for every layer.
    let recurrent = Or::First(delta(&c.delta));
    let attending = Or::Second(attention(c));
    let experts = experts(c.inner);
    let beside = shared(c.shared);

    // Tied ends name the embedding for both, so that a head stored beside it isn't read.
    let embedding = Name::under("embed_tokens");
    let head = if c.tied {
        embedding.clone()
    } else {
        Name::root(home.head)
    };
    // Each layer's mixer, of its kind, and its name.
    let mut mixers = c.layers.iter().map(|kind| match kind {
        LayerKind::Delta => (recurrent.clone(), "linear_attn"),
        LayerKind::Full => (attending.clone(), "self_attn"),
    });

    let spec = Spec::new(c.hidden)
        .rows(c.dtype)
        .routes(routes(c.experts, c.top, Normalize::Always))
        .joins(PlainSpec {
            eps: c.norm_eps,
            rounding: NormRounding::Once,
        })
        .ends(TableSpec {
            vocab: c.vocab,
            logits: None,
            embedding,
            head,
            tied: c.tied,
        })
        // Each layer's mixer, then its experts and the shared one beside them. There are as many mixers as layers.
        .layers(c.layers.len(), |layer| {
            let Some((mixer, under)) = mixers.next() else {
                return;
            };
            layer.mixer(mixer, under).after("input_layernorm");
            layer
                .experts(experts.clone(), "mlp")
                .beside(beside.clone(), "mlp")
                .after("post_attention_layernorm");
        })
        .last("norm")
        .stops(&c.ends);

    // `within` joins names to the prefix with a dot of its own; a checkpoint whose names start at the root has none.
    let prefix = home.prefix.strip_suffix('.').unwrap_or(home.prefix);
    Ok(if prefix.is_empty() {
        spec
    } else {
        spec.within(prefix)
    })
}

/// The routed experts of a checkpoint, whose tensors `source` names as [`stacks`](crate::stacks) does. Reads only their descriptors.
pub fn catalog<Q: QuantFormat>(
    config: &Config,
    format: &Q,
    source: &impl TensorSource,
) -> Result<ExpertCatalog<Experts<Q>>> {
    let resolved = spec(config, names::<Q>(source)?)?.resolve()?;
    let mut catalog = ExpertCatalog::default();
    for (names, params) in resolved.experts()? {
        catalog.add(format, source, names.layer, params, &names.experts)?;
    }
    Ok(catalog)
}

/// Reads a model of `config` from `source`, whose matrices are stored in `format`, and whose experts, of `catalog`, come from `store`.
/// `source` names experts' tensors as [`stacks`](crate::stacks) does. Norms are read as they are applied (MLX's converter stores
/// `1 + w`).
pub fn load<B, Q, S>(
    backend: Arc<B>,
    config: &Config,
    format: &Q,
    source: &impl TensorSource,
    catalog: Arc<ExpertCatalog<Experts<Q>>>,
    store: S,
) -> Result<Qwen35<B, Q, S>>
where
    B: GatedDelta<Q>
        + Attend<All>
        + Rotate
        + BiasedLinear<Q>
        + CopyRows
        + Elementwise
        + RmsNormOnce
        + Embedding<Q>
        + FeedForward<Q>
        + RouteSteps
        + MoeBlock<Swiglu, Q>
        + Add
        + Residual<Plain>,
    Q: QuantFormat,
    S: ExpertStore<B> + Send + Sync + 'static,
{
    let resolved = spec(config, names::<Q>(source)?)?.resolve()?;
    build_with(resolved, backend, format, source, (catalog, store))
}

/// Attention over all rows: gated keys, norms of query and key heads, and heads that turn in part.
fn attention(c: &Config) -> AttentionSpec<GatedGroupedSpec, (), (), RmsHeadsSpec, Frequencies> {
    let a = &c.attend;
    AttentionSpec {
        heads: HeadSizes {
            heads: a.heads,
            key_heads: a.key_heads,
            key: a.key,
            value: a.value,
            scale: a.scale,
        },
        shift: 0,
        keys: GatedGroupedSpec::default(),
        reading: (),
        combine: (),
        norms: RmsHeadsSpec::new(c.norm_eps),
        rotation: c.frequencies,
    }
}

/// Routed experts `inner` wide inside, stored stacked, as the authors' code computes them: their router, `gate`, rounded to the rows'
/// type, as a checkpoint of the authors' holds it.
pub fn experts(inner: usize) -> ExpertsSpec<GatedSpec> {
    ExpertsSpec {
        router: RouterSpec {
            rounded: true,
            ..RouterSpec::default()
        },
        ..ExpertsSpec::new(GatedSpec {
            gate_up: GateUp::Stacked,
            ..GatedSpec::new(inner, SwigluArithmetic::DEFAULT)
        })
    }
}

/// How rows are routed to `top` of `experts`, as the authors' code rounds it: a softmax of logits of the rows' type and the best, whose
/// weights are divided by their sum as `normalize` says and rounded to the rows' type.
pub const fn routes(
    experts: usize,
    top: usize,
    normalize: Normalize,
) -> RoutesSpec<RouteSpec<OfScoresSpec>> {
    RoutesSpec {
        experts,
        top,
        route: RouteSpec {
            rounded: true,
            order: CombineOrder::ExpertId,
            weigh: OfScoresSpec {
                normalize,
                epsilon: 0.0,
                scale: 1.0,
                rounded: true,
            },
            pick: (),
        },
    }
}
