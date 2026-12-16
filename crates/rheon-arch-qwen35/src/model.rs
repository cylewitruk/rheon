//! The model's choices, the names of its tensors, and loading them.

use std::{collections::BTreeMap, marker::PhantomData, sync::Arc};

use rheon_core::{
    Activations, CombineOrder, DType, Error, Expert as _, ExpertCatalog, ExpertStore,
    HostMatrix as _, LayerNames, Profile, QuantFormat, Result, Set, TensorSource,
    ir::{Effect, StateUse},
};
use rheon_decoder::{
    Copied, Decoder, Gated, Layout, Loaded, Model, NoTokens, Part, Routed, Scaled, Table,
    TableParams, TableWeights, Work,
    spec::{
        AttentionSpec, GatedDeltaNames, GatedDeltaSpec, GatedGroupedSpec, GatedSpec, HeadSizes,
        LoadCx, LoadFeed, LoadMixer, RmsHeadsSpec, ScaledSpec,
    },
};
use rheon_experts::{Home, Stacks};
use rheon_layers::{
    attn::{Attend, Frequencies, Rotate, sources::All},
    base::{Add, BiasedLinear, CopyRows, Elementwise, Embedding, Linear, Loader, RmsNormOnce},
    ffn::{FeedForward, SwigluArithmetic, SwigluParams},
    moe::{
        Best, MoeBlock, Normalize, OfScores, OfScoresParams, OnHost, Own, Parted, PartedParams,
        PartedWeights, RouteSteps, Swiglu,
    },
    residual::{NormRounding, Plain, PlainParams, PlainWeights},
    ssm::{GatedDeltaArithmetic, GatedDeltaParams},
};
use rheon_mixers::{Attention, Either, GatedDelta, GatedGrouped, Or, PartialRotary, RmsHeads};

use crate::{Config, LayerKind};

/// Qwen3.5's choices, with weights in format `Q`.
#[derive(Debug)]
pub struct Qwen35Model<Q>(PhantomData<fn() -> Q>);

/// Attention over all rows: a gate on its output, norms of query and key heads, and heads that turn in part.
pub type FullAttention =
    Attention<GatedGrouped, All, rheon_layers::attn::Softmax, RmsHeads, PartialRotary>;

/// What reads the past: gated delta attention, or attention over all rows.
pub type Mixer = Either<GatedDelta, FullAttention>;

/// The routed experts of a layer, in format `Q`.
pub type Experts<Q> = Set<Swiglu, Q, Own>;

/// How rows are routed, as the authors' code does: a softmax of all logits and the best, whose weights are divided by their sum.
pub type Route = Parted<rheon_layers::moe::Softmax, Best, OfScores>;

/// A Qwen3.5 with experts on backend `B`, with weights in format `Q`, whose experts come from store `S` and run on the device by `D`.
pub type Qwen35<B, Q, S, D = OnHost> =
    Decoder<Qwen35Model<Q>, B, Routed<B, Experts<Q>, Route, S, D>>;

impl<Q: QuantFormat> Model for Qwen35Model<Q> {
    type Config = Config;
    type Quant = Q;
    type Mixer = Mixer;
    type Feed = Scaled<Gated>;
    type Tokens = NoTokens;
    type Shortcut = Plain;
    type Ends = Table<Copied>;
    type Join = rheon_decoder::NoDraft;

    /// Its routers read the trunk's rows.
    fn rows(config: &Config) -> Option<Activations> {
        Some(Activations {
            dtype: config.dtype,
            width: config.hidden,
        })
    }

    /// Each layer: what reads the past, with a state of its own, then its experts.
    fn layout(config: &Config) -> Result<Layout> {
        config.validate()?;
        let mut layout = Vec::with_capacity(2 * config.layers.len());
        for layer in 0..config.layers.len() {
            let layer = u16::try_from(layer)
                .map_err(|_| Error::InvalidConfig(format!("{} layers", config.layers.len())))?;
            let used = StateUse {
                state: layer,
                effect: Effect::Writes,
            };
            layout.push(Work::Mixer(used.into()));
            layout.push(Work::Experts(layer, Some(())));
        }
        Ok(layout)
    }

    fn ends(config: &Config) -> &[u32] {
        &config.ends
    }
}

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

/// Settings of a routed expert.
pub const fn expert(config: &Config) -> SwigluParams {
    SwigluParams {
        dtype: config.dtype,
        hidden: config.hidden,
        intermediate: config.inner,
        clamp: None,
        stacked: true,
        arithmetic: SwigluArithmetic::DEFAULT,
    }
}

/// The routed experts of a checkpoint, whose tensors `source` names as [`stacks`] does. Reads only their descriptors.
pub fn catalog<Q: QuantFormat>(
    config: &Config,
    format: &Q,
    source: &impl TensorSource,
) -> Result<ExpertCatalog<Experts<Q>>> {
    config.validate()?;
    catalog_of(
        format,
        source,
        config.layers.len(),
        config.experts,
        expert(config),
    )
}

/// The routed experts of `layers` layers, of `experts` each, of settings `params`, of a Qwen's checkpoint. Reads only their
/// descriptors.
pub fn catalog_of<Q: QuantFormat>(
    format: &Q,
    source: &impl TensorSource,
    layers: usize,
    experts: usize,
    params: SwigluParams,
) -> Result<ExpertCatalog<Experts<Q>>> {
    let Home { prefix, .. } = names::<Q>(source)?;
    let mut catalog = ExpertCatalog::default();
    for layer in expert_names_of(prefix, layers, experts, &params)? {
        catalog.add(format, source, layer.layer, params, &layer.experts)?;
    }
    Ok(catalog)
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

/// How rows are routed: the authors' rounding.
fn route(config: &Config) -> PartedParams<OfScoresParams> {
    route_of(
        config.dtype,
        config.hidden,
        [config.experts, config.top],
        Normalize::Always,
    )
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

/// Reads a model from `source`, whose matrices are stored in `format`, and whose experts, of `catalog`, come from `store`. `source` names
/// experts' tensors as [`stacks`] does. Norms are read as they are applied (MLX's converter stores `1 + w`).
pub fn load<B, Q, S>(
    backend: Arc<B>,
    config: Config,
    format: &Q,
    source: &impl TensorSource,
    catalog: Arc<ExpertCatalog<Experts<Q>>>,
    store: S,
) -> Result<Qwen35<B, Q, S>>
where
    B: rheon_layers::ssm::GatedDelta<Q>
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
        + Add,
    Q: QuantFormat,
    S: ExpertStore<B> + Send + Sync + 'static,
{
    config.validate()?;
    let c = &config;
    let Home { prefix, head } = names::<Q>(source)?;
    let loader = Loader {
        backend: &*backend,
        format,
        source,
    };
    let mut cx = LoadCx::new(loader, c.dtype, c.hidden);
    // Each kind of mixer's description, and the shared expert's: the same for every layer.
    let (recurrent, attending) = (Or::First(delta(&c.delta)), Or::Second(attention(c)));
    let shared_feed = shared(c.shared);

    let mut parts = Vec::with_capacity(2 * c.layers.len());
    let mut states = Vec::with_capacity(c.layers.len());
    let mut routers = BTreeMap::new();
    for (layer, kind) in c.layers.iter().enumerate() {
        let at =
            u16::try_from(layer).map_err(|_| Error::InvalidConfig("too many layers".into()))?;
        let name = format!("{prefix}layers.{layer}");
        let used = StateUse {
            state: at,
            effect: Effect::Writes,
        };
        let (mixer, under) = match kind {
            LayerKind::Delta => (&recurrent, "linear_attn"),
            LayerKind::Full => (&attending, "self_attn"),
        };
        states.extend(LoadMixer::<_, _, Mixer>::states(mixer, &cx, &[used])?);
        let (params, weights) =
            LoadMixer::<_, _, Mixer>::load(mixer, &mut cx, &format!("{name}.{under}"))?;
        let norm = |which: &str| loader.tensor(&format!("{name}.{which}.weight"), &[c.hidden]);
        parts.push(Part::mixer(
            used.into(),
            params,
            weights,
            PlainWeights {
                norm: norm("input_layernorm")?,
            },
        ));

        let mlp = format!("{name}.mlp");
        let gate = format!("{mlp}.gate");
        routers.insert(at, router(&loader, c.dtype, [c.experts, c.hidden], &gate)?);
        let shared = LoadFeed::<_, _, Scaled<Gated>>::load(&shared_feed, &mut cx, &mlp)?;
        parts.push(Part::experts(
            at,
            Some(shared),
            PlainWeights {
                norm: norm("post_attention_layernorm")?,
            },
        ));
    }
    let embedding = Arc::new(loader.matrix(&format!("{prefix}embed_tokens"), c.vocab, c.hidden)?);
    let head = if c.tied {
        Arc::clone(&embedding)
    } else {
        Arc::new(loader.matrix(head, c.vocab, c.hidden)?)
    };
    let model = Loaded {
        states,
        parts,
        shortcut: PlainParams {
            dtype: c.dtype,
            hidden: c.hidden,
            norm_eps: c.norm_eps,
            rounding: NormRounding::Once,
        },
        last: loader.tensor(&format!("{prefix}norm.weight"), &[c.hidden])?,
        ends: (
            TableParams {
                dtype: c.dtype,
                vocab: c.vocab,
                logits: None,
            },
            TableWeights { embedding, head },
        ),
        draft: None,
    };
    let experts = Routed {
        catalog,
        store,
        route: route(c),
        routers,
        routed: OnHost,
    };
    Decoder::with_experts(backend, config, model, experts)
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
            dtype,
            shape,
            name,
        )?)?,
        bias: None,
        pick: Vec::new(),
        eligible: Vec::new(),
    })
}

/// The matrix of [`router`] on the host.
pub fn router_values<Q: QuantFormat>(
    format: &Q,
    source: &impl TensorSource,
    dtype: DType,
    shape: [usize; 2],
    name: &str,
) -> Result<Vec<f32>> {
    let matrix = format.matrix(source, name, Some(shape[1]))?;
    rheon_layers::base::load::check_matrix(name, matrix.shape(), shape)?;
    let values = matrix.values()?.into_iter();
    Ok(values.map(|w| dtype.round(w)).collect())
}

/// The shared expert, `inner` wide inside, scaled by its gate: `shared_expert` and `shared_expert_gate` under a layer's feed.
pub fn shared(inner: usize) -> ScaledSpec<GatedSpec> {
    ScaledSpec {
        feed: GatedSpec::new(inner, SwigluArithmetic::DEFAULT),
        under: "shared_expert".into(),
        gate: "shared_expert_gate".into(),
    }
}

/// The type a checkpoint's activations are in, if its settings don't say: that of its last norm.
pub fn stored<Q: QuantFormat>(source: &impl TensorSource) -> Result<DType> {
    let Home { prefix, .. } = names::<Q>(source)?;
    Ok(source
        .require(&format!("{prefix}norm.weight"))?
        .desc()
        .dtype)
}
