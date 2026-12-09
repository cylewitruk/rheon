//! The model's choices, the names of its tensors, and loading them.

use std::{collections::BTreeMap, marker::PhantomData, sync::Arc};

use rheon_core::{
    Backend, CombineOrder, DType, Error, ExpertCatalog, ExpertStore, HostMatrix as _, LayerNames,
    Profile, QuantFormat, Result, Set, TensorSource,
    ir::{Effect, StateUse},
};
use rheon_decoder::{
    Copied, Decoder, Gated, GatedWeights, Layout, Loaded, Model, NoTokens, Part, Routed, Scaled,
    ScaledParams, ScaledWeights, Table, TableParams, TableWeights, Work,
};
use rheon_experts::Stacks;
use rheon_layers_attn::{Attend, AttendParams, Rotate, sources::All};
use rheon_layers_base::{
    Add, BiasedLinear, CopyRows, Elementwise, Embedding, Linear, Loader, Product, RmsNormOnce,
};
use rheon_layers_ffn::{FeedForward, SwigluArithmetic, SwigluParams, SwigluWeights};
use rheon_layers_moe::{
    Best, MoeBlock, Normalize, OfScores, OfScoresParams, OnHost, Own, Parted, PartedParams,
    PartedWeights, RouteSteps, Swiglu,
};
use rheon_layers_residual::{NormRounding, Plain, PlainParams, PlainWeights};
use rheon_layers_ssm::{GatedDeltaArithmetic, GatedDeltaParams, GatedDeltaWeights};
use rheon_mixers::{
    Attention, AttentionParams, AttentionWeights, Either, GatedDelta, GatedDeltaLayer,
    GatedGrouped, GatedGroupedWeights, Grouped, GroupedWeights, Or, PartialRotary, RmsHeads,
    RmsHeadsWeights,
};

use crate::{Config, LayerKind};

/// Qwen3.5's choices, with weights in format `Q`.
#[derive(Debug)]
pub struct Qwen35Model<Q>(PhantomData<fn() -> Q>);

/// Attention over all rows: a gate on its output, norms of query and key heads, and heads that turn in part.
pub type FullAttention =
    Attention<GatedGrouped, All, rheon_layers_attn::Softmax, RmsHeads, PartialRotary>;

/// The routed experts of a layer, in format `Q`.
pub type Experts<Q> = Set<Swiglu, Q, Own>;

/// How rows are routed, as the authors' code does: a softmax of all logits and the best, whose weights are divided by their sum.
pub type Route = Parted<rheon_layers_moe::Softmax, Best, OfScores>;

/// A Qwen3.5 with experts on backend `B`, with weights in format `Q`, whose experts come from store `S` and run on the device by `D`.
pub type Qwen35<B, Q, S, D = OnHost> =
    Decoder<Qwen35Model<Q>, B, Routed<B, Experts<Q>, Route, S, D>>;

impl<Q: QuantFormat> Model for Qwen35Model<Q> {
    type Config = Config;
    type Quant = Q;
    type Mixer = Either<GatedDelta, FullAttention>;
    type Feed = Scaled<Gated>;
    type Tokens = NoTokens;
    type Shortcut = Plain;
    type Ends = Table<Copied>;
    type Join = rheon_decoder::NoDraft;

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

/// Weights of attention over all rows.
type FullWeights<M, B> = AttentionWeights<
    GatedGroupedWeights<M, B>,
    (),
    RmsHeadsWeights<B>,
    Arc<<B as Backend>::Buffer>,
>;

/// Settings and weights of the shared expert, scaled by its gate.
pub type Shared<M, B> = (
    ScaledParams<SwigluParams>,
    ScaledWeights<GatedWeights<M, B>, M>,
);

/// Where a checkpoint keeps the text model's tensors, and its head: as MLX's converter names them, as the authors' do, or as a
/// model of text alone does.
const NAMES: [(&str, &str); 3] = [
    ("language_model.model.", "language_model.lm_head"),
    ("model.language_model.", "lm_head"),
    ("model.", "lm_head"),
];

/// The prefix of the text model's tensors in `source`, and the name of its head, wherever a Qwen of this family keeps them.
pub fn names(source: &impl TensorSource) -> Result<(&'static str, &'static str)> {
    let has = |prefix: &str| {
        source
            .tensor(&format!("{prefix}embed_tokens.weight"))
            .is_some()
    };
    NAMES
        .into_iter()
        .find(|(prefix, _)| has(prefix))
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
    let (prefix, _) = names(source)?;
    let mut catalog = ExpertCatalog::default();
    for layer in expert_names_of(prefix, layers, experts)? {
        catalog.add(format, source, layer.layer, params, &layer.experts)?;
    }
    Ok(catalog)
}

/// The matrices of the routed experts of `layers` layers of `experts` each, whose tensors are named after `prefix`.
pub fn expert_names_of(prefix: &str, layers: usize, experts: usize) -> Result<Vec<LayerNames>> {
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
    B: rheon_layers_ssm::GatedDelta<Q>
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
    let (prefix, head) = names(source)?;
    let loader = Loader {
        backend: &*backend,
        format,
        source,
    };
    let table = Arc::new(loader.f32s(&c.frequencies.table())?);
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
        let (state, params, weights) = match kind {
            LayerKind::Delta => {
                let layer = delta_layer(c.delta);
                let weights = delta(&loader, &c.delta, &format!("{name}.linear_attn"))?;
                (
                    Or::First(layer.state()?),
                    Or::First(layer),
                    Or::First(weights),
                )
            }
            LayerKind::Full => {
                let weights = attention(&loader, c, &format!("{name}.self_attn"), &table)?;
                let params = AttentionParams {
                    hidden: c.hidden,
                    attend: c.attend,
                    reading: (),
                    combine: (),
                    norms: c.norm_eps,
                    rotation: c.frequencies.dim,
                    shift: 0,
                };
                let state = Grouped::state(&c.attend, None)?;
                (Or::Second(state), Or::Second(params), Or::Second(weights))
            }
        };
        states.push(state);
        let norm = |which: &str| loader.tensor(&format!("{name}.{which}.weight"), &[c.hidden]);
        parts.push(Part {
            work: Work::Mixer((used.into(), params, weights)),
            shortcut: Some(PlainWeights {
                norm: norm("input_layernorm")?,
            }),
        });
        let mlp = format!("{name}.mlp");
        let gate = format!("{mlp}.gate");
        routers.insert(at, router(&loader, c.dtype, [c.experts, c.hidden], &gate)?);
        parts.push(Part {
            work: Work::Experts(
                at,
                Some(shared(&loader, c.dtype, [c.hidden, c.shared], &mlp)?),
            ),
            shortcut: Some(PlainWeights {
                norm: norm("post_attention_layernorm")?,
            }),
        });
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

/// A gated delta layer of settings `params`, as the authors' code rounds it.
pub fn delta_layer(params: GatedDeltaParams) -> GatedDeltaLayer {
    GatedDeltaLayer {
        params,
        arithmetic: GatedDeltaArithmetic {
            profile: Profile::Native,
            ..GatedDeltaArithmetic::default()
        },
    }
}

/// Gated delta attention's weights, of a layer of settings `p`. The convolution is stored `[channels, taps, 1]`; the output norm's
/// weight as it is applied.
pub fn delta<B: Linear<Q>, Q: QuantFormat, T: TensorSource>(
    loader: &Loader<'_, B, Q, T>,
    p: &GatedDeltaParams,
    name: &str,
) -> Result<GatedDeltaWeights<B::Matrix, B>> {
    let (channels, taps) = (p.channels(), p.taps);
    let matrix = |part: &str, rows| loader.matrix(&format!("{name}.{part}"), rows, p.hidden);
    let conv = loader.values(&format!("{name}.conv1d.weight"), &[channels, taps])?;
    let conv: Vec<f32> = (0..taps)
        .flat_map(|tap| conv.iter().skip(tap).step_by(taps).copied())
        .collect();
    let heads = [p.value_heads];
    Ok(GatedDeltaWeights {
        qkv: matrix("in_proj_qkv", channels)?,
        z: matrix("in_proj_z", p.values())?,
        b: matrix("in_proj_b", p.value_heads)?,
        a: matrix("in_proj_a", p.value_heads)?,
        o: loader.matrix(&format!("{name}.out_proj"), p.hidden, p.values())?,
        conv: loader.f32s(&conv)?,
        decay: loader.tensor(&format!("{name}.A_log"), &heads)?,
        bias: loader.tensor(&format!("{name}.dt_bias"), &heads)?,
        norm: loader.tensor(&format!("{name}.norm.weight"), &[p.value_dim])?,
    })
}

/// Attention's weights. The query projection gives each head its queries, then its gates.
fn attention<B, Q: QuantFormat, T: TensorSource>(
    loader: &Loader<'_, B, Q, T>,
    c: &Config,
    name: &str,
    table: &Arc<B::Buffer>,
) -> Result<FullWeights<B::Matrix, B>>
where
    B: Linear<Q>,
{
    let width = c.attend.key;
    let norm = |which: &str| loader.tensor(&format!("{name}.{which}_norm.weight"), &[width]);
    Ok(AttentionWeights {
        keys: gated_attention(loader, &c.attend, c.hidden, name)?,
        reading: (),
        combine: (),
        norms: RmsHeadsWeights {
            queries: norm("q")?,
            keys: norm("k")?,
        },
        rotation: Arc::clone(table),
    })
}

/// The projections of a Qwen's gated attention of heads `a`, rows `hidden` wide. The query projection gives each head its queries,
/// then its gates.
pub fn gated_attention<B, Q: QuantFormat, T: TensorSource>(
    loader: &Loader<'_, B, Q, T>,
    a: &AttendParams,
    hidden: usize,
    name: &str,
) -> Result<GatedGroupedWeights<B::Matrix, B>>
where
    B: Linear<Q>,
{
    let (heads, width) = (a.heads, a.key);
    let plain = |matrix| Product { matrix, bias: None };
    let product = |part: &str, rows, cols| {
        loader
            .matrix(&format!("{name}.{part}_proj"), rows, cols)
            .map(plain)
    };
    let query = format!("{name}.q_proj");
    let halves = |half: usize| -> Vec<_> {
        (0..heads)
            .map(|h| (2 * h + half) * width..(2 * h + half + 1) * width)
            .collect()
    };
    let rows = |half| loader.rows(&query, [2 * heads * width, hidden], &halves(half));
    let keyed = a.key_heads * width;
    Ok(GatedGroupedWeights {
        grouped: GroupedWeights {
            queries: plain(rows(0)?),
            keyed: Some([product("k", keyed, hidden)?, product("v", keyed, hidden)?]),
            output: product("o", hidden, heads * width)?,
        },
        gates: plain(rows(1)?),
    })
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
    let matrix = format.matrix(source, name)?;
    rheon_layers_base::load::check_matrix(name, matrix.shape(), shape)?;
    let values = matrix.values()?.into_iter();
    Ok(values.map(|w| dtype.round(w)).collect())
}

/// The shared expert of rows of type `dtype`, `hidden` wide, `inner` inside, scaled by its gate.
pub fn shared<B: Linear<Q>, Q: QuantFormat, T: TensorSource>(
    loader: &Loader<'_, B, Q, T>,
    dtype: DType,
    [hidden, inner]: [usize; 2],
    name: &str,
) -> Result<Shared<B::Matrix, B>> {
    let matrix = |part: &str, rows, cols| {
        loader.matrix(&format!("{name}.shared_expert.{part}_proj"), rows, cols)
    };
    let params = ScaledParams {
        feed: SwigluParams {
            dtype,
            hidden,
            intermediate: inner,
            clamp: None,
            stacked: false,
            arithmetic: SwigluArithmetic::DEFAULT,
        },
        dtype,
        hidden,
    };
    let weights = ScaledWeights {
        feed: GatedWeights::Plain(SwigluWeights {
            gate: matrix("gate", inner, hidden)?,
            up: matrix("up", inner, hidden)?,
            down: matrix("down", hidden, inner)?,
        }),
        gate: loader.matrix(&format!("{name}.shared_expert_gate"), 1, hidden)?,
    };
    Ok((params, weights))
}

/// The type a checkpoint's activations are in, if its settings don't say: that of its last norm.
pub fn stored(source: &impl TensorSource) -> Result<DType> {
    let (prefix, _) = names(source)?;
    Ok(source
        .require(&format!("{prefix}norm.weight"))?
        .desc()
        .dtype)
}
