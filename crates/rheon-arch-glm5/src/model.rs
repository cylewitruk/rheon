//! Weights, step plans and their lowering.

use std::{
    collections::BTreeMap,
    marker::PhantomData,
    ops::{Deref, Range},
    sync::Arc,
};

use rheon_core::{
    Backend, DType, DenseMatrix, Error, Expert as _, ExpertArithmetic, ExpertCatalog, ExpertLayout,
    ExpertParams, ExpertStore, Experts, HostMatrix as _, LayerNames, Layout as _, QuantFormat,
    RecordArithmetic, RecordLayout, Records as _, Result, Set, TensorSource, WeightArithmetic,
};
use rheon_decoder::{
    ConcatJoinParams, ConcatJoinWeights, Decoder, GatedWeights, Loaded, LoadedDraft, Model as _,
    Part, Routed, TableParams, TableWeights,
};
use rheon_experts::Home;
use rheon_layers::{
    attn::{IndexWeights, LatentAttention, LatentWeights},
    base::{
        Add, BiasedLinear, CopyRows, Embedding, Linear, NoTerm, RmsNorm,
        load::{self, check_matrix, f32s, values},
    },
    ffn::{FeedForward, SwigluParams, SwigluWeights},
    moe::{
        Best, Fused, MoeCombine, MoeRouter, OfScores, OfScoresParams, OnHost, Own, Parted,
        PartedParams, PartedWeights, RouteSteps, RouterParams, RouterWeights, Routes, RunsExperts,
        RunsRouted, Sigmoid, Swiglu,
    },
    residual::{
        HyperConnections, HyperWeights, NormRounding, Plain, PlainParams, PlainWeights, Residual,
        ResidualKind,
    },
    ssm::{DeltaAttention, DeltaWeights},
};
use rheon_mixers::{Mixer, Or};
use rheon_states::{Both, Pooled, PooledParams, RecurrentParams, Rows, RowsParams};

use crate::{
    AttentionKind, Config, Coverage, FeedForwardKind, Glm,
    glm::{number, writes},
    limits::Choices,
    mixers::{DeltaLayer, Latent, LatentLayer, delta_params, latent_params},
};

/// Where its tensors' names are, as its authors have them.
pub const HOME: Home = Home::new("model.language_model.", "lm_head");
/// Prefix of the text model's tensors.
const PREFIX: &str = HOME.prefix;

/// The parts of a GLM-5 that can be replaced.
pub trait Parts: Send + Sync + 'static {
    /// Its routed experts. The other weights are stored in the same format.
    type Experts: GlmExperts;
    /// How rows are routed to them: a [`GlmRoute`].
    type Route: 'static;
}

/// A way to route that a GLM-5 can have on backend `B`: what it has to know about it to load it.
pub trait GlmRoute<B: Backend>: Routes<B> {
    /// Its settings.
    fn params(config: &Config) -> Result<Self::Params>;

    /// The weights of the router that a checkpoint calls `name`.
    fn load(
        backend: &B,
        config: &Config,
        source: &impl TensorSource,
        name: &str,
    ) -> Result<Self::Weights>;
}

/// The model's own routing.
impl<B: MoeRouter> GlmRoute<B> for Fused {
    fn params(config: &Config) -> Result<RouterParams> {
        Ok(config.router)
    }

    fn load(
        backend: &B,
        config: &Config,
        source: &impl TensorSource,
        name: &str,
    ) -> Result<RouterWeights<B>> {
        let experts = config.router.experts;
        let tensor = |part: &str, shape: &[usize]| {
            f32s(backend, &values(source, &format!("{name}.{part}"), shape)?)
        };
        Ok(RouterWeights {
            matrix: tensor("weight", &[experts, config.hidden])?,
            bias: tensor("e_score_correction_bias", &[experts])?,
        })
    }
}

/// Experts that a GLM-5 can have: what it has to know about them to load them.
pub trait GlmExperts: Experts {
    /// The settings of layer `layer`'s.
    fn params(config: &Config, layer: usize) -> Result<ExpertParams<Self>>
    where
        Self: Sized;

    /// What the matrices of the expert that a checkpoint calls `name` are called, in the order of its record.
    fn names(name: &str) -> Vec<String>;

    /// The choice for each matrix of a record, from those for the products of the model's own experts, which limits give in
    /// replays.
    fn arithmetic(choices: SwigluWeights<WeightArithmetic>) -> RecordArithmetic;
}

/// Each kind of step's choices for its routed experts, as experts `X` lay them out in their records: the same for every layer.
impl<X: GlmExperts> ExpertArithmetic<X> for Config {
    fn expert_arithmetic(&self, _: u16) -> Vec<RecordArithmetic> {
        let mut all: Vec<RecordArithmetic> = Vec::new();
        for choices in Choices::experts_of_every_step(self) {
            let record = X::arithmetic(choices);
            if !all.contains(&record) {
                all.push(record);
            }
        }
        all
    }
}

/// The model's own experts.
impl<Q: QuantFormat, V: 'static> GlmExperts for Set<Swiglu, Q, V> {
    fn params(config: &Config, _: usize) -> Result<SwigluParams> {
        Ok(config.swiglu(config.expert_intermediate))
    }

    fn names(name: &str) -> Vec<String> {
        ["gate", "up", "down"]
            .map(|p| format!("{name}.{p}_proj"))
            .into()
    }

    fn arithmetic(choices: SwigluWeights<WeightArithmetic>) -> RecordArithmetic {
        choices.into()
    }
}

/// The same in parts, with the same bytes.
impl<B: RouteSteps> GlmRoute<B> for Parted<Sigmoid, Best, OfScores> {
    fn params(config: &Config) -> Result<Self::Params> {
        let p = &config.router;
        Ok(PartedParams {
            dtype: p.dtype,
            logits: DType::F32,
            hidden: p.hidden,
            experts: p.experts,
            top: p.top,
            weigh: OfScoresParams {
                normalize: p.normalize,
                epsilon: 1e-20,
                scale: p.scale,
                to: None,
            },
            order: p.order,
        })
    }

    fn load(
        backend: &B,
        config: &Config,
        source: &impl TensorSource,
        name: &str,
    ) -> Result<Self::Weights> {
        let experts = config.router.experts;
        let tensor = |part: &str, shape: &[usize]| values(source, &format!("{name}.{part}"), shape);
        Ok(PartedWeights {
            matrix: f32s(backend, &tensor("weight", &[experts, config.hidden])?)?,
            bias: None,
            pick: tensor("e_score_correction_bias", &[experts])?,
            eligible: Vec::new(),
        })
    }
}

/// The model's own parts, with weights in format `Q`.
#[derive(Debug)]
pub struct Preset<Q>(PhantomData<fn() -> Q>);

impl<Q: QuantFormat> Parts for Preset<Q> {
    type Experts = Set<Swiglu, Q, Own>;
    type Route = Fused;
}

/// The format of a model's weights.
pub type Quant<P> = <<P as Parts>::Experts as Experts>::Quant;

/// How a model's experts are run.
type By<P> = <<P as Parts>::Experts as Experts>::By;

/// Settings and weights of a layer's attention, of either kind, its matrices `M`.
type MixerOf<M, B> = (
    Or<DeltaLayer, LatentLayer>,
    Or<DeltaWeights<M, B>, LatentWeights<M, B>>,
);

/// Settings and weights of a dense layer or shared experts, its matrices `M`.
type FeedOf<M, B> = (SwigluParams, GatedWeights<M, B>);

/// Settings and weights of the join of a layer that guesses, its matrices `M`.
type JoinOf<M, B> = (ConcatJoinParams, ConcatJoinWeights<M, B>);

/// Reads a checkpoint's tensors onto a backend.
struct Loader<'a, B, Q, T>(load::Loader<'a, B, Q, T>);

impl<'a, B, Q, T> Deref for Loader<'a, B, Q, T> {
    type Target = load::Loader<'a, B, Q, T>;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<B: Linear<Q>, Q: QuantFormat, T: TensorSource> Loader<'_, B, Q, T> {
    /// A feed-forward layer. The reference stacks its gate and up into one matrix, if they have one layout.
    fn swiglu(
        &self,
        name: &str,
        params: SwigluParams,
    ) -> Result<(SwigluParams, SwigluWeights<B::Matrix>)> {
        let (hidden, inner) = (params.hidden, params.intermediate);
        let [gate, up, down] = ["gate", "up", "down"].map(|part| format!("{name}.{part}_proj"));
        let layout = |name: &str| {
            let stored = self.format.matrix(self.source, name, Some(hidden))?;
            Ok::<_, Error>(stored.layout())
        };
        let params = SwigluParams {
            stacked: layout(&gate)? == layout(&up)?,
            ..params
        };
        let weights = SwigluWeights {
            gate: self.matrix(&gate, inner, hidden)?,
            up: self.matrix(&up, inner, hidden)?,
            down: self.matrix(&down, hidden, inner)?,
        };
        Ok((params, weights))
    }

    /// Checks that the limits in `p` were measured for the checkpoint's matrices, and that products which the reference
    /// stacks have one layout.
    fn covered<X: Experts<Quant = Q>>(
        &self,
        p: &Config,
        catalog: &ExpertCatalog<X>,
        coverage: &Coverage<Q::Layout>,
        (layers, matrices): (Range<usize>, &[&str]),
    ) -> Result<()> {
        if p.dtype != DType::BF16 {
            return Err(Error::Unsupported(
                "product limits unless activations are bf16",
            ));
        }
        let check = |name: &str, layout: &Q::Layout, covered: &[Q::Layout]| {
            if !layout.quantized() || covered.contains(layout) {
                Ok(())
            } else {
                Err(Error::InvalidConfig(format!(
                    "product limits don't cover {name}, stored as {layout:?}"
                )))
            }
        };
        let layout =
            |name: &str| Ok::<_, Error>(self.format.matrix(self.source, name, None)?.layout());
        let forward = |name: &str| check(name, &layout(name)?, &coverage.forward);
        // Matrices that the reference stacks into one.
        let stacked = |names: &[String]| -> Result<()> {
            let first = layout(&names[0])?;
            for name in names {
                forward(name)?;
                if layout(name)? != first {
                    return Err(Error::InvalidConfig(format!(
                        "product limits need one layout for {} and {name}",
                        names[0]
                    )));
                }
            }
            Ok(())
        };
        matrices.iter().try_for_each(|name| forward(name))?;
        for layer in layers {
            let (kind, mlp) = &p.kinds(layer);
            let name = format!("{PREFIX}layers.{layer}");
            if layer >= p.layers.len() {
                forward(&format!("{name}.eh_proj"))?;
            }
            let of = |parent: &str, parts: &[&str]| -> Vec<String> {
                parts
                    .iter()
                    .map(|p| format!("{name}.{parent}.{p}"))
                    .collect()
            };
            let attention = |parts: &[&str]| of("self_attn", parts);
            let separate = match kind {
                AttentionKind::Delta => {
                    let inputs = [
                        "q_proj", "k_proj", "v_proj", "f_a_proj", "g_a_proj", "b_proj",
                    ];
                    stacked(&attention(&inputs))?;
                    attention(&["f_b_proj", "g_b_proj", "o_proj"])
                }
                AttentionKind::Latent => {
                    // Its rows are key matrices, which are used transposed, and value matrices.
                    let kv = format!("{name}.self_attn.kv_b_proj");
                    check(&kv, &layout(&kv)?, &coverage.transposed)?;
                    attention(&[
                        "q_a_proj",
                        "q_b_proj",
                        "kv_a_proj_with_mqa",
                        "kv_b_proj",
                        "o_proj",
                        "indexer.wq_b",
                        "indexer.wk",
                        "indexer.weights_proj",
                    ])
                }
            };
            separate.iter().try_for_each(|name| forward(name))?;
            let parent = match (mlp, p.shared_experts) {
                (FeedForwardKind::Dense, _) => Some("mlp"),
                (FeedForwardKind::Experts, 0) => None,
                (FeedForwardKind::Experts, _) => Some("mlp.shared_experts"),
            };
            if let Some(parent) = parent {
                stacked(&of(parent, &["gate_proj", "up_proj"]))?;
                forward(&format!("{name}.{parent}.down_proj"))?;
            }
            if *mlp == FeedForwardKind::Experts {
                let at = u16::try_from(layer)
                    .map_err(|_| Error::InvalidConfig("too many layers".into()))?;
                let layouts = catalog.layer(at)?.layouts();
                for matrix in layouts.iter().flat_map(RecordLayout::matrices) {
                    check(
                        &format!("{name}.mlp.experts"),
                        &matrix.layout,
                        &coverage.experts,
                    )?;
                }
            }
        }
        Ok(())
    }

    fn residual(&self, p: &Config, layer: &str, part: &str, norm: &str) -> Result<HyperWeights<B>> {
        let mixes = p.hyper().mixes();
        let width = p.streams * p.hidden;
        Ok(HyperWeights {
            norm: self.tensor(&format!("{layer}.{norm}.weight"), &[p.hidden])?,
            mix: self.tensor(&format!("{layer}.hc_{part}_fn"), &[mixes, width])?,
            base: self.tensor(&format!("{layer}.hc_{part}_base"), &[mixes])?,
            scale: self.tensor(&format!("{layer}.hc_{part}_scale"), &[3])?,
        })
    }

    fn delta(
        &self,
        p: &Arc<Config>,
        name: &str,
    ) -> Result<(DeltaLayer, DeltaWeights<B::Matrix, B>)> {
        let m = |part: &str, rows, cols| self.matrix(&format!("{name}.{part}"), rows, cols);
        let (heads, dim) = (p.delta.heads, p.delta.dim);
        // The convolutions of `q`, `k` and `v`, stored channel by channel, become rows of one tap each.
        let (taps, width) = (p.delta.taps, p.delta.width());
        let mut channels = Vec::new();
        for part in ["q", "k", "v"] {
            let name = format!("{name}.{part}_conv1d.weight");
            channels.extend(self.values(&name, &[width, taps])?);
        }
        let conv: Vec<f32> = (0..taps)
            .flat_map(|tap| channels.iter().skip(tap).step_by(taps))
            .copied()
            .collect();
        let decay = self.values(&format!("{name}.A_log"), &[heads])?;
        let decay: Vec<f32> = decay.iter().map(|a| a.exp()).collect();
        // Head by head, flat or not.
        let bias = format!("{name}.dt_bias");
        let bias = self
            .values(&bias, &[width])
            .or_else(|_| self.values(&bias, &[heads, dim]))?;
        let rank = |part: &str| self.rank(&format!("{name}.{part}"), p.hidden);
        let (f, g) = (rank("f_a_proj")?, rank("g_a_proj")?);
        let weights = DeltaWeights {
            q: m("q_proj", width, p.hidden)?,
            k: m("k_proj", width, p.hidden)?,
            v: m("v_proj", width, p.hidden)?,
            f_a: m("f_a_proj", f, p.hidden)?,
            f_b: m("f_b_proj", width, f)?,
            g_a: m("g_a_proj", g, p.hidden)?,
            g_b: m("g_b_proj", width, g)?,
            b: m("b_proj", heads, p.hidden)?,
            o: m("o_proj", p.hidden, width)?,
            conv: self.f32s(&conv)?,
            decay: self.f32s(&decay)?,
            bias: self.f32s(&bias)?,
            norm: self.tensor(&format!("{name}.o_norm.weight"), &[dim])?,
        };
        let params = DeltaLayer {
            config: Arc::clone(p),
            ranks: [f, g],
        };
        Ok((params, weights))
    }

    fn latent(
        &self,
        p: &Arc<Config>,
        name: &str,
    ) -> Result<(LatentLayer, LatentWeights<B::Matrix, B>)> {
        let m = |part: &str, rows, cols| self.matrix(&format!("{name}.{part}"), rows, cols);
        let t = |part: &str, shape: &[usize]| self.tensor(&format!("{name}.{part}"), shape);
        let index = p
            .latent
            .index
            .ok_or_else(|| Error::InvalidConfig("no index".into()))?;
        // Each head's rows are its key matrix, then its value matrix.
        let kv_name = format!("{name}.kv_b_proj");
        let kv = (self.format).matrix(self.source, &kv_name, Some(p.latent.latent))?;
        let (query, value) = (p.latent.query, p.latent.value);
        let per = query + value;
        check_matrix(
            &kv_name,
            kv.shape(),
            [p.latent.heads * per, p.latent.latent],
        )?;
        let (mut keys, mut values) = (Vec::new(), Vec::new());
        for head in 0..p.latent.heads {
            let at = head * per;
            keys.push(self.backend.matrix(&kv.rows(at..at + query)?)?);
            values.push(self.backend.matrix(&kv.rows(at + query..at + per)?)?);
        }
        let gate_name = format!("{name}.indexer.index_kpool_compress_gate");
        let gate = self.source.require(&gate_name)?;
        let gate = DenseMatrix::new(gate)?;
        check_matrix(&gate_name, gate.shape(), [index.dim, p.hidden])?;
        let rank = self.rank(&format!("{name}.q_a_proj"), p.hidden)?;
        if let Some(want) = p.query_rank.filter(|want| *want != rank) {
            return Err(Error::Shape(format!(
                "{name}.q_a_proj has rank {rank}, not {want}"
            )));
        }
        let (heads, latent) = (p.latent.heads, p.latent.latent);
        let weights = LatentWeights {
            q_a: m("q_a_proj", rank, p.hidden)?,
            q_norm: t("q_a_layernorm.weight", &[rank])?,
            q_b: m("q_b_proj", heads * query, rank)?,
            kv_a: m("kv_a_proj_with_mqa", latent, p.hidden)?,
            kv_norm: t("kv_a_layernorm.weight", &[latent])?,
            keys,
            values,
            o: m("o_proj", p.hidden, heads * value)?,
            index: Some(IndexWeights {
                query: m("indexer.wq_b", index.heads * index.dim, rank)?,
                key: m("indexer.wk", index.dim, p.hidden)?,
                key_norm: t("indexer.k_norm.weight", &[index.dim])?,
                key_bias: t("indexer.k_norm.bias", &[index.dim])?,
                weight: m("indexer.weights_proj", index.heads, p.hidden)?,
                gate: self.backend.matrix(&Q::unquantized(gate))?,
                offsets: t(
                    "indexer.index_kpool_compress_ape",
                    &[index.block, index.dim],
                )?,
            }),
        };
        let params = LatentLayer {
            config: Arc::clone(p),
            rank,
        };
        Ok((params, weights))
    }

    /// Layer `layer`'s attention, of its kind: its settings and weights.
    fn attention(&self, p: &Arc<Config>, layer: usize) -> Result<MixerOf<B::Matrix, B>> {
        let name = format!("{PREFIX}layers.{layer}.self_attn");
        Ok(match p.kinds(layer).0 {
            AttentionKind::Delta => {
                let (params, weights) = self.delta(p, &name)?;
                (Or::First(params), Or::First(weights))
            }
            AttentionKind::Latent => {
                let (params, weights) = self.latent(p, &name)?;
                (Or::Second(params), Or::Second(weights))
            }
        })
    }

    /// Layer `layer`'s dense layer, or its shared experts, if it has either.
    fn feed(&self, p: &Config, layer: usize) -> Result<Option<FeedOf<B::Matrix, B>>> {
        let name = format!("{PREFIX}layers.{layer}.mlp");
        let parent = match (p.kinds(layer).1, p.shared_experts) {
            (FeedForwardKind::Dense, _) => name,
            (FeedForwardKind::Experts, 0) => return Ok(None),
            (FeedForwardKind::Experts, _) => format!("{name}.shared_experts"),
        };
        let (params, weights) = self.swiglu(&parent, p.feed_forward(layer))?;
        Ok(Some((params, GatedWeights::Plain(weights))))
    }

    /// Layer `layer`'s router, if it has experts.
    fn router<R: GlmRoute<B>>(&self, p: &Config, layer: usize) -> Result<Option<R::Weights>> {
        let experts = p.kinds(layer).1 == FeedForwardKind::Experts;
        let name = format!("{PREFIX}layers.{layer}.mlp.gate");
        experts
            .then(|| R::load(self.backend, p, self.source, &name))
            .transpose()
    }

    /// The norms of layer `layer`'s sublayers, the residuals of a layer that guesses.
    fn plain(&self, p: &Config, layer: usize) -> Result<[PlainWeights<B>; 2]> {
        let name = format!("{PREFIX}layers.{layer}");
        let norm = |part: &str| self.tensor(&format!("{name}.{part}.weight"), &[p.hidden]);
        Ok([
            PlainWeights {
                norm: norm("input_layernorm")?,
            },
            PlainWeights {
                norm: norm("post_attention_layernorm")?,
            },
        ])
    }

    /// The join of layer `layer`, after the model's own, which guesses further ahead, and its norm before the head.
    #[expect(clippy::type_complexity, reason = "a join and the norm after it")]
    fn join(&self, p: &Config, layer: usize) -> Result<(JoinOf<B::Matrix, B>, B::Buffer)> {
        let name = format!("{PREFIX}layers.{layer}");
        if Q::held(self.source, &format!("{name}.eh_proj")).is_none() {
            return Err(Error::InvalidConfig(format!(
                "no layer {layer} that guesses"
            )));
        }
        let norm = |part: &str| self.tensor(&format!("{name}.{part}.weight"), &[p.hidden]);
        let params = ConcatJoinParams {
            dtype: p.dtype,
            hidden: p.hidden,
            eps: p.norm_eps,
        };
        let weights = ConcatJoinWeights {
            embed_norm: norm("enorm")?,
            row_norm: norm("hnorm")?,
            join: self.matrix(&format!("{name}.eh_proj"), p.hidden, 2 * p.hidden)?,
        };
        Ok(((params, weights), norm("shared_head.norm")?))
    }
}

/// Checks that `catalog` has the experts of `layer`, if it has any, with the settings of `config`.
fn check_experts<X: GlmExperts>(
    config: &Config,
    catalog: &ExpertCatalog<X>,
    layer: usize,
) -> Result<()> {
    if config.kinds(layer).1 != FeedForwardKind::Experts {
        return Ok(());
    }
    let at = u16::try_from(layer).map_err(|_| Error::InvalidConfig("too many layers".into()))?;
    let experts = catalog.layer(at)?;
    let params = X::params(config, layer)?;
    if *experts.params() != params {
        return Err(Error::InvalidConfig(format!(
            "layer {layer}'s experts are {:?}, not {params:?}",
            experts.params()
        )));
    }
    if experts.count() != config.router.experts {
        return Err(Error::InvalidConfig(format!(
            "layer {layer} has {} of {} experts",
            experts.count(),
            config.router.experts
        )));
    }
    Ok(())
}

/// A router on the host, as `f32`: an expert's score is the sigmoid of its row of `weight` times a row, plus its `bias`.
#[derive(Clone, Debug)]
pub struct HostRouter {
    /// A row per expert.
    pub weight: Vec<f32>,
    /// One per expert.
    pub bias: Vec<f32>,
}

/// Each router of the model's layers with experts (not the layers that guess), on the host: for guessing a later layer's experts
/// from what an earlier layer's router saw.
pub fn routers(config: &Config, source: &impl TensorSource) -> Result<BTreeMap<u16, HostRouter>> {
    let experts = config.router.experts;
    let layers =
        (config.layers.iter().enumerate()).filter(|(_, (_, mlp))| *mlp == FeedForwardKind::Experts);
    layers
        .map(|(layer, _)| {
            let name = format!("{PREFIX}layers.{layer}.mlp.gate");
            let weight = values(source, &format!("{name}.weight"), &[experts, config.hidden])?;
            let bias = values(
                source,
                &format!("{name}.e_score_correction_bias"),
                &[experts],
            )?;
            let layer = u16::try_from(layer).map_err(|_| Error::Shape("too many layers".into()))?;
            Ok((layer, HostRouter { weight, bias }))
        })
        .collect()
}

/// The matrices of each layer's routed experts, as a checkpoint names them: those of the layers that guess further ahead too, which a
/// checkpoint may lack.
pub fn expert_names<X: GlmExperts>(config: &Config) -> Result<Vec<LayerNames>> {
    config.validate()?;
    let routed = (config.layers.iter().enumerate())
        .filter(|(_, (_, kind))| *kind == FeedForwardKind::Experts)
        .map(|(layer, _)| (layer, false));
    let first = config.layers.len();
    let guessing = (first..first + config.drafts.len())
        .filter(|&layer| config.kinds(layer).1 == FeedForwardKind::Experts)
        .map(|layer| (layer, true));
    routed
        .chain(guessing)
        .map(|(layer, optional)| {
            let at =
                u16::try_from(layer).map_err(|_| Error::InvalidConfig("too many layers".into()))?;
            let experts = (0..config.router.experts)
                .map(|e| X::names(&format!("{PREFIX}layers.{layer}.mlp.experts.{e}")))
                .collect();
            Ok(LayerNames {
                layer: at,
                experts,
                shapes: X::Kind::shapes(&X::params(config, layer)?),
                optional,
            })
        })
        .collect()
}

/// The routed experts of a checkpoint, with gaps for those it lacks. Reads only its tensors' descriptors.
pub fn catalog<X: GlmExperts>(
    config: &Config,
    format: &X::Quant,
    source: &impl TensorSource,
) -> Result<ExpertCatalog<X>> {
    let mut catalog = ExpertCatalog::default();
    for layer in expert_names::<X>(config)? {
        let params = X::params(config, usize::from(layer.layer))?;
        catalog.add_held(format, source, params, &layer)?;
    }
    Ok(catalog)
}

/// What a backend runs of GLM-5 beside its routed experts: attention of both kinds, dense layers, the ends, the join of the layer that
/// guesses, and both kinds of residual.
pub trait Glm5Ops<Q: QuantFormat>:
    DeltaAttention<Q>
    + LatentAttention<Q>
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
        + LatentAttention<Q>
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

/// A latent-attention mixer that a GLM-5 may have: of [`Latent`](crate::mixers::Latent)'s settings, state and weights.
pub trait LatentMixer<B: Linear<Q>, Q: QuantFormat>:
    Mixer<B, Q, Params = LatentLayer, State = Both<Rows, Pooled>, Weights = LatentWeights<B::Matrix, B>>
{
}

impl<B: Linear<Q>, Q: QuantFormat, M> LatentMixer<B, Q> for M where
    M: Mixer<
            B,
            Q,
            Params = LatentLayer,
            State = Both<Rows, Pooled>,
            Weights = LatentWeights<B::Matrix, B>,
        >
{
}

/// GLM-5's routed experts, made of parts `P`, from store `S`, and run from routes on the device by `D`.
pub type GlmRouted<B, P, S, D = OnHost> =
    Routed<B, <P as Parts>::Experts, <P as Parts>::Route, S, D>;

/// GLM-5 on `B`, made of parts `P`, with routed experts from store `S`, run from routes on the device by `D`, and terms `T` on its
/// products, which give each row alone; its latent attention `L`'s.
///
/// Where its parts are exact:
///
/// ```
/// use rheon_arch_glm5::{Glm5, Preset};
/// use rheon_backend_cpu::Backend;
/// use rheon_core::{Dense, ExpertStore, capability::ExactOn};
///
/// fn exact<A: ExactOn<Backend>>() {}
/// fn check<S: ExpertStore<Backend> + 'static>() {
///     exact::<Glm5<Backend, Preset<Dense>, S>>();
/// }
/// ```
///
/// A pick that doesn't claim it, with the model's own experts:
///
/// ```compile_fail,E0277
/// use rheon_arch_glm5::{Glm5, Parts, Preset};
/// use rheon_backend_cpu::Backend;
/// use rheon_core::{Dense, ExpertStore, Result, capability::ExactOn};
/// use rheon_layers::moe::{OfScores, Parted, Pick, Sigmoid};
///
/// struct Mine;
///
/// impl Pick for Mine {
///     type Weights = ();
///     const TOKENS: bool = false;
///     fn pick(
///         (): &(), _: usize, _: &[f32], _: impl Fn(usize) -> bool, _: Option<u32>,
///     ) -> Result<Vec<usize>> {
///         Ok(vec![0])
///     }
/// }
///
/// struct MyParts;
///
/// impl Parts for MyParts {
///     type Experts = <Preset<Dense> as Parts>::Experts;
///     type Route = Parted<Sigmoid, Mine, OfScores>;
/// }
///
/// fn exact<A: ExactOn<Backend>>() {}
/// fn check<S: ExpertStore<Backend> + 'static>() {
///     exact::<Glm5<Backend, MyParts, S>>();
/// }
/// ```
pub type Glm5<B, P, S, D = OnHost, T = NoTerm, L = Latent> =
    Decoder<Glm<P, L>, B, GlmRouted<B, P, S, D>, T>;

/// A checkpoint's tensors of a GLM-5 made of parts `P`: how they are stored, where they are, and the layouts that its product limits
/// were measured for.
pub struct Checkpoint<'a, P: Parts, T> {
    /// How its matrices are stored.
    pub format: &'a Quant<P>,
    /// Its tensors.
    pub tensors: &'a T,
    /// The layouts that limits cover.
    pub coverage: &'a Coverage<ExpertLayout<P::Experts>>,
}

impl<P: Parts, T> Clone for Checkpoint<'_, P, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<P: Parts, T> Copy for Checkpoint<'_, P, T> {}

impl<'a, P: Parts, T> Checkpoint<'a, P, T> {
    /// What reads its tensors onto `backend`.
    fn loader<B>(self, backend: &'a B) -> Loader<'a, B, Quant<P>, T> {
        Loader(load::Loader {
            backend,
            format: self.format,
            source: self.tensors,
        })
    }
}

/// Loads GLM-5 from `source`, with its layer that guesses if `config` turns guessing on. Its routed experts are those of `catalog`, held
/// by `store`; none is read here. If `config` has limits, the source's coverage says which layouts they were measured for, and a
/// checkpoint with others is refused.
pub fn load<B, P, S>(
    backend: Arc<B>,
    config: Config,
    source: Checkpoint<'_, P, impl TensorSource>,
    experts: (Arc<ExpertCatalog<P::Experts>>, S),
) -> Result<Glm5<B, P, S>>
where
    P: Parts<Route: GlmRoute<B>>,
    B: Glm5Ops<Quant<P>>,
    S: ExpertStore<B> + Send + Sync + 'static,
    By<P>: RunsExperts<B, P::Experts>,
    OnHost: RunsRouted<B, P::Experts, P::Route>,
{
    load_routed(backend, config, (source, source), experts, |_, _, _| {
        Ok(OnHost)
    })
}

/// The same, its own layers from `own` and its layer that guesses, if any, from `drafts`, each checked against its own coverage, its
/// experts run from a route on the device by what `routed` makes of the backend, the catalog and the store.
pub fn load_routed<B, P, S, D>(
    backend: Arc<B>,
    config: Config,
    (own, drafts): (
        Checkpoint<'_, P, impl TensorSource>,
        Checkpoint<'_, P, impl TensorSource>,
    ),
    (catalog, store): (Arc<ExpertCatalog<P::Experts>>, S),
    routed: impl FnOnce(&B, &ExpertCatalog<P::Experts>, &S) -> Result<D>,
) -> Result<Glm5<B, P, S, D>>
where
    P: Parts<Route: GlmRoute<B>>,
    B: Glm5Ops<Quant<P>>,
    S: ExpertStore<B> + Send + Sync + 'static,
    By<P>: RunsExperts<B, P::Experts>,
    D: RunsRouted<B, P::Experts, P::Route>,
{
    load_routed_with(backend, config, (own, drafts), (catalog, store), routed)
}

/// [`load_routed`], its latent attention `L`'s.
pub fn load_routed_with<B, P, S, D, L>(
    backend: Arc<B>,
    config: Config,
    (own, drafts): (
        Checkpoint<'_, P, impl TensorSource>,
        Checkpoint<'_, P, impl TensorSource>,
    ),
    (catalog, store): (Arc<ExpertCatalog<P::Experts>>, S),
    routed: impl FnOnce(&B, &ExpertCatalog<P::Experts>, &S) -> Result<D>,
) -> Result<Glm5<B, P, S, D, NoTerm, L>>
where
    P: Parts<Route: GlmRoute<B>>,
    B: Glm5Ops<Quant<P>>,
    S: ExpertStore<B> + Send + Sync + 'static,
    By<P>: RunsExperts<B, P::Experts>,
    D: RunsRouted<B, P::Experts, P::Route>,
    L: LatentMixer<B, Quant<P>>,
{
    config.validate()?;
    let config = Arc::new(config);
    let c = &*config;
    let layers = c.layers.len();
    // The first layer that guesses, if guessing is on.
    let guessing = Glm::<P, L>::draft(c)?.is_some();
    let drafted = layers..layers + usize::from(guessing);
    for layer in (0..layers).chain(drafted.clone()) {
        check_experts::<P::Experts>(c, &catalog, layer)?;
    }
    let (trunk, drafting) = (own.loader(&*backend), drafts.loader(&*backend));
    if c.limits.is_some() {
        trunk.covered(c, &catalog, own.coverage, (0..layers, &[HOME.head][..]))?;
        drafting.covered(c, &catalog, drafts.coverage, (drafted.clone(), &[][..]))?;
    }

    // Each layer's attention and what follows it, with their hyper-connections, and the routers of those with experts.
    let mut parts = Vec::with_capacity(2 * layers);
    let mut routers = BTreeMap::new();
    for layer in 0..layers {
        let name = format!("{PREFIX}layers.{layer}");
        let residuals = [
            trunk.residual(c, &name, "attn", "input_layernorm")?,
            trunk.residual(c, &name, "ffn", "post_attention_layernorm")?,
        ];
        let (both, gate) = layer_parts::<B, P, L, _, _>(&trunk, &config, layer, residuals)?;
        parts.extend(both);
        if let Some(gate) = gate {
            routers.insert(number(layer)?, gate);
        }
    }
    let states = (0..layers)
        .map(|layer| layer_state(c, layer))
        .collect::<Result<Vec<_>>>()?;
    let (vocab, hidden) = (c.vocab, c.hidden);
    let embedding = trunk.matrix(&format!("{PREFIX}embed_tokens"), vocab, hidden)?;
    let head = trunk.matrix(HOME.head, vocab, hidden)?;
    let ends = (
        TableParams {
            dtype: c.dtype,
            vocab,
            logits: None,
        },
        TableWeights {
            embedding: Arc::new(embedding),
            head: Arc::new(head),
        },
    );

    // The layer that guesses: plain residuals, a join, and a norm of its own before the head.
    let draft = match drafted.clone().next() {
        None => None,
        Some(layer) => {
            let residuals = drafting.plain(c, layer)?;
            let (both, gate) = layer_parts::<B, P, L, _, _>(&drafting, &config, layer, residuals)?;
            if let Some(gate) = gate {
                routers.insert(number(layer)?, gate);
            }
            let (join, last) = drafting.join(c, layer)?;
            Some(LoadedDraft {
                states: vec![layer_state(c, layer)?],
                parts: both.into(),
                shortcut: PlainParams {
                    dtype: c.dtype,
                    hidden,
                    norm_eps: c.norm_eps,
                    rounding: NormRounding::Twice,
                },
                join,
                last,
            })
        }
    };
    let loaded = Loaded {
        states,
        parts,
        shortcut: c.hyper(),
        last: trunk.tensor(&format!("{PREFIX}norm.weight"), &[hidden])?,
        ends,
        draft,
    };
    let routed = routed(&backend, &catalog, &store)?;
    let experts = Routed {
        route: P::Route::params(c)?,
        catalog,
        store,
        routers,
        routed,
    };
    Decoder::with_experts(backend, Config::clone(c), loaded, experts)
}

/// Layer `layer`'s attention and what follows it, joining the streams by `residuals`, and its gate if it has experts.
#[expect(clippy::type_complexity, reason = "a layer's two parts and its gate")]
fn layer_parts<B, P, L, K, T>(
    loader: &Loader<'_, B, Quant<P>, T>,
    config: &Arc<Config>,
    layer: usize,
    [first, second]: [K::Weights<B>; 2],
) -> Result<(
    [Part<Glm<P, L>, B, K>; 2],
    Option<<P::Route as Routes<B>>::Weights>,
)>
where
    P: Parts<Route: GlmRoute<B>>,
    B: Glm5Ops<Quant<P>>,
    L: LatentMixer<B, Quant<P>>,
    K: ResidualKind,
    T: TensorSource,
{
    let at = number(layer)?;
    let (params, weights) = loader.attention(config, layer)?;
    let attention = Part::mixer(writes(at), params, weights, first);
    let follows = match (config.kinds(layer).1, loader.feed(config, layer)?) {
        (FeedForwardKind::Dense, Some((params, weights))) => Part::feed(params, weights, second),
        (FeedForwardKind::Experts, shared) => Part::experts(at, shared, second),
        (FeedForwardKind::Dense, None) => {
            return Err(Error::InvalidConfig(format!(
                "layer {layer} without its dense layer"
            )));
        }
    };
    Ok((
        [attention, follows],
        loader.router::<P::Route>(config, layer)?,
    ))
}

/// What layer `layer` of a model of `config` keeps, as its attention's kind says.
fn layer_state(
    config: &Config,
    layer: usize,
) -> Result<Or<RecurrentParams, (RowsParams, PooledParams)>> {
    Ok(match config.kinds(layer).0 {
        AttentionKind::Delta => Or::First(delta_params(config)),
        AttentionKind::Latent => Or::Second(latent_params(config)?),
    })
}
