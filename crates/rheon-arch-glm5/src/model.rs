//! Weights, step plans and their lowering.

use std::{
    collections::BTreeMap,
    marker::PhantomData,
    ops::{Deref, Range},
    sync::Arc,
};

use rheon_core::{
    Architecture, Backend, Batch as _, Boundary, Cut, DType, Decision, DenseMatrix,
    DeviceBuffer as _, Draft as Drafting, Drive, Error, Expert as _, ExpertArithmetic,
    ExpertCatalog, ExpertLayout, ExpertParams, ExpertStore, Experts, HostMatrix as _, LayerNames,
    Layout as _, Profile, QuantFormat, Queue, RecordArithmetic, RecordLayout, Records as _, Result,
    Scoring, Set, TensorDesc, TensorSource, WeightArithmetic,
    capability::ExactOn,
    ir::{
        Bindings, Block, Bound, Effect, Lane, Mix, Passing, PlanCtx, Scored, Stage, StateUse,
        StepPlan, StepShape, ValueId, ValueKind,
    },
    lower::LowerCx,
    sequence::StepSequence,
};
use rheon_experts::Home;
use rheon_layers::{
    attn::{
        CacheRows, Chunk, ExactLatentAttention, IndexWeights, LatentAttention, LatentWeights,
        Rounding,
    },
    base::{
        Add, CopyRows, DecideTokens, Embedding, ExactLinear, ExactTerm, Fill, Gather, Linear,
        NoTerm, NormParams, RmsNorm, SlotVisit, Term, TermRecords, TermSlot, borrow_slot,
        check_slot,
        load::{self, check_matrix, f32s, values},
        product_with, within,
    },
    ffn::{ExactFeedForward, FeedForward, SwigluParams, SwigluTerms, SwigluWeights, swiglu_slots},
    moe::{
        Best, ExactExperts, ExactRouted, ExactRoutes, Fused, MoeCombine, MoeRouter, OfScores,
        OfScoresParams, OnHost, Own, Parted, PartedParams, PartedWeights, RouteBoundary,
        RouteSteps, RoutedParts, RouterParams, RouterWeights, Routes, RunsExperts, RunsRouted,
        Sigmoid, Swiglu, boundaries,
    },
    residual::{
        ExactResidual, HyperConnections, HyperWeights, NormRounding, Plain, PlainParams,
        PlainWeights, Residual, Streams as _,
    },
    ssm::{DeltaAttention, DeltaWeights, ExactDeltaAttention},
};

use crate::{
    AttentionKind, Choices, Config, Coverage, Decided, FeedForwardKind, LayerView, State,
    WaitingView, limits::DECODE_ROWS,
};

/// Where its tensors' names are, as its authors have them.
pub const HOME: Home = Home::new("model.language_model.", "lm_head");
/// Prefix of the text model's tensors.
const PREFIX: &str = HOME.prefix;

enum Attention<M, B: Backend> {
    /// With the ranks of the decay and the output gate.
    Delta(DeltaWeights<M, B>, [usize; 2]),
    /// With the rank of the query.
    Latent(LatentWeights<M, B>, usize),
}

struct Layer<M, B: Backend, R, X = [HyperWeights<B>; 2]> {
    attention: Attention<M, B>,
    /// The dense layer, or the shared experts, with its settings.
    feed_forward: Option<(SwigluParams, SwigluWeights<M>)>,
    router: Option<R>,
    /// Of the attention sublayer, then of the other.
    residuals: X,
}

/// The sublayers of a layer, of the model's own or of one that guesses.
struct Sublayers<'a, M, B: Backend, R> {
    attention: &'a Attention<M, B>,
    feed_forward: Option<&'a (SwigluParams, SwigluWeights<M>)>,
    router: Option<&'a R>,
}

impl<M, B: Backend, R, X> Layer<M, B, R, X> {
    const fn sublayers(&self) -> Sublayers<'_, M, B, R> {
        Sublayers {
            attention: &self.attention,
            feed_forward: self.feed_forward.as_ref(),
            router: self.router.as_ref(),
        }
    }
}

/// A layer that guesses a token further ahead, from a row as the head reads it and the token after that row.
struct Draft<M, B: Backend, R> {
    /// Norms of the token's embedding and of the row.
    embedding_norm: B::Buffer,
    row_norm: B::Buffer,
    /// From both side by side, the embedding's first, to one row.
    join: M,
    /// Without hyper-connections: each sublayer reads its input's norm, and its output is added.
    layer: Layer<M, B, R, [PlainWeights<B>; 2]>,
    /// Before the model's head.
    out_norm: B::Buffer,
}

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
type Quant<P> = <<P as Parts>::Experts as Experts>::Quant;

/// How a model's experts are run.
type By<P> = <<P as Parts>::Experts as Experts>::By;

/// What a router of a model keeps.
type RouteWeights<P, B> = <<P as Parts>::Route as Routes<B>>::Weights;

/// The model, made of parts `P`, with routed experts from store `S`, and terms `T` on its products, which give each row alone. Layers
/// that `D` runs go on without the host.
pub struct Glm5<B, P, S, D = OnHost, T = NoTerm>
where
    P: Parts<Route: Routes<B>>,
    B: Linear<Quant<P>>,
    T: Term<B>,
{
    backend: Arc<B>,
    config: Arc<Config>,
    embed: B::Matrix,
    layers: Vec<Layer<B::Matrix, B, RouteWeights<P, B>>>,
    /// Layers that guess further ahead, if they were loaded.
    drafts: Vec<Draft<B::Matrix, B, RouteWeights<P, B>>>,
    route: <P::Route as Routes<B>>::Params,
    norm: B::Buffer,
    head: B::Matrix,
    catalog: Arc<ExpertCatalog<P::Experts>>,
    experts: S,
    routed: D,
    terms: Glm5Terms<T::Record>,
}

/// The terms of a GLM-5's products that take them, of records `R`: each layer's dense layer or shared experts, those of the layers that
/// guess after the model's own; the head's; and the join's of the layer that guesses. Attention, one kernel, takes none yet.
#[derive(Debug)]
pub struct Glm5Terms<R> {
    /// Each layer's feed-forward layer's.
    pub feed_forwards: Vec<SwigluWeights<TermSlot<R>>>,
    /// The head's.
    pub head: TermSlot<R>,
    /// The join's of the layer that guesses.
    pub join: TermSlot<R>,
}

impl<R> Glm5Terms<R> {
    /// None, for a model of `layers` layers, those that guess included.
    pub fn empty(layers: usize) -> Self {
        Self {
            feed_forwards: (0..layers).map(|_| SwigluWeights::default()).collect(),
            head: None,
            join: None,
        }
    }
}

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

    fn delta(&self, p: &Config, name: &str) -> Result<Attention<B::Matrix, B>> {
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
        Ok(Attention::Delta(weights, [f, g]))
    }

    fn latent(&self, p: &Config, name: &str) -> Result<Attention<B::Matrix, B>> {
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
        Ok(Attention::Latent(weights, rank))
    }

    fn layer<R: GlmRoute<B>>(
        &self,
        p: &Config,
        layer: usize,
    ) -> Result<Layer<B::Matrix, B, R::Weights>> {
        let name = format!("{PREFIX}layers.{layer}");
        let residuals = [
            self.residual(p, &name, "attn", "input_layernorm")?,
            self.residual(p, &name, "ffn", "post_attention_layernorm")?,
        ];
        self.sublayers::<R, _>(p, layer, residuals)
    }

    /// Layer `layer`, of the kinds the settings say, with `residuals`.
    fn sublayers<R: GlmRoute<B>, X>(
        &self,
        p: &Config,
        layer: usize,
        residuals: X,
    ) -> Result<Layer<B::Matrix, B, R::Weights, X>> {
        let name = format!("{PREFIX}layers.{layer}");
        let attention = format!("{name}.self_attn");
        let (kind, mlp) = p.kinds(layer);
        let experts = mlp == FeedForwardKind::Experts;
        let swiglu = p.feed_forward(layer);
        let feed_forward = match (experts, p.shared_experts) {
            (false, _) => Some(self.swiglu(&format!("{name}.mlp"), swiglu)?),
            (true, 0) => None,
            (true, _) => Some(self.swiglu(&format!("{name}.mlp.shared_experts"), swiglu)?),
        };
        let router =
            experts.then(|| R::load(self.backend, p, self.source, &format!("{name}.mlp.gate")));
        Ok(Layer {
            attention: match kind {
                AttentionKind::Delta => self.delta(p, &attention)?,
                AttentionKind::Latent => self.latent(p, &attention)?,
            },
            feed_forward,
            router: router.transpose()?,
            residuals,
        })
    }
}

impl<B: Linear<Q>, Q: QuantFormat, T: TensorSource> Loader<'_, B, Q, T> {
    /// Layer `layer`, after the model's own, which guesses further ahead. Its kinds are those of its tensors.
    fn draft<R: GlmRoute<B>>(
        &self,
        p: &Config,
        layer: usize,
    ) -> Result<Draft<B::Matrix, B, R::Weights>> {
        let name = format!("{PREFIX}layers.{layer}");
        if Q::held(self.source, &format!("{name}.eh_proj")).is_none() {
            return Err(Error::InvalidConfig(format!(
                "no layer {layer} that guesses"
            )));
        }
        let norm = |part: &str| self.tensor(&format!("{name}.{part}.weight"), &[p.hidden]);
        let plain = |part: &str| norm(part).map(|norm| PlainWeights { norm });
        let residuals = [
            plain("input_layernorm")?,
            plain("post_attention_layernorm")?,
        ];
        Ok(Draft {
            embedding_norm: norm("enorm")?,
            row_norm: norm("hnorm")?,
            join: self.matrix(&format!("{name}.eh_proj"), p.hidden, 2 * p.hidden)?,
            layer: self.sublayers::<R, _>(p, layer, residuals)?,
            out_norm: norm("shared_head.norm")?,
        })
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
    let guessing = (first..first + config.drafts.len()).map(|layer| (layer, true));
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

impl<B, P, S> Glm5<B, P, S>
where
    P: Parts<Route: GlmRoute<B>>,
    B: Linear<Quant<P>>,
{
    /// Loads the model's weights from `source`, which uses `format` as it states. Routed experts come from `experts`,
    /// which holds the records of `catalog`; none is read here. If `config` has limits, `coverage` says which layouts
    /// they were measured for, and a checkpoint with others is refused.
    pub fn load(
        backend: Arc<B>,
        config: Config,
        format: &Quant<P>,
        source: &impl TensorSource,
        catalog: Arc<ExpertCatalog<P::Experts>>,
        experts: S,
        coverage: &Coverage<ExpertLayout<P::Experts>>,
    ) -> Result<Self> {
        config.validate()?;
        if config.guessing {
            return Err(Error::InvalidConfig(
                "guessing is turned on by loading the layers that guess".into(),
            ));
        }
        for layer in 0..config.layers.len() {
            check_experts::<P::Experts>(&config, &catalog, layer)?;
        }
        let loader = Loader(load::Loader {
            backend: &*backend,
            format,
            source,
        });
        if config.limits.is_some() {
            let own = (0..config.layers.len(), &[HOME.head][..]);
            loader.covered(&config, &catalog, coverage, own)?;
        }
        let layers = (0..config.layers.len())
            .map(|layer| loader.layer::<P::Route>(&config, layer))
            .collect::<Result<_>>()?;
        let (vocab, hidden) = (config.vocab, config.hidden);
        let route = P::Route::params(&config)?;
        let embed = loader.matrix(&format!("{PREFIX}embed_tokens"), vocab, hidden)?;
        let head = loader.matrix(HOME.head, vocab, hidden)?;
        let norm = loader.tensor(&format!("{PREFIX}norm.weight"), &[config.hidden])?;
        let terms = Glm5Terms::empty(config.layers.len());
        Ok(Self {
            config: Arc::new(config),
            embed,
            layers,
            drafts: Vec::new(),
            route,
            norm,
            head,
            catalog,
            experts,
            routed: OnHost,
            backend,
            terms,
        })
    }
}

impl<B, P, S, D> Glm5<B, P, S, D>
where
    P: Parts<Route: GlmRoute<B>>,
    B: Linear<Quant<P>>,
{
    /// The same, with the layers that guess further ahead from `source`, and [guessing](Config::guessing) on. States made before
    /// don't belong to it. Fails if it has none, or as [`load`](Glm5::load) does on their weights and experts.
    pub fn with_drafts(
        mut self,
        format: &Quant<P>,
        source: &impl TensorSource,
        coverage: &Coverage<ExpertLayout<P::Experts>>,
    ) -> Result<Self> {
        match self.config.drafts[..] {
            [] => {
                return Err(Error::InvalidConfig(
                    "a model without layers that guess".into(),
                ));
            }
            [(AttentionKind::Latent, _)] => {}
            [(AttentionKind::Delta, _)] => {
                return Err(Error::Unsupported("guessing with delta attention"));
            }
            _ => return Err(Error::Unsupported("more than one layer that guesses")),
        }
        let loader = Loader(load::Loader {
            backend: &*self.backend,
            format,
            source,
        });
        let first = self.config.layers.len();
        let drafts = first..first + self.config.drafts.len();
        for layer in drafts.clone() {
            check_experts::<P::Experts>(&self.config, &self.catalog, layer)?;
        }
        if self.config.limits.is_some() {
            let guessing = (drafts.clone(), &[][..]);
            loader.covered(&self.config, &self.catalog, coverage, guessing)?;
        }
        let drafts = drafts.map(|layer| loader.draft::<P::Route>(&self.config, layer));
        self.drafts = drafts.collect::<Result<_>>()?;
        self.terms = Glm5Terms::empty(self.layers.len() + self.drafts.len());
        let mut config = Config::clone(&self.config);
        config.guessing = true;
        self.config = Arc::new(config);
        Ok(self)
    }

    /// The model with `terms` on its products: a model of its own, so that a sequence of this one is refused by it. Fails unless they
    /// are one for each layer, those that guess included, none where a layer has no feed-forward layer or none guesses, and each fits
    /// its product.
    pub fn with_terms<T: ExactTerm<B>>(
        self,
        terms: Glm5Terms<T::Record>,
    ) -> Result<Glm5<B, P, S, D, T>> {
        let b = &*self.backend;
        let drafts = self.drafts.iter().map(|draft| draft.layer.sublayers());
        let layers: Vec<_> = self
            .layers
            .iter()
            .map(Layer::sublayers)
            .chain(drafts)
            .collect();
        if layers.len() != terms.feed_forwards.len() {
            return Err(Error::InvalidConfig(format!(
                "terms of {} layers for a model of {}",
                terms.feed_forwards.len(),
                layers.len()
            )));
        }
        for (at, (layer, own)) in layers.iter().zip(&terms.feed_forwards).enumerate() {
            match layer.feed_forward {
                Some((_, w)) => {
                    check_slot::<B, Quant<P>, T>(b, &w.gate, &own.gate)?;
                    check_slot::<B, Quant<P>, T>(b, &w.up, &own.up)?;
                    check_slot::<B, Quant<P>, T>(b, &w.down, &own.down)?;
                }
                None if own.gate.is_none() && own.up.is_none() && own.down.is_none() => {}
                None => {
                    return Err(Error::InvalidConfig(format!(
                        "terms of layer {at}'s feed-forward layer, which it hasn't"
                    )));
                }
            }
        }
        check_slot::<B, Quant<P>, T>(b, &self.head, &terms.head)?;
        match (self.drafts.first(), &terms.join) {
            (Some(draft), join) => check_slot::<B, Quant<P>, T>(b, &draft.join, join)?,
            (None, None) => {}
            (None, Some(_)) => {
                return Err(Error::InvalidConfig(
                    "terms of a join for a model without a layer that guesses".into(),
                ));
            }
        }
        Ok(Glm5 {
            config: Arc::new(Config::clone(&self.config)),
            backend: self.backend,
            embed: self.embed,
            layers: self.layers,
            drafts: self.drafts,
            route: self.route,
            norm: self.norm,
            head: self.head,
            catalog: self.catalog,
            experts: self.experts,
            routed: self.routed,
            terms,
        })
    }
}

impl<B, P, S, D, T> Glm5<B, P, S, D, T>
where
    P: Parts<Route: Routes<B>>,
    B: Linear<Quant<P>>,
    T: Term<B>,
{
    /// The model's settings.
    pub fn config(&self) -> &Config {
        &self.config
    }

    /// The terms on its products.
    pub const fn terms(&self) -> &Glm5Terms<T::Record> {
        &self.terms
    }

    /// Each of its terms' records with where it is added, by its product's address: `layers.2.feed.up`, `head`, `join`.
    pub fn term_records(&self) -> Result<TermRecords<&T::Record>> {
        let terms = &self.terms;
        let mut borrowed = Glm5Terms {
            feed_forwards: (terms.feed_forwards.iter())
                .map(|t| SwigluWeights {
                    gate: borrow_slot(&t.gate),
                    up: borrow_slot(&t.up),
                    down: borrow_slot(&t.down),
                })
                .collect(),
            head: borrow_slot(&terms.head),
            join: borrow_slot(&terms.join),
        };
        let mut gather = Gather::new();
        self.visit_slots(&mut borrowed, &mut gather)?;
        Ok(gather.records())
    }

    /// The terms of `records`, each in the slot at its address, as [`term_records`](Self::term_records) gives them, for
    /// [`with_terms`](Glm5::with_terms). Fails on a record that no slot of this model takes.
    pub fn terms_of<R: Send + Sync>(&self, records: TermRecords<R>) -> Result<Glm5Terms<R>> {
        let mut terms = Glm5Terms::empty(self.layers.len() + self.drafts.len());
        let mut fill = Fill::new(records);
        self.visit_slots(&mut terms, &mut fill)?;
        fill.finish()?;
        Ok(terms)
    }

    /// Visits the slots of the products it has, by address, in `terms`.
    fn visit_slots<R>(
        &self,
        terms: &mut Glm5Terms<R>,
        visit: &mut impl SlotVisit<R>,
    ) -> Result<()> {
        let count = self.layers.len() + self.drafts.len();
        if terms.feed_forwards.len() != count {
            return Err(Error::InvalidConfig(format!(
                "terms of {} layers for a model of {count}",
                terms.feed_forwards.len()
            )));
        }
        for (at, own) in terms.feed_forwards.iter_mut().enumerate() {
            let layer =
                u16::try_from(at).map_err(|_| Error::InvalidConfig("too many layers".into()))?;
            if self.sublayers(layer)?.feed_forward.is_some() {
                let at = at.to_string();
                let mut layers = within("layers", visit);
                let mut layer = within(&at, &mut layers);
                swiglu_slots(own, &mut within("feed", &mut layer))?;
            }
        }
        visit.slot(&["head"], &mut terms.head)?;
        if !self.drafts.is_empty() {
            visit.slot(&["join"], &mut terms.join)?;
        }
        Ok(())
    }

    /// The terms of `layer`'s feed-forward layer, borrowed.
    fn feed_forward_terms(&self, layer: u16) -> Result<SwigluTerms<'_, T::Record>> {
        let terms = self.terms.feed_forwards.get(usize::from(layer));
        let terms = terms.ok_or_else(|| Error::InvalidConfig(format!("no layer {layer}")))?;
        Ok(SwigluWeights {
            gate: borrow_slot(&terms.gate),
            up: borrow_slot(&terms.up),
            down: borrow_slot(&terms.down),
        })
    }

    /// Settings of the dense layer or shared experts of `layer`, if it has either.
    pub fn feed_forward(&self, layer: u16) -> Option<SwigluParams> {
        let loaded = self.sublayers(layer).ok()?;
        loaded.feed_forward.map(|(params, _)| *params)
    }

    /// The same model with another way to run experts whose routes stay on the device, which gets its backend, its experts and their
    /// store. Where `Lists::new` is it, layers all of whose experts stay loaded go on without the host.
    pub fn with_routed<E>(
        self,
        make: impl FnOnce(&B, &ExpertCatalog<P::Experts>, &S) -> Result<E>,
    ) -> Result<Glm5<B, P, S, E, T>> {
        let routed = make(&self.backend, &self.catalog, &self.experts)?;
        Ok(Glm5 {
            backend: self.backend,
            config: self.config,
            embed: self.embed,
            layers: self.layers,
            drafts: self.drafts,
            route: self.route,
            norm: self.norm,
            head: self.head,
            catalog: self.catalog,
            experts: self.experts,
            routed,
            terms: self.terms,
        })
    }

    /// The state of an empty sequence.
    pub fn state(&self) -> Result<State<B>> {
        State::new(Arc::clone(&self.backend), Arc::clone(&self.config))
    }

    fn at(&self, layer: u16) -> Result<&Layer<B::Matrix, B, RouteWeights<P, B>>> {
        self.layers
            .get(usize::from(layer))
            .ok_or_else(|| Error::InvalidConfig(format!("no layer {layer}")))
    }

    /// The sublayers of `layer`: of the model's own, or after them, of one that guesses.
    fn sublayers(&self, layer: u16) -> Result<Sublayers<'_, B::Matrix, B, RouteWeights<P, B>>> {
        let at = usize::from(layer);
        let draft = at
            .checked_sub(self.layers.len())
            .and_then(|d| self.drafts.get(d));
        let found = match self.layers.get(at) {
            Some(own) => Some(own.sublayers()),
            None => draft.map(|draft| draft.layer.sublayers()),
        };
        found.ok_or_else(|| Error::InvalidConfig(format!("no layer {layer}")))
    }

    /// The layer that guesses, if it was loaded.
    fn draft(&self) -> Result<&Draft<B::Matrix, B, RouteWeights<P, B>>> {
        let draft = self.drafts.first();
        draft.ok_or_else(|| Error::InvalidConfig("no layer that guesses was loaded".into()))
    }

    /// Where the layer that guesses begins in `plan`, if it does, and the tokens after its rows. In a prompt chunk they are known
    /// before the step; in a check or a decode they are bound at a [`Cut::Land`] there, once the host has decided what is kept. A
    /// check whose device decides has none: see [`decision`](Self::decision).
    pub fn draft_input(plan: &StepPlan<B>) -> Option<(usize, ValueId)> {
        let stages = plan.stages().iter().enumerate();
        stages
            .filter(|(_, stage)| stage.block == Block::DraftInput { decided: false })
            .find_map(|(at, stage)| Some((at, *stage.inputs.get(1)?)))
    }

    /// The record of what a check of `plan` whose device decides kept, if its device decides: a value of four `u32`, as
    /// [`Decision::record`] writes it.
    pub fn decision(plan: &StepPlan<B>) -> Option<ValueId> {
        let stages = plan.stages().iter();
        stages
            .filter(|stage| stage.block == Block::DraftInput { decided: true })
            .find_map(|stage| stage.outputs.get(1).copied())
    }
}

impl<B, P, S, D, T> Glm5<B, P, S, D, T>
where
    T: ExactTerm<B>,
    P: Parts<Route: Routes<B>>,
    B: Linear<Quant<P>>,
{
    /// Where to end segments of `plan`, as [`encode_segmented`](rheon_core::Step::encode_segmented) takes them: after
    /// each router. At each one, [`land`](Self::land) the route.
    pub fn boundaries(plan: &StepPlan<B>) -> Vec<RouteBoundary> {
        boundaries(plan)
    }

    /// The model's routed experts, as cutting a step and lowering need them.
    fn routed_parts(&self) -> RoutedParts<'_, B, P::Experts, P::Route, S, D> {
        RoutedParts {
            backend: &self.backend,
            catalog: &self.catalog,
            store: &self.experts,
            route: &self.route,
            routed: &self.routed,
        }
    }

    /// Where [`encode_segmented`](rheon_core::Step::encode_segmented) has to cut `plan`: after each router. Only the routes that are
    /// returned [land](Self::land), in this order. The others stay on the device.
    pub fn cuts(&self, plan: &StepPlan<B>) -> (Vec<Cut>, Vec<RouteBoundary>)
    where
        S: ExpertStore<B>,
        D: RunsRouted<B, P::Experts, P::Route>,
    {
        self.routed_parts().cuts(plan)
    }

    /// Starts the layer early, if it can. Then waits for the segment that wrote the route of `boundary`, and binds the route on the host
    /// in place of the one on the device.
    pub fn land<Q: Queue<B>>(
        &self,
        at: &mut Boundary<'_, B, Q>,
        boundary: &RouteBoundary,
        values: &mut Bindings<B>,
    ) -> Result<()>
    where
        S: ExpertStore<B>,
        D: RunsRouted<B, P::Experts, P::Route>,
    {
        let weights = self.sublayers(boundary.layer)?.router;
        let weights = weights.ok_or_else(|| {
            Error::InvalidConfig(format!("layer {} has no router", boundary.layer))
        })?;
        self.routed_parts().land(at, boundary, weights, values)
    }
}

impl<B, P, S, D, T> Architecture<B> for Glm5<B, P, S, D, T>
where
    T: ExactTerm<B>,
    P: Parts<Route: Routes<B>>,
    S: ExpertStore<B>,
    D: RunsRouted<B, P::Experts, P::Route>,
    B: Add
        + DecideTokens
        + Embedding<Quant<P>>
        + FeedForward<Quant<P>>
        + DeltaAttention<Quant<P>>
        + LatentAttention<Quant<P>>
        + MoeCombine
        + Residual<HyperConnections>
        + Residual<Plain>
        + CopyRows
        + RmsNorm,
    By<P>: RunsExperts<B, P::Experts>,
{
    type Config = Config;
    type State = State<B>;
    type Experts = P::Experts;

    fn experts(&self) -> Option<&ExpertCatalog<P::Experts>> {
        Some(&self.catalog)
    }

    fn plan(config: &Config, shape: StepShape, cx: &mut PlanCtx<'_, B>) -> Result<StepPlan<B>> {
        config.validate()?;
        let choices = Choices::new(config, shape);
        let mut plan = StepPlan::new(shape);
        let own = u16::try_from(config.layers.len())
            .map_err(|_| Error::InvalidConfig("too many layers".into()))?;
        let tokens = plan.input(ValueKind::Tokens);
        let [mut streams] = push(&mut plan, own, Block::Embed, &[tokens]);
        // The sublayer before: its output and mix.
        let mut pending: Option<(ValueId, ValueId)> = None;
        for layer in 0..config.layers.len() {
            let layer =
                u16::try_from(layer).map_err(|_| Error::InvalidConfig("too many layers".into()))?;
            for (part, kind) in [None, Some(config.layers[usize::from(layer)].1)]
                .into_iter()
                .enumerate()
            {
                let sublayer = 2 * layer + u16::from(part == 1);
                let (input, mix);
                match pending {
                    None => {
                        [input, mix] = push(
                            &mut plan,
                            own,
                            Block::ResidualEnter {
                                sublayer,
                                previous: false,
                            },
                            &[streams],
                        );
                    }
                    Some((output, before)) => {
                        let step = Block::ResidualStep { next: sublayer };
                        [streams, input, mix] =
                            push(&mut plan, own, step, &[streams, output, before]);
                    }
                }
                let output = match kind {
                    None => push::<B, 1>(
                        &mut plan,
                        own,
                        Block::Attention {
                            sublayer,
                            passing: Passing::NONE,
                        },
                        &[input],
                    )[0],
                    Some(kind) => {
                        let at = (layer, kind, input, tokens);
                        Self::feed_forward_stages(&mut plan, config, &choices, own, at)
                    }
                };
                pending = Some((output, mix));
            }
        }
        if let Some((output, mix)) = pending {
            [streams] = push(&mut plan, own, Block::ResidualExit, &[streams, output, mix]);
        }
        let scored = match shape {
            StepShape::Prefill { .. } => cx.scored(),
            _ => Scored::Every,
        };
        // Merged rows only if something reads them: the head, or the layer that guesses. Without either, nothing after the last
        // attention is read.
        if scored == Scored::Nothing && !config.guessing {
            plan.drop_unread();
            return Ok(plan);
        }
        let [row] = push(
            &mut plan,
            own,
            Block::ResidualMerge {
                norm: 0,
                previous: false,
            },
            &[streams],
        );
        let read = match (shape, scored) {
            (_, Scored::Nothing) => None,
            // A chunk of one row is its last.
            (StepShape::Prefill { tokens: 1 }, _) | (_, Scored::Every) => Some(row),
            (_, Scored::Last) => {
                Some(push::<B, 1>(&mut plan, own, Block::LastRows { mix: false }, &[row])[0])
            }
        };
        let mut picks = None;
        if let Some(read) = read {
            let [logits] = push(&mut plan, own, Block::Head, &[read]);
            // Lowered by a [`Picker`](rheon_layers::base::Picker).
            if cx.picked() {
                let [best] = push(&mut plan, own, Block::Best, &[logits]);
                picks = Some(best);
            }
        }
        if config.guessing {
            // A check's device decides what it keeps from its rows' picks, if the plan asks.
            let decided = (cx.decided() && matches!(shape, StepShape::Verify { .. }))
                .then_some(())
                .and(picks);
            let after = decided.map(|picks| (picks, tokens));
            Self::draft_stages(&mut plan, config, &choices, (own, cx.picked(), after), row)?;
        }
        Ok(plan)
    }

    fn owns(&self, block: &Block) -> bool {
        matches!(
            block,
            Block::Embed
                | Block::ResidualEnter {
                    previous: false,
                    ..
                }
                | Block::ResidualStep { .. }
                | Block::ResidualExit
                | Block::ResidualMerge {
                    norm: 0 | 1,
                    previous: false
                }
                | Block::Attention {
                    passing: Passing::NONE,
                    ..
                }
                | Block::FeedForward { .. }
                | Block::Add
                | Block::Router { .. }
                | Block::Moe { shared: false, .. }
                | Block::Head
                | Block::DraftInput { .. }
                | Block::LastRows { mix: false }
        )
    }

    fn states(&self, block: &Block) -> Vec<StateUse> {
        u16::try_from(self.config.layers.len())
            .map_or_else(|_| Vec::new(), |own| states(block, own))
    }

    /// Attention gets its choices of weights from the model, and the other blocks have them from the plan, so both have
    /// to come from the same limits.
    fn accepts(&self, plan: &StepPlan<B>) -> Result<()> {
        let choices = Choices::new(&self.config, plan.shape());
        let experts = P::Experts::arithmetic(choices.experts());
        let feed_forward = |layer: u16| {
            let layer = usize::from(layer);
            let known = layer < self.config.layers.len() + self.config.drafts.len();
            known.then(|| RecordArithmetic::from(choices.feed_forward(layer)))
        };
        let same = plan.stages().iter().all(|stage| match &stage.block {
            Block::FeedForward {
                sublayer,
                arithmetic,
            } => feed_forward(sublayer / 2).is_some_and(|own| own == *arithmetic),
            Block::Moe { arithmetic, .. }
            | Block::MoeLocal { arithmetic, .. }
            | Block::Exchange { arithmetic, .. } => *arithmetic == experts,
            Block::MoeShared {
                layer,
                routed,
                shared,
            } => *routed == experts && feed_forward(*layer).is_some_and(|own| own == *shared),
            _ => true,
        });
        if same {
            Ok(())
        } else {
            Err(Error::InvalidConfig(
                "a plan whose product limits aren't the model's".into(),
            ))
        }
    }

    fn lower(&self, stage: &Stage, cx: &mut LowerCx<'_, B, State<B>>) -> Result<()> {
        let (b, c, hyper) = (&*self.backend, &*self.config, self.config.hyper());
        let (shape, rows) = (cx.shape(), cx.sequences.tokens());
        let row = hyper.rows(rows);
        if !cx
            .sequences
            .iter()
            .all(|s| Arc::ptr_eq(s.model(), &self.config))
        {
            return Err(Error::InvalidConfig("a sequence of another model".into()));
        }
        let input = |at: usize| stage.inputs[at];
        let output = |at: usize| stage.outputs[at];
        let own = c.layers.len();
        // Rows of the sublayers, the head and the sums: those of their input, which in the layer that guesses aren't the step's.
        let read = |cx: &LowerCx<'_, B, State<B>>| {
            let x = cx.values.buffer(input(0))?;
            TensorDesc::count_rows(c.dtype, c.hidden, x.byte_len())
        };
        match &stage.block {
            Block::ResidualEnter { sublayer, .. } | Block::ResidualStep { next: sublayer }
                if usize::from(sublayer / 2) >= own =>
            {
                self.plain(stage, cx)
            }
            Block::ResidualMerge { norm: 1, .. } => self.plain(stage, cx),
            Block::DraftInput { decided } => self.draft_join(stage, *decided, cx),
            Block::LastRows { .. } => self.last_rows(stage, cx),
            Block::Embed => {
                let mut embedded = b.alloc(&row)?;
                let tokens = cx.values.buffer(input(0))?;
                b.embed(cx.batch, c.dtype, &self.embed, tokens, &mut embedded)?;
                let mut streams = b.alloc(&hyper.streams(rows))?;
                Residual::<HyperConnections>::start(b, cx.batch, &hyper, &embedded, &mut streams)?;
                cx.values.bind(output(0), Bound::Buffer(streams))
            }
            Block::ResidualEnter { .. }
            | Block::ResidualStep { .. }
            | Block::ResidualExit
            | Block::ResidualMerge { .. } => self.residual(rows, stage, cx),
            Block::Attention { sublayer, .. } => {
                let rows = read(cx)?;
                self.attention(sublayer / 2, rows, stage, cx)
            }
            Block::FeedForward {
                sublayer,
                arithmetic,
            } => {
                let layer = sublayer / 2;
                let loaded = self.sublayers(layer)?.feed_forward;
                let (params, weights) = loaded.ok_or_else(|| {
                    Error::InvalidConfig(format!("layer {layer} has no feed-forward layer"))
                })?;
                let mut out = b.alloc(&hyper.rows(read(cx)?))?;
                let x = cx.values.buffer(input(0))?;
                let terms = self.feed_forward_terms(layer)?;
                let choices = arithmetic.into();
                b.feed_forward_with::<T>(cx.batch, params, weights, &choices, &terms, x, &mut out)?;
                cx.values.bind(output(0), Bound::Buffer(out))
            }
            Block::Add => {
                let mut out = b.alloc(&hyper.rows(read(cx)?))?;
                let v = &*cx.values;
                b.add(
                    cx.batch,
                    c.dtype,
                    v.buffer(input(0))?,
                    v.buffer(input(1))?,
                    &mut out,
                )?;
                cx.values.bind(output(0), Bound::Buffer(out))
            }
            Block::Router { layer, .. } => {
                let rows = read(cx)?;
                self.router(*layer, rows, stage, cx)
            }
            Block::Moe {
                layer, arithmetic, ..
            } => {
                let rows = read(cx)?;
                self.moe(*layer, arithmetic, rows, stage, cx)
            }
            Block::Head => {
                let mut logits = b.alloc_unset(&TensorDesc::new(c.dtype, [read(cx)?, c.vocab]))?;
                let head = (c.dtype, Choices::new(c, shape).head());
                let (x, term) = (cx.values.buffer(input(0))?, borrow_slot(&self.terms.head));
                product_with::<B, Quant<P>, T>(
                    b,
                    cx.batch,
                    head,
                    &self.head,
                    term,
                    x,
                    &mut logits,
                )?;
                cx.values.bind(output(0), Bound::Buffer(logits))
            }
            _ => Err(Error::Unsupported(stage.block.name())),
        }
    }
}

impl<B, P, S, D, T> Glm5<B, P, S, D, T>
where
    T: ExactTerm<B>,
    P: Parts<Route: Routes<B>>,
    S: ExpertStore<B>,
    D: RunsRouted<B, P::Experts, P::Route>,
    B: Linear<Quant<P>> + MoeCombine,
    By<P>: RunsExperts<B, P::Experts>,
{
    /// From a route on the device, the rest of what started early, or all from a route on the host.
    fn moe(
        &self,
        layer: u16,
        arithmetic: &RecordArithmetic,
        rows: usize,
        stage: &Stage,
        cx: &mut LowerCx<'_, B, State<B>>,
    ) -> Result<()> {
        let out = self.backend.alloc(&self.config.hyper().rows(rows))?;
        (self.routed_parts()).moe::<By<P>, _>((layer, arithmetic), out, stage, cx)
    }
}

impl<B, P, S, D, T> Glm5<B, P, S, D, T>
where
    T: ExactTerm<B>,
    P: Parts<Route: Routes<B>>,
    B: Linear<Quant<P>>,
{
    /// Appends the feed-forward sublayer of `layer`, of `kind`, on `input`, to the plan of a model with `own` layers. `tokens` are
    /// the step's. Returns its output.
    fn feed_forward_stages(
        plan: &mut StepPlan<B>,
        config: &Config,
        choices: &Choices<'_>,
        own: u16,
        (layer, kind, input, tokens): (u16, FeedForwardKind, ValueId, ValueId),
    ) -> ValueId {
        let feed_forward = || Block::FeedForward {
            sublayer: 2 * layer + 1,
            arithmetic: choices.feed_forward(usize::from(layer)).into(),
        };
        if kind == FeedForwardKind::Dense {
            return push::<B, 1>(plan, own, feed_forward(), &[input])[0];
        }
        let picks = Block::Router {
            layer,
            tokens: P::Route::TOKENS,
        };
        let reads = [input, tokens];
        let reads = if P::Route::TOKENS {
            &reads[..]
        } else {
            &reads[..1]
        };
        let [route] = push(plan, own, picks, reads);
        let moe = Block::Moe {
            layer,
            arithmetic: P::Experts::arithmetic(choices.experts()),
            shared: false,
        };
        let [routed] = push(plan, own, moe, &[input, route]);
        if config.shared_experts == 0 {
            return routed;
        }
        let [shared] = push(plan, own, feed_forward(), &[input]);
        push::<B, 1>(plan, own, Block::Add, &[routed, shared])[0]
    }

    /// Appends the layer that guesses, on the step's rows as the head reads them. All pairs go through its attention; in a check or a
    /// decode, the last of each sequence goes on to the head.
    fn draft_stages(
        plan: &mut StepPlan<B>,
        config: &Config,
        choices: &Choices<'_>,
        (own, picked, decided): (u16, bool, Option<(ValueId, ValueId)>),
        rows: ValueId,
    ) -> Result<()> {
        if P::Route::TOKENS {
            return Err(Error::Unsupported("guessing with routes that read tokens"));
        }
        let sublayer = 2 * own;
        // Its picks and the step's tokens, if it decides, and it gives the decision's record too.
        let (x, after) = if let Some((picks, tokens)) = decided {
            let block = Block::DraftInput { decided: true };
            let [x, _record] = push(plan, own, block, &[rows, picks, tokens]);
            (x, tokens)
        } else {
            let after = plan.input(ValueKind::Tokens);
            let [x] = push(
                plan,
                own,
                Block::DraftInput { decided: false },
                &[rows, after],
            );
            (x, after)
        };
        let [input, mix] = push(
            plan,
            own,
            Block::ResidualEnter {
                sublayer,
                previous: false,
            },
            &[x],
        );
        let [attended] = push(
            plan,
            own,
            Block::Attention {
                sublayer,
                passing: Passing::NONE,
            },
            &[input],
        );
        if matches!(plan.shape(), StepShape::Prefill { .. }) {
            return Ok(());
        }
        let step = Block::ResidualStep { next: sublayer + 1 };
        let [sum, input, _] = push(plan, own, step, &[x, attended, mix]);
        let at = (own, config.drafts[0].1, input, after);
        let output = Self::feed_forward_stages(plan, config, choices, own, at);
        let [out] = push(plan, own, Block::Add, &[sum, output]);
        let [row] = push(
            plan,
            own,
            Block::ResidualMerge {
                norm: 1,
                previous: false,
            },
            &[out],
        );
        let [guess] = push(plan, own, Block::Head, &[row]);
        if picked {
            let [_best] = push(plan, own, Block::Best, &[guess]);
        }
        Ok(())
    }

    /// Until [`land`](Self::land) reads it, the route is on the device.
    fn router(
        &self,
        layer: u16,
        rows: usize,
        stage: &Stage,
        cx: &mut LowerCx<'_, B, State<B>>,
    ) -> Result<()> {
        let weights = self.sublayers(layer)?.router;
        let weights =
            weights.ok_or_else(|| Error::InvalidConfig(format!("layer {layer} has no router")))?;
        self.routed_parts().router(weights, rows, stage, cx)
    }
}

impl<B, P, S, D, T> Glm5<B, P, S, D, T>
where
    T: ExactTerm<B>,
    P: Parts<Route: Routes<B>>,
    B: Linear<Quant<P>> + DeltaAttention<Quant<P>> + LatentAttention<Quant<P>>,
{
    fn attention(
        &self,
        layer: u16,
        rows: usize,
        stage: &Stage,
        cx: &mut LowerCx<'_, B, State<B>>,
    ) -> Result<()> {
        let (b, c) = (&*self.backend, &*self.config);
        let weights = self.sublayers(layer)?.attention;
        let mut out = b.alloc(&c.latent.rows(rows))?;
        let shape = cx.shape();
        let views = cx.sequences.held(layer)?;
        let x = cx.values.buffer(stage.inputs[0])?;
        match weights {
            Attention::Delta(weights, [decay, gate]) => {
                let arithmetic = Choices::new(c, shape).delta(*decay, *gate);
                let mut sequences = views
                    .into_iter()
                    .map(|view| match view {
                        LayerView::Delta(own) => Ok(own),
                        _ => Err(mismatch(layer)),
                    })
                    .collect::<Result<Vec<_>>>()?;
                b.delta_attention(
                    cx.batch,
                    &c.delta,
                    weights,
                    &arithmetic,
                    x,
                    &mut sequences,
                    &mut out,
                )?;
            }
            Attention::Latent(weights, rank) => {
                let arithmetic = Choices::new(c, shape).latent(*rank);
                let mut sequences = views
                    .into_iter()
                    .map(|view| match view {
                        LayerView::Latent(view) => {
                            let chunks = chunks(c, shape, view.start, view.rows);
                            let mut own = view.record(b, cx.batch)?;
                            own.chunks = chunks;
                            Ok(own)
                        }
                        _ => Err(mismatch(layer)),
                    })
                    .collect::<Result<Vec<_>>>()?;
                b.latent_attention(
                    cx.batch,
                    &c.latent,
                    weights,
                    &arithmetic,
                    x,
                    &mut sequences,
                    &mut out,
                )?;
            }
        }
        cx.values.bind(stage.outputs[0], Bound::Buffer(out))
    }
}

impl<B, P, S, D, T> Glm5<B, P, S, D, T>
where
    T: ExactTerm<B>,
    P: Parts<Route: Routes<B>>,
    B: Linear<Quant<P>> + Residual<HyperConnections>,
{
    fn residual(
        &self,
        rows: usize,
        stage: &Stage,
        cx: &mut LowerCx<'_, B, State<B>>,
    ) -> Result<()> {
        let (b, hyper) = (&*self.backend, self.config.hyper());
        let row = hyper.rows(rows);
        let input = |at: usize| stage.inputs[at];
        let output = |at: usize| stage.outputs[at];
        match stage.block {
            Block::ResidualEnter { sublayer, .. } => {
                let weights = &self.at(sublayer / 2)?.residuals[usize::from(sublayer % 2)];
                let mut entered = b.alloc(&row)?;
                let streams = cx.values.buffer(input(0))?;
                let mix = Residual::<HyperConnections>::enter(
                    b,
                    cx.batch,
                    &hyper,
                    weights,
                    streams,
                    None,
                    &mut entered,
                )?;
                cx.values.bind(output(0), Bound::Buffer(entered))?;
                cx.values.bind(output(1), Bound::Mix(mix))
            }
            Block::ResidualStep { next } => {
                let weights = &self.at(next / 2)?.residuals[usize::from(next % 2)];
                let (mut streams, mut entered) = (b.alloc(&hyper.streams(rows))?, b.alloc(&row)?);
                let v = &*cx.values;
                let mix = Residual::<HyperConnections>::step(
                    b,
                    cx.batch,
                    &hyper,
                    weights,
                    v.buffer(input(0))?,
                    v.buffer(input(1))?,
                    v.mix(input(2))?,
                    &mut streams,
                    &mut entered,
                )?;
                cx.values.bind(output(0), Bound::Buffer(streams))?;
                cx.values.bind(output(1), Bound::Buffer(entered))?;
                cx.values.bind(output(2), Bound::Mix(mix))
            }
            Block::ResidualExit => {
                let mut streams = b.alloc(&hyper.streams(rows))?;
                let v = &*cx.values;
                let (old, out, mix) = (v.buffer(input(0))?, v.buffer(input(1))?, v.mix(input(2))?);
                Residual::<HyperConnections>::exit(
                    b,
                    cx.batch,
                    &hyper,
                    old,
                    out,
                    mix,
                    &mut streams,
                )?;
                cx.values.bind(output(0), Bound::Buffer(streams))
            }
            Block::ResidualMerge { .. } => {
                let mut merged = b.alloc(&row)?;
                let streams = cx.values.buffer(input(0))?;
                Residual::<HyperConnections>::merge(
                    b,
                    cx.batch,
                    &hyper,
                    &self.norm,
                    streams,
                    None,
                    &mut merged,
                )?;
                cx.values.bind(output(0), Bound::Buffer(merged))
            }
            _ => Err(Error::Unsupported(stage.block.name())),
        }
    }
}

impl<B, P, S, D, T> Glm5<B, P, S, D, T>
where
    T: ExactTerm<B>,
    P: Parts<Route: Routes<B>>,
    B: Embedding<Quant<P>> + CopyRows + DecideTokens + RmsNorm + Residual<Plain>,
{
    /// The input of the layer that guesses: for each sequence, the row that waited, if one did, and the step's rows, each beside the
    /// embedding of the token after it. Records how many pairs there are, and keeps the row that waits after the step, if one does.
    /// The room's pairs after them get the rows' own embeddings: what they give isn't kept.
    fn draft_join(
        &self,
        stage: &Stage,
        decided: bool,
        cx: &mut LowerCx<'_, B, State<B>>,
    ) -> Result<()> {
        let (b, c) = (&*self.backend, &*self.config);
        let own = u16::try_from(c.layers.len())
            .map_err(|_| Error::InvalidConfig("too many layers".into()))?;
        let (shape, width) = (cx.shape(), c.hidden * c.dtype.size_bytes());
        let waits = matches!(shape, StepShape::Prefill { .. });
        let tokens: Vec<_> = cx.sequences.iter().map(StepSequence::tokens).collect();
        let held = cx.sequences.held(own + 1)?;
        let mut views = held
            .into_iter()
            .map(|view| match view {
                LayerView::Waiting(view) => Ok(view),
                _ => Err(mismatch(own + 1)),
            })
            .collect::<Result<Vec<_>>>()?;
        // Decided on the device: the tokens after the pairs fill the room, and the record goes with the step.
        let written = if decided {
            let [view] = &mut views[..] else {
                return Err(Error::Unsupported(
                    "checks of several sequences that the device decides",
                ));
            };
            let at = (shape, stage);
            let (record, after) = self.decide_on_device(cx.batch, cx.values, at, view)?;
            cx.values.bind(stage.outputs[1], Bound::Buffer(record))?;
            Some(after)
        } else {
            None
        };
        let rows = cx.values.buffer(stage.inputs[0])?;
        let after = match &written {
            Some(after) => after,
            None => cx.values.buffer(stage.inputs[1])?,
        };
        // A first prompt chunk of one token has none.
        let count = match after.byte_len() {
            0 => 0,
            len => TensorDesc::count_rows(DType::U32, 1, len)?,
        };
        // A check has one sequence, whose count the host chose. Several decode one token each.
        let pairs: Vec<_> = match &views[..] {
            [_] => vec![count],
            _ => views
                .iter()
                .map(|view| view.room() - usize::from(waits))
                .collect(),
        };
        if pairs.iter().sum::<usize>() != count {
            return Err(Error::Shape(format!(
                "{count} tokens after the rows of {pairs:?} pairs"
            )));
        }
        if !decided {
            for (view, &pairs) in views.iter_mut().zip(&pairs) {
                view.decide(Decided { pairs, waits })?;
            }
        }
        let room: usize = views.iter().map(WaitingView::room).sum();
        let desc = |rows| TensorDesc::new(c.dtype, [rows, c.hidden]);
        // Embedded first: on some backends the embedding checks its tokens on the host, which then waits for what is before it.
        let tokens_after = self.embed_after(cx.batch, (after, count), decided)?;
        // The rows, and the embeddings beside them, copied where a row waited or the room has pairs that aren't. Every scratch
        // buffer here is written whole.
        let copied;
        let paired = if views.iter().all(|view| view.kept.is_none()) {
            rows
        } else {
            let mut paired = b.alloc_unset(&desc(room))?;
            pair_rows(b, cx.batch, width, rows, (&views, &tokens), &mut paired)?;
            copied = paired;
            &copied
        };
        let filled;
        let embedded = match &tokens_after {
            Some(all) if count == room => all,
            _ => {
                let mut embedded = b.alloc_unset(&desc(room))?;
                embed_beside(
                    b,
                    cx.batch,
                    width,
                    (tokens_after.as_ref(), paired),
                    &views,
                    &pairs,
                    &mut embedded,
                )?;
                filled = embedded;
                &filled
            }
        };
        let joined = self.join(cx.batch, shape, [embedded, paired])?;
        // The step's row that waits after it.
        let mut at = 0;
        for ((view, &pairs), &tokens) in views.iter_mut().zip(&pairs).zip(&tokens) {
            if waits {
                let row = at + pairs - usize::from(view.kept.is_some());
                let from = [CacheRows {
                    buffer: rows,
                    start: row,
                    rows: 1,
                }];
                b.copy_rows(cx.batch, width, &from, view.next)?;
            }
            at += tokens;
        }
        cx.values.bind(stage.outputs[0], Bound::Buffer(joined))
    }

    /// The embeddings of the `count` tokens `after` the pairs' rows, if there are any: tokens that the device wrote, if `written`.
    fn embed_after(
        &self,
        batch: &mut B::Batch,
        (after, count): (&B::Buffer, usize),
        written: bool,
    ) -> Result<Option<B::Buffer>> {
        let (b, c) = (&*self.backend, &*self.config);
        if count == 0 {
            return Ok(None);
        }
        let mut out = b.alloc_unset(&TensorDesc::new(c.dtype, [count, c.hidden]))?;
        if written {
            b.embed_written(batch, c.dtype, &self.embed, after, &mut out)?;
        } else {
            b.embed(batch, c.dtype, &self.embed, after, &mut out)?;
        }
        Ok(Some(out))
    }

    /// Encodes what a check keeps, decided from its rows' picks and its tokens, and gives the decision's record and the tokens after
    /// the pairs, the room full. The same record, written alongside, goes with the step, which reads it once its work has succeeded.
    fn decide_on_device(
        &self,
        batch: &mut B::Batch,
        values: &Bindings<B>,
        (shape, stage): (StepShape, &Stage),
        view: &mut WaitingView<'_, B>,
    ) -> Result<(B::Buffer, B::Buffer)> {
        let b = &*self.backend;
        if shape
            != (StepShape::Verify {
                draft: view.rows - 1,
            })
        {
            return Err(Error::Unsupported(
                "decisions on the device of steps other than checks",
            ));
        }
        let words = |count| TensorDesc::new(DType::U32, [count]);
        let (mut record, mut kept, mut after) = (
            b.alloc_unset(&words(Decision::WORDS))?,
            b.alloc_unset(&words(Decision::WORDS))?,
            b.alloc_unset(&words(view.room()))?,
        );
        let picks = values.buffer(stage.inputs[1])?;
        let tokens = values.buffer(stage.inputs[2])?;
        b.decide(
            batch,
            picks,
            tokens,
            view.kept.is_some(),
            [&mut record, &mut kept],
            &mut after,
        )?;
        view.decide_on_device(kept)?;
        Ok((record, after))
    }

    /// The last row of each sequence.
    fn last_rows(&self, stage: &Stage, cx: &mut LowerCx<'_, B, State<B>>) -> Result<()> {
        let (b, c) = (&*self.backend, &*self.config);
        let mut last = Vec::new();
        let mut at = 0;
        for sequence in cx.sequences.iter() {
            at += sequence.tokens();
            let row = at.checked_sub(1);
            last.push(row.ok_or_else(|| Error::Shape("no last row of no rows".into()))?);
        }
        let x = cx.values.buffer(stage.inputs[0])?;
        let from: Vec<_> = (last.iter())
            .map(|&start| CacheRows {
                buffer: x,
                start,
                rows: 1,
            })
            .collect();
        let mut out = b.alloc_unset(&TensorDesc::new(c.dtype, [last.len(), c.hidden]))?;
        b.copy_rows(cx.batch, c.hidden * c.dtype.size_bytes(), &from, &mut out)?;
        cx.values.bind(stage.outputs[0], Bound::Buffer(out))
    }

    /// The embeddings and the rows of the layer that guesses, each normalized, then side by side, the embedding first, and down to one
    /// row.
    fn join(
        &self,
        batch: &mut B::Batch,
        shape: StepShape,
        [embedded, paired]: [&B::Buffer; 2],
    ) -> Result<B::Buffer> {
        let (b, c, draft) = (&*self.backend, &*self.config, self.draft()?);
        let rows = TensorDesc::count_rows(c.dtype, c.hidden, paired.byte_len())?;
        let desc = TensorDesc::new(c.dtype, [rows, c.hidden]);
        let norm = NormParams {
            dtype: c.dtype,
            width: c.hidden,
            eps: c.norm_eps,
        };
        let (mut embeddings, mut normed) = (b.alloc_unset(&desc)?, b.alloc_unset(&desc)?);
        b.rms_norm(
            batch,
            &norm,
            &draft.embedding_norm,
            embedded,
            &mut embeddings,
        )?;
        b.rms_norm(batch, &norm, &draft.row_norm, paired, &mut normed)?;
        let mut sides = b.alloc_unset(&TensorDesc::new(c.dtype, [rows, 2 * c.hidden]))?;
        let from = (0..rows).flat_map(|row| {
            [&embeddings, &normed].map(|buffer| CacheRows {
                buffer,
                start: row,
                rows: 1,
            })
        });
        let width = c.hidden * c.dtype.size_bytes();
        b.copy_rows(batch, width, &from.collect::<Vec<_>>(), &mut sides)?;
        let mut joined = b.alloc_unset(&desc)?;
        let arithmetic = (c.dtype, Choices::new(c, shape).join());
        let term = borrow_slot(&self.terms.join);
        product_with::<B, Quant<P>, T>(
            b,
            batch,
            arithmetic,
            &draft.join,
            term,
            &sides,
            &mut joined,
        )?;
        Ok(joined)
    }

    /// The residuals of the layer that guesses: a norm of the input, and a sum. The second goes on with the last pair of each
    /// sequence only.
    fn plain(&self, stage: &Stage, cx: &mut LowerCx<'_, B, State<B>>) -> Result<()> {
        let (b, c, draft) = (&*self.backend, &*self.config, self.draft()?);
        let params = PlainParams {
            dtype: c.dtype,
            hidden: c.hidden,
            norm_eps: c.norm_eps,
            rounding: NormRounding::Twice,
        };
        let desc = |rows| TensorDesc::new(c.dtype, [rows, c.hidden]);
        let width = c.hidden * c.dtype.size_bytes();
        let x = cx.values.buffer(stage.inputs[0])?;
        let rows = TensorDesc::count_rows(c.dtype, c.hidden, x.byte_len())?;
        match stage.block {
            Block::ResidualEnter { .. } => {
                let mut input = b.alloc_unset(&desc(rows))?;
                let weights = &draft.layer.residuals[0];
                let mix =
                    Residual::<Plain>::enter(b, cx.batch, &params, weights, x, None, &mut input)?;
                cx.values.bind(stage.outputs[0], Bound::Buffer(input))?;
                cx.values.bind(stage.outputs[1], Bound::Mix(mix))
            }
            Block::ResidualStep { .. } => {
                let own = u16::try_from(c.layers.len())
                    .map_err(|_| Error::InvalidConfig("too many layers".into()))?;
                let attended = cx.values.buffer(stage.inputs[1])?;
                let mut last = Vec::new();
                let mut at = 0;
                let held = cx.sequences.held(own + 1)?;
                // Decided on the device: the pair that goes on is where the record says, once the work runs. Its sum is the plain
                // residual's exit, read in place.
                if let [LayerView::OnDevice { record, .. }] = &held[..] {
                    let Mix::Unit = cx.values.mix(stage.inputs[2])? else {
                        return Err(Error::Shape("a plain residual has no mix".into()));
                    };
                    let (mut sum, mut input) = (b.alloc_unset(&desc(1))?, b.alloc_unset(&desc(1))?);
                    let weights = &draft.layer.residuals[1];
                    let mix = cx.batch.atomically(|batch| {
                        let rows = [x, attended];
                        b.add_row_at(batch, c.dtype, c.hidden, rows, (*record, 3), &mut sum)?;
                        Residual::<Plain>::enter(b, batch, &params, weights, &sum, None, &mut input)
                    })?;
                    drop(held);
                    cx.values.bind(stage.outputs[0], Bound::Buffer(sum))?;
                    cx.values.bind(stage.outputs[1], Bound::Buffer(input))?;
                    return cx.values.bind(stage.outputs[2], Bound::Mix(mix));
                }
                for view in held {
                    let LayerView::Decided { room, decided } = view else {
                        return Err(mismatch(own + 1));
                    };
                    let pair = decided
                        .pairs
                        .checked_sub(1)
                        .ok_or_else(|| Error::Shape("a guess after no pair".into()))?;
                    last.push(at + pair);
                    at += room;
                }
                let mut picked = |buffer| -> Result<B::Buffer> {
                    let from: Vec<_> = last
                        .iter()
                        .map(|&start| CacheRows {
                            buffer,
                            start,
                            rows: 1,
                        })
                        .collect();
                    let mut out = b.alloc_unset(&desc(last.len()))?;
                    b.copy_rows(cx.batch, width, &from, &mut out)?;
                    Ok(out)
                };
                // Copied, unless they are all the rows already.
                let whole = last.iter().copied().eq(0..rows);
                let (own_x, own_attended);
                let (x, attended) = if whole {
                    (x, attended)
                } else {
                    (own_x, own_attended) = (picked(x)?, picked(attended)?);
                    (&own_x, &own_attended)
                };
                let (mut sum, mut input) = (
                    b.alloc_unset(&desc(last.len()))?,
                    b.alloc_unset(&desc(last.len()))?,
                );
                let weights = &draft.layer.residuals[1];
                let mix = cx.values.mix(stage.inputs[2])?;
                let mix = Residual::<Plain>::step(
                    b, cx.batch, &params, weights, x, attended, mix, &mut sum, &mut input,
                )?;
                cx.values.bind(stage.outputs[0], Bound::Buffer(sum))?;
                cx.values.bind(stage.outputs[1], Bound::Buffer(input))?;
                cx.values.bind(stage.outputs[2], Bound::Mix(mix))
            }
            Block::ResidualMerge { .. } => {
                let mut out = b.alloc_unset(&desc(rows))?;
                Residual::<Plain>::merge(b, cx.batch, &params, &draft.out_norm, x, None, &mut out)?;
                cx.values.bind(stage.outputs[0], Bound::Buffer(out))
            }
            _ => Err(Error::Unsupported(stage.block.name())),
        }
    }
}

/// Writes into `out` each sequence's row that waited, if one did, then its rows of the step, from `rows`.
fn pair_rows<B: CopyRows>(
    backend: &B,
    batch: &mut B::Batch,
    width: usize,
    rows: &B::Buffer,
    (views, tokens): (&[WaitingView<'_, B>], &[usize]),
    out: &mut B::Buffer,
) -> Result<()> {
    let mut from = Vec::new();
    let mut at = 0;
    for (view, &tokens) in views.iter().zip(tokens) {
        let kept = view.kept.map(|buffer| CacheRows {
            buffer,
            start: 0,
            rows: 1,
        });
        from.extend(kept);
        from.push(CacheRows {
            buffer: rows,
            start: at,
            rows: tokens,
        });
        at += tokens;
    }
    backend.copy_rows(batch, width, &from, out)
}

/// Writes into `out` each sequence's embeddings of the tokens after its pairs, then, for the rest of its room, its rows themselves.
fn embed_beside<B: CopyRows>(
    backend: &B,
    batch: &mut B::Batch,
    width: usize,
    (embedded, paired): (Option<&B::Buffer>, &B::Buffer),
    views: &[WaitingView<'_, B>],
    pairs: &[usize],
    out: &mut B::Buffer,
) -> Result<()> {
    let mut from = Vec::new();
    let (mut done, mut at) = (0, 0);
    for (view, &pairs) in views.iter().zip(pairs) {
        let filled = embedded.map(|buffer| CacheRows {
            buffer,
            start: done,
            rows: pairs,
        });
        from.extend(filled);
        from.push(CacheRows {
            buffer: paired,
            start: at + pairs,
            rows: view.room() - pairs,
        });
        (done, at) = (done + pairs, at + view.room());
    }
    backend.copy_rows(batch, width, &from, out)
}

/// Where a sequence's `rows` rows after position `start` round, in a step of `shape`. How many sequences share the step
/// doesn't matter.
///
/// In the native profile, every row rounds once. In replays, a decoded or verified row, or one of a short prompt chunk,
/// rounds once if its keys are chosen by the index. Everything else, dense rows and longer prompt chunks, rounds in stages.
fn chunks(config: &Config, shape: StepShape, start: usize, rows: usize) -> Vec<Chunk> {
    if config.profile == Profile::Native {
        return vec![Chunk {
            rows,
            rounding: Rounding::Once,
        }];
    }
    if matches!(shape, StepShape::Prefill { tokens } if tokens > DECODE_ROWS) {
        return vec![Chunk {
            rows,
            rounding: Rounding::Staged,
        }];
    }
    (0..rows)
        .map(|r| {
            let sparse = config.latent.index.is_some_and(|i| start + r + 1 > i.topk);
            Chunk {
                rows: 1,
                rounding: if sparse {
                    Rounding::Once
                } else {
                    Rounding::Staged
                },
            }
        })
        .collect()
}

fn mismatch(layer: u16) -> Error {
    Error::InvalidConfig(format!("layer {layer}'s state isn't for its attention"))
}

/// Each layer's attention writes its own state. Of a model with `own` layers, the layer that guesses has the next one, and the
/// state after it is the row that waits: its input writes that, and its second residual reads which row goes on.
fn states(block: &Block, own: u16) -> Vec<StateUse> {
    let waiting = |effect| {
        vec![StateUse {
            state: own + 1,
            effect,
        }]
    };
    match block {
        Block::Attention { sublayer, .. } => vec![StateUse {
            state: sublayer / 2,
            effect: Effect::Writes,
        }],
        Block::DraftInput { .. } => waiting(Effect::Writes),
        Block::ResidualStep { next } if next / 2 == own => waiting(Effect::ReadsStep),
        _ => Vec::new(),
    }
}

/// Appends `block` with fresh outputs, to the plan of a model with `own` layers.
fn push<B: Backend, const N: usize>(
    plan: &mut StepPlan<B>,
    own: u16,
    block: Block,
    inputs: &[ValueId],
) -> [ValueId; N] {
    let kinds = block.signature().outputs;
    let outputs: Vec<_> = kinds.into_iter().map(|kind| plan.value(kind)).collect();
    let states = states(&block, own);
    plan.push_stateful(block, Lane::Gpu, inputs, outputs.as_slice(), states);
    outputs.try_into().expect("the block's outputs")
}

/// Where its parts are:
///
/// ```
/// use rheon_arch_glm5::{Glm5, Preset};
/// use rheon_backend_cpu::Backend;
/// use rheon_core::{Dense, ExpertStore, capability::ExactOn};
///
/// fn exact<A: ExactOn<Backend>>() {}
/// fn check<S: ExpertStore<Backend>>() {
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
/// fn check<S: ExpertStore<Backend>>() {
///     exact::<Glm5<Backend, MyParts, S>>();
/// }
/// ```
impl<B, P, S, D, T> ExactOn<B> for Glm5<B, P, S, D, T>
where
    T: ExactTerm<B>,
    Self: Architecture<B>,
    P: Parts<Route: ExactRoutes<B>>,
    B: ExactLinear<Quant<P>>
        + ExactFeedForward<Quant<P>>
        + ExactDeltaAttention<Quant<P>>
        + ExactLatentAttention<Quant<P>>
        + MoeCombine
        + ExactResidual<HyperConnections>
        + ExactResidual<Plain>,
    By<P>: ExactExperts<B, P::Experts>,
    D: ExactRouted<B, P::Experts, P::Route>,
{
}

impl<B, P, S, D, T> Drive<B> for Glm5<B, P, S, D, T>
where
    T: ExactTerm<B>,
    P: Parts<Route: Routes<B>>,
    S: ExpertStore<B>,
    D: RunsRouted<B, P::Experts, P::Route>,
    B: Add
        + DecideTokens
        + Embedding<Quant<P>>
        + FeedForward<Quant<P>>
        + DeltaAttention<Quant<P>>
        + LatentAttention<Quant<P>>
        + MoeCombine
        + Residual<HyperConnections>
        + Residual<Plain>
        + CopyRows
        + RmsNorm,
    By<P>: RunsExperts<B, P::Experts>,
{
    type Landing = RouteBoundary;

    fn ends(&self) -> &[u32] {
        &self.config.ends
    }

    fn scores(&self) -> (DType, usize) {
        (self.config.dtype, self.config.vocab)
    }

    fn scoring(&self) -> Scoring {
        Scoring {
            last_only: true,
            picks: true,
        }
    }

    fn draft(&self, plan: &StepPlan<B>, picked: bool) -> Option<Drafting> {
        let (stage, after) = Self::draft_input(plan)?;
        if matches!(plan.shape(), StepShape::Prefill { .. }) {
            return Some(Drafting::Known { after });
        }
        // The model's head, then the extra layer's: the second is the guess.
        let head = if picked { Block::Best } else { Block::Head };
        let heads = plan.stages().iter().filter(|s| s.block == head);
        let guess = heads.filter_map(|s| s.outputs.first().copied()).nth(1)?;
        Some(Drafting::Decided {
            stage,
            after,
            guess,
        })
    }

    fn known_after(&self, state: &State<B>, tokens: &[u32]) -> Result<Vec<u32>> {
        state.successors(tokens, tokens.len(), None)
    }

    fn decided_after(
        &self,
        state: &State<B>,
        tokens: &[u32],
        kept: usize,
        next: u32,
    ) -> Result<Vec<u32>> {
        state.successors(tokens, kept, Some(next))
    }

    fn cuts(&self, plan: &StepPlan<B>) -> (Vec<Cut>, Vec<RouteBoundary>) {
        Self::cuts(self, plan)
    }

    fn land<Q: Queue<B>>(
        &self,
        at: &mut Boundary<'_, B, Q>,
        landing: &RouteBoundary,
        values: &mut Bindings<B>,
    ) -> Result<()> {
        Self::land(self, at, landing, values)
    }
}
