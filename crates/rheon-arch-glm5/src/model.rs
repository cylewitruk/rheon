//! Weights, step plans and their lowering.

use std::{marker::PhantomData, ops::Deref, sync::Arc};

use rheon_core::{
    Architecture, Backend, Boundary, Completion as _, Cut, DType, DenseMatrix, DeviceBuffer as _,
    Error, ExpertCatalog, ExpertLayout, ExpertParams, ExpertStore, Experts, HostMatrix as _,
    Layout as _, Lease, Picks, Priority, Profile, QuantFormat, Queue, RecordArithmetic,
    RecordLayout, Records as _, Result, Set, TensorDesc, TensorSource, WeightArithmetic,
    capability::ExactOn,
    ir::{
        Bindings, Block, Bound, Early, Effect, Lane, PlanCtx, Stage, StateUse, StepPlan, StepShape,
        ValueId, ValueKind,
    },
    lower::LowerCx,
};
use rheon_layers_attn::{
    Chunk, ExactLatentAttention, IndexWeights, LatentAttention, LatentWeights, Rounding,
};
use rheon_layers_base::{
    Add, CopyRows, Embedding, ExactLinear, Linear,
    load::{self, check_matrix, f32s, values},
};
use rheon_layers_ffn::{ExactFeedForward, FeedForward, SwigluParams, SwigluWeights};
use rheon_layers_moe::{
    Best, ExactExperts, ExactRouted, ExactRoutes, Fused, MoeCombine, MoeRouter, OfScores,
    OfScoresParams, OnHost, Own, Parted, PartedParams, PartedWeights, RouteSteps, RouterParams,
    RouterWeights, Routes, RunsExperts, RunsRouted, Sigmoid, Swiglu, request,
};
use rheon_layers_residual::{
    ExactResidual, HyperConnections, HyperWeights, Residual, Streams as _,
};
use rheon_layers_ssm::{DeltaAttention, DeltaWeights, ExactDeltaAttention};

use crate::{
    AttentionKind, Choices, Config, Coverage, FeedForwardKind, LayerView, State,
    limits::DECODE_ROWS,
};

/// Prefix of the text model's tensors.
const PREFIX: &str = "model.language_model.";

enum Attention<M, B: Backend> {
    /// With the ranks of the decay and the output gate.
    Delta(DeltaWeights<M, B>, [usize; 2]),
    /// With the rank of the query.
    Latent(LatentWeights<M, B>, usize),
}

struct Layer<M, B: Backend, R> {
    attention: Attention<M, B>,
    /// The dense layer, or the shared experts, with its settings.
    feed_forward: Option<(SwigluParams, SwigluWeights<M>)>,
    router: Option<R>,
    /// Of the attention sublayer, then of the other.
    residuals: [HyperWeights<B>; 2],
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

/// The model, made of parts `P`, with routed experts from store `S`. Layers that `D` runs go on without the host.
pub struct Glm5<B, P, S, D = OnHost>
where
    P: Parts<Route: Routes<B>>,
    B: Linear<Quant<P>>,
{
    backend: Arc<B>,
    config: Arc<Config>,
    embed: B::Matrix,
    layers: Vec<Layer<B::Matrix, B, RouteWeights<P, B>>>,
    route: <P::Route as Routes<B>>::Params,
    norm: B::Buffer,
    head: B::Matrix,
    catalog: Arc<ExpertCatalog<P::Experts>>,
    experts: S,
    routed: D,
}

/// A plan stage after which a segment ends: unless the route stays on the device, the stages that follow need it on the host.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RouteBoundary {
    /// Index of the first stage after the router.
    pub stage: usize,
    /// The router's layer.
    pub layer: u16,
    /// The tokens that the router reads, if it does.
    pub tokens: Option<ValueId>,
    /// The route.
    pub route: ValueId,
    /// The block of experts that reads it, if nothing else does.
    pub block: Option<RoutedBlock>,
}

/// A block of experts that is the only reader of a route.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RoutedBlock {
    /// Its experts' layer.
    pub layer: u16,
    /// Its inputs.
    pub input: ValueId,
    /// What it writes.
    pub output: ValueId,
    /// Whether they're there when the route is.
    pub is_next: bool,
    /// Which weights its products use.
    pub arithmetic: RecordArithmetic,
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
        let layout = |name: &str| Ok::<_, Error>(self.format.matrix(self.source, name)?.layout());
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
        let layout = |name: &str| Ok::<_, Error>(self.format.matrix(self.source, name)?.layout());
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
        forward("lm_head")?;
        for (layer, (kind, mlp)) in (0..).zip(&p.layers) {
            let name = format!("{PREFIX}layers.{layer}");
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
                let layouts = catalog.layer(layer)?.layouts();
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
        let rank = |part: &str| self.rank(&format!("{name}.{part}"));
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
        let kv = self.format.matrix(self.source, &kv_name)?;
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
        let rank = self.rank(&format!("{name}.q_a_proj"))?;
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
        let attention = format!("{name}.self_attn");
        let (kind, mlp) = p.layers[layer];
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
            residuals: [
                self.residual(p, &name, "attn", "input_layernorm")?,
                self.residual(p, &name, "ffn", "post_attention_layernorm")?,
            ],
        })
    }
}

/// The routed experts of a checkpoint. Reads only its tensors' descriptors.
pub fn catalog<X: GlmExperts>(
    config: &Config,
    format: &X::Quant,
    source: &impl TensorSource,
) -> Result<ExpertCatalog<X>> {
    config.validate()?;
    let mut catalog = ExpertCatalog::default();
    for (layer, (_, kind)) in config.layers.iter().enumerate() {
        if *kind == FeedForwardKind::Experts {
            let at =
                u16::try_from(layer).map_err(|_| Error::InvalidConfig("too many layers".into()))?;
            let names = (0..config.router.experts)
                .map(|e| X::names(&format!("{PREFIX}layers.{layer}.mlp.experts.{e}")))
                .collect::<Vec<_>>();
            catalog.add(format, source, at, X::params(config, layer)?, &names)?;
        }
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
        for (layer, (at, (_, kind))) in (0..).zip(config.layers.iter().enumerate()) {
            if *kind == FeedForwardKind::Experts {
                let experts = catalog.layer(layer)?;
                let params = P::Experts::params(&config, at)?;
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
            }
        }
        let loader = Loader(load::Loader {
            backend: &*backend,
            format,
            source,
        });
        if config.limits.is_some() {
            loader.covered(&config, &catalog, coverage)?;
        }
        let layers = (0..config.layers.len())
            .map(|layer| loader.layer::<P::Route>(&config, layer))
            .collect::<Result<_>>()?;
        let (vocab, hidden) = (config.vocab, config.hidden);
        let route = P::Route::params(&config)?;
        let embed = loader.matrix(&format!("{PREFIX}embed_tokens"), vocab, hidden)?;
        let head = loader.matrix("lm_head", vocab, hidden)?;
        let norm = loader.tensor(&format!("{PREFIX}norm.weight"), &[config.hidden])?;
        Ok(Self {
            config: Arc::new(config),
            embed,
            layers,
            route,
            norm,
            head,
            catalog,
            experts,
            routed: OnHost,
            backend,
        })
    }
}

impl<B, P, S, D> Glm5<B, P, S, D>
where
    P: Parts<Route: Routes<B>>,
    B: Linear<Quant<P>>,
{
    /// The model's settings.
    pub fn config(&self) -> &Config {
        &self.config
    }

    /// Settings of the dense layer or shared experts of `layer`, if it has either.
    pub fn feed_forward(&self, layer: u16) -> Option<SwigluParams> {
        let loaded = self.layers.get(usize::from(layer))?;
        loaded.feed_forward.as_ref().map(|(params, _)| *params)
    }

    /// The same model with another way to run experts whose routes stay on the device, which gets its backend, its experts and their
    /// store. Where `Lists::new` is it, layers all of whose experts stay loaded go on without the host.
    pub fn with_routed<E>(
        self,
        make: impl FnOnce(&B, &ExpertCatalog<P::Experts>, &S) -> Result<E>,
    ) -> Result<Glm5<B, P, S, E>> {
        let routed = make(&self.backend, &self.catalog, &self.experts)?;
        Ok(Glm5 {
            backend: self.backend,
            config: self.config,
            embed: self.embed,
            layers: self.layers,
            route: self.route,
            norm: self.norm,
            head: self.head,
            catalog: self.catalog,
            experts: self.experts,
            routed,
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
}

impl<B, P, S, D> Glm5<B, P, S, D>
where
    P: Parts<Route: Routes<B>>,
    B: Linear<Quant<P>>,
{
    /// Where to end segments of `plan`, as [`encode_segmented`](rheon_core::Step::encode_segmented) takes them: after
    /// each router. At each one, [`land`](Self::land) the route.
    pub fn boundaries(plan: &StepPlan<B>) -> Vec<RouteBoundary> {
        let stages = plan.stages().iter().enumerate();
        stages
            .filter_map(|(at, stage)| match stage.block {
                Block::Router { layer, .. } => Some(RouteBoundary {
                    stage: at + 1,
                    layer,
                    tokens: stage.inputs.get(1).copied(),
                    route: stage.outputs[0],
                    block: only_reader(plan, at, stage.outputs[0]),
                }),
                _ => None,
            })
            .collect()
    }

    /// Where [`encode_segmented`](rheon_core::Step::encode_segmented) has to cut `plan`: after each router. Only the routes that are
    /// returned [land](Self::land), in this order. The others stay on the device.
    pub fn cuts(&self, plan: &StepPlan<B>) -> (Vec<Cut>, Vec<RouteBoundary>)
    where
        D: RunsRouted<B, P::Experts, P::Route>,
    {
        let stays = |boundary: &RouteBoundary| {
            let takes = |block: &RoutedBlock| {
                (self.routed).takes(&self.backend, block.layer, &block.arithmetic)
            };
            boundary.block.as_ref().is_some_and(takes)
        };
        let mut lands = Vec::new();
        let cuts = Self::boundaries(plan).into_iter().map(|boundary| {
            let stage = boundary.stage;
            if stays(&boundary) {
                Cut::Submit(stage)
            } else {
                lands.push(boundary);
                Cut::Land(stage)
            }
        });
        (cuts.collect(), lands)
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
        if let Some(block) = boundary.block.as_ref().filter(|block| block.is_next) {
            self.start(at, boundary, block, values)?;
        }
        at.wait()?;
        let weights = self.at(boundary.layer)?.router.as_ref();
        let weights = weights.ok_or_else(|| {
            Error::InvalidConfig(format!("layer {} has no router", boundary.layer))
        })?;
        let tokens = boundary.tokens.map(|t| values.buffer(t)).transpose()?;
        let route = values.device_route(boundary.route)?;
        let landed = P::Route::land(&self.backend, &self.route, weights, route, tokens)?;
        values.bind(boundary.route, Bound::Route(landed))
    }

    /// Commits what can be of a block before its route is on the host.
    fn start<Q: Queue<B>>(
        &self,
        at: &mut Boundary<'_, B, Q>,
        boundary: &RouteBoundary,
        block: &RoutedBlock,
        values: &mut Bindings<B>,
    ) -> Result<()>
    where
        S: ExpertStore<B>,
        D: RunsRouted<B, P::Experts, P::Route>,
    {
        let (b, layer) = (&*self.backend, block.layer);
        let records = self.catalog.layer(layer)?;
        let picks = values.device_route(boundary.route)?;
        let rows = picks.byte_len() / P::Route::route(&self.route, 1).byte_len().max(1);
        let arithmetic = &block.arithmetic;
        let start = (self.routed).start(
            b,
            &self.experts,
            layer,
            records,
            arithmetic,
            &self.route,
            rows,
        )?;
        let Some(start) = start else { return Ok(()) };
        let x = values.buffer(block.input)?;
        let mut started = None;
        let done = at.early(|batch| {
            let params = records.params();
            let early =
                (self.routed).early(start, b, batch, params, arithmetic, &self.route, picks, x)?;
            started = Some(early);
            Ok(())
        })?;
        let Some(started) = started else {
            return Ok(());
        };
        let early = Early {
            outputs: started.outputs,
            listed: started.listed,
            pins: started.pins,
            done,
        };
        values.bind(block.output, Bound::Early(early))
    }
}

impl<B, P, S, D> Architecture<B> for Glm5<B, P, S, D>
where
    P: Parts<Route: Routes<B>>,
    S: ExpertStore<B>,
    D: RunsRouted<B, P::Experts, P::Route>,
    B: Add
        + CopyRows
        + Embedding<Quant<P>>
        + FeedForward<Quant<P>>
        + DeltaAttention<Quant<P>>
        + LatentAttention<Quant<P>>
        + MoeCombine
        + Residual<HyperConnections>,
    By<P>: RunsExperts<B, P::Experts>,
{
    type Config = Config;
    type State = State<B>;
    type Experts = P::Experts;

    fn experts(&self) -> Option<&ExpertCatalog<P::Experts>> {
        Some(&self.catalog)
    }

    fn plan(config: &Config, shape: StepShape, _: &mut PlanCtx<'_, B>) -> Result<StepPlan<B>> {
        config.validate()?;
        let choices = Choices::new(config, shape);
        let mut plan = StepPlan::new(shape);
        let tokens = plan.input(ValueKind::Tokens);
        let [mut streams] = push(&mut plan, Block::Embed, &[tokens]);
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
                let feed_forward = || Block::FeedForward {
                    sublayer,
                    arithmetic: choices.feed_forward(usize::from(layer)).into(),
                };
                let (input, mix);
                match pending {
                    None => {
                        [input, mix] =
                            push(&mut plan, Block::ResidualEnter { sublayer }, &[streams]);
                    }
                    Some((output, before)) => {
                        let step = Block::ResidualStep { next: sublayer };
                        [streams, input, mix] = push(&mut plan, step, &[streams, output, before]);
                    }
                }
                let output = match kind {
                    None => push(&mut plan, Block::Attention { sublayer }, &[input]),
                    Some(FeedForwardKind::Dense) => push(&mut plan, feed_forward(), &[input]),
                    Some(FeedForwardKind::Experts) => {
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
                        let [route] = push(&mut plan, picks, reads);
                        let moe = Block::Moe {
                            layer,
                            arithmetic: P::Experts::arithmetic(choices.experts()),
                        };
                        let routed: [_; 1] = push(&mut plan, moe, &[input, route]);
                        if config.shared_experts == 0 {
                            routed
                        } else {
                            let [shared] = push(&mut plan, feed_forward(), &[input]);
                            push(&mut plan, Block::Add, &[routed[0], shared])
                        }
                    }
                };
                pending = Some((output[0], mix));
            }
        }
        if let Some((output, mix)) = pending {
            [streams] = push(&mut plan, Block::ResidualExit, &[streams, output, mix]);
        }
        let [row] = push(&mut plan, Block::ResidualMerge { norm: 0 }, &[streams]);
        let [_logits] = push(&mut plan, Block::Head, &[row]);
        Ok(plan)
    }

    fn owns(&self, block: &Block) -> bool {
        matches!(
            block,
            Block::Embed
                | Block::ResidualEnter { .. }
                | Block::ResidualStep { .. }
                | Block::ResidualExit
                | Block::ResidualMerge { norm: 0 }
                | Block::Attention { .. }
                | Block::FeedForward { .. }
                | Block::Add
                | Block::Router { .. }
                | Block::Moe { .. }
                | Block::Head
        )
    }

    fn states(&self, block: &Block) -> Vec<StateUse> {
        states(block)
    }

    /// Attention gets its choices of weights from the model, and the other blocks have them from the plan, so both have
    /// to come from the same limits.
    fn accepts(&self, plan: &StepPlan<B>) -> Result<()> {
        let choices = Choices::new(&self.config, plan.shape());
        let experts = P::Experts::arithmetic(choices.experts());
        let feed_forward = |layer: u16| {
            let layer = usize::from(layer);
            let known = self.config.layers.get(layer);
            known.map(|_| RecordArithmetic::from(choices.feed_forward(layer)))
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
        match &stage.block {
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
            Block::Attention { sublayer } => self.attention(sublayer / 2, rows, stage, cx),
            Block::FeedForward {
                sublayer,
                arithmetic,
            } => {
                let layer = sublayer / 2;
                let loaded = self.at(layer)?.feed_forward.as_ref();
                let (params, weights) = loaded.ok_or_else(|| {
                    Error::InvalidConfig(format!("layer {layer} has no feed-forward layer"))
                })?;
                let mut out = b.alloc(&row)?;
                let x = cx.values.buffer(input(0))?;
                b.feed_forward(cx.batch, params, weights, &arithmetic.into(), x, &mut out)?;
                cx.values.bind(output(0), Bound::Buffer(out))
            }
            Block::Add => {
                let mut out = b.alloc(&row)?;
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
            Block::Router { layer, .. } => self.router(*layer, rows, stage, cx),
            Block::Moe { layer, arithmetic } => self.moe(*layer, arithmetic, rows, stage, cx),
            Block::Head => {
                let mut logits = b.alloc(&TensorDesc::new(c.dtype, [rows, c.vocab]))?;
                b.matmul(
                    cx.batch,
                    c.dtype,
                    Choices::new(c, shape).head(),
                    &self.head,
                    cx.values.buffer(input(0))?,
                    &mut logits,
                )?;
                cx.values.bind(output(0), Bound::Buffer(logits))
            }
            _ => Err(Error::Unsupported(stage.block.name())),
        }
    }
}

impl<B, P, S, D> Glm5<B, P, S, D>
where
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
        let (b, output) = (&*self.backend, stage.outputs[0]);
        let records = self.catalog.layer(layer)?;
        let mut out = b.alloc(&self.config.hyper().rows(rows))?;
        let mut early = cx.values.take_early(output);
        let x = cx.values.buffer(stage.inputs[0])?;
        if let Ok(picks) = cx.values.device_route(stage.inputs[1]) {
            let (params, route) = (records.params(), &self.route);
            (self.routed).block(
                b, cx.batch, layer, params, arithmetic, route, picks, x, &mut out,
            )?;
            return cx.values.bind(output, Bound::Buffer(out));
        }
        let route = cx.values.route(stage.inputs[1])?;
        let picks = Picks::all(route);
        let ask = || request(&self.experts, layer, &picks, Priority::Demand);
        let mut experts = ask();
        if let (Err(Error::Pinned), Some(early)) = (&experts, &mut early) {
            // What started early gives its pins back, but for those that were picked, which would only be loaded again.
            let picked =
                |lease: &Lease<B>| picks.picks.iter().any(|(_, id)| *id == lease.key().expert);
            early.pins.retain(picked);
            early.done.wait_host()?;
            experts = ask();
        }
        let mut experts = experts?;
        if let Some(early) = early {
            experts.retain(|rows| {
                let listed = early.listed.get(usize::from(rows.lease.key().expert));
                listed != Some(&true)
            });
            let outputs = &early.outputs;
            (self.routed).rest(
                b, cx.batch, records, arithmetic, x, route, outputs, experts, &mut out,
            )?;
        } else {
            let params = records.params();
            By::<P>::block(
                b, cx.batch, params, records, arithmetic, x, route, experts, &mut out,
            )?;
        }
        cx.values.bind(output, Bound::Buffer(out))
    }
}

impl<B, P, S, D> Glm5<B, P, S, D>
where
    P: Parts<Route: Routes<B>>,
    B: Linear<Quant<P>>,
{
    /// Until [`land`](Self::land) reads it, the route is on the device.
    fn router(
        &self,
        layer: u16,
        rows: usize,
        stage: &Stage,
        cx: &mut LowerCx<'_, B, State<B>>,
    ) -> Result<()> {
        let weights = self.at(layer)?.router.as_ref();
        let weights =
            weights.ok_or_else(|| Error::InvalidConfig(format!("layer {layer} has no router")))?;
        let x = cx.values.buffer(stage.inputs[0])?;
        let tokens = stage.inputs.get(1);
        let tokens = tokens.map(|&t| cx.values.buffer(t)).transpose()?;
        let mut route = self.backend.alloc(&P::Route::route(&self.route, rows))?;
        let (b, params) = (&*self.backend, &self.route);
        P::Route::encode(b, cx.batch, params, weights, x, tokens, &mut route)?;
        cx.values.bind(stage.outputs[0], Bound::DeviceRoute(route))
    }
}

impl<B, P, S, D> Glm5<B, P, S, D>
where
    P: Parts<Route: Routes<B>>,
    B: Linear<Quant<P>> + DeltaAttention<Quant<P>> + LatentAttention<Quant<P>> + CopyRows,
{
    fn attention(
        &self,
        layer: u16,
        rows: usize,
        stage: &Stage,
        cx: &mut LowerCx<'_, B, State<B>>,
    ) -> Result<()> {
        let (b, c) = (&*self.backend, &*self.config);
        let weights = &self.at(layer)?.attention;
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
                        LayerView::Latent(_) => Err(mismatch(layer)),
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
                        LayerView::Delta(_) => Err(mismatch(layer)),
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

impl<B, P, S, D> Glm5<B, P, S, D>
where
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
            Block::ResidualEnter { sublayer } => {
                let weights = &self.at(sublayer / 2)?.residuals[usize::from(sublayer % 2)];
                let mut entered = b.alloc(&row)?;
                let streams = cx.values.buffer(input(0))?;
                let mix = Residual::<HyperConnections>::enter(
                    b,
                    cx.batch,
                    &hyper,
                    weights,
                    streams,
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
                    &mut merged,
                )?;
                cx.values.bind(output(0), Bound::Buffer(merged))
            }
            _ => Err(Error::Unsupported(stage.block.name())),
        }
    }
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

/// The block of experts that reads `route`, which stage `router` writes, if nothing else does.
fn only_reader<B: Backend>(
    plan: &StepPlan<B>,
    router: usize,
    route: ValueId,
) -> Option<RoutedBlock> {
    let readers = plan.stages().iter();
    let mut readers = readers.filter(|stage| stage.inputs.contains(&route));
    let (Some(stage), None) = (readers.next(), readers.next()) else {
        return None;
    };
    let Block::Moe { layer, arithmetic } = &stage.block else {
        return None;
    };
    let input = stage.inputs[0];
    let made = plan.producer(input);
    Some(RoutedBlock {
        layer: *layer,
        input,
        is_next: made.is_none_or(|made| made <= router),
        output: stage.outputs[0],
        arithmetic: arithmetic.clone(),
    })
}

/// Each layer's attention writes its own state.
fn states(block: &Block) -> Vec<StateUse> {
    match block {
        Block::Attention { sublayer } => vec![StateUse {
            state: sublayer / 2,
            effect: Effect::Writes,
        }],
        _ => Vec::new(),
    }
}

/// Appends `block` with fresh outputs.
fn push<B: Backend, const N: usize>(
    plan: &mut StepPlan<B>,
    block: Block,
    inputs: &[ValueId],
) -> [ValueId; N] {
    let kinds = block.signature().outputs;
    let outputs: Vec<_> = kinds.into_iter().map(|kind| plan.value(kind)).collect();
    let states = states(&block);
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
/// use rheon_layers_moe::{OfScores, Parted, Pick, Sigmoid};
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
impl<B, P, S, D> ExactOn<B> for Glm5<B, P, S, D>
where
    Self: Architecture<B>,
    P: Parts<Route: ExactRoutes<B>>,
    B: ExactLinear<Quant<P>>
        + ExactFeedForward<Quant<P>>
        + ExactDeltaAttention<Quant<P>>
        + ExactLatentAttention<Quant<P>>
        + MoeCombine
        + ExactResidual<HyperConnections>,
    By<P>: ExactExperts<B, P::Experts>,
    D: ExactRouted<B, P::Experts, P::Route>,
{
}
