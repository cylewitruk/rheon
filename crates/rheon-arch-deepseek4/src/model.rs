//! The model's choices, the names of its tensors, and loading it.

use std::{collections::BTreeMap, convert::Infallible, marker::PhantomData, sync::Arc};

use rheon_core::{
    Activations, Backend, CombineOrder, DType, Error, Expert as _, ExpertCatalog, ExpertStore,
    LayerNames, QuantFormat, Result, TableRows, TensorSource,
    ir::{Effect, StateUse},
};
use rheon_decoder::{
    Decoder, Gated, GatedWeights, Layout, Loaded, Model, NoDraft, Part, Routed, Table, TableParams,
    TableWeights, Uses, Work,
    spec::{
        DescribesShortcut as _, HyperSpec, LoadCx, LoadMixer as _, LoadShortcut as _, LoadTokens,
        OpenTables, StateParamsOf,
    },
};
use rheon_layers::{
    base::{Add, Embedding, Linear, Loader, load::values},
    embed::{KeyedGate, NGramIds},
    ffn::{FeedForward, PickWeight, SwigluArithmetic, SwigluParams, SwigluRounding, SwigluWeights},
    moe::{
        Best, MoeBlock, Normalize, OfScores, OfScoresParams, OnHost, Own, Parted, PartedParams,
        PartedWeights, RouteSteps, Routes, RunsRouted, SqrtSoftplus, Swiglu,
    },
    residual::{
        HyperArithmetic, HyperConnections, Merge, MixReads, MixesFrom, NormRounding, PreFrom,
        Residual, WriteBack,
    },
};
use rheon_quant_fp::ScaledRows;

use crate::{Config, NGrams, NGramsSpec, Sparse, SparseOps, SparseSpec, SparseState};

/// DeepSeek-V4.1, with weights in format `Q`, its n-gram tables' rows `H` gathered by the host.
#[derive(Debug)]
pub struct DeepSeek4<Q, H = Infallible>(PhantomData<fn() -> (Q, H)>);

/// Its routed experts: `SwiGLU`s of format `Q`.
pub type Experts<Q> = rheon_core::Set<Swiglu, Q, Own>;

/// How rows are routed, as the authors' code does: the root of the softplus of each logit, the best by those plus a bias, whose
/// weights are divided by their sum and scaled.
pub type Route = Parted<SqrtSoftplus, Best, OfScores>;

/// A DeepSeek-V4.1 on backend `B`, with weights in format `Q`, whose experts come from store `S` and run on the device by `D`, its
/// n-gram tables' rows gathered by the host as `H`.
pub type DeepSeek<B, Q, S, D = OnHost, H = Infallible> =
    Decoder<DeepSeek4<Q, H>, B, Routed<B, Experts<Q>, Route, S, D>>;

/// What a backend runs a DeepSeek-V4.1's layers with, its experts aside.
pub trait DeepSeekOps<Q: QuantFormat>:
    SparseOps<Q>
    + Embedding<Q>
    + FeedForward<Q>
    + Residual<HyperConnections>
    + NGramIds
    + KeyedGate
    + Add
{
}

impl<B, Q: QuantFormat> DeepSeekOps<Q> for B where
    B: SparseOps<Q>
        + Embedding<Q>
        + FeedForward<Q>
        + Residual<HyperConnections>
        + NGramIds
        + KeyedGate
        + Add
{
}

impl<Q: QuantFormat, H: TableRows> Model for DeepSeek4<Q, H> {
    type Config = Config;
    type Quant = Q;
    type Mixer = Sparse;
    type Feed = Gated;
    type Tokens = NGrams<H>;
    type Shortcut = HyperConnections;
    type Ends = Table;
    type Join = NoDraft;

    /// Its routers read the trunk's rows.
    fn rows(config: &Config) -> Option<Activations> {
        Some(Activations {
            dtype: config.dtype,
            width: config.hidden,
        })
    }

    fn layout(config: &Config) -> Result<Layout> {
        layout(config)
    }

    fn ends(config: &Config) -> &[u32] {
        &config.ends
    }

    fn mix_reads(_: &Config) -> MixReads {
        HYPER.mix_reads()
    }

    fn shared_in_sum(_: &Config, _: u16) -> bool {
        true
    }

    fn rows_from_host(_: &Config, _: u16) -> bool {
        true
    }
}

/// How its streams join: each sublayer's input mixed by the previous sublayer's `pre`, mixes from the raw streams, norms rounded once,
/// the write-back rounded once, and the head reading the streams by the last `pre`.
const HYPER: HyperArithmetic = HyperArithmetic {
    pre: PreFrom::Previous,
    mixes: MixesFrom::Raw,
    norm: NormRounding::Once,
    write_back: WriteBack::Once,
    merge: Merge::ByPre,
};

/// Its hyper-connections, of its arithmetic. A sublayer `attn` or `ffn` enters by `{}_norm` and `hc_{}_{fn,base,scale}` beside it;
/// the last merge is a norm.
pub fn hyper(config: &Config) -> HyperSpec {
    let (streams, rounds, mix_eps) = config.streams;
    HyperSpec {
        arithmetic: HYPER,
        ..HyperSpec::new(streams, rounds, config.eps, mix_eps)
    }
}

/// Where each of a model's states and values is: a window for each layer, then the entries and keys of each layer that writes them,
/// then the n-grams'; each index's picks, then the candidates.
struct Numbers<'a> {
    config: &'a Config,
    sources: Vec<usize>,
    indices: Vec<usize>,
}

impl<'a> Numbers<'a> {
    fn of(config: &'a Config) -> Self {
        let layers = 0..config.layers.len();
        Self {
            config,
            sources: layers
                .clone()
                .filter(|&l| config.writes_entries(l))
                .collect(),
            indices: layers.filter(|&l| config.indexes(l)).collect(),
        }
    }

    fn number(at: usize) -> Result<u16> {
        u16::try_from(at).map_err(|_| Error::InvalidConfig(format!("{at} states or values")))
    }

    fn entries(&self, layer: usize) -> Result<u16> {
        let source = self.config.layers[layer]
            .entries
            .ok_or_else(|| Error::InvalidConfig(format!("layer {layer} reads no entries")))?;
        let at = self
            .sources
            .iter()
            .position(|&s| s == source)
            .ok_or_else(|| Error::InvalidConfig(format!("no source {source}")))?;
        Self::number(self.config.layers.len() + at)
    }

    fn ngrams(&self, at: usize) -> Result<u16> {
        Self::number(self.config.layers.len() + self.sources.len() + at)
    }

    fn picks(&self, index: usize) -> Result<u16> {
        let at = self
            .indices
            .iter()
            .position(|&i| i == index)
            .ok_or_else(|| Error::InvalidConfig(format!("no index {index}")))?;
        Self::number(at)
    }

    fn candidates(&self) -> Result<u16> {
        Self::number(self.indices.len())
    }

    /// What layer `layer`'s attention uses.
    fn uses(&self, layer: usize) -> Result<Uses> {
        let c = self.config;
        let used = |state, effect| StateUse { state, effect };
        let mut states = vec![used(Self::number(layer)?, Effect::Writes)];
        let (mut reads, mut writes) = (Vec::new(), Vec::new());
        let at = c.layers[layer];
        if at.ratio > 0 {
            let effect = if c.writes_entries(layer) {
                Effect::Writes
            } else {
                Effect::ReadsStep
            };
            states.push(used(self.entries(layer)?, effect));
            match at.index {
                Some(index) if index == layer => {
                    if c.reads_candidates(layer) {
                        reads.push(self.candidates()?);
                    }
                    if c.picks_read(layer) {
                        writes.push(self.picks(layer)?);
                    }
                    if c.candidates_read(layer) {
                        writes.push(self.candidates()?);
                    }
                }
                Some(index) => reads.push(self.picks(index)?),
                None => {
                    return Err(Error::InvalidConfig(format!(
                        "layer {layer} reads entries no index picks"
                    )));
                }
            }
        }
        Ok(Uses {
            states,
            reads,
            writes,
        })
    }
}

/// Each layer: its n-grams first, if the settings say, then its attention, then its routed and shared experts.
fn layout(config: &Config) -> Result<Layout> {
    let numbers = Numbers::of(config);
    let ngrams = config.ngrams.as_ref().map_or(&[][..], |n| &n.layers[..]);
    let mut layout = Vec::with_capacity(2 * config.layers.len() + ngrams.len());
    for layer in 0..config.layers.len() {
        if let Some(at) = ngrams.iter().position(|&l| l == layer) {
            layout.push(Work::Tokens(StateUse {
                state: numbers.ngrams(at)?,
                effect: Effect::Writes,
            }));
        }
        layout.push(Work::Mixer(numbers.uses(layer)?));
        layout.push(Work::Experts(Numbers::number(layer)?, Some(())));
    }
    Ok(layout)
}

/// The settings of a routed or shared expert of `config`: rounded once, clamped, its pick's weight on its activation.
fn expert(config: &Config) -> SwigluParams {
    SwigluParams {
        dtype: config.dtype,
        hidden: config.hidden,
        intermediate: config.experts.inner,
        clamp: config.experts.limit,
        stacked: false,
        arithmetic: SwigluArithmetic {
            rounding: SwigluRounding::Once,
            weight: PickWeight::Activation,
        },
    }
}

/// The routed experts of each layer, as the authors name them.
pub fn expert_names(config: &Config) -> Result<Vec<LayerNames>> {
    (0..config.layers.len())
        .map(|layer| {
            let experts = (0..config.experts.routed)
                .map(|e| {
                    ["w1", "w3", "w2"]
                        .map(|part| format!("layers.{layer}.ffn.experts.{e}.{part}"))
                        .into()
                })
                .collect();
            Ok(LayerNames {
                layer: Numbers::number(layer)?,
                experts,
                shapes: Swiglu::shapes(&expert(config)),
                optional: false,
            })
        })
        .collect()
}

/// The routed experts of a checkpoint, with gaps for those it lacks. Reads only their descriptors.
pub fn catalog<Q: QuantFormat>(
    config: &Config,
    format: &Q,
    source: &impl TensorSource,
) -> Result<ExpertCatalog<Experts<Q>>> {
    let mut catalog = ExpertCatalog::default();
    for layer in expert_names(config)? {
        catalog.add_held(format, source, expert(config), &layer)?;
    }
    Ok(catalog)
}

/// The route of `config`'s experts.
fn route(config: &Config) -> PartedParams<OfScoresParams> {
    PartedParams {
        dtype: config.dtype,
        logits: DType::F32,
        hidden: config.hidden,
        experts: config.experts.routed,
        top: config.experts.picked,
        weigh: OfScoresParams {
            normalize: Normalize::Several,
            epsilon: 1e-20,
            scale: config.experts.scale,
            to: None,
        },
        order: CombineOrder::ExpertId,
    }
}

/// Reads a DeepSeek-V4.1's tensors.
struct Reader<'a, B: Backend, Q, T> {
    loader: Loader<'a, B, Q, T>,
    config: &'a Config,
}

impl<B: Linear<Q>, Q: QuantFormat, T: TensorSource> Reader<'_, B, Q, T> {
    /// Layer `layer`'s shared expert.
    fn shared(&self, layer: usize) -> Result<(SwigluParams, GatedWeights<B::Matrix, B>)> {
        let c = self.config;
        let inner = c.experts.inner;
        let matrix = |part: &str, rows, cols| {
            self.loader.matrix(
                &format!("layers.{layer}.ffn.shared_experts.{part}"),
                rows,
                cols,
            )
        };
        let weights = GatedWeights::Plain(SwigluWeights {
            gate: matrix("w1", inner, c.hidden)?,
            up: matrix("w3", inner, c.hidden)?,
            down: matrix("w2", c.hidden, inner)?,
        });
        Ok((expert(c), weights))
    }

    /// Layer `layer`'s router: its matrix in `f32`, and the bias it picks by.
    fn router(&self, layer: usize) -> Result<PartedWeights<B, Vec<f32>>> {
        let (matrix, pick) = router(self.config, self.loader.source, layer)?;
        Ok(PartedWeights {
            matrix: self.loader.f32s(&matrix)?,
            bias: None,
            pick,
            eligible: Vec::new(),
        })
    }
}

/// A router as the host reads it: its matrix, a row of each expert, and the bias it picks by, in `f32`.
pub type HostRouter = (Vec<f32>, Vec<f32>);

/// Layer `layer`'s router of a model of `config` in `source`.
fn router(config: &Config, source: &impl TensorSource, layer: usize) -> Result<HostRouter> {
    let (experts, name) = (config.experts.routed, format!("layers.{layer}.ffn.gate"));
    Ok((
        values(source, &format!("{name}.weight"), &[experts, config.hidden])?,
        values(source, &format!("{name}.bias"), &[experts])?,
    ))
}

/// Each layer's router of a model of `config` in `source`, by its number.
pub fn routers(config: &Config, source: &impl TensorSource) -> Result<BTreeMap<u16, HostRouter>> {
    (0..config.layers.len())
        .map(|layer| Ok((Numbers::number(layer)?, router(config, source, layer)?)))
        .collect()
}

/// What layer `layer`'s attention uses of a model of `config`: its states, by their numbers, and the values it reads and writes.
pub fn uses(config: &Config, layer: usize) -> Result<Uses> {
    Numbers::of(config).uses(layer)
}

/// An n-gram table: two planes, its values and its scales, each of rows `R` that the host gathers.
type Planes<R> = ScaledRows<R, R>;

/// Its n-grams, each of its tables of two planes.
type Tokens<R> = NGrams<Planes<R>>;

/// Reads a DeepSeek-V4.1 from `source`, whose matrices are stored in `format`, whose experts, of `catalog`, come from `store` and run
/// by what `routed` makes of them; its attention and n-grams by their descriptions, its n-grams' compressed ids those of token map
/// `map`, of `count` ids, each plane of their tables' rows as `open` opens it.
pub fn load<B, Q, S, D, R>(
    backend: Arc<B>,
    config: &Config,
    (format, source): (&Q, &impl TensorSource),
    (catalog, store): (Arc<ExpertCatalog<Experts<Q>>>, S),
    routed: impl FnOnce(&B, &ExpertCatalog<Experts<Q>>, &S) -> Result<D>,
    (map, open): ((&Arc<[u32]>, u32), &impl OpenTables<Rows = R>),
) -> Result<DeepSeek<B, Q, S, D, Planes<R>>>
where
    B: DeepSeekOps<Q> + RouteSteps + MoeBlock<Swiglu, Q>,
    Q: QuantFormat,
    S: ExpertStore<B> + Send + Sync + 'static,
    D: RunsRouted<B, Experts<Q>, Route>,
    Route: Routes<B, Params = PartedParams<OfScoresParams>, Weights = PartedWeights<B, Vec<f32>>>,
    R: TableRows,
{
    let c = config;
    let r = Reader {
        loader: Loader {
            backend: &*backend,
            format,
            source,
        },
        config: c,
    };
    let (streams, mut cx) = (hyper(c), LoadCx::new(r.loader, c.dtype, c.hidden));
    let numbers = Numbers::of(c);
    let ngrams = c.ngrams.as_ref().map_or(&[][..], |n| &n.layers[..]);

    // Each state's settings, by its number, as the part that writes it says.
    let mut states: Vec<Option<StateParamsOf<Sparse, B, Q>>> = Vec::new();
    let mut put = |state: u16, params| {
        let at = usize::from(state);
        if states.len() <= at {
            states.resize_with(at + 1, || None);
        }
        states[at] = Some(params);
    };

    let mut parts = Vec::with_capacity(2 * c.layers.len() + ngrams.len());
    let mut routers = BTreeMap::new();
    for layer in 0..c.layers.len() {
        let name = |part: &str| format!("layers.{layer}.{part}");
        let at = ngrams.iter().position(|&l| l == layer);
        if let (Some(at), Some(part)) = (at, NGramsSpec::of(c, map, layer)?) {
            let used = StateUse {
                state: numbers.ngrams(at)?,
                effect: Effect::Writes,
            };
            // In the model's states, of the planes `open` opens.
            let (state, load) = (
                LoadTokens::<_, _, SparseState, Tokens<R>, R>::state,
                LoadTokens::<_, _, SparseState, Tokens<R>, R>::load,
            );
            put(used.state, state(&part, &cx)?);
            let (params, weights) = load(&part, &mut cx, &name("engram"), open)?;
            parts.push(Part::tokens(used, params, weights));
        }

        let (sparse, uses) = (SparseSpec::of(c, layer), numbers.uses(layer)?);
        let written = uses
            .states
            .iter()
            .filter(|used| used.effect == Effect::Writes);
        for (used, params) in written.zip(sparse.states(&cx, &uses.states)?) {
            put(used.state, params);
        }
        let (params, weights) = sparse.load(&mut cx, &name("attn"))?;
        let entry = streams.entry(&mut cx, &name("attn"))?;
        parts.push(Part::mixer(uses, params, weights, entry));

        let at = Numbers::number(layer)?;
        let entry = streams.entry(&mut cx, &name("ffn"))?;
        parts.push(Part::experts(at, Some(r.shared(layer)?), entry));
        routers.insert(at, r.router(layer)?);
    }
    let states = (states.into_iter().enumerate())
        .map(|(state, params)| {
            params.ok_or_else(|| Error::InvalidConfig(format!("no settings of state {state}")))
        })
        .collect::<Result<_>>()?;

    let l = &r.loader;
    let ends = (
        TableParams {
            dtype: c.dtype,
            vocab: c.vocab,
            logits: Some(DType::F32),
        },
        TableWeights {
            embedding: Arc::new(l.matrix("embed", c.vocab, c.hidden)?),
            head: Arc::new(l.matrix("head", c.vocab, c.hidden)?),
        },
    );
    let model = Loaded {
        states,
        parts,
        shortcut: streams.params(c.dtype, c.hidden),
        last: streams.last(&mut cx, "norm")?,
        ends,
        draft: None,
    };
    let routed = routed(&backend, &catalog, &store)?;
    let experts = Routed {
        catalog,
        store,
        route: route(c),
        routers,
        routed,
    };
    Decoder::with_experts(backend, c.clone(), model, experts)
}
