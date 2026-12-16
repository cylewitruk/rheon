//! The model's choices, the names of its tensors, and loading it.

use std::{collections::BTreeMap, convert::Infallible, marker::PhantomData, ops::Range, sync::Arc};

use rheon_core::{
    Activations, Backend, CombineOrder, DType, Error, Expert as _, ExpertCatalog, ExpertStore,
    LayerNames, Profile, QuantFormat, Result, TableRows, TensorSource,
    ir::{Effect, StateUse},
};
use rheon_decoder::{
    Decoder, Gated, GatedWeights, Layout, Loaded, Model, NoDraft, Part, Routed, Table, TableParams,
    TableWeights, Tables, Uses, Work,
};
use rheon_layers::{
    attn::{Frequencies, Scaling, Weighting},
    base::{Add, Embedding, Linear, Loader, Product, load::values},
    embed::{KeyedGate, NGramIds},
    ffn::{FeedForward, PickWeight, SwigluArithmetic, SwigluParams, SwigluRounding, SwigluWeights},
    moe::{
        Best, MoeBlock, Normalize, OfScores, OfScoresParams, OnHost, Own, Parted, PartedParams,
        PartedWeights, RouteSteps, Routes, RunsRouted, SqrtSoftplus, Swiglu,
    },
    residual::{
        HyperArithmetic, HyperConnections, HyperParams, HyperWeights, Merge, MixReads, MixesFrom,
        NormRounding, PreFrom, Residual, Streams as _, WriteBack,
    },
};
use rheon_mixers::Or;

use crate::{
    Candidates, Config, Groups, HashSettings, IndexParams, IndexWeights, NGrams, NGramsParams,
    NGramsWeights, OutputParams, OutputWeights, SourceWeights, Sparse, SparseOps, SparseParams,
    SparseWeights, WindowWeights, WriteParams, hash,
};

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

    fn mix_reads(config: &Config) -> MixReads {
        hyper(config).mix_reads()
    }

    fn shared_in_sum(_: &Config, _: u16) -> bool {
        true
    }

    fn rows_from_host(_: &Config, _: u16) -> bool {
        true
    }
}

/// How the streams join: each sublayer's input mixed by the previous sublayer's `pre`, mixes from the raw streams, norms rounded once,
/// the write-back rounded once, and the head reading the streams by the last `pre`.
pub fn hyper(config: &Config) -> HyperParams {
    let (streams, rounds, mix_eps) = config.streams;
    HyperParams {
        dtype: config.dtype,
        hidden: config.hidden,
        streams,
        norm_eps: config.eps,
        mix_eps,
        rounds,
        arithmetic: HyperArithmetic {
            pre: PreFrom::Previous,
            mixes: MixesFrom::Raw,
            norm: NormRounding::Once,
            write_back: WriteBack::Once,
            merge: Merge::ByPre,
        },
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

/// The settings of layer `layer`'s attention of a model of `config`.
fn attention_params(c: &Config, layer: usize) -> SparseParams {
    let [index_heads, key, topk] = c.index;
    let ratio = c.layers[layer].ratio;
    let write = WriteParams {
        dtype: c.dtype,
        hidden: c.hidden,
        head: c.head,
        rope: c.rope,
        key,
        ratio,
        eps: c.eps,
    };
    let source = c.writes_entries(layer);
    let indexes = c.indexes(layer);
    let index = indexes.then_some(IndexParams {
        dtype: c.dtype,
        heads: index_heads,
        dim: key,
        rope: c.rope,
        ratio,
        topk,
        profile: c.profile,
    });
    let candidates = match c.candidates {
        Some((at, kept)) if at == layer && c.candidates_read(layer) => Candidates::Writes(kept),
        _ if c.reads_candidates(layer) => Candidates::Reads,
        _ => Candidates::None,
    };
    let groups = c.groups;
    let width = c.heads * c.head / groups;
    let output = OutputParams {
        dtype: c.dtype,
        groups,
        width,
        rank: c.o_lora,
        hidden: c.hidden,
    };
    SparseParams {
        write,
        heads: c.heads,
        q_lora: c.q_lora,
        window: c.window,
        source,
        index,
        topk,
        candidates,
        passes_picks: c.picks_read(layer),
        output,
        // As the authors' kernel reads, or rheon's own.
        weighting: match c.profile {
            Profile::Replay => Weighting::Blocks {
                slots: 64,
                rounded: DType::BF16,
            },
            Profile::Native => Weighting::Wide,
        },
    }
}

/// An n-gram part's settings and weights.
type NGramPart<M, B, H> = (NGramsParams, NGramsWeights<M, B, H>);

/// Reads a DeepSeek-V4.1's tensors.
struct Reader<'a, B: Backend, Q, T> {
    loader: Loader<'a, B, Q, T>,
    config: &'a Config,
}

impl<B: Linear<Q>, Q: QuantFormat, T: TensorSource> Reader<'_, B, Q, T> {
    /// Tensor `name`, `shape`, as `f32`.
    fn tensor(&self, name: &str, shape: &[usize]) -> Result<B::Buffer> {
        self.loader.tensor(name, shape)
    }

    /// How the streams join into and out of sublayer `part` (`attn` or `ffn`) of layer `layer`.
    fn joins(&self, layer: usize, part: &str) -> Result<HyperWeights<B>> {
        let c = self.config;
        let streams = c.streams.0;
        let mixes = (2 + streams) * streams;
        let name = |what: &str| format!("layers.{layer}.hc_{part}_{what}");
        Ok(HyperWeights {
            norm: self.tensor(&format!("layers.{layer}.{part}_norm.weight"), &[c.hidden])?,
            mix: self.tensor(&name("fn"), &[mixes, streams * c.hidden])?,
            base: self.tensor(&name("base"), &[mixes])?,
            scale: self.tensor(&name("scale"), &[3])?,
        })
    }

    /// The frequencies of layer `layer`: its compressed layers' `YaRN`, or plain for a window alone.
    fn frequencies(&self, layer: usize) -> Result<B::Buffer> {
        let (c, r) = (self.config, self.config.rotation);
        let table = if c.layers[layer].ratio > 0 {
            Frequencies {
                dim: c.rope,
                theta: r.compressed,
                scaling: Scaling::Yarn {
                    factor: r.factor,
                    original: r.original,
                    beta_fast: r.beta[0],
                    beta_slow: r.beta[1],
                },
            }
        } else {
            Frequencies {
                dim: c.rope,
                theta: r.theta,
                scaling: Scaling::None,
            }
        };
        self.loader.f32s(&table.table())
    }

    /// Layer `layer`'s attention.
    fn attention(&self, layer: usize) -> Result<(SparseParams, SparseWeights<B::Matrix, B>)> {
        let c = self.config;
        let l = &self.loader;
        let name = |part: &str| format!("layers.{layer}.attn.{part}");
        let params = attention_params(c, layer);
        let ([index_heads, key, _], ratio) = (c.index, c.layers[layer].ratio);
        let (source, indexes, groups) = (params.source, params.index.is_some(), c.groups);
        let width = params.output.width;
        let shape = [groups * c.o_lora, width];
        let wo_a = (0..groups)
            .map(|g| {
                Ok(Product {
                    matrix: l.rows(
                        &name("wo_a"),
                        shape,
                        &[Range {
                            start: g * c.o_lora,
                            end: (g + 1) * c.o_lora,
                        }],
                    )?,
                    bias: None,
                })
            })
            .collect::<Result<_>>()?;
        let weights = SparseWeights {
            wq_a: l.product(&name("wq_a"), [c.q_lora, c.hidden], false)?,
            q_norm: self.tensor(&name("q_norm.weight"), &[c.q_lora])?,
            wq_b: l.product(&name("wq_b"), [c.heads * c.head, c.q_lora], false)?,
            sink: self.tensor(&name("attn_sink"), &[c.heads])?,
            frequencies: self.frequencies(layer)?,
            window: WindowWeights {
                wkv: l.product(&name("wkv"), [c.head, c.hidden], false)?,
                norm: self.tensor(&name("kv_norm.weight"), &[c.head])?,
            },
            source: source
                .then(|| {
                    Ok::<_, Error>(SourceWeights {
                        wkv: l.matrix(&name("compressor.wkv"), c.head, c.hidden)?,
                        wgate: (ratio > 1)
                            .then(|| l.matrix(&name("compressor.wgate"), c.head, c.hidden))
                            .transpose()?,
                        norm: self.tensor(&name("compressor.norm.weight"), &[c.head])?,
                        wk: l.matrix(&name("indexer.wk"), key, c.head)?,
                        k_norm: self.tensor(&name("indexer.k_norm.weight"), &[key])?,
                    })
                })
                .transpose()?,
            index: indexes
                .then(|| {
                    Ok::<_, Error>(IndexWeights {
                        wq_b: l.product(
                            &name("indexer.wq_b"),
                            [index_heads * key, c.q_lora],
                            false,
                        )?,
                        weights_proj: l.matrix(
                            &name("indexer.weights_proj"),
                            index_heads,
                            c.hidden,
                        )?,
                    })
                })
                .transpose()?,
            output: OutputWeights {
                wo_a: Groups::new(wo_a),
                wo_b: l.product(&name("wo_b"), [c.hidden, groups * c.o_lora], false)?,
            },
        };
        Ok((params, weights))
    }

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

    /// The `at`-th n-gram part, before layer `layer`, of token map `map` and its tables' rows from `open`.
    fn ngrams<H: TableRows>(
        &self,
        (layer, at): (usize, usize),
        map: &Arc<B::Buffer>,
        fill: u32,
        open: &impl Fn(&[String]) -> Result<H>,
    ) -> Result<NGramPart<B::Matrix, B, H>> {
        let c = self.config;
        let n = c
            .ngrams
            .as_ref()
            .ok_or_else(|| Error::InvalidConfig("n-grams without their settings".into()))?;
        let settings = HashSettings {
            n: n.longest,
            heads: n.heads,
            base: n.base,
            vocabulary: u64::from(n.compressed),
        };
        let hash = hash(&settings, (Numbers::number(layer)?, at), fill)?;
        let tables = (n.longest - 1) * n.heads;
        let streams = c.streams.0;
        let name = |part: &str| format!("layers.{layer}.engram.{part}");
        let gate = |part: &str| self.loader.values(&name(part), &[streams, c.hidden]);
        let gate: Vec<f32> = gate("q_weight")?
            .iter()
            .zip(gate("k_weight")?)
            .map(|(q, k)| q * k)
            .collect();
        // Its tables, all its heads', as the settings count them.
        let rows = open(&[name("embed.weight"), name("embed.scale")])?;
        let want = n.rows.get(at).copied().unwrap_or(0) as u64;
        if rows.rows() != want {
            return Err(Error::InvalidConfig(format!(
                "n-gram tables of {} rows for {want}",
                rows.rows()
            )));
        }
        let params = NGramsParams {
            hash,
            dtype: c.dtype,
            streams,
            hidden: c.hidden,
            width: n.width,
            eps: c.eps,
        };
        let weights = NGramsWeights {
            tables: Tables::FromHost(rows),
            map: Arc::clone(map),
            wkv: self.loader.product(
                &name("wkv"),
                [(streams + 1) * c.hidden, tables * n.width],
                false,
            )?,
            gate: self.loader.f32s(&gate)?,
        };
        Ok((params, weights))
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

/// Layer `layer`'s attention of a DeepSeek-V4.1 in `source`, whose matrices are stored in `format`: its settings and weights.
pub fn attention<B: Linear<Q>, Q: QuantFormat>(
    backend: &B,
    config: &Config,
    (format, source): (&Q, &impl TensorSource),
    layer: usize,
) -> Result<(SparseParams, SparseWeights<B::Matrix, B>)> {
    let loader = Loader {
        backend,
        format,
        source,
    };
    Reader { loader, config }.attention(layer)
}

/// What layer `layer`'s attention uses of a model of `config`: its states, by their numbers, and the values it reads and writes.
pub fn uses(config: &Config, layer: usize) -> Result<Uses> {
    Numbers::of(config).uses(layer)
}

/// Reads a DeepSeek-V4.1 from `source`, whose matrices are stored in `format`, whose experts, of `catalog`, come from `store` and run
/// by what `routed` makes of them; its n-grams' compressed ids those of token map `map`, of `count` ids, their tables' rows from what `open` makes of
/// each part's table names (its values, then its scales).
pub fn load<B, Q, S, D, H>(
    backend: Arc<B>,
    config: &Config,
    (format, source): (&Q, &impl TensorSource),
    (catalog, store): (Arc<ExpertCatalog<Experts<Q>>>, S),
    routed: impl FnOnce(&B, &ExpertCatalog<Experts<Q>>, &S) -> Result<D>,
    ((map, count), open): ((&[u32], u32), &impl Fn(&[String]) -> Result<H>),
) -> Result<DeepSeek<B, Q, S, D, H>>
where
    B: DeepSeekOps<Q> + RouteSteps + MoeBlock<Swiglu, Q>,
    Q: QuantFormat,
    S: ExpertStore<B> + Send + Sync + 'static,
    D: RunsRouted<B, Experts<Q>, Route>,
    Route: Routes<B, Params = PartedParams<OfScoresParams>, Weights = PartedWeights<B, Vec<f32>>>,
    H: TableRows,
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
    let numbers = Numbers::of(c);
    let ngrams = c.ngrams.as_ref().map_or(&[][..], |n| &n.layers[..]);
    let map_buffer = Arc::new(rheon_layers::base::load::u32s(&*backend, map)?);
    if c.ngrams.as_ref().is_some_and(|n| n.compressed != count) {
        return Err(Error::InvalidConfig(format!(
            "a token map of {count} ids for other n-grams"
        )));
    }
    let fill = (c.ngrams.as_ref())
        .map(|n| {
            map.get(n.pad as usize)
                .copied()
                .ok_or_else(|| Error::InvalidConfig("a pad past the token map".into()))
        })
        .transpose()?
        .unwrap_or(0);
    let (mut windows, mut sources, mut tokens) = (Vec::new(), Vec::new(), Vec::new());
    let mut parts = Vec::with_capacity(2 * c.layers.len() + ngrams.len());
    let mut routers = BTreeMap::new();
    for layer in 0..c.layers.len() {
        if let Some(at) = ngrams.iter().position(|&l| l == layer) {
            let (params, weights) = r.ngrams((layer, at), &map_buffer, fill, open)?;
            tokens.push(Or::First(params.state()));
            let used = StateUse {
                state: numbers.ngrams(at)?,
                effect: Effect::Writes,
            };
            parts.push(Part::tokens(used, params, weights));
        }
        let (params, weights) = r.attention(layer)?;
        windows.push(Or::Second(Or::First(params.window_state()?)));
        if c.writes_entries(layer) {
            let source = params
                .source_state()
                .ok_or_else(|| Error::InvalidConfig("a source of no entries".into()))?;
            sources.push(Or::Second(source));
        }
        parts.push(Part::mixer(
            numbers.uses(layer)?,
            params,
            weights,
            r.joins(layer, "attn")?,
        ));
        let at = Numbers::number(layer)?;
        parts.push(Part::experts(
            at,
            Some(r.shared(layer)?),
            r.joins(layer, "ffn")?,
        ));
        routers.insert(at, r.router(layer)?);
    }
    let states = windows.into_iter().chain(sources).chain(tokens).collect();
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
        shortcut: hyper(c),
        last: r.tensor("norm.weight", &[c.hidden])?,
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
