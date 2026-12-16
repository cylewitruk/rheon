//! The models' choices, the names of their tensors, and loading them.

use std::{collections::BTreeMap, convert::Infallible, marker::PhantomData, sync::Arc};

use rheon_arch_qwen35::{
    Experts, Route, delta, expert_names_of, names, route_of, router, router_values, shared,
};
use rheon_core::{
    Activations, Backend, DType, Error, Expert as _, ExpertCatalog, ExpertStore, LayerNames,
    QuantFormat, Result, TableRows, TensorSource,
    ir::{Effect, StateUse},
};
use rheon_decoder::{
    Copied, Decoder, DraftLayout, Gated, Layout, Loaded, LoadedDraft, Model, NGrams, NGramsParams,
    NGramsWeights, NoTokens, Part, Routed, Scaled, StreamJoin, StreamJoinParams, StreamJoinWeights,
    Table, TableParams, TableWeights, Tables, Uses, Work,
    spec::{GatedGroupedSpec, GatedSpec, LoadCx, LoadFeed, LoadKeys as _, LoadMixer},
};
use rheon_experts::{Home, Part as StackedPart, Stacks};
use rheon_layers::{
    attn::{AttendPicked, ExpandBlocks, PickBest, PoolKeys, RectifiedScores, Rotate, Softmax},
    base::{
        Add, BiasedLinear, CopyRows, Elementwise, Embedding, Linear, Loader, Product, RmsNormOnce,
        load::row_type,
    },
    embed::{NGramHash, NGramIds, StreamGate},
    ffn::{FeedForward, SwigluArithmetic, SwigluParams},
    moe::{
        MoeBlock, Normalize, OfScoresParams, OnHost, PartedParams, PartedWeights, RouteSteps,
        Routes, RunsRouted, Swiglu,
    },
    residual::{GatedStreams, GatedWeights as StreamWeights, Residual},
    ssm::{GatedDelta as DeltaOps, ShortConv},
};
use rheon_mixers::{
    Attention, AttentionParams, AttentionWeights, Either, GatedDelta, GatedGrouped, Grouped,
    Indexed, IndexedWeights, Mixer as MixerOf, Or, PartialRotary, RmsHeads, RmsHeadsWeights,
};
use rheon_states::State;

use crate::{Config, FeedKind, LayerKind, config, hash};

/// What a Qwen4 keeps of a sequence, in each of its states.
type ModelState = rheon_states::Either<
    rheon_states::Recurrent,
    rheon_states::Both<rheon_states::Rows, rheon_states::Pooled>,
>;

/// A mixer's state settings, settings and weights.
type MixerParts<B, Q> = (
    <<Mixer as MixerOf<B, Q>>::State as State<B>>::Params,
    MixerParams<B, Q>,
    MixerWeights<B, Q>,
);
type MixerParams<B, Q> = <Mixer as MixerOf<B, Q>>::Params;
type MixerWeights<B, Q> = <Mixer as MixerOf<B, Q>>::Weights;

/// N-grams' settings and weights, their tables' rows `H` if the host gathers them.
type NGramParts<B, Q, H> = (NGramsParams, NGramsWeights<<B as Linear<Q>>::Matrix, B, H>);

/// Attention over the rows an index picks: a gate on its output, norms of query and key heads, and heads that turn in part.
pub type IndexedAttention = Attention<GatedGrouped, Indexed, Softmax, RmsHeads, PartialRotary>;

/// What reads the past: gated delta attention, or indexed attention.
pub type Mixer = Either<GatedDelta, IndexedAttention>;

/// What a backend runs a Qwen4's layers with, its experts and n-grams aside.
pub trait Qwen4Ops<Q: QuantFormat>:
    DeltaOps<Q>
    + AttendPicked
    + PoolKeys
    + RectifiedScores
    + PickBest
    + ExpandBlocks
    + Rotate
    + BiasedLinear<Q>
    + CopyRows
    + Elementwise
    + RmsNormOnce
    + Embedding<Q>
    + FeedForward<Q>
    + Residual<GatedStreams>
{
}

impl<B, Q: QuantFormat> Qwen4Ops<Q> for B where
    B: DeltaOps<Q>
        + AttendPicked
        + PoolKeys
        + RectifiedScores
        + PickBest
        + ExpandBlocks
        + Rotate
        + BiasedLinear<Q>
        + CopyRows
        + Elementwise
        + RmsNormOnce
        + Embedding<Q>
        + FeedForward<Q>
        + Residual<GatedStreams>
{
}

/// Qwen4 with experts (`qwen4_moe`, `qwen4_exp`), with weights in format `Q`, its n-gram tables in memory or rows `H` that the host
/// gathers.
#[derive(Debug)]
pub struct Qwen4Moe<Q, H = Infallible>(PhantomData<fn() -> (Q, H)>);

/// Qwen4 without them (`qwen4`).
#[derive(Debug)]
pub struct Qwen4Dense<Q>(PhantomData<fn() -> Q>);

/// A Qwen4 with experts on backend `B`, with weights in format `Q`, whose experts come from store `S` and run on the device by `D`,
/// routed by `R`, its n-gram tables' rows gathered by the host as `H` if it was loaded so.
pub type Qwen4<B, Q, S, D = OnHost, R = Route, H = Infallible> =
    Decoder<Qwen4Moe<Q, H>, B, Routed<B, Experts<Q>, R, S, D>>;

/// A Qwen4 without experts.
pub type Qwen4Plain<B, Q> = Decoder<Qwen4Dense<Q>, B>;

/// Where the checkpoint keeps its layers that guess.
const GUESSES: &str = "mtp.";

/// Whether the tensor `name` is of the layer that guesses and runs, the first, or of what is beside it, as a checkpoint names them.
pub fn of_guess(name: &str) -> bool {
    let rest = name.strip_prefix(GUESSES);
    rest.is_some_and(|rest| rest.starts_with("layers.0.") || !rest.starts_with("layers."))
}

/// Each layer: n-grams with a state of their own if the settings say, what reads the past with its state, then what follows it.
fn layout(config: &Config, follows: &Work<Uses, (), StateUse>) -> Result<Layout> {
    config.validate()?;
    let layers = config.layers.len();
    let ngrams = config.ngrams.as_ref().map_or(&[][..], |n| &n.layers[..]);
    let state = |at: usize| {
        u16::try_from(at)
            .map(|state| StateUse {
                state,
                effect: Effect::Writes,
            })
            .map_err(|_| Error::InvalidConfig(format!("{layers} layers")))
    };
    let mut layout = Vec::with_capacity(2 * layers + ngrams.len());
    for layer in 0..layers {
        // The n-grams' states follow the layers'.
        if let Some(at) = ngrams.iter().position(|&l| l == layer) {
            layout.push(Work::Tokens(state(layers + at)?));
        }
        layout.push(Work::Mixer(state(layer)?.into()));
        let follows = match follows {
            Work::Experts(_, shared) => Work::Experts(state(layer)?.state, *shared),
            other => other.clone(),
        };
        layout.push(follows);
    }
    Ok(layout)
}

/// The layer that guesses, if the settings ask for it: what reads the past over pairs, with a state after the layers' and the
/// n-grams', then what follows it, whose experts are a layer of their own after the layers'; then the waiting row's state.
fn draft_layout(config: &Config, follows: Work<Uses, (), StateUse>) -> Result<Option<DraftLayout>> {
    if !config.guessing {
        return Ok(None);
    }
    config.validate()?;
    let layers = config.layers.len();
    let ngrams = config.ngrams.as_ref().map_or(0, |n| n.layers.len());
    let pairs = written(layers + ngrams)?;
    let follows = match follows {
        Work::Experts(_, shared) => Work::Experts(written(layers)?.state, shared),
        other => other,
    };
    Ok(Some(DraftLayout {
        parts: vec![Work::Mixer(pairs.into()), follows],
        waiting: pairs.state + 1,
    }))
}

impl<Q: QuantFormat, H: TableRows> Model for Qwen4Moe<Q, H> {
    type Config = Config;
    type Quant = Q;
    type Mixer = Mixer;
    type Feed = Scaled<Gated>;
    type Tokens = NGrams<H>;
    type Shortcut = GatedStreams;
    type Ends = Table<Copied>;
    type Join = StreamJoin;

    /// Its routers read the trunk's rows, of the type its config says once it is known.
    fn rows(config: &Config) -> Option<Activations> {
        (config.dtype).map(|dtype| Activations {
            dtype,
            width: config.hidden,
        })
    }

    fn layout(config: &Config) -> Result<Layout> {
        layout(config, &Work::Experts(0, Some(())))
    }

    fn draft(config: &Config) -> Result<Option<DraftLayout>> {
        draft_layout(config, Work::Experts(0, Some(())))
    }

    fn ends(config: &Config) -> &[u32] {
        &config.ends
    }

    fn rows_from_host(config: &Config, _: u16) -> bool {
        config.tables_from_host()
    }
}

impl<Q: QuantFormat> Model for Qwen4Dense<Q> {
    type Config = Config;
    type Quant = Q;
    type Mixer = Mixer;
    type Feed = Gated;
    type Tokens = NoTokens;
    type Shortcut = GatedStreams;
    type Ends = Table<Copied>;
    type Join = StreamJoin;

    fn layout(config: &Config) -> Result<Layout> {
        if config.ngrams.is_some() {
            return Err(Error::InvalidConfig("a dense Qwen4 with n-grams".into()));
        }
        layout(config, &Work::Feed(()))
    }

    fn draft(config: &Config) -> Result<Option<DraftLayout>> {
        draft_layout(config, Work::Feed(()))
    }

    fn ends(config: &Config) -> &[u32] {
        &config.ends
    }
}

/// Reads tensors of a Qwen4's text model, whose RMS norms' weights are stored as `w` and applied as `1 + w`.
struct Reader<'a, B: Backend, Q, T> {
    loader: Loader<'a, B, Q, T>,
    config: &'a Config,
    home: Home,
    table: Arc<B::Buffer>,
}

impl<B: Linear<Q>, Q: QuantFormat, T: TensorSource> Reader<'_, B, Q, T> {
    /// The weight `name` of an RMS norm, `len` values, as it is applied.
    fn applied(&self, name: &str, len: usize) -> Result<B::Buffer> {
        let values = self.loader.values(&format!("{name}.weight"), &[len])?;
        self.loader
            .f32s(&values.iter().map(|w| 1.0 + w).collect::<Vec<_>>())
    }

    /// A mixer of the streams, `name`, which injects if it has `inject`.
    fn streams(&self, name: &str, inject: bool) -> Result<StreamWeights<B>> {
        let s = &self.config.streams;
        let wide = s.streams * s.hidden;
        let mut parts = vec![
            ("input_mix_weight_down", [s.rank, wide]),
            ("input_mix_weight_up", [wide, s.rank]),
        ];
        if inject {
            parts.push(("block_inject_weight", [s.streams, wide]));
        }
        let names: Vec<String> = parts
            .iter()
            .map(|(part, _)| format!("{name}.{part}.weight"))
            .collect();
        let types = (names.iter())
            .map(|name| Ok(self.loader.source.require(name)?.desc().dtype))
            .collect::<Result<Vec<_>>>()?;
        // As stored if they share a type that backends take, else widened to `f32`.
        let stored = match types[..] {
            [first, ..]
                if types.iter().all(|t| *t == first)
                    && [DType::BF16, DType::F32].contains(&first) =>
            {
                first
            }
            _ => DType::F32,
        };
        let mut matrices = (names.iter().zip(&parts)).map(|(name, (_, shape))| {
            if stored == DType::F32 {
                self.loader.tensor(name, shape)
            } else {
                Ok(self.loader.stored(name, shape)?.0)
            }
        });
        let mut next = || {
            matrices
                .next()
                .unwrap_or_else(|| unreachable!("a matrix a part"))
        };
        Ok(StreamWeights {
            stored,
            norm: self.applied(&format!("{name}.hc_norm"), wide)?,
            down: next()?,
            up: next()?,
            inject: inject.then(&mut next).transpose()?,
        })
    }

    /// What reads the past in layer `name`, its rows turned `shift` places past their own: its state's settings, its own settings
    /// and its weights.
    fn mixer(&self, name: &str, kind: LayerKind, shift: usize) -> Result<MixerParts<B, Q>>
    where
        B: Qwen4Ops<Q>,
    {
        let c = self.config;
        match kind {
            LayerKind::Delta => {
                let mut cx = LoadCx::new(self.loader, c.delta.dtype, c.delta.hidden);
                let (layer, weights) = LoadMixer::<_, _, GatedDelta>::load(
                    &delta(&c.delta),
                    &mut cx,
                    &format!("{name}.linear_attn"),
                )?;
                Ok((
                    Or::First(layer.state()?),
                    Or::First(layer),
                    Or::First(weights),
                ))
            }
            LayerKind::Indexed => {
                let attention = format!("{name}.self_attn");
                let index = format!("{attention}.indexer");
                let settings = c.index.ok_or_else(|| {
                    Error::InvalidConfig("indexed attention without an index".into())
                })?;
                let i = &settings.index;
                let projection = [(i.heads + 1) * i.dim, c.hidden];
                let rows = |range| {
                    let matrix = self.loader.rows(
                        &format!("{index}.index_qk_proj"),
                        projection,
                        &[range],
                    )?;
                    Ok::<_, Error>(Product { matrix, bias: None })
                };
                let width = c.attend.key;
                let mut cx = LoadCx::new(self.loader, c.attend.dtype, c.hidden);
                let keys = GatedGroupedSpec::default().load(&mut cx, &c.attend, &attention)?;
                let weights = AttentionWeights {
                    keys,
                    reading: IndexedWeights {
                        queries: rows(0..i.heads * i.dim)?,
                        key: rows(i.heads * i.dim..(i.heads + 1) * i.dim)?,
                        q_norm: self.applied(&format!("{index}.q_layernorm"), i.dim)?,
                        k_norm: self.applied(&format!("{index}.k_layernorm"), i.dim)?,
                        frequencies: Arc::clone(&self.table),
                    },
                    combine: (),
                    norms: RmsHeadsWeights {
                        queries: self.applied(&format!("{attention}.q_norm"), width)?,
                        keys: self.applied(&format!("{attention}.k_norm"), width)?,
                    },
                    rotation: Arc::clone(&self.table),
                };
                let params = AttentionParams {
                    hidden: c.hidden,
                    attend: c.attend,
                    reading: settings,
                    combine: (),
                    norms: c.norm_eps,
                    rotation: c.frequencies.dim,
                    shift,
                };
                let state = (
                    Grouped::state(&c.attend, None)?,
                    Indexed::state(c.attend.dtype, &settings)?,
                );
                Ok((Or::Second(state), Or::Second(params), Or::Second(weights)))
            }
        }
    }
    /// How the layer that guesses joins the trunk's streams and the embedding of the token after.
    fn join(&self) -> Result<(StreamJoinParams, StreamJoinWeights<B::Matrix, B>)> {
        let c = self.config;
        let params = StreamJoinParams {
            dtype: c.streams.dtype,
            hidden: c.hidden,
            streams: c.streams.streams,
            eps: c.norm_eps,
        };
        let matrix = |name: &str| {
            self.loader
                .matrix(&format!("{GUESSES}{name}"), c.hidden, c.hidden)
        };
        let weights = StreamJoinWeights {
            embed_norm: self.applied(&format!("{GUESSES}pre_fc_norm_embedding"), c.hidden)?,
            stream_norm: self.applied(
                &format!("{GUESSES}pre_fc_norm_hidden"),
                c.streams.streams * c.hidden,
            )?,
            embed: matrix("fc_embedding")?,
            stream: matrix("fc_hidden")?,
        };
        Ok((params, weights))
    }

    /// Checks `hash`, derived from the settings, against the buffers that the checkpoint keeps of it under `name`, if it does:
    /// `layer_multipliers`, `ngram_heads_vocab_sizes` and `ngram_heads_offsets`, of `i64`.
    fn check_hash(&self, name: &str, hash: &NGramHash) -> Result<()> {
        let source = self.loader.source;
        // Of `len` values, if it's kept.
        let longs = |name: &str, len: usize| -> Result<Option<Vec<u64>>> {
            let Some((dtype, shape, bytes)) = source.raw(name) else {
                return match source.tensor(name) {
                    Some(view) => Err(Error::InvalidConfig(format!(
                        "{name} is {:?}, not I64",
                        view.desc().dtype
                    ))),
                    None => Ok(None),
                };
            };
            if dtype != "I64" {
                return Err(Error::InvalidConfig(format!("{name} is {dtype}, not I64")));
            }
            if shape != [len] || bytes.len() != len * 8 {
                return Err(Error::Shape(format!(
                    "{name} is {shape:?} of {} bytes, not [{len}]",
                    bytes.len()
                )));
            }
            let values = bytes
                .as_chunks::<8>()
                .0
                .iter()
                .map(|w| u64::from_le_bytes(*w));
            Ok(Some(values.collect()))
        };
        let parts = [
            ("layer_multipliers", &hash.multipliers),
            ("ngram_heads_vocab_sizes", &hash.sizes),
            ("ngram_heads_offsets", &hash.offsets),
        ];
        for (part, derived) in parts {
            if let Some(stored) = longs(&format!("{name}.{part}"), derived.len())?
                && stored != *derived
            {
                return Err(Error::InvalidConfig(format!(
                    "{name}.{part} is {stored:?}, but the settings make {derived:?}"
                )));
            }
        }
        Ok(())
    }

    /// The n-grams before layer `layer`, the `at`-th of them, and their state's settings: their tables' rows from `open`, given the
    /// tables' names, if there is one; else in memory.
    fn ngrams<H: TableRows>(
        &self,
        layer: usize,
        at: usize,
        open: Option<&impl Fn(&[String]) -> Result<H>>,
    ) -> Result<NGramParts<B, Q, H>> {
        let c = self.config;
        let n = c
            .ngrams
            .as_ref()
            .ok_or_else(|| Error::InvalidConfig("no n-grams".into()))?;
        let (hash, rows) = hash::hash(n, c.vocab, at)?;
        let name = format!("{}layers.{layer}.ple", self.home.prefix);
        self.check_hash(&format!("{name}.ple_embedding"), &hash)?;
        let width = n.embed / hash.ids();
        let params = NGramsParams {
            hash,
            dtype: c.streams.dtype,
            streams: c.streams.streams,
            hidden: c.hidden,
            width,
            taps: n.taps,
            dilation: n.n,
            eps: c.norm_eps,
        };
        let wide = c.streams.streams * c.hidden;
        let table = format!("{name}.ple_embedding.ngram_embedding");
        // In shards, or whole.
        let shards: Vec<String> = (0..=u16::MAX)
            .map(|i| format!("{table}.shard_{i}"))
            .take_while(|shard| Q::held(self.loader.source, shard).is_some())
            .collect();
        // Gathered by the host, not joined.
        let from_host = open
            .map(|open| {
                let names: Vec<String> = if shards.is_empty() {
                    vec![format!("{table}.weight")]
                } else {
                    shards
                        .iter()
                        .map(|shard| format!("{shard}.weight"))
                        .collect()
                };
                let opened = open(&names)?;
                if opened.rows() != rows as u64 {
                    return Err(Error::Shape(format!(
                        "tables of {} rows, not {rows}",
                        opened.rows()
                    )));
                }
                Ok(Tables::FromHost(opened))
            })
            .transpose()?;
        let tables = match (from_host, shards.is_empty()) {
            (Some(tables), _) => tables,
            (None, true) => Tables::InMemory(self.loader.matrix(&table, rows, width)?),
            (None, false) => Tables::InMemory(self.loader.joined(&shards, [rows, width])?),
        };
        let product = |part: &str, out| {
            let matrix = self
                .loader
                .matrix(&format!("{name}.{part}"), out, n.embed)?;
            Ok::<_, Error>(Product { matrix, bias: None })
        };
        let conv = self
            .loader
            .values(&format!("{name}.conv1d.weight"), &[wide, 1, n.taps])?;
        let weights = NGramsWeights {
            tables,
            key: product("key_proj", wide)?,
            value: product("value_proj", c.hidden)?,
            key_norm: self.applied(&format!("{name}.norm_key"), wide)?,
            stream_norm: self.applied(&format!("{name}.norm_query"), wide)?,
            conv_norm: self.applied(&format!("{name}.norm_conv"), wide)?,
            conv: self.loader.f32s(&conv)?,
        };
        Ok((params, weights))
    }
}

/// A part of model `M`, and a state's settings.
type PartOf<M, B> = rheon_decoder::WorkOf<M, B>;
type StateParams<M, B> = <rheon_decoder::StateOf<M, B> as State<B>>::Params;

/// The layers and ends of a Qwen4, and its layer that guesses if the settings ask for it. `tokens` gives the `at`-th n-gram part,
/// before layer `layer`, and its state's settings; `follows` what follows a layer's mixer, of its feed `name`, as layer `layer` of
/// experts.
fn body<M, B, Q, T, F, U>(
    reader: &Reader<'_, B, Q, T>,
    tokens: impl Fn(usize, usize) -> Result<(StateParams<M, B>, PartOf<M, B>)>,
    follows: impl Fn(&str, u16) -> Result<PartOf<M, B>>,
) -> Result<Loaded<M, B>>
where
    M: Model<
            Config = Config,
            Quant = Q,
            Mixer = Mixer,
            Feed = F,
            Tokens = U,
            Shortcut = GatedStreams,
            Ends = Table<Copied>,
            Join = StreamJoin,
        >,
    B: Qwen4Ops<Q>,
    Q: QuantFormat,
    T: TensorSource,
    F: rheon_decoder::Feed<B, Q>,
    U: rheon_decoder::TokenPart<B, Q, ModelState>,
{
    let c = reader.config;
    let (prefix, layers) = (reader.home.prefix, c.layers.len());
    let ngrams = c.ngrams.as_ref().map_or(&[][..], |n| &n.layers[..]);
    let mut parts = Vec::with_capacity(2 * layers + ngrams.len());
    let (mut states, mut later) = (Vec::with_capacity(layers + ngrams.len()), Vec::new());
    for (layer, &kind) in c.layers.iter().enumerate() {
        if let Some(at) = ngrams.iter().position(|&l| l == layer) {
            let (state, work) = tokens(layer, at)?;
            later.push(state);
            parts.push(Part {
                work,
                shortcut: None,
            });
        }
        let name = format!("{prefix}layers.{layer}");
        let (state, params, weights) = reader.mixer(&name, kind, 0)?;
        states.push(state);
        let at =
            u16::try_from(layer).map_err(|_| Error::InvalidConfig("too many layers".into()))?;
        parts.extend(layer_parts(
            reader,
            &name,
            (written(layer)?, params, weights),
            follows(&format!("{name}.mlp"), at)?,
        )?);
    }
    // The n-grams' states follow the layers', as the layout has them.
    states.extend(later);
    let draft = if c.guessing {
        let name = format!("{GUESSES}layers.0");
        let (state, params, weights) = reader.mixer(&name, LayerKind::Indexed, 1)?;
        let used = written(states.len())?;
        let at =
            u16::try_from(layers).map_err(|_| Error::InvalidConfig("too many layers".into()))?;
        let follows = follows(&format!("{name}.mlp"), at)?;
        Some(LoadedDraft {
            states: vec![state],
            parts: layer_parts(reader, &name, (used, params, weights), follows)?.into(),
            shortcut: c.streams,
            join: reader.join()?,
            last: reader.streams(&format!("{GUESSES}hyper_connection_mixer"), false)?,
        })
    } else {
        None
    };
    let loader = &reader.loader;
    let embedding = Arc::new(loader.matrix(&format!("{prefix}embed_tokens"), c.vocab, c.hidden)?);
    let head = if c.tied {
        Arc::clone(&embedding)
    } else {
        Arc::new(loader.matrix(reader.home.head, c.vocab, c.hidden)?)
    };
    Ok(Loaded {
        states,
        parts,
        shortcut: c.streams,
        last: reader.streams(&format!("{prefix}hyper_connection_mixer"), false)?,
        ends: (
            TableParams {
                dtype: c.streams.dtype,
                vocab: c.vocab,
                logits: None,
            },
            TableWeights { embedding, head },
        ),
        draft,
    })
}

/// The parts of layer `name`: what reads the past, then what follows it, each with its weights of joining the streams.
fn layer_parts<M, B, Q, T>(
    reader: &Reader<'_, B, Q, T>,
    name: &str,
    mixer: (StateUse, MixerParams<B, Q>, MixerWeights<B, Q>),
    follows: PartOf<M, B>,
) -> Result<[Part<M, B>; 2]>
where
    M: Model<Quant = Q, Mixer = Mixer, Shortcut = GatedStreams>,
    M::Feed: rheon_decoder::Feed<B, Q>,
    M::Tokens: rheon_decoder::TokenPart<B, Q, ModelState>,
    B: Qwen4Ops<Q>,
    Q: QuantFormat,
    T: TensorSource,
{
    let (used, params, weights) = mixer;
    Ok([
        Part::mixer(
            used.into(),
            params,
            weights,
            reader.streams(&format!("{name}.attn_hyper_connection"), true)?,
        ),
        Part {
            work: follows,
            shortcut: Some(Arc::new(
                reader.streams(&format!("{name}.mlp_hyper_connection"), true)?,
            )),
        },
    ])
}

/// State `at`, written by its part.
fn written(at: usize) -> Result<StateUse> {
    let state = u16::try_from(at).map_err(|_| Error::InvalidConfig(format!("state {at}")))?;
    Ok(StateUse {
        state,
        effect: Effect::Writes,
    })
}

/// The type a checkpoint's activations are in, if its settings, `config`, don't say: the one that `format` reads its embedding in.
pub fn stored<Q: QuantFormat>(
    config: &Config,
    format: &Q,
    source: &impl TensorSource,
) -> Result<DType> {
    let Home { prefix, .. } = names::<Q>(source)?;
    row_type(
        format,
        source,
        &format!("{prefix}embed_tokens"),
        config.hidden,
    )
}

/// `config`, with activations as [`stored`] where it doesn't say.
pub fn typed<Q: QuantFormat>(
    config: &Config,
    format: &Q,
    source: &impl TensorSource,
) -> Result<Config> {
    let dtype = match config.dtype {
        Some(dtype) => dtype,
        None => stored(config, format, source)?,
    };
    Ok(config.typed(dtype))
}

/// Experts as the authors store them: each layer's `mlp.experts.gate_up_proj` holds every expert's gate and up, the gate's rows
/// first, and `mlp.experts.down_proj` their down. Wrap a checkpoint's tensors in [`Stacked`](rheon_experts::Stacked) with these
/// before reading its experts.
pub fn stacks() -> Stacks {
    let part = |tail: &str, stored: &str, at, of| StackedPart {
        tail: tail.into(),
        stored: stored.into(),
        at,
        of,
    };
    Stacks::with_parts(
        "experts",
        "experts",
        vec![
            part("gate_proj.weight", "gate_up_proj", 0, 2),
            part("up_proj.weight", "gate_up_proj", 1, 2),
            part("down_proj.weight", "down_proj", 0, 1),
        ],
    )
}

/// Settings of a routed expert of `config`.
fn expert(config: &Config) -> Result<SwigluParams> {
    let FeedKind::Experts { inner, .. } = config.feed else {
        return Err(Error::InvalidConfig("a Qwen4 without experts".into()));
    };
    Ok(SwigluParams {
        dtype: config.streams.dtype,
        hidden: config.hidden,
        intermediate: inner,
        clamp: None,
        stacked: true,
        arithmetic: SwigluArithmetic::DEFAULT,
    })
}

/// The routed experts of a checkpoint, as the authors name them, with gaps for those it lacks. Reads only their descriptors.
pub fn catalog<Q: QuantFormat>(
    config: &Config,
    format: &Q,
    source: &impl TensorSource,
) -> Result<ExpertCatalog<Experts<Q>>> {
    let c = typed(config, format, source)?;
    let Home { prefix, .. } = names::<Q>(source)?;
    catalog_in(&c, format, source, prefix)
}

/// The same, of settings that say the activations' type, named after `prefix`: of a source of experts alone.
pub fn catalog_in<Q: QuantFormat>(
    config: &Config,
    format: &Q,
    source: &impl TensorSource,
    prefix: &str,
) -> Result<ExpertCatalog<Experts<Q>>> {
    let params = expert(config)?;
    let mut catalog = ExpertCatalog::default();
    for layer in expert_names(config, prefix)? {
        catalog.add_held(format, source, params, &layer)?;
    }
    Ok(catalog)
}

/// The matrices of each layer's routed experts, as the authors name them, after `prefix`: the layer that guesses' too, a layer of their
/// own after the layers', if the settings ask for it.
pub fn expert_names(config: &Config, prefix: &str) -> Result<Vec<LayerNames>> {
    let FeedKind::Experts { experts, .. } = config.feed else {
        return Err(Error::InvalidConfig("a Qwen4 without experts".into()));
    };
    let params = expert(config)?;
    let mut layers = expert_names_of(prefix, config.layers.len(), experts, &params)?;
    if config.guessing {
        let at = u16::try_from(config.layers.len())
            .map_err(|_| Error::InvalidConfig("too many layers".into()))?;
        let experts = (0..experts)
            .map(|e| {
                ["gate", "up", "down"]
                    .map(|part| format!("{GUESSES}layers.0.mlp.experts.{e}.{part}_proj"))
                    .into()
            })
            .collect();
        layers.push(LayerNames {
            layer: at,
            experts,
            shapes: Swiglu::shapes(&params),
            optional: false,
        });
    }
    Ok(layers)
}

/// Each router of the model's layers (not the layer that guesses) on the host, a row of `hidden` per expert, as its route reads it;
/// and the type of their logits, the activations': for guessing a later layer's experts from what an earlier layer's router saw.
pub fn routers<Q: QuantFormat>(
    config: &Config,
    format: &Q,
    source: &impl TensorSource,
) -> Result<(DType, BTreeMap<u16, Vec<f32>>)> {
    let c = typed(config, format, source)?;
    let FeedKind::Experts { experts, .. } = c.feed else {
        return Err(Error::InvalidConfig("a Qwen4 without experts".into()));
    };
    let Home { prefix, .. } = names::<Q>(source)?;
    let dtype = c.streams.dtype;
    let layers = (0..c.layers.len()).map(|layer| {
        let at =
            u16::try_from(layer).map_err(|_| Error::InvalidConfig("too many layers".into()))?;
        let name = format!("{prefix}layers.{layer}.mlp.gate");
        let matrix = router_values(format, source, dtype, [experts, c.hidden], &name)?;
        Ok((at, matrix))
    });
    Ok((dtype, layers.collect::<Result<_>>()?))
}

/// The feeds of each layer, as the authors name them: the layers', then the layer that guesses', if the settings ask for it.
fn feeds(config: &Config, prefix: &str) -> Vec<String> {
    let layers = (0..config.layers.len()).map(|layer| format!("{prefix}layers.{layer}.mlp"));
    let guess = config.guessing.then(|| format!("{GUESSES}layers.0.mlp"));
    layers.chain(guess).collect()
}

/// The reader of `source`, of settings `config` typed as the checkpoint is.
fn reader<'a, B: Linear<Q>, Q: QuantFormat, T: TensorSource>(
    backend: &'a B,
    format: &'a Q,
    source: &'a T,
    config: &'a Config,
) -> Result<Reader<'a, B, Q, T>> {
    config.validate()?;
    let home = names::<Q>(source)?;
    let loader = Loader {
        backend,
        format,
        source,
    };
    let table = Arc::new(loader.f32s(&config.frequencies.table())?);
    Ok(Reader {
        loader,
        config,
        home,
        table,
    })
}

/// Reads a Qwen4 with experts from `source`, whose matrices are stored in `format`, and whose experts, of `catalog`, come from `store`.
/// Tensors are named as the authors name them.
pub fn load<B, Q, S>(
    backend: Arc<B>,
    config: &Config,
    format: &Q,
    source: &impl TensorSource,
    catalog: Arc<ExpertCatalog<Experts<Q>>>,
    store: S,
) -> Result<Qwen4<B, Q, S>>
where
    B: Qwen4Ops<Q> + RouteSteps + MoeBlock<Swiglu, Q> + Add + NGramIds + StreamGate + ShortConv,
    Q: QuantFormat,
    S: ExpertStore<B> + Send + Sync + 'static,
{
    load_routed::<B, Q, S, OnHost, Route>(
        backend,
        config,
        format,
        source,
        (catalog, store),
        |_, _, _| Ok(OnHost),
    )
}

/// The same, routed by `R` (with the settings and weights of [`Route`]), its experts run from a route on the device by the executor
/// that `routed` makes of the backend, the catalog and the store.
pub fn load_routed<B, Q, S, D, R>(
    backend: Arc<B>,
    config: &Config,
    format: &Q,
    source: &impl TensorSource,
    experts: (Arc<ExpertCatalog<Experts<Q>>>, S),
    routed: impl FnOnce(&B, &ExpertCatalog<Experts<Q>>, &S) -> Result<D>,
) -> Result<Qwen4<B, Q, S, D, R>>
where
    B: Qwen4Ops<Q> + RouteSteps + MoeBlock<Swiglu, Q> + Add + NGramIds + StreamGate + ShortConv,
    Q: QuantFormat,
    S: ExpertStore<B> + Send + Sync + 'static,
    R: Routes<B, Params = PartedParams<OfScoresParams>, Weights = PartedWeights<B, Vec<f32>>>,
    D: RunsRouted<B, Experts<Q>, R>,
{
    let open = None::<&fn(&[String]) -> Result<Infallible>>;
    load_with_rows(backend, config, format, source, experts, routed, open)
}

/// As [`load_routed`], its n-gram tables' rows gathered by the host from what `open` makes of each layer's table names (its shards in
/// order, or its one `.weight`), if given; in memory if not. The model, and the plans of its settings, take rows from the host only
/// then.
pub fn load_with_rows<B, Q, S, D, R, H>(
    backend: Arc<B>,
    config: &Config,
    format: &Q,
    source: &impl TensorSource,
    (catalog, store): (Arc<ExpertCatalog<Experts<Q>>>, S),
    routed: impl FnOnce(&B, &ExpertCatalog<Experts<Q>>, &S) -> Result<D>,
    open: Option<&impl Fn(&[String]) -> Result<H>>,
) -> Result<Qwen4<B, Q, S, D, R, H>>
where
    B: Qwen4Ops<Q> + RouteSteps + MoeBlock<Swiglu, Q> + Add + NGramIds + StreamGate + ShortConv,
    Q: QuantFormat,
    S: ExpertStore<B> + Send + Sync + 'static,
    R: Routes<B, Params = PartedParams<OfScoresParams>, Weights = PartedWeights<B, Vec<f32>>>,
    D: RunsRouted<B, Experts<Q>, R>,
    H: TableRows,
{
    let mut c = typed(config, format, source)?;
    config::set_tables_from_host(&mut c, open.is_some());
    let FeedKind::Experts {
        experts,
        top,
        shared: inner,
        normalize,
        ..
    } = c.feed
    else {
        return Err(Error::InvalidConfig("a Qwen4 without experts".into()));
    };
    let r = reader(&*backend, format, source, &c)?;
    let dtype = c.streams.dtype;
    let tokens = |layer, at| {
        let (params, weights) = r.ngrams(layer, at, open)?;
        let state = Or::First(params.state()?);
        let used = written(c.layers.len() + at)?;
        Ok((state, Work::Tokens((used, params, weights))))
    };
    let follows = |mlp: &str, at: u16| {
        let mut cx = LoadCx::new(r.loader, dtype, c.hidden);
        let (params, weights) =
            LoadFeed::<_, _, Scaled<Gated>>::load(&shared(inner), &mut cx, mlp)?;
        Ok(Work::Experts(at, Some((params, Arc::new(weights)))))
    };
    let model = body::<Qwen4Moe<Q, H>, B, Q, _, _, _>(&r, tokens, follows)?;
    let mut routers = BTreeMap::new();
    for (at, mlp) in feeds(&c, r.home.prefix).into_iter().enumerate() {
        let at = u16::try_from(at).map_err(|_| Error::InvalidConfig("too many layers".into()))?;
        let gate = format!("{mlp}.gate");
        routers.insert(at, router(&r.loader, dtype, [experts, c.hidden], &gate)?);
    }
    let normalize = if normalize {
        Normalize::Always
    } else {
        Normalize::Never
    };
    let routed = routed(&backend, &catalog, &store)?;
    let experts = Routed {
        catalog,
        store,
        route: route_of(dtype, c.hidden, [experts, top], normalize),
        routers,
        routed,
    };
    drop(r);
    Decoder::with_experts(backend, c, model, experts)
}

/// Reads a Qwen4 without experts from `source`, whose matrices are stored in `format`. Tensors are named as the authors name them.
pub fn load_dense<B, Q>(
    backend: Arc<B>,
    config: &Config,
    format: &Q,
    source: &impl TensorSource,
) -> Result<Qwen4Plain<B, Q>>
where
    B: Qwen4Ops<Q>,
    Q: QuantFormat,
{
    let c = typed(config, format, source)?;
    let FeedKind::Dense { inner } = c.feed else {
        return Err(Error::InvalidConfig("a Qwen4 with experts".into()));
    };
    let r = reader(&*backend, format, source, &c)?;
    let dtype = c.streams.dtype;
    let tokens = |_, _| Err(Error::InvalidConfig("a dense Qwen4 with n-grams".into()));
    let follows = |mlp: &str, _| {
        let mut cx = LoadCx::new(r.loader, dtype, c.hidden);
        let feed = GatedSpec::new(inner, SwigluArithmetic::DEFAULT);
        let (params, weights) = LoadFeed::<_, _, Gated>::load(&feed, &mut cx, mlp)?;
        Ok(Work::Feed((params, Arc::new(weights))))
    };
    let model = body::<Qwen4Dense<Q>, B, Q, _, _, _>(&r, tokens, follows)?;
    drop(r);
    Decoder::new(backend, c, model)
}
