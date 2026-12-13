//! A made-up family that belongs to none, for tests of what builds and runs any model: a small decoder of attention over all rows
//! and a feed or routed experts, with made-up weights in a folder laid out as a checkpoint's. As families of the builder,
//! [`MadeUp`] is its dense form, with a tokenizer only, and [`MadeUpRouted`] the one with experts, with a chat format, whose
//! routes land on the host; [`MadeUpStaying`] is the same on a backend that routes on the device.

#![allow(
    clippy::missing_panics_doc,
    reason = "a helper panics where its test would"
)]

#[cfg(feature = "quant-mlx")]
pub mod paletted;

use std::{
    collections::BTreeMap,
    fs,
    marker::PhantomData,
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Instant,
};

use rheon_chat::testing as made;
use rheon_core::{
    Backend, CombineOrder, DType, Dense as Stored, Described, Error, ExpertArithmetic,
    ExpertCatalog, ExpertKey, ExpertStore, Experts as ExpertSet, LayerNames, Layered, ReadBack,
    RecordArithmetic, Result, Set, TensorDesc, TensorFile, TensorSource, TensorView,
    ir::{Effect, StateUse},
};
use rheon_decoder::{
    Decoder, Gated, GatedWeights, Layout, Loaded as LoadedParts, Model, NoDraft, NoTokens, Part,
    Routed as RoutedExperts, Table, TableParams, TableWeights, Work, experts_arithmetic,
};
use rheon_experts::Stacks;
use rheon_layers::{
    attn::{Attend, AttendParams, Softmax as SoftmaxOfScores, sources::All},
    base::{Add, BiasedLinear, CopyRows, Embedding, Loader, load},
    ffn::{FeedForward, SwigluArithmetic, SwigluParams, SwigluWeights},
    moe::{
        Best, Lists, MoeBlock, MoeRouted, Normalize, OfScores, OfScoresParams, OnHost, Own, Packed,
        PackedRoutes, Parted, PartedParams, PartedWeights, RouteSteps, Routes, RunsRouted, Softmax,
        Swiglu,
    },
    residual::{NormRounding, Plain, PlainParams, PlainWeights, Residual},
};
use rheon_mixers::{
    Attention, AttentionParams, AttentionWeights, Grouped, GroupedWeights, NoNorms, NoRotation,
};
use rheon_parallel_expert::Copied;
use rheon_predict::Gate;
use rheon_sample::{Chooser, Limit, TokenEngine};
use rheon_testing::{folder::Folder as Made, values};
use rheon_tokens::Tokens;
use rheon_transport::{Requests, inproc};
use rheon_weights_safetensors::write;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::builder::{
    Dense, Requesting, Routed, Store,
    family::{ExpertParts, Family, Folder, LoadDense, LoadRouted, Loaded, tagged_as},
    parts::{self, failed},
    sections::{
        EngineSettings, GuessSettings, HostSettings, LinkSettings, LoadSettings, PlacementSettings,
        StoreSettings,
    },
    text::{HasText, HasTokenizer},
};

/// The type of the models' activations, and of their weights.
pub const DTYPE: DType = DType::F32;

/// A made-up model's settings, as its `config.json` has them.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
pub struct Config {
    /// How many ids it has.
    pub vocab: usize,
    /// Its rows' width.
    pub hidden: usize,
    /// Its layers.
    pub layers: usize,
    /// Each layer's heads, which divide its rows' width.
    pub heads: usize,
    /// The width inside a feed, and inside a routed expert.
    pub inner: usize,
    /// Each layer's routed experts, in place of its feed; none for the dense model.
    #[serde(default)]
    pub experts: usize,
    /// Experts each row picks.
    #[serde(default)]
    pub top: usize,
    /// The limit on an expert's activation's inputs, if any.
    #[serde(default)]
    pub clamp: Option<f32>,
    /// The ids that end a reply.
    #[serde(rename = "eos_token_id")]
    pub ends: Vec<u32>,
}

impl Config {
    /// The dense model: two layers over the made-up tokens of [`rheon_chat::testing`], ending at its `<end>`.
    pub fn dense() -> Self {
        Self {
            vocab: made::END as usize + 1,
            hidden: 16,
            layers: 2,
            heads: 2,
            inner: 24,
            experts: 0,
            top: 0,
            clamp: None,
            ends: vec![made::END],
        }
    }

    /// The same with six routed experts a layer in place of its feed, of which a row picks two.
    pub fn routed() -> Self {
        Self {
            experts: 6,
            top: 2,
            ..Self::dense()
        }
    }

    /// Fails unless the sizes fit each other.
    pub fn validate(&self) -> Result<()> {
        let fits = self.heads > 0
            && self.hidden.is_multiple_of(self.heads)
            && self.top <= self.experts
            && (self.experts == 0) == (self.top == 0);
        if fits {
            return Ok(());
        }
        Err(Error::InvalidConfig(format!("a made-up model of {self:?}")))
    }

    /// Its attention: every head a query's and a key's.
    fn attend(&self) -> AttendParams {
        let head = self.hidden / self.heads;
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_precision_loss,
            reason = "rounded to f32"
        )]
        let scale = (head as f64).sqrt().recip() as f32;
        AttendParams {
            dtype: DTYPE,
            heads: self.heads,
            key_heads: self.heads,
            key: head,
            value: head,
            scale,
        }
    }

    /// A feed's settings, and a routed expert's.
    pub const fn feed(&self) -> SwigluParams {
        SwigluParams {
            dtype: DTYPE,
            hidden: self.hidden,
            intermediate: self.inner,
            clamp: self.clamp,
            stacked: false,
            arithmetic: SwigluArithmetic::DEFAULT,
        }
    }

    /// How its rows are routed: the best of a softmax, their weights divided by their sum.
    const fn route(&self) -> PartedParams<OfScoresParams> {
        PartedParams {
            dtype: DTYPE,
            logits: DTYPE,
            hidden: self.hidden,
            experts: self.experts,
            top: self.top,
            weigh: OfScoresParams {
                normalize: Normalize::Always,
                epsilon: 0.0,
                scale: 1.0,
                to: Some(DTYPE),
            },
            order: CombineOrder::ExpertId,
        }
    }
}

/// Its routed experts run with their weights as stored.
impl<X: ExpertSet> ExpertArithmetic<X> for Config {
    fn expert_arithmetic(&self, _: u16) -> Vec<RecordArithmetic> {
        vec![experts_arithmetic()]
    }
}

/// The made-up models' choices: attention over all rows without places, a gated feed or routed experts, plain residuals, and a
/// table at each end.
#[derive(Debug)]
pub struct Choices;

impl Model for Choices {
    type Config = Config;
    type Quant = Stored;
    type Mixer = Attention<Grouped, All, SoftmaxOfScores, NoNorms, NoRotation>;
    type Feed = Gated;
    type Tokens = NoTokens;
    type Shortcut = Plain;
    type Ends = Table;
    type Join = NoDraft;

    /// Each layer: attention, with a state of its own, then its feed or its experts.
    fn layout(config: &Config) -> Result<Layout> {
        config.validate()?;
        let mut layout = Layout::new();
        for layer in 0..config.layers {
            let state = u16::try_from(layer)
                .map_err(|_| Error::InvalidConfig(format!("{} layers", config.layers)))?;
            let effect = Effect::Writes;
            layout.push(Work::Mixer(StateUse { state, effect }.into()));
            layout.push(if config.experts == 0 {
                Work::Feed(())
            } else {
                Work::Experts(state, None)
            });
        }
        Ok(layout)
    }

    fn ends(config: &Config) -> &[u32] {
        &config.ends
    }
}

/// The routed experts of a layer.
pub type Experts = Set<Swiglu, Stored, Own>;

/// How a made-up model's routes run its experts on backend `B`.
pub trait Routing<B: Backend>: 'static {
    /// The route.
    type Route: Routes<B, Params = PartedParams<OfScoresParams>, Weights = PartedWeights<B, Vec<f32>>>;
    /// What runs a layer's experts from a route on the device, where one does.
    type Runs: RunsRouted<B, Experts, Self::Route>;

    /// It, for the experts of `catalog` in `store`.
    fn runs(
        backend: &B,
        catalog: &ExpertCatalog<Experts>,
        store: &impl ExpertStore<B>,
    ) -> Result<Self::Runs>;
}

/// Every route lands on the host: on any backend.
#[derive(Debug)]
pub struct Lands;

impl<B: RouteSteps> Routing<B> for Lands {
    type Route = Parted<Softmax, Best, OfScores>;
    type Runs = OnHost;

    fn runs(_: &B, _: &ExpertCatalog<Experts>, _: &impl ExpertStore<B>) -> Result<OnHost> {
        Ok(OnHost)
    }
}

/// A layer whose experts all stay in the store runs from its route on the device, without landing; the others land. On a backend
/// that routes on the device.
#[derive(Debug)]
pub struct Stays;

impl<B> Routing<B> for Stays
where
    B: MoeRouted<Swiglu, Stored> + PackedRoutes<Softmax, OfScores>,
{
    type Route = Packed<Softmax, Best, OfScores>;
    type Runs = Lists<B, Experts>;

    fn runs(
        backend: &B,
        catalog: &ExpertCatalog<Experts>,
        store: &impl ExpertStore<B>,
    ) -> Result<Lists<B, Experts>> {
        Lists::new(backend, catalog, store)
    }
}

/// The dense model on backend `B`.
pub type DenseModel<B> = Decoder<Choices, B>;

/// The model with routed experts on backend `B`, its experts from store `S`, routed as `W` says.
pub type RoutedModel<B, S, W = Lands> = Decoder<
    Choices,
    B,
    RoutedExperts<B, Experts, <W as Routing<B>>::Route, S, <W as Routing<B>>::Runs>,
>;

/// What a backend runs a made-up model's layers with, its experts aside.
pub trait Ops:
    Attend<All>
    + BiasedLinear<Stored>
    + CopyRows
    + Embedding<Stored>
    + FeedForward<Stored>
    + Residual<Plain>
    + ReadBack
{
}

impl<B> Ops for B where
    B: Attend<All>
        + BiasedLinear<Stored>
        + CopyRows
        + Embedding<Stored>
        + FeedForward<Stored>
        + Residual<Plain>
        + ReadBack
{
}

/// What a backend runs the model with routed experts with.
pub trait RoutedOps: Ops + RouteSteps + MoeBlock<Swiglu, Stored> + Add {}

impl<B: Ops + RouteSteps + MoeBlock<Swiglu, Stored> + Add> RoutedOps for B {}

/// The name of layer `layer`'s tensors' prefix.
fn layer_name(layer: usize) -> String {
    format!("layers.{layer}")
}

/// Where layer `layer`'s router is, `[experts, hidden]`.
fn router_name(layer: usize) -> String {
    format!("{}.router.weight", layer_name(layer))
}

/// The matrices of each layer's routed experts, as the folder names them.
pub fn expert_names(config: &Config) -> Result<Vec<LayerNames>> {
    (0..config.layers)
        .map(|layer| {
            let at =
                u16::try_from(layer).map_err(|_| Error::InvalidConfig("too many layers".into()))?;
            let matrices = |expert| {
                ["gate", "up", "down"]
                    .map(|part| format!("{}.experts.{expert}.{part}", layer_name(layer)))
                    .into()
            };
            Ok(LayerNames {
                layer: at,
                experts: (0..config.experts).map(matrices).collect(),
                optional: false,
            })
        })
        .collect()
}

/// The catalog of the routed experts that `source` holds or describes. Reads only their descriptors.
pub fn catalog(config: &Config, source: &impl TensorSource) -> Result<ExpertCatalog<Experts>> {
    config.validate()?;
    let mut catalog = ExpertCatalog::default();
    for layer in expert_names(config)? {
        catalog.add(&Stored, source, layer.layer, config.feed(), &layer.experts)?;
    }
    Ok(catalog)
}

/// Each layer's router on the host, a row of `hidden` for each expert.
pub fn routers(config: &Config, source: &impl TensorSource) -> Result<BTreeMap<u16, Vec<f32>>> {
    let shape = [config.experts, config.hidden];
    expert_names(config)?
        .into_iter()
        .map(|layer| {
            let matrix = load::values(source, &router_name(layer.layer.into()), &shape)?;
            Ok((layer.layer, matrix))
        })
        .collect()
}

/// The parts of a model of `config`, read from `source`, and each layer's router, if it has experts.
#[expect(
    clippy::type_complexity,
    reason = "a model's parts, and its routers as the route keeps them"
)]
fn loaded<B: Ops>(
    backend: &B,
    config: &Config,
    source: &impl TensorSource,
) -> Result<(
    LoadedParts<Choices, B>,
    BTreeMap<u16, PartedWeights<B, Vec<f32>>>,
)> {
    let c = config;
    let loader = Loader {
        backend,
        format: &Stored,
        source,
    };
    // Validated before the sizes are divided.
    let layout = Choices::layout(c)?;
    let attend = c.attend();
    let mut parts = Vec::new();
    let mut routers = BTreeMap::new();
    for (at, work) in layout.into_iter().enumerate() {
        let name = layer_name(at / 2);
        let (norm, work) = match work {
            Work::Mixer(used) => {
                let product = |part: &str| {
                    loader.product(&format!("{name}.attn.{part}"), [c.hidden, c.hidden], false)
                };
                let weights = AttentionWeights {
                    keys: GroupedWeights {
                        queries: product("q")?,
                        keyed: Some([product("k")?, product("v")?]),
                        output: product("o")?,
                    },
                    reading: (),
                    combine: (),
                    norms: (),
                    rotation: (),
                };
                let params = AttentionParams {
                    hidden: c.hidden,
                    attend,
                    reading: (),
                    combine: (),
                    norms: (),
                    rotation: (),
                    shift: 0,
                };
                ("attn_norm", Work::Mixer((used, params, weights)))
            }
            Work::Feed(()) => {
                let matrix = |part: &str, rows, cols| {
                    loader.matrix(&format!("{name}.feed.{part}"), rows, cols)
                };
                let weights = GatedWeights::Plain(SwigluWeights {
                    gate: matrix("gate", c.inner, c.hidden)?,
                    up: matrix("up", c.inner, c.hidden)?,
                    down: matrix("down", c.hidden, c.inner)?,
                });
                ("feed_norm", Work::Feed((c.feed(), weights)))
            }
            Work::Experts(layer, _) => {
                let router = PartedWeights {
                    matrix: loader.tensor(&router_name(at / 2), &[c.experts, c.hidden])?,
                    bias: None,
                    pick: Vec::new(),
                    eligible: Vec::new(),
                };
                routers.insert(layer, router);
                ("feed_norm", Work::Experts(layer, None))
            }
            Work::Tokens(_) => return Err(Error::Unsupported("a made-up model with token parts")),
        };
        let shortcut = PlainWeights {
            norm: loader.tensor(&format!("{name}.{norm}.weight"), &[c.hidden])?,
        };
        parts.push(Part {
            work,
            shortcut: Some(shortcut),
        });
    }
    let model = LoadedParts {
        states: vec![Grouped::state(&attend, None)?; c.layers],
        parts,
        shortcut: PlainParams {
            dtype: DTYPE,
            hidden: c.hidden,
            norm_eps: 1e-5,
            rounding: NormRounding::Twice,
        },
        last: loader.tensor("norm.weight", &[c.hidden])?,
        ends: (
            TableParams {
                dtype: DTYPE,
                vocab: c.vocab,
                logits: None,
            },
            TableWeights {
                embedding: Arc::new(loader.matrix("embed", c.vocab, c.hidden)?),
                head: Arc::new(loader.matrix("head", c.vocab, c.hidden)?),
            },
        ),
        draft: None,
    };
    Ok((model, routers))
}

/// Reads the dense model of `config` from `source`.
pub fn load_dense<B: Ops>(
    backend: Arc<B>,
    config: Config,
    source: &impl TensorSource,
) -> Result<DenseModel<B>> {
    let (model, _) = loaded(&*backend, &config, source)?;
    Decoder::new(backend, config, model)
}

/// Reads the model of `config` with routed experts from `source`, its experts, of `catalog`, from `store`, routed as `W` says.
pub fn load_routed<W, B, S>(
    backend: Arc<B>,
    config: Config,
    source: &impl TensorSource,
    (catalog, store): (Arc<ExpertCatalog<Experts>>, S),
) -> Result<RoutedModel<B, S, W>>
where
    W: Routing<B>,
    B: RoutedOps,
    S: ExpertStore<B> + Send + Sync + 'static,
{
    let (model, routers) = loaded(&*backend, &config, source)?;
    let experts = RoutedExperts {
        routed: W::runs(&*backend, &catalog, &store)?,
        catalog,
        store,
        route: config.route(),
        routers,
    };
    Decoder::with_experts(backend, config, model, experts)
}

/// The weights of a model of `config`, made up, under the names its loaders read: the same for a name each time, and unlike for
/// unlike names.
pub fn weights(config: &Config) -> TensorFile {
    let c = config;
    let mut file = TensorFile::default();
    let mut add = |name: String, shape: &[usize]| {
        let seed =
            (name.bytes()).fold(7_usize, |seed, byte| (seed * 31 + usize::from(byte)) % 9973);
        let made = values::around(shape.iter().product(), seed, 0.5);
        let tensor = (TensorDesc::new(DTYPE, shape), values::bytes(DTYPE, &made));
        file.tensors.insert(name, tensor);
    };
    for end in ["embed", "head"] {
        add(format!("{end}.weight"), &[c.vocab, c.hidden]);
    }
    add("norm.weight".into(), &[c.hidden]);
    let swiglu = |of: String| {
        [
            ("gate", [c.inner, c.hidden]),
            ("up", [c.inner, c.hidden]),
            ("down", [c.hidden, c.inner]),
        ]
        .map(|(part, shape)| (format!("{of}.{part}.weight"), shape))
    };
    for layer in 0..c.layers {
        let name = layer_name(layer);
        for norm in ["attn_norm", "feed_norm"] {
            add(format!("{name}.{norm}.weight"), &[c.hidden]);
        }
        for part in ["q", "k", "v", "o"] {
            add(format!("{name}.attn.{part}.weight"), &[c.hidden, c.hidden]);
        }
        if c.experts == 0 {
            for (matrix, shape) in swiglu(format!("{name}.feed")) {
                add(matrix, &shape);
            }
            continue;
        }
        add(router_name(layer), &[c.experts, c.hidden]);
        for expert in 0..c.experts {
            for (matrix, shape) in swiglu(format!("{name}.experts.{expert}")) {
                add(matrix, &shape);
            }
        }
    }
    file
}

/// The model of `config` as a checkpoint's folder: its `config.json`, tagged `tag`; its weights in `model.safetensors`, but for the
/// tensors `drop` names; and the made-up tokens' file.
pub fn folder_of(config: &Config, tag: &str, drop: impl Fn(&str) -> bool) -> Made {
    let folder = Made::new(tag);
    let mut document = serde_json::to_value(config).unwrap();
    document["model_type"] = tag.into();
    fs::write(folder.0.join("config.json"), document.to_string()).unwrap();
    let file = weights(config);
    let kept =
        (file.tensors.iter())
            .filter(|(name, _)| !drop(name))
            .map(|(name, (desc, bytes))| {
                let view = TensorView::new(desc.clone(), bytes).unwrap();
                (name.as_str(), view)
            });
    let bytes = write(kept, &BTreeMap::new()).unwrap();
    fs::write(folder.0.join("model.safetensors"), bytes).unwrap();
    made::write_tokens(&folder.0);
    folder
}

/// Each pick of a greedy run of `engine` that reads `prompt` and decodes at most `new` tokens, with its log probability and its
/// four most likely tokens', as bytes: what a run must give whatever built its engine.
pub fn picks(engine: &mut impl TokenEngine, prompt: &[u32], new: usize) -> Vec<u8> {
    let chooser = Chooser {
        logprobs: Some(4),
        ..Chooser::greedy()
    };
    let mut bytes = Vec::new();
    engine.read(prompt, &chooser, &Limit::None).unwrap();
    for _ in 0..new {
        let pick = engine.decode(&chooser, &Limit::None).unwrap();
        bytes.extend(pick.token.to_le_bytes());
        let logprobs = pick.logprobs.expect("log probabilities");
        bytes.extend(logprobs.chosen.to_bits().to_le_bytes());
        for likely in &logprobs.top {
            bytes.extend(likely.token.to_le_bytes());
            bytes.extend(likely.logprob.to_bits().to_le_bytes());
        }
        if engine.ends().contains(&pick.token) {
            break;
        }
    }
    bytes
}

/// What was done with a [`Watched`] link.
#[derive(Debug, Default)]
pub struct Seen {
    /// Whether it was made.
    pub made: AtomicBool,
    /// Whether the other rank was told to stop.
    pub stopped: AtomicBool,
    /// Whether it was closed.
    pub closed: AtomicBool,
}

/// A link to a rank in the same process that tells what was done with it.
pub struct Watched(pub inproc::Requester, pub Arc<Seen>);

impl Requests for Watched {
    type Ticket = <inproc::Requester as Requests>::Ticket;

    fn submit(
        &self,
        tag: u64,
        request: &[u8],
        reply: usize,
        until: Option<Instant>,
    ) -> Result<Self::Ticket> {
        self.0.submit(tag, request, reply, until)
    }

    fn wait(&self, ticket: Self::Ticket, into: &mut [u8], until: Option<Instant>) -> Result<usize> {
        self.0.wait(ticket, into, until)
    }

    fn stop(&self) -> Result<()> {
        self.1.stopped.store(true, Ordering::Relaxed);
        self.0.stop()
    }
}

impl<B: Backend> Requesting<B> for Watched {
    type Exchange = Copied;
    type Counts = ();

    fn counts(&self) -> Option<Arc<()>> {
        None
    }

    fn close(self) -> Result<()> {
        self.1.closed.store(true, Ordering::Relaxed);
        Ok(())
    }
}

/// Compiles where the dense family `F` loads on backend `B`.
pub const fn loads_dense<B: Backend, F: LoadDense<B>>() {}

/// Compiles where the family with routed experts `F` loads on backend `B`.
pub const fn loads_routed<B: Backend, F: LoadRouted<B>>() {}

/// The config of the model in `dir`, as family `F` reads it, and `config.json` as it is.
fn config_of<F: Family<Config = Config>>(dir: &Path) -> Result<(Config, Value)> {
    let document = fs::read_to_string(dir.join("config.json")).map_err(failed)?;
    let whole: Value = serde_json::from_str(&document).map_err(failed)?;
    Ok((F::config(&whole)?, whole))
}

/// The made-up dense model as a family of the builder: its text files hold a tokenizer, and no chat format.
pub struct MadeUp;

/// What [`MadeUp`]'s `config.json` is tagged.
pub const DENSE: &str = "made_up";

/// [`MadeUp`]'s preset, in TOML.
pub const DENSE_PRESET: &str = "
[engine]
chunk = 512
picks_on_device = false
choose_on_device = false

[host]
awake = false
";

/// [`MadeUp`]'s settings, a section for each part.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct DenseSettings {
    /// The engine.
    pub engine: EngineSettings,
    /// The host.
    pub host: HostSettings,
}

impl MadeUp {
    /// Its model as a checkpoint's folder.
    pub fn folder() -> Made {
        folder_of(&Config::dense(), DENSE, |_| false)
    }
}

impl Family for MadeUp {
    const NAME: &'static str = "made-up";
    type Settings = DenseSettings;
    const PRESET: &'static str = DENSE_PRESET;
    type Config = Config;
    type Kind = Dense;

    fn tagged(document: &Value) -> bool {
        tagged_as(document, &[DENSE], &[])
    }

    fn fits(config: &Config) -> bool {
        config.experts == 0
    }

    fn engine(settings: &DenseSettings) -> &EngineSettings {
        &settings.engine
    }

    fn host(settings: &DenseSettings) -> &HostSettings {
        &settings.host
    }
}

impl<B: Ops> LoadDense<B> for MadeUp {
    type Model = DenseModel<B>;

    fn load<T: TensorSource>(
        backend: Arc<B>,
        folder: &Folder<'_, T>,
        _: &DenseSettings,
    ) -> Result<Loaded<B, Self::Model>> {
        let (config, _) = config_of::<Self>(folder.dir)?;
        let model = load_dense(backend, config, folder.tensors)?;
        let (config, state) = (model.config().clone(), model.state()?);
        Ok(Loaded::new(model, config, state))
    }
}

impl HasTokenizer for MadeUp {
    fn tokenizer(dir: &Path) -> rheon_chat::Result<Tokens> {
        made::tokens_in(dir)
    }
}

/// The made-up model with routed experts as a family of the builder, routed as `W` says: its experts read from the folder's files
/// as routes pick them, alone or split over two ranks, and its text files hold the made-up chat format of [`rheon_chat::testing`].
pub struct MadeUpWith<W>(PhantomData<fn() -> W>);

/// The one whose routes land on the host: on any backend.
pub type MadeUpRouted = MadeUpWith<Lands>;

/// The one whose layers run from the route on the device where their experts stay: on a backend that routes there.
pub type MadeUpStaying = MadeUpWith<Stays>;

/// What [`MadeUpRouted`]'s `config.json` is tagged.
pub const ROUTED: &str = "made_up_routed";

/// [`MadeUpRouted`]'s preset, in TOML: room for every expert of [`Config::routed`], none loaded first, none guessed.
pub const ROUTED_PRESET: &str = "
[model]

[engine]
chunk = 512
picks_on_device = false
choose_on_device = false

[store]
gib = 0
slots = 12
whole_records = false
piece_kb = 512
soonest = false
guess_readers = 0
readers = 2
all_ready = true
keep_freed_mib = 0
fading = [8.0, 32.0, 0.2]

[load]
preload = false
stay = false

[guesses]
ahead = []
rows = \"each\"
many = 128
keep_late = true

[link]
large_frames = 33

[placement]
helper_share = 0.5

[host]
awake = false
";

/// [`MadeUpRouted`]'s settings, a section for each part.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct RoutedSettings {
    /// The model.
    pub model: ModelSettings,
    /// The engine.
    pub engine: EngineSettings,
    /// The store of experts.
    pub store: StoreSettings,
    /// What is loaded before a host starts.
    pub load: LoadSettings,
    /// Guessed experts.
    pub guesses: GuessSettings,
    /// The link between the hosts.
    pub link: LinkSettings,
    /// Who runs which expert.
    pub placement: PlacementSettings,
    /// The host.
    pub host: HostSettings,
}

/// How the model with routed experts runs.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ModelSettings {
    /// The limit on an expert's activation's inputs, in place of the config's, if set. Ranks must share it.
    #[serde(default)]
    pub clamp: Option<f32>,
}

impl<W> MadeUpWith<W> {
    /// Its model as a checkpoint's folder.
    pub fn folder() -> Made {
        folder_of(&Config::routed(), ROUTED, |_| false)
    }
}

impl<W: 'static> Family for MadeUpWith<W> {
    const NAME: &'static str = "made-up-routed";
    type Settings = RoutedSettings;
    const PRESET: &'static str = ROUTED_PRESET;
    type Config = Config;
    type Kind = Routed;

    fn tagged(document: &Value) -> bool {
        tagged_as(document, &[ROUTED], &[])
    }

    fn fits(config: &Config) -> bool {
        config.experts > 0
    }

    fn engine(settings: &RoutedSettings) -> &EngineSettings {
        &settings.engine
    }

    fn host(settings: &RoutedSettings) -> &HostSettings {
        &settings.host
    }
}

/// A folder of the model with routed experts, read once.
pub struct Prepared<'a, T> {
    folder: Folder<'a, T>,
    /// Its config as `config.json` has it, for comparing with the other rank's.
    read: Config,
    /// As the settings change it.
    config: Config,
    /// What both ranks must share, but `read`.
    shared: Value,
    /// `config.json` as it is.
    whole: Value,
}

impl<B: RoutedOps, W: Routing<B>> LoadRouted<B> for MadeUpWith<W> {
    type Experts = Experts;
    type Model = RoutedModel<B, Arc<Store<B, Experts>>, W>;
    type Prepared<'a, T: TensorSource + 'a> = Prepared<'a, T>;
    type Score = Softmax;
    type Pick = Best;

    fn store(settings: &RoutedSettings) -> &StoreSettings {
        &settings.store
    }

    fn load_settings(settings: &RoutedSettings) -> LoadSettings {
        settings.load.clone()
    }

    fn guesses(settings: &RoutedSettings) -> &GuessSettings {
        &settings.guesses
    }

    fn link(settings: &RoutedSettings) -> &LinkSettings {
        &settings.link
    }

    fn placement(settings: &RoutedSettings) -> &PlacementSettings {
        &settings.placement
    }

    fn prepare<'a, T: TensorSource + 'a>(
        folder: &Folder<'a, T>,
        settings: &RoutedSettings,
    ) -> Result<Prepared<'a, T>> {
        let (read, whole) = config_of::<Self>(folder.dir)?;
        let config = Config {
            clamp: settings.model.clamp.or(read.clamp),
            ..read.clone()
        };
        let model = serde_json::to_value(&settings.model).map_err(failed)?;
        Ok(Prepared {
            folder: Folder { ..*folder },
            read,
            config,
            shared: json!({"model": model}),
            whole,
        })
    }

    fn whole<'p, 'a, T: TensorSource + 'a>(prepared: &'p Prepared<'a, T>) -> &'p Value {
        &prepared.whole
    }

    fn agrees<'a, T: TensorSource + 'a>(prepared: &Prepared<'a, T>, theirs: &Value) -> Result<()> {
        parts::agrees(theirs, &prepared.read)
    }

    fn shared<'a, T: TensorSource + 'a>(prepared: &Prepared<'a, T>) -> Value {
        prepared.shared.clone()
    }

    fn expert_names<'a, T: TensorSource + 'a>(
        prepared: &Prepared<'a, T>,
    ) -> Result<Vec<LayerNames>> {
        expert_names(&prepared.config)
    }

    fn described<'a, T: TensorSource + 'a, L: Requests>(
        prepared: &Prepared<'a, T>,
        link: &L,
        names: &[LayerNames],
    ) -> Result<Described> {
        rheon_parallel_expert::described(link, &Stored, prepared.folder.tensors, names)
    }

    fn catalog<'a, T: TensorSource + 'a>(
        prepared: &mut Prepared<'a, T>,
        described: Described,
    ) -> Result<Arc<ExpertCatalog<Experts>>> {
        let source = Layered(prepared.folder.tensors, described);
        Ok(Arc::new(catalog(&prepared.config, &source)?))
    }

    fn experts<'a, T: TensorSource + 'a>(prepared: &Prepared<'a, T>) -> (&'a Path, Stacks) {
        (prepared.folder.dir, Stacks::default())
    }

    fn tensors<'p, 'a, T: TensorSource + 'a>(
        prepared: &'p Prepared<'a, T>,
    ) -> &'p (impl TensorSource + 'a) {
        prepared.folder.tensors
    }

    fn runs<'a, T: TensorSource + 'a>(_: &Prepared<'a, T>, _: ExpertKey) -> bool {
        true
    }

    fn arithmetic<'p, 'a, T: TensorSource + 'a>(
        prepared: &'p Prepared<'a, T>,
    ) -> &'p impl ExpertArithmetic<Experts> {
        &prepared.config
    }

    fn top<'a, T: TensorSource + 'a>(prepared: &Prepared<'a, T>) -> usize {
        prepared.config.top
    }

    /// Its routers rank as the model's route does: a softmax of logits of the activations' type, then the best, with no bias.
    fn routers<'a, T: TensorSource + 'a>(
        prepared: &Prepared<'a, T>,
    ) -> Result<BTreeMap<u16, Gate<Softmax, Best>>> {
        let experts = prepared.config.experts;
        (routers(&prepared.config, prepared.folder.tensors)?.into_iter())
            .map(|(layer, weight)| Ok((layer, Gate::new(weight, experts, DTYPE, Vec::new())?)))
            .collect()
    }

    fn load<'a, T: TensorSource + 'a>(
        backend: Arc<B>,
        prepared: &Prepared<'a, T>,
        parts: ExpertParts<B, Experts>,
    ) -> Result<Loaded<B, Self::Model>> {
        let config = prepared.config.clone();
        let model = load_routed::<W, _, _>(backend, config, prepared.folder.tensors, parts)?;
        let (config, state) = (model.config().clone(), model.state()?);
        Ok(Loaded::new(model, config, state))
    }
}

impl<W: 'static> HasTokenizer for MadeUpWith<W> {
    fn tokenizer(dir: &Path) -> rheon_chat::Result<Tokens> {
        made::tokens_in(dir)
    }
}

impl<W: 'static> HasText for MadeUpWith<W> {
    type Format = made::Made;

    fn format(dir: &Path) -> rheon_chat::Result<made::Made> {
        made::Made::from_folder(dir)
    }
}
