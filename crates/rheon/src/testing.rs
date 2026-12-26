//! A made-up family that belongs to none, for tests of what builds and runs any model: a small decoder of attention over all rows
//! and a feed or routed experts, with made-up weights in a folder laid out as a checkpoint's. For the builder, its
//! models, whose weights are in any format: [`MadeUp`] is dense, with a tokenizer only, and [`MadeUpRouted`] has experts and a chat format, its routes landing on the
//! host; [`MadeUpStaying`] is the same on a backend that routes on the device; and [`MadeUpRelease`] is [`MadeUpRouted`] released in
//! the sizes of [`Config::routed`].

#![allow(
    clippy::missing_panics_doc,
    reason = "a helper panics where its test would"
)]

mod devices;
#[cfg(feature = "quant-mlx")]
pub mod forms;
pub mod given;
#[cfg(feature = "quant-mlx")]
pub mod paletted;
pub mod recording;
pub mod steps;

use std::{
    collections::BTreeMap,
    fs,
    marker::PhantomData,
    path::Path,
    sync::{
        Arc, Mutex, PoisonError,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::Instant,
};

use rheon_chat::{Fallback, testing as made};
use rheon_core::{
    Activations, Backend, CombineOrder, DType, Dense as Stored, Error, Expert as _,
    ExpertArithmetic, ExpertCatalog, ExpertKey, ExpertLayout, ExpertStore, Experts as ExpertSet,
    FromFiles, LayerNames, QuantFormat, ReadBack, RecordArithmetic, Result, Set, TensorDesc,
    TensorFile, TensorSource, TensorView, TransportError,
    ir::{Effect, StateUse},
};
use rheon_decoder::{
    Decoder, Gated, GatedWeights, Layout, Loaded as LoadedParts, Model, NoDraft, NoTokens, Part,
    Routed as RoutedExperts, Table, TableParams, TableWeights, Work, experts_arithmetic,
};
use rheon_devices::VisitDevices;
use rheon_experts::{Home, Stacks};
use rheon_layers::{
    attn::{Attend, AttendParams, Softmax as SoftmaxOfScores, sources::All},
    base::{Add, BiasedLinear, CopyRows, Embedding, Loader, Reads as ReadsLayout, load},
    ffn::{FeedForward, SwigluArithmetic, SwigluParams, SwigluWeights},
    moe::{
        Best, Listed, MakeRouted, MoeBlock, MoeRouted, Normalize, OfScores, OfScoresParams, OnHost,
        Own, Packed, PackedRoutes, Parted, PartedParams, PartedWeights, RouteSteps, Routes,
        RunsExperts, Softmax, Swiglu,
    },
    residual::{NormRounding, Plain, PlainParams, PlainWeights, Residual},
};
use rheon_mixers::{
    Attention, AttentionParams, AttentionWeights, Grouped, GroupedWeights, NoNorms, NoRotation,
};
use rheon_parallel_expert::Copied;
use rheon_predict::Gate;
use rheon_sample::{Chooser, Limit, TokenEngine};
use rheon_settings::{self as settings, Layers, Section, Settings};
use rheon_testing::{fixtures::Fixtures, folder::Folder as Made, values};
use rheon_tokens::Tokens;
use rheon_transport::{Requests, inproc};
use rheon_weights_safetensors::write;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

#[cfg(feature = "backend-cpu")]
pub use devices::cores;
pub use devices::{Given, chosen, device_of, worker};

use crate::builder::{
    BuildError, BuildResult, Dense, ExpertBackend, MakeRequesting, Requesting, Routed,
    family::{
        self, Chosen, ConfigOf, ExpertParts, ExpertSource, Family, FromFolder, LoadDense,
        LoadRouted, Loaded, Loading, Names, Opened, OptionsOf, Reads, Release, Size, Sizes, Told,
        tagged_as,
    },
    guesser::Routers,
    link::MakeLink,
    placement::{AssignExperts, Offer, Owners},
    text::{HasText, HasTokenizer},
};

/// Checks a two-rank build's remote refusal and returns the serving rank's local error.
#[track_caller]
pub fn rejection<T, S>((routing, serving): (BuildResult<T>, BuildResult<S>)) -> BuildError {
    let error = routing
        .map(drop)
        .expect_err("the build was rejected by its peer");
    let BuildError::Rank(Error::Rank {
        rank: 1, source, ..
    }) = error
    else {
        panic!("expected the serving rank's refusal, got {error:?}");
    };
    std::assert_matches!(
        source.primary(),
        Error::Transport(TransportError::Rejected(_))
    );

    serving
        .map(drop)
        .expect_err("the serving rank rejected the build")
}

/// Checks that a rank that serves ended because the one that routes failed: its link was aborted, and lost for that. Gives why, as this
/// rank was told.
#[track_caller]
pub fn let_go<S>(serving: BuildResult<S>) -> String {
    let error = serving
        .map(drop)
        .expect_err("the rank that routes let this one go");
    let (BuildError::Rank(lost) | BuildError::Component(lost)) = &error else {
        panic!("expected a lost link, got {error:?}");
    };
    assert!(lost.is_lost(), "{lost:?}");
    lost.to_string()
}

/// An invalid configuration or unsupported operation of the made-up model.
#[derive(Debug, thiserror::Error)]
pub enum ModelError {
    /// Invalid model dimensions or settings.
    #[error("a made-up model of {config:?}")]
    Configuration {
        /// Rejected model configuration.
        config: Box<Config>,
    },
    /// The layer count exceeds the index type.
    #[error("{count} layers: {source}")]
    Layers {
        /// Number of entries.
        count: usize,
        /// Original failure.
        source: std::num::TryFromIntError,
    },
    /// This family has no token parts.
    #[error("a made-up model with token parts")]
    TokenParts,
}

/// The facade's fixtures, such as the ids GLM-5's checkpoint gives the mixed prompts.
pub fn fixtures() -> Fixtures {
    rheon_testing::fixtures!()
}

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
        Err(Error::request(ModelError::Configuration {
            config: Box::new(self.clone()),
        }))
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

/// The made-up models' choices, with weights in format `Q`: attention over all rows without places, a gated feed or routed experts, plain residuals, and a
/// table at each end.
#[derive(Debug)]
pub struct Choices<Q = Stored>(PhantomData<fn() -> Q>);

impl<Q: QuantFormat> Model for Choices<Q> {
    type Config = Config;
    type Quant = Q;
    type TokenMixer = Attention<Grouped, All, SoftmaxOfScores, NoNorms, NoRotation>;
    type Feed = Gated;
    type Tokens = NoTokens;
    type Shortcut = Plain;
    type Ends = Table;
    type Join = NoDraft;

    /// Its routers read the trunk's rows.
    fn rows(config: &Config) -> Option<Activations> {
        Some(Activations {
            dtype: DTYPE,
            width: config.hidden,
        })
    }

    /// Each layer: attention, with a state of its own, then its feed or its experts.
    fn layout(config: &Config) -> Result<Layout> {
        config.validate()?;
        let mut layout = Layout::new();
        for layer in 0..config.layers {
            let state = u16::try_from(layer).map_err(|source| {
                Error::request(ModelError::Layers {
                    count: config.layers,
                    source,
                })
            })?;
            let effect = Effect::Writes;
            layout.push(Work::TokenMixer(StateUse { state, effect }.into()));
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

/// The routed experts of a layer, in format `Q`.
pub type Experts<Q = Stored> = Set<Swiglu, Q, Own>;

/// How a made-up model's routes run its experts, in format `Q`, on backend `B`.
pub trait Routing<B: Backend, Q: QuantFormat = Stored>: 'static {
    /// The route.
    type Route: Routes<B, Params = PartedParams<OfScoresParams>, Weights = PartedWeights<B, Vec<f32>>>;
    /// The way a layer's experts run from a route on the device, where one does.
    type Way: MakeRouted<B, Experts<Q>, Self::Route>;
}

/// What runs a made-up model's experts from a route on the device, routed as `W` says.
type Runs<W, B, Q> =
    <<W as Routing<B, Q>>::Way as MakeRouted<B, Experts<Q>, <W as Routing<B, Q>>::Route>>::Runner;

/// Every route lands on the host: on any backend.
#[derive(Debug)]
pub struct Lands;

impl<B: RouteSteps, Q: QuantFormat> Routing<B, Q> for Lands {
    type Route = Parted<Softmax, Best, OfScores>;
    type Way = OnHost;
}

/// A layer whose experts all stay in the store runs from its route on the device, without landing; the others land. On a backend
/// that routes on the device.
#[derive(Debug)]
pub struct Stays;

impl<B, Q> Routing<B, Q> for Stays
where
    B: MoeRouted<Swiglu, Q> + PackedRoutes<Softmax, OfScores>,
    Q: QuantFormat,
{
    type Route = Packed<Softmax, Best, OfScores>;
    type Way = Listed;
}

/// The dense model on backend `B`.
pub type DenseModel<B, Q = Stored> = Decoder<Choices<Q>, B>;

/// The model with routed experts on backend `B`, its experts from store `S`, routed as `W` says.
pub type RoutedModel<B, S, W = Lands, Q = Stored> = Decoder<
    Choices<Q>,
    B,
    RoutedExperts<B, Experts<Q>, <W as Routing<B, Q>>::Route, S, Runs<W, B, Q>>,
>;

/// What a backend runs a made-up model's layers with, its weights in format `Q`, its experts aside.
pub trait Ops<Q: QuantFormat = Stored>:
    Attend<All>
    + BiasedLinear<Q>
    + CopyRows
    + Embedding<Q>
    + FeedForward<Q>
    + Residual<Plain>
    + ReadBack
{
}

impl<B, Q: QuantFormat> Ops<Q> for B where
    B: Attend<All>
        + BiasedLinear<Q>
        + CopyRows
        + Embedding<Q>
        + FeedForward<Q>
        + Residual<Plain>
        + ReadBack
{
}

/// What a backend runs the model with routed experts with.
pub trait RoutedOps<Q: QuantFormat = Stored>:
    Ops<Q> + RouteSteps + MoeBlock<Swiglu, Q> + Add
{
}

impl<Q: QuantFormat, B: Ops<Q> + RouteSteps + MoeBlock<Swiglu, Q> + Add> RoutedOps<Q> for B {}

/// What a backend runs the made-up model's experts with for another rank, in format `Q`: nothing else of the model. A backend of these
/// alone serves them:
///
/// ```
/// # use rheon::{Dense, builder::{BuildResult, Opens, ServedExperts, Worker}, cluster::{Device, InMemory}, family::Tensors};
/// # use rheon::{safetensors::Checkpoint, testing::{ExpertOps, MadeUpRouted}, transport::inproc::Server};
/// # fn serving<D>(gpu: &Device<D, InMemory>, tensors: Tensors<'_, Checkpoint<Vec<u8>>>, link: Server) -> BuildResult<()>
/// # where
/// #     D: Opens<Backend: ExpertOps>,
/// # {
/// Worker::on(&gpu.host())
///     .serving(gpu, ServedExperts::of_model::<MadeUpRouted>(tensors.stored_as::<Dense>()))
///     .run_over(link)?;
/// # Ok(())
/// # }
/// ```
///
/// and builds no model, which asks for the ops of every layer:
///
/// ```compile_fail,E0277
/// # use rheon::{Dense, Engine, builder::Opens, cluster::{Device, InMemory}, family::Tensors, safetensors::Checkpoint};
/// # use rheon::testing::{ExpertOps, MadeUpRouted};
/// # fn alone<D: Opens<Backend: ExpertOps>>(gpu: &Device<D, InMemory>, tensors: Tensors<'_, Checkpoint<Vec<u8>>>) {
/// let ready = Engine::for_model::<MadeUpRouted>()
///     .with_tensors(tensors.stored_as::<Dense>())
///     .on(gpu)
///     .build();
/// # }
/// ```
///
/// A backend that doesn't run the experts themselves serves none, though it combines and reads them:
///
/// ```compile_fail,E0277
/// # use rheon::{Dense, DenseLayout, ReadBack, builder::{Opens, ServedExperts, Worker}, cluster::{Device, InMemory}};
/// # use rheon::{family::Tensors, safetensors::Checkpoint};
/// # use rheon::{layers::{base::Reads, moe::MoeCombine}, testing::MadeUpRouted, transport::inproc::Server};
/// # fn serving<D>(gpu: &Device<D, InMemory>, tensors: Tensors<'_, Checkpoint<Vec<u8>>>, link: Server)
/// # where
/// #     D: Opens<Backend: ReadBack + MoeCombine + Reads<DenseLayout>>,
/// # {
/// let served = Worker::on(&gpu.host())
///     .serving(gpu, ServedExperts::of_model::<MadeUpRouted>(tensors.stored_as::<Dense>()))
///     .run_over(link);
/// # }
/// ```
pub trait ExpertOps<Q: QuantFormat = Stored>:
    MoeBlock<Swiglu, Q> + ReadBack + ReadsLayout<ExpertLayout<Experts<Q>>>
{
}

impl<Q: QuantFormat, B> ExpertOps<Q> for B where
    B: MoeBlock<Swiglu, Q> + ReadBack + ReadsLayout<ExpertLayout<Experts<Q>>>
{
}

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
            let at = u16::try_from(layer).map_err(|source| {
                Error::request(ModelError::Layers {
                    count: config.layers,
                    source,
                })
            })?;
            let matrices = |expert| {
                ["gate", "up", "down"]
                    .map(|part| format!("{}.experts.{expert}.{part}", layer_name(layer)))
                    .into()
            };
            Ok(LayerNames {
                layer: at,
                experts: (0..config.experts).map(matrices).collect(),
                shapes: Swiglu::shapes(&config.feed()),
                optional: false,
            })
        })
        .collect()
}

/// The catalog of the routed experts that `source` holds or describes in `format`, with gaps for the others. Reads only their
/// descriptors.
pub fn catalog<Q: QuantFormat>(
    config: &Config,
    format: &Q,
    source: &impl TensorSource,
) -> Result<ExpertCatalog<Experts<Q>>> {
    config.validate()?;
    let mut catalog = ExpertCatalog::default();
    for layer in expert_names(config)? {
        catalog.add_held(format, source, config.feed(), &layer)?;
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

/// The parts of a model of `config`, read from `source` in `format`, and each layer's router, if it has experts.
#[expect(
    clippy::type_complexity,
    reason = "a model's parts, and its routers as the route keeps them"
)]
fn loaded<B: Ops<Q>, Q: QuantFormat>(
    backend: &B,
    config: &Config,
    format: &Q,
    source: &impl TensorSource,
) -> Result<(
    LoadedParts<Choices<Q>, B>,
    BTreeMap<u16, PartedWeights<B, Vec<f32>>>,
)> {
    let c = config;
    let loader = Loader {
        backend,
        format,
        source,
    };
    // Validated before the sizes are divided.
    let layout = Choices::<Q>::layout(c)?;
    let attend = c.attend();
    let mut parts = Vec::new();
    let mut routers = BTreeMap::new();
    for (at, work) in layout.into_iter().enumerate() {
        let name = layer_name(at / 2);
        let (norm, work) = match work {
            Work::TokenMixer(used) => {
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
                (
                    "attn_norm",
                    Work::TokenMixer((used, params, Arc::new(weights))),
                )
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
                ("feed_norm", Work::Feed((c.feed(), Arc::new(weights))))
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
            Work::Tokens(_) => return Err(Error::capability(ModelError::TokenParts)),
        };
        let shortcut = PlainWeights {
            norm: loader.tensor(&format!("{name}.{norm}.weight"), &[c.hidden])?,
        };
        parts.push(Part {
            work,
            shortcut: Some(Arc::new(shortcut)),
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

/// Reads the dense model of `config` from `source`, its weights in `format`.
pub fn load_dense<B: Ops<Q>, Q: QuantFormat>(
    backend: Arc<B>,
    config: Config,
    format: &Q,
    source: &impl TensorSource,
) -> Result<DenseModel<B, Q>> {
    let (model, _) = loaded(&*backend, &config, format, source)?;
    Decoder::new(backend, config, model)
}

/// Reads the model of `config` with routed experts from `source`, its weights in `format`, its experts, of `catalog`, from `store`, routed as `W` says.
pub fn load_routed<W, B, Q, S>(
    backend: Arc<B>,
    config: Config,
    format: &Q,
    source: &impl TensorSource,
    (catalog, store): (Arc<ExpertCatalog<Experts<Q>>>, S),
) -> Result<RoutedModel<B, S, W, Q>>
where
    W: Routing<B, Q>,
    B: RoutedOps<Q>,
    Q: QuantFormat,
    S: ExpertStore<B> + Send + Sync + 'static,
{
    let (model, routers) = loaded(&*backend, &config, format, source)?;
    let experts = RoutedExperts {
        routed: W::Way::runner(&*backend, &catalog, &store)?,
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
///
/// # Panics
///
/// If a step fails.
pub fn picks(engine: &mut impl TokenEngine, prompt: &[u32], new: usize) -> Vec<u8> {
    try_picks(engine, prompt, new).unwrap()
}

/// [`picks`], or why a step failed.
pub fn try_picks(engine: &mut impl TokenEngine, prompt: &[u32], new: usize) -> Result<Vec<u8>> {
    let chooser = Chooser {
        logprobs: Some(4),
        ..Chooser::greedy()
    };
    let mut bytes = Vec::new();
    engine.read(prompt, &chooser, &Limit::None)?;
    for _ in 0..new {
        let pick = engine.decode(&chooser, &Limit::None)?;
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
    Ok(bytes)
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
    /// Why it was aborted, if it was.
    pub aborted: Mutex<Option<String>>,
    /// Messages sent on it: what it counts, for a report.
    pub asked: AtomicU64,
}

/// A link to a rank in the same process that tells what was done with it, and makes itself.
pub struct Watched(pub inproc::Requester, pub Arc<Seen>);

impl MakeLink for Watched {
    type Settings = ();
}

impl<B: Backend> MakeRequesting<B> for Watched {
    type Link = Self;

    fn requesting(self, _: &Arc<B>, (): &()) -> Result<Self> {
        self.1.made.store(true, Ordering::Relaxed);
        Ok(self)
    }
}

impl Requests for Watched {
    type Ticket = <inproc::Requester as Requests>::Ticket;

    fn submit(
        &self,
        tag: u64,
        request: &[u8],
        reply: usize,
        until: Option<Instant>,
    ) -> Result<Self::Ticket> {
        self.1.asked.fetch_add(1, Ordering::Relaxed);
        self.0.submit(tag, request, reply, until)
    }

    fn wait(&self, ticket: Self::Ticket, into: &mut [u8], until: Option<Instant>) -> Result<usize> {
        self.0.wait(ticket, into, until)
    }

    fn stop(&self, until: Option<Instant>) -> Result<()> {
        assert!(
            !self.1.stopped.swap(true, Ordering::Relaxed),
            "duplicate stop"
        );
        self.0.stop(until)
    }

    fn abort(&self, why: &str) {
        *self
            .1
            .aborted
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(why.to_owned());
        self.0.abort(why);
    }

    fn lost(&self) -> Option<Error> {
        self.0.lost()
    }
}

impl<B: Backend> Requesting<B> for Watched {
    type Exchange = Copied;
    type Counts = Seen;

    fn counts(&self) -> Option<Arc<Seen>> {
        Some(Arc::clone(&self.1))
    }

    fn report(seen: &Seen) -> Value {
        json!({"asked": seen.asked.load(Ordering::Relaxed)})
    }

    fn close(self, _: Option<Instant>) -> Result<()> {
        assert!(
            !self.1.closed.swap(true, Ordering::Relaxed),
            "duplicate close"
        );
        Ok(())
    }
}

/// Compiles where the dense model `M`, stored in format `Q`, loads on backend `B`.
pub const fn loads_dense<B: Backend, M: LoadDense<B, Q>, Q: FromFiles>() {}

/// Compiles where the model with routed experts `M`, stored in format `Q`, loads on backend `B`.
pub const fn loads_routed<B: Backend, M: LoadRouted<B, Q>, Q: FromFiles>() {}

/// Compiles where backend `B` serves the experts of model `M`, stored in format `Q`, to another rank.
pub const fn serves_experts<B, M, Q>()
where
    B: ExpertBackend<M::Experts>,
    M: ExpertSource<Q>,
    Q: FromFiles,
    <M::Experts as ExpertSet>::By: RunsExperts<B, M::Experts>,
{
}

/// The made-up models' family.
pub struct MadeUpFamily;

/// How its models run.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(default)]
pub struct Options {
    /// The limit on a feed's or an expert's activation's inputs, in place of the config's, if set. Ranks must share it.
    pub clamp: Option<f32>,
}

impl Section for Options {
    const NAME: &'static str = "model";
}

impl Options {
    /// `config` as these change it.
    fn applied(&self, config: Config) -> Config {
        Config {
            clamp: self.clamp.or(config.clamp),
            ..config
        }
    }
}

impl Family for MadeUpFamily {
    const NAME: &'static str = "made-up";
    type Config = Config;
    type Options = Options;

    fn running(config: Config, options: &Options) -> Config {
        options.applied(config)
    }

    fn validate(config: &Config) -> Result<()> {
        config.validate()
    }

    /// After nothing, an embedding `embed` and a head `head`; its experts each on their own, or stacked as MLX stacks them.
    fn names() -> Names {
        Names {
            stacks: vec![Stacks::new("experts", "switch_mlp")],
            ..Names::only(Home::new("", "head"), "embed")
        }
    }

    fn experts(config: &Config, _: &Options, _: Home) -> Result<Vec<LayerNames>> {
        if config.experts == 0 {
            return Ok(Vec::new());
        }
        expert_names(config)
    }

    fn reads(_: &Config, _: &Options) -> impl Fn(&str) -> Reads {
        |name: &str| {
            if name.contains(".experts.") || name.contains(".switch_mlp.") {
                Reads::Expert
            } else {
                Reads::Matrix
            }
        }
    }
}

/// The made-up dense model: its text files hold a tokenizer, and no chat format.
pub struct MadeUp;

/// What [`MadeUp`]'s `config.json` is tagged.
pub const DENSE: &str = "made_up";

impl MadeUp {
    /// Its model as a checkpoint's folder.
    pub fn folder() -> Made {
        folder_of(&Config::dense(), DENSE, |_| false)
    }
}

impl family::Model for MadeUp {
    type Family = MadeUpFamily;
    type Kind = Dense;

    fn tagged(document: &Value) -> bool {
        tagged_as(document, &[DENSE], &[])
    }

    fn fits(config: &Config) -> bool {
        config.experts == 0
    }
}

impl<B: Ops<Q>, Q: FromFiles> LoadDense<B, Q> for MadeUp {
    type Model = DenseModel<B, Q>;

    fn load<T: TensorSource>(
        backend: Arc<B>,
        tensors: &Opened<'_, T, Q>,
        config: Config,
        _: &Options,
        _: &mut Loading<'_>,
    ) -> Result<Loaded<B, Self::Model>> {
        let model = load_dense(backend, config, &tensors.format, &tensors.tensors)?;
        let (config, state) = (model.config().clone(), model.state()?);
        Ok(Loaded::new(model, config, state))
    }
}

impl HasTokenizer for MadeUp {
    fn tokenizer(dir: &Path) -> rheon_chat::Result<Tokens> {
        made::tokens_in(dir)
    }

    fn ends(config: &Config) -> &[u32] {
        &config.ends
    }
}

/// The made-up model with routed experts, routed as `W` says: its experts read from the folder's files as routes pick them, alone or
/// split over ranks, and its text files hold the made-up chat format of [`rheon_chat::testing`].
pub struct MadeUpWith<W>(PhantomData<fn() -> W>);

/// The one whose routes land on the host: on any backend.
pub type MadeUpRouted = MadeUpWith<Lands>;

/// The one whose layers run from the route on the device where their experts stay: on a backend that routes there.
pub type MadeUpStaying = MadeUpWith<Stays>;

/// What [`MadeUpRouted`]'s `config.json` is tagged.
pub const ROUTED: &str = "made_up_routed";

/// A preset of [`MadeUpRouted`], in TOML: room for every expert of [`Config::routed`], half of them given to the rank that serves.
pub const ROUTED_PRESET: &str = "
[store]
gib = 0
slots = 12
readers = 2
keep_freed_mib = 0

[placement]
helper_share = 0.5
";

/// [`ROUTED_PRESET`]'s settings with each of `changes`.
///
/// # Panics
///
/// If a change can't be read.
pub fn routed_settings(changes: &[&str]) -> Settings {
    let layers = (changes.iter()).try_fold(Layers::new().toml(ROUTED_PRESET), |layers, change| {
        layers.change(change)
    });
    layers.unwrap().settings().unwrap()
}

/// A placement written out: by layer, the rank that runs each expert.
#[derive(Clone, Debug)]
pub struct Written(pub Vec<Vec<u16>>);

impl AssignExperts for Written {
    type Settings = ();

    fn assign<X: ExpertSet>(self, _: &ExpertCatalog<X>, _: &[Offer], (): &()) -> Result<Owners> {
        Ok((0..).zip(self.0).collect())
    }
}

impl<W> MadeUpWith<W> {
    /// Its model as a checkpoint's folder.
    pub fn folder() -> Made {
        folder_of(&Config::routed(), ROUTED, |_| false)
    }
}

impl<W: 'static> family::Model for MadeUpWith<W> {
    type Family = MadeUpFamily;
    type Kind = Routed;
    const NAME: &'static str = "made-up-routed";

    fn tagged(document: &Value) -> bool {
        tagged_as(document, &[ROUTED], &[])
    }

    fn fits(config: &Config) -> bool {
        config.experts > 0
    }
}

/// The sizes of [`Config::routed`].
pub struct RoutedSizes;

impl Sizes for RoutedSizes {
    type Model = MadeUpRouted;
    const NAME: &'static str = "Made-Up-6x2";

    fn sizes(config: &Config) -> Vec<Size> {
        let released = Config::routed();
        vec![
            Size::new("layers", config.layers, released.layers),
            Size::new("experts", config.experts, released.experts),
            Size::new("top", config.top, released.top),
        ]
    }
}

/// [`MadeUpRouted`] as released in the sizes of [`Config::routed`].
pub type MadeUpRelease = Release<RoutedSizes>;

/// A folder of the model with routed experts, read once.
pub struct Prepared<'a, T, Q> {
    folder: Opened<'a, T, Q>,
    /// Its config, as it runs.
    config: Config,
    /// What both ranks must share, but the config.
    shared: Value,
}

impl<Q: FromFiles, W: 'static> ExpertSource<Q> for MadeUpWith<W> {
    type Experts = Experts<Q>;
    type Prepared<'a, T: TensorSource + 'a> = Prepared<'a, T, Q>;

    fn opened<'p, 'a, T: TensorSource + 'a>(
        prepared: &'p Prepared<'a, T, Q>,
    ) -> &'p Opened<'a, T, Q> {
        &prepared.folder
    }

    fn catalog<'a, T: TensorSource + 'a>(
        prepared: &Prepared<'a, T, Q>,
        source: &impl TensorSource,
    ) -> Result<ExpertCatalog<Experts<Q>>> {
        catalog(&prepared.config, &prepared.folder.experts.format, source)
    }

    fn runs<'a, T: TensorSource + 'a>(_: &Prepared<'a, T, Q>, _: ExpertKey) -> bool {
        true
    }

    fn arithmetic<'p, 'a: 'p, T: TensorSource + 'a>(
        prepared: &'p Prepared<'a, T, Q>,
    ) -> &'p impl ExpertArithmetic<Experts<Q>> {
        &prepared.config
    }

    fn top<'a, T: TensorSource + 'a>(prepared: &Prepared<'a, T, Q>) -> usize {
        prepared.config.top
    }
}

impl<Q: FromFiles, W: 'static> FromFolder<Q> for MadeUpWith<W> {
    fn prepare<'a, T: TensorSource + 'a>(
        folder: Opened<'a, T, Q>,
        (config, _): (Config, &Value),
        options: &Options,
    ) -> Result<Prepared<'a, T, Q>> {
        let model = serde_json::to_value(options).map_err(Error::request)?;
        Ok(Prepared {
            folder,
            config,
            shared: json!({"model": model}),
        })
    }

    fn shared<'a, T: TensorSource + 'a>(prepared: &Prepared<'a, T, Q>) -> Value {
        prepared.shared.clone()
    }
}

/// Its `config.json`.
impl<Q: FromFiles, W: 'static> Told<Q> for MadeUpWith<W> {}

impl<Q: FromFiles, W: 'static> Routers<Q> for MadeUpWith<W> {
    type Score = Softmax;
    type Pick = Best;

    /// Its routers rank as the model's route does: a softmax of logits of the activations' type, then the best, with no bias.
    fn routers<'a, T: TensorSource + 'a>(
        prepared: &Prepared<'a, T, Q>,
    ) -> Result<BTreeMap<u16, Gate<Softmax, Best>>> {
        let experts = prepared.config.experts;
        (routers(&prepared.config, &prepared.folder.tensors)?.into_iter())
            .map(|(layer, weight)| Ok((layer, Gate::new(weight, experts, DTYPE, Vec::new())?)))
            .collect()
    }
}

impl<B: RoutedOps<Q>, Q: FromFiles, W: Routing<B, Q>> LoadRouted<B, Q> for MadeUpWith<W> {
    type Model<S: ExpertStore<B> + 'static> = RoutedModel<B, Arc<S>, W, Q>;

    fn load<'a, T: TensorSource + 'a, S: ExpertStore<B> + 'static>(
        backend: Arc<B>,
        prepared: &Prepared<'a, T, Q>,
        parts: ExpertParts<Experts<Q>, S>,
        _: &mut Loading<'_>,
    ) -> Result<Loaded<B, Self::Model<S>>> {
        let (config, folder) = (prepared.config.clone(), &prepared.folder);
        let model =
            load_routed::<W, _, _, _>(backend, config, &folder.format, &folder.tensors, parts)?;
        let (config, state) = (model.config().clone(), model.state()?);
        Ok(Loaded::new(model, config, state))
    }
}

/// Model `M` without its routers, all else its own: a model for which a guesser that reads routers can't be chosen. One that reads none
/// can, as can none:
///
/// ```
/// # use rheon::{Dense, DenseLayout, Engine, builder::{BuildResult, Opens}, cluster::{Device, InMemory}, family::Tensors, safetensors::Checkpoint};
/// # use rheon::layers::base::{BestTokens, ChooseTokens, Reads};
/// # use rheon::testing::{MadeUpRouted, RoutedOps, WithoutRouters};
/// # fn alone<D>(gpu: &Device<D, InMemory>, tensors: Tensors<'_, Checkpoint<Vec<u8>>>) -> BuildResult<()>
/// # where
/// #     D: Opens<Backend: RoutedOps + BestTokens + ChooseTokens + Reads<DenseLayout>>,
/// # {
/// let ready = Engine::for_model::<WithoutRouters<MadeUpRouted>>()
///     .with_tensors(tensors.stored_as::<Dense>())
///     .on(gpu)
///     .with_experts(|experts| experts.without_guesses())
///     .build()?;
/// # ready.finish(Ok(())).map_err(Into::into)
/// # }
/// ```
///
/// `Lookahead`, which reads them, can't, whether the builder takes it unless told otherwise:
///
/// ```compile_fail,E0277
/// # use rheon::{Dense, DenseLayout, Engine, builder::Opens, cluster::{Device, InMemory}, family::Tensors, safetensors::Checkpoint};
/// # use rheon::layers::base::{BestTokens, ChooseTokens, Reads};
/// # use rheon::testing::{MadeUpRouted, RoutedOps, WithoutRouters};
/// # fn alone<D>(gpu: &Device<D, InMemory>, tensors: Tensors<'_, Checkpoint<Vec<u8>>>)
/// # where
/// #     D: Opens<Backend: RoutedOps + BestTokens + ChooseTokens + Reads<DenseLayout>>,
/// # {
/// let ready = Engine::for_model::<WithoutRouters<MadeUpRouted>>()
///     .with_tensors(tensors.stored_as::<Dense>())
///     .on(gpu)
///     .build();
/// # }
/// ```
///
/// or is told to:
///
/// ```compile_fail,E0277
/// # use rheon::{Dense, DenseLayout, Engine, builder::{Opens, guesser::Lookahead}, cluster::{Device, InMemory}, family::Tensors, safetensors::Checkpoint};
/// # use rheon::layers::base::{BestTokens, ChooseTokens, Reads};
/// # use rheon::testing::{MadeUpRouted, RoutedOps, WithoutRouters};
/// # fn alone<D>(gpu: &Device<D, InMemory>, tensors: Tensors<'_, Checkpoint<Vec<u8>>>)
/// # where
/// #     D: Opens<Backend: RoutedOps + BestTokens + ChooseTokens + Reads<DenseLayout>>,
/// # {
/// let ready = Engine::for_model::<WithoutRouters<MadeUpRouted>>()
///     .with_tensors(tensors.stored_as::<Dense>())
///     .on(gpu)
///     .with_experts(|experts| experts.guessed_by(Lookahead))
///     .build();
/// # }
/// ```
pub struct WithoutRouters<M>(PhantomData<fn() -> M>);

impl<M: family::Model> family::Model for WithoutRouters<M> {
    type Family = M::Family;
    type Kind = M::Kind;
    const NAME: &'static str = M::NAME;
    const OWN_EXPERTS: bool = M::OWN_EXPERTS;
    const TABLES: bool = M::TABLES;

    fn tagged(document: &Value) -> bool {
        M::tagged(document)
    }

    fn fits(config: &ConfigOf<M>) -> bool {
        M::fits(config)
    }

    fn check(config: &ConfigOf<M>) -> Result<()> {
        M::check(config)
    }

    fn options(settings: &mut Settings) -> settings::Result<OptionsOf<M>> {
        M::options(settings)
    }

    fn migrating(config: &ConfigOf<M>, options: &OptionsOf<M>) -> OptionsOf<M> {
        M::migrating(config, options)
    }
}

impl<M: ExpertSource<Q>, Q: FromFiles> ExpertSource<Q> for WithoutRouters<M> {
    type Experts = M::Experts;
    type Prepared<'a, T: TensorSource + 'a> = M::Prepared<'a, T>;

    fn opened<'p, 'a, T: TensorSource + 'a>(
        prepared: &'p Self::Prepared<'a, T>,
    ) -> &'p Opened<'a, T, Q> {
        M::opened(prepared)
    }

    fn catalog<'a, T: TensorSource + 'a>(
        prepared: &Self::Prepared<'a, T>,
        source: &impl TensorSource,
    ) -> Result<ExpertCatalog<Self::Experts>> {
        M::catalog(prepared, source)
    }

    fn runs<'a, T: TensorSource + 'a>(prepared: &Self::Prepared<'a, T>, key: ExpertKey) -> bool {
        M::runs(prepared, key)
    }

    fn arithmetic<'p, 'a: 'p, T: TensorSource + 'a>(
        prepared: &'p Self::Prepared<'a, T>,
    ) -> &'p impl ExpertArithmetic<Self::Experts> {
        M::arithmetic(prepared)
    }

    fn top<'a, T: TensorSource + 'a>(prepared: &Self::Prepared<'a, T>) -> usize {
        M::top(prepared)
    }
}

impl<M: FromFolder<Q>, Q: FromFiles> FromFolder<Q> for WithoutRouters<M> {
    fn prepare<'a, T: TensorSource + 'a>(
        tensors: Opened<'a, T, Q>,
        config: (ConfigOf<M>, &Value),
        options: &OptionsOf<M>,
    ) -> Result<Self::Prepared<'a, T>> {
        M::prepare(tensors, config, options)
    }

    fn prepare_serving<'a, T: TensorSource + 'a>(
        tensors: Opened<'a, T, Q>,
        config: (ConfigOf<M>, &Value),
        options: &OptionsOf<M>,
    ) -> Result<Self::Prepared<'a, T>> {
        M::prepare_serving(tensors, config, options)
    }

    fn shared<'a, T: TensorSource + 'a>(prepared: &Self::Prepared<'a, T>) -> Value {
        M::shared(prepared)
    }
}

impl<M: Told<Q>, Q: FromFiles> Told<Q> for WithoutRouters<M> {
    fn told<'a, T: TensorSource + 'a>(
        prepared: &Self::Prepared<'a, T>,
        chosen: (&Chosen<ConfigOf<M>>, &OptionsOf<M>),
    ) -> Result<Value> {
        M::told(prepared, chosen)
    }

    fn agrees<'a, T: TensorSource + 'a>(
        prepared: &Self::Prepared<'a, T>,
        chosen: &Chosen<ConfigOf<M>>,
        theirs: &Value,
    ) -> Result<()> {
        M::agrees(prepared, chosen, theirs)
    }
}

impl<B: Backend, Q: FromFiles, M: LoadRouted<B, Q>> LoadRouted<B, Q> for WithoutRouters<M> {
    type Model<S: ExpertStore<B> + 'static> = M::Model<S>;

    fn devices<'a, T: TensorSource + 'a>(
        prepared: &Self::Prepared<'a, T>,
        visit: &mut impl VisitDevices,
    ) -> Result<()> {
        M::devices(prepared, visit)
    }

    fn load<'a, T: TensorSource + 'a, S: ExpertStore<B> + 'static>(
        backend: Arc<B>,
        prepared: &Self::Prepared<'a, T>,
        parts: ExpertParts<Self::Experts, S>,
        with: &mut Loading<'_>,
    ) -> Result<Loaded<B, Self::Model<S>>> {
        M::load(backend, prepared, parts, with)
    }
}

impl<W: 'static> HasTokenizer for MadeUpWith<W> {
    fn tokenizer(dir: &Path) -> rheon_chat::Result<Tokens> {
        made::tokens_in(dir)
    }

    fn ends(config: &Config) -> &[u32] {
        &config.ends
    }
}

impl<W: 'static> HasText for MadeUpWith<W> {
    type Format = made::Made;

    fn format(dir: &Path, ends: Fallback<'_>) -> rheon_chat::Result<made::Made> {
        made::Made::from_folder(dir, ends)
    }
}
