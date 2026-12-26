//! A family and its models: what turns a model's folder into a model. [`Family`] is an architecture, and [`Model`] a model of one,
//! both apart from any backend and any format of weights; [`LoadDense`] and [`LoadRouted`] are how a model loads on a backend from
//! tensors in a format, without experts and with them, and [`ExpertSource`] what a model with experts is on any rank, on no backend:
//! a family's model prepares it of its folder ([`FromFolder`]), and a model composed in code of its spec; over ranks, the rank that
//! routes tells the others which model it runs ([`Told`]). A family's model that is its spec ([`Specced`]), dense or with routed
//! experts, has these of the spec. A [`Release`] is a model of the sizes it was released in.

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    sync::{Arc, Mutex, PoisonError},
};

use rheon_cluster::DeviceRef;
use rheon_core::{
    Backend, DType, Drive, Error, ExpertArithmetic, ExpertCatalog, ExpertKey, ExpertStore, Experts,
    FromFiles, LayerNames, Listed, Result, TensorSource, error::Cause,
};
use rheon_decoder::{
    self as decoder, Decoder, DraftJoin, Ends, ExpertPart, Feed, KeptOf, TokenPart,
    spec::{self, Choices, ComparedChoices, OpenTables, Spec, TokensChoice},
};
use rheon_devices::{Devices, Opens, VisitDevices};
use rheon_experts::Home;
use rheon_experts_ssd::{
    DiskRows, Reading, RowReads,
    contiguous::{self, Manifest, Progress},
};
use rheon_layers::moe::{Pick, Score};
use rheon_mixers::TokenMixer;
use rheon_predict::{Gate, Order};
use rheon_settings::{self as settings, Sections, Settings};
use rheon_states::States;
use rheon_tokens::Tokens;
use serde::{Deserialize as _, de::DeserializeOwned};
use serde_json::{Map, Value};

pub use super::{
    Dense, Routed,
    composed::{DenseSpec, FromSpec, SpecSource},
    release::{Release, Size, Sizes},
    tensors::{
        Chosen, ConfigSource, Dir, Form, Names, NoFolder, Opened, OpenedExperts, Reads, StoredAs,
        Tensors, Unsaid,
    },
};
use super::{
    ModelError, composed::DenseSpecModel, guesser::Routers, parts, parts::AgreementError, sections,
};
use crate::migrate::MigrateSettings;

/// An architecture, apart from any backend: what its models share.
pub trait Family {
    /// Its name, for reports, and as a caller names it.
    const NAME: &'static str;
    /// Its config, as its crate parses it.
    type Config: Clone + DeserializeOwned + PartialEq;
    /// What a caller may choose about running a model of it, read of the settings.
    type Options: Sections + Clone;

    /// `config.json`, `document`, read by its architecture's crate.
    fn config(document: &Value) -> Result<Self::Config, Cause> {
        Self::Config::deserialize(document).map_err(Cause::new)
    }

    /// `config`, read or given, as `options` change it: what a model of it runs, the specs and preparations of which apply no options
    /// of their own. By default, the same.
    fn running(config: Self::Config, options: &Self::Options) -> Self::Config {
        let _ = options;
        config
    }

    /// Fails unless `config` holds together: its architecture's own checks, which its parsing makes too. A config that runs is held to
    /// them before any tensor is opened.
    fn validate(config: &Self::Config) -> Result<()>;

    /// The names that a folder may keep its tensors under. By default, after nothing, an embedding `embed` and a head `head`.
    fn names() -> Names {
        Names::only(Home::new("", "head"), "embed")
    }

    /// The names of the matrices of the routed experts, by layer, that its models of `config`, as its options change it
    /// ([`running`](Self::running)), load, where the family's own names are in `home`; none for models without them. A folder's way of
    /// keeping experts is found by them.
    fn experts(
        config: &Self::Config,
        options: &Self::Options,
        home: Home,
    ) -> Result<Vec<LayerNames>>;

    /// What its models of `config`, as its options change it ([`running`](Self::running)), read each tensor as, by the name a folder
    /// stores it under: those they never load, such as a vision tower's, as [`Reads::Nothing`], which then tell nothing of how the folder
    /// is stored. By default, each is part of a matrix.
    fn reads(config: &Self::Config, options: &Self::Options) -> impl Fn(&str) -> Reads {
        let _ = (config, options);
        |_: &str| Reads::Matrix
    }
}

/// Read the document exchanged with a peer using the selected family.
fn shared_config<F: Family>(document: &Value) -> Result<F::Config> {
    F::config(document).map_err(|source| {
        Error::request(AgreementError::Family {
            family: F::NAME,
            source,
        })
    })
}

/// Whether a model of choices `C` may have parts that read tables ([`Model::TABLES`] of one that is its spec).
pub const fn has_tables<C: Choices>() -> bool {
    <C::Tokens as TokensChoice>::TABLES
}

/// A model of a family, apart from any backend: what a checkpoint of it can't be without.
#[diagnostic::on_unimplemented(
    message = "`{Self}` isn't a model",
    note = "a family's crate has the types of its models: `Engine::for_model::<M>()` takes one"
)]
pub trait Model: 'static {
    /// Its family.
    type Family: Family;
    /// Whether it is dense ([`Dense`]) or routes to experts ([`Routed`]), which says how it builds.
    type Kind;
    /// Its name in messages: its family's, unless it has one of its own.
    const NAME: &'static str = <Self::Family as Family>::NAME;
    /// Whether it reads routed experts from a folder of their own ([`Tensors::experts_from`]).
    const OWN_EXPERTS: bool = false;
    /// Whether its type may have parts that read tables, whose settings the builder reads then (`tables`), before any config is.
    const TABLES: bool = false;

    /// Whether `config.json`, `document`, carries its tags: its outer and inner `model_type`.
    fn tagged(document: &Value) -> bool;

    /// Whether it is the model of `config`: of a family's models, the one that is.
    fn fits(config: &ConfigOf<Self>) -> bool {
        let _ = config;
        true
    }

    /// Fails, saying why, if `config` isn't of the sizes the model is released in, where its type names a release.
    fn check(config: &ConfigOf<Self>) -> Result<()> {
        let _ = config;
        Ok(())
    }

    /// Its family's options, of the settings it reads: a model that has no use for some leaves them unread.
    fn options(settings: &mut Settings) -> settings::Result<OptionsOf<Self>> {
        Sections::read(settings)
    }

    /// `options` of a model of `config` as a migration reads it: with every expert that it takes, also one that the model doesn't run as
    /// they say. By default, the same.
    fn migrating(config: &ConfigOf<Self>, options: &OptionsOf<Self>) -> OptionsOf<Self> {
        let _ = config;
        options.clone()
    }
}

/// The config of model `M`'s family.
pub type ConfigOf<M> = <<M as Model>::Family as Family>::Config;

/// The options of model `M`'s family.
pub type OptionsOf<M> = <<M as Model>::Family as Family>::Options;

/// Whether `document`, a `config.json`, is tagged as one of `outer` and, if it says, one of `inner` (its `text_config`'s); or, with no
/// outer tag, as one of `inner`; or, a flat config with no `text_config` (or a null one), as one of either.
pub fn tagged_as(document: &Value, outer: &[&str], inner: &[&str]) -> bool {
    if document["text_config"].is_null()
        && let Some(tag) = document["model_type"].as_str()
    {
        return outer.contains(&tag) || inner.contains(&tag);
    }
    let (outer_tag, inner_tag) = (
        document["model_type"].as_str(),
        document["text_config"]["model_type"].as_str(),
    );
    match (outer_tag, inner_tag) {
        (None, None) => false,
        (o, i) => o.is_none_or(|o| outer.contains(&o)) && i.is_none_or(|i| inner.contains(&i)),
    }
}

/// A model that migrates its routed experts, stored in format `Q`, to contiguous copies, and verifies them.
pub trait Migrate<Q: FromFiles>: Model + Sized {
    /// Its routed experts.
    type Experts: Experts<Quant = Q>;

    /// The catalog of every expert that `tensors` hold, whose folder's `config.json` is `config`, those it runs or not as `options` say;
    /// with no other rank's descriptions.
    fn every_expert<T: TensorSource>(
        tensors: &Opened<'_, T, Q>,
        config: ConfigOf<Self>,
        options: &OptionsOf<Self>,
    ) -> Result<ExpertCatalog<Self::Experts>>;

    /// Migrates the experts of `tensors`, which must hold every expert, to `dest` as `settings` say, telling `progress` how it
    /// goes. With `settings.weights`, refused for experts in a folder of their own.
    fn migrate<T: Listed>(
        tensors: &Tensors<'_, T, impl Form<Quant = Q>>,
        options: &OptionsOf<Self>,
        settings: &MigrateSettings,
        dest: &Path,
        progress: Option<fn(Progress)>,
    ) -> Result<Manifest> {
        if settings.weights && tensors.experts.is_some() {
            return Err(Error::request(ModelError::SeparateExperts));
        }
        let (opened, catalog) = cataloged::<Self, Q, T>(tensors, options)?;
        let (dir, ways) = (opened.experts.folder()?, &opened.experts.ways);
        let writing = settings.writing(&catalog, ways, progress)?;
        contiguous::write(&catalog, dir, ways, dest, &writing)
    }

    /// Reads a migration in `dest` against its manifest and the experts of `tensors`.
    fn verify<T: Listed>(
        tensors: &Tensors<'_, T, impl Form<Quant = Q>>,
        options: &OptionsOf<Self>,
        settings: &MigrateSettings,
        dest: &Path,
    ) -> Result<Manifest> {
        let (opened, catalog) = cataloged::<Self, Q, T>(tensors, options)?;
        let dir = opened.experts.folder()?;
        settings.verify(dest, &catalog, dir, &opened.experts.ways)
    }
}

/// Tensors of model `M`, opened, and the catalog of every expert they hold.
pub type Cataloged<'a, M, T, Q> = (
    Opened<'a, T, Q>,
    Arc<ExpertCatalog<<M as Migrate<Q>>::Experts>>,
);

/// `tensors` of model `M`, opened, and the catalog of every expert they hold, run as `options` say: fails if they lack any of a layer's.
pub fn cataloged<'a, M: Migrate<Q>, Q: FromFiles, T: Listed>(
    tensors: &Tensors<'a, T, impl Form<Quant = Q>>,
    options: &OptionsOf<M>,
) -> Result<Cataloged<'a, M, T, Q>> {
    let (opened, catalog) = cataloged_in_part::<M, Q, T>(tensors, options)?;
    catalog.whole()?;
    Ok((opened, catalog))
}

/// The same of tensors that may lack some, as a rank's folder that has only those it runs.
pub fn cataloged_in_part<'a, M: Migrate<Q>, Q: FromFiles, T: Listed>(
    tensors: &Tensors<'a, T, impl Form<Quant = Q>>,
    options: &OptionsOf<M>,
) -> Result<Cataloged<'a, M, T, Q>> {
    tensors.read_by::<M>()?;
    let (config, whole) = tensors.config::<M>().map_err(Error::request)?;
    let reading = M::migrating(&config, options);
    // Run as the migration reads it, not validated: every expert it takes is found, also those the model doesn't run.
    let running = M::Family::running(config.clone(), &reading);
    let opened = Opened::of::<M>(tensors, (&running, &whole), &reading, true)?;
    let catalog = M::every_expert(&opened, config, options)?;
    Ok((opened, Arc::new(catalog)))
}

/// A model, its config, and its first state.
pub struct Loaded<B: Backend, M: Drive<B>> {
    /// The model.
    pub model: M,
    /// Its config.
    pub config: M::Config,
    /// Its first state.
    pub state: M::State,
}

impl<B: Backend, M: Drive<B>> Loaded<B, M> {
    /// `model`, of `config`, whose conversations begin in `state`.
    pub const fn new(model: M, config: M::Config, state: M::State) -> Self {
        Self {
            model,
            config,
            state,
        }
    }
}

impl<B, M, E> Loaded<B, Decoder<M, B, E>>
where
    B: Backend,
    M: decoder::Model<Config: Clone>,
    E: ExpertPart<B, M::Quant>,
    Decoder<M, B, E>: Drive<B, Config = M::Config, State = States<B, KeptOf<M, B>>>,
    M::TokenMixer: TokenMixer<B, M::Quant>,
    M::Feed: Feed<B, M::Quant>,
    M::Tokens: TokenPart<B, M::Quant>,
    M::Ends: Ends<B, M::Quant>,
    M::Join: DraftJoin<B, M::Quant>,
{
    /// `decoder`, of the config it holds, whose conversations begin in its empty states.
    pub fn of_decoder(decoder: Decoder<M, B, E>) -> Result<Self> {
        let (config, state) = (decoder.config().clone(), decoder.state()?);
        Ok(Self::new(decoder, config, state))
    }
}

/// Tables read from disk, as a model opened them.
#[derive(Clone, Default)]
pub struct Tables(Arc<Mutex<Vec<DiskRows>>>);

impl Tables {
    /// Keeps `rows`, which a model opened.
    pub fn keep(&self, rows: DiskRows) {
        (self.0.lock().unwrap_or_else(PoisonError::into_inner)).push(rows);
    }

    /// What they have done so far, together.
    pub fn reads(&self) -> RowReads {
        let tables = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        tables
            .iter()
            .map(DiskRows::reads)
            .fold(RowReads::default(), |all, one| RowReads {
                gathers: all.gathers + one.gathers,
                hits: all.hits + one.hits,
                misses: all.misses + one.misses,
                bytes: all.bytes + one.bytes,
                waited: all.waited + one.waited,
            })
    }
}

/// What opens a model's tables, as the builder's `tables` settings say: their rows read from the files of its folder, each table kept
/// for the run's report ([`Tables`]); or none, read into memory.
#[derive(Clone)]
pub struct DiskTables {
    /// The folder, and how rows are read of it, if they are.
    reading: Option<(PathBuf, Reading)>,
    opened: Tables,
}

impl DiskTables {
    /// None: tables read into memory.
    pub fn in_memory() -> Self {
        Self {
            reading: None,
            opened: Tables::default(),
        }
    }

    /// Rows read from the files in `dir` as `reading` says.
    pub fn reading(dir: &Path, reading: Reading) -> Self {
        Self {
            reading: Some((dir.to_path_buf(), reading)),
            opened: Tables::default(),
        }
    }

    /// Whether it reads rows from disk.
    pub const fn on_disk(&self) -> bool {
        self.reading.is_some()
    }

    /// What the tables it opened have read.
    pub const fn tables(&self) -> &Tables {
        &self.opened
    }
}

impl OpenTables for DiskTables {
    type Rows = DiskRows;

    fn open(&self, names: &[String]) -> Result<Option<DiskRows>> {
        let Some((dir, reading)) = &self.reading else {
            return Ok(None);
        };
        let rows = DiskRows::open(dir, names, *reading)?;
        self.opened.keep(rows.clone());
        Ok(Some(rows))
    }
}

/// What a model loads with beside its tensors: what opens its tables, and the devices of its host. The devices that its pieces name are
/// opened as it is [asked](VisitDevices) for them, each once, with the settings that they have of their own, at `devices.{name}`, over the
/// host's.
pub struct Loading<'a> {
    /// What opens its tables.
    pub tables: &'a DiskTables,
    /// The devices that are open, the model's own among them.
    pub devices: &'a mut Devices,
    /// Where the others' settings are read.
    pub settings: &'a mut Settings,
}

impl VisitDevices for Loading<'_> {
    fn device<D: Opens>(&mut self, device: &DeviceRef<D>) -> Result<()> {
        let id = device.id();
        if self.devices.is_open(id) {
            return self.devices.get(device).map(drop);
        }
        let own = sections::of_device::<D::Backend>(self.settings, id, false);
        let own = own.map_err(Error::request)?;
        self.devices.open(device, &own).map(drop)
    }
}

/// What a model with experts `X` runs over: their catalog, and the store `S` of them.
pub type ExpertParts<X, S> = (Arc<ExpertCatalog<X>>, Arc<S>);

/// How a dense model, its matrices stored in format `Q`, loads on backend `B`: from its tensors alone.
pub trait LoadDense<B: Backend, Q: FromFiles>: Model {
    /// The model, on `B`. The config it runs with is its own: a composed model's is its resolved spec, not the config its folder's
    /// `config.json` is read as.
    type Model: Drive<B>;

    /// Loads it from `tensors` on `backend`, of `config`, the config that runs ([`Family::running`]), as `options` say, its tables and the
    /// devices that its pieces name opened by `with`.
    fn load<T: TensorSource>(
        backend: Arc<B>,
        tensors: &Opened<'_, T, Q>,
        config: ConfigOf<Self>,
        options: &OptionsOf<Self>,
        with: &mut Loading<'_>,
    ) -> Result<Loaded<B, Self::Model>>;
}

/// What a model with routed experts, its matrices stored in format `Q`, is on every rank, on no backend: its tensors read once, the
/// catalog of its experts, and what its experts run with. A rank that serves experts asks for this alone. A family's model prepares it
/// of its folder ([`FromFolder`]); a model composed in code, of its spec.
#[diagnostic::on_unimplemented(
    message = "`{Self}` has no routed experts stored as `{Q}`",
    note = "a family's model with routed experts implements `rheon::family::ExpertSource` and `FromFolder`, and `LoadRouted` to run on a backend; one that is its spec implements `Specced`"
)]
pub trait ExpertSource<Q: FromFiles>: 'static {
    /// Its routed experts.
    type Experts: Experts<Quant = Q>;
    /// Its tensors read once.
    type Prepared<'a, T: TensorSource + 'a>;

    /// The tensors it was prepared of.
    fn opened<'p, 'a, T: TensorSource + 'a>(
        prepared: &'p Self::Prepared<'a, T>,
    ) -> &'p Opened<'a, T, Q>;

    /// The catalog of the experts that `source` holds or describes, with gaps for the others
    /// ([`ExpertCatalog::add_held`]).
    fn catalog<'a, T: TensorSource + 'a>(
        prepared: &Self::Prepared<'a, T>,
        source: &impl TensorSource,
    ) -> Result<ExpertCatalog<Self::Experts>>;

    /// Whether the model runs the expert `key`.
    fn runs<'a, T: TensorSource + 'a>(prepared: &Self::Prepared<'a, T>, key: ExpertKey) -> bool;

    /// The weights its experts may run with, a record's for each layer.
    fn arithmetic<'p, 'a: 'p, T: TensorSource + 'a>(
        prepared: &'p Self::Prepared<'a, T>,
    ) -> &'p impl ExpertArithmetic<Self::Experts>;

    /// Experts each token picks.
    fn top<'a, T: TensorSource + 'a>(prepared: &Self::Prepared<'a, T>) -> usize;
}

/// A family's model with routed experts, prepared of its folder: of its tensors, and of its config as it runs and its `config.json`. What
/// ranks share beside the model they run is its own.
#[diagnostic::on_unimplemented(
    message = "`{Self}` isn't a family's model with routed experts stored as `{Q}`",
    note = "a family's model with routed experts implements `rheon::family::FromFolder` beside `ExpertSource`, or `Specced`"
)]
pub trait FromFolder<Q: FromFiles>: Model + ExpertSource<Q> {
    /// Reads `tensors` once, of `config`: the config that runs ([`Family::running`]), and the folder's `config.json` (null without one).
    fn prepare<'a, T: TensorSource + 'a>(
        tensors: Opened<'a, T, Q>,
        config: (ConfigOf<Self>, &Value),
        options: &OptionsOf<Self>,
    ) -> Result<Self::Prepared<'a, T>>;

    /// Reads `tensors` once, as [`prepare`](Self::prepare) does, on a rank that serves its experts to the rank that routes, which needs
    /// of the model only what runs them and what ranks share. By default as `prepare` does.
    fn prepare_serving<'a, T: TensorSource + 'a>(
        tensors: Opened<'a, T, Q>,
        config: (ConfigOf<Self>, &Value),
        options: &OptionsOf<Self>,
    ) -> Result<Self::Prepared<'a, T>> {
        Self::prepare(tensors, config, options)
    }

    /// The values that ranks must share beside the model they run ([`Told`]) and how their experts are quantized.
    fn shared<'a, T: TensorSource + 'a>(prepared: &Self::Prepared<'a, T>) -> Value;
}

/// What the rank that routes tells each rank that serves of a family's model with routed experts, stored in format `Q`, and how one that
/// serves holds it to its own: asked only where ranks are built. By default its folder's `config.json`, which must read as the config
/// the rank that routes selected, and is compared with the config each rank that serves selected, before options. A model that is its
/// spec has it of the spec it serves ([`Specced::served`]), where each of its choices is compared:
///
/// ```compile_fail,E0277
/// # use rheon::{Dense, Result, experts_store::Home, family::{self, Specced, Told}, mixers::Attention, tokens::Tokens};
/// # use rheon::decoder::{Gated, NoDraft, NoTokens, Table, spec::{Composed, Desc, Describe, RoutedExperts, Spec}};
/// # use rheon::layers::{moe::{Best, OfScores, Parted, Softmax, Swiglu}, residual::Plain};
/// # use rheon::testing::{Config, MadeUpFamily, Options};
/// /// Attention, described as it is, but not compared.
/// struct Uncompared;
///
/// impl Describe for Uncompared {
///     type Description = Desc<Attention>;
/// }
///
/// type Experts = RoutedExperts<Swiglu, Parted<Softmax, Best, OfScores>>;
/// type Unranked = Composed<Uncompared, Gated, Plain, Table, NoTokens, NoDraft, Experts>;
///
/// struct Mine;
///
/// impl family::Model for Mine {
///     type Family = MadeUpFamily;
///     type Kind = family::Routed;
///     # fn tagged(_: &serde_json::Value) -> bool { true }
/// }
///
/// impl Specced for Mine {
///     type Choices = Unranked;
///     # fn spec(_: &Config, _: &Options, _: Home, _: Option<&Tokens>) -> Result<Spec<Unranked>> {
///     #     unimplemented!()
///     # }
/// }
///
/// fn over_ranks<M: Told<Dense>>() {}
///
/// over_ranks::<Mine>();
/// ```
#[diagnostic::on_unimplemented(
    message = "ranks of `{Self}` can't tell each other which model they run",
    note = "a family's model with routed experts implements `rheon::family::Told`, its methods' defaults comparing its `config.json`; one that is its spec has it where its choices are compared (`ComparedChoices`)"
)]
pub trait Told<Q: FromFiles>: FromFolder<Q> {
    /// What the rank that routes tells of the model it prepared as `prepared`, of the config `chosen`, as `options` say. By default its
    /// folder's `config.json`: of a config given in code, only where it reads as it.
    fn told<'a, T: TensorSource + 'a>(
        prepared: &Self::Prepared<'a, T>,
        (chosen, options): (&Chosen<ConfigOf<Self>>, &OptionsOf<Self>),
    ) -> Result<Value> {
        let _ = (prepared, options);
        let Chosen {
            selected,
            document,
            file,
            ..
        } = chosen;
        if !*file {
            if document.is_null() {
                return Err(Error::request(AgreementError::Missing));
            }
            if &shared_config::<Self::Family>(document)? != selected {
                return Err(Error::request(AgreementError::Different));
            }
        }
        Ok(document.clone())
    }

    /// Fails unless `theirs`, what the rank that routes told, is the model this rank prepared as `prepared`, of the config `chosen`,
    /// naming what differs. By default `theirs` must read as the config this rank selected.
    fn agrees<'a, T: TensorSource + 'a>(
        prepared: &Self::Prepared<'a, T>,
        chosen: &Chosen<ConfigOf<Self>>,
        theirs: &Value,
    ) -> Result<()> {
        let _ = prepared;
        parts::agrees(&shared_config::<Self::Family>(theirs)?, &chosen.selected)
    }
}

/// How a model with routed experts, its matrices stored in format `Q`, loads on backend `B`: the model over any store of its experts,
/// on the rank that routes or one alone. The config it runs with is its own, as a dense model's is ([`LoadDense::Model`]).
pub trait LoadRouted<B: Backend, Q: FromFiles>: ExpertSource<Q> {
    /// The model, on `B`, over the store `S` of its experts.
    type Model<S: ExpertStore<B> + 'static>: Drive<B, Experts = Self::Experts>;

    /// Has `visit` ask of each device that its pieces run on beside `B`'s, before its experts' store is made. By default there is none.
    fn devices<'a, T: TensorSource + 'a>(
        prepared: &Self::Prepared<'a, T>,
        visit: &mut impl VisitDevices,
    ) -> Result<()> {
        let _ = (prepared, visit);
        Ok(())
    }

    /// Its model over `parts`, a catalog and the store of its experts, its tables opened by `with`, which has opened its
    /// [devices](Self::devices).
    fn load<'a, T: TensorSource + 'a, S: ExpertStore<B> + 'static>(
        backend: Arc<B>,
        prepared: &Self::Prepared<'a, T>,
        parts: ExpertParts<Self::Experts, S>,
        with: &mut Loading<'_>,
    ) -> Result<Loaded<B, Self::Model<S>>>;
}

/// A family's model that is its spec: the builder's loading contract is the spec's, its tensors those of its folder. A dense one's
/// ([`LoadDense`]) is its spec's as a model composed in code loads it ([`DenseSpec`]); one with routed experts' ([`FromFolder`],
/// [`ExpertSource`], [`Routers`], [`LoadRouted`]) is its spec's of [`FromSpec`].
///
/// A dense model's spec routes to no experts, whatever the backend runs:
///
/// ```compile_fail,E0271
/// # use rheon::{Dense, ReadBack, Result, experts_store::Home, family::{self, Specced}, mixers::Attention};
/// # use rheon::decoder::{Gated, NoDraft, NoTokens, Table, spec::{Composed, RoutedExperts, Spec}};
/// # use rheon::layers::{attn::{Attend, Rotate, sources::All}, base::{Add, BiasedLinear, CopyRows, Embedding}};
/// # use rheon::layers::{ffn::FeedForward, moe::{Best, MoeCombine, OfScores, Parted, Softmax, Swiglu}};
/// # use rheon::layers::residual::{Plain, Residual};
/// # use rheon::testing::{self, Config, MadeUpFamily, Options};
/// # type Experts = RoutedExperts<Swiglu, Parted<Softmax, Best, OfScores>>;
/// type Routing = Composed<Attention, Gated, Plain, Table, NoTokens, NoDraft, Experts>;
///
/// struct Wrong;
///
/// impl family::Model for Wrong {
///     type Family = MadeUpFamily;
///     type Kind = family::Dense;
///     # fn tagged(_: &serde_json::Value) -> bool { true }
/// }
///
/// impl Specced for Wrong {
///     type Choices = Routing;
///     # fn spec(_: &Config, _: &Options, _: Home, _: Option<&rheon::tokens::Tokens>) -> Result<Spec<Routing>> {
///     #     unimplemented!()
///     # }
/// }
///
/// # fn on<B>()
/// # where
/// #     B: Attend<All> + Rotate + BiasedLinear<Dense> + CopyRows + Embedding<Dense> + FeedForward<Dense>,
/// #     B: Residual<Plain> + MoeCombine + Add + ReadBack,
/// # {
/// testing::loads_dense::<B, Wrong, Dense>();
/// # }
/// ```
#[diagnostic::on_unimplemented(
    message = "`{Self}` isn't a model that is its spec",
    note = "a family's model that is its spec implements `rheon::family::Specced`: its choices, and its spec of its config"
)]
pub trait Specced: Model {
    /// Its choices.
    type Choices: Choices;

    /// Whether its spec reads its folder's tokenizer (`tokenizer.json`), which the folder must then have. By default not.
    const TOKENIZER: bool = false;

    /// Its spec of `config`, the config that runs ([`Family::running`]), as `options` say, its tensors named where `home` says, handed
    /// its folder's tokenizer where it reads one ([`TOKENIZER`](Self::TOKENIZER)), whether or not the engine takes text. Its experts'
    /// records are read by the names it gives them, whatever its family names ([`Family::experts`]), which tell only how a folder keeps
    /// them.
    fn spec(
        config: &ConfigOf<Self>,
        options: &OptionsOf<Self>,
        home: Home,
        tokenizer: Option<&Tokens>,
    ) -> Result<Spec<Self::Choices>>;

    /// The spec that a rank serving its experts prepares, which reads no tokenizer: its experts, their routers and its rows' type, as
    /// [`spec`](Self::spec) has them. Ranks compare it, so it keeps the experts' keys and settings, the routers' order and the whole
    /// spec's arithmetic; what it leaves out isn't compared. By default its spec, handed no tokenizer.
    fn served(
        config: &ConfigOf<Self>,
        options: &OptionsOf<Self>,
        home: Home,
    ) -> Result<Spec<Self::Choices>> {
        Self::spec(config, options, home, None)
    }

    /// What of `options`, and of its folder's `config.json`, `document`, ranks must share beside the spec they serve, by name: each that
    /// changes what the spec computes. By default none.
    fn shared(options: &OptionsOf<Self>, document: &Value) -> Result<Map<String, Value>> {
        let _ = (options, document);
        Ok(Map::new())
    }
}

/// A family's model that is its spec, prepared of its folder: what its spec prepared, `P`, and what ranks share beside the spec they
/// serve.
pub struct SpeccedSource<P> {
    spec: P,
    shared: Value,
}

impl<P> SpeccedSource<P> {
    /// What its spec prepared.
    pub const fn spec(&self) -> &P {
        &self.spec
    }
}

/// What a family's model `M` that is its spec prepares of tensors `T`, its matrices stored in format `Q`.
type SpecPrepared<'a, M, T, Q> =
    <Spec<<M as Specced>::Choices> as ExpertSource<Q>>::Prepared<'a, T>;

/// Its spec of its config, of the tensors of its folder, its experts' names its spec's; on a rank that serves, the spec it serves by
/// ([`Specced::served`]). Ranks share its rows' type and what it says of its options and its folder's `config.json` (under `settings`)
/// beside the spec they serve.
impl<Q: FromFiles, M: Specced> FromFolder<Q> for M
where
    Spec<M::Choices>: FromSpec<Q>,
{
    fn prepare<'a, T: TensorSource + 'a>(
        tensors: Opened<'a, T, Q>,
        (config, document): (ConfigOf<Self>, &Value),
        options: &OptionsOf<Self>,
    ) -> Result<Self::Prepared<'a, T>> {
        let tokenizer = tokenizer::<M, _, _>(&tensors)?;
        let spec = M::spec(&config, options, tensors.home, tokenizer.as_ref())?;
        prepared::<M, _, _>(spec, tensors, options, document)
    }

    fn prepare_serving<'a, T: TensorSource + 'a>(
        tensors: Opened<'a, T, Q>,
        (config, document): (ConfigOf<Self>, &Value),
        options: &OptionsOf<Self>,
    ) -> Result<Self::Prepared<'a, T>> {
        let spec = M::served(&config, options, tensors.home)?;
        prepared::<M, _, _>(spec, tensors, options, document)
    }

    fn shared<'a, T: TensorSource + 'a>(prepared: &Self::Prepared<'a, T>) -> Value {
        prepared.shared.clone()
    }
}

/// `spec`, `M`'s, prepared of `tensors`, and what ranks share beside the spec they serve: its rows' type, and what `M` says of `options`
/// and its folder's `config.json`, `document`.
fn prepared<'a, M: Specced, Q: FromFiles, T: TensorSource + 'a>(
    spec: Spec<M::Choices>,
    tensors: Opened<'a, T, Q>,
    options: &OptionsOf<M>,
    document: &Value,
) -> Result<SpeccedSource<SpecPrepared<'a, M, T, Q>>>
where
    Spec<M::Choices>: FromSpec<Q>,
{
    let settings = Value::Object(M::shared(options, document)?);
    let spec = spec.prepare(tensors)?;
    let rows = <Spec<M::Choices> as FromSpec<Q>>::resolved(&spec).rows();
    // The model's settings under a name of their own, which none of theirs can take the place of.
    let shared = serde_json::json!({"activations": format!("{rows:?}"), "settings": settings});
    Ok(SpeccedSource { spec, shared })
}

/// The tokenizer of the folder of `tensors`, where `M`'s spec reads one ([`Specced::TOKENIZER`]). Fails for tensors without a folder,
/// and for a folder without one.
fn tokenizer<M: Specced, T, Q>(tensors: &Opened<'_, T, Q>) -> Result<Option<Tokens>> {
    if !M::TOKENIZER {
        return Ok(None);
    }
    let file = tensors.folder()?.join("tokenizer.json");
    let tokenizer = Tokens::from_tokenizer_json(&file).map_err(|source| {
        Error::request(ModelError::Tokenizer {
            model: M::Family::NAME,
            path: file,
            source,
        })
    })?;
    Ok(Some(tokenizer))
}

/// Its spec's.
impl<Q: FromFiles, M: Specced> ExpertSource<Q> for M
where
    Spec<M::Choices>: FromSpec<Q>,
{
    type Experts = <Spec<M::Choices> as ExpertSource<Q>>::Experts;
    type Prepared<'a, T: TensorSource + 'a> = SpeccedSource<SpecPrepared<'a, M, T, Q>>;

    fn opened<'p, 'a, T: TensorSource + 'a>(
        prepared: &'p Self::Prepared<'a, T>,
    ) -> &'p Opened<'a, T, Q> {
        <Spec<M::Choices> as ExpertSource<Q>>::opened(&prepared.spec)
    }

    fn catalog<'a, T: TensorSource + 'a>(
        prepared: &Self::Prepared<'a, T>,
        source: &impl TensorSource,
    ) -> Result<ExpertCatalog<Self::Experts>> {
        <Spec<M::Choices> as ExpertSource<Q>>::catalog(&prepared.spec, source)
    }

    fn runs<'a, T: TensorSource + 'a>(prepared: &Self::Prepared<'a, T>, key: ExpertKey) -> bool {
        <Spec<M::Choices> as ExpertSource<Q>>::runs(&prepared.spec, key)
    }

    fn arithmetic<'p, 'a: 'p, T: TensorSource + 'a>(
        prepared: &'p Self::Prepared<'a, T>,
    ) -> &'p impl ExpertArithmetic<Self::Experts> {
        <Spec<M::Choices> as ExpertSource<Q>>::arithmetic(&prepared.spec)
    }

    fn top<'a, T: TensorSource + 'a>(prepared: &Self::Prepared<'a, T>) -> usize {
        <Spec<M::Choices> as ExpertSource<Q>>::top(&prepared.spec)
    }
}

/// Its spec's.
impl<Q: FromFiles, M: Specced> Routers<Q> for M
where
    Spec<M::Choices>: FromSpec<Q> + Routers<Q>,
{
    type Score = <Spec<M::Choices> as Routers<Q>>::Score;
    type Pick = <Spec<M::Choices> as Routers<Q>>::Pick;

    fn routers<'a, T: TensorSource + 'a>(
        prepared: &Self::Prepared<'a, T>,
    ) -> Result<BTreeMap<u16, Gate<Self::Score, Self::Pick>>> {
        <Spec<M::Choices> as Routers<Q>>::routers(&prepared.spec)
    }

    fn order<'a, T: TensorSource + 'a>(prepared: &Self::Prepared<'a, T>) -> Order {
        <Spec<M::Choices> as Routers<Q>>::order(&prepared.spec)
    }
}

/// The spec a rank that serves runs ([`Specced::served`]), as compared ([`ComparedChoices`]): the rank that routes tells that of the
/// config it runs, its rows' type its own, whether its config was read, given or overridden; one that serves holds it to the spec it
/// prepared, naming the first place they differ.
impl<Q: FromFiles, M: Specced<Choices: ComparedChoices>> Told<Q> for M
where
    Spec<M::Choices>: FromSpec<Q, Choices = M::Choices>,
{
    fn told<'a, T: TensorSource + 'a>(
        prepared: &Self::Prepared<'a, T>,
        (chosen, options): (&Chosen<ConfigOf<Self>>, &OptionsOf<Self>),
    ) -> Result<Value> {
        let own = <Spec<M::Choices> as FromSpec<Q>>::resolved(&prepared.spec);
        let mut served = M::served(&chosen.running, options, M::opened(prepared).home)?;
        if let Some(rows) = own.rows() {
            served = served.rows(rows);
        }
        Ok(M::Choices::compared(&served.resolve()?))
    }

    fn agrees<'a, T: TensorSource + 'a>(
        prepared: &Self::Prepared<'a, T>,
        _: &Chosen<ConfigOf<Self>>,
        theirs: &Value,
    ) -> Result<()> {
        let own = <Spec<M::Choices> as FromSpec<Q>>::resolved(&prepared.spec);
        spec::agree(&M::Choices::compared(own), theirs)
    }
}

/// Its spec of its config, which it runs with, as a dense model composed in code does.
impl<B: Backend, Q: FromFiles, M: Specced> LoadDense<B, Q> for M
where
    Spec<M::Choices>: DenseSpec<B, Q, Choices = M::Choices>,
{
    type Model = DenseSpecModel<B, M::Choices, Q>;

    fn load<T: TensorSource>(
        backend: Arc<B>,
        tensors: &Opened<'_, T, Q>,
        config: ConfigOf<Self>,
        options: &OptionsOf<Self>,
        with: &mut Loading<'_>,
    ) -> Result<Loaded<B, Self::Model>> {
        let tokenizer = tokenizer::<M, _, _>(tensors)?;
        let resolved = M::spec(&config, options, tensors.home, tokenizer.as_ref())?.resolve()?;
        let (format, source) = (&tensors.format, &tensors.tensors);
        <Spec<M::Choices> as DenseSpec<B, Q>>::load(resolved, backend, format, source, with)
    }
}

/// Its spec's.
impl<B: Backend, Q: FromFiles, M: Specced> LoadRouted<B, Q> for M
where
    Spec<M::Choices>: FromSpec<Q> + LoadRouted<B, Q>,
{
    type Model<S: ExpertStore<B> + 'static> = <Spec<M::Choices> as LoadRouted<B, Q>>::Model<S>;

    fn devices<'a, T: TensorSource + 'a>(
        prepared: &Self::Prepared<'a, T>,
        visit: &mut impl VisitDevices,
    ) -> Result<()> {
        <Spec<M::Choices> as LoadRouted<B, Q>>::devices(&prepared.spec, visit)
    }

    fn load<'a, T: TensorSource + 'a, S: ExpertStore<B> + 'static>(
        backend: Arc<B>,
        prepared: &Self::Prepared<'a, T>,
        parts: ExpertParts<Self::Experts, S>,
        with: &mut Loading<'_>,
    ) -> Result<Loaded<B, Self::Model<S>>> {
        <Spec<M::Choices> as LoadRouted<B, Q>>::load(backend, &prepared.spec, parts, with)
    }
}

/// The gates of `routers`, each a layer's matrix of a row of `f32`s per one of its `experts` and what its picks depend on, or why it
/// couldn't be read, by layer, as a guesser takes them: ranking by logits of type `logits`.
pub fn gates<S: Score, P: Pick>(
    routers: impl IntoIterator<Item = Result<(u16, Vec<f32>, P::Weights)>>,
    experts: usize,
    logits: DType,
) -> Result<BTreeMap<u16, Gate<S, P>>> {
    (routers.into_iter())
        .map(|router| {
            let (layer, weight, pick) = router?;
            Ok((layer, Gate::new(weight, experts, logits, pick)?))
        })
        .collect()
}
