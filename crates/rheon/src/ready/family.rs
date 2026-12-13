//! A family: what turns a model's folder into a model. [`Family`] is what every family is, apart from any backend; [`LoadDense`] and
//! [`LoadRouted`] are how it loads on one, for a dense model and for a model with routed experts.

use std::{
    collections::BTreeMap,
    path::Path,
    sync::{Arc, Mutex, PoisonError},
};

use rheon_core::{
    Backend, Described, Drive, Error, ExpertArithmetic, ExpertCatalog, ExpertKey, Experts,
    LayerNames, Result, TensorSource,
};
use rheon_experts::Stacks;
use rheon_experts_ssd::{
    DiskRows, RowReads,
    contiguous::{Manifest, Progress},
};
use rheon_layers::moe::{Pick, Score};
use rheon_predict::Gate;
use rheon_settings::{Layers, Read};
use rheon_transport::Requests;
use serde::{Deserialize as _, Serialize, de::DeserializeOwned};
use serde_json::Value;

pub use super::builder::{Dense, Routed};
use super::{
    parts::Store,
    sections::{
        EngineSettings, GuessSettings, HostSettings, LinkSettings, LoadSettings, PlacementSettings,
        StoreSettings,
    },
};
use crate::migrate;

/// A model's folder, whose tensors the caller has opened: mapping them is a promise that they don't change, which only the caller
/// can make.
pub struct Folder<'a, T> {
    /// The folder, with `config.json` and the checkpoint's files.
    pub dir: &'a Path,
    /// Its tensors, as stored. A routing rank's may lack the experts that another rank runs: that rank describes them.
    pub tensors: &'a T,
    /// A folder of the routed experts, read in place of the checkpoint's, and its tensors, for a family that reads one.
    pub experts: Option<(&'a Path, &'a T)>,
}

impl<'a, T> Folder<'a, T> {
    /// The folder `dir`, with tensors `tensors`, its experts among them.
    pub const fn new(dir: &'a Path, tensors: &'a T) -> Self {
        Self {
            dir,
            tensors,
            experts: None,
        }
    }

    /// Fails for a folder of experts given to family `F`, if it reads none.
    pub fn read_by<F: Family>(&self) -> Result<()> {
        if self.experts.is_some() && !F::OWN_EXPERTS {
            return Err(Error::InvalidConfig(format!(
                "{} reads no folder of experts of their own",
                F::NAME
            )));
        }
        Ok(())
    }
}

/// What every family is, apart from any backend.
pub trait Family {
    /// Its name, for reports.
    const NAME: &'static str;
    /// The whole typed root of its settings.
    type Settings: DeserializeOwned + Serialize + Clone;
    /// Its preset, in TOML: a host's file and the caller's changes go after it.
    const PRESET: &'static str;
    /// Its config, as its architecture's crate parses it.
    type Config: Clone + DeserializeOwned;
    /// Whether it reads routed experts from a folder of their own ([`Folder::experts`]).
    const OWN_EXPERTS: bool = false;
    /// Whether it is dense ([`Dense`]) or routes to experts ([`Routed`]), which says how it builds.
    type Kind;

    /// Whether `config.json`, `document`, carries its tags: its outer and inner `model_type`.
    fn tagged(document: &Value) -> bool;

    /// `config.json`, `document`, read by its architecture's crate.
    fn config(document: &Value) -> Result<Self::Config> {
        Self::Config::deserialize(document)
            .map_err(|error| Error::InvalidConfig(format!("{}'s config: {error}", Self::NAME)))
    }

    /// Whether it loads a model of `config`: of a family's adapters, the one that does.
    fn fits(config: &Self::Config) -> bool {
        let _ = config;
        true
    }

    /// The settings' layers, beginning with the preset.
    fn layers() -> Layers {
        Layers::new().toml(Self::PRESET)
    }

    /// Reads `layers`, refusing settings that are gone, naming what replaced them.
    fn settings(layers: Layers) -> Result<Read<Self::Settings>> {
        let read = layers
            .read()
            .map_err(|e| Error::InvalidConfig(e.to_string()))?;
        migrate::check_replaced(&read.unread)?;
        Ok(read)
    }

    /// How its engine reads and picks.
    fn engine(settings: &Self::Settings) -> &EngineSettings;

    /// The host.
    fn host(settings: &Self::Settings) -> &HostSettings;
}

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

/// A family that migrates its routed experts to contiguous copies, as its `migrate` settings say, and verifies them.
pub trait Migrate: Family {
    /// Migrates the experts of `folder`, which must describe every expert, to `dest`, telling `progress` how it goes.
    fn migrate<T: TensorSource>(
        folder: &Folder<'_, T>,
        settings: &Self::Settings,
        dest: &Path,
        progress: Option<fn(Progress)>,
    ) -> Result<Manifest>;

    /// Reads a migration in `dest` against its manifest and `folder`'s experts.
    fn verify<T: TensorSource>(
        folder: &Folder<'_, T>,
        settings: &Self::Settings,
        dest: &Path,
    ) -> Result<Manifest>;
}

/// A model, its config, and its first state; and the n-gram tables it reads from disk, if it does.
pub struct Loaded<B: Backend, M: Drive<B>> {
    /// The model.
    pub model: M,
    /// Its config.
    pub config: M::Config,
    /// Its first state.
    pub state: M::State,
    /// What its tables read from disk have done.
    pub tables: Tables,
}

impl<B: Backend, M: Drive<B>> Loaded<B, M> {
    /// `model`, of `config`, whose conversations begin in `state`.
    pub fn new(model: M, config: M::Config, state: M::State) -> Self {
        Self {
            model,
            config,
            state,
            tables: Tables::default(),
        }
    }
}

/// N-gram tables read from disk, as a model opened them.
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

/// What a model with experts runs over: their catalog, and the builder's store of them.
pub type ExpertParts<B, X> = (Arc<ExpertCatalog<X>>, Arc<Store<B, X>>);

/// A dense family: its model from the folder alone.
pub trait LoadDense<B: Backend>: Family {
    /// The model.
    type Model: Drive<B, Config = Self::Config>;

    /// Loads it from `folder` on `backend`, as `settings` say.
    fn load<T: TensorSource>(
        backend: Arc<B>,
        folder: &Folder<'_, T>,
        settings: &Self::Settings,
    ) -> Result<Loaded<B, Self::Model>>;
}

/// A family with routed experts: what it takes to make their catalog and store, then its model over them.
pub trait LoadRouted<B: Backend>: Family {
    /// Its routed experts.
    type Experts: Experts;
    /// Its model, over the builder's store of them.
    type Model: Drive<B, Config = Self::Config, Experts = Self::Experts>;
    /// The folder read once.
    type Prepared<'a, T: TensorSource + 'a>;
    /// How its routers score, for a guesser.
    type Score: Score;
    /// How they pick.
    type Pick: Pick;
    /// The values of [`LoadRouted::shared`] that a rank which can't tell sends as `null`, agreeing with either.
    const WAIVED: &'static [&'static str] = &[];

    /// The store of experts.
    fn store(settings: &Self::Settings) -> &StoreSettings;
    /// What is loaded before a host starts; none for a family that has no such section.
    fn load_settings(settings: &Self::Settings) -> LoadSettings;
    /// Guessed experts.
    fn guesses(settings: &Self::Settings) -> &GuessSettings;
    /// The link between the hosts.
    fn link(settings: &Self::Settings) -> &LinkSettings;
    /// Who runs which expert.
    fn placement(settings: &Self::Settings) -> &PlacementSettings;

    /// Reads `folder` once: its config as read and as `settings` change it, its weights' format, where its experts are read from.
    fn prepare<'a, T: TensorSource + 'a>(
        folder: &Folder<'a, T>,
        settings: &Self::Settings,
    ) -> Result<Self::Prepared<'a, T>>;

    /// `config.json` as it is, which two ranks must share.
    fn whole<'p, 'a, T: TensorSource + 'a>(prepared: &'p Self::Prepared<'a, T>) -> &'p Value;

    /// Fails unless `theirs`, another rank's `config.json` as it is, means this rank's config as read.
    fn agrees<'a, T: TensorSource + 'a>(
        prepared: &Self::Prepared<'a, T>,
        theirs: &Value,
    ) -> Result<()>;

    /// The values two ranks must share beside the config.
    fn shared<'a, T: TensorSource + 'a>(prepared: &Self::Prepared<'a, T>) -> Value;

    /// The expert records' names.
    fn expert_names<'a, T: TensorSource + 'a>(
        prepared: &Self::Prepared<'a, T>,
    ) -> Result<Vec<LayerNames>>;

    /// The descriptions of the experts named `names` that this rank's folder lacks, from the rank at the other end of `link`.
    fn described<'a, T: TensorSource + 'a, L: Requests>(
        prepared: &Self::Prepared<'a, T>,
        link: &L,
        names: &[LayerNames],
    ) -> Result<Described>;

    /// The catalog of the experts its folder holds, and those `described`; the weights' format follows what they say.
    fn catalog<'a, T: TensorSource + 'a>(
        prepared: &mut Self::Prepared<'a, T>,
        described: Described,
    ) -> Result<Arc<ExpertCatalog<Self::Experts>>>;

    /// Where the store reads its experts, and the stacks their names resolve through.
    fn experts<'a, T: TensorSource + 'a>(prepared: &Self::Prepared<'a, T>) -> (&'a Path, Stacks);

    /// What a serving rank answers descriptions and requests from.
    fn tensors<'p, 'a, T: TensorSource + 'a>(
        prepared: &'p Self::Prepared<'a, T>,
    ) -> &'p (impl TensorSource + 'a);

    /// Whether the model runs the expert `key`.
    fn runs<'a, T: TensorSource + 'a>(prepared: &Self::Prepared<'a, T>, key: ExpertKey) -> bool;

    /// The weights its experts may run with, a record's for each layer.
    fn arithmetic<'p, 'a, T: TensorSource + 'a>(
        prepared: &'p Self::Prepared<'a, T>,
    ) -> &'p impl ExpertArithmetic<Self::Experts>;

    /// Experts each token picks.
    fn top<'a, T: TensorSource + 'a>(prepared: &Self::Prepared<'a, T>) -> usize;

    /// The routers a guesser reads, each layer's.
    #[expect(
        clippy::type_complexity,
        reason = "the gates, as the guesser takes them"
    )]
    fn routers<'a, T: TensorSource + 'a>(
        prepared: &Self::Prepared<'a, T>,
    ) -> Result<BTreeMap<u16, Gate<Self::Score, Self::Pick>>>;

    /// Its model over `parts`, a catalog and the store of its experts.
    fn load<'a, T: TensorSource + 'a>(
        backend: Arc<B>,
        prepared: &Self::Prepared<'a, T>,
        parts: ExpertParts<B, Self::Experts>,
    ) -> Result<Loaded<B, Self::Model>>;
}
