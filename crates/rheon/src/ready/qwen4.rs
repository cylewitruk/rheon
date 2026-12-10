//! Qwen4 with experts on Metal: its experts as the authors store them, read from the checkpoint's files past the system's cache as
//! routes pick them, its n-gram tables read from disk; alone or split over two hosts on Thunderbolt. The tuning is built in
//! ([`layers`]); each host adds its own paths and room.
//!
//! Both hosts hold the checkpoint's files. The helper runs a share of every layer's experts, spread evenly; the lead runs the rest
//! and everything else.

use std::{
    collections::BTreeMap,
    fs,
    path::Path,
    sync::{Arc, Mutex, PoisonError, atomic::Ordering},
    time::{Duration, Instant},
};

use rheon_arch_qwen4::{Config, FeedKind, Qwen4, load_with_rows, mlx_stacks, names, stacks};
use rheon_backend_metal::{Awake, Backend};
use rheon_core::{
    Backend as _, Completion as _, DType, Described, Error, ExpertCatalog, ExpertKey,
    ExpertStore as _, LayerNames, Layered, Priority, Result, TensorSource, TensorView,
    ir::{Scored, StepShape},
};
use rheon_experts::{Recording, Stacked, Stacks};
use rheon_experts_ssd::{
    DiskRows, Reading, Reads, RowReads,
    contiguous::{self, Manifest, Progress},
};
use rheon_layers_moe::{Best, Lists, OfScores, Packed, Softmax};
use rheon_parallel_expert::{Copied, FromCatalog, Landing, Marks, Placement};
use rheon_predict::{Accuracy, Gate};
use rheon_quant_mlx::{Affine, AffineParams};
use rheon_settings::{Layers, Read};
use rheon_transport::Requests;
use rheon_transport_jaccl::Counts;
use serde::{Deserialize, Serialize};

pub use super::metal::{
    EngineSettings, GuessRows, GuessSettings, HostSettings, Link, LinkSettings, Linking,
    StoreSettings,
};
use super::{
    Routing, Split, give_up,
    metal::{self, Slot, bytes, engine_settings, failed, guessed, in_share},
    routing_on, serving,
};
use crate::migrate;
pub use crate::migrate::MigrateSettings;

/// The tuning, in TOML.
pub const TUNING: &str = include_str!("../../ready/qwen4.toml");

/// How long closing a link may take.
const CLOSING: Duration = Duration::from_secs(10);

/// Where the layer that guesses keeps its experts, as the authors name them.
const GUESSES: &str = "mtp.layers.0.mlp";

/// The model's experts: in `bf16` as the checkpoint stores them, or quantized.
pub type Experts = rheon_arch_qwen4::Experts<Affine>;
/// Its store of experts.
pub type Store = metal::Store<Experts>;
/// Its route: finished on the device, which every layer that lands reads, so that every arm reads the same picks.
pub type Route = Packed<Softmax, Best, OfScores>;
/// The model: layers whose experts all stay run from the route on the device; its n-gram tables' rows read from disk, if asked for.
pub type Model = Qwen4<Backend, Affine, Arc<Store>, Lists<Backend, Experts>, Route, DiskRows>;
/// A guesser of experts, if guesses are asked for.
pub type Guesser = metal::Guesser<Experts>;
/// The engine of one host: one rank, with no links.
pub type Alone = Split<Backend, Model, Link, Store, Guesser, Copied, Slot>;
/// The lead's engine.
pub type Leading = Split<Backend, Model, Link, Store, (), Landing, Slot>;

/// The settings, a section for each part.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Settings {
    /// The model.
    pub model: ModelSettings,
    /// The engine.
    pub engine: EngineSettings,
    /// The store of experts.
    pub store: StoreSettings,
    /// What is loaded before a host starts.
    pub load: LoadSettings,
    /// Guessed experts, on one host. None where its experts stay.
    pub guesses: GuessSettings,
    /// The n-gram tables.
    pub tables: TableSettings,
    /// The link between the hosts.
    pub link: LinkSettings,
    /// Who runs which expert.
    pub placement: PlacementSettings,
    /// The host.
    pub host: HostSettings,
    /// A migration of the model's folder.
    pub migrate: MigrateSettings,
}

/// How the model runs.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ModelSettings {
    /// Whether the layer that guesses the token after each step's last runs.
    pub guessing: Guessing,
    /// Bits of the routed experts, if they're read quantized from a folder of their own ([`Folder::experts`]).
    pub bits: u8,
    /// Their group size, then.
    pub group_size: usize,
}

/// Whether the layer that guesses runs.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(untagged)]
pub enum Guessing {
    /// Always (`true`), refused where the checkpoint has no layer that guesses that rheon runs; or never (`false`).
    Set(bool),
    /// Where the checkpoint has a layer that guesses that rheon runs (`"auto"`).
    Auto(Auto),
}

/// The word `"auto"`.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Auto {
    /// `"auto"`.
    Auto,
}

/// What is loaded before a host starts.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct LoadSettings {
    /// Whether the experts this host runs are loaded first, as many as its store has room for, layer by layer.
    pub preload: bool,
    /// Whether layers whose experts are all loaded run from the route on the device, without landing, where the store has room for
    /// every expert the host runs, so that none of them is dropped; then it holds them for good. Elsewhere they land.
    pub stay: bool,
}

/// The n-gram tables.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct TableSettings {
    /// Whether their rows are read from disk, rather than the tables joined in memory.
    pub on_disk: bool,
    /// KiB read around each row, aligned to its file.
    pub window_kb: usize,
    /// Threads that read.
    pub threads: usize,
    /// MiB of rows kept in memory.
    pub cache_mib: usize,
}

/// Who runs which expert.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct PlacementSettings {
    /// The share, from 0 to 1, of all experts, spread evenly over every layer, that the helper runs.
    pub helper_share: f64,
}

/// The settings' layers, beginning with the tuning: a host's file and the caller's changes go after it.
pub fn layers() -> Layers {
    Layers::new().toml(TUNING)
}

/// Reads `layers`.
pub fn settings(layers: Layers) -> Result<Read<Settings>> {
    let read = layers
        .read()
        .map_err(|e| Error::InvalidConfig(e.to_string()))?;
    migrate::check_replaced(&read.unread)?;
    Ok(read)
}

/// A model's folder, whose tensors the caller has opened: mapping them is a promise that they don't change, which only the caller
/// can make.
pub struct Folder<'a, T> {
    /// The folder, with `config.json` and the checkpoint's files.
    pub dir: &'a Path,
    /// Its tensors, as stored.
    pub tensors: &'a T,
    /// A folder of the routed experts, read in place of the checkpoint's, and its tensors: quantized, as MLX stacks them
    /// (`mlp.switch_mlp.*`) and `qwen4-quantize` writes them, or a copy, such as an escaped one.
    pub experts: Option<(&'a Path, &'a T)>,
}

/// A folder's tensors: its quantized experts, if any, then the checkpoint's.
type Tensors<'a, T> = Layered<Stacked<Option<&'a T>>, Stacked<&'a T>>;

/// What a host runs everything on, and keeps while it runs.
struct Host<'a, T> {
    backend: Arc<Backend>,
    _awake: Option<Awake>,
    config: Config,
    format: Affine,
    tensors: Tensors<'a, T>,
    catalog: Arc<ExpertCatalog<Experts>>,
    store: Arc<Store>,
    /// The n-gram tables read from disk, as the model opened them.
    tables: Mutex<Vec<DiskRows>>,
    /// Last, so that if it isn't saved before, it saves what the rest let go of.
    saved: Option<metal::Saved>,
}

impl<T> Host<'_, T> {
    /// What its tables read from disk have done so far, together.
    fn table_reads(&self) -> RowReads {
        let tables = self.tables.lock().unwrap_or_else(PoisonError::into_inner);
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

impl<T> Host<'_, T> {
    /// Saves the store's recording, if it records.
    fn save(&self) -> Result<()> {
        self.saved.as_ref().map_or(Ok(()), metal::Saved::save)
    }

    /// The store's recording, if it records.
    fn recording(&self) -> Option<Arc<Recording>> {
        self.store.recording().cloned()
    }
}

/// A folder's model settings, read once.
struct Settled {
    /// As `config.json` has them, for comparing with the other host's.
    read: Config,
    /// As `settings` say.
    config: Config,
    /// What both hosts must share, but `read`.
    shared: serde_json::Value,
    /// Whether its routed experts are quantized, if its folder tells.
    quantized: Option<bool>,
    /// `config.json` as it is.
    whole: serde_json::Value,
}

/// The model's settings in `folder`, as `settings` say.
fn settled<T: TensorSource>(folder: &Folder<'_, T>, settings: &Settings) -> Result<Settled> {
    let (read, config, whole) = config(folder.dir, settings)?;
    let activations = (read.dtype).map_or_else(|| rheon_arch_qwen4::stored(folder.tensors), Ok)?;
    let quantized = quantized(folder, &config)?;
    let shared = shared(settings, quantized, activations)?;
    Ok(Settled {
        read,
        config,
        shared,
        quantized,
        whole,
    })
}

/// Whether a model of `read` guesses, as `wanted`: `"auto"` where it has a layer that guesses that rheon runs.
fn guesses(read: &Config, wanted: Guessing) -> bool {
    match wanted {
        Guessing::Set(guessing) => guessing,
        Guessing::Auto(_) => {
            let mut guessing = read.clone();
            guessing.guessing = true;
            guessing.validate().is_ok()
        }
    }
}

/// The model's settings as `config.json` in `dir` has them, as `settings` say, and that file as it is.
fn config(dir: &Path, settings: &Settings) -> Result<(Config, Config, serde_json::Value)> {
    let document = fs::read_to_string(dir.join("config.json")).map_err(failed)?;
    let whole: serde_json::Value = serde_json::from_str(&document).map_err(failed)?;
    let read: Config = serde_json::from_str(&document).map_err(failed)?;
    let mut config = read.clone();
    config.guessing = guesses(&read, settings.model.guessing);
    Ok((read, config, whole))
}

/// Whether `folder`'s routed experts are quantized: those of a folder of their own whose first matrix it holds has scales or a palette.
/// An encoding of the checkpoint's `bf16` experts in a folder of their own, such as an escaped copy, is not. `None` for a folder of
/// their own holding none of them, which can't tell.
fn quantized<T: TensorSource>(folder: &Folder<'_, T>, config: &Config) -> Result<Option<bool>> {
    if folder.experts.is_none() {
        return Ok(Some(false));
    }
    let names = rheon_arch_qwen4::expert_names(config, &tensors_of(folder))?;
    Ok(packed(&experts_of(folder).1, &names))
}

/// Whether the first expert matrix of `names` that `tensors` holds has scales or a palette; `None` if it holds none.
fn packed(tensors: &impl TensorSource, names: &[LayerNames]) -> Option<bool> {
    let held = |name: &str, parts: &[&str]| {
        (parts.iter()).any(|part| tensors.tensor(&format!("{name}.{part}")).is_some())
    };
    let firsts = (names.iter()).flat_map(|layer| layer.experts.iter().filter_map(|e| e.first()));
    firsts
        .map(|name| {
            (
                held(name, &["scales", "palette"]),
                held(name, &["weight", "fractions"]),
            )
        })
        .find(|&(packed, dense)| packed || dense)
        .map(|(packed, _)| packed)
}

/// The setting of [`shared`] that a host whose folder can't tell sends as `null`, agreeing with either.
const QUANTIZED: &str = "quantized experts";

/// What both hosts must share, but the model's settings: the `model` section, whether the experts are read quantized (`null` where a
/// host can't tell, which agrees with either), and the type
/// of the activations they exchange, which a host may take from its checkpoint.
fn shared(
    settings: &Settings,
    quantized: Option<bool>,
    activations: DType,
) -> Result<serde_json::Value> {
    let model = serde_json::to_value(&settings.model).map_err(failed)?;
    let activations = format!("{activations:?}");
    Ok(serde_json::json!({"model": model, QUANTIZED: quantized, "activations": activations}))
}

/// How `tensors`' matrices are stored: the routed experts of `config` quantized as `settings` say if `quantized`, everything else
/// as the checkpoint stores it.
fn format<T: TensorSource>(
    config: &Config,
    tensors: &T,
    settings: &ModelSettings,
    quantized: bool,
) -> Result<Affine> {
    let mut overrides = BTreeMap::new();
    if quantized {
        let params = AffineParams::new(settings.bits, settings.group_size)?;
        let (prefix, _) = names(tensors)?;
        let layers = (0..config.layers.len()).map(|l| format!("{prefix}layers.{l}.mlp"));
        for feed in layers.chain([GUESSES.to_owned()]) {
            for matrix in ["gate_proj", "up_proj", "down_proj"] {
                overrides.insert(format!("{feed}.switch_mlp.{matrix}"), Some(params));
            }
        }
    }
    Ok(Affine {
        default: None,
        overrides,
    })
}

/// Where a folder's routed experts are read from, and their tensors: the quantized folder if there is one, else the checkpoint.
fn experts_of<'a, T>(folder: &Folder<'a, T>) -> (&'a Path, Stacked<&'a T>) {
    match folder.experts {
        Some((dir, tensors)) => (
            dir,
            Stacked {
                source: tensors,
                stacks: mlx_stacks(),
            },
        ),
        None => (
            folder.dir,
            Stacked {
                source: folder.tensors,
                stacks: stacks(),
            },
        ),
    }
}

/// Of a checkpoint's tensors, its embedding alone: what a catalog needs of them besides the experts, for the names' prefix and the
/// activations' type.
struct Embedding<S>(S);

impl<S: TensorSource> TensorSource for Embedding<S> {
    fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        name.ends_with("embed_tokens.weight")
            .then(|| self.0.tensor(name))
            .flatten()
    }
}

/// The model's tensors as the engines read them: the quantized folder's experts, if given, then the checkpoint's.
fn tensors_of<'a, T>(folder: &Folder<'a, T>) -> Tensors<'a, T> {
    Layered(
        Stacked {
            source: folder.experts.map(|(_, tensors)| tensors),
            stacks: mlx_stacks(),
        },
        Stacked {
            source: folder.tensors,
            stacks: stacks(),
        },
    )
}

/// Migrates the experts that `folder`'s model reads from disk, as this host's store reads them, to `dest` as `settings.migrate`
/// says ([plan 32](../../../../docs/plans/32-aligned-reads.md#migrating)). `progress` hears where it is. With `weights`, refused for
/// experts in a folder of their own, or stacked: the destination can't yet say how its experts are quantized.
///
/// The catalog is built from this folder alone, so the folder must describe every expert, as a whole checkpoint does; a folder
/// holding only some, as a routing rank's may, would need the peer's descriptions, which only come over the link.
pub fn migrate<T: TensorSource>(
    folder: &Folder<'_, T>,
    settings: &Settings,
    dest: &Path,
    progress: Option<fn(Progress)>,
) -> Result<Manifest> {
    if settings.migrate.weights && folder.experts.is_some() {
        return Err(Error::InvalidConfig(
            "experts in a folder of their own can't yet be migrated with the model's other weights"
                .into(),
        ));
    }
    let (catalog, dir, stacks) = local_catalog(folder, &every_expert(folder, settings)?)?;
    let catalog = Arc::new(catalog);
    let writing = settings.migrate.writing(&catalog, &stacks, progress)?;
    contiguous::write(&catalog, dir, &stacks, dest, &writing)
}

/// `settings`, cataloging every expert `folder`'s checkpoint holds: the layer that guesses' too, where it has one, whether or not
/// the engine guesses.
fn every_expert<T>(folder: &Folder<'_, T>, settings: &Settings) -> Result<Settings> {
    let (read, _, _) = config(folder.dir, settings)?;
    let mut every = settings.clone();
    every.model.guessing = Guessing::Set(!read.guesses.is_empty());
    Ok(every)
}

/// Reads everything of the contiguous copy at `dest` of `folder`'s experts, and the files they were copied from, against its
/// manifest.
pub fn verify_experts<T: TensorSource>(
    folder: &Folder<'_, T>,
    settings: &Settings,
    dest: &Path,
) -> Result<Manifest> {
    let (catalog, dir, stacks) = local_catalog(folder, &every_expert(folder, settings)?)?;
    (settings.migrate).verify(dest, &Arc::new(catalog), dir, &stacks)
}

/// The catalog of the experts `folder` holds, as this host's store reads them, with no peer's descriptions: the folder they are
/// read from, and the stacks their names resolve through.
fn local_catalog<'a, T: TensorSource>(
    folder: &Folder<'a, T>,
    settings: &Settings,
) -> Result<(ExpertCatalog<Experts>, &'a Path, Stacks)> {
    let (_, config, _) = config(folder.dir, settings)?;
    let tensors = tensors_of(folder);
    let format = format(
        &config,
        &tensors,
        &settings.model,
        quantized(folder, &config)?.unwrap_or(true),
    )?;
    let (dir, experts) = experts_of(folder);
    let source = cataloged(&experts, Described::default(), &tensors);
    let catalog = rheon_arch_qwen4::catalog(&config, &format, &source)?;
    drop(source);
    Ok((catalog, dir, experts.stacks))
}

/// What a catalog reads: the experts as the store reads them, then those the other host describes, then of the checkpoint only its
/// embedding, so that no expert is cataloged as the checkpoint stores it in place of the quantized folder's.
fn cataloged<'s>(
    experts: &'s impl TensorSource,
    described: Described,
    tensors: &'s impl TensorSource,
) -> impl TensorSource + 's {
    Layered(experts, Layered(described, Embedding(tensors)))
}

/// The backend, the model's settings, its catalog and the store, as `settings` say. The rank that routes, given its `link`, first
/// agrees with the serving rank that they run the same model, and builds its catalog with the experts its folder lacks as the
/// serving rank describes them.
fn host<'a, T: TensorSource, L: Requests>(
    folder: &Folder<'a, T>,
    settings: &Settings,
    (settled, (backend, awake)): (Settled, (Arc<Backend>, Option<Awake>)),
    link: Option<&L>,
) -> Result<Host<'a, T>> {
    let config = settled.config;
    let tensors = tensors_of(folder);
    // Experts are described as the store reads them: from where `experts_of` says, never the checkpoint's in place of the
    // quantized folder's.
    let (dir, experts) = experts_of(folder);
    let format_of = |quantized| format(&config, &tensors, &settings.model, quantized);
    let (described, quantized) = match link {
        Some(link) => {
            let agreed = metal::agreement(&settled.whole, &settled.shared);
            rheon_parallel_expert::agree(link, &agreed)?;
            let names = rheon_arch_qwen4::expert_names(&config, &tensors)?;
            // A folder holding no expert reads none, either way; the serving rank's descriptions then tell.
            let held = format_of(settled.quantized.unwrap_or(false))?;
            let described = rheon_parallel_expert::described(link, &held, &experts, &names)?;
            let quantized = settled.quantized.or_else(|| packed(&described, &names));
            (described, quantized)
        }
        None => (Described::default(), settled.quantized),
    };
    let format = format_of(quantized.unwrap_or(true))?;
    let catalog = {
        let source = cataloged(&experts, described, &tensors);
        Arc::new(rheon_arch_qwen4::catalog(&config, &format, &source)?)
    };
    let disks = metal::disks(Arc::clone(&catalog), dir, &experts.stacks, &settings.store)?;
    let store = metal::store(&backend, disks, &settings.store)?;
    let saved = metal::saved(&store, &settings.store);
    Ok(Host {
        backend,
        _awake: awake,
        config,
        format,
        tensors,
        catalog,
        store: Arc::new(store),
        tables: Mutex::default(),
        saved,
    })
}

/// The model, its n-gram tables' rows read from the checkpoint's files in `dir` if `tables` say so.
fn model<T: TensorSource>(host: &Host<'_, T>, dir: &Path, tables: &TableSettings) -> Result<Model> {
    let reading = Reading {
        window: bytes(tables.window_kb, 1024)?,
        threads: tables.threads,
        budget: bytes(tables.cache_mib, 1 << 20)?,
    };
    let open = |names: &[String]| {
        let rows = DiskRows::open(dir, names, reading)?;
        let mut tables = host.tables.lock().unwrap_or_else(PoisonError::into_inner);
        tables.push(rows.clone());
        Ok(rows)
    };
    load_with_rows(
        Arc::clone(&host.backend),
        &host.config,
        &host.format,
        &host.tensors,
        (Arc::clone(&host.catalog), Arc::clone(&host.store)),
        Lists::new,
        tables.on_disk.then_some(&open),
    )
}

/// The rank that routes.
pub struct Lead<'a, T> {
    routing: Routing<Backend, Model, Link, Store, (), Landing, Slot>,
    /// How the link's exchanges went, as they go on and once it has ended.
    counts: Option<Arc<Counts>>,
    host: Host<'a, T>,
}

/// Puts the lead together: the link to the helper that `connect` makes from the link's slots first; then, once the hosts agree that
/// they run the same model, everything this host runs, with the experts its folder lacks as the helper describes them, and the engine.
/// Each expert is run on the helper if this host's disks lack it or the placement's share gives it there. A failure stops the link, so
/// the helper returns too.
pub fn lead<'a, T: TensorSource>(
    folder: &Folder<'a, T>,
    settings: &Settings,
    connect: impl FnOnce(Linking<'_>) -> Result<Link>,
) -> Result<Lead<'a, T>> {
    // Before the link, whose small channel uses its memory.
    let made = metal::backend(&settings.store, &settings.host)?;
    let link = Arc::new(connect(settings.link.linking(&made.0))?);
    match lead_on(folder, settings, made, &link) {
        Ok(lead) => Ok(lead),
        Err(error) => give_up(
            [link],
            |link| link.close(Some(Instant::now() + CLOSING)),
            error,
        ),
    }
}

/// The lead, over `link`, once connected.
fn lead_on<'a, T: TensorSource>(
    folder: &Folder<'a, T>,
    settings: &Settings,
    made: (Arc<Backend>, Option<Awake>),
    link: &Arc<Link>,
) -> Result<Lead<'a, T>> {
    let host = host(
        folder,
        settings,
        (settled(folder, settings)?, made),
        Some(&**link),
    )?;
    let disks = host.store.reader();
    let layers = (host.catalog.layers()).map(|(layer, experts)| (layer, experts.count()));
    let share = settings.placement.helper_share;
    let owner = |key: ExpertKey| u16::from(!disks.has(key) || in_share(key, share));
    let placement = Placement::by_rule(0, layers.collect::<Vec<_>>(), owner);
    load(&host, (&placement, 0), settings)?;
    let model = model(&host, folder.dir, &settings.tables)?;
    let (config, state) = (model.config().clone(), model.state()?);
    let queue = host.backend.new_queue()?;
    let links = BTreeMap::from([(1, Arc::clone(link))]);
    let (engine, slot) = engine_settings(&settings.engine, folder.dir)?;
    let parts = (placement, links, Arc::clone(&host.store), ());
    let routing = routing_on(
        Arc::clone(&host.backend),
        (model, config, state),
        queue,
        parts,
        engine,
        slot,
    )?;
    Ok(Lead {
        routing,
        counts: link.counts(),
        host,
    })
}

impl<T> Lead<'_, T> {
    /// What its n-gram tables read from disk have done so far.
    pub fn table_reads(&self) -> RowReads {
        self.host.table_reads()
    }

    /// The engine.
    pub const fn engine(&mut self) -> &mut Leading {
        self.routing.engine()
    }

    /// The store's recording, if it records: for marking where decoding starts.
    pub fn recording(&self) -> Option<Arc<Recording>> {
        self.host.recording()
    }

    /// Where the exchanges spent their time, as they go on.
    pub fn marks(&self) -> &Marks {
        self.routing.marks()
    }

    /// This host's store's room: its slots, and bytes of each.
    pub fn room(&self) -> [usize; 2] {
        [self.host.store.slots(), self.host.store.slot_bytes()]
    }

    /// Bytes this host's store read from each source, in the order of `store.sources`.
    pub fn read(&self) -> Vec<u64> {
        self.host.store.reader().bytes()
    }

    /// The store's reads from each source, by how, in the order of `store.sources`.
    pub fn reads(&self) -> Vec<Reads> {
        self.host.store.reader().reads_by_source()
    }

    /// How its exchanges went: replies that landed where the GPU reads them, and why others were copied; and those copied as the
    /// other's of a layer landed.
    pub fn exchanges(&mut self) -> (Option<Arc<Counts>>, u64) {
        let policy = self.routing.engine().passes().copied_by_policy();
        (self.counts.clone(), policy)
    }

    /// Ends it after a run that came to `outcome`: stops the helper and closes the link, as [`Routing::finish`] does.
    pub fn finish<R>(self, outcome: Result<R>) -> Result<R> {
        let close = |link: Link| link.close(Some(Instant::now() + CLOSING));
        let Self { routing, host, .. } = self;
        let finished = routing.finish(outcome, close);
        host.save()?;
        finished
    }
}

/// What a helper did.
#[derive(Clone, Debug)]
pub struct Served {
    /// Requests answered.
    pub answered: usize,
    /// Where their time went: each mark, whether of decoded rows, how often, its mean and its total in microseconds.
    pub marks: Vec<(&'static str, bool, u64, f64, f64)>,
    /// Of decoded rows, each layer's experts asked for, how many were loaded already, and how many were guessed but late.
    pub layers: Vec<(u16, u64, u64, u64)>,
    /// Bytes read from each source, in the order of `store.sources`.
    pub read: Vec<u64>,
    /// The store's reads from each source, by how, in the order of `store.sources`.
    pub reads: Vec<Reads>,
    /// Requests read where they landed.
    pub in_place: u64,
    /// The store's room: its slots, and bytes of each.
    pub room: [usize; 2],
}

/// Runs the helper until the lead stops: everything this host runs first, then the link to the lead that `connect` makes from the
/// link's slots; it runs the experts that the placement gives it, and closes the link at the end.
pub fn helper<T: TensorSource>(
    folder: &Folder<'_, T>,
    settings: &Settings,
    connect: impl FnOnce(Linking<'_>) -> Result<Link>,
) -> Result<Served> {
    let settled = settled(folder, settings)?;
    let (read, shared) = (settled.read.clone(), settled.shared.clone());
    let made = metal::backend(&settings.store, &settings.host)?;
    let host = host::<T, Link>(folder, settings, (settled, made), None)?;
    let names = rheon_arch_qwen4::expert_names(&host.config, &host.tensors)?;
    let queue = host.backend.new_queue()?;
    let link = connect(settings.link.linking(&host.backend))?;
    let marks = Marks::default();
    let disks = host.store.reader();
    // Ready once its disks hold every expert that the placement gives it, and those are loaded if asked for.
    let ready = |placement: &Placement| {
        metal::holds(placement, 1, |key| disks.has(key))?;
        load(&host, (placement, 1), settings).map(drop)
    };
    let answers = FromCatalog {
        catalog: &*host.catalog,
        names: &names,
        tensors: &host.tensors,
        agree: |theirs: &[u8]| metal::check(theirs, &read, &shared, &[QUANTIZED]),
        ready,
    };
    let served = serving::<Landing, _, _, _, _, _>(
        &link,
        (&*host.backend, &queue),
        (&*host.catalog, &*host.store),
        answers,
        |_: &Placement| Ok(()),
        Some(&marks),
    );
    let counts = link.counts();
    let closed = link.close(Some(Instant::now() + CLOSING));
    let in_place = counts.map_or(0, |counts| counts.in_place.load(Ordering::Relaxed));
    let (answered, ()) = served?;
    closed?;
    host.save()?;
    Ok(Served {
        answered,
        marks: marks.means(),
        layers: marks.layers(),
        read: host.store.reader().bytes(),
        reads: host.store.reader().reads_by_source(),
        in_place,
        room: [host.store.slots(), host.store.slot_bytes()],
    })
}

/// One host alone, with every expert.
pub struct Single<'a, T> {
    routing: Routing<Backend, Model, Link, Store, Guesser, Copied, Slot>,
    guesses: Guesser,
    host: Host<'a, T>,
}

impl<T> Single<'_, T> {
    /// The engine.
    pub const fn engine(&mut self) -> &mut Alone {
        self.routing.engine()
    }

    /// Of each layer's experts, how many were loaded already when asked for, if it guesses.
    pub fn marks(&self) -> &Marks {
        self.routing.marks()
    }

    /// What its n-gram tables read from disk have done so far.
    pub fn table_reads(&self) -> RowReads {
        self.host.table_reads()
    }

    /// How many experts it guessed, and how many of them weren't loaded yet; none if it doesn't guess.
    pub fn guessed(&self) -> Option<[u64; 2]> {
        guessed(self.guesses.as_ref())
    }

    /// What its guesser measured, if `guesses.measure` is set.
    pub fn accuracy(&self) -> Accuracy {
        (self.guesses.as_ref()).map_or_else(Accuracy::new, |guesses| guesses.accuracy())
    }

    /// The store's room: its slots, and bytes of each.
    pub fn room(&self) -> [usize; 2] {
        [self.host.store.slots(), self.host.store.slot_bytes()]
    }

    /// Bytes the store read from each source, in the order of `store.sources`.
    pub fn read(&self) -> Vec<u64> {
        self.host.store.reader().bytes()
    }

    /// The store's reads from each source, by how, in the order of `store.sources`.
    pub fn reads(&self) -> Vec<Reads> {
        self.host.store.reader().reads_by_source()
    }

    /// The store's recording, if it records: for marking where decoding starts.
    pub fn recording(&self) -> Option<Arc<Recording>> {
        self.host.recording()
    }

    /// Ends it: lets go of what the engine and the guesser hold, and saves the store's recording, if it records.
    pub fn finish(self) -> Result<()> {
        let Self {
            routing,
            guesses,
            host,
        } = self;
        drop((routing, guesses));
        host.save()
    }

    /// How many times a step waits for the host: once for each layer whose route lands, for gathered table rows if any, and for the
    /// decision of a check; for a step that decodes a token, and for one that checks a guess.
    pub fn landings(&mut self) -> Result<[usize; 2]> {
        let shapes = [
            StepShape::Decode { sequences: 1 },
            StepShape::Verify { draft: 1 },
        ];
        let engine = self.routing.engine();
        let [decode, check] = shapes.map(|shape| engine.landings(shape, Scored::Every));
        Ok([decode?, check?])
    }
}

/// The guesser of the experts this host runs, as `settings` say: none if they guess nothing, or its experts stay (`stays`), as
/// splitting would land layers that run from the route on the device. Its routers rank as the model's route does: a softmax of logits
/// of the activations' type, then the best, with no bias.
fn guesser<T: TensorSource>(
    host: &Host<'_, T>,
    placement: &Placement,
    settings: &Settings,
    stays: bool,
) -> Result<Guesser> {
    let FeedKind::Experts { experts, top, .. } = host.config.feed else {
        return Err(Error::InvalidConfig("a Qwen4 without experts".into()));
    };
    if stays {
        return Ok(None);
    }
    let gates = || {
        let (dtype, routers) =
            rheon_arch_qwen4::routers(&host.config, &host.format, &host.tensors)?;
        (routers.into_iter())
            .map(|(layer, weight)| {
                let gate = Gate::<Softmax, Best>::new(weight, experts, dtype, Vec::new())?;
                Ok((layer, gate))
            })
            .collect()
    };
    metal::guesser(&host.store, gates, (placement, 0), &settings.guesses, top)
}

/// Readies the experts that `rank` runs by `placement`: fails unless the backend reads them; has them stay if `settings.load.stay`
/// and the store has room for every one of them; preloads them if `settings.load.preload`. Returns whether they stay.
fn load<T>(
    host: &Host<'_, T>,
    (placement, rank): (&Placement, u16),
    settings: &Settings,
) -> Result<bool> {
    reads(
        &host.backend,
        &host.catalog,
        (placement, rank),
        &host.config,
    )?;
    let stays = settings.load.stay && placement.keys_of(rank).count() <= host.store.slots();
    host.store.set_stay(stays);
    if settings.load.preload {
        preload(&host.store, &host.catalog, |key| {
            placement.owner(key) == rank
        })?;
    }
    Ok(stays)
}

/// Fails unless the backend reads every expert that `rank` runs by `placement`, with the weights the model's config says its routed
/// experts use.
fn reads(
    backend: &Backend,
    catalog: &ExpertCatalog<Experts>,
    (placement, rank): (&Placement, u16),
    config: &Config,
) -> Result<()> {
    metal::reads(backend, catalog, placement.keys_of(rank), config)
}

/// Puts one host together, with every expert from its disks, guessing as `settings` say: one rank, with no links.
pub fn alone<'a, T: TensorSource>(
    folder: &Folder<'a, T>,
    settings: &Settings,
) -> Result<Single<'a, T>> {
    let made = metal::backend(&settings.store, &settings.host)?;
    let host = host::<T, Link>(folder, settings, (settled(folder, settings)?, made), None)?;
    let placement = metal::alone(&host.catalog);
    let disks = host.store.reader();
    metal::holds(&placement, 0, |key| disks.has(key))?;
    let stays = load(&host, (&placement, 0), settings)?;
    let guesses = guesser(&host, &placement, settings, stays)?;
    let model = model(&host, folder.dir, &settings.tables)?;
    let (config, state) = (model.config().clone(), model.state()?);
    let queue = host.backend.new_queue()?;
    let (engine, slot) = engine_settings(&settings.engine, folder.dir)?;
    let parts = (
        placement,
        BTreeMap::<u16, Arc<Link>>::new(),
        Arc::clone(&host.store),
        guesses.clone(),
    );
    let routing = routing_on(
        Arc::clone(&host.backend),
        (model, config, state),
        queue,
        parts,
        engine,
        slot,
    )?;
    Ok(Single {
        routing,
        guesses,
        host,
    })
}

/// Loads the experts of `catalog` that `owns` says this host runs into `store`, layer by layer, as many as its slots hold; returns
/// how many.
fn preload(
    store: &Store,
    catalog: &ExpertCatalog<Experts>,
    owns: impl Fn(ExpertKey) -> bool,
) -> Result<usize> {
    let room = store.slots();
    let layers = catalog
        .layers()
        .map(|(layer, experts)| (layer, experts.count()));
    let mut loaded = 0;
    for (layer, ids) in preloaded(layers, room, owns) {
        let leases = store.request(layer, &ids, Priority::Demand)?;
        for lease in &leases {
            lease.loaded().wait_host()?;
        }
        loaded += leases.len();
    }
    Ok(loaded)
}

/// The experts that [`preload`] loads, of `layers` of so many experts each, with room for `room`: layer by layer, those `owns` names,
/// until the room is full.
fn preloaded(
    layers: impl Iterator<Item = (u16, usize)>,
    room: usize,
    owns: impl Fn(ExpertKey) -> bool,
) -> Vec<(u16, Vec<u16>)> {
    let mut left = room;
    let mut out = Vec::new();
    for (layer, count) in layers {
        if left == 0 {
            break;
        }
        let ids = (0..count).filter_map(|e| u16::try_from(e).ok());
        let mut ids: Vec<u16> = ids
            .filter(|&expert| owns(ExpertKey { layer, expert }))
            .collect();
        ids.truncate(left);
        if !ids.is_empty() {
            left -= ids.len();
            out.push((layer, ids));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use rheon_core::TensorDesc;

    use super::*;

    #[test]
    fn the_tuning_reads_with_a_hosts_room_and_nothing_left_over() {
        let read = settings(layers().set("store.gib", 24.into()).unwrap()).unwrap();
        assert!(read.unread.is_empty(), "{:?}", read.unread);
        assert!(read.settings.tables.on_disk);
        assert_eq!(read.settings.tables.window_kb, 4);
        // A host's room is its own: without it, nothing is read.
        assert!(settings(layers()).is_err());
        // The setting that `migrate.encoding` replaced is refused, naming it.
        let old = layers().set("store.gib", 24.into()).unwrap();
        let got = settings(old.change("migrate.palette=true").unwrap());
        assert_matches!(&got, Err(Error::InvalidConfig(m)) if m.contains("migrate.encoding"));
    }

    #[test]
    fn guessing_is_auto_and_runs_where_the_checkpoint_has_a_layer_that_guesses() {
        let read = settings(layers().set("store.gib", 24.into()).unwrap()).unwrap();
        assert_eq!(read.settings.model.guessing, Guessing::Auto(Auto::Auto));
        let fixture = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../rheon-arch-qwen4/tests/fixtures/moe.json"
        );
        let with: Config = serde_json::from_str(&fs::read_to_string(fixture).unwrap()).unwrap();
        let mut without = with.clone();
        without.guesses = Vec::new();
        assert!(guesses(&with, Guessing::Auto(Auto::Auto)));
        assert!(!guesses(&without, Guessing::Auto(Auto::Auto)));
        // `true` insists: a model without one is refused, as before.
        assert!(guesses(&without, Guessing::Set(true)));
        let mut insisting = without;
        insisting.guessing = true;
        assert!(insisting.validate().is_err());
        assert!(!guesses(&with, Guessing::Set(false)));
        // Each spelling reads.
        for (given, wanted) in [
            ("true", Guessing::Set(true)),
            ("false", Guessing::Set(false)),
        ] {
            let layers = layers().set("store.gib", 24.into()).unwrap();
            let read =
                settings(layers.change(&format!("model.guessing={given}")).unwrap()).unwrap();
            assert_eq!(read.settings.model.guessing, wanted);
        }
    }

    #[test]
    fn hosts_whose_activations_differ_disagree() {
        let read = settings(layers().set("store.gib", 24.into()).unwrap()).unwrap();
        let shared = |dtype| shared(&read.settings, Some(true), dtype).unwrap();
        let config = serde_json::json!({"hidden": 8});
        let theirs = metal::agreement(&config, &shared(DType::F16));
        let error = metal::check(&theirs, &config, &shared(DType::BF16), &[QUANTIZED]).unwrap_err();
        assert!(error.to_string().contains("activations differ"), "{error}");
        metal::check(&theirs, &config, &shared(DType::F16), &[QUANTIZED]).unwrap();
    }

    #[test]
    fn experts_are_read_from_the_quantized_folder_alone_if_there_is_one() {
        let of = |names: &[&str]| {
            let desc = |name: &&str| ((*name).to_owned(), TensorDesc::new(DType::BF16, [2]));
            Described::new(names.iter().map(desc), [])
        };
        let checkpoint = of(&["dense", "model.embed_tokens.weight"]);
        let quantized = of(&["quantized"]);
        let (dir, other) = (Path::new("checkpoint"), Path::new("quantized"));
        let mut folder = Folder {
            dir,
            tensors: &checkpoint,
            experts: Some((other, &quantized)),
        };
        let (at, experts) = experts_of(&folder);
        assert_eq!(at, other);
        assert!(experts.source.tensor("dense").is_none());
        assert!(experts.source.tensor("quantized").is_some());
        // A catalog sees no expert of the checkpoint's in place of the quantized folder's, only its embedding.
        let source = cataloged(&experts, Described::default(), &checkpoint);
        assert!(source.tensor("dense").is_none());
        assert_eq!(rheon_arch_qwen4::stored(&source).unwrap(), DType::BF16);
        folder.experts = None;
        let (at, experts) = experts_of(&folder);
        assert_eq!(at, dir);
        assert!(experts.source.tensor("dense").is_some());
    }

    /// Experts in a folder of their own are quantized only if they are read so: an encoding of the `bf16` experts isn't, so a rank
    /// reading one agrees with a rank reading the checkpoint's.
    #[test]
    fn a_folder_of_bf16_experts_is_not_quantized() {
        let config: Config = serde_json::from_str(include_str!(
            "../../../rheon-arch-qwen4/tests/fixtures/moe.json"
        ))
        .unwrap();
        let of = |names: &[(&str, DType, &[usize])]| {
            let desc = |(name, dtype, shape): &(&str, DType, &[usize])| {
                ((*name).to_owned(), TensorDesc::new(*dtype, shape.to_vec()))
            };
            Described::new(names.iter().map(desc), [])
        };
        let checkpoint = of(&[("model.embed_tokens.weight", DType::BF16, &[64, 32])]);
        let expert = "model.layers.0.mlp.experts.0.gate_proj";
        let plain = of(&[(&format!("{expert}.weight"), DType::BF16, &[16, 32])]);
        let stacked = "model.layers.0.mlp.switch_mlp.gate_proj";
        let packed = of(&[
            (&format!("{stacked}.weight"), DType::U32, &[8, 16, 4]),
            (&format!("{stacked}.scales"), DType::BF16, &[8, 16, 1]),
            (&format!("{stacked}.biases"), DType::BF16, &[8, 16, 1]),
        ]);
        let quantized = |experts: Option<&Described>| {
            let folder = Folder {
                dir: Path::new("checkpoint"),
                tensors: &checkpoint,
                experts: experts.map(|tensors| (Path::new("experts"), tensors)),
            };
            quantized(&folder, &config).unwrap()
        };
        assert_eq!(quantized(None), Some(false));
        assert_eq!(quantized(Some(&plain)), Some(false));
        assert_eq!(quantized(Some(&packed)), Some(true));
        // A folder without layer 0's first expert: the first it holds decides.
        let later = "model.layers.1.mlp.experts.3.gate_proj";
        let plain_later = of(&[(&format!("{later}.fractions"), DType::U8, &[16, 32])]);
        let packed_later = of(&[(&format!("{later}.palette"), DType::BF16, &[2, 2])]);
        assert_eq!(quantized(Some(&plain_later)), Some(false));
        assert_eq!(quantized(Some(&packed_later)), Some(true));
        // A folder holding none can't tell, and agrees with a peer's either way; a peer's of each kind disagree.
        assert_eq!(quantized(Some(&of(&[]))), None);
        let read = settings(layers().set("store.gib", 24.into()).unwrap()).unwrap();
        let shared = |quantized| shared(&read.settings, quantized, DType::BF16).unwrap();
        let model = serde_json::json!({"hidden": 8});
        for theirs in [Some(true), Some(false)] {
            let agreed = metal::agreement(&model, &shared(theirs));
            metal::check(&agreed, &model, &shared(None), &[QUANTIZED]).unwrap();
            metal::check(&agreed, &model, &shared(theirs), &[QUANTIZED]).unwrap();
            let other = theirs.map(|q| !q);
            assert!(metal::check(&agreed, &model, &shared(other), &[QUANTIZED]).is_err());
        }
    }

    /// A routing rank holding no expert takes how they are stored from the serving rank's descriptions: plain `bf16` ones that a
    /// stacked folder stores, escaped ones, or packed ones; and catalogs plain ones as dense matrices.
    #[test]
    fn a_rank_holding_no_expert_reads_them_as_its_peer_describes() {
        let mut config: Config = serde_json::from_str(include_str!(
            "../../../rheon-arch-qwen4/tests/fixtures/moe.json"
        ))
        .unwrap();
        config.guessing = false;
        let checkpoint = Described::new(
            [(
                "model.embed_tokens.weight".to_owned(),
                TensorDesc::new(DType::BF16, [64, 32]),
            )],
            [],
        );
        let names = rheon_arch_qwen4::expert_names(&config, &checkpoint).unwrap();
        let described = |parts: &[&str]| {
            let mut descs = Vec::new();
            let mut stored = Vec::new();
            for name in names.iter().flat_map(|l| l.experts.iter().flatten()) {
                let shape = if name.ends_with("down_proj") {
                    [32, 16]
                } else {
                    [16, 32]
                };
                for part in parts {
                    descs.push((
                        format!("{name}.{part}"),
                        TensorDesc::new(DType::BF16, shape),
                    ));
                }
                // As a stacked folder stores each matrix: under its stack's name.
                let (layer, rest) = name.split_once(".experts.").unwrap();
                let (_, matrix) = rest.split_once('.').unwrap();
                stored.push((name.clone(), format!("{layer}.switch_mlp.{matrix}")));
            }
            Described::new(descs, stored)
        };
        let plain = described(&["weight"]);
        assert_eq!(packed(&plain, &names), Some(false));
        assert_eq!(packed(&described(&["fractions"]), &names), Some(false));
        assert_eq!(
            packed(&described(&["weight", "scales"]), &names),
            Some(true)
        );
        assert_eq!(packed(&described(&[]), &names), None);
        // Cataloged as dense, not as the affine matrices a folder of its own once assumed.
        let read = settings(layers().set("store.gib", 24.into()).unwrap()).unwrap();
        let empty = Described::default();
        let catalog = |quantized| {
            let format = format(&config, &checkpoint, &read.settings.model, quantized).unwrap();
            let source = Layered(&empty, Layered(&plain, &checkpoint));
            rheon_arch_qwen4::catalog(&config, &format, &source)
        };
        catalog(false).unwrap();
        assert!(catalog(true).is_err());
    }

    /// Its experts run stored, which reads a paletted one decoded: every rank runs them.
    #[test]
    fn a_rank_runs_paletted_experts() {
        let backend = Backend::new().unwrap();
        let catalog = metal::fixture::experts(DType::BF16);
        let config: Config = serde_json::from_str(include_str!(
            "../../../rheon-arch-qwen4/tests/fixtures/moe.json"
        ))
        .unwrap();
        let layers = || [(3, 2)];
        let all = Placement::by_rule(0, layers(), |_| 0);
        reads(&backend, &catalog, (&all, 0), &config).unwrap();
        let split = Placement::by_rule(0, layers(), |key| key.expert);
        for rank in [0, 1] {
            reads(&backend, &catalog, (&split, rank), &config).unwrap();
        }
    }

    #[test]
    fn preloading_skips_layers_it_runs_none_of_and_fills_its_room() {
        let layers = || [(0, 4), (1, 4), (2, 4)].into_iter();
        // None of the first layer's; the room ends inside the third.
        let owns = |key: ExpertKey| key.layer > 0 && key.expert.is_multiple_of(2);
        assert_eq!(
            preloaded(layers(), 3, owns),
            [(1, vec![0, 2]), (2, vec![0])]
        );
        assert_eq!(preloaded(layers(), 0, owns), []);
        assert_eq!(preloaded(layers(), 10, |_| true).len(), 3);
    }
}
