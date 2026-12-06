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
    sync::Arc,
    time::{Duration, Instant},
};

use rheon_arch_qwen4::{Config, Qwen4, TablesOnDisk, load_routed, mlx_stacks, names, stacks};
use rheon_backend_metal::{Awake, Backend, Queue};
use rheon_core::{
    Backend as _, Completion as _, Error, ExpertCatalog, ExpertKey, ExpertStore as _, Layered,
    Priority, Result, TensorSource,
    ir::{Scored, StepShape},
};
use rheon_experts::Stacked;
use rheon_experts_ssd::{Disks, Reading};
use rheon_layers_moe::{Best, Lists, OfScores, Packed, Softmax};
use rheon_parallel_expert::{Marks, Placement};
use rheon_quant_mlx::{Affine, AffineParams};
use rheon_sched_single::Engine;
use rheon_settings::{Layers, Read};
use rheon_transport_jaccl::{Link, Slots};
use serde::{Deserialize, Serialize};

pub use super::metal::{EngineSettings, HostSettings, LinkSettings, StoreSettings};
use super::{
    Routing, Split,
    metal::{self, bytes, engine_settings, failed, in_share},
    routing, serving,
};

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
/// The model: layers whose experts all stay run from the route on the device.
pub type Model = Qwen4<Backend, Affine, Arc<Store>, Lists<Backend, Experts>, Route>;
/// The engine of one host.
pub type Alone = Engine<Backend, Model, (), Queue>;
/// The lead's engine.
pub type Leading = Split<Backend, Model, Link, Store, ()>;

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
    /// The n-gram tables.
    pub tables: TableSettings,
    /// The link between the hosts.
    pub link: LinkSettings,
    /// Who runs which expert.
    pub placement: PlacementSettings,
    /// The host.
    pub host: HostSettings,
}

/// How the model runs.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ModelSettings {
    /// Whether the layer that guesses the token after each step's last runs.
    pub guessing: bool,
    /// Bits of the routed experts, if they're read quantized from a folder of their own ([`Folder::experts`]).
    pub bits: u8,
    /// Their group size, then.
    pub group_size: usize,
}

/// What is loaded before a host starts.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct LoadSettings {
    /// Whether the experts this host runs are loaded first, as many as its store has room for, layer by layer.
    pub preload: bool,
    /// Whether layers whose experts are all loaded run from the route on the device, without landing. Only where the store has room
    /// for every expert the host runs, so that none of them is dropped; then it holds them for good.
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
    layers
        .read()
        .map_err(|e| Error::InvalidConfig(e.to_string()))
}

/// A model's folder, whose tensors the caller has opened: mapping them is a promise that they don't change, which only the caller
/// can make.
pub struct Folder<'a, T> {
    /// The folder, with `config.json` and the checkpoint's files.
    pub dir: &'a Path,
    /// Its tensors, as stored.
    pub tensors: &'a T,
    /// A folder of the routed experts quantized, as MLX stacks them (`mlp.switch_mlp.*`), read in place of the checkpoint's, and its
    /// tensors; as `qwen4-quantize` writes them.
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
}

/// The model's settings as `settings` say.
fn config(dir: &Path, settings: &Settings) -> Result<Config> {
    let document = fs::read_to_string(dir.join("config.json")).map_err(failed)?;
    let mut config: Config = serde_json::from_str(&document).map_err(failed)?;
    config.guessing = settings.model.guessing;
    let tables = &settings.tables;
    let reading = Reading {
        window: bytes(tables.window_kb, 1024)?,
        threads: tables.threads,
        budget: bytes(tables.cache_mib, 1 << 20)?,
    };
    config.tables = tables.on_disk.then(|| TablesOnDisk {
        dir: dir.to_owned(),
        reading,
    });
    Ok(config)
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

/// The backend, the model's settings, its catalog and the store, as `settings` say.
fn host<'a, T: TensorSource>(folder: &Folder<'a, T>, settings: &Settings) -> Result<Host<'a, T>> {
    let (backend, awake) = metal::backend(&settings.store, &settings.host)?;
    let config = config(folder.dir, settings)?;
    let tensors = Layered(
        Stacked {
            source: folder.experts.map(|(_, tensors)| tensors),
            stacks: mlx_stacks(),
        },
        Stacked {
            source: folder.tensors,
            stacks: stacks(),
        },
    );
    let format = format(&config, &tensors, &settings.model, folder.experts.is_some())?;
    let catalog = Arc::new(rheon_arch_qwen4::catalog(&config, &format, &tensors)?);
    let (dir, stacks) = folder
        .experts
        .map_or((folder.dir, stacks()), |(dir, _)| (dir, mlx_stacks()));
    let disks = Disks::open_stacked(Arc::clone(&catalog), dir, &settings.store.copies, &stacks)?;
    let store =
        metal::store(&backend, &catalog, disks, &settings.store)?.with_stay(settings.load.stay);
    Ok(Host {
        backend,
        _awake: awake,
        config,
        format,
        tensors,
        catalog,
        store: Arc::new(store),
    })
}

/// The model.
fn model<T: TensorSource>(host: &Host<'_, T>) -> Result<Model> {
    load_routed(
        Arc::clone(&host.backend),
        &host.config,
        &host.format,
        &host.tensors,
        (Arc::clone(&host.catalog), Arc::clone(&host.store)),
        Lists::new,
    )
}

/// The rank that routes.
pub struct Lead<'a, T> {
    routing: Routing<Backend, Model, Link, Store, ()>,
    host: Host<'a, T>,
}

/// Puts the lead together: everything this host runs first, then the link to the helper that `connect` makes from the link's
/// slots, then the engine.
pub fn lead<'a, T: TensorSource>(
    folder: &Folder<'a, T>,
    settings: &Settings,
    connect: impl FnOnce(Slots) -> Result<Link>,
) -> Result<Lead<'a, T>> {
    let host = host(folder, settings)?;
    let layers = (host.catalog.layers()).map(|(layer, experts)| (layer, experts.count()));
    let share = settings.placement.helper_share;
    let placement = Placement::by_rule(0, layers.collect::<Vec<_>>(), |key| {
        u16::from(in_share(key, share))
    });
    if settings.load.preload {
        let owns = |key| placement.owner(key) == 0;
        preload(&host.store, &host.catalog, &settings.store, owns)?;
    }
    let model = model(&host)?;
    let (config, state) = (host.config.clone(), model.state()?);
    let queue = host.backend.new_queue()?;
    let links = BTreeMap::from([(1, Arc::new(connect(settings.link.slots())?))]);
    let routing = routing(
        Arc::clone(&host.backend),
        (model, config, state),
        queue,
        placement,
        links,
        Arc::clone(&host.store),
        (),
        engine_settings(&settings.engine),
    )?;
    Ok(Lead { routing, host })
}

impl<T> Lead<'_, T> {
    /// The engine.
    pub const fn engine(&mut self) -> &mut Leading {
        self.routing.engine()
    }

    /// Where the exchanges spent their time, as they go on.
    pub fn marks(&self) -> &Marks {
        self.routing.marks()
    }

    /// Bytes this host's store read from each copy of the files.
    pub fn read(&self) -> Vec<u64> {
        self.host.store.reader().bytes()
    }

    /// Ends it after a run that came to `outcome`: stops the helper and closes the link, as [`Routing::finish`] does.
    pub fn finish<R>(self, outcome: Result<R>) -> Result<R> {
        let close = |link: Link| link.close(Some(Instant::now() + CLOSING));
        self.routing.finish(outcome, close)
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
    /// Bytes read from each copy of the files.
    pub read: Vec<u64>,
}

/// Runs the helper until the lead stops: everything this host runs first, then the link to the lead that `connect` makes from the
/// link's slots; it runs the experts that the placement gives it, and closes the link at the end.
pub fn helper<T: TensorSource>(
    folder: &Folder<'_, T>,
    settings: &Settings,
    connect: impl FnOnce(Slots) -> Result<Link>,
) -> Result<Served> {
    let host = host(folder, settings)?;
    let queue = host.backend.new_queue()?;
    let link = connect(settings.link.slots())?;
    let marks = Marks::default();
    let served = serving(
        &link,
        (&*host.backend, &queue),
        (&*host.catalog, &*host.store),
        |placement: &Placement| {
            if settings.load.preload {
                let owns = |key| placement.owner(key) == 1;
                preload(&host.store, &host.catalog, &settings.store, owns)?;
            }
            Ok(())
        },
        Some(&marks),
    );
    let closed = link.close(Some(Instant::now() + CLOSING));
    let (answered, ()) = served?;
    closed?;
    Ok(Served {
        answered,
        marks: marks.means(),
        layers: marks.layers(),
        read: host.store.reader().bytes(),
    })
}

/// One host alone, with every expert.
pub struct Single<'a, T> {
    engine: Alone,
    host: Host<'a, T>,
}

impl<T> Single<'_, T> {
    /// The engine.
    pub const fn engine(&mut self) -> &mut Alone {
        &mut self.engine
    }

    /// Bytes the store read from each copy of the files.
    pub fn read(&self) -> Vec<u64> {
        self.host.store.reader().bytes()
    }

    /// How many times a step waits for the host: once for each layer whose route lands, for gathered table rows if any, and for the
    /// decision of a check; for a step that decodes a token, and for one that checks a guess.
    pub fn landings(&self) -> Result<[usize; 2]> {
        let shapes = [
            StepShape::Decode { sequences: 1 },
            StepShape::Verify { draft: 1 },
        ];
        let [decode, check] = shapes.map(|shape| self.engine.landings(shape, Scored::Every));
        Ok([decode?, check?])
    }
}

/// Puts one host together, with every expert from its disks.
pub fn alone<'a, T: TensorSource>(
    folder: &Folder<'a, T>,
    settings: &Settings,
) -> Result<Single<'a, T>> {
    let host = host(folder, settings)?;
    if settings.load.preload {
        preload(&host.store, &host.catalog, &settings.store, |_| true)?;
    }
    let model = model(&host)?;
    let (config, state) = (host.config.clone(), model.state()?);
    let queue = host.backend.new_queue()?;
    let engine = Engine::new(
        Arc::clone(&host.backend),
        model,
        config,
        state,
        queue,
        (),
        engine_settings(&settings.engine),
        (),
    )?;
    Ok(Single { engine, host })
}

/// Loads the experts of `catalog` that `owns` says this host runs into `store`, layer by layer, as many as its `settings` leave room
/// for; returns how many.
fn preload(
    store: &Store,
    catalog: &ExpertCatalog<Experts>,
    settings: &StoreSettings,
    owns: impl Fn(ExpertKey) -> bool,
) -> Result<usize> {
    let room = match catalog.size() {
        0 => 0,
        size => bytes(settings.gib, 1 << 30)? / size,
    };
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
    use super::*;

    #[test]
    fn the_tuning_reads_with_a_hosts_room_and_nothing_left_over() {
        let read = settings(layers().set("store.gib", 24.into()).unwrap()).unwrap();
        assert!(read.unread.is_empty(), "{:?}", read.unread);
        assert!(read.settings.tables.on_disk);
        assert_eq!(read.settings.tables.window_kb, 4);
        // A host's room is its own: without it, nothing is read.
        assert!(settings(layers()).is_err());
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
