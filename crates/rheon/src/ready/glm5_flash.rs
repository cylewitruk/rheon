//! The first target: GLM-5.3-Flash on Metal, its experts read from the model's files past the system's cache, alone or split over
//! two hosts on Thunderbolt, guessing tokens and experts ahead. The reference's tuning is built in ([`layers`]); each host adds its
//! own paths and room.
//!
//! The lead's experts are those its disks hold; every other, the extra layer's included, runs on the helper.

use std::{
    collections::BTreeMap,
    fs,
    path::Path,
    sync::{Arc, atomic::Ordering},
    time::{Duration, Instant},
};

use rheon_arch_glm5::{Config, Coverage, Glm5, Parts, Preset};
use rheon_backend_metal::{Awake, Backend};
use rheon_core::{
    Backend as _, DType, Error, ExpertCatalog, ExpertKey, Layered, Profile, Result, TensorSource,
};
use rheon_experts::{Recording, Stacks};
use rheon_experts_ssd::{
    Reads,
    contiguous::{self, Manifest, Progress},
};
use rheon_layers_moe::{Best, Sigmoid};
use rheon_parallel_expert::{Copied, FromCatalog, Landing, Marks, Placement};
use rheon_predict::{Accuracy, Gate};
use rheon_quant_mlx::Affine;
use rheon_settings::{Layers, Read};
use rheon_transport_jaccl::Counts;
use serde::{Deserialize, Serialize};

pub use super::metal::{
    EngineSettings, GuessRows, GuessSettings, HostSettings, Link, LinkSettings, Linking,
    StoreSettings,
};
use super::{
    Routing, Split, give_up,
    metal::{self, Slot, engine_settings, failed, guessed, in_share},
    routing_on, serving,
};
use crate::migrate;
pub use crate::migrate::MigrateSettings;

/// The reference's tuning, in TOML.
pub const REFERENCE: &str = include_str!("../../ready/glm5-flash.toml");

/// How long closing a link may take.
const CLOSING: Duration = Duration::from_secs(10);

/// The model's experts.
pub type Experts = <Preset<Affine> as Parts>::Experts;
/// Its store of experts.
pub type Store = metal::Store<Experts>;
/// The model.
pub type Model = Glm5<Backend, Preset<Affine>, Arc<Store>>;
/// A guesser of experts, if guesses are asked for.
pub type Guesser = metal::Guesser<Experts>;
/// The engine of one host: one rank, with no links.
pub type Alone = Split<Backend, Model, Link, Store, Guesser, Copied, Slot>;
/// The lead's engine: its replies land where the GPU reads them, if the link's small channel is without copies.
pub type Leading = Split<Backend, Model, Link, Store, Guesser, Landing, Slot>;

/// The settings, a section for each part.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Settings {
    /// The model.
    pub model: ModelSettings,
    /// The engine.
    pub engine: EngineSettings,
    /// The store of experts.
    pub store: StoreSettings,
    /// Guessed experts.
    pub guesses: GuessSettings,
    /// The link between the hosts.
    pub link: LinkSettings,
    /// Who runs which expert.
    pub placement: PlacementSettings,
    /// The host.
    pub host: HostSettings,
    /// A migration of the model's folder.
    pub migrate: MigrateSettings,
}

/// Who runs which expert: the lead those its disks hold, but for a share of them that the helper runs instead, spread evenly over
/// every layer's experts; the helper the rest. The helper's disks must hold what it runs.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct PlacementSettings {
    /// The share, from 0 to 1, of the experts the lead's disks hold that the helper runs.
    pub helper_share: f64,
}

/// How a model's arithmetic rounds.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Rounding {
    /// rheon's own: as seldom as the model's code, or less.
    Native,
    /// As the engine that runs are replayed from.
    Replay,
}

/// How the model runs.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ModelSettings {
    /// How its arithmetic rounds.
    pub profile: Rounding,
    /// Whether its extra layer guesses the token after each step's last.
    pub drafts: bool,
}

/// The settings' layers, beginning with the reference's tuning: a host's file and the caller's changes go after it.
pub fn layers() -> Layers {
    Layers::new().toml(REFERENCE)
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
    /// The folder, with `config.json` and the files of the experts this host has.
    pub dir: &'a Path,
    /// Its tensors. The lead's may lack the experts that the helper runs: the helper describes them.
    pub tensors: &'a T,
}

/// A model's settings, as a host reads them before it builds anything of the model.
struct Settled {
    /// As `config.json` has them, for comparing with the other host's.
    read: Config,
    /// With the host's rounding.
    config: Config,
    format: Affine,
    /// What both hosts must share, but `read`.
    shared: serde_json::Value,
    /// `config.json` as it is.
    whole: serde_json::Value,
}

/// The model's settings in `folder`, as `settings` say.
fn settled<T>(folder: &Folder<'_, T>, settings: &Settings) -> Result<Settled> {
    let document = fs::read_to_string(folder.dir.join("config.json")).map_err(failed)?;
    let whole: serde_json::Value = serde_json::from_str(&document).map_err(failed)?;
    let read: Config = serde_json::from_str(&document).map_err(failed)?;
    let config = read.clone().with_profile(match settings.model.profile {
        Rounding::Native => Profile::Native,
        Rounding::Replay => Profile::Replay,
    });
    let format: Affine = serde_json::from_value(whole["quantization"].clone()).map_err(failed)?;
    let model = serde_json::to_value(&settings.model).map_err(failed)?;
    let shared = serde_json::json!({"quantization": whole["quantization"], "model": model});
    Ok(Settled {
        read,
        config,
        format,
        shared,
        whole,
    })
}

/// What a host runs everything on, and keeps while it runs.
struct Host {
    backend: Arc<Backend>,
    _awake: Option<Awake>,
    config: Config,
    format: Affine,
    catalog: Arc<ExpertCatalog<Experts>>,
    store: Arc<Store>,
    /// Last, so that if it isn't saved before, it saves what the rest let go of.
    saved: Option<metal::Saved>,
}

impl Host {
    /// Saves the store's recording, if it records.
    fn save(&self) -> Result<()> {
        self.saved.as_ref().map_or(Ok(()), metal::Saved::save)
    }
}

/// The backend, the catalog of the experts that `tensors` holds or describes, and the store of those that the folder's disks hold, as
/// `settings` say.
fn host<T: TensorSource>(
    folder: &Folder<'_, T>,
    settings: &Settings,
    (settled, (backend, awake)): (Settled, (Arc<Backend>, Option<Awake>)),
    tensors: &impl TensorSource,
) -> Result<Host> {
    let Settled { config, format, .. } = settled;
    let catalog = Arc::new(rheon_arch_glm5::catalog::<Experts>(
        &config, &format, tensors,
    )?);
    let disks = metal::disks(
        Arc::clone(&catalog),
        folder.dir,
        &Stacks::default(),
        &settings.store,
    )?;
    let store = metal::store(&backend, disks, &settings.store)?;
    let saved = metal::saved(&store, &settings.store);
    Ok(Host {
        backend,
        _awake: awake,
        config,
        format,
        catalog,
        store: Arc::new(store),
        saved,
    })
}

/// Fails unless the backend reads every expert that `rank` runs by `placement`, the extra layer's if it guesses, with each choice of
/// weights the profile may make for them.
fn reads(
    host: &Host,
    (placement, rank): (&Placement, u16),
    settings: &ModelSettings,
) -> Result<()> {
    let layers = host.config.layers.len();
    let runs = |key: &ExpertKey| usize::from(key.layer) < layers || settings.drafts;
    let keys = placement.keys_of(rank).filter(runs);
    metal::reads(&host.backend, &host.catalog, keys, &host.config)
}

/// The guesser of the experts that `rank` runs by `placement`, as `settings` say: none if they guess nothing. Its routers rank as the
/// model's route does: a sigmoid of `f32` logits, then the best with the correction bias.
fn guesser<T: TensorSource>(
    host: &Host,
    tensors: &T,
    (placement, rank): (&Placement, u16),
    settings: &GuessSettings,
) -> Result<Guesser> {
    let gates = || {
        let routers = rheon_arch_glm5::routers(&host.config, tensors)?;
        (routers.into_iter())
            .map(|(layer, router)| {
                let experts = router.bias.len();
                let gate =
                    Gate::<Sigmoid, Best>::new(router.weight, experts, DType::F32, router.bias)?;
                Ok((layer, gate))
            })
            .collect()
    };
    let top = host.config.router.top;
    metal::guesser(&host.store, gates, (placement, rank), settings, top)
}

/// The model, with its extra layer if `settings` say.
fn model<T: TensorSource>(host: &Host, tensors: &T, settings: &ModelSettings) -> Result<Model> {
    let coverage = Coverage::default();
    let model = Glm5::load(
        Arc::clone(&host.backend),
        host.config.clone(),
        &host.format,
        tensors,
        Arc::clone(&host.catalog),
        Arc::clone(&host.store),
        &coverage,
    )?;
    if settings.drafts {
        model.with_drafts(&host.format, tensors, &coverage)
    } else {
        Ok(model)
    }
}

/// The rank that routes, on the host whose disks hold some experts.
pub struct Lead {
    routing: Routing<Backend, Model, Link, Store, Guesser, Landing, Slot>,
    /// How the link's exchanges went, as they go on and once it has ended.
    counts: Option<Arc<Counts>>,
    guesses: Guesser,
    host: Host,
}

/// Puts the lead together: the model's settings from its folder first; then the link to the helper that `connect` makes from the
/// link's slots; then, once the hosts agree that they run the same model, the experts this host's folder lacks as the helper describes
/// them, everything this host runs, and the engine. Each expert is run here if this host's disks hold it, else on the helper. A failure
/// once connected stops the link, so the helper returns too.
pub fn lead<T: TensorSource>(
    folder: &Folder<'_, T>,
    settings: &Settings,
    connect: impl FnOnce(Linking<'_>) -> Result<Link>,
) -> Result<Lead> {
    let settled = settled(folder, settings)?;
    // Before the link, whose small channel may use its memory.
    let made = metal::backend(&settings.store, &settings.host)?;
    let link = Arc::new(connect(settings.link.linking(&made.0))?);
    let built = lead_on(folder, settings, (settled, made), &link);
    match built {
        Ok(lead) => Ok(lead),
        Err(error) => give_up(
            [link],
            |link| link.close(Some(Instant::now() + CLOSING)),
            error,
        ),
    }
}

/// The lead, over `link`, once connected.
fn lead_on<T: TensorSource>(
    folder: &Folder<'_, T>,
    settings: &Settings,
    (settled, made): (Settled, (Arc<Backend>, Option<Awake>)),
    link: &Arc<Link>,
) -> Result<Lead> {
    rheon_parallel_expert::agree(&**link, &metal::agreement(&settled.whole, &settled.shared))?;
    let names = rheon_arch_glm5::expert_names::<Experts>(&settled.config)?;
    let described =
        rheon_parallel_expert::described(&**link, &settled.format, folder.tensors, &names)?;
    let host = host(
        folder,
        settings,
        (settled, made),
        &Layered(folder.tensors, described),
    )?;
    let disks = host.store.reader();
    let layers = (host.catalog.layers()).map(|(layer, experts)| (layer, experts.count()));
    let share = settings.placement.helper_share;
    let owner = |key: ExpertKey| u16::from(!disks.has(key) || in_share(key, share));
    let placement = Placement::by_rule(0, layers.collect::<Vec<_>>(), owner);
    reads(&host, (&placement, 0), &settings.model)?;
    let guesses = guesser(&host, folder.tensors, (&placement, 0), &settings.guesses)?;
    let model = model(&host, folder.tensors, &settings.model)?;
    let (config, state) = (model.config().clone(), model.state()?);
    let queue = host.backend.new_queue()?;
    let links = BTreeMap::from([(1, Arc::clone(link))]);
    let (engine, slot) = engine_settings(&settings.engine, folder.dir)?;
    let parts = (placement, links, Arc::clone(&host.store), guesses.clone());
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
        guesses,
        host,
    })
}

impl Lead {
    /// The store's recording, if it records: for marking where decoding starts.
    pub fn recording(&self) -> Option<Arc<Recording>> {
        self.host.store.recording().cloned()
    }

    /// This host's store's room: its slots, and bytes of each.
    pub fn room(&self) -> [usize; 2] {
        [self.host.store.slots(), self.host.store.slot_bytes()]
    }

    /// Bytes this host's store read from each source, in the order of `store.sources`.
    pub fn read(&self) -> Vec<u64> {
        self.host.store.reader().bytes()
    }

    /// This host's store's reads from each source, by how, in the order of `store.sources`.
    pub fn reads(&self) -> Vec<Reads> {
        self.host.store.reader().reads_by_source()
    }

    /// The engine.
    pub const fn engine(&mut self) -> &mut Leading {
        self.routing.engine()
    }

    /// Where the exchanges spent their time, as they go on.
    pub fn marks(&self) -> &Marks {
        self.routing.marks()
    }

    /// How many experts it guessed, and how many of them weren't loaded yet; none if it doesn't guess.
    pub fn guessed(&self) -> Option<[u64; 2]> {
        guessed(self.guesses.as_ref())
    }

    /// What its guesser measured, if `guesses.measure` is set.
    pub fn accuracy(&self) -> Accuracy {
        (self.guesses.as_ref()).map_or_else(Accuracy::new, |guesses| guesses.accuracy())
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
        let Self {
            routing,
            guesses,
            host,
            ..
        } = self;
        let finished = routing.finish(outcome, close);
        // What the engine and the guesser held is let go of before the recording is saved.
        drop(guesses);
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
    /// How many experts it guessed, and how many of them weren't loaded yet.
    pub guessed: Option<[u64; 2]>,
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
    let names = rheon_arch_glm5::expert_names::<Experts>(&settled.config)?;
    let made = metal::backend(&settings.store, &settings.host)?;
    let host = host(folder, settings, (settled, made), folder.tensors)?;
    let queue = host.backend.new_queue()?;
    let link = connect(settings.link.linking(&host.backend))?;
    let marks = Marks::default();
    let disks = host.store.reader();
    // Ready once its disks hold every expert that the placement gives it.
    let ready = |placement: &Placement| {
        metal::holds(placement, 1, |key| disks.has(key))?;
        reads(&host, (placement, 1), &settings.model)
    };
    let answers = FromCatalog {
        catalog: &*host.catalog,
        names: &names,
        tensors: folder.tensors,
        agree: |theirs: &[u8]| metal::check(theirs, &read, &shared, &[]),
        ready,
    };
    let guesses =
        |placement: &Placement| guesser(&host, folder.tensors, (placement, 1), &settings.guesses);
    let served = serving::<Landing, _, _, _, _, _>(
        &link,
        (&*host.backend, &queue),
        (&*host.catalog, &*host.store),
        answers,
        guesses,
        Some(&marks),
    );
    let counts = link.counts();
    let closed = link.close(Some(Instant::now() + CLOSING));
    let in_place = counts.map_or(0, |counts| counts.in_place.load(Ordering::Relaxed));
    let (answered, guesses) = served?;
    closed?;
    let made = guessed(guesses.as_ref());
    drop(guesses);
    host.save()?;
    Ok(Served {
        answered,
        marks: marks.means(),
        layers: marks.layers(),
        guessed: made,
        read: host.store.reader().bytes(),
        reads: host.store.reader().reads_by_source(),
        in_place,
        room: [host.store.slots(), host.store.slot_bytes()],
    })
}

/// One host alone, with every expert.
pub struct Single {
    routing: Routing<Backend, Model, Link, Store, Guesser, Copied, Slot>,
    guesses: Guesser,
    host: Host,
}

impl Single {
    /// The engine.
    pub const fn engine(&mut self) -> &mut Alone {
        self.routing.engine()
    }

    /// Of each layer's experts, how many were loaded already when asked for, if it guesses.
    pub fn marks(&self) -> &Marks {
        self.routing.marks()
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
        self.host.store.recording().cloned()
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
}

/// The experts of a model's folder, as an engine holds them: the backend, their catalog and their store, which records only if
/// `settings.store.record` names a file. For a program that drives the store alone, such as a replay of a recording.
pub struct Stored {
    /// The backend.
    pub backend: Arc<Backend>,
    /// The experts' catalog.
    pub catalog: Arc<ExpertCatalog<Experts>>,
    /// Their store.
    pub store: Arc<Store>,
    /// Experts each token uses.
    pub per_token: usize,
    _host: Host,
}

/// Migrates `folder`'s model to `dest` as `settings.migrate` says: its experts laid out contiguously, and with `weights`, its other
/// weights and files too ([plan 32](../../../../docs/plans/32-aligned-reads.md#migrating)). `progress` hears where it is.
///
/// The catalog is built from this folder alone, so the folder must describe every expert, as a whole checkpoint does; a folder
/// holding only some, as a routing rank's may, would need the peer's descriptions, which only come over the link.
pub fn migrate<T: TensorSource>(
    folder: &Folder<'_, T>,
    settings: &Settings,
    dest: &Path,
    progress: Option<fn(Progress)>,
) -> Result<Manifest> {
    let Settled { config, format, .. } = settled(folder, settings)?;
    let catalog = Arc::new(rheon_arch_glm5::catalog::<Experts>(
        &config,
        &format,
        folder.tensors,
    )?);
    let stacks = Stacks::default();
    let writing = settings.migrate.writing(&catalog, &stacks, progress)?;
    contiguous::write(&catalog, folder.dir, &stacks, dest, &writing)
}

/// Reads everything of the contiguous copy at `dest` of `folder`'s experts, and the checkpoint's files, against its manifest.
pub fn verify_experts<T: TensorSource>(
    folder: &Folder<'_, T>,
    settings: &Settings,
    dest: &Path,
) -> Result<Manifest> {
    let Settled { config, format, .. } = settled(folder, settings)?;
    let catalog = Arc::new(rheon_arch_glm5::catalog::<Experts>(
        &config,
        &format,
        folder.tensors,
    )?);
    (settings.migrate).verify(dest, &catalog, folder.dir, &Stacks::default())
}

/// Builds the experts of `folder`'s model as the engines do, with `settings`.
pub fn stored<T: TensorSource>(folder: &Folder<'_, T>, settings: &Settings) -> Result<Stored> {
    let settled = settled(folder, settings)?;
    let per_token = settled.config.router.top;
    let made = metal::backend(&settings.store, &settings.host)?;
    let host = host(folder, settings, (settled, made), folder.tensors)?;
    Ok(Stored {
        backend: Arc::clone(&host.backend),
        catalog: Arc::clone(&host.catalog),
        store: Arc::clone(&host.store),
        per_token,
        _host: host,
    })
}

/// Puts one host together, with every expert from its disks, guessing as `settings` say: one rank, with no links.
pub fn alone<T: TensorSource>(folder: &Folder<'_, T>, settings: &Settings) -> Result<Single> {
    let settled = settled(folder, settings)?;
    let made = metal::backend(&settings.store, &settings.host)?;
    let host = host(folder, settings, (settled, made), folder.tensors)?;
    let placement = metal::alone(&host.catalog);
    let disks = host.store.reader();
    metal::holds(&placement, 0, |key| disks.has(key))?;
    reads(&host, (&placement, 0), &settings.model)?;
    let guesses = guesser(&host, folder.tensors, (&placement, 0), &settings.guesses)?;
    let model = model(&host, folder.tensors, &settings.model)?;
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

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use super::*;

    #[test]
    fn the_reference_reads_with_a_hosts_room_and_nothing_left_over() {
        let read = settings(layers().set("store.gib", 40.into()).unwrap()).unwrap();
        assert!(read.unread.is_empty(), "{:?}", read.unread);
        assert_eq!(read.settings.guesses.ahead, [8, 6, 4, 2]);
        assert_eq!(read.settings.link.small_frames, Some([5, 9]));
        assert_eq!(read.settings.model.profile, Rounding::Native);
        // A host's room is its own: without it, nothing is read. A rounding that doesn't exist isn't either.
        assert!(settings(layers()).is_err());
        let other = layers().set("store.gib", 40.into()).unwrap();
        assert!(settings(other.change("model.profile=fast").unwrap()).is_err());
        // Copies are paletted unless the source's matrices are kept.
        assert_eq!(read.settings.migrate.encoding.as_deref(), Some("paletted"));
        let kept = layers().set("store.gib", 40.into()).unwrap();
        let kept = settings(kept.change("migrate.encoding=plain").unwrap()).unwrap();
        assert_eq!(kept.settings.migrate.encoding.as_deref(), Some("plain"));
        // The setting that `encoding` replaced is refused, naming it.
        let old = layers().set("store.gib", 40.into()).unwrap();
        let got = settings(old.change("migrate.palette=false").unwrap());
        assert_matches!(&got, Err(Error::InvalidConfig(m)) if m.contains("migrate.encoding"));
        // GPU times are written only where a host says.
        assert_eq!(read.settings.host.gpu_times, None);
        let timed = layers().set("store.gib", 40.into()).unwrap();
        let timed = settings(timed.set("host.gpu_times", "/a/file".into()).unwrap()).unwrap();
        assert_eq!(timed.settings.host.gpu_times, Some("/a/file".into()));
    }

    #[test]
    fn a_share_is_spread_over_every_layer() {
        let keys = |layer| (0..288).map(move |expert| ExpertKey { layer, expert });
        let moved = |layer, share| keys(layer).filter(|&key| in_share(key, share)).count();
        for layer in 0..48 {
            assert_eq!((moved(layer, 0.0), moved(layer, 1.0)), (0, 288));
            // A quarter of 288 is 72.
            assert!((50..=94).contains(&moved(layer, 0.25)), "{layer}");
        }
    }
}
