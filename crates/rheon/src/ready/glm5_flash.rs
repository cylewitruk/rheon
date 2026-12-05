//! The first target: GLM-5.3-Flash on Metal, its experts read from the model's files past the system's cache, alone or split over
//! two hosts on Thunderbolt, guessing tokens and experts ahead. The reference's tuning is built in ([`layers`]); each host adds its
//! own paths and room.
//!
//! The lead's experts are those its disks hold; every other, the extra layer's included, runs on the helper.

use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, Instant},
};

use rheon_arch_glm5::{Config, Coverage, Glm5, Parts, Preset};
use rheon_backend_metal::{Awake, Backend, Queue};
use rheon_core::{Backend as _, Error, ExpertCatalog, ExpertKey, Profile, Result, TensorSource};
use rheon_experts::{Faded, Fading, OnDemand};
use rheon_experts_ssd::Disks;
use rheon_parallel_expert::{Marks, Placement};
use rheon_predict::{Accuracy, Far, Gate, Lookahead};
use rheon_quant_mlx::Affine;
use rheon_sched_single::Engine;
use rheon_settings::{Layers, Read};
use rheon_transport_jaccl::{Link, Slots};
use serde::{Deserialize, Serialize};

use super::{Routing, Split, routing, serving};

/// The reference's tuning, in TOML.
pub const REFERENCE: &str = include_str!("../../ready/glm5-flash.toml");

/// How long closing a link may take.
const CLOSING: Duration = Duration::from_secs(10);

/// The model's experts.
pub type Experts = <Preset<Affine> as Parts>::Experts;
/// Its store of experts.
pub type Store = OnDemand<Backend, Disks<Experts>, Faded>;
/// The model.
pub type Model = Glm5<Backend, Preset<Affine>, Arc<Store>>;
/// A guesser of experts, if guesses are asked for.
pub type Guesser = Option<Arc<Lookahead<Backend, Store>>>;
/// The engine of one host.
pub type Alone = Engine<Backend, Model, (), Queue>;
/// The lead's engine.
pub type Leading = Split<Backend, Model, Link, Store, Guesser>;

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
}

/// Who runs which expert: the lead those its disks hold, but for a share of them that the helper runs instead, spread evenly over
/// every layer's experts; the helper the rest. The helper's disks must hold what it runs.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct PlacementSettings {
    /// The share, from 0 to 1, of the experts the lead's disks hold that the helper runs.
    pub helper_share: f64,
}

/// Whether `key` falls in a share `share` of all experts, spread evenly.
fn in_share(key: ExpertKey, share: f64) -> bool {
    let mixed = u64::from(key.layer).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ u64::from(key.expert).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
    // The top bits are the best mixed; as a fraction of the whole range.
    #[expect(clippy::cast_precision_loss, reason = "a share needs no more")]
    let at = (mixed >> 11) as f64 / (1_u64 << 53) as f64;
    at < share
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

/// How the engine reads and picks.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct EngineSettings {
    /// Tokens a step of a prompt reads at most.
    pub chunk: usize,
    /// Whether the device picks each row's best token.
    pub picks_on_device: bool,
}

/// The store of experts.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct StoreSettings {
    /// GiB of slots: the host's.
    pub gib: usize,
    /// Folders with the same files on other disks: the host's.
    #[serde(default)]
    pub copies: Vec<PathBuf>,
    /// KiB a thread reads before it takes the most urgent piece; 0 reads whole tensors.
    pub piece_kb: usize,
    /// Whether threads read the guess needed soonest first, rather than the oldest.
    pub soonest: bool,
    /// The most threads that read guesses at a time; 0 lets them all.
    pub guess_readers: usize,
    /// Threads that read.
    pub readers: usize,
    /// Whether every slot is kept ready.
    pub all_ready: bool,
    /// MiB of freed memory kept for reuse.
    pub keep_freed_mib: usize,
    /// The faster-forgetting rule: the fast and slow half-lives, in steps of a layer, and the slow one's weight.
    pub fading: [f64; 3],
}

/// Guessed experts.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct GuessSettings {
    /// Experts guessed for each of the next layers; none guesses nothing.
    pub ahead: Vec<usize>,
    /// Which rows of a step are guessed from.
    pub rows: GuessRows,
    /// Rows from which a step asks for all of the next layer's experts instead.
    pub many: usize,
    /// Whether a guess that comes once its layer has asked is held until the next layer asks.
    pub keep_late: bool,
    /// Whether each row's best experts of the next layers are measured against what those layers pick.
    #[serde(default)]
    pub measure: bool,
}

/// Which rows of a step experts are guessed from, and how many for each.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum GuessRows {
    /// The first, with all of `ahead`'s counts.
    First,
    /// Every row, in turns, sharing `ahead`'s counts.
    Turns,
    /// Every row, in turns, each with `ahead`'s counts.
    Each,
}

/// The link between the hosts.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct LinkSettings {
    /// Frames of 4 KiB in each slot of the link for everything.
    pub large_frames: usize,
    /// The small link's, for requests and for replies, if there is one.
    pub small_frames: Option<[usize; 2]>,
}

impl LinkSettings {
    /// The link's slots.
    pub const fn slots(&self) -> Slots {
        Slots {
            large: self.large_frames,
            small: self.small_frames,
        }
    }
}

/// The host.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct HostSettings {
    /// Whether the GPU is kept from sleeping between steps.
    pub awake: bool,
}

/// The settings' layers, beginning with the reference's tuning: a host's file and the caller's changes go after it.
pub fn layers() -> Layers {
    Layers::new().toml(REFERENCE)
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
    /// The folder, with `config.json` and the files of the experts this host has.
    pub dir: &'a Path,
    /// Its tensors; for a folder that lacks some experts, with others of their layers standing in, for their sizes.
    pub tensors: &'a T,
}

/// What a host runs everything on, and keeps while it runs.
struct Host {
    backend: Arc<Backend>,
    _awake: Option<Awake>,
    config: Config,
    format: Affine,
    catalog: Arc<ExpertCatalog<Experts>>,
    store: Arc<Store>,
}

fn failed(error: impl std::fmt::Display) -> Error {
    Error::InvalidConfig(error.to_string())
}

/// `count` units of `bytes` each, if that many fit.
fn bytes(count: usize, unit: usize) -> Result<usize> {
    count
        .checked_mul(unit)
        .ok_or_else(|| Error::InvalidConfig(format!("{count} of {unit} bytes")))
}

/// The backend, the model's settings, its catalog and the store, as `settings` say.
fn host<T: TensorSource>(folder: &Folder<'_, T>, settings: &Settings) -> Result<Host> {
    let store = &settings.store;
    let backend = Arc::new(Backend::new()?);
    backend.keep_freed(bytes(store.keep_freed_mib, 1 << 20)?);
    let awake = settings
        .host
        .awake
        .then(|| backend.keep_awake())
        .transpose()?;
    let document = fs::read_to_string(folder.dir.join("config.json")).map_err(failed)?;
    let whole: serde_json::Value = serde_json::from_str(&document).map_err(failed)?;
    let config: Config = serde_json::from_str(&document).map_err(failed)?;
    let config = config.with_profile(match settings.model.profile {
        Rounding::Native => Profile::Native,
        Rounding::Replay => Profile::Replay,
    });
    let format: Affine = serde_json::from_value(whole["quantization"].clone()).map_err(failed)?;
    let catalog = Arc::new(rheon_arch_glm5::catalog::<Experts>(
        &config,
        &format,
        folder.tensors,
    )?);
    let disks = Disks::open(Arc::clone(&catalog), folder.dir, &store.copies)?;
    // A catalog without experts has no room for any.
    let slots = match catalog.size() {
        0 => 0,
        size => u32::try_from(bytes(store.gib, 1 << 30)? / size).map_err(failed)?,
    };
    let [fast, slow, weight] = store.fading;
    let rule = Faded::new(Fading {
        half_lives: [fast, slow],
        weight,
    })?;
    let pieces = OnDemand::with_rule(Arc::clone(&backend), slots, disks, rule)?
        .with_pieces(bytes(store.piece_kb, 1024)?)
        .with_soonest(store.soonest)
        .with_guessing(store.guess_readers)
        .with_workers(store.readers)
        .map_err(failed)?;
    let ready = if store.all_ready {
        pieces.with_all_ready()
    } else {
        pieces
    };
    Ok(Host {
        backend,
        _awake: awake,
        config,
        format,
        catalog,
        store: Arc::new(ready),
    })
}

/// The guesser of the experts that `rank` runs by `placement`, as `settings` say: none if they guess nothing.
fn guesser<T: TensorSource>(
    host: &Host,
    tensors: &T,
    (placement, rank): (&Placement, u16),
    settings: &GuessSettings,
) -> Result<Guesser> {
    if settings.ahead.is_empty() {
        return Ok(None);
    }
    let routers = rheon_arch_glm5::routers(&host.config, tensors)?;
    let gates = (routers.into_iter())
        .map(|(layer, router)| Ok((layer, Gate::new(router.weight, router.bias)?)))
        .collect::<Result<_>>()?;
    let far = Far {
        counts: settings.ahead.clone(),
        every_row: settings.rows != GuessRows::First,
        per_row: settings.rows == GuessRows::Each,
        many: settings.many,
        keep_late: settings.keep_late,
        // Measured on the rank that routes, which sees every pick.
        measure: (settings.measure && rank == 0).then_some(host.config.router.top),
    };
    let placement = placement.clone();
    let owns = move |key| placement.owner(key) == rank;
    let guesses = Lookahead::new(Arc::clone(&host.store), gates, far, owns)?;
    Ok(Some(Arc::new(guesses)))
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

const fn engine_settings(settings: &EngineSettings) -> rheon_sched_single::Settings {
    rheon_sched_single::Settings {
        chunk: settings.chunk,
        picks_on_device: settings.picks_on_device,
        points: 8,
        ends: None,
    }
}

/// How many experts a guesser guessed, and how many of them weren't loaded yet.
fn guessed(guesses: &Guesser) -> Option<[u64; 2]> {
    guesses.as_ref().map(|guesses| guesses.counts())
}

/// The rank that routes, on the host whose disks hold some experts.
pub struct Lead {
    routing: Routing<Backend, Model, Link, Store, Guesser>,
    guesses: Guesser,
    _host: Host,
}

/// Puts the lead together: everything this host runs first, then the link to the helper that `connect` makes from the link's
/// slots, then the engine. Each expert is run here if this host's disks hold it, else on the helper.
pub fn lead<T: TensorSource>(
    folder: &Folder<'_, T>,
    settings: &Settings,
    connect: impl FnOnce(Slots) -> Result<Link>,
) -> Result<Lead> {
    let host = host(folder, settings)?;
    let disks = host.store.reader();
    let layers = (host.catalog.layers()).map(|(layer, experts)| (layer, experts.count()));
    let share = settings.placement.helper_share;
    let owner = |key: ExpertKey| u16::from(!disks.has(key) || in_share(key, share));
    let placement = Placement::by_rule(0, layers.collect::<Vec<_>>(), owner);
    let guesses = guesser(&host, folder.tensors, (&placement, 0), &settings.guesses)?;
    let model = model(&host, folder.tensors, &settings.model)?;
    let (config, state) = (model.config().clone(), model.state()?);
    let queue = host.backend.new_queue()?;
    let links = BTreeMap::from([(1, Arc::new(connect(settings.link.slots())?))]);
    let routing = routing(
        Arc::clone(&host.backend),
        (model, config, state),
        queue,
        placement,
        links,
        Arc::clone(&host.store),
        guesses.clone(),
        engine_settings(&settings.engine),
    )?;
    Ok(Lead {
        routing,
        guesses,
        _host: host,
    })
}

impl Lead {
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
        guessed(&self.guesses)
    }

    /// What its guesser measured, if `guesses.measure` is set.
    pub fn accuracy(&self) -> Accuracy {
        (self.guesses.as_ref()).map_or_else(Accuracy::new, |guesses| guesses.accuracy())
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
    /// How many experts it guessed, and how many of them weren't loaded yet.
    pub guessed: Option<[u64; 2]>,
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
    let guesses =
        |placement: &Placement| guesser(&host, folder.tensors, (placement, 1), &settings.guesses);
    let served = serving(
        &link,
        (&*host.backend, &queue),
        (&*host.catalog, &*host.store),
        guesses,
        Some(&marks),
    );
    let closed = link.close(Some(Instant::now() + CLOSING));
    let (answered, guesses) = served?;
    closed?;
    Ok(Served {
        answered,
        marks: marks.means(),
        layers: marks.layers(),
        guessed: guessed(&guesses),
        read: host.store.reader().bytes(),
    })
}

/// One host alone, with every expert.
pub struct Single {
    engine: Alone,
    _host: Host,
}

impl Single {
    /// The engine.
    pub const fn engine(&mut self) -> &mut Alone {
        &mut self.engine
    }
}

/// Puts one host together, with every expert from its disks.
pub fn alone<T: TensorSource>(folder: &Folder<'_, T>, settings: &Settings) -> Result<Single> {
    let host = host(folder, settings)?;
    let model = model(&host, folder.tensors, &settings.model)?;
    let (config, state) = (model.config().clone(), model.state()?);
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
    Ok(Single {
        engine,
        _host: host,
    })
}

#[cfg(test)]
mod tests {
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
