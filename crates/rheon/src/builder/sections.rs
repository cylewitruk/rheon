//! The sections of the settings, each with its defaults and read by the part it belongs to: how an engine reads and picks, its store
//! of experts, what reads them and what is kept, what is loaded before a host starts, guessed experts, n-gram tables, the link between
//! hosts, who runs which expert, how ranks are held to each other, and the host; and those that a build reads, together.

use std::{
    path::{Path, PathBuf},
    result,
};

use rheon_cluster::DeviceId;
use rheon_core::{
    Result,
    prepare::{Prepare, bytes},
};
use rheon_experts_ssd::Reading;
use rheon_settings::{self as settings, Section, Sections, Settings};
use serde::{
    Deserialize, Deserializer, Serialize,
    de::{self, IgnoredAny},
};

use super::{
    BuildError, BuildResult,
    family::{DiskTables, Model, OptionsOf},
};
use crate::migrate;

/// What the build of dense model `M` on backend `B` reads of the settings.
pub struct DenseSettings<B: Prepare, M: Model> {
    /// The family's options.
    pub options: OptionsOf<M>,
    /// The engine.
    pub engine: EngineSettings,
    /// The tables, for a model whose type may have them ([`Model::TABLES`]).
    pub tables: Option<TableSettings>,
    /// The backend's.
    pub backend: B::Settings,
}

impl<B: Prepare, M: Model> DenseSettings<B, M> {
    /// Reads them, the backend's as they are for `device`, refusing settings that are gone, naming what replaced them.
    pub fn read(settings: &mut Settings, device: &DeviceId) -> BuildResult<Self> {
        migrate::check_replaced(settings)?;
        let options = M::options(settings)?;
        let ComposedSettings {
            engine,
            tables,
            backend,
        } = ComposedSettings::<B>::sections(settings, device, M::TABLES)?;
        Ok(Self {
            options,
            engine,
            tables,
            backend,
        })
    }
}

/// What the build of a model without experts on backend `B` reads of the settings beside a family's options: all that a model
/// composed in code reads.
pub struct ComposedSettings<B: Prepare> {
    /// The engine.
    pub engine: EngineSettings,
    /// The tables, for a model whose type may have them.
    pub tables: Option<TableSettings>,
    /// The backend's.
    pub backend: B::Settings,
}

impl<B: Prepare> ComposedSettings<B> {
    /// Reads them, the backend's as they are for `device` and the tables' if `tables`, refusing settings that are gone, naming what replaced them.
    pub fn read(settings: &mut Settings, device: &DeviceId, tables: bool) -> BuildResult<Self> {
        migrate::check_replaced(settings)?;
        Self::sections(settings, device, tables)
    }

    /// Reads their sections alone.
    fn sections(settings: &mut Settings, device: &DeviceId, tables: bool) -> BuildResult<Self> {
        Ok(Self {
            engine: settings.section()?,
            tables: read_tables(settings, tables)?,
            backend: of_device::<B>(settings, device, false)?,
        })
    }
}

/// What the build of a model composed in code, with routed experts, on backend `B` reads of the settings: the engine's, the tables',
/// the builder's own, the backend's, and `P`, what the parts it is made of read. A family's model reads its options beside them
/// ([`RoutedSettings`]).
pub struct ComposedRoutedSettings<B: Prepare, P> {
    /// The engine.
    pub engine: EngineSettings,
    /// The builder's own.
    pub build: BuildSettings,
    /// The tables, for a model whose type may have them.
    pub tables: Option<TableSettings>,
    /// Its parts', each its own.
    pub parts: P,
    /// The backend's.
    pub backend: B::Settings,
}

impl<B: Prepare, P: Parts> ComposedRoutedSettings<B, P> {
    /// Reads them, the backend's as they are for `device` and the tables' if `tables`, refusing settings that are gone, naming what replaced them.
    pub fn read(settings: &mut Settings, device: &DeviceId, tables: bool) -> BuildResult<Self> {
        migrate::check_replaced(settings)?;
        Self::sections(settings, device, tables)
    }

    /// Reads their sections alone.
    fn sections(settings: &mut Settings, device: &DeviceId, tables: bool) -> BuildResult<Self> {
        Ok(Self {
            engine: settings.section()?,
            build: settings.section()?,
            tables: read_tables(settings, tables)?,
            parts: P::read(settings, device)?,
            backend: of_device::<B>(settings, device, true)?,
        })
    }
}

/// What the build of model `M`, with routed experts, on backend `B` reads of the settings: what no part of it owns, and `P`, what the
/// parts it is made of read.
pub struct RoutedSettings<B: Prepare, M: Model, P = EveryPart> {
    /// The family's options.
    pub options: OptionsOf<M>,
    /// The engine.
    pub engine: EngineSettings,
    /// The builder's own.
    pub build: BuildSettings,
    /// The tables, for a model whose type may have them ([`Model::TABLES`]).
    pub tables: Option<TableSettings>,
    /// Its parts', each its own.
    pub parts: P,
    /// The backend's.
    pub backend: B::Settings,
}

impl<B: Prepare, M: Model, P: Parts> RoutedSettings<B, M, P> {
    /// Reads them, the backend's as they are for `device`, refusing settings that are gone, naming what replaced them.
    pub fn read(settings: &mut Settings, device: &DeviceId) -> BuildResult<Self> {
        migrate::check_replaced(settings)?;
        let options = M::options(settings)?;
        let ComposedRoutedSettings {
            engine,
            build,
            tables,
            parts,
            backend,
        } = ComposedRoutedSettings::<B, P>::sections(settings, device, M::TABLES)?;
        Ok(Self {
            options,
            engine,
            build,
            tables,
            parts,
            backend,
        })
    }
}

/// What backend `B` reads of the settings, for a model with routed experts if `experts`: the host's, with those that `device` has of its own,
/// at `devices.{its name}`, over them.
pub fn of_device<B: Prepare>(
    settings: &mut Settings,
    device: &DeviceId,
    experts: bool,
) -> settings::Result<B::Settings> {
    settings.over("devices", &device.name(), |settings| {
        B::settings(settings, experts)
    })
}

/// The `tables` section, if `tables`; else none, and the section stays unread.
fn read_tables(settings: &mut Settings, tables: bool) -> BuildResult<Option<TableSettings>> {
    (tables.then(|| settings.section()))
        .transpose()
        .map_err(BuildError::Settings)
}

/// What the parts of an engine read of the settings, on the device that runs them.
pub trait Parts: Sized {
    /// Reads it.
    fn read(settings: &mut Settings, device: &DeviceId) -> settings::Result<Self>;
}

/// What a device's own parts read, such as its store: as [`Sections`], those that the device has of its own over the host's.
pub struct Own<P>(pub P);

impl<P: Sections> Parts for Own<P> {
    fn read(settings: &mut Settings, device: &DeviceId) -> settings::Result<Self> {
        settings.over("devices", &device.name(), P::read).map(Self)
    }
}

/// What the parts that a builder takes unless told otherwise read, whatever a rank's role, but for a store whose maker reads `S`: for who
/// reads one file of settings that serves every role.
#[derive(Clone, Debug)]
pub struct EveryPart<S = CacheSettings> {
    /// What makes the store.
    pub store: S,
    /// What makes the guesser.
    pub guesses: GuessSettings,
    /// The link between the hosts.
    pub link: LinkSettings,
    /// What assigns experts.
    pub placement: PlacementSettings,
}

impl<S: Sections> Parts for EveryPart<S> {
    fn read(settings: &mut Settings, device: &DeviceId) -> settings::Result<Self> {
        let Own((store, guesses)) = Parts::read(settings, device)?;
        Ok(Self {
            store,
            guesses,
            link: settings.section()?,
            placement: settings.section()?,
        })
    }
}

/// What a [`Cache`](super::store::Cache) reads, whose layout reads `L`, whose eviction reads `E`, whose reader reads `R`, and whose loading
/// strategy reads `S`.
#[derive(Clone, Debug)]
pub struct CacheSettings<
    L = RoomSettings,
    E = FadingSettings,
    R = SourceSettings,
    S = OnDemandSettings,
> {
    /// The room of its slots.
    pub layout: L,
    /// Its own.
    pub store: StoreSettings,
    /// What reads the experts.
    pub reader: R,
    /// What is evicted.
    pub eviction: E,
    /// Whether its experts stay.
    pub stay: StaySettings,
    /// How they are loaded.
    pub loading: S,
}

impl<L: Sections, E: Sections, R: Sections, S: Sections> Sections for CacheSettings<L, E, R, S> {
    fn read(settings: &mut Settings) -> settings::Result<Self> {
        Ok(Self {
            layout: L::read(settings)?,
            store: settings.section()?,
            reader: R::read(settings)?,
            eviction: E::read(settings)?,
            stay: settings.section()?,
            loading: S::read(settings)?,
        })
    }
}

/// What [`OnDemand`](super::store::OnDemand) reads.
#[derive(Clone, Debug)]
pub struct OnDemandSettings {
    /// How its threads read.
    pub reads: ReadSettings,
    /// What is loaded first.
    pub load: LoadSettings,
}

impl Sections for OnDemandSettings {
    fn read(settings: &mut Settings) -> settings::Result<Self> {
        Ok(Self {
            reads: settings.section()?,
            load: settings.section()?,
        })
    }
}

/// How the engine reads and picks.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(default)]
pub struct EngineSettings {
    /// Tokens a step of a prompt reads at most.
    pub chunk: usize,
    /// Whether the device picks each row's best token.
    pub picks_on_device: bool,
    /// Whether the device chooses sampled and penalized picks, where it can.
    pub choose_on_device: bool,
}

impl Default for EngineSettings {
    fn default() -> Self {
        Self {
            chunk: 512,
            picks_on_device: false,
            choose_on_device: false,
        }
    }
}

impl Section for EngineSettings {
    const NAME: &'static str = "engine";
}

/// What the builder holds a build to of its own.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(default)]
pub struct BuildSettings {
    /// How ranks are held to each other before they run together; every rank's must be the same.
    pub validation: Validation,
}

impl Section for BuildSettings {
    const NAME: &'static str = "build";
}

/// How ranks are held to each other before they run together. What keeps tensors safe (each held to its shape and format where it is
/// read, and experts described by another rank to the catalog) is checked at every level.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Validation {
    /// They agree on the model each runs, what it shares, the experts' arithmetic and how they are quantized.
    #[default]
    Strict,
    /// They compare nothing of the model: whoever runs them answers for it.
    Trust,
}

/// The room of a store of experts, for slots that a budget is divided into.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct RoomSettings {
    /// GiB of slots: the host's, so it has no default.
    pub gib: usize,
    /// Slots, exactly, in place of those `gib` holds: for measurements that compare stores of equal room. An arena gets as many bytes.
    /// None unless set.
    #[serde(default)]
    pub slots: Option<u32>,
}

/// Beside the store's own.
impl Section for RoomSettings {
    const NAME: &'static str = "store";
}

/// The store of experts, but for its room ([`RoomSettings`]), what reads them ([`SourceSettings`], [`ReadSettings`]) and what it evicts
/// ([`FadingSettings`]), which are beside it.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct StoreSettings {
    /// Whether every slot is kept ready.
    #[serde(default = "all_ready")]
    pub all_ready: bool,
    /// A file to save a recording of the store's calls and loads in, for replay: the host's. None records nothing.
    #[serde(default)]
    pub record: Option<PathBuf>,
}

const fn piece_kb() -> usize {
    512
}

const fn readers() -> usize {
    12
}

const fn all_ready() -> bool {
    true
}

impl Section for StoreSettings {
    const NAME: &'static str = "store";
}

/// How threads read experts that are loaded on demand.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ReadSettings {
    /// KiB a thread reads before it takes the most urgent piece; 0 reads whole tensors.
    #[serde(default = "piece_kb")]
    pub piece_kb: usize,
    /// Whether threads read the guess needed soonest first, rather than the oldest.
    #[serde(default)]
    pub soonest: bool,
    /// The most threads that read guesses at a time; 0 lets them all.
    #[serde(default)]
    pub guess_readers: usize,
    /// Threads that read.
    #[serde(default = "readers")]
    pub readers: usize,
}

/// Beside the store's own.
impl Section for ReadSettings {
    const NAME: &'static str = "store";
}

/// Where the slots of a cache lie, for one made [as the settings say](super::store::FromSettings), as `store.layout` names it, and what that
/// layout reads: `store.gib` is no more read for slots of a few sizes than `store.sizes` is for others.
#[derive(Clone, Debug)]
pub enum LayoutSettings {
    /// `equal`, as by default: each as large as the largest expert.
    Equal(RoomSettings),
    /// `arena`: each as large as its expert, for experts of unlike sizes.
    Arena(RoomSettings),
    /// `sized`: each of one of a few sizes, for experts of a few sizes.
    Sized(SizesSettings),
}

/// The names of the layouts.
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize)]
#[serde(rename_all = "kebab-case")]
enum Layout {
    #[default]
    Equal,
    Arena,
    Sized,
}

/// Beside the store's own.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(default)]
struct Named {
    layout: Layout,
}

impl Section for Named {
    const NAME: &'static str = "store";
}

impl Sections for LayoutSettings {
    fn read(settings: &mut Settings) -> settings::Result<Self> {
        Ok(match settings.section::<Named>()?.layout {
            Layout::Equal => Self::Equal(settings.section()?),
            Layout::Arena => Self::Arena(settings.section()?),
            Layout::Sized => Self::Sized(settings.section()?),
        })
    }
}

/// How many slots there are of each of a few sizes.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct SizesSettings {
    /// Each size, and how many: the host's, so it has no default.
    pub sizes: Vec<SlotsOf>,
}

/// Beside the store's own.
impl Section for SizesSettings {
    const NAME: &'static str = "store";
}

/// So many slots of one size.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SlotsOf {
    /// KiB of each.
    pub kib: usize,
    /// How many there are.
    pub slots: usize,
}

/// Where experts are read from.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(default)]
pub struct SourceSettings {
    /// The folders experts are read from, in that order: safetensors files, or contiguous copies. None named reads the engine's
    /// own folder of experts. The host's.
    pub sources: Vec<PathBuf>,
    /// Refused: `sources` took its place.
    #[serde(deserialize_with = "copies_are_gone")]
    pub copies: Option<()>,
    /// Whether an expert a source holds in one range is read as one, in pieces.
    pub whole_records: bool,
}

/// Fails for anything but null, naming what took the place of `store.copies`.
fn copies_are_gone<'de, D: Deserializer<'de>>(given: D) -> result::Result<Option<()>, D::Error> {
    match Option::<IgnoredAny>::deserialize(given)? {
        None => Ok(None),
        Some(_) => Err(de::Error::custom(
            "it is now store.sources: name the experts' folder first, then the copies",
        )),
    }
}

/// Beside the store's own.
impl Section for SourceSettings {
    const NAME: &'static str = "store";
}

/// How uses of experts fade, for what is kept by them.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(default)]
pub struct FadingSettings {
    /// The faster-forgetting rule: the fast and slow half-lives, in steps of a layer, and the slow one's weight.
    pub fading: [f64; 3],
}

impl Default for FadingSettings {
    fn default() -> Self {
        Self {
            fading: [8.0, 32.0, 0.2],
        }
    }
}

/// Beside the store's own.
impl Section for FadingSettings {
    const NAME: &'static str = "store";
}

/// What is loaded before a host starts.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(default)]
pub struct LoadSettings {
    /// Whether the experts this host runs are loaded first, as many as its store has room for, layer by layer.
    pub preload: bool,
}

impl Section for LoadSettings {
    const NAME: &'static str = "load";
}

/// Whether what is loaded stays.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(default)]
pub struct StaySettings {
    /// Whether layers whose experts are all loaded run from the route on the device, without landing, where the store has room for
    /// every expert the host runs, so that none of them is dropped; then it holds them for good. Elsewhere they land.
    pub stay: bool,
}

/// Beside what is loaded first.
impl Section for StaySettings {
    const NAME: &'static str = "load";
}

/// Guessed experts.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(default)]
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
    pub measure: bool,
}

impl Default for GuessSettings {
    fn default() -> Self {
        Self {
            ahead: Vec::new(),
            rows: GuessRows::Each,
            many: 128,
            keep_late: true,
            measure: false,
        }
    }
}

impl Section for GuessSettings {
    const NAME: &'static str = "guesses";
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

/// The tables that parts of a model read, such as n-grams': read by the builder for a model whose type may have them.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(default)]
pub struct TableSettings {
    /// Whether their rows are read from the files of the model's folder, rather than the tables read into memory. Unsaid, they are
    /// where there is a folder, and aren't where there is none; said, `true` is refused where there is none.
    pub on_disk: Option<bool>,
    /// KiB read around each row, aligned to its file.
    pub window_kb: usize,
    /// Threads that read.
    pub threads: usize,
    /// MiB of rows kept in memory.
    pub cache_mib: usize,
}

impl Default for TableSettings {
    fn default() -> Self {
        Self {
            on_disk: None,
            window_kb: 4,
            threads: 16,
            cache_mib: 512,
        }
    }
}

impl Section for TableSettings {
    const NAME: &'static str = "tables";
}

impl TableSettings {
    /// How rows are read from disk.
    pub fn reading(&self) -> Result<Reading> {
        Ok(Reading {
            window: bytes(self.window_kb, 1024)?,
            threads: self.threads,
            budget: bytes(self.cache_mib, 1 << 20)?,
        })
    }

    /// What opens the tables of a model whose tensors are in the folder `dir`, if they have one: their rows read from its files as
    /// these settings say, unless `on_disk` is `false`, or unsaid where there is no folder; then none, read into memory. Fails where
    /// `on_disk` is `true` and there is no folder.
    pub fn opener(&self, dir: Option<&Path>) -> BuildResult<DiskTables> {
        match (self.on_disk, dir) {
            (Some(false), _) | (None, None) => Ok(DiskTables::in_memory()),
            (Some(true) | None, Some(dir)) => Ok(DiskTables::reading(dir, self.reading()?)),
            (Some(true), None) => Err(BuildError::TablesWithoutFolder),
        }
    }
}

/// What opens the tables of a model whose tensors are in the folder `dir`, if they have one, as `tables` say ([`TableSettings::opener`]):
/// none, read into memory, without them, as for a model whose type has no tables.
pub fn opener(tables: Option<&TableSettings>, dir: Option<&Path>) -> BuildResult<DiskTables> {
    tables.map_or_else(|| Ok(DiskTables::in_memory()), |tables| tables.opener(dir))
}

/// The link between the hosts.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(default)]
pub struct LinkSettings {
    /// Frames of 4 KiB in each slot of the link for everything.
    pub large_frames: usize,
    /// The small link's, for requests and for replies, if there is one.
    pub small_frames: Option<[usize; 2]>,
    /// Frames of 4 KiB in each receive slot of a link over a routed set.
    pub routed_frames: usize,
    /// Whether a routed set measures every pair of its logical peers when it starts; every rank must say the same.
    pub measure: bool,
    /// On Linux, whether a routed set receives into memory the driver maps, and stages its sends there.
    pub mapped: [bool; 2],
    /// On Linux, the CPU a routed set's router runs on, if chosen.
    pub router_cpu: Option<usize>,
}

impl Default for LinkSettings {
    fn default() -> Self {
        Self {
            large_frames: 33,
            small_frames: Some([5, 9]),
            routed_frames: 17,
            measure: false,
            mapped: [false; 2],
            router_cpu: None,
        }
    }
}

impl Section for LinkSettings {
    const NAME: &'static str = "link";
}

/// How long hosts are waited for as an engine starts over several.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(default)]
pub struct ClusterSettings {
    /// Seconds within which every host has to have joined the one that leads.
    pub join_s: u64,
    /// Seconds within which this host's networks have to be connected, once it knows them.
    pub connect_s: u64,
}

impl Default for ClusterSettings {
    fn default() -> Self {
        Self {
            join_s: 300,
            connect_s: 300,
        }
    }
}

impl Section for ClusterSettings {
    const NAME: &'static str = "cluster";
}

/// Who runs which expert: the routing rank those its disks hold, but for a share of them that the serving ranks run instead, spread
/// evenly over every layer's experts; the serving ranks the rest, each those that its disks hold.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(default)]
pub struct PlacementSettings {
    /// The share, from 0 to 1, of the experts the routing rank's disks hold that the serving ranks run.
    pub helper_share: f64,
    /// Each rank's weight, by number, in the share it runs of the experts that several serving ranks hold; none, each the same. A rank
    /// without one, or with one that isn't a finite positive number, runs none of them unless no holder of one has a weight.
    pub weights: Vec<f64>,
    /// For [`ByUse`](super::placement::ByUse): a JSON file of how often each expert was picked, `[[layer, expert, count], …]`, as the
    /// report of a routing rank gives them (`picks_layer_expert_count`), for the layers of which another rank ran a part. None places
    /// as [`HelperShare`](super::placement::HelperShare) does.
    pub uses: Option<PathBuf>,
    /// For [`ByUse`](super::placement::ByUse): how many experts each rank, by number, is given for their use, at most; none for a rank not
    /// listed. The rest are placed as without counts, on any rank that holds them. Unless set, a [pool](super::ExpertPool)'s devices are each
    /// given as many as their stores have slots, and ranks over links none.
    pub rooms: Option<Vec<usize>>,
}

impl Section for PlacementSettings {
    const NAME: &'static str = "placement";
}

#[cfg(test)]
mod tests {
    use std::{assert_matches, path::Path};

    use super::BuildError;
    use rheon_settings::Layers;

    use super::{TableSettings, opener};

    /// Tables of a model whose tensors have a folder are read from its files unless the settings say otherwise; of one without, into
    /// memory, and said to be on disk, refused.
    #[test]
    fn tables_are_on_disk_where_there_is_a_folder_unless_said_otherwise() {
        let dir = Some(Path::new("model"));
        let said = |on_disk| TableSettings {
            on_disk,
            ..TableSettings::default()
        };
        let on_disk = |tables: TableSettings, dir| tables.opener(dir).unwrap().on_disk();

        // Unsaid, of no section or a partial one: where there are files.
        let mut partial = Layers::new()
            .change("tables.threads=2")
            .unwrap()
            .settings()
            .unwrap();
        let partial: TableSettings = partial.section().unwrap();
        assert_eq!((partial.on_disk, partial.threads), (None, 2));
        for unsaid in [said(None), partial] {
            assert!(on_disk(unsaid.clone(), dir));
            assert!(!on_disk(unsaid, None));
        }

        // `true`, refused without files; `false`, into memory.
        assert!(on_disk(said(Some(true)), dir));
        let refused = said(Some(true)).opener(None).map(drop);
        assert_matches!(refused, Err(BuildError::TablesWithoutFolder));
        assert!(!on_disk(said(Some(false)), dir));

        // A model whose type has no tables reads none of the settings, and opens none.
        assert!(!opener(None, dir).unwrap().on_disk());
    }
}
