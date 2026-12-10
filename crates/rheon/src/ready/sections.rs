//! The sections of the settings that every family's root shares: how its engine reads and picks, its store of experts, what is loaded
//! before a host starts, guessed experts, the link between hosts, who runs which expert, and the host.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

/// How the engine reads and picks.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct EngineSettings {
    /// Tokens a step of a prompt reads at most.
    pub chunk: usize,
    /// Whether the device picks each row's best token.
    pub picks_on_device: bool,
    /// Whether the device chooses sampled and penalized picks, where it can.
    pub choose_on_device: bool,
}

/// The store of experts.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct StoreSettings {
    /// GiB of slots: the host's.
    pub gib: usize,
    /// Slots, exactly, in place of those `gib` holds: for measurements that compare stores of equal room. None unless set.
    #[serde(default)]
    pub slots: Option<u32>,
    /// The folders experts are read from, in that order: safetensors files, or contiguous copies. None named reads the engine's
    /// own folder of experts. The host's.
    #[serde(default)]
    pub sources: Vec<PathBuf>,
    /// Refused: `sources` took its place.
    #[serde(default)]
    pub copies: Option<Vec<PathBuf>>,
    /// Whether an expert a source holds in one range is read as one, in pieces.
    pub whole_records: bool,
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
    /// A file to save a recording of the store's calls and loads in, for replay: the host's. None records nothing.
    #[serde(default)]
    pub record: Option<PathBuf>,
}

/// What is loaded before a host starts.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct LoadSettings {
    /// Whether the experts this host runs are loaded first, as many as its store has room for, layer by layer.
    pub preload: bool,
    /// Whether layers whose experts are all loaded run from the route on the device, without landing, where the store has room for
    /// every expert the host runs, so that none of them is dropped; then it holds them for good. Elsewhere they land.
    pub stay: bool,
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

/// Who runs which expert: the routing rank those its disks hold, but for a share of them that the serving rank runs instead, spread
/// evenly over every layer's experts; the serving rank the rest. The serving rank's disks must hold what it runs.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct PlacementSettings {
    /// The share, from 0 to 1, of the experts the routing rank's disks hold that the serving rank runs.
    pub helper_share: f64,
}

/// The host.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct HostSettings {
    /// Whether the GPU is kept from sleeping between steps.
    pub awake: bool,
    /// A file on this host to write every command buffer's times to, as it completes, for diagnostics; none writes nothing.
    #[serde(default)]
    pub gpu_times: Option<PathBuf>,
    /// Rows an expert from which a forward product decodes escaped weights first instead of reading them in place; none reads them in
    /// place. Measured per host class.
    #[serde(default)]
    pub escaped_decoded_from: Option<usize>,
}
