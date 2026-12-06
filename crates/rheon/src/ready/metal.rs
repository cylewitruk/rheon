//! What ready-made engines on Metal share: the settings of their engine, store of experts, guesses, link and host; the backend, the
//! store and the guesser they make of them; and how a share of experts is spread.

use std::{collections::BTreeMap, fs::File, io::BufWriter, path::PathBuf, sync::Arc};

use rheon_backend_metal::{Awake, Backend};
use rheon_core::{Error, ExpertCatalog, ExpertKey, Experts, Result};
use rheon_experts::{Faded, Fading, OnDemand, Recording};
use rheon_experts_ssd::Disks;
use rheon_layers_moe::{Pick, Score};
use rheon_parallel_expert::Placement;
use rheon_predict::{Far, Gate, Lookahead};
use rheon_transport_jaccl::{RdmaLink, Slots, Zero};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::{Value, json};

/// A store of experts read from a checkpoint's files past the system's cache, the least worth keeping dropped first.
pub type Store<X> = OnDemand<Backend, Disks<X>, Faded>;

/// A guesser of experts, if guesses are asked for.
pub type Guesser<X> = Option<Arc<Lookahead<Backend, Store<X>>>>;
/// A link to the other host, its small channel without copies.
pub type Link = rheon_transport_jaccl::Link<RdmaLink, Zero<Backend, RdmaLink>>;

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
    /// A file to save a recording of the store's calls and loads in, for replay: the host's. None records nothing.
    #[serde(default)]
    pub record: Option<PathBuf>,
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

    /// What a link is made of, on `backend`.
    pub const fn linking<'a>(&self, backend: &'a Arc<Backend>) -> Linking<'a> {
        Linking {
            slots: self.slots(),
            backend,
        }
    }
}

/// What a link to the other host is made of: its slots, and the backend whose memory its small channel's messages land in.
#[derive(Clone, Copy, Debug)]
pub struct Linking<'a> {
    /// The channels' slots.
    pub slots: Slots,
    /// The backend.
    pub backend: &'a Arc<Backend>,
}

impl Linking<'_> {
    /// The link over Thunderbolt RDMA, as JACCL's environment says, its small channel without copies; `asks` says whether this end
    /// sends requests.
    pub fn connect(self, asks: bool) -> Result<Link> {
        Link::connect_zero_copy(self.slots, asks, self.backend)
    }
}

/// The host.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct HostSettings {
    /// Whether the GPU is kept from sleeping between steps.
    pub awake: bool,
}

/// Whether rank `rank` has, by `has`, every expert that `placement` gives it; if not, the first it lacks is named.
pub fn holds(placement: &Placement, rank: u16, has: impl Fn(ExpertKey) -> bool) -> Result<()> {
    let lacked = placement.keys_of(rank).find(|&key| !has(key));
    lacked.map_or(Ok(()), |key| {
        Err(Error::InvalidConfig(format!(
            "{key:?} isn't on rank {rank}'s disks"
        )))
    })
}

/// Whether `key` falls in a share `share` of all experts, spread evenly.
pub fn in_share(key: ExpertKey, share: f64) -> bool {
    let mixed = u64::from(key.layer).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ u64::from(key.expert).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
    // The top bits are the best mixed; as a fraction of the whole range.
    #[expect(clippy::cast_precision_loss, reason = "a share needs no more")]
    let at = (mixed >> 11) as f64 / (1_u64 << 53) as f64;
    at < share
}

/// The guesser for `store` of the experts that `rank` runs by `placement`, with the routers that `gates` reads, as `settings` say,
/// measuring rows that pick `top` experts each: none if they guess nothing.
pub fn guesser<X: Experts, S: Score, P: Pick>(
    store: &Arc<Store<X>>,
    gates: impl FnOnce() -> Result<BTreeMap<u16, Gate<S, P>>>,
    (placement, rank): (&Placement, u16),
    settings: &GuessSettings,
    top: usize,
) -> Result<Guesser<X>> {
    if settings.ahead.is_empty() {
        return Ok(None);
    }
    let far = Far {
        counts: settings.ahead.clone(),
        every_row: settings.rows != GuessRows::First,
        per_row: settings.rows == GuessRows::Each,
        many: settings.many,
        keep_late: settings.keep_late,
        // Measured on the rank that routes, which sees every pick.
        measure: (settings.measure && rank == 0).then_some(top),
    };
    let placement = placement.clone();
    let owns = move |key| placement.owner(key) == rank;
    let guesses = Lookahead::new(Arc::clone(store), gates()?, far, owns)?;
    Ok(Some(Arc::new(guesses)))
}

/// How many experts a guesser guessed, and how many of them weren't loaded yet.
pub fn guessed<X: Experts>(
    guesses: Option<&Arc<Lookahead<Backend, Store<X>>>>,
) -> Option<[u64; 2]> {
    guesses.map(|guesses| guesses.counts())
}

/// Every expert of `catalog` on rank 0: one host alone.
pub fn alone<X: Experts>(catalog: &ExpertCatalog<X>) -> Placement {
    let layers = catalog
        .layers()
        .map(|(layer, experts)| (layer, experts.count()));
    Placement::by_rule(0, layers.collect::<Vec<_>>(), |_| 0)
}

pub fn failed(error: impl std::fmt::Display) -> Error {
    Error::InvalidConfig(error.to_string())
}

/// `count` units of `bytes` each, if that many fit.
pub fn bytes(count: usize, unit: usize) -> Result<usize> {
    count
        .checked_mul(unit)
        .ok_or_else(|| Error::InvalidConfig(format!("{count} of {unit} bytes")))
}

pub const fn engine_settings(settings: &EngineSettings) -> rheon_sched_single::Settings {
    rheon_sched_single::Settings {
        chunk: settings.chunk,
        picks_on_device: settings.picks_on_device,
        points: 8,
        ends: None,
    }
}

/// The backend, keeping freed memory as `store` says, and kept awake if `host` says.
pub fn backend(
    store: &StoreSettings,
    host: &HostSettings,
) -> Result<(Arc<Backend>, Option<Awake>)> {
    let backend = Arc::new(Backend::new()?);
    backend.keep_freed(bytes(store.keep_freed_mib, 1 << 20)?);
    let awake = host.awake.then(|| backend.keep_awake()).transpose()?;
    Ok((backend, awake))
}

/// The store of `catalog`'s experts that `disks` reads, as `settings` say.
pub fn store<X: Experts>(
    backend: &Arc<Backend>,
    catalog: &ExpertCatalog<X>,
    disks: Disks<X>,
    settings: &StoreSettings,
) -> Result<Store<X>> {
    // A catalog without experts has no room for any.
    let slots = match catalog.size() {
        0 => 0,
        size => u32::try_from(bytes(settings.gib, 1 << 30)? / size).map_err(failed)?,
    };
    let [fast, slow, weight] = settings.fading;
    let rule = Faded::new(Fading {
        half_lives: [fast, slow],
        weight,
    })?;
    let pieces = OnDemand::with_rule(Arc::clone(backend), slots, disks, rule)?
        .with_pieces(bytes(settings.piece_kb, 1024)?)
        .with_soonest(settings.soonest)
        .with_guessing(settings.guess_readers)
        .with_workers(settings.readers)
        .map_err(failed)?;
    let store = if settings.all_ready {
        pieces.with_all_ready()
    } else {
        pieces
    };
    Ok(match settings.record {
        Some(_) => store.with_recording(Recording::new()),
        None => store,
    })
}

/// A store's recording, saved to its file when this is dropped: after the engine, so that what it let go of is in it.
pub struct Saved {
    recording: Arc<Recording>,
    to: PathBuf,
}

impl Drop for Saved {
    fn drop(&mut self) {
        let saved =
            File::create(&self.to).and_then(|file| self.recording.write(BufWriter::new(file)));
        if let Err(error) = saved {
            eprintln!(
                "the store's recording wasn't saved to {}: {error}",
                self.to.display()
            );
        }
    }
}

/// What saves `store`'s recording, if `settings` asked for one.
pub fn saved<X: Experts>(store: &Store<X>, settings: &StoreSettings) -> Option<Saved> {
    let (recording, to) = store.recording().zip(settings.record.as_ref())?;
    Some(Saved {
        recording: Arc::clone(recording),
        to: to.clone(),
    })
}

/// What both ranks must share, as the rank that routes tells it: the model's settings as `config.json` has them, and `shared`, an
/// object of the settings both read alike.
pub fn agreement(config: &Value, shared: &Value) -> Vec<u8> {
    json!({"config": config, "shared": shared})
        .to_string()
        .into_bytes()
}

/// Checks `theirs`, as [`agreement`] wrote it, against this rank's own: the model's settings as it reads them, `config` (so that
/// formatting doesn't count), and each of `shared`'s settings. Fails naming the first part that differs.
pub fn check<C: DeserializeOwned + PartialEq>(
    theirs: &[u8],
    config: &C,
    shared: &Value,
) -> Result<()> {
    let theirs: Value = serde_json::from_slice(theirs).map_err(failed)?;
    let model = C::deserialize(&theirs["config"]).map_err(failed)?;
    if model != *config {
        return Err(Error::InvalidConfig(
            "the hosts' model settings differ".into(),
        ));
    }
    let (ours, theirs) = (shared.as_object(), theirs["shared"].as_object());
    let (Some(ours), Some(theirs)) = (ours, theirs) else {
        return Err(Error::InvalidConfig(
            "shared settings that can't be read".into(),
        ));
    };
    let keys = ours
        .keys()
        .chain(theirs.keys().filter(|key| !ours.contains_key(*key)));
    match keys
        .into_iter()
        .find(|key| ours.get(*key) != theirs.get(*key))
    {
        Some(key) => Err(Error::InvalidConfig(format!(
            "the hosts' {key} differ: {} here, {} there",
            ours.get(key).unwrap_or(&Value::Null),
            theirs.get(key).unwrap_or(&Value::Null)
        ))),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hosts_agree_on_the_model_as_read_and_name_what_differs() {
        let config = json!({"hidden": 8, "layers": [1, 2]});
        let shared = json!({"model": {"profile": "native"}, "quantization": {"bits": 4}});
        // The same, however written.
        let theirs = agreement(&json!({"layers": [1, 2], "hidden": 8}), &shared);
        check(&theirs, &config, &shared).unwrap();
        let other = agreement(&json!({"hidden": 16, "layers": [1, 2]}), &shared);
        let error = check(&other, &config, &shared).unwrap_err().to_string();
        assert!(error.contains("model settings"), "{error}");
        let other = agreement(
            &config,
            &json!({"model": {"profile": "replay"}, "quantization": {"bits": 4}}),
        );
        let error = check(&other, &config, &shared).unwrap_err().to_string();
        assert!(error.contains("model differ"), "{error}");
        let more = agreement(
            &config,
            &json!({"model": {"profile": "native"}, "quantization": {"bits": 4}, "x": 1}),
        );
        let error = check(&more, &config, &shared).unwrap_err().to_string();
        assert!(error.contains("x differ"), "{error}");
        assert!(check(b"not json", &config, &shared).is_err());
    }

    #[test]
    fn a_rank_lacks_what_the_placement_gives_it_from_layers_it_never_had() {
        // The routing rank has a layer 9 the serving rank lacks, and gives it one of its experts.
        let placement = Placement::by_rule(0, [(3, 4), (9, 2)], |key| u16::from(key.expert == 1));
        let has = |key: ExpertKey| key.layer == 3;
        let error = holds(&placement, 1, has).unwrap_err().to_string();
        assert!(error.contains("layer: 9"), "{error}");
        holds(&placement, 1, |_| true).unwrap();
        holds(&placement, 0, |key| key.expert != 1).unwrap();
    }
}
