//! What ready-made engines on Metal share: the settings of their engine, store of experts, guesses, link and host; the backend, the
//! store and the guesser they make of them; and how a share of experts is spread.

use std::{
    collections::BTreeMap,
    fs::File,
    io::BufWriter,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

use rheon_backend_metal::{Awake, Backend};
use rheon_core::{
    Error, Expert as _, ExpertArithmetic, ExpertCatalog, ExpertKey, ExpertLayout, Experts,
    RecordArithmetic, Result,
};
use rheon_experts::{Faded, Fading, OnDemand, Reader as _, Recording, Stacks};
use rheon_experts_ssd::{Disks, Origin as _, Source, contiguous};
use rheon_layers_base::{OnDevice, Reads};
use rheon_layers_moe::{Pick, Score, check_reads};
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
    /// A file on this host to write every command buffer's times to, as it completes, for diagnostics; none writes nothing.
    #[serde(default)]
    pub gpu_times: Option<PathBuf>,
    /// Rows an expert from which a forward product decodes escaped weights first instead of reading them in place; none reads them in
    /// place. Measured per host class.
    #[serde(default)]
    pub escaped_decoded_from: Option<usize>,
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

/// Fails if a matrix of one of the experts of `catalog` that `keys` name, those a rank runs, is stored as no kernel of `backend`
/// reads, as stored or decoded, with the weights it may use, and the activations of the expert's layer: matrix `i` of a record with the
/// choice for it of each of the layer's choices that `arithmetic` gives. The first such is named, with the weights.
pub fn reads<X: Experts>(
    backend: &Backend,
    catalog: &ExpertCatalog<X>,
    keys: impl IntoIterator<Item = ExpertKey>,
    arithmetic: &impl ExpertArithmetic<X>,
) -> Result<()>
where
    Backend: Reads<ExpertLayout<X>>,
{
    let mut layers: BTreeMap<u16, Vec<RecordArithmetic>> = BTreeMap::new();
    for key in keys {
        let dtype = X::Kind::activations(catalog.layer(key.layer)?.params()).dtype;
        let records =
            (layers.entry(key.layer)).or_insert_with(|| arithmetic.expert_arithmetic(key.layer));
        let (layout, names) = (catalog.layout(key)?, catalog.matrices(key)?);
        for record in records.iter() {
            check_reads(backend, layout, dtype, record).map_err(|(at, e)| {
                let (name, matrix) = (&names[at], &layout.matrices()[at]);
                Error::InvalidConfig(format!(
                    "{name}, stored as {:?}, with {:?} weights and {dtype:?} activations: {e}",
                    matrix.layout,
                    record.at(at)
                ))
            })?;
        }
    }
    Ok(())
}

/// The disks the experts of `catalog` are read from, as `settings` name them: each of `sources` in turn, safetensors read with
/// `stacks`, each one's origin agreeing with that of `experts`, the engine's own folder of experts, and with every other's; or
/// `experts` alone if none are named.
pub fn disks<X: Experts>(
    catalog: Arc<ExpertCatalog<X>>,
    experts: &Path,
    stacks: &Stacks,
    settings: &StoreSettings,
) -> Result<Disks<X>> {
    if settings.copies.is_some() {
        return Err(Error::InvalidConfig(
            "store.copies is now store.sources: name the experts' folder first, then the copies"
                .into(),
        ));
    }
    let mut disks = Disks::new(catalog).whole_records(settings.whole_records);
    if settings.sources.is_empty() {
        return disks.with(Source::open(experts)?.stacked(stacks));
    }
    // Every source's origin agrees with the experts' folder's and every other's.
    let reference = Source::open(experts)?.stacked(stacks);
    let mut opened: Vec<Source> = Vec::with_capacity(settings.sources.len());
    for dir in &settings.sources {
        let source = Source::open(dir)?.stacked(stacks).of(&reference)?;
        for other in &opened {
            contiguous::agree(&source.origin()?, &other.origin()?, dir)?;
        }
        opened.push(source);
    }
    for source in opened {
        disks = disks.with(source)?;
    }
    Ok(disks)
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

/// Where a ready-made engine chooses: on the device if its settings say so.
pub type Slot = Option<OnDevice>;

/// The engine's settings: `settings`, eight saved points, and the end tokens of the checkpoint in `dir`; and where it chooses.
pub fn engine_settings(
    settings: &EngineSettings,
    dir: &Path,
) -> Result<(rheon_sched_single::Settings, Slot)> {
    let engine = rheon_sched_single::Settings {
        chunk: settings.chunk,
        picks_on_device: settings.picks_on_device,
        points: 8,
        ends: rheon_sample::checkpoint_ends(dir)?,
    };
    Ok((engine, settings.choose_on_device.then_some(OnDevice)))
}

/// The backend, keeping freed memory as `store` says, and kept awake if `host` says.
pub fn backend(
    store: &StoreSettings,
    host: &HostSettings,
) -> Result<(Arc<Backend>, Option<Awake>)> {
    let mut backend = Backend::new()?;
    backend = backend.with_escaped_decoded_from(host.escaped_decoded_from);
    if let Some(path) = &host.gpu_times {
        backend = backend.with_gpu_times(path)?;
    }
    let backend = Arc::new(backend);
    backend.keep_freed(bytes(store.keep_freed_mib, 1 << 20)?);
    let awake = host.awake.then(|| backend.keep_awake()).transpose()?;
    Ok((backend, awake))
}

/// The store of the experts that `disks` reads, as `settings` say: each slot as large as the largest record `disks` holds, and as
/// many as `settings.gib` holds of them, or `settings.slots`.
pub fn store<X: Experts>(
    backend: &Arc<Backend>,
    disks: Disks<X>,
    settings: &StoreSettings,
) -> Result<Store<X>> {
    // A host that holds no experts has no room for any.
    let slots = match (settings.slots, disks.size()) {
        (Some(slots), _) => slots,
        (None, 0) => 0,
        (None, size) => u32::try_from(bytes(settings.gib, 1 << 30)? / size).map_err(failed)?,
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

/// A store's recording, to be saved to its file once the engine has let go of what it held ([`Saved::save`]); if it isn't, it is
/// saved as well as it can be when this is dropped.
pub struct Saved {
    recording: Arc<Recording>,
    to: PathBuf,
    /// Whether [`Saved::save`] was called: then dropping it saves nothing, as what that call made of it stands.
    tried: AtomicBool,
}

/// How long saving waits for loads still under way to end.
const SETTLING: Duration = Duration::from_secs(10);

impl Saved {
    /// Saves the recording, once every load issued has ended: after the engine has let go of what it held.
    pub fn save(&self) -> Result<()> {
        self.tried.store(true, Ordering::Relaxed);
        if !self.recording.settled(SETTLING) {
            return Err(Error::Backend(format!(
                "loads were still under way after {SETTLING:?}; the recording isn't saved"
            )));
        }
        let file = File::create(&self.to).map_err(failed)?;
        self.recording.write(BufWriter::new(file)).map_err(failed)
    }
}

impl Drop for Saved {
    /// Saves what nobody tried to, as well as it can.
    fn drop(&mut self) {
        if self.tried.load(Ordering::Relaxed) {
            return;
        }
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
        tried: AtomicBool::new(false),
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
/// formatting doesn't count), and each of `shared`'s settings, a setting of `waived` that either host sends as `null` (it can't tell)
/// agreeing. Fails naming the first part that differs.
pub fn check<C: DeserializeOwned + PartialEq>(
    theirs: &[u8],
    config: &C,
    shared: &Value,
    waived: &[&str],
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
    let differ = |key: &&String| {
        let (a, b) = (ours.get(*key), theirs.get(*key));
        let unknown = waived.contains(&key.as_str())
            && a.zip(b).is_some_and(|(a, b)| a.is_null() || b.is_null());
        !unknown && a != b
    };
    match keys.into_iter().find(differ) {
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
    use std::{assert_matches, fs};

    use rheon_core::{
        DType,
        WeightArithmetic::{Fused, Rounded, Stored},
    };
    use rheon_experts_ssd::contiguous::{self, Writing};

    use super::*;
    use crate::migrate::fixture::{Folder, catalog};

    fn settings(sources: &[&Path], copies: bool) -> StoreSettings {
        serde_json::from_value(json!({
            "gib": 1, "piece_kb": 512, "soonest": false, "guess_readers": 0, "readers": 1, "all_ready": true,
            "keep_freed_mib": 0, "fading": [8.0, 32.0, 0.2], "whole_records": true,
            "sources": sources, "copies": copies.then_some(sources),
        }))
        .unwrap()
    }

    /// Expert 1 of two is paletted: products read it with any weights, decoded where they don't read it in place. Both need activations
    /// of their scales' type, which Metal reads.
    #[test]
    fn a_rank_runs_paletted_experts_with_any_weights_and_fails_for_scales_it_does_not_read() {
        let backend = Backend::new().unwrap();
        let catalog = fixture::experts(DType::BF16);
        let all = || fixture::KEYS;
        reads(
            &backend,
            &catalog,
            all(),
            &fixture::flat(&[Fused, Stored, Rounded]),
        )
        .unwrap();
        // Scales that Metal doesn't read, and scales of another type than the activations.
        for (scales, first) in [(DType::F16, "e0.gate"), (DType::F32, "e0.gate")] {
            let catalog = fixture::experts(scales);
            let got = reads(&backend, &catalog, all(), &fixture::flat(&[Fused]));
            let Err(Error::InvalidConfig(message)) = got else {
                panic!("{got:?}")
            };
            assert!(message.starts_with(first), "{scales:?}: {message}");
            let got = reads(
                &backend,
                &catalog,
                [fixture::KEYS[1]],
                &fixture::flat(&[Fused]),
            );
            assert_matches!(got, Err(Error::InvalidConfig(m)) if m.contains("Paletted"), "{scales:?}");
        }
    }

    /// Records of five matrices, the second and fourth plain and the others paletted, each with its own weights.
    #[test]
    fn records_of_both_kinds_run_with_their_own_choices() {
        let backend = Backend::new().unwrap();
        let matrices = ["gate", "bias_a", "up", "bias_b", "down"];
        let paletted = |name: &str| !name.contains("bias");
        let catalog = fixture::catalog_of::<fixture::Five>((), &matrices, DType::BF16, &paletted);
        let as_it_runs = fixture::Every(vec![[Fused, Stored, Rounded, Stored, Fused].into()]);
        reads(&backend, &catalog, fixture::KEYS, &as_it_runs).unwrap();
    }

    #[test]
    fn a_store_holds_what_its_budget_holds_or_exactly_its_slots() {
        let catalog = catalog();
        let experts = Folder::new("slots", false);
        let backend = Arc::new(Backend::new().unwrap());
        let held = catalog
            .layout(ExpertKey {
                layer: 0,
                expert: 0,
            })
            .unwrap()
            .size();
        for (slots, want) in [(None, 0), (Some(3), 3)] {
            let mut settings = settings(&[], false);
            (settings.gib, settings.slots) = (0, slots);
            let disks = disks(
                Arc::clone(&catalog),
                &experts.0,
                &Stacks::default(),
                &settings,
            )
            .unwrap();
            let store = store(&backend, disks, &settings).unwrap();
            assert_eq!(
                (store.slots(), store.slot_bytes()),
                (want, held),
                "{slots:?}"
            );
        }
    }

    #[test]
    fn sources_are_read_as_named_and_checked_as_copies_of_the_experts_folder() {
        let catalog = catalog();
        let experts = Folder::new("experts", false);
        let beside = Folder::new("beside", false);
        let copy = beside.0.join("copy");
        contiguous::write(
            &catalog,
            &experts.0,
            &Stacks::default(),
            &copy,
            &Writing::default(),
        )
        .unwrap();
        let plain = Folder::new("plain", false);
        // None named: the experts' folder alone. Then the copy alone, then both.
        for (named, count) in [
            (vec![], 1),
            (vec![copy.as_path()], 1),
            (vec![&experts.0, copy.as_path()], 2),
            (vec![&plain.0], 1),
        ] {
            let disks = disks(
                Arc::clone(&catalog),
                &experts.0,
                &Stacks::default(),
                &settings(&named, false),
            )
            .unwrap();
            assert!(disks.has(ExpertKey {
                layer: 0,
                expert: 1
            }));
            assert_eq!(disks.bytes().len(), count, "{named:?}");
        }
        // A plain folder or a copy of another checkpoint isn't a copy of the experts' folder.
        let other = Folder::new("other", true);
        let other_copy = beside.0.join("other-copy");
        contiguous::write(
            &catalog,
            &other.0,
            &Stacks::default(),
            &other_copy,
            &Writing::default(),
        )
        .unwrap();
        for named in [&other.0, &other_copy] {
            let got = disks(
                Arc::clone(&catalog),
                &experts.0,
                &Stacks::default(),
                &settings(&[named], false),
            );
            assert_matches!(got, Err(Error::InvalidConfig(_)), "{named:?}");
        }
        // The experts' folder is opened as what it is, named or not: a manifest there that can't be read fails.
        fs::write(experts.0.join(contiguous::MANIFEST), b"not json").unwrap();
        for named in [vec![], vec![experts.0.as_path()]] {
            let got = disks(
                Arc::clone(&catalog),
                &experts.0,
                &Stacks::default(),
                &settings(&named, false),
            );
            assert!(got.is_err(), "{named:?}");
        }
        fs::remove_file(experts.0.join(contiguous::MANIFEST)).unwrap();
        // Two sources that agree with the experts' folder, sharing none of its file names, but not with each other.
        let (one, two) = (Folder::new("one", false), Folder::new("two", true));
        for folder in [&one, &two] {
            fs::rename(
                folder.0.join("a.safetensors"),
                folder.0.join("x.safetensors"),
            )
            .unwrap();
        }
        for named in [vec![one.0.as_path()], vec![two.0.as_path()]] {
            disks(
                Arc::clone(&catalog),
                &experts.0,
                &Stacks::default(),
                &settings(&named, false),
            )
            .unwrap();
        }
        let both = disks(
            Arc::clone(&catalog),
            &experts.0,
            &Stacks::default(),
            &settings(&[&one.0, &two.0], false),
        );
        assert_matches!(both, Err(Error::InvalidConfig(m)) if m.contains("isn't the one the other names"));
        // `copies` is refused, naming its replacement.
        let got = disks(
            Arc::clone(&catalog),
            &experts.0,
            &Stacks::default(),
            &settings(&[copy.as_path()], true),
        );
        assert_matches!(got, Err(Error::InvalidConfig(m)) if m.contains("store.sources"));
    }

    #[test]
    fn hosts_agree_on_the_model_as_read_and_name_what_differs() {
        let config = json!({"hidden": 8, "layers": [1, 2]});
        let shared = json!({"model": {"profile": "native"}, "quantization": {"bits": 4}});
        // The same, however written.
        let theirs = agreement(&json!({"layers": [1, 2], "hidden": 8}), &shared);
        check(&theirs, &config, &shared, &[]).unwrap();
        let other = agreement(&json!({"hidden": 16, "layers": [1, 2]}), &shared);
        let error = check(&other, &config, &shared, &[])
            .unwrap_err()
            .to_string();
        assert!(error.contains("model settings"), "{error}");
        let other = agreement(
            &config,
            &json!({"model": {"profile": "replay"}, "quantization": {"bits": 4}}),
        );
        let error = check(&other, &config, &shared, &[])
            .unwrap_err()
            .to_string();
        assert!(error.contains("model differ"), "{error}");
        let more = agreement(
            &config,
            &json!({"model": {"profile": "native"}, "quantization": {"bits": 4}, "x": 1}),
        );
        let error = check(&more, &config, &shared, &[]).unwrap_err().to_string();
        assert!(error.contains("x differ"), "{error}");
        assert!(check(b"not json", &config, &shared, &[]).is_err());
        // A setting sent as `null` agrees only where it is waived, and only with a value of it, not with a setting left out.
        let unknown = json!({"model": {"profile": "native"}, "quantization": null});
        let theirs = agreement(&config, &unknown);
        check(&theirs, &config, &shared, &["quantization"]).unwrap();
        assert!(check(&theirs, &config, &shared, &[]).is_err());
        // Left out by either host, it differs.
        let without = json!({"model": {"profile": "native"}});
        let waived = &["quantization"];
        assert!(check(&agreement(&config, &without), &config, &unknown, waived).is_err());
        assert!(check(&theirs, &config, &without, waived).is_err());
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

    #[test]
    fn a_rank_whose_disks_lack_an_expert_its_placement_gives_it_fails() {
        let catalog = catalog();
        let placement = alone(&catalog);
        holds(&placement, 0, |_| true).unwrap();
        let got = holds(&placement, 0, |key| key.expert == 0);
        assert_matches!(got, Err(Error::InvalidConfig(m)) if m.contains("rank 0"));
    }
}

/// Experts of a catalog, some paletted, for tests of what a rank runs.
#[cfg(test)]
pub mod fixture {
    use std::collections::BTreeMap;

    use rheon_core::{
        Activations, DType, Expert, ExpertArithmetic, ExpertCatalog, ExpertKey, Experts,
        RecordArithmetic, Set, TensorDesc, TensorSource, TensorView, WeightArithmetic,
    };
    use rheon_layers_ffn::{SwigluArithmetic, SwigluParams};
    use rheon_layers_moe::{Own, Swiglu};
    use rheon_quant_mlx::{Affine, AffineParams, palette::Palette};

    /// The catalog's experts.
    pub const KEYS: [ExpertKey; 2] = [
        ExpertKey {
            layer: 3,
            expert: 0,
        },
        ExpertKey {
            layer: 3,
            expert: 1,
        },
    ];

    /// Tensors in memory.
    struct Matrices(BTreeMap<String, (TensorDesc, Vec<u8>)>);

    impl TensorSource for Matrices {
        fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
            let (desc, bytes) = self.0.get(name)?;
            TensorView::new(desc.clone(), bytes).ok()
        }
    }

    /// The same choices for every layer's records.
    pub struct Every(pub Vec<RecordArithmetic>);

    impl<X: Experts> ExpertArithmetic<X> for Every {
        fn expert_arithmetic(&self, _: u16) -> Vec<RecordArithmetic> {
            self.0.clone()
        }
    }

    /// Records each of whose matrices has one of `choices`.
    pub fn flat(choices: &[WeightArithmetic]) -> Every {
        Every(
            choices
                .iter()
                .map(|&c| RecordArithmetic::from([c; 5]))
                .collect(),
        )
    }

    /// An expert of five square matrices, 32 wide, whose activations are `bf16`.
    pub struct Five;

    impl Expert for Five {
        type Params = ();

        fn shapes((): &()) -> Vec<[usize; 2]> {
            vec![[32, 32]; 5]
        }

        fn activations((): &()) -> Activations {
            Activations {
                dtype: DType::BF16,
                width: 32,
            }
        }
    }

    /// Experts 0 and 1 of layer 3, of kind `K` with matrices `matrices`, quantized with scales of type `scales`: those `paletted`
    /// names with palettes.
    pub fn catalog_of<K: Expert>(
        params: K::Params,
        matrices: &[&str],
        scales: DType,
        paletted: &dyn Fn(&str) -> bool,
    ) -> ExpertCatalog<Set<K, Affine, Own>> {
        let mut tensors = BTreeMap::new();
        let names: Vec<Vec<String>> = (0..2)
            .map(|e| matrices.iter().map(|m| format!("e{e}.{m}")).collect())
            .collect();
        for (at, name) in names.iter().flatten().enumerate() {
            let weight = (TensorDesc::new(DType::U32, [32, 4]), vec![0x5a; 512]);
            let groups = TensorDesc::new(scales, [32, 1]);
            let values = |seed: usize| -> Vec<u8> {
                let value = |i: usize| u8::try_from((i * 7 + seed) % 9).unwrap();
                let values = (0..32).map(|i| [value(i), 0x3c].repeat(scales.size_bytes() / 2));
                values.flatten().collect()
            };
            let (scales_, biases) = (values(at), values(at + 1));
            if paletted(name) {
                let view = |bytes| TensorView::new(groups.clone(), bytes).unwrap();
                let p = Palette::new(&view(&scales_), &view(&biases), weight.1.len()).unwrap();
                let palette = (Palette::palette_desc(scales, p.width), p.palette);
                let indices = (TensorDesc::new(DType::U8, [p.indices.len()]), p.indices);
                tensors.insert(format!("{name}.palette"), palette);
                tensors.insert(format!("{name}.indices"), indices);
            } else {
                tensors.insert(format!("{name}.scales"), (groups.clone(), scales_));
                tensors.insert(format!("{name}.biases"), (groups, biases));
            }
            tensors.insert(format!("{name}.weight"), weight);
        }
        let format = Affine {
            default: Some(AffineParams::new(4, 32).unwrap()),
            overrides: BTreeMap::new(),
        };
        let mut catalog = ExpertCatalog::default();
        let source = Matrices(tensors);
        catalog
            .add(&format, &source, KEYS[0].layer, params, &names)
            .unwrap();
        catalog
    }

    /// Experts 0 and 1 of layer 3, whose activations are `bf16` and whose scales are of type `scales`: expert 1's paletted.
    pub fn experts(scales: DType) -> ExpertCatalog<Set<Swiglu, Affine, Own>> {
        let swiglu = SwigluParams {
            dtype: DType::BF16,
            hidden: 32,
            intermediate: 32,
            clamp: None,
            stacked: false,
            arithmetic: SwigluArithmetic::DEFAULT,
        };
        let names = ["gate", "up", "down"];
        catalog_of::<Swiglu>(swiglu, &names, scales, &|name| name.starts_with("e1"))
    }
}
