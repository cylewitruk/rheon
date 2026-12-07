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

use rheon_backend_metal::{Awake, Backend, Stored};
use rheon_core::{
    Error, Expert as _, ExpertCatalog, ExpertKey, ExpertLayout, Experts, Result, WeightArithmetic,
};
use rheon_experts::{Faded, Fading, OnDemand, Reader as _, Recording, Stacks};
use rheon_experts_ssd::{
    Disks, Origin as _, Source,
    contiguous::{self, Manifest, Progress, Writing},
};
use rheon_layers_base::OnDevice;
use rheon_layers_moe::{Pick, Score};
use rheon_parallel_expert::Placement;
use rheon_predict::{Far, Gate, Lookahead};
use rheon_quant_mlx::{Affine, Paletting, palette};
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

/// A migration of the model's folder ([plan 32](../../../../docs/plans/32-aligned-reads.md#migrating)).
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct MigrateSettings {
    /// The experts migrated, each `[layer, expert]`; none names every one the folder holds.
    #[serde(default)]
    pub experts: Option<Vec<[u16; 2]>>,
    /// Instead, the experts another folder holds, such as a rank's current one.
    #[serde(default)]
    pub experts_of: Option<PathBuf>,
    /// Experts left out.
    #[serde(default)]
    pub exclude: Vec<[u16; 2]>,
    /// Whether the model's other weights and files go too.
    pub weights: bool,
    /// Whether the manifest holds checksums of every file and record.
    pub checksums: bool,
    /// Shards written at once; none for the machine's available parallelism.
    #[serde(default)]
    pub threads: Option<usize>,
    /// GiB of records a shard holds, unless one record is larger.
    pub shard_gib: u64,
    /// Whether each quantized matrix's scales and biases are stored as a palette ([plan
    /// 34](../../../../docs/plans/34-paletted-scales.md#copies)), making a copy of version 2.
    #[serde(default)]
    pub palette: bool,
}

impl MigrateSettings {
    /// How to write the migration of the experts of `catalog`, whose tensors `stacks` names may be slices of stacked ones, telling
    /// `progress` where it is.
    pub fn writing<X: Experts>(
        &self,
        catalog: &Arc<ExpertCatalog<X>>,
        stacks: &Stacks,
        progress: Option<fn(Progress)>,
    ) -> Result<Writing> {
        let key = |&[layer, expert]: &[u16; 2]| ExpertKey { layer, expert };
        let experts = match (&self.experts, &self.experts_of) {
            (Some(_), Some(_)) => {
                return Err(Error::InvalidConfig(
                    "migrate.experts and migrate.experts_of name experts both".into(),
                ));
            }
            (Some(listed), None) => Some(listed.iter().map(key).collect()),
            (None, Some(dir)) => Some(contiguous::experts_of(catalog, dir, stacks)?),
            (None, None) => None,
        };
        let defaults = Writing::default();
        Ok(Writing {
            experts,
            exclude: self.exclude.iter().map(key).collect(),
            weights: self.weights,
            checksums: self.checksums,
            threads: self.threads.unwrap_or(defaults.threads),
            shard_bytes: self.shard_gib << 30,
            progress,
        })
    }

    /// Writes the migration of `catalog`'s experts, which `dir` holds and `stacks` names, to `dest` as `writing` says: paletted if
    /// asked for.
    pub fn write<X: Experts<Quant = Affine>>(
        &self,
        catalog: &Arc<ExpertCatalog<X>>,
        dir: &Path,
        stacks: &Stacks,
        dest: &Path,
        writing: &Writing,
    ) -> Result<Manifest> {
        if self.palette {
            contiguous::write_with(catalog, dir, stacks, dest, writing, &Paletting)
        } else {
            contiguous::write(catalog, dir, stacks, dest, writing)
        }
    }

    /// Reads everything of the copy at `dest` of `catalog`'s experts in `dir` against its manifest, in the encoding the manifest
    /// names; with `weights`, as a whole model folder.
    pub fn verify<X: Experts<Quant = Affine>>(
        &self,
        dest: &Path,
        catalog: &Arc<ExpertCatalog<X>>,
        dir: &Path,
        stacks: &Stacks,
    ) -> Result<Manifest> {
        let encodings = contiguous::manifest(dest)?.encodings;
        let paletted = encodings.iter().any(|name| name == palette::ENCODING);
        match (self.weights, paletted) {
            (true, true) => contiguous::verify_model_with(dest, catalog, dir, stacks, &Paletting),
            (true, false) => contiguous::verify_model(dest, catalog, dir, stacks),
            (false, true) => contiguous::verify_with(dest, catalog, dir, stacks, &Paletting),
            (false, false) => contiguous::verify(dest, catalog, dir, stacks),
        }
    }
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

/// Fails if a matrix of one of the experts of `catalog` that `keys` name, those a rank runs, is stored as no kernel of `backend`
/// reads with one of `choices`, the weights their products may use, and the activations of the expert's layer; the first such is named,
/// with the weights.
pub fn reads<X: Experts>(
    backend: &Backend,
    catalog: &ExpertCatalog<X>,
    keys: impl IntoIterator<Item = ExpertKey>,
    choices: &[WeightArithmetic],
) -> Result<()>
where
    ExpertLayout<X>: Stored,
{
    for key in keys {
        let dtype = X::Kind::activations(catalog.layer(key.layer)?.params()).dtype;
        let (layout, names) = (catalog.layout(key)?, catalog.matrices(key)?);
        for (matrix, name) in layout.matrices().iter().zip(names) {
            for &choice in choices {
                matrix.layout.reads(backend, dtype, choice).map_err(|e| {
                    Error::InvalidConfig(format!(
                        "{name}, stored as {:?}, with {choice:?} weights and {dtype:?} activations: {e}",
                        matrix.layout
                    ))
                })?;
            }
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
    let backend = Arc::new(Backend::new()?);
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
    use std::{assert_matches, fs, process};

    use rheon_core::{
        Activations, DType, Dense, Expert, Set, TensorDesc, TensorSource, TensorView,
    };
    use rheon_experts_ssd::contiguous::{self, Writing};
    use rheon_weights_safetensors::write;

    use super::*;

    /// One matrix of a row of two bytes.
    struct Pair;

    impl Expert for Pair {
        type Params = ();

        fn shapes((): &()) -> Vec<[usize; 2]> {
            vec![[1, 2]]
        }

        fn activations((): &()) -> Activations {
            Activations {
                dtype: DType::U8,
                width: 2,
            }
        }
    }

    type Pairs = Set<Pair, Dense, ()>;

    /// Expert `expert`'s tensor: its name and bytes.
    fn tensor(expert: u8) -> (String, [u8; 2]) {
        (format!("e{expert}.weight"), [expert, expert + 1])
    }

    struct Folder(PathBuf);

    impl Folder {
        /// Experts 0 and 1, with an `extra` tensor if given.
        fn new(name: &str, extra: bool) -> Self {
            let dir = std::env::temp_dir().join(format!("rheon-sources-{name}-{}", process::id()));
            drop(fs::remove_dir_all(&dir));
            fs::create_dir_all(&dir).unwrap();
            let tensors = [tensor(0), tensor(1), ("x.weight".into(), [9, 9])];
            let views = (tensors.iter().take(if extra { 3 } else { 2 })).map(|(name, bytes)| {
                (
                    name.as_str(),
                    TensorView::new(TensorDesc::new(DType::U8, [1, 2]), bytes).unwrap(),
                )
            });
            fs::write(
                dir.join("a.safetensors"),
                write(views, &BTreeMap::new()).unwrap(),
            )
            .unwrap();
            Self(dir)
        }
    }

    impl Drop for Folder {
        fn drop(&mut self) {
            drop(fs::remove_dir_all(&self.0));
        }
    }

    struct Tensors;

    impl TensorSource for Tensors {
        fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
            const BYTES: [[u8; 2]; 2] = [[0, 1], [1, 2]];
            let expert = ["e0.weight", "e1.weight"].iter().position(|n| *n == name)?;
            TensorView::new(TensorDesc::new(DType::U8, [1, 2]), &BYTES[expert]).ok()
        }
    }

    fn catalog() -> Arc<ExpertCatalog<Pairs>> {
        let mut catalog = ExpertCatalog::default();
        let names = vec![vec!["e0".to_owned()], vec!["e1".to_owned()]];
        catalog.add(&Dense, &Tensors, 0, (), &names).unwrap();
        Arc::new(catalog)
    }

    fn settings(sources: &[&Path], copies: bool) -> StoreSettings {
        serde_json::from_value(json!({
            "gib": 1, "piece_kb": 512, "soonest": false, "guess_readers": 0, "readers": 1, "all_ready": true,
            "keep_freed_mib": 0, "fading": [8.0, 32.0, 0.2], "whole_records": true,
            "sources": sources, "copies": copies.then_some(sources),
        }))
        .unwrap()
    }

    /// Expert 1 of two is paletted: only fused products read it. Both need activations of their scales' type, which Metal reads.
    #[test]
    fn a_rank_that_would_run_an_expert_with_weights_that_do_not_read_it_fails() {
        let backend = Backend::new().unwrap();
        let catalog = fixture::experts(DType::BF16);
        let all = || fixture::KEYS;
        reads(&backend, &catalog, all(), &[WeightArithmetic::Fused]).unwrap();
        for choice in [WeightArithmetic::Stored, WeightArithmetic::Rounded] {
            let got = reads(
                &backend,
                &catalog,
                all(),
                &[WeightArithmetic::Fused, choice],
            );
            let Err(Error::InvalidConfig(message)) = got else {
                panic!("{got:?}")
            };
            assert!(
                message.starts_with("e1.gate, stored as Paletted"),
                "{message}"
            );
            assert!(message.contains(&format!("{choice:?}")), "{message}");
            // Another rank's.
            reads(&backend, &catalog, [fixture::KEYS[0]], &[choice]).unwrap();
        }
        // Scales that Metal doesn't read, and scales of another type than the activations.
        for (scales, first) in [(DType::F16, "e0.gate"), (DType::F32, "e0.gate")] {
            let got = reads(
                &backend,
                &fixture::experts(scales),
                all(),
                &[WeightArithmetic::Fused],
            );
            let Err(Error::InvalidConfig(message)) = got else {
                panic!("{got:?}")
            };
            assert!(message.starts_with(first), "{scales:?}: {message}");
            let got = reads(
                &backend,
                &fixture::experts(scales),
                [fixture::KEYS[1]],
                &[WeightArithmetic::Fused],
            );
            assert_matches!(got, Err(Error::InvalidConfig(_)), "{scales:?}");
        }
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

    #[test]
    fn a_rank_whose_disks_lack_an_expert_its_placement_gives_it_fails() {
        let catalog = catalog();
        let placement = alone(&catalog);
        holds(&placement, 0, |_| true).unwrap();
        let got = holds(&placement, 0, |key| key.expert == 0);
        assert_matches!(got, Err(Error::InvalidConfig(m)) if m.contains("rank 0"));
    }

    #[test]
    fn a_migrations_experts_are_listed_or_those_another_folder_holds_but_not_both() {
        let catalog = catalog();
        let experts = Folder::new("migrate-of", false);
        let migrate = |json: serde_json::Value| -> MigrateSettings {
            let mut all = json!({"weights": false, "checksums": false, "shard_gib": 4});
            all.as_object_mut()
                .unwrap()
                .extend(json.as_object().unwrap().clone());
            serde_json::from_value(all).unwrap()
        };
        let key = |expert| ExpertKey { layer: 0, expert };
        let listed = migrate(json!({"experts": [[0, 1]], "exclude": [[0, 0]]}));
        let writing = listed.writing(&catalog, &Stacks::default(), None).unwrap();
        assert_eq!(
            (writing.experts, writing.exclude),
            (Some(vec![key(1)]), vec![key(0)])
        );
        assert_eq!(writing.shard_bytes, 4 << 30);
        let of = migrate(json!({"experts_of": experts.0}));
        let writing = of.writing(&catalog, &Stacks::default(), None).unwrap();
        assert_eq!(writing.experts, Some(vec![key(0), key(1)]));
        let both = migrate(json!({"experts": [[0, 1]], "experts_of": experts.0}));
        let got = both.writing(&catalog, &Stacks::default(), None);
        assert_matches!(got, Err(Error::InvalidConfig(m)) if m.contains("both"));
    }
}

/// Experts of a catalog, some paletted, for tests of what a rank runs.
#[cfg(test)]
pub mod fixture {
    use std::collections::BTreeMap;

    use rheon_core::{DType, ExpertCatalog, ExpertKey, Set, TensorDesc, TensorSource, TensorView};
    use rheon_layers_ffn::SwigluParams;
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

    /// Experts 0 and 1 of layer 3, whose activations are `bf16` and whose scales are of type `scales`: expert 1's paletted.
    pub fn experts(scales: DType) -> ExpertCatalog<Set<Swiglu, Affine, Own>> {
        let mut tensors = BTreeMap::new();
        let names: Vec<Vec<String>> = (0..2)
            .map(|e| ["gate", "up", "down"].map(|m| format!("e{e}.{m}")).into())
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
            if name.starts_with("e1") {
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
        let swiglu = SwigluParams {
            dtype: DType::BF16,
            hidden: 32,
            intermediate: 32,
            clamp: None,
            stacked: false,
        };
        let format = Affine {
            default: Some(AffineParams::new(4, 32).unwrap()),
            overrides: BTreeMap::new(),
        };
        let mut catalog = ExpertCatalog::default();
        let source = Matrices(tensors);
        catalog
            .add(&format, &source, KEYS[0].layer, swiglu, &names)
            .unwrap();
        catalog
    }
}
