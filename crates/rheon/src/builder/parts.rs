//! What the builder makes of a family's experts on any backend: the disks they are read from, their store, its recording, the guesser,
//! where each runs and what is loaded first; and what two ranks agree on.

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

use rheon_core::{
    Backend, Completion as _, Error, Expert as _, ExpertArithmetic, ExpertCatalog, ExpertKey,
    ExpertLayout, ExpertStore as _, Experts, Priority, RecordArithmetic, Result,
};
use rheon_experts::{Faded, Fading, OnDemand, Reader as _, Recording, Stacks};
use rheon_experts_ssd::{Disks, Origin as _, Source, contiguous};
use rheon_layers::{
    base::Reads,
    moe::{Pick, Score, check_reads},
};
use rheon_parallel_expert::Placement;
use rheon_predict::{Far, Gate, Lookahead};
use serde::de::DeserializeOwned;
use serde_json::{Value, json};

use super::sections::{EngineSettings, GuessRows, GuessSettings, StoreSettings};

/// A store of experts read from a checkpoint's files past the system's cache, the least worth keeping dropped first.
pub type Store<B, X> = OnDemand<B, Disks<X>, Faded>;

/// A guesser of experts, if guesses are asked for.
pub type Guesser<B, X> = Option<Arc<Lookahead<B, Store<B, X>>>>;

/// Fails naming `error`, as a setting that doesn't work.
pub fn failed(error: impl std::fmt::Display) -> Error {
    Error::InvalidConfig(error.to_string())
}

/// `count` units of `bytes` each, if that many fit.
pub fn bytes(count: usize, unit: usize) -> Result<usize> {
    count
        .checked_mul(unit)
        .ok_or_else(|| Error::InvalidConfig(format!("{count} of {unit} bytes")))
}

/// The engine's settings: `settings`, eight saved points, and the end tokens of the checkpoint in `dir`; and whether it chooses on the
/// device.
pub fn engine_settings(
    settings: &EngineSettings,
    dir: &Path,
) -> Result<rheon_sched_single::Settings> {
    Ok(rheon_sched_single::Settings {
        chunk: settings.chunk,
        picks_on_device: settings.picks_on_device,
        points: 8,
        ends: rheon_sample::checkpoint_ends(dir)?,
    })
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
pub fn reads<B: Reads<ExpertLayout<X>>, X: Experts>(
    backend: &B,
    catalog: &ExpertCatalog<X>,
    keys: impl IntoIterator<Item = ExpertKey>,
    arithmetic: &impl ExpertArithmetic<X>,
) -> Result<()> {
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
pub fn guesser<B: Backend, X: Experts, S: Score, P: Pick>(
    store: &Arc<Store<B, X>>,
    gates: impl FnOnce() -> Result<BTreeMap<u16, Gate<S, P>>>,
    (placement, rank): (&Placement, u16),
    settings: &GuessSettings,
    top: usize,
) -> Result<Guesser<B, X>> {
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
pub fn guessed<B: Backend, X: Experts>(guesses: &Guesser<B, X>) -> Option<[u64; 2]> {
    guesses.as_ref().map(|guesses| guesses.counts())
}

/// Every expert of `catalog` on rank 0: one host alone.
pub fn alone<X: Experts>(catalog: &ExpertCatalog<X>) -> Placement {
    let layers = catalog
        .layers()
        .map(|(layer, experts)| (layer, experts.count()));
    Placement::by_rule(0, layers.collect::<Vec<_>>(), |_| 0)
}

/// The store of the experts that `disks` reads on `backend`, as `settings` say: each slot as large as the largest record `disks`
/// holds, and as many as `settings.gib` holds of them, or `settings.slots`.
pub fn store<B: Backend, X: Experts>(
    backend: &Arc<B>,
    disks: Disks<X>,
    settings: &StoreSettings,
) -> Result<Store<B, X>> {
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
pub fn saved<B: Backend, X: Experts>(
    store: &Store<B, X>,
    settings: &StoreSettings,
) -> Option<Saved> {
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

/// Checks `theirs`, as [`agreement`] wrote it, against this rank's own: the model's settings, as `agrees` reads them (so that
/// formatting doesn't count), and each of `shared`'s settings, a setting of `waived` that either host sends as `null` (it can't tell)
/// agreeing. Fails naming the first part that differs.
pub fn check(
    theirs: &[u8],
    agrees: impl Fn(&Value) -> Result<()>,
    shared: &Value,
    waived: &[&str],
) -> Result<()> {
    let theirs: Value = serde_json::from_slice(theirs).map_err(failed)?;
    agrees(&theirs["config"])?;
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

/// Fails unless `theirs`, another rank's `config.json`, reads as `config`.
pub fn agrees<C: DeserializeOwned + PartialEq>(theirs: &Value, config: &C) -> Result<()> {
    let model = C::deserialize(theirs).map_err(failed)?;
    if model != *config {
        return Err(Error::InvalidConfig(
            "the hosts' model settings differ".into(),
        ));
    }
    Ok(())
}

/// Loads the experts of `catalog` that `owns` says this host runs into `store`, layer by layer, as many as its slots hold; returns
/// how many.
pub fn preload<B: Backend, X: Experts>(
    store: &Store<B, X>,
    catalog: &ExpertCatalog<X>,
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
    use std::{assert_matches, fs};

    use rheon_experts_ssd::contiguous::{self, Writing};
    use serde_json::json;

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

    #[cfg(feature = "backend-cpu")]
    #[test]
    fn a_store_holds_what_its_budget_holds_or_exactly_its_slots() {
        let catalog = catalog();
        let experts = Folder::new("slots", false);
        let backend = Arc::new(rheon_backend_cpu::Backend::new());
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
        let same = |theirs: &Value| agrees(theirs, &config);
        // The same, however written.
        let theirs = agreement(&json!({"layers": [1, 2], "hidden": 8}), &shared);
        check(&theirs, same, &shared, &[]).unwrap();
        let other = agreement(&json!({"hidden": 16, "layers": [1, 2]}), &shared);
        let error = check(&other, same, &shared, &[]).unwrap_err().to_string();
        assert!(error.contains("model settings"), "{error}");
        let other = agreement(
            &config,
            &json!({"model": {"profile": "replay"}, "quantization": {"bits": 4}}),
        );
        let error = check(&other, same, &shared, &[]).unwrap_err().to_string();
        assert!(error.contains("model differ"), "{error}");
        let more = agreement(
            &config,
            &json!({"model": {"profile": "native"}, "quantization": {"bits": 4}, "x": 1}),
        );
        let error = check(&more, same, &shared, &[]).unwrap_err().to_string();
        assert!(error.contains("x differ"), "{error}");
        assert!(check(b"not json", same, &shared, &[]).is_err());
        // A setting sent as `null` agrees only where it is waived, and only with a value of it, not with a setting left out.
        let unknown = json!({"model": {"profile": "native"}, "quantization": null});
        let theirs = agreement(&config, &unknown);
        check(&theirs, same, &shared, &["quantization"]).unwrap();
        assert!(check(&theirs, same, &shared, &[]).is_err());
        // Left out by either host, it differs.
        let without = json!({"model": {"profile": "native"}});
        let waived = &["quantization"];
        assert!(check(&agreement(&config, &without), same, &unknown, waived).is_err());
        assert!(check(&theirs, same, &without, waived).is_err());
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
    fn a_share_is_spread_over_every_layer() {
        let keys = |layer| (0..288).map(move |expert| ExpertKey { layer, expert });
        let moved = |layer, share| keys(layer).filter(|&key| in_share(key, share)).count();
        for layer in 0..48 {
            assert_eq!((moved(layer, 0.0), moved(layer, 1.0)), (0, 288));
            // A quarter of 288 is 72.
            assert!((50..=94).contains(&moved(layer, 0.25)), "{layer}");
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
