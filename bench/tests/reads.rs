//! A recording made by a live store, replayed on another, and checked: on the CPU, with a made-up checkpoint.

#![cfg(unix)]

use std::{
    assert_matches,
    borrow::Cow,
    collections::{BTreeMap, HashMap, HashSet},
    fs,
    ops::Range,
    sync::{
        Arc, OnceLock,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant},
};

use bench_experts::reads::{self, Boundary, Divergence, Pace};
use rheon_backend_cpu::Backend;
use rheon_bench::stats::Draws;
use rheon_core::{
    Activations, Completion as _, DType, Dense, Expert, ExpertCatalog, ExpertKey, ExpertStore as _,
    Lease, Priority, RequestScope, Result, Set, TensorDesc, TensorSource, TensorView,
};
use rheon_experts::{
    OnDemand, Reader, Recording, SourceReader,
    recording::{Call, End, Event, Line},
};
use rheon_experts_ssd::{Disks, Safetensors};
use rheon_weights_safetensors::{Checkpoint, write};

/// Two matrices: two rows of three bytes, and one of four.
struct Two;

impl Expert for Two {
    type Params = ();

    fn shapes((): &()) -> Vec<[usize; 2]> {
        vec![[2, 3], [1, 4]]
    }

    fn activations((): &()) -> Activations {
        Activations {
            dtype: DType::U8,
            width: 3,
        }
    }
}

type Experts = Set<Two, Dense, ()>;

const LAYERS: u16 = 2;
const EXPERTS: u16 = 8;

/// Expert `expert` of `layer`'s tensor `matrix`: its name, shape and bytes.
fn tensor(layer: u16, expert: u16, matrix: usize) -> (String, TensorDesc, Vec<u8>) {
    let shape = [[2, 3], [1, 4]][matrix];
    let seed = u8::try_from(layer * EXPERTS + expert).unwrap();
    let bytes = (0..shape[0] * shape[1]).map(|i| {
        seed.wrapping_mul(16)
            .wrapping_add(u8::try_from(matrix * 8 + i).unwrap())
    });
    (
        format!("l{layer}.e{expert}.{}.weight", ["a", "b"][matrix]),
        TensorDesc::new(DType::U8, shape),
        bytes.collect(),
    )
}

struct Source(HashMap<String, (TensorDesc, Vec<u8>)>);

impl TensorSource for Source {
    fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        let (desc, bytes) = self.0.get(name)?;
        TensorView::new(desc.clone(), bytes).ok()
    }
}

/// The checkpoint in `dir`, one file a layer, and its catalog.
fn checkpoint(dir: &std::path::Path) -> Arc<ExpertCatalog<Experts>> {
    let mut all = HashMap::new();
    for layer in 0..LAYERS {
        let tensors: Vec<_> = (0..EXPERTS)
            .flat_map(|e| (0..2).map(move |m| tensor(layer, e, m)))
            .collect();
        let views = tensors.iter().map(|(name, desc, bytes)| {
            (name.as_str(), TensorView::new(desc.clone(), bytes).unwrap())
        });
        fs::write(
            dir.join(format!("l{layer}.safetensors")),
            write(views, &BTreeMap::new()).unwrap(),
        )
        .unwrap();
        all.extend(
            tensors
                .into_iter()
                .map(|(name, desc, bytes)| (name, (desc, bytes))),
        );
    }
    let source = Source(all);
    let mut catalog = ExpertCatalog::default();
    for layer in 0..LAYERS {
        let names: Vec<Vec<String>> = (0..EXPERTS)
            .map(|e| vec![format!("l{layer}.e{e}.a"), format!("l{layer}.e{e}.b")])
            .collect();
        catalog.add(&Dense, &source, layer, (), &names).unwrap();
    }
    Arc::new(catalog)
}

/// Disks whose reads, once started, wait until their store's recording notes a lease let go of.
struct Gated {
    disks: Disks<Experts>,
    watching: OnceLock<Arc<Recording>>,
    /// Whether a read has waited at the gate.
    waited: AtomicBool,
    open: AtomicBool,
}

/// How often a shut gate looks again.
const GATE_POLL: Duration = Duration::from_millis(1);

impl Gated {
    fn start(&self, recording: &Arc<Recording>) {
        assert!(self.watching.set(Arc::clone(recording)).is_ok());
    }

    /// Whether the gate is shut; once open, it stays open.
    fn shut(&self) -> bool {
        if self.open.load(Ordering::Acquire) {
            return false;
        }
        let shut = self.watching.get().is_some_and(|recording| {
            !(recording.lines().iter()).any(|line| matches!(line.event, Event::Released { .. }))
        });
        self.open.store(!shut, Ordering::Release);
        shut
    }
}

impl Reader for Gated {
    fn size(&self) -> usize {
        self.disks.size()
    }

    fn parts(&self, key: ExpertKey) -> Result<Vec<Range<usize>>> {
        self.disks.parts(key)
    }

    fn read(&self, key: ExpertKey, part: usize) -> Result<Cow<'_, [u8]>> {
        self.disks.read(key, part)
    }

    fn read_into(&self, key: ExpertKey, part: usize, at: usize, to: &mut [u8]) -> Result<()> {
        while self.shut() {
            self.waited.store(true, Ordering::Release);
            thread::sleep(GATE_POLL);
        }
        self.disks.read_into(key, part, at, to)
    }
}

type Store = OnDemand<Backend, Gated>;

const SLOTS: u32 = 6;

/// How long a request that finds no room is retried, as the engine's caller does.
const PATIENCE: Duration = Duration::from_secs(5);
/// How long a store has for its loads under way to end.
const SETTLING: Duration = Duration::from_secs(5);

/// Fewer slots than experts used, though enough that a request never waits for room; one thread that reads.
fn store(dir: &std::path::Path, catalog: &Arc<ExpertCatalog<Experts>>) -> Store {
    let gated = Gated {
        disks: Disks::new(Arc::clone(catalog))
            .with(Safetensors::open(dir).unwrap())
            .unwrap(),
        watching: OnceLock::new(),
        waited: AtomicBool::new(false),
        open: AtomicBool::new(false),
    };
    OnDemand::new(Arc::new(Backend::new()), SLOTS, gated)
        .unwrap()
        .with_workers(1)
        .unwrap()
}

fn at(start: Instant, ms: u64) {
    if let Some(wait) = (start + Duration::from_millis(ms)).checked_duration_since(Instant::now()) {
        thread::sleep(wait);
    }
}

/// A needed request, retried as `needed` does, its loads waited for.
fn needed(store: &Store, layer: u16, ids: &[u16]) -> Vec<Lease<Backend>> {
    let _scope = RequestScope::open(true);
    loop {
        match store.request_for(layer, ids, 1, &vec![1; ids.len()], Priority::Demand) {
            Ok(leases) => {
                leases.iter().for_each(|l| l.loaded().wait_host().unwrap());
                return leases;
            }
            Err(rheon_core::Error::Pinned) => thread::yield_now(),
            Err(e) => panic!("{e}"),
        }
    }
}

/// The live run: while the gate is shut, the only reader waits on a needed expert; a guess is let go of before its read, another
/// is held. Later, needed requests use more experts than there are slots.
fn live(store: &Store) {
    let start = Instant::now();
    let recording = store.recording().unwrap();
    store.reader().start(recording);
    let first = thread::scope(|scope| {
        let first = scope.spawn(|| needed(store, 0, &[1]));
        // The guess comes once the reader waits on the needed expert, so it is let go of before its read.
        while !store.reader().waited.load(Ordering::Acquire) {
            thread::yield_now();
        }
        at(start, 5);
        let dropped = store.request(0, &[2], Priority::Prefetch).unwrap();
        at(start, 10);
        drop(dropped);
        let kept = store.request(0, &[3], Priority::Prefetch).unwrap();
        let first = first.join().unwrap();
        kept[0].loaded().wait_host().unwrap();
        at(start, 80);
        drop(kept);
        first
    });
    drop(first);
    recording.mark("decoding");
    for (step, ms) in (0..12).zip((100..).step_by(5)) {
        at(start, ms);
        let layer = step % LAYERS;
        let ids = [step % EXPERTS, (step + 3) % EXPERTS];
        drop(needed(store, layer, &ids));
    }
    at(start, 200);
}

fn lines(recording: &Recording) -> Vec<Line> {
    let mut out = Vec::new();
    recording.write(&mut out).unwrap();
    rheon_experts::recording::read(&out[..]).unwrap()
}

/// Each load in `lines` that ended abandoned, with its layer and expert.
fn abandoned(lines: &[Line]) -> Vec<(u64, (u16, u16))> {
    let issued: HashMap<u64, (u16, u16)> = (lines.iter())
        .filter_map(|line| match line.event {
            Event::Issued {
                load,
                layer,
                expert,
                ..
            } => Some((load, (layer, expert))),
            _ => None,
        })
        .collect();
    (lines.iter())
        .filter_map(|line| match line.event {
            Event::Ended {
                load,
                end: End::Abandoned,
            } => Some((load, issued[&load])),
            _ => None,
        })
        .collect()
}

#[test]
fn a_replay_asks_what_was_asked_and_reads_what_was_read() {
    let dir = tempfile::tempdir().unwrap();
    let catalog = checkpoint(dir.path());

    let recorded = store(dir.path(), &catalog);
    assert!(recorded.record(Recording::new()));
    live(&recorded);
    assert!(recorded.recording().unwrap().settled(SETTLING));
    let live_lines = lines(recorded.recording().unwrap());
    drop(recorded);
    let live = reads::stats(&live_lines);
    assert_matches!(live.boundary, Boundary::Marked(_));
    // The guess let go of before its read was abandoned, the other read.
    assert_eq!(live.loads[4], 0, "nothing abandoned after the mark");
    let keys = |lines| {
        abandoned(lines)
            .into_iter()
            .map(|(_, key)| key)
            .collect::<Vec<_>>()
    };
    assert_eq!(keys(&live_lines), [(0, 2)]);
    assert!(live.loads[0] > SLOTS as usize, "more loads than slots");

    // The timed pass.
    let replayed = store(dir.path(), &catalog);
    let recording = Recording::new();
    assert!(replayed.record(Arc::clone(&recording)));
    replayed.reader().start(&recording);
    let mark = |label: &str| recording.mark(label);
    let divergence =
        reads::replay(&live_lines, &replayed, (Pace::Recorded, PATIENCE), mark).divergence;
    assert!(recording.settled(SETTLING));
    let replay_lines = lines(&recording);
    let replay = reads::stats(&replay_lines);
    // Every request is asked, and nothing failed, gave up, went unmatched or went missing. A load that ends later than it did live
    // keeps its slot longer, which can, rarely, make one request wait for room where it didn't live; it is retried and counted, and
    // then the loads may differ.
    assert_eq!(replay.needed, live.needed);
    let Divergence {
        sooner,
        gave_up,
        failed,
        unmatched,
        missing,
        skipped,
        ..
    } = divergence;
    assert_eq!(
        (sooner, gave_up, failed, unmatched, missing, skipped),
        (0, 0, 0, 0, 0, 0),
        "{divergence:?}"
    );
    // Which guesses are read, and when loads end against the mark, follow the replay's own timing; a load a needed request got is
    // never given up, though one it reserved before finding no room may be.
    let needed: HashSet<u64> = (replay_lines.iter())
        .filter_map(|line| match &line.event {
            Event::Call {
                call,
                leases: Some(leases),
                ..
            } if call.needed() => Some(leases.iter().map(|l| l.load)),
            _ => None,
        })
        .flatten()
        .collect();
    let abandoned = abandoned(&replay_lines);
    assert!(
        abandoned.iter().all(|(load, _)| !needed.contains(load)),
        "{abandoned:?}"
    );
    if divergence.retried == 0 {
        assert!(
            abandoned
                .iter()
                .all(|(_, key)| [(0, 2), (0, 3)].contains(key)),
            "{abandoned:?}"
        );
    }

    // The checking pass: every load that succeeded is checked against the checkpoint read another way, and nothing else.
    let checked_store = store(dir.path(), &catalog);
    let recording = Recording::new();
    assert!(checked_store.record(Arc::clone(&recording)));
    let (to_checker, handed) = mpsc::channel();
    assert!(checked_store.check_with(to_checker));
    let independent =
        SourceReader::new(Arc::clone(&catalog), Checkpoint::read(dir.path()).unwrap());
    let backend = Backend::new();
    checked_store.reader().start(&recording);
    let checked = thread::scope(|scope| {
        let (backend, independent) = (&backend, &independent);
        let checking = scope.spawn(move || {
            reads::check(handed, |lease: &Lease<Backend>| {
                reads::holds(backend, lease, independent)
            })
        });
        // The checker holds each load until it is checked, so this pass may retry where the timed one didn't: what it went through
        // isn't asked.
        reads::replay(
            &live_lines,
            &checked_store,
            (Pace::Recorded, PATIENCE),
            |label| recording.mark(label),
        );
        assert!(recording.settled(SETTLING));
        checked_store.stop_checking();
        checking.join().unwrap().unwrap()
    });
    reads::verdict(&checked, &lines(&recording)).unwrap();
}

#[test]
fn random_requests_ask_distinct_held_experts_and_repeat_with_their_seed() {
    let dir = tempfile::tempdir().unwrap();
    let catalog = checkpoint(dir.path());
    // Layer 1 holds too few experts to be drawn.
    let held = BTreeMap::from([(0, (0..EXPERTS).collect::<Vec<_>>()), (1, vec![0, 1])]);
    let run = |seed| {
        let store = store(dir.path(), &catalog);
        let recording = Recording::new();
        store.record(Arc::clone(&recording));
        let kept = |key| store.is_reserved(key);
        let random = reads::random(&store, kept, &held, 3, &mut Draws::new(seed), 40).unwrap();
        (random, lines(&recording))
    };
    let (random, lines) = run(7);
    assert_eq!((random.requests, random.experts), (40, 120));
    assert!(random.found > 0 && random.found < 120, "{}", random.found);
    assert_eq!(random.found + random.loaded, 120);
    // Every request asked for 3 distinct experts of layer 0, at demand priority.
    let asked: Vec<_> = (lines.iter())
        .filter_map(|line| match &line.event {
            Event::Call { call, .. } => Some(call.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(asked.len(), 40);
    for call in &asked {
        assert_matches!(call, Call::Request { layer: 0, ids, demand: true, .. } if {
            let mut ids = ids.clone();
            ids.sort_unstable();
            ids.dedup();
            ids.len() == 3
        });
    }
    // The same seed asks the same.
    let (again, lines_again) = run(7);
    assert_eq!(again.found, random.found);
    let ids = |lines: &[Line]| -> Vec<String> {
        lines
            .iter()
            .filter_map(|line| match &line.event {
                Event::Call { call, .. } => Some(format!("{call:?}")),
                _ => None,
            })
            .collect()
    };
    assert_eq!(ids(&lines), ids(&lines_again));
}

#[test]
fn a_request_finds_what_the_one_before_loaded_and_counts_a_load_that_ends_at_once_as_loaded() {
    let dir = tempfile::tempdir().unwrap();
    let catalog = checkpoint(dir.path());
    let disks = Disks::new(Arc::clone(&catalog))
        .with(Safetensors::open(dir.path()).unwrap())
        .unwrap();
    // No threads that read: each load ends before the request returns.
    let store = OnDemand::new(Arc::new(Backend::new()), SLOTS, disks).unwrap();
    let held = BTreeMap::from([(0, (0..EXPERTS).collect::<Vec<_>>())]);
    let kept = |key| store.is_reserved(key);
    let ask = || reads::random(&store, kept, &held, 3, &mut Draws::new(5), 1).unwrap();
    let (cold, warm) = (ask(), ask());
    assert_eq!((cold.found, cold.loaded), (0, 3));
    assert_eq!((warm.found, warm.loaded), (3, 0));
}
