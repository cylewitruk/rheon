//! A recording made by a live store, replayed on another, and checked: on the CPU, with a made-up checkpoint.

#![cfg(unix)]

use std::{
    borrow::Cow,
    collections::{BTreeMap, HashMap},
    fs,
    ops::Range,
    sync::{Arc, Mutex, mpsc},
    thread,
    time::{Duration, Instant},
};

use bench_experts::reads::{self, Boundary};
use rheon_backend_cpu::Backend;
use rheon_core::{
    Activations, Completion as _, DType, Dense, Expert, ExpertCatalog, ExpertKey, ExpertStore as _,
    Lease, Priority, RequestScope, Result, Set, TensorDesc, TensorSource, TensorView,
};
use rheon_experts::{OnDemand, Reader, Recording, SourceReader, recording::Line};
use rheon_experts_ssd::Disks;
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

/// Disks whose reads wait until a moment after the clock starts: the same moment, by its own clock, in each run.
struct Gated {
    disks: Disks<Experts>,
    opens: Mutex<Option<Instant>>,
}

/// When the gate opens, after the clock starts.
const OPENS: Duration = Duration::from_millis(60);

impl Gated {
    fn start(&self) {
        *self.opens.lock().unwrap() = Some(Instant::now() + OPENS);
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
        let opens = self.opens.lock().unwrap().unwrap_or_else(Instant::now);
        if let Some(wait) = opens.checked_duration_since(Instant::now()) {
            thread::sleep(wait);
        }
        self.disks.read_into(key, part, at, to)
    }
}

type Store = OnDemand<Backend, Gated>;

const SLOTS: u32 = 6;

/// Fewer slots than experts used, though enough that a request never waits for room; one thread that reads.
fn store(dir: &std::path::Path, catalog: &Arc<ExpertCatalog<Experts>>) -> Store {
    let gated = Gated {
        disks: Disks::open(Arc::clone(catalog), dir, &[]).unwrap(),
        opens: Mutex::new(None),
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
    let _scope = RequestScope::open();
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
    store.reader().start();
    let recording = store.recording().unwrap();
    let first = thread::scope(|scope| {
        let first = scope.spawn(|| needed(store, 0, &[1]));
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

#[test]
fn a_replay_asks_what_was_asked_and_reads_what_was_read() {
    let dir = tempfile::tempdir().unwrap();
    let catalog = checkpoint(dir.path());

    let recorded = store(dir.path(), &catalog);
    assert!(recorded.record(Recording::new()));
    live(&recorded);
    let live_lines = lines(recorded.recording().unwrap());
    drop(recorded);
    let live = reads::stats(&live_lines);
    assert!(matches!(live.boundary, Boundary::Marked(_)));
    // The guess let go of before its read was abandoned, the other read.
    assert_eq!(live.loads[4], 0, "nothing abandoned after the mark");
    let abandoned = (live_lines.iter())
        .filter(|l| {
            matches!(
                l.event,
                rheon_experts::recording::Event::Ended {
                    end: rheon_experts::recording::End::Abandoned,
                    ..
                }
            )
        })
        .count();
    assert_eq!(abandoned, 1);
    assert!(live.loads[0] > SLOTS as usize, "more loads than slots");

    // The timed pass.
    let replayed = store(dir.path(), &catalog);
    let recording = Recording::new();
    assert!(replayed.record(Arc::clone(&recording)));
    replayed.reader().start();
    let (divergence, _) = reads::replay(&live_lines, &replayed, Duration::from_secs(5), |label| {
        recording.mark(label)
    });
    // Nothing failed, gave up or went unmatched. A load that ends later than it did live keeps its slot longer, which can, rarely,
    // make one request wait for room where it didn't live; it is retried and counted, and then the counts may differ.
    let (sooner, gave_up, failed, unmatched) = (
        divergence.sooner,
        divergence.gave_up,
        divergence.failed,
        divergence.unmatched,
    );
    assert_eq!(
        (sooner, gave_up, failed, unmatched),
        (0, 0, 0, 0),
        "{divergence:?}"
    );
    let replay_lines = lines(&recording);
    let replay = reads::stats(&replay_lines);
    if divergence.none() {
        assert_eq!((replay.needed, replay.loads), (live.needed, live.loads));
    }
    let replay_abandoned = (replay_lines.iter())
        .filter(|l| {
            matches!(
                l.event,
                rheon_experts::recording::Event::Ended {
                    end: rheon_experts::recording::End::Abandoned,
                    ..
                }
            )
        })
        .count();
    assert_eq!(replay_abandoned, 1);

    // The checking pass: every load that succeeded is checked against the checkpoint read another way, and nothing else.
    let checked_store = store(dir.path(), &catalog);
    let recording = Recording::new();
    assert!(checked_store.record(Arc::clone(&recording)));
    let (to_checker, handed) = mpsc::channel();
    assert!(checked_store.check_with(to_checker));
    let read = Checkpoint::read(dir.path()).unwrap();
    let independent = SourceReader::new(Arc::clone(&catalog), read);
    let backend = Backend::new();
    checked_store.reader().start();
    let done = std::sync::atomic::AtomicBool::new(false);
    let checked = thread::scope(|scope| {
        let (backend, independent, done) = (&backend, &independent, &done);
        let checking = scope.spawn(move || {
            let holds = |lease: &Lease<Backend>| reads::holds(backend, lease, independent);
            reads::check(handed, holds, || {
                done.load(std::sync::atomic::Ordering::SeqCst)
            })
        });
        // The checker holds each load until it is checked, so this pass may retry where the timed one didn't: what it went through
        // isn't asked.
        reads::replay(
            &live_lines,
            &checked_store,
            Duration::from_secs(5),
            |label| {
                recording.mark(label);
            },
        );
        assert!(reads::settled(|| recording.lines(), Duration::from_secs(5)));
        done.store(true, std::sync::atomic::Ordering::SeqCst);
        checking.join().unwrap().unwrap()
    });
    let lines = lines(&recording);
    let count = reads::verdict(&checked, &lines).unwrap();
    assert_eq!(count, live.loads[2] + 2, "the ones before the mark too");
}
