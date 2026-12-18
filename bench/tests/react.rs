//! A replay whose clock reacts predicts the time per token of a run under another store: an engine emulated on the CPU, whose
//! reads and work take set times, recorded with room for every expert and with little, each predicted from the other's recording.

use std::{borrow::Cow, ops::Range, sync::Arc, thread, time::Duration};

use bench_experts::reads::{self, Pace, Tokens};
use rheon_backend_cpu::Backend;
use rheon_core::{Completion as _, ExpertKey, ExpertStore as _, Priority, RequestScope, Result};
use rheon_experts::{
    OnDemand, Reader, Recording,
    recording::{Call, End, Event, Leased, Line},
};

const LAYERS: u16 = 2;
const EXPERTS: u16 = 8;
const TOKENS: u16 = 24;

/// How long a read takes, and the work after each layer's experts have loaded.
const READ: Duration = Duration::from_millis(3);
const WORK: Duration = Duration::from_millis(2);

/// Room for every expert, and for two layers' requests at once.
const ALL: u32 = LAYERS as u32 * EXPERTS as u32;
const FEW: u32 = 4;

const PATIENCE: Duration = Duration::from_secs(5);
const SETTLING: Duration = Duration::from_secs(5);

/// Records of one byte, each read in the time it holds.
struct Reads(Duration);

impl Reader for Reads {
    fn size(&self) -> usize {
        1
    }

    fn parts(&self, _: ExpertKey) -> Result<Vec<Range<usize>>> {
        Ok(std::iter::once(0..1).collect())
    }

    fn read(&self, key: ExpertKey, _: usize) -> Result<Cow<'_, [u8]>> {
        thread::sleep(self.0);
        Ok(Cow::Owned(vec![u8::try_from(key.expert).unwrap_or(0)]))
    }
}

type Store = OnDemand<Backend, Reads>;

/// A store of `slots`, with one thread that reads, recording.
fn store(slots: u32) -> (Store, Arc<Recording>) {
    let store = OnDemand::new(Arc::new(Backend::new()), slots, Reads(READ))
        .unwrap()
        .with_workers(1)
        .unwrap();
    let recording = Recording::new();
    assert!(store.record(Arc::clone(&recording)));
    (store, recording)
}

/// The experts token `token` asks of `layer`: two, some asked again by later tokens.
fn route(token: u16, layer: u16) -> [u16; 2] {
    let first = (token * 3 + layer) % EXPERTS;
    [first, (first + 1 + token % 3) % EXPERTS]
}

/// The emulated engine: a token is each layer's experts asked for and waited for, then [`WORK`]; each token is marked.
fn live(store: &Store, recording: &Recording) {
    recording.mark("decoding");
    for token in 0..TOKENS {
        for layer in 0..LAYERS {
            let ids = route(token, layer);
            let _scope = RequestScope::open(true);
            let leases = store
                .request_for(layer, &ids, 1, &[1, 1], Priority::Demand)
                .unwrap();
            leases.iter().for_each(|l| l.loaded().wait_host().unwrap());
            thread::sleep(WORK);
            drop(leases);
        }
        recording.mark("token");
    }
}

fn lines(recording: &Recording) -> Vec<Line> {
    assert!(recording.settled(SETTLING));
    recording.lines()
}

/// A recorded live run with `slots`.
fn recorded(slots: u32) -> Vec<Line> {
    let (store, recording) = store(slots);
    live(&store, &recording);
    lines(&recording)
}

/// `live` replayed on a store of `slots`, its clock reacting: its predicted time per token, and its own recording's.
fn predicted(live: &[Line], slots: u32) -> (Tokens, Tokens) {
    let (store, recording) = store(slots);
    let replayed = reads::replay(live, &store, (Pace::Reacting, PATIENCE), |label: &str| {
        recording.mark(label)
    });
    assert!(replayed.complete(), "{:?}", replayed.divergence);
    let observed = reads::tokens(&lines(&recording)).unwrap();
    (reads::tokens(&replayed.marks).unwrap(), observed)
}

/// How close a prediction comes to the live run, on a host that may be busy: live runs alone spread up to 15% there.
const CLOSE: f64 = 0.3;

/// `got` within [`CLOSE`] of `want`.
fn near(got: f64, want: f64) -> bool {
    (got - want).abs() <= want * CLOSE
}

#[test]
fn a_reacting_replay_predicts_the_time_per_token_under_another_store() {
    let (all, few) = (recorded(ALL), recorded(FEW));
    let [all_ms, few_ms] = [&all, &few].map(|lines| reads::tokens(lines).unwrap());
    assert_eq!(
        (all_ms.tokens, few_ms.tokens),
        (usize::from(TOKENS), usize::from(TOKENS))
    );
    // Little room misses often, and each miss waits a read: the two runs are far apart.
    assert!(
        few_ms.mean_ms > all_ms.mean_ms * 1.4,
        "{all_ms:?} against {few_ms:?}"
    );

    // From the run with every expert held, the run with little room; and the other way.
    let (few_from_all, _) = predicted(&all, FEW);
    let (all_from_few, _) = predicted(&few, ALL);
    assert!(
        near(few_from_all.mean_ms, few_ms.mean_ms),
        "{few_from_all:?} against {few_ms:?}"
    );
    assert!(
        near(all_from_few.mean_ms, all_ms.mean_ms),
        "{all_from_few:?} against {all_ms:?}"
    );

    // Each on its own store again: the run it was recorded from.
    let (same_few, _) = predicted(&few, FEW);
    let (same_all, _) = predicted(&all, ALL);
    assert!(
        near(same_few.mean_ms, few_ms.mean_ms),
        "{same_few:?} against {few_ms:?}"
    );
    assert!(
        near(same_all.mean_ms, all_ms.mean_ms),
        "{same_all:?} against {all_ms:?}"
    );
}

#[test]
fn a_replay_at_recorded_times_keeps_them() {
    let all = recorded(ALL);
    let (store, recording) = store(FEW);
    let replayed = reads::replay(&all, &store, (Pace::Recorded, PATIENCE), |label: &str| {
        recording.mark(label)
    });
    let marks = |lines: &[Line]| -> Vec<(f64, String)> {
        (lines.iter())
            .filter_map(|line| match &line.event {
                Event::Mark { label } => Some((line.at, label.clone())),
                _ => None,
            })
            .collect()
    };
    // Its marks stay where they were recorded, whatever the store waited.
    assert_eq!(marks(&replayed.marks), marks(&all));
    // It made each of them again, in order, after the requests recorded before the last.
    let own = lines(&recording);
    let labels = |lines: &[Line]| {
        marks(lines)
            .into_iter()
            .map(|(_, label)| label)
            .collect::<Vec<_>>()
    };
    assert_eq!(labels(&own), labels(&all));
    let asked_before_last = |lines: &[Line]| {
        let last = marks(lines).last().map(|(at, _)| *at).unwrap();
        (reads::requests(lines).iter())
            .filter(|request| request.first < last)
            .count()
    };
    assert_eq!(asked_before_last(&own), asked_before_last(&all));
}

/// A needed call on `thread` at `at` for `expert`, which got a lease bound to load `n`, tagged `n`.
fn call(at: f64, thread: u64, expert: u16, n: u64) -> Line {
    let event = Event::Call {
        thread,
        scope: Some([n, 0]),
        retries: false,
        call: Call::Request {
            layer: 0,
            ids: vec![expert],
            rows: 1,
            used: vec![1],
            demand: true,
        },
        leases: Some(vec![Leased {
            expert,
            load: n,
            tag: n,
            ended: false,
        }]),
        error: None,
        pinned: false,
    };
    Line { at, event }
}

#[test]
fn a_call_on_another_thread_finds_what_an_earlier_one_let_go_of() {
    let line = |at, event| Line { at, event };
    // One slot: the second request, on another thread and not retried, has room only once the first's lease is let go of, which
    // was let go of as the first was ready, the second asked a nanosecond later.
    let lines = [
        call(0.0, 1, 1, 1),
        line(
            0.001,
            Event::Ended {
                load: 1,
                end: End::Loaded,
            },
        ),
        line(0.001, Event::Released { tag: 1 }),
        call(0.001_000_001, 2, 2, 2),
        line(
            0.002,
            Event::Ended {
                load: 2,
                end: End::Loaded,
            },
        ),
        line(0.003, Event::Released { tag: 2 }),
    ];
    // Whichever thread runs first, many times over.
    for _ in 0..50 {
        let store = OnDemand::new(Arc::new(Backend::new()), 1, Reads(Duration::ZERO)).unwrap();
        let replayed = reads::replay(&lines, &store, (Pace::Reacting, PATIENCE), |_: &str| {});
        assert!(replayed.complete(), "{:?}", replayed.divergence);
        assert_eq!(replayed.divergence.failed, 0);
    }
}
