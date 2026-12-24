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

/// `live` replayed on a store of `slots` at `pace`: its predicted time per token.
fn predicted(live: &[Line], slots: u32, pace: Pace) -> Tokens {
    let (store, recording) = store(slots);
    let replayed = reads::replay(live, &store, (pace, PATIENCE), &recording);
    assert!(replayed.complete(), "{:?}", replayed.divergence);
    assert_eq!(replayed.woken, 0);
    reads::tokens(&replayed.marks).unwrap()
}

/// How far a predicted change in time per token may be from the live change, as a share of it, on a host that may be busy: live runs
/// alone spread up to 15% there.
const CHANGE: f64 = 0.5;

/// How often it is tried. A busy host stretches some runs' sleeps more than others', which spoils a try; a prediction that is wrong is
/// wrong every time.
const TRIES: usize = 5;

/// `predicted` goes the way `live` does, and is within [`CHANGE`] of it.
fn close(predicted: f64, live: f64) -> bool {
    predicted.signum() == live.signum() && (predicted - live).abs() <= live.abs() * CHANGE
}

/// What one try finds, replaying at `pace`: how many milliseconds a token takes more with little room than with room for every expert, live,
/// then as each run's replay under the other's store predicts it.
fn change(pace: Pace) -> Change {
    let (all, few) = (recorded(ALL), recorded(FEW));
    let [all_ms, few_ms] = [&all, &few].map(|lines| {
        let tokens = reads::tokens(lines).unwrap();
        assert_eq!(tokens.tokens, usize::from(TOKENS));
        tokens.mean_ms
    });
    Change {
        all_ms,
        live: few_ms - all_ms,
        from_all: predicted(&all, FEW, pace).mean_ms - all_ms,
        from_few: few_ms - predicted(&few, ALL, pace).mean_ms,
    }
}

/// What [`change`] finds.
#[derive(Debug)]
struct Change {
    /// With room for every expert, live.
    all_ms: f64,
    live: f64,
    from_all: f64,
    from_few: f64,
}

impl Change {
    /// Whether both predictions are close to the live change, which is large: little room misses often, and each miss waits a read.
    fn predicted(&self) -> bool {
        self.live > self.all_ms * 0.4
            && close(self.from_all, self.live)
            && close(self.from_few, self.live)
    }
}

#[test]
fn a_reacting_replay_predicts_the_change_in_time_per_token_under_another_store() {
    let mut spoiled = Vec::new();
    for _ in 0..TRIES {
        let change = change(Pace::Reacting);
        if change.predicted() {
            return;
        }
        spoiled.push(change);
    }
    panic!("no try predicted the change: {spoiled:#?}");
}

/// Trying again lets no wrong prediction through: a clock that doesn't react keeps the recorded times, however busy the host is, so it
/// predicts no change.
#[test]
fn a_replay_that_does_not_react_predicts_no_change() {
    let change = change(Pace::Recorded);
    assert!(!change.predicted(), "{change:?}");
}

#[test]
fn tokens_whose_requests_all_hit_are_predicted_at_their_recorded_intervals() {
    // With room for every expert, tokens after the first eight find all theirs held, live and replayed.
    let all = recorded(ALL);
    let ended = reads::ends(&all);
    let token = |lines: &[Line]| -> Vec<f64> {
        (lines.iter())
            .filter(|line| matches!(&line.event, Event::Mark { label } if label == "token"))
            .map(|line| line.at)
            .collect()
    };
    let warm = token(&all)[7];
    let waited = (reads::requests(&all).iter())
        .filter(|request| request.first > warm)
        .filter_map(|request| reads::wait(request, &ended))
        .fold(0.0, f64::max);
    assert_eq!(waited, 0.0);

    // Their waits made no difference, however late the replay's own threads woke: each comes as long after the one before as live.
    let (store, recording) = store(ALL);
    let replayed = reads::replay(&all, &store, (Pace::Reacting, PATIENCE), &recording);
    assert!(replayed.complete(), "{:?}", replayed.divergence);
    assert_eq!(replayed.woken, 0);
    let intervals =
        |times: Vec<f64>| -> Vec<f64> { times[7..].windows(2).map(|w| w[1] - w[0]).collect() };
    let (live, predicted) = (intervals(token(&all)), intervals(token(&replayed.marks)));
    assert_eq!(live.len(), predicted.len());
    for (live, predicted) in live.iter().zip(&predicted) {
        assert!(
            (live - predicted).abs() < 1e-9,
            "{predicted} s against {live} s live"
        );
    }
}

#[test]
fn a_replay_at_recorded_times_keeps_them() {
    let all = recorded(ALL);
    let (store, recording) = store(FEW);
    let replayed = reads::replay(&all, &store, (Pace::Recorded, PATIENCE), &recording);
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
        let recording = Recording::new();
        let store = OnDemand::new(Arc::new(Backend::new()), 1, Reads(Duration::ZERO)).unwrap();
        assert!(store.record(Arc::clone(&recording)));
        let replayed = reads::replay(&lines, &store, (Pace::Reacting, PATIENCE), &recording);
        assert!(replayed.complete(), "{:?}", replayed.divergence);
        assert_eq!(replayed.divergence.failed, 0);
    }
}
