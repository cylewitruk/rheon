//! Recording a store's calls and loads, for replay.
#![allow(clippy::unwrap_in_result, reason = "a fake reader")]

use std::{
    assert_matches,
    borrow::Cow,
    ops::Range,
    panic::{self, AssertUnwindSafe},
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant, UNIX_EPOCH},
};

use rheon_backend_cpu::Backend;
use rheon_core::{
    Completion as _, Error, ExpertKey, ExpertStore as _, Lease, Priority, RequestScope, Result,
};
use rheon_experts::{
    OnDemand, Reader, Recording,
    recording::{self, End, Event},
};
use serde_json::Value;

/// One part per expert, full of its id, whose reads a gate can hold up. It counts reads begun, can panic, and can mark in a
/// recording, as each read begins, `read {expert}`.
#[derive(Clone, Default)]
struct Gated(Arc<Gate>);

#[derive(Default)]
struct Gate {
    closed: Mutex<bool>,
    opened: Condvar,
    started: AtomicUsize,
    panics: AtomicBool,
    watched: Mutex<Option<Arc<Recording>>>,
}

impl Gated {
    fn close(&self) {
        *self.0.closed.lock().unwrap() = true;
    }

    fn open(&self) {
        *self.0.closed.lock().unwrap() = false;
        self.0.opened.notify_all();
    }

    fn started(&self) -> usize {
        self.0.started.load(Ordering::SeqCst)
    }
}

impl Reader for Gated {
    fn size(&self) -> usize {
        8
    }

    fn parts(&self, _: ExpertKey) -> Result<Vec<Range<usize>>> {
        // The whole record is one part.
        Ok(std::iter::once(0..8).collect())
    }

    fn read(&self, key: ExpertKey, _: usize) -> Result<Cow<'_, [u8]>> {
        self.0.started.fetch_add(1, Ordering::SeqCst);
        if let Some(recording) = self.0.watched.lock().unwrap().as_ref() {
            recording.mark(&format!("read {}", key.expert));
        }
        let mut closed = self.0.closed.lock().unwrap();
        while *closed {
            closed = self.0.opened.wait(closed).unwrap();
        }
        drop(closed);
        assert!(
            !self.0.panics.load(Ordering::SeqCst),
            "a reader that panics"
        );
        Ok(Cow::Owned(vec![u8::try_from(key.expert).unwrap(); 8]))
    }
}

/// Every load the recording issued ended exactly once; how each ended, by expert.
fn ends(recording: &Recording) -> Vec<(u16, End)> {
    let lines = recording.lines();
    let issued: Vec<(u64, u16)> = (lines.iter())
        .filter_map(|line| match line.event {
            Event::Issued { load, expert, .. } => Some((load, expert)),
            _ => None,
        })
        .collect();
    (issued.into_iter())
        .map(|(load, expert)| {
            let ended: Vec<End> = (lines.iter())
                .filter_map(|line| match line.event {
                    Event::Ended { load: l, end } if l == load => Some(end),
                    _ => None,
                })
                .collect();
            assert_eq!(
                ended.len(),
                1,
                "load {load} of expert {expert} ended {ended:?}"
            );
            (expert, ended[0])
        })
        .collect()
}

fn store(slots: u32, threads: usize) -> (Gated, Arc<Recording>, OnDemand<Backend, Gated>) {
    let gated = Gated::default();
    let recording = Recording::new();
    let store = OnDemand::new(Arc::new(Backend::new()), slots, gated.clone())
        .unwrap()
        .with_recording(Arc::clone(&recording))
        .with_workers(threads)
        .unwrap();
    (gated, recording, store)
}

/// The recording's lines after its header, which is checked.
fn lines(recording: &Recording) -> Vec<Value> {
    let mut out = Vec::new();
    recording.write(&mut out).unwrap();
    let mut lines = (String::from_utf8(out).unwrap().lines())
        .map(|line| serde_json::from_str::<Value>(line).unwrap())
        .collect::<Vec<_>>();
    let header = lines.remove(0);
    assert_eq!(header["recording"], "rheon-store-calls");
    assert_eq!(header["version"], 1);
    let began = recording.began().duration_since(UNIX_EPOCH).unwrap();
    assert_eq!(header["began"].as_f64(), Some(began.as_secs_f64()));
    let times: Vec<f64> = lines.iter().map(|l| l["at"].as_f64().unwrap()).collect();
    assert!(times.is_sorted(), "{times:?}");
    lines
}

fn of<'a>(lines: &'a [Value], kind: &str) -> Vec<&'a Value> {
    lines.iter().filter(|l| l["e"] == kind).collect()
}

fn ask(
    store: &OnDemand<Backend, Gated>,
    ids: &[u16],
    prio: Priority,
) -> Result<Vec<Lease<Backend>>> {
    store.request(0, ids, prio)
}

fn until(mut done: impl FnMut() -> bool) {
    let start = Instant::now();
    while !done() {
        assert!(start.elapsed() < Duration::from_secs(5), "waited too long");
        thread::yield_now();
    }
}

#[test]
fn a_lease_is_ready_when_its_load_ended() {
    // One thread that reads, held up: the lease's load hasn't ended.
    let (gated, recording, store) = store(4, 1);
    gated.close();
    let leases = ask(&store, &[1], Priority::Demand).unwrap();
    let tag = leases[0].tag().unwrap();
    assert_eq!(recording.ready(tag), None);

    gated.open();
    leases[0].loaded().wait_host().unwrap();
    let ready = recording.ready(tag).unwrap();
    assert!(ready <= Instant::now());

    // A later lease of the same expert is bound to the load that had ended: ready as it was.
    let again = ask(&store, &[1], Priority::Demand).unwrap();
    assert_eq!(recording.ready(again[0].tag().unwrap()), Some(ready));
}

#[test]
fn a_load_noted_ended_twice_is_ready_at_the_earlier() {
    let recording = Recording::new();
    let call = recording::Call::Stay { layer: 0 };
    let leased = [recording::Leased {
        expert: 1,
        load: 9,
        tag: 5,
        ended: false,
    }];
    recording.call(Instant::now(), call, Ok(&leased));
    let (earlier, later) = (Instant::now(), Instant::now() + Duration::from_millis(1));

    // Reported later first.
    recording.ending(later, 9);
    recording.ending(earlier, 9);
    assert_eq!(recording.ready(5), Some(earlier));
    assert_eq!(recording.ready(6), None);
}

#[test]
fn a_recording_notes_calls_loads_and_each_lease_let_go_of() {
    let (_, recording, store) = store(4, 0);
    let first = {
        let _scope = RequestScope::open(true);
        ask(&store, &[1, 2], Priority::Demand).unwrap()
    };
    let again = ask(&store, &[2], Priority::Prefetch).unwrap();
    recording.mark("decoding");
    drop(first);
    drop(again);
    let lines = lines(&recording);
    let calls = of(&lines, "call");
    assert_eq!(calls.len(), 2);
    let call = &calls[0];
    assert_eq!(call["call"]["request"]["ids"], serde_json::json!([1, 2]));
    assert_eq!(call["call"]["request"]["demand"], true);
    assert_eq!(call["scope"][1], 0);
    assert!(calls[1]["scope"].is_null());
    let issued = of(&lines, "issued");
    assert_eq!(issued.len(), 2, "the second call reads nothing");
    // Each lease is bound to its own load; the second call's to the same load as the first's expert 2, which had ended.
    let leases = call["leases"].as_array().unwrap();
    assert_eq!(leases[0]["load"], issued[0]["load"]);
    assert_eq!(leases[1]["load"], issued[1]["load"]);
    assert_eq!(calls[1]["leases"][0]["load"], leases[1]["load"]);
    assert_eq!(calls[1]["leases"][0]["ended"], true);
    assert_eq!(of(&lines, "committed").len(), 2);
    let ended = of(&lines, "ended");
    assert!(ended.iter().all(|e| e["end"] == "loaded"));
    // Every tag is let go of once.
    let mut tags: Vec<_> = (calls.iter())
        .flat_map(|c| c["leases"].as_array().unwrap())
        .map(|l| l["tag"].as_u64().unwrap())
        .collect();
    let mut released: Vec<_> = of(&lines, "released")
        .iter()
        .map(|r| r["tag"].as_u64().unwrap())
        .collect();
    tags.sort_unstable();
    released.sort_unstable();
    assert_eq!(tags, released);
    assert_eq!(of(&lines, "mark")[0]["label"], "decoding");
}

#[test]
fn a_load_that_ends_within_its_call_is_bound_as_not_ended() {
    // With no threads that read, the request reads the expert itself.
    let (_, recording, store) = store(2, 0);
    let leases = ask(&store, &[3], Priority::Demand).unwrap();
    assert!(leases[0].loaded().poll().is_some());
    let lines = lines(&recording);
    assert_eq!(of(&lines, "call")[0]["leases"][0]["ended"], false);
}

#[test]
fn a_requests_attempts_in_one_scope_are_numbered() {
    let (_, recording, store) = store(1, 0);
    let held = ask(&store, &[1], Priority::Demand).unwrap();
    let _scope = RequestScope::open(true);
    for _ in 0..2 {
        assert_matches!(ask(&store, &[2], Priority::Demand), Err(Error::Pinned(_)));
    }
    drop(held);
    let leases = ask(&store, &[2], Priority::Demand).unwrap();
    let lines = lines(&recording);
    let calls = &of(&lines, "call")[1..];
    let scope = calls[0]["scope"][0].clone();
    for (attempt, call) in calls.iter().enumerate() {
        assert_eq!(call["scope"], serde_json::json!([scope, attempt]));
    }
    assert_eq!(calls[0]["pinned"], true);
    assert!(calls[2]["leases"].is_array());
    drop(leases);
}

#[test]
fn a_guess_let_go_of_before_its_read_is_abandoned_and_never_checked() {
    let (gated, recording, store) = store(4, 1);
    let (to_checker, handed) = mpsc::channel();
    let store = store.with_checker(to_checker);
    gated.close();
    // The only thread reads expert 1, and waits at the gate.
    let needed = ask(&store, &[1], Priority::Demand).unwrap();
    let dropped = ask(&store, &[2], Priority::Prefetch).unwrap();
    let kept = ask(&store, &[3], Priority::Prefetch).unwrap();
    drop(dropped);
    gated.open();
    needed[0].loaded().wait_host().unwrap();
    kept[0].loaded().wait_host().unwrap();
    // The checker gets the loads read, with their bytes, and not the one given up.
    let mut got: Vec<(u64, Lease<Backend>)> = Vec::new();
    until(|| {
        got.extend(handed.try_iter());
        got.len() >= 2
    });
    for (_, lease) in &got {
        lease.loaded().wait_host().unwrap();
        let byte = u8::try_from(lease.key().expert).unwrap();
        assert_eq!(lease.buffer().to_bytes(), vec![byte; 8]);
    }
    let mut experts: Vec<_> = got.iter().map(|(_, l)| l.key().expert).collect();
    experts.sort_unstable();
    assert_eq!(experts, [1, 3]);

    // A load's end is noted after its completion is published.
    assert!(recording.settled(Duration::from_secs(5)));
    let lines = lines(&recording);
    let issued = of(&lines, "issued");
    let load_of =
        |expert: u16| issued.iter().find(|i| i["expert"] == expert).unwrap()["load"].clone();
    let end_of = |expert: u16| {
        let load = load_of(expert);
        of(&lines, "ended")
            .iter()
            .find(|e| e["load"] == load)
            .map(|e| e["end"].clone())
    };
    assert_eq!(end_of(2), Some(Value::from("abandoned")));
    assert_eq!(end_of(3), Some(Value::from("loaded")));
    let committed: Vec<_> = of(&lines, "committed")
        .iter()
        .map(|c| c["load"].clone())
        .collect();
    assert!(!committed.contains(&load_of(2)));
    let mut checked_loads: Vec<_> = got.iter().map(|(load, _)| Value::from(*load)).collect();
    let mut committed = committed;
    checked_loads.sort_by_key(Value::as_u64);
    committed.sort_by_key(Value::as_u64);
    assert_eq!(checked_loads, committed);
    drop((needed, kept));
}

#[test]
fn a_guess_reclaimed_for_a_needed_one_ends_once() {
    let (gated, recording, store) = store(4, 1);
    gated.close();
    let first = ask(&store, &[1], Priority::Demand).unwrap();
    until(|| gated.started() == 1);
    // Queued behind expert 1, and let go of: the next needed request takes it back.
    drop(ask(&store, &[2], Priority::Prefetch).unwrap());
    let second = ask(&store, &[3], Priority::Demand).unwrap();
    gated.open();
    first
        .iter()
        .chain(&second)
        .for_each(|l| l.loaded().wait_host().unwrap());
    assert!(recording.settled(Duration::from_secs(5)));
    let ends = ends(&recording);
    assert!(ends.contains(&(2, End::Abandoned)), "{ends:?}");
    assert!(ends.contains(&(1, End::Loaded)) && ends.contains(&(3, End::Loaded)));
}

#[test]
fn loads_of_a_request_that_finds_no_room_end_as_abandoned() {
    let (_, recording, store) = store(2, 0);
    let held = ask(&store, &[1], Priority::Demand).unwrap();
    // Expert 2 takes the last slot; expert 3 finds none.
    assert_matches!(
        ask(&store, &[2, 3], Priority::Demand),
        Err(Error::Pinned(_))
    );
    drop(held);
    assert_eq!(ends(&recording), [(1, End::Loaded), (2, End::Abandoned)]);
}

#[test]
fn loads_a_dropped_store_never_began_end_as_abandoned() {
    let (gated, recording, store) = store(4, 1);
    gated.close();
    let first = ask(&store, &[1], Priority::Demand).unwrap();
    until(|| gated.started() == 1);
    let queued = ask(&store, &[2], Priority::Prefetch).unwrap();
    drop(store);
    gated.open();
    first[0].loaded().wait_host().unwrap();
    assert!(recording.settled(Duration::from_secs(5)));
    assert_eq!(ends(&recording), [(1, End::Loaded), (2, End::Abandoned)]);
    drop(queued);
}

#[test]
fn a_load_whose_reader_panics_in_the_request_ends_as_abandoned() {
    let (gated, recording, store) = store(2, 0);
    gated.0.panics.store(true, Ordering::SeqCst);
    let asked = panic::catch_unwind(AssertUnwindSafe(|| ask(&store, &[1], Priority::Demand)));
    assert!(asked.is_err());
    assert_eq!(ends(&recording), [(1, End::Abandoned)]);
}

#[test]
fn a_load_is_committed_to_before_any_of_it_is_read() {
    let gated = Gated::default();
    let recording = Recording::new();
    *gated.0.watched.lock().unwrap() = Some(Arc::clone(&recording));
    // Pieces of 2 bytes, so two threads read the same load at once.
    let store = OnDemand::new(Arc::new(Backend::new()), 8, gated.clone())
        .unwrap()
        .with_recording(Arc::clone(&recording))
        .with_pieces(2)
        .with_workers(2)
        .unwrap();
    for expert in 0..6 {
        ask(&store, &[expert], Priority::Demand).unwrap()[0]
            .loaded()
            .wait_host()
            .unwrap();
    }
    assert!(gated.started() >= 6 * 4);
    assert!(recording.settled(Duration::from_secs(5)));
    // Each expert is loaded once: its load's commitment comes no later than the first read of it.
    let lines = recording.lines();
    for expert in 0..6 {
        let load = lines
            .iter()
            .find_map(|line| match line.event {
                Event::Issued {
                    load, expert: e, ..
                } if e == expert => Some(load),
                _ => None,
            })
            .unwrap();
        let committed = lines
            .iter()
            .find(|line| line.event == Event::Committed { load })
            .unwrap()
            .at;
        let read = format!("read {expert}");
        let first = lines
            .iter()
            .find(|line| matches!(&line.event, Event::Mark { label } if *label == read))
            .unwrap()
            .at;
        assert!(
            committed <= first,
            "expert {expert}: committed at {committed}, read at {first}"
        );
    }
}

#[test]
fn a_guess_let_go_of_while_it_is_read_is_read_and_checked() {
    let (gated, recording, store) = store(4, 1);
    let (to_checker, handed) = mpsc::channel();
    let store = store.with_checker(to_checker);
    gated.close();
    let guess = ask(&store, &[4], Priority::Prefetch).unwrap();
    until(|| gated.started() == 1);
    let loaded = guess[0].loaded().clone();
    drop(guess);
    gated.open();
    loaded.wait_host().unwrap();
    assert!(recording.settled(Duration::from_secs(5)));
    store.stop_checking();
    let got: Vec<(u64, Lease<Backend>)> = handed.iter().collect();
    assert_eq!(got.len(), 1);
    assert_eq!(got[0].1.buffer().to_bytes(), vec![4; 8]);
    assert_eq!(ends(&recording), [(4, End::Loaded)]);
}

#[test]
fn a_request_after_one_that_found_no_room_gets_a_load_of_its_own() {
    // Recording off: the store's own behaviour.
    let gated = Gated::default();
    let store = OnDemand::new(Arc::new(Backend::new()), 2, gated).unwrap();
    let held = ask(&store, &[1], Priority::Demand).unwrap();
    // Expert 2 takes the last slot, and is given up when expert 3 finds none.
    assert_matches!(
        ask(&store, &[2, 3], Priority::Demand),
        Err(Error::Pinned(_))
    );
    let again = ask(&store, &[2], Priority::Demand).unwrap();
    again[0].loaded().wait_host().unwrap();
    assert_eq!(again[0].buffer().to_bytes(), vec![2; 8]);
    drop(held);
}

#[test]
fn a_store_keeps_the_first_checker_it_is_given() {
    let (_, _, store) = store(2, 0);
    let (first, from_first) = mpsc::channel();
    let (second, from_second) = mpsc::channel();
    assert!(store.check_with(first));
    assert!(!store.check_with(second));
    drop(ask(&store, &[1], Priority::Demand).unwrap());
    store.stop_checking();
    assert_eq!(from_first.iter().count(), 1);
    assert_eq!(from_second.iter().count(), 0);
}

#[test]
fn a_recording_reads_back_with_its_start_and_without() {
    let recording = Recording::new();
    recording.mark("decoding");
    let mut out = Vec::new();
    recording.write(&mut out).unwrap();
    let read = recording::read(out.as_slice()).unwrap();
    assert_matches!(read.as_slice(), [line] if line.event == Event::Mark { label: "decoding".into() });
    // A header written before it noted when it began.
    let old = "{\"recording\":\"rheon-store-calls\",\"version\":1}\n{\"at\":0.5,\"e\":\"mark\",\"label\":\"decoding\"}\n";
    assert_eq!(recording::read(old.as_bytes()).unwrap().len(), 1);
}
