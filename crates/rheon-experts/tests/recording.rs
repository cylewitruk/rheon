//! Recording a store's calls and loads, for replay.
#![allow(clippy::unwrap_in_result, reason = "a fake reader")]

use std::{
    assert_matches,
    borrow::Cow,
    ops::Range,
    sync::{Arc, Condvar, Mutex, mpsc},
    thread,
    time::{Duration, Instant},
};

use rheon_backend_cpu::Backend;
use rheon_core::{
    Completion as _, Error, ExpertKey, ExpertStore as _, Lease, Priority, RequestScope, Result,
};
use rheon_experts::{OnDemand, Reader, Recording};
use serde_json::Value;

/// One part per expert, full of its id, whose reads a gate can hold up.
#[derive(Clone, Default)]
struct Gated(Arc<(Mutex<bool>, Condvar)>);

impl Gated {
    fn close(&self) {
        *self.0.0.lock().unwrap() = true;
    }

    fn open(&self) {
        *self.0.0.lock().unwrap() = false;
        self.0.1.notify_all();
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
        let mut closed = self.0.0.lock().unwrap();
        while *closed {
            closed = self.0.1.wait(closed).unwrap();
        }
        Ok(Cow::Owned(vec![u8::try_from(key.expert).unwrap(); 8]))
    }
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
fn a_recording_notes_calls_loads_and_each_lease_let_go_of() {
    let (_, recording, store) = store(4, 0);
    let first = {
        let _scope = RequestScope::open();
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
    let _scope = RequestScope::open();
    for _ in 0..2 {
        assert_matches!(ask(&store, &[2], Priority::Demand), Err(Error::Pinned));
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
