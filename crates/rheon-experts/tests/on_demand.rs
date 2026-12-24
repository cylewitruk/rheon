//! Loading experts when they are asked for.
#![allow(clippy::unwrap_in_result, reason = "a fake reader")]

use std::{
    assert_matches,
    borrow::Cow,
    collections::HashMap,
    io, mem,
    ops::Range,
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

use rheon_backend_cpu::Backend;
use rheon_core::{
    Activations, Completion as _, DType, Dense, DenseLayout, Error, Expert, ExpertCatalog,
    ExpertKey, ExpertStore as _, Lease, Priority, RecordLayout, Result, Set, TensorDesc,
    TensorFile,
};
use rheon_experts::{
    AccessError, Faded, Fading, Hosted, Keep, MemoryReader, Most, OnDemand, PlacementError,
    Popular, Popularity, Reader, Recent, SourceReader,
};
use rheon_testing::cause;

const fn key(expert: u16) -> ExpertKey {
    ExpertKey { layer: 0, expert }
}

/// Two parts per expert, full of its id. It counts reads, can fail them, and can hold them up.
#[derive(Default)]
struct Shared {
    started: AtomicUsize,
    reads: AtomicUsize,
    fail: AtomicBool,
    short: AtomicBool,
    panic: AtomicBool,
    no_places: AtomicBool,
    order: Mutex<Vec<u16>>,
    gate: Mutex<bool>,
    opened: Condvar,
}

#[derive(Clone, Default)]
struct Fake(Arc<Shared>);

/// Expert 9's record is longer than the others'.
const fn lens(expert: u16) -> [usize; 2] {
    if expert == 9 { [8, 24] } else { [8, 8] }
}

impl Reader for Fake {
    fn size(&self) -> usize {
        40
    }

    fn parts(&self, key: ExpertKey) -> Result<Vec<Range<usize>>> {
        if self.0.no_places.load(Ordering::SeqCst) {
            return Err(Error::request(AccessError::Missing { key }));
        }
        if key.expert > 9 {
            return Err(Error::request(AccessError::Missing { key }));
        }
        let [a, b] = lens(key.expert);
        Ok(vec![0..a, 16..16 + b])
    }

    fn read(&self, key: ExpertKey, part: usize) -> Result<Cow<'_, [u8]>> {
        self.0.started.fetch_add(1, Ordering::SeqCst);
        self.0.order.lock().unwrap().push(key.expert);
        let mut closed = self.0.gate.lock().unwrap();
        while *closed {
            closed = self.0.opened.wait(closed).unwrap();
        }
        drop(closed);
        self.0.reads.fetch_add(1, Ordering::SeqCst);
        assert!(!self.0.panic.load(Ordering::SeqCst), "a reader that panics");
        if self.0.fail.load(Ordering::SeqCst) {
            return Err(Error::Io(io::ErrorKind::UnexpectedEof.into()));
        }
        let short = usize::from(self.0.short.load(Ordering::SeqCst) && part == 1);
        let byte = u8::try_from(key.expert).unwrap() + 1;
        Ok(Cow::Owned(vec![byte; lens(key.expert)[part] - short]))
    }

    /// From what [`read`](Self::read) gives, checked against the part's length, without asking for places again.
    fn read_into(&self, key: ExpertKey, part: usize, at: usize, to: &mut [u8]) -> Result<()> {
        let bytes = self.read(key, part)?;
        let len = lens(key.expert)[part];
        let piece = (bytes.len() == len)
            .then(|| bytes.get(at..at + to.len()))
            .flatten();
        let piece = piece.ok_or_else(|| {
            Error::mismatch(AccessError::Bounds {
                key,
                part,
                at,
                bytes: to.len(),
                held: bytes.len(),
                placed: Some(len),
            })
        })?;
        to.copy_from_slice(piece);
        Ok(())
    }
}

impl Fake {
    fn reads(&self) -> usize {
        self.0.reads.load(Ordering::SeqCst)
    }

    fn close(&self) {
        *self.0.gate.lock().unwrap() = true;
    }

    fn open(&self) {
        *self.0.gate.lock().unwrap() = false;
        self.0.opened.notify_all();
    }
}

fn store(slots: u32) -> (Fake, Arc<OnDemand<Backend, Fake>>) {
    let fake = Fake::default();
    let store = OnDemand::new(Arc::new(Backend::new()), slots, fake.clone()).unwrap();
    (fake, Arc::new(store))
}

fn request(store: &OnDemand<Backend, Fake>, ids: &[u16]) -> Result<Vec<Lease<Backend>>> {
    store.request(0, ids, Priority::Demand)
}

fn check(lease: &Lease<Backend>) {
    lease.loaded().wait_host().unwrap();
    let expert = lease.key().expert;
    let byte = u8::try_from(expert).unwrap() + 1;
    let bytes = lease.buffer().to_bytes();
    let [a, b] = lens(expert);
    assert_eq!(bytes[..a], vec![byte; a]);
    assert_eq!(bytes[16..16 + b], vec![byte; b]);
}

fn ids(leases: &[Lease<Backend>]) -> Vec<u16> {
    leases.iter().map(|l| l.key().expert).collect()
}

#[test]
fn leases_come_in_the_order_asked_for_repeats_included() {
    let (fake, store) = store(4);
    drop(request(&store, &[5]).unwrap());
    // 5 is a hit between two misses.
    let leases = request(&store, &[7, 5, 2, 7, 5]).unwrap();
    assert_eq!(ids(&leases), [7, 5, 2, 7, 5]);
    leases.iter().for_each(check);
    assert_eq!(fake.reads(), 3 * 2);
}

#[test]
fn held_experts_stay_only_if_the_store_is_told_they_may() {
    let (_, store) = store(4);
    request(&store, &[3, 1]).unwrap().iter().for_each(check);
    assert!(store.stay(0).unwrap().is_empty(), "not told");
    store.set_stay(true);
    // Those it holds, by number; none of another layer.
    assert_eq!(ids(&store.stay(0).unwrap()), [1, 3]);
    assert!(store.stay(1).unwrap().is_empty());
    // One whose read failed isn't named.
    let (fake, store) = self::store(4);
    store.set_stay(true);
    request(&store, &[2]).unwrap().iter().for_each(check);
    fake.0.fail.store(true, Ordering::SeqCst);
    let failed = request(&store, &[5]).unwrap();
    assert!(failed[0].loaded().wait_host().is_err());
    assert_eq!(ids(&store.stay(0).unwrap()), [2]);
}

#[test]
fn the_least_recently_used_expert_is_evicted() {
    let (fake, store) = store(2);
    for id in [1, 2, 1, 3] {
        request(&store, &[id]).unwrap().iter().for_each(check);
    }
    // 3 took 2's place, so 1 is still there.
    let before = fake.reads();
    drop(request(&store, &[1, 3]).unwrap());
    assert_eq!(fake.reads(), before);
    drop(request(&store, &[2]).unwrap());
    assert_eq!(fake.reads(), before + 2);
}

/// An expert that the device has given up comes back from host memory without a read; once host memory has given it up too,
/// it is read again. Its bytes are the same each time.
#[test]
fn experts_given_up_come_back_from_host_memory_then_from_the_reader() {
    let fake = Fake::default();
    // A slot on the device, and room for two of the 16-byte records in host memory.
    let hosted = Hosted::new(fake.clone(), 32);
    let store = OnDemand::new(Arc::new(Backend::new()), 1, hosted).unwrap();
    let ask = |id: u16| {
        let before = fake.reads();
        let leases = store.request(0, &[id], Priority::Demand).unwrap();
        leases.iter().for_each(check);
        fake.reads() - before
    };
    assert_eq!([ask(1), ask(2)], [2, 2]);
    // Out of the device, kept in host memory.
    assert_eq!([ask(1), ask(2), ask(1)], [0, 0, 0]);
    // A third pushes out the one read longest ago: 2.
    assert_eq!([ask(3), ask(1), ask(2)], [2, 0, 2]);
}

/// While host memory reads an expert, a second request for it is told its places from there, also when the reader can't tell
/// them any more, and shares its load.
#[test]
fn a_request_while_host_memory_reads_an_expert_needs_nothing_of_the_reader() {
    let fake = Fake::default();
    let store = Arc::new(
        OnDemand::new(Arc::new(Backend::new()), 3, Hosted::new(fake.clone(), 1000)).unwrap(),
    );
    fake.close();
    let first = thread::spawn({
        let store = Arc::clone(&store);
        move || {
            store
                .request(0, &[1], Priority::Demand)
                .map(|l| ids(&l))
                .unwrap()
        }
    });
    while fake.0.started.load(Ordering::SeqCst) == 0 {
        thread::yield_now();
    }
    fake.0.no_places.store(true, Ordering::SeqCst);
    // It gets its lease while the read is still held up; if it waited for the read, the gate opens before the test fails.
    let (sent, received) = std::sync::mpsc::channel();
    thread::spawn({
        let store = Arc::clone(&store);
        move || sent.send(store.request(0, &[1], Priority::Demand)).unwrap()
    });
    let second = received.recv_timeout(Duration::from_secs(5));
    fake.open();
    let second = second.expect("a lease while the read is held up").unwrap();
    assert_eq!(first.join().unwrap(), [1]);
    second.iter().for_each(check);
    assert_eq!(fake.reads(), 2);
}

/// A store of `slots` slots that keeps the two most popular experts.
fn popular(slots: u32) -> (Fake, OnDemand<Backend, Fake, Popular>) {
    let by = Popularity {
        most: Most::Experts(2),
        fading: Fading::once(100.0),
        every: 3,
        margin: 1.0,
        ready: true,
    };
    let rule = Popular::new(by, Recent::default()).unwrap();
    let fake = Fake::default();
    let backend = Arc::new(Backend::new());
    let store = OnDemand::with_rule(backend, slots, fake.clone(), rule).unwrap();
    (fake, store)
}

fn ask<K: Keep>(store: &OnDemand<Backend, Fake, K>, ids: &[u16]) {
    for lease in store.request(0, ids, Priority::Demand).unwrap() {
        check(&lease);
    }
}

#[test]
fn popular_experts_stay_while_others_come_and_go() {
    let (fake, store) = popular(3);
    for _ in 0..3 {
        ask(&store, &[1, 2]);
    }
    let reads = fake.reads();
    for expert in 3..9 {
        ask(&store, &[expert]);
    }
    assert_eq!(fake.reads(), reads + 6 * 2);
    ask(&store, &[1, 2]);
    assert_eq!(fake.reads(), reads + 6 * 2);
    // The least recent rule reads both again.
    let (fake, store) = self::store(3);
    for _ in 0..3 {
        ask(&store, &[1, 2]);
    }
    for expert in 3..9 {
        ask(&store, &[expert]);
    }
    let reads = fake.reads();
    ask(&store, &[1, 2]);
    assert_eq!(fake.reads(), reads + 2 * 2);
}

/// What is kept never stands in the way of what is needed.
#[test]
fn popular_experts_go_if_there_is_no_other_room() {
    let (_, store) = popular(2);
    for _ in 0..2 {
        ask(&store, &[1, 2]);
    }
    ask(&store, &[1]);
    ask(&store, &[3]);
    let held = [1, 2, 3].map(|expert| store.is_reserved(key(expert)));
    assert_eq!(held, [true, false, true]);
    ask(&store, &[4, 5]);
}

#[test]
fn popular_experts_are_ready_while_they_are_loaded() {
    let (_, store) = popular(3);
    let ready = |store: &OnDemand<_, _, _>| [1, 2, 3, 4].map(|expert| store.is_ready(key(expert)));
    ask(&store, &[1, 2]);
    ask(&store, &[1, 2]);
    assert_eq!(ready(&store), [false; 4]);
    ask(&store, &[3]);
    assert_eq!(ready(&store), [true, true, false, false]);
    // All are needed at once, so one of the group goes, and its slot isn't ready for another.
    ask(&store, &[1, 3, 4]);
    assert_eq!(ready(&store), [true, false, false, false]);
    // It is again once it's back.
    ask(&store, &[2]);
    assert_eq!(ready(&store), [true, true, false, false]);
}

/// A slot whose load fails isn't ready, also while its lease lives and another slot loads the same expert.
#[test]
fn failed_loads_are_not_ready() {
    let (fake, store) = popular(3);
    for _ in 0..3 {
        ask(&store, &[1]);
    }
    for expert in [2, 3, 4] {
        ask(&store, &[expert]);
    }
    ask(&store, &[2, 3, 4]);
    assert!(!store.is_reserved(key(1)));
    fake.0.fail.store(true, Ordering::SeqCst);
    let failed = store.request(0, &[1], Priority::Demand).unwrap();
    failed[0].loaded().wait_host().unwrap_err();
    let before = store.ready_slots();
    fake.0.fail.store(false, Ordering::SeqCst);
    ask(&store, &[1]);
    assert!(store.is_ready(key(1)));
    assert_eq!(store.ready_slots(), before + 1);
}

/// The same if the reader panics.
#[test]
fn abandoned_loads_are_not_ready() {
    let (fake, store) = popular(3);
    for _ in 0..3 {
        ask(&store, &[1, 2]);
    }
    ask(&store, &[3, 4, 5]);
    assert_eq!(store.ready_slots(), 0);
    fake.0.panic.store(true, Ordering::SeqCst);
    let store = &store;
    let panicked = thread::scope(|scope| {
        let request = scope.spawn(move || store.request(0, &[1, 2], Priority::Demand));
        request.join().is_err()
    });
    assert!(panicked);
    assert_eq!(store.ready_slots(), 0);
    fake.0.panic.store(false, Ordering::SeqCst);
    ask(store, &[1, 2]);
    assert_eq!(store.ready_slots(), 2);
}

/// A request that finds no room leaves no slot ready that it took.
#[test]
fn requests_that_fail_leave_nothing_ready() {
    let (_, store) = popular(3);
    for _ in 0..3 {
        ask(&store, &[1, 2]);
    }
    assert_eq!(store.ready_slots(), 2);
    let held = store.request(0, &[1], Priority::Demand).unwrap();
    // Room for two more: both others are taken, then there is none.
    let got = store.request(0, &[4, 5, 6], Priority::Demand);
    assert_matches!(got, Err(Error::Pinned(_)));
    assert_eq!(store.ready_slots(), 1);
    assert!(store.is_ready(key(1)));
    drop(held);
    ask(&store, &[1, 2]);
    assert_eq!(store.ready_slots(), 2);
}

#[test]
fn a_request_never_evicts_an_expert_it_also_needs() {
    let (_, store) = store(2);
    drop(request(&store, &[1, 2]).unwrap());
    drop(request(&store, &[2]).unwrap());
    // 1 is the least recently used, but this request wants it.
    let leases = request(&store, &[3, 1]).unwrap();
    assert_eq!(ids(&leases), [3, 1]);
    leases.iter().for_each(check);
}

#[test]
fn a_shorter_record_after_a_longer_one_reads_only_its_own() {
    let (_, store) = store(1);
    for id in [9, 4, 9] {
        request(&store, &[id]).unwrap().iter().for_each(check);
    }
}

#[test]
fn without_a_slot_the_request_fails_and_keeps_nothing() {
    let (_, store) = store(2);
    let held = request(&store, &[1]).unwrap();
    assert_matches!(request(&store, &[2, 3]), Err(Error::Pinned(_)));
    // Nothing of the failed request stays pinned.
    request(&store, &[2]).unwrap().iter().for_each(check);
    held.iter().for_each(check);
    assert_matches!(request(&store, &[1, 99]), Err(Error::Request(_)));
}

#[test]
fn a_failed_read_fails_its_lease_and_a_retry_loads_again() {
    let (fake, store) = store(2);
    fake.0.fail.store(true, Ordering::SeqCst);
    let failed = request(&store, &[1]).unwrap();
    assert_matches!(failed[0].loaded().wait_host(), Err(Error::Upstream(_)));
    fake.0.fail.store(false, Ordering::SeqCst);
    // The failed lease still holds its slot, so the retry uses the other one.
    let retry = request(&store, &[1]).unwrap();
    retry.iter().for_each(check);
    assert_matches!(request(&store, &[2]), Err(Error::Pinned(_)));
    assert_matches!(failed[0].loaded().wait_host(), Err(Error::Upstream(_)));
    drop(failed);
    request(&store, &[2]).unwrap().iter().for_each(check);
}

#[test]
fn one_slot_is_enough_to_retry_once_nothing_holds_it() {
    let (fake, store) = store(1);
    fake.0.fail.store(true, Ordering::SeqCst);
    drop(request(&store, &[1]).unwrap());
    fake.0.fail.store(false, Ordering::SeqCst);
    request(&store, &[1]).unwrap().iter().for_each(check);
}

#[test]
fn a_short_read_is_a_failed_read() {
    let (fake, store) = store(1);
    request(&store, &[9]).unwrap().iter().for_each(check);
    fake.0.short.store(true, Ordering::SeqCst);
    let lease = request(&store, &[4]).unwrap();
    assert_matches!(lease[0].loaded().wait_host(), Err(Error::Upstream(e)) if matches!(*e, Error::Mismatch(_)));
}

#[test]
fn two_requests_for_a_loading_expert_share_its_load() {
    let (fake, store) = store(3);
    fake.close();
    let first = thread::spawn({
        let store = Arc::clone(&store);
        move || request(&store, &[1]).map(|l| ids(&l)).unwrap()
    });
    // Once the load is reserved, a second request gets a lease at once, though the read is held up.
    let second = loop {
        let leases = request_if_loading(&store);
        if let Some(leases) = leases {
            break leases;
        }
        thread::yield_now();
    };
    assert!(second[0].loaded().poll().is_none());
    fake.open();
    assert_eq!(first.join().unwrap(), [1]);
    second.iter().for_each(check);
    assert_eq!(fake.reads(), 2);
}

/// A lease on expert 1, if its load has been reserved by another request.
fn request_if_loading(store: &OnDemand<Backend, Fake>) -> Option<Vec<Lease<Backend>>> {
    store
        .is_reserved(key(1))
        .then(|| request(store, &[1]).unwrap())
}

#[test]
fn a_read_holds_up_no_other_request() {
    let (fake, store) = store(3);
    drop(request(&store, &[2]).unwrap());
    fake.close();
    let slow = thread::spawn({
        let store = Arc::clone(&store);
        move || drop(request(&store, &[1]).unwrap())
    });
    while !store.is_reserved(key(1)) {
        thread::yield_now();
    }
    // 2 is resident, so this returns while 1 is still being read.
    request(&store, &[2]).unwrap().iter().for_each(check);
    fake.open();
    slow.join().unwrap();
}

#[test]
fn many_threads_agree() {
    let (_, store) = store(6);
    let threads: Vec<_> = (0..4_u16)
        .map(|t| {
            let store = Arc::clone(&store);
            thread::spawn(move || {
                let mut seen = HashMap::new();
                for i in 0..200 {
                    let id = (i * 7 + t * 3) % 9;
                    // Four threads hold one slot each at most, so one is always free.
                    let leases = request(&store, &[id]).unwrap();
                    leases.iter().for_each(check);
                    *seen.entry(id).or_insert(0) += 1;
                }
                seen.len()
            })
        })
        .collect();
    for thread in threads {
        assert_eq!(thread.join().unwrap(), 9);
    }
}

#[test]
fn a_panicking_read_abandons_its_load_and_a_retry_loads_again() {
    let (fake, store) = store(2);
    fake.close();
    fake.0.panic.store(true, Ordering::SeqCst);
    let panicking = thread::spawn({
        let store = Arc::clone(&store);
        move || drop(request(&store, &[1]).unwrap())
    });
    let waiting = loop {
        if let Some(leases) = request_if_loading(&store) {
            break leases;
        }
        thread::yield_now();
    };
    fake.open();
    assert!(panicking.join().is_err());
    // Whoever waited sees that the load was given up, and isn't left waiting.
    let outcome = waiting[0].loaded().wait_host();
    assert_matches!(outcome, Err(Error::Upstream(e)) if matches!(*e, Error::Abandoned));
    fake.0.panic.store(false, Ordering::SeqCst);
    request(&store, &[1]).unwrap().iter().for_each(check);
    drop(waiting);
    request(&store, &[1, 2]).unwrap().iter().for_each(check);
}

/// Waits until `done`, failing after a few seconds.
fn until(done: impl Fn() -> bool) {
    let start = Instant::now();
    while !done() {
        assert!(start.elapsed() < Duration::from_secs(5), "waited too long");
        thread::yield_now();
    }
}

/// A store with threads that read.
fn working(slots: u32, threads: usize) -> (Fake, OnDemand<Backend, Fake>) {
    let fake = Fake::default();
    let store = OnDemand::new(Arc::new(Backend::new()), slots, fake.clone()).unwrap();
    (fake, store.with_workers(threads).unwrap())
}

#[test]
fn requests_return_before_threads_have_read() {
    for threads in [1, 3] {
        let (fake, store) = working(6, threads);
        fake.close();
        let first = request(&store, &[1, 2, 3, 4]).unwrap();
        assert_eq!(ids(&first), [1, 2, 3, 4]);
        // One that is loading is shared, and another waits behind it.
        let second = request(&store, &[4, 5]).unwrap();
        let mut leases = first.iter().chain(&second);
        assert!(leases.all(|lease| lease.loaded().poll().is_none()));
        assert_matches!(request(&store, &[6, 7]), Err(Error::Pinned(_)));
        fake.open();
        first.iter().chain(&second).for_each(check);
        assert_eq!(fake.reads(), 5 * 2);
        drop((first, second));
        request(&store, &[6, 7]).unwrap().iter().for_each(check);
    }
}

#[test]
fn threads_go_on_after_reads_that_fail_or_panic() {
    let (fake, store) = working(2, 1);
    for broken in [&fake.0.fail, &fake.0.panic] {
        broken.store(true, Ordering::SeqCst);
        let failed = request(&store, &[1]).unwrap();
        assert_matches!(failed[0].loaded().wait_host(), Err(Error::Upstream(_)));
        broken.store(false, Ordering::SeqCst);
        drop(failed);
        // Once the thread has let go of the slot, too.
        let until = Instant::now() + Duration::from_secs(10);
        let retry = loop {
            match request(&store, &[1, 2]) {
                Err(Error::Pinned(_)) if Instant::now() < until => thread::yield_now(),
                leases => break leases.unwrap(),
            }
        };
        retry.iter().for_each(check);
        drop(retry);
        request(&store, &[3, 4]).unwrap().iter().for_each(check);
    }
}

/// Parts that go to the same bytes, of which the later stay.
struct Overlapping;

impl Reader for Overlapping {
    fn size(&self) -> usize {
        12
    }

    fn parts(&self, _: ExpertKey) -> Result<Vec<Range<usize>>> {
        Ok(vec![4..12, 2..8, 0..3, 5..5])
    }

    fn read(&self, _: ExpertKey, part: usize) -> Result<Cow<'_, [u8]>> {
        // The first would be last, if it could.
        if part == 0 {
            thread::sleep(Duration::from_millis(5));
        }
        let byte = u8::try_from(part).unwrap() + 1;
        Ok(Cow::Owned(vec![byte; [8, 6, 3, 0][part]]))
    }
}

#[test]
fn parts_of_the_same_bytes_are_read_in_order() {
    for threads in [0, 4] {
        let store = OnDemand::new(Arc::new(Backend::new()), 1, Overlapping).unwrap();
        let store = store.with_workers(threads).unwrap();
        let lease = store.request(0, &[0], Priority::Demand).unwrap();
        lease[0].loaded().wait_host().unwrap();
        let want = [3, 3, 3, 2, 2, 2, 2, 2, 1, 1, 1, 1];
        assert_eq!(lease[0].buffer().to_bytes(), want, "{threads}");
    }
}

/// Two threads read the two parts of one expert at the same time.
#[test]
fn threads_share_a_load() {
    let (fake, store) = working(2, 2);
    fake.close();
    let lease = request(&store, &[9]).unwrap();
    let until = Instant::now() + Duration::from_secs(10);
    while fake.0.started.load(Ordering::SeqCst) < 2 {
        assert!(Instant::now() < until, "a thread for each part");
        thread::yield_now();
    }
    assert!(lease[0].loaded().poll().is_none());
    fake.open();
    check(&lease[0]);
    // A part that is short fails the load, whatever the other did.
    fake.0.short.store(true, Ordering::SeqCst);
    let failed = request(&store, &[4]).unwrap();
    assert_matches!(failed[0].loaded().wait_host(), Err(Error::Upstream(e)) if matches!(*e, Error::Mismatch(_)));
    fake.0.short.store(false, Ordering::SeqCst);
    drop(failed);
    drop(lease);
    request(&store, &[5, 6]).unwrap().iter().for_each(check);
}

/// The read that has begun ends, and the loads are given up.
#[test]
fn a_store_that_is_dropped_leaves_nobody_waiting() {
    let (fake, store) = working(4, 1);
    fake.close();
    let leases = request(&store, &[1, 2, 3]).unwrap();
    while fake.0.started.load(Ordering::SeqCst) == 0 {
        thread::yield_now();
    }
    // Though a read is held up.
    drop(store);
    let abandoned = |lease: &Lease<Backend>| {
        let outcome = lease.loaded().wait_host();
        assert_matches!(outcome, Err(Error::Upstream(e)) if matches!(*e, Error::Abandoned));
    };
    leases[1..].iter().for_each(abandoned);
    assert!(leases[0].loaded().poll().is_none());
    fake.open();
    // Its other part was given up.
    abandoned(&leases[0]);
    assert_eq!(fake.reads(), 1);
}

/// Guesses wait behind what is needed, until they are.
#[test]
fn guesses_are_read_last() {
    let (fake, store) = working(6, 1);
    let guess = |ids: &[u16]| store.request(0, ids, Priority::Prefetch).unwrap();
    fake.close();
    let first = request(&store, &[1]).unwrap();
    while fake.0.started.load(Ordering::SeqCst) == 0 {
        thread::yield_now();
    }
    let guessed = guess(&[2, 3, 5]);
    assert_eq!(ids(&guessed), [2, 3, 5]);
    let second = request(&store, &[4]).unwrap();
    let third = request(&store, &[3]).unwrap();
    fake.open();
    (first.iter().chain(&second).chain(&third).chain(&guessed)).for_each(check);
    let order = fake.0.order.lock().unwrap().clone();
    // Each has two parts.
    assert_eq!(order, [1, 1, 4, 4, 3, 3, 2, 2, 5, 5]);
    drop((first, second, third, guessed));
    // One that is there already is only pinned.
    let reads = fake.reads();
    guess(&[2]).iter().for_each(check);
    assert_eq!(fake.reads(), reads);
}

/// Guesses are read oldest first, or the one whose layer comes soonest after the one last needed; that layer and those before it
/// come last.
#[test]
fn guesses_soonest_needed_are_read_first() {
    for (soonest, want) in [
        (false, [1, 1, 3, 3, 2, 2, 4, 4, 6, 6, 5, 5]),
        (true, [1, 1, 5, 5, 4, 4, 3, 3, 6, 6, 2, 2]),
    ] {
        let (fake, store) = working(7, 1);
        let store = store.with_soonest(soonest);
        fake.close();
        let first = store.request(2, &[1], Priority::Demand).unwrap();
        while fake.0.started.load(Ordering::SeqCst) == 0 {
            thread::yield_now();
        }
        let guessed: Vec<_> = [(9, 3), (2, 2), (4, 4), (1, 6), (3, 5)]
            .into_iter()
            .flat_map(|(layer, expert)| {
                store.request(layer, &[expert], Priority::Prefetch).unwrap()
            })
            .collect();
        fake.open();
        first.iter().chain(&guessed).for_each(check);
        assert_eq!(fake.0.order.lock().unwrap().clone(), want, "{soonest}");
    }
}

/// With at most one thread on guesses, the other is free for what is needed.
#[test]
fn threads_kept_from_guesses_read_what_is_needed() {
    let (fake, store) = working(6, 2);
    let store = store.with_guessing(1);
    fake.close();
    let guessed = store.request(0, &[1, 2], Priority::Prefetch).unwrap();
    until(|| fake.0.order.lock().unwrap().len() == 1);
    let needed = request(&store, &[3]).unwrap();
    until(|| fake.0.order.lock().unwrap().len() == 2);
    assert_eq!(fake.0.order.lock().unwrap().clone(), [1, 3]);
    fake.open();
    needed.iter().chain(&guessed).for_each(check);
}

/// A guess that becomes needed is read by a thread that was kept from guesses.
#[test]
fn a_guess_that_becomes_needed_wakes_a_thread_kept_from_guesses() {
    let (fake, store) = working(6, 2);
    let store = store.with_guessing(1);
    fake.close();
    let guessed = store.request(0, &[1, 2], Priority::Prefetch).unwrap();
    until(|| fake.0.order.lock().unwrap().len() == 1);
    let needed = request(&store, &[2]).unwrap();
    until(|| fake.0.order.lock().unwrap().len() == 2);
    assert_eq!(fake.0.order.lock().unwrap().clone(), [1, 2]);
    fake.open();
    needed.iter().chain(&guessed).for_each(check);
}

/// With at most one thread on guesses, a failed guess frees its place, and the rest are read.
#[test]
fn threads_kept_from_guesses_read_every_guess() {
    let (fake, store) = working(6, 2);
    let store = store.with_guessing(1);
    fake.0.fail.store(true, Ordering::SeqCst);
    let failed = store.request(0, &[1], Priority::Prefetch).unwrap();
    assert_matches!(failed[0].loaded().wait_host(), Err(_));
    fake.0.fail.store(false, Ordering::SeqCst);
    let guessed = store.request(0, &[2, 3, 4], Priority::Prefetch).unwrap();
    guessed.iter().for_each(check);
}

/// A guess that nobody holds any more, and nobody has begun to read, isn't read. Whoever asks later has it read.
#[test]
fn guesses_that_nobody_holds_are_not_read() {
    let (fake, store) = working(4, 1);
    fake.close();
    let first = request(&store, &[1]).unwrap();
    while fake.0.started.load(Ordering::SeqCst) == 0 {
        thread::yield_now();
    }
    let guessed = store.request(0, &[2, 3], Priority::Prefetch).unwrap();
    let [gone, kept] = <[Lease<Backend>; 2]>::try_from(guessed).unwrap();
    let loaded = gone.loaded().clone();
    drop(gone);
    fake.open();
    check(&kept);
    first.iter().for_each(check);
    let outcome = loaded.wait_host();
    assert_matches!(outcome, Err(Error::Upstream(e)) if matches!(*e, Error::Abandoned));
    assert_eq!(fake.0.order.lock().unwrap().clone(), [1, 1, 3, 3]);
    assert!(!store.is_reserved(key(2)));
    request(&store, &[2]).unwrap().iter().for_each(check);
    assert_eq!(fake.reads(), 3 * 2);
}

/// Nor do they keep their room from what is needed, while the thread is busy.
#[test]
fn guesses_that_nobody_holds_make_room() {
    let (fake, store) = working(2, 1);
    fake.close();
    let first = request(&store, &[1]).unwrap();
    while fake.0.started.load(Ordering::SeqCst) == 0 {
        thread::yield_now();
    }
    let guessed = store.request(0, &[2], Priority::Prefetch).unwrap();
    assert_matches!(request(&store, &[3]), Err(Error::Pinned(_)));
    let loaded = guessed[0].loaded().clone();
    drop(guessed);
    let second = request(&store, &[3]).unwrap();
    let outcome = loaded.wait_host();
    assert_matches!(outcome, Err(Error::Upstream(e)) if matches!(*e, Error::Abandoned));
    fake.open();
    first.iter().chain(&second).for_each(check);
    assert_eq!(fake.0.order.lock().unwrap().clone(), [1, 1, 3, 3]);
    drop((first, second));
    // One that nobody holds is still read if it's asked for again before that.
    fake.close();
    let first = request(&store, &[4]).unwrap();
    while fake.0.started.load(Ordering::SeqCst) < 5 {
        thread::yield_now();
    }
    drop(store.request(0, &[5], Priority::Prefetch).unwrap());
    let second = request(&store, &[5]).unwrap();
    fake.open();
    first.iter().chain(&second).for_each(check);
}

/// How often a rule was told of uses.
#[derive(Clone, Default)]
struct Counted(Arc<AtomicUsize>);

impl Keep for Counted {
    fn used(&mut self, _: u16, _: &[u16], _: Priority) -> bool {
        self.0.fetch_add(1, Ordering::SeqCst);
        false
    }

    fn next_to_drop(&mut self, _: &[ExpertKey]) -> usize {
        0
    }
}

/// A step without rows uses nothing, and is no step.
#[test]
fn steps_without_rows_do_not_count() {
    let rule = Counted::default();
    let backend = Arc::new(Backend::new());
    let store = OnDemand::with_rule(backend, 3, Fake::default(), rule.clone()).unwrap();
    let ask =
        |ids: &[u16], rows, used: &[usize]| store.request_for(0, ids, rows, used, Priority::Demand);
    assert!(ask(&[], 0, &[]).unwrap().is_empty());
    assert_matches!(ask(&[1], 0, &[1]), Err(Error::Mismatch(_)));
    assert_eq!(rule.0.load(Ordering::SeqCst), 0);
    // One whose rows use no expert of this store is one.
    assert!(ask(&[], 4, &[]).unwrap().is_empty());
    ask(&[1], 4, &[2]).unwrap().iter().for_each(check);
    assert_eq!(rule.0.load(Ordering::SeqCst), 2);
}

/// What many rows picked stays, and what few did goes first, though both were asked for at the same time.
#[test]
fn what_many_rows_pick_stays() {
    let fake = Fake::default();
    let rule = Faded::new(Fading::once(8.0)).unwrap();
    let store = OnDemand::with_rule(Arc::new(Backend::new()), 3, fake.clone(), rule).unwrap();
    let ask = |layer: u16, ids: &[u16]| {
        let leases = store.request(layer, ids, Priority::Demand).unwrap();
        leases.iter().for_each(check);
    };
    let many =
        |rows, used: &[usize]| store.request_for(0, &[1, 2, 3], rows, used, Priority::Demand);
    many(100, &[5, 90, 60]).unwrap().iter().for_each(check);
    assert_matches!(many(100, &[5, 90]), Err(Error::Mismatch(_)));
    assert_matches!(many(0, &[5, 90, 60]), Err(Error::Mismatch(_)));
    // Guesses don't count.
    let guess = store.request_for(0, &[1], 100, &[100], Priority::Prefetch);
    guess.unwrap().iter().for_each(check);
    // Another layer needs room, and then some more.
    ask(1, &[4]);
    let held = |expert| store.is_reserved(key(expert));
    assert_eq!([1, 2, 3].map(held), [false, true, true]);
    ask(1, &[4, 5]);
    assert_eq!([1, 2, 3].map(held), [false, true, false]);
}

/// Keeps everything ready.
struct AllReady;

impl Keep for AllReady {
    fn used(&mut self, _: u16, _: &[u16], _: Priority) -> bool {
        false
    }

    fn next_to_drop(&mut self, _: &[ExpertKey]) -> usize {
        0
    }

    fn is_ready(&self, _: ExpertKey) -> bool {
        true
    }
}

/// A guess that is given up isn't ready any more, even if what is asked for then is there already.
#[test]
fn guesses_that_make_room_are_not_ready() {
    let fake = Fake::default();
    let store = OnDemand::with_rule(Arc::new(Backend::new()), 3, fake.clone(), AllReady).unwrap();
    let store = store.with_workers(1).unwrap();
    let ask = |ids: &[u16], priority| store.request(0, ids, priority).unwrap();
    ask(&[1], Priority::Demand).iter().for_each(check);
    fake.close();
    let busy = ask(&[2], Priority::Demand);
    while fake.0.started.load(Ordering::SeqCst) < 3 {
        thread::yield_now();
    }
    let guessed = ask(&[3], Priority::Prefetch);
    assert_eq!(store.ready_slots(), 3);
    drop(guessed);
    let there = ask(&[1], Priority::Demand);
    assert_eq!(store.ready_slots(), 2);
    fake.open();
    busy.iter().chain(&there).for_each(check);
}

/// Guesses take the room that is left, and fail nothing.
#[test]
fn guesses_without_room_are_left_out() {
    let (fake, store) = working(3, 1);
    let held = request(&store, &[1, 2]).unwrap();
    let guessed = store.request(0, &[2, 3, 4], Priority::Prefetch).unwrap();
    assert_eq!(ids(&guessed), [2, 3]);
    held.iter().chain(&guessed).for_each(check);
    assert_eq!(fake.reads(), 3 * 2);
    let none = store.request(0, &[4, 5], Priority::Prefetch).unwrap();
    assert!(none.is_empty());
    assert_matches!(request(&store, &[4]), Err(Error::Pinned(_)));
}

/// Those before end once they have done what was asked of them.
#[test]
fn other_threads_take_over_from_those_before() {
    let (fake, store) = working(6, 1);
    fake.close();
    let first = request(&store, &[1, 2]).unwrap();
    let store = store.with_workers(2).unwrap();
    let second = request(&store, &[3]).unwrap();
    fake.open();
    first.iter().chain(&second).for_each(check);
    // None: the request reads.
    let store = store.with_workers(0).unwrap();
    let leases = request(&store, &[4]).unwrap();
    assert!(leases[0].loaded().poll().is_some());
    leases.iter().for_each(check);
    assert_eq!(fake.reads(), 4 * 2);
}

#[test]
fn every_slot_is_ready_if_all_are_to_be() {
    let (_, store) = popular(3);
    let store = store.with_all_ready();
    assert_eq!(store.ready_slots(), 3);
    for expert in 1..6 {
        ask(&store, &[expert]);
        assert!(store.is_ready(key(expert)));
        assert_eq!(store.ready_slots(), 3);
    }
}

/// Reads straight into the slot, or fails after it has begun.
struct Straight {
    fails: AtomicBool,
}

impl Reader for Straight {
    fn size(&self) -> usize {
        16
    }

    fn parts(&self, _: ExpertKey) -> Result<Vec<Range<usize>>> {
        Ok(vec![0..6, 8..16])
    }

    fn read(&self, _: ExpertKey, _: usize) -> Result<Cow<'_, [u8]>> {
        unreachable!("it's read where it goes")
    }

    fn read_into(&self, key: ExpertKey, part: usize, at: usize, to: &mut [u8]) -> Result<()> {
        assert_eq!((at, to.len()), (0, [6, 8][part]));
        to.fill(u8::try_from(key.expert).unwrap());
        if self.fails.load(Ordering::SeqCst) {
            return Err(Error::Io(io::ErrorKind::UnexpectedEof.into()));
        }
        Ok(())
    }
}

#[test]
fn readers_may_read_straight_into_a_slot() {
    let reader = Straight {
        fails: AtomicBool::new(true),
    };
    let store = OnDemand::new(Arc::new(Backend::new()), 1, reader).unwrap();
    let request = |id: u16| store.request(0, &[id], Priority::Demand).unwrap();
    let failed = request(7);
    assert_matches!(failed[0].loaded().wait_host(), Err(Error::Upstream(_)));
    drop(failed);
    store.reader().fails.store(false, Ordering::SeqCst);
    let lease = request(5);
    lease[0].loaded().wait_host().unwrap();
    let bytes = lease[0].buffer().to_bytes();
    assert_eq!((&bytes[..6], &bytes[8..]), (&[5; 6][..], &[5; 8][..]));
}

/// One matrix of two rows and three columns.
struct Wide;

impl Expert for Wide {
    type Params = ();

    fn shapes((): &()) -> Vec<[usize; 2]> {
        vec![[2, 3]]
    }

    fn activations((): &()) -> Activations {
        Activations {
            dtype: DType::U8,
            width: 3,
        }
    }
}

#[test]
fn a_tensor_that_changed_since_the_catalog_is_a_failed_read() {
    let source = |shape: [usize; 2]| {
        let desc = TensorDesc::new(DType::U8, shape);
        TensorFile {
            tensors: [("0.weight".into(), (desc, vec![7; 6]))].into(),
            ..TensorFile::default()
        }
    };
    let mut catalog = ExpertCatalog::<Set<Wide, Dense, ()>>::default();
    catalog
        .add(&Dense, &source([2, 3]), 0, (), &[vec!["0".into()]])
        .unwrap();
    let catalog = Arc::new(catalog);
    for (shape, fine) in [([2, 3], true), ([3, 2], false)] {
        // As many bytes, but on its side.
        let reader = SourceReader::new(Arc::clone(&catalog), source(shape));
        let store = OnDemand::new(Arc::new(Backend::new()), 1, reader).unwrap();
        let lease = store.request(0, &[0], Priority::Demand).unwrap();
        assert_eq!(lease[0].loaded().wait_host().is_ok(), fine, "{shape:?}");
    }
}

/// One matrix of as many rows as its settings say, and three columns.
struct Tall;

impl Expert for Tall {
    type Params = usize;

    fn shapes(&rows: &usize) -> Vec<[usize; 2]> {
        vec![[rows, 3]]
    }

    fn activations(_: &usize) -> Activations {
        Activations {
            dtype: DType::U8,
            width: 3,
        }
    }
}

#[test]
fn a_source_reader_has_the_records_its_source_holds_and_is_as_large_as_the_largest() {
    // Two experts in each of two layers, of two rows and of four: records of 6 and 12 bytes.
    let layers = [(0, 2), (1, 4)];
    let file = |layers: &[(u16, usize)]| {
        let tensors = layers.iter().flat_map(|&(layer, rows)| {
            let tensor = (TensorDesc::new(DType::U8, [rows, 3]), vec![1; rows * 3]);
            (0..2).map(move |expert| (format!("{layer}.{expert}.weight"), tensor.clone()))
        });
        TensorFile {
            tensors: tensors.collect(),
            ..TensorFile::default()
        }
    };
    let mut catalog = ExpertCatalog::<Set<Tall, Dense, ()>>::default();
    for (layer, rows) in layers {
        let names = [0, 1].map(|expert| vec![format!("{layer}.{expert}")]);
        catalog
            .add(&Dense, &file(&layers), layer, rows, &names)
            .unwrap();
    }
    let catalog = Arc::new(catalog);

    // Every record; the first layer's alone; none. The catalog describes them all the same.
    for (source, has, size) in [
        (file(&layers), [true; 4], 12),
        (file(&layers[..1]), [true, true, false, false], 6),
        (TensorFile::default(), [false; 4], 0),
    ] {
        let reader = SourceReader::new(Arc::clone(&catalog), source);
        let keys =
            [(0, 0), (0, 1), (1, 0), (1, 1)].map(|(layer, expert)| ExpertKey { layer, expert });
        assert_eq!(
            (keys.map(|key| reader.has(key)), reader.size()),
            (has, size)
        );
        assert!(keys.iter().all(|&key| reader.parts(key).is_ok()));
    }
}

#[test]
fn records_in_memory_must_be_whole() {
    let layout = RecordLayout::new([
        (1, 3, DenseLayout::Plain(DType::U8)),
        (1, 4, DenseLayout::Plain(DType::U8)),
    ])
    .unwrap();
    let whole = layout.pack([&[1; 3][..], &[2; 4]]).unwrap();
    for len in [whole.len() - 1, whole.len() + 1, 0] {
        let mut record = whole.clone();
        record.resize(len, 9);
        let got = MemoryReader::new().add(0, &layout, [(0, whole.clone()), (1, record)]);
        assert_matches!(cause::<AccessError>(&got.unwrap_err()),AccessError::Size { layer:0,expert:1, actual,expected } if *actual==len && *expected==whole.len());
    }
    let mut reader = MemoryReader::new();
    reader.add(0, &layout, [(0, whole)]).unwrap();
    assert_eq!(*reader.read(key(0), 1).unwrap(), [2; 4]);
    assert_matches!(reader.parts(key(1)), Err(Error::Request(_)));
    assert_matches!(reader.read(key(0), 2), Err(Error::Request(_)));
}

#[test]
fn a_layer_in_memory_is_added_once() {
    let byte = DenseLayout::Plain(DType::U8);
    let long = RecordLayout::new([(1, 3, byte), (1, 4, byte)]).unwrap();
    let short = RecordLayout::new([(1, 2, byte)]).unwrap();
    let mut reader = MemoryReader::new();
    let record = long.pack([&[1; 3][..], &[2; 4]]).unwrap();
    reader.add(0, &long, [(0, record.clone())]).unwrap();
    let again = reader.add(0, &short, [(1, short.pack([&[9; 2][..]]).unwrap())]);
    assert_matches!(again, Err(Error::Request(_)));

    // The first expert still loads in full, and the refused one isn't there.
    assert_matches!(reader.parts(key(1)), Err(Error::Request(_)));
    let store = OnDemand::new(Arc::new(Backend::new()), 1, reader).unwrap();
    let lease = store.request(0, &[0], Priority::Demand).unwrap();
    lease[0].loaded().wait_host().unwrap();
    let bytes = lease[0].buffer().to_bytes();
    for part in long.parts() {
        assert_eq!(bytes[part.range.clone()], record[part.range.clone()]);
    }
}

/// Each byte is its place in the record; it notes each piece it reads.
#[derive(Default)]
struct Placed {
    pieces: Mutex<Vec<(usize, usize, usize)>>,
}

impl Reader for Placed {
    fn size(&self) -> usize {
        24
    }

    fn parts(&self, _: ExpertKey) -> Result<Vec<Range<usize>>> {
        Ok(vec![0..7, 8..8, 10..24])
    }

    fn read(&self, _: ExpertKey, _: usize) -> Result<Cow<'_, [u8]>> {
        unreachable!("it's read where it goes")
    }

    fn read_into(&self, key: ExpertKey, part: usize, at: usize, to: &mut [u8]) -> Result<()> {
        let start = self.parts(key)?[part].start + at;
        for (i, byte) in to.iter_mut().enumerate() {
            *byte = u8::try_from(start + i).unwrap();
        }
        self.pieces.lock().unwrap().push((part, at, to.len()));
        Ok(())
    }
}

#[test]
fn pieces_fill_what_whole_parts_do() {
    let want: Vec<u8> = (0..24)
        .map(|i| if (7..10).contains(&i) { 0 } else { i })
        .collect();
    for (threads, piece, most) in [
        (0, 3, 14),
        (1, 0, 14),
        (1, 3, 3),
        (3, 1, 1),
        (3, 5, 5),
        (2, 100, 14),
    ] {
        let store = OnDemand::new(Arc::new(Backend::new()), 1, Placed::default()).unwrap();
        let store = store.with_pieces(piece).with_workers(threads).unwrap();
        let lease = store.request(0, &[0], Priority::Demand).unwrap();
        lease[0].loaded().wait_host().unwrap();
        assert_eq!(lease[0].buffer().to_bytes(), want, "{threads} {piece}");
        let mut pieces = store.reader().pieces.lock().unwrap().clone();
        pieces.sort_unstable();
        // Each part's pieces follow one another and end where it does; the empty part is one empty piece.
        for (part, len) in [(0, 7), (1, 0), (2, 14)] {
            let of: Vec<_> = pieces.iter().filter(|p| p.0 == part).collect();
            let mut at = 0;
            for &&(_, from, n) in &of {
                assert_eq!(from, at);
                assert!(n <= most);
                at += n;
            }
            assert_eq!(
                (at, of.is_empty()),
                (len, false),
                "{threads} {piece} {part}"
            );
        }
    }
}

#[test]
fn pieces_are_cut_from_what_a_reader_gives() {
    let (fake, store) = working(4, 3);
    let store = store.with_pieces(3);
    request(&store, &[1, 9]).unwrap().iter().for_each(check);
    // The default reads a whole part for each piece.
    assert_eq!(fake.reads(), 3 + 3 + 3 + 8);
    fake.0.short.store(true, Ordering::SeqCst);
    let short = request(&store, &[2]).unwrap();
    assert_matches!(short[0].loaded().wait_host(), Err(Error::Upstream(_)));
}

#[test]
fn what_is_needed_goes_before_the_rest_of_a_guess() {
    let (fake, store) = working(4, 1);
    let store = store.with_pieces(3);
    fake.close();
    let guess = store.request(0, &[1], Priority::Prefetch).unwrap();
    // The thread holds the guess's first piece.
    while fake.0.started.load(Ordering::SeqCst) == 0 {
        thread::yield_now();
    }
    let needed = request(&store, &[2]).unwrap();
    fake.open();
    needed.iter().chain(&guess).for_each(check);
    let order = fake.0.order.lock().unwrap().clone();
    assert_eq!(order, [&[1][..], &[2; 6], &[1; 5]].concat());
}

/// Its part doesn't fit in a slot.
struct OutOfPlace;

impl Reader for OutOfPlace {
    fn size(&self) -> usize {
        8
    }

    fn parts(&self, key: ExpertKey) -> Result<Vec<Range<usize>>> {
        // Past the slot, or backwards.
        let bad = [4..9, Range { start: 6, end: 5 }];
        Ok(vec![0..4, bad[usize::from(key.expert)].clone()])
    }

    fn read(&self, _: ExpertKey, _: usize) -> Result<Cow<'_, [u8]>> {
        unreachable!("nothing is read")
    }
}

#[test]
fn parts_outside_a_slot_are_refused_before_anything_is_reserved() {
    let store = OnDemand::new(Arc::new(Backend::new()), 1, OutOfPlace).unwrap();
    let store = store.with_pieces(1).with_workers(1).unwrap();
    for expert in [0, 1] {
        let got = store.request(0, &[expert], Priority::Demand);
        assert_matches!(cause::<PlacementError>(&got.unwrap_err()),PlacementError::Run{key,size:8,..} if key.expert==expert);
        assert!(!store.is_reserved(key(expert)));
    }
}

/// `K`'s choices, named one at a time: the store asks for each slot it needs alone.
struct OneByOne<K>(K);

impl<K: Keep> Keep for OneByOne<K> {
    fn begin(&mut self, rooms: usize, bytes: usize) {
        self.0.begin(rooms, bytes);
    }

    fn used(&mut self, layer: u16, ids: &[u16], priority: Priority) -> bool {
        self.0.used(layer, ids, priority)
    }

    fn used_by(
        &mut self,
        layer: u16,
        rows: usize,
        uses: &[(u16, usize)],
        priority: Priority,
    ) -> bool {
        self.0.used_by(layer, rows, uses, priority)
    }

    fn next_to_drop(&mut self, held: &[ExpertKey]) -> usize {
        self.0.next_to_drop(held)
    }

    fn is_ready(&self, key: ExpertKey) -> bool {
        self.0.is_ready(key)
    }

    fn stays(&self, key: ExpertKey) -> bool {
        self.0.stays(key)
    }
}

/// Makes the same random requests of a store that chooses its slots together under `rule` and of one that chooses them one at a
/// time: after each, both hold the same experts, and give the same leases or the same failure.
fn same_slots_as_one_at_a_time<K: Keep + Clone>(rule: &K, seed: u64) {
    let together = OnDemand::with_rule(Arc::new(Backend::new()), 5, Fake::default(), rule.clone());
    let apart = OnDemand::with_rule(
        Arc::new(Backend::new()),
        5,
        Fake::default(),
        OneByOne(rule.clone()),
    );
    let (together, apart) = (together.unwrap(), apart.unwrap());
    let mut state = seed;
    let mut below = |n: u64| {
        // A linear congruential generator's high bits.
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) % n
    };
    let keys: Vec<_> = (0..3)
        .flat_map(|layer| (0..10).map(move |expert| ExpertKey { layer, expert }))
        .collect();

    // Leases of the last request, held through the next now and then, so that some slots are in use.
    let mut held = (Vec::new(), Vec::new());
    for _ in 0..400 {
        let layer = u16::try_from(below(3)).unwrap();
        let mut ids: Vec<u16> = (0..=below(4))
            .map(|_| u16::try_from(below(10)).unwrap())
            .collect();
        ids.sort_unstable();
        ids.dedup();
        let priority = [Priority::Demand, Priority::Prefetch][usize::from(below(4) == 0)];
        if below(2) == 0 {
            drop(mem::take(&mut held));
        }

        let got_together = together.request(layer, &ids, priority);
        let got_apart = apart.request(layer, &ids, priority);
        let named = |got: &Result<Vec<Lease<Backend>>>| match got {
            Ok(leases) => {
                leases.iter().for_each(check);
                Ok(leases.iter().map(Lease::key).collect::<Vec<_>>())
            }
            Err(error) => Err(format!("{error:?}")),
        };
        assert_eq!(named(&got_together), named(&got_apart), "{layer} {ids:?}");
        let held_together: Vec<_> = keys.iter().map(|&k| together.is_reserved(k)).collect();
        let held_apart: Vec<_> = keys.iter().map(|&k| apart.is_reserved(k)).collect();
        assert_eq!(held_together, held_apart, "{layer} {ids:?}");

        held = (
            got_together.unwrap_or_default(),
            got_apart.unwrap_or_default(),
        );
    }
}

/// A store that chooses several slots at once drops the same experts, in the same order, as one that chooses them one at a time.
#[test]
fn slots_chosen_together_are_those_chosen_one_at_a_time() {
    let fading = Fading {
        half_lives: [2.0, 16.0],
        weight: 0.5,
    };
    let by = Popularity {
        most: Most::Experts(2),
        fading,
        every: 2,
        margin: 1.0,
        ready: false,
    };
    for seed in 0..8 {
        same_slots_as_one_at_a_time(&Recent::default(), seed);
        same_slots_as_one_at_a_time(&Faded::new(fading).unwrap(), seed);
        same_slots_as_one_at_a_time(
            &Popular::new(by, Faded::new(fading).unwrap()).unwrap(),
            seed,
        );
    }
}
