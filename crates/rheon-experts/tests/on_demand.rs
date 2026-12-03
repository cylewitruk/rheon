//! Loading experts when they are asked for.
#![allow(clippy::unwrap_in_result, reason = "a fake reader")]

use std::{
    assert_matches,
    borrow::Cow,
    collections::HashMap,
    ops::Range,
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    thread,
};

use rheon_backend_cpu::Backend;
use rheon_core::{
    Activations, Completion as _, DType, Dense, DenseLayout, Error, Expert, ExpertCatalog,
    ExpertKey, ExpertStore as _, Lease, Priority, RecordLayout, Result, Set, TensorDesc,
    TensorSource, TensorView,
};
use rheon_experts::{
    Fading, Keep, MemoryReader, Most, OnDemand, Popular, Popularity, Reader, Recent, SourceReader,
};

const fn key(expert: u16) -> ExpertKey {
    ExpertKey { layer: 0, expert }
}

/// Two parts per expert, full of its id. It counts reads, can fail them, and can hold them up.
#[derive(Default)]
struct Shared {
    reads: AtomicUsize,
    fail: AtomicBool,
    short: AtomicBool,
    panic: AtomicBool,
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
        if key.expert > 9 {
            return Err(Error::InvalidConfig(format!("no {key:?}")));
        }
        let [a, b] = lens(key.expert);
        Ok(vec![0..a, 16..16 + b])
    }

    fn read(&self, key: ExpertKey, part: usize) -> Result<Cow<'_, [u8]>> {
        let mut closed = self.0.gate.lock().unwrap();
        while *closed {
            closed = self.0.opened.wait(closed).unwrap();
        }
        drop(closed);
        self.0.reads.fetch_add(1, Ordering::SeqCst);
        assert!(!self.0.panic.load(Ordering::SeqCst), "a reader that panics");
        if self.0.fail.load(Ordering::SeqCst) {
            return Err(Error::Backend("read failed".into()));
        }
        let short = usize::from(self.0.short.load(Ordering::SeqCst) && part == 1);
        let byte = u8::try_from(key.expert).unwrap() + 1;
        Ok(Cow::Owned(vec![byte; lens(key.expert)[part] - short]))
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
    assert_matches!(got, Err(Error::Pinned));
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
    assert_matches!(request(&store, &[2, 3]), Err(Error::Pinned));
    // Nothing of the failed request stays pinned.
    request(&store, &[2]).unwrap().iter().for_each(check);
    held.iter().for_each(check);
    assert_matches!(request(&store, &[1, 99]), Err(Error::InvalidConfig(_)));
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
    assert_matches!(request(&store, &[2]), Err(Error::Pinned));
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
    assert_matches!(lease[0].loaded().wait_host(), Err(Error::Upstream(e)) if matches!(*e, Error::Shape(_)));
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

/// Tensors in memory.
struct Source(HashMap<String, (TensorDesc, Vec<u8>)>);

impl TensorSource for Source {
    fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        let (desc, bytes) = self.0.get(name)?;
        TensorView::new(desc.clone(), bytes).ok()
    }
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
        Source(HashMap::from([("0.weight".into(), (desc, vec![7; 6]))]))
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

#[test]
fn records_in_memory_must_be_whole() {
    let layout = RecordLayout::new([
        (1, 3, DenseLayout(DType::U8)),
        (1, 4, DenseLayout(DType::U8)),
    ])
    .unwrap();
    let whole = layout.pack([&[1; 3][..], &[2; 4]]).unwrap();
    for len in [whole.len() - 1, whole.len() + 1, 0] {
        let mut record = whole.clone();
        record.resize(len, 9);
        let got = MemoryReader::new().add(0, &layout, [(0, whole.clone()), (1, record)]);
        assert_matches!(got, Err(Error::Shape(_)), "{len}");
    }
    let mut reader = MemoryReader::new();
    reader.add(0, &layout, [(0, whole)]).unwrap();
    assert_eq!(*reader.read(key(0), 1).unwrap(), [2; 4]);
    assert_matches!(reader.parts(key(1)), Err(Error::InvalidConfig(_)));
    assert_matches!(reader.read(key(0), 2), Err(Error::InvalidConfig(_)));
}

#[test]
fn a_layer_in_memory_is_added_once() {
    let byte = DenseLayout(DType::U8);
    let long = RecordLayout::new([(1, 3, byte), (1, 4, byte)]).unwrap();
    let short = RecordLayout::new([(1, 2, byte)]).unwrap();
    let mut reader = MemoryReader::new();
    let record = long.pack([&[1; 3][..], &[2; 4]]).unwrap();
    reader.add(0, &long, [(0, record.clone())]).unwrap();
    let again = reader.add(0, &short, [(1, short.pack([&[9; 2][..]]).unwrap())]);
    assert_matches!(again, Err(Error::InvalidConfig(_)));

    // The first expert still loads in full, and the refused one isn't there.
    assert_matches!(reader.parts(key(1)), Err(Error::InvalidConfig(_)));
    let store = OnDemand::new(Arc::new(Backend::new()), 1, reader).unwrap();
    let lease = store.request(0, &[0], Priority::Demand).unwrap();
    lease[0].loaded().wait_host().unwrap();
    let bytes = lease[0].buffer().to_bytes();
    for part in long.parts() {
        assert_eq!(bytes[part.range.clone()], record[part.range.clone()]);
    }
}
