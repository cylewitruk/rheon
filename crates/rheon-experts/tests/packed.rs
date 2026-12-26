//! Slots of unlike sizes: as large as their experts' records, packed into blocks of memory, or of a few sizes.
#![allow(clippy::unwrap_in_result, reason = "a fake reader")]

use std::{
    assert_matches,
    borrow::Cow,
    collections::{BTreeMap, BTreeSet},
    io, iter,
    ops::Range,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::Duration,
};

use rheon_backend_cpu::Backend;
use rheon_bench::stats::Draws;
use rheon_core::{
    Completion as _, Error, ExpertKey, ExpertStore as _, Lease, Priority, Result,
    records::COPY_BLOCK,
};
use rheon_experts::{
    ArenaSlots, Clearing, Faded, Fading, OnDemand, PlacementError, Reader, Recording, Room,
    SizedSlots, SlotSize,
    arena::Look,
    recording::{End, Event},
};
use rheon_testing::cause;

type Store<P = ArenaSlots<Backend>> = OnDemand<Backend, Uneven, Faded, P>;

/// Experts of so many pages, by number, the same in every layer, each full of its own byte. Reads are counted, and can fail.
#[derive(Clone, Debug)]
struct Uneven(Arc<Shared>);

#[derive(Debug)]
struct Shared {
    pages: Vec<usize>,
    reads: AtomicUsize,
    fail: AtomicBool,
}

/// What `key`'s record is full of.
fn byte(key: ExpertKey) -> u8 {
    u8::try_from(key.layer * 50 + key.expert + 1).unwrap()
}

impl Uneven {
    fn new(pages: &[usize]) -> Self {
        Self(Arc::new(Shared {
            pages: pages.to_vec(),
            reads: AtomicUsize::new(0),
            fail: AtomicBool::new(false),
        }))
    }

    fn bytes(&self, key: ExpertKey) -> usize {
        // Not a whole page, so that what is behind a record isn't its own.
        self.0.pages[usize::from(key.expert)] * COPY_BLOCK - 100
    }

    fn reads(&self) -> usize {
        self.0.reads.load(Ordering::SeqCst)
    }
}

impl Reader for Uneven {
    fn size(&self) -> usize {
        self.0.pages.iter().max().unwrap() * COPY_BLOCK - 100
    }

    #[expect(clippy::single_range_in_vec_init, reason = "a record of one part")]
    fn parts(&self, key: ExpertKey) -> Result<Vec<Range<usize>>> {
        Ok(vec![0..self.bytes(key)])
    }

    fn read(&self, key: ExpertKey, _: usize) -> Result<Cow<'_, [u8]>> {
        self.0.reads.fetch_add(1, Ordering::SeqCst);
        if self.0.fail.load(Ordering::SeqCst) {
            return Err(Error::Io(io::ErrorKind::UnexpectedEof.into()));
        }
        Ok(Cow::Owned(vec![byte(key); self.bytes(key)]))
    }
}

const NEIGHBOURS: Clearing = Clearing::Neighbours(Look {
    holes: 8,
    sure: 1.0,
});

/// A store of experts of `sizes` pages in blocks of `blocks[1]` pages, `blocks[0]` of them.
fn store(sizes: &[usize], [count, each]: [usize; 2], clearing: Clearing) -> (Uneven, Store) {
    let backend = Arc::new(Backend::new());
    let reader = Uneven::new(sizes);
    let bytes = count * each * COPY_BLOCK;
    let room = ArenaSlots::in_blocks_of(&*backend, bytes, clearing, each * COPY_BLOCK).unwrap();
    let rule = Faded::new(Fading::once(8.0)).unwrap();
    let store = OnDemand::in_arena(backend, room, reader.clone(), rule);
    (reader, store)
}

/// The same of slots of a few sizes: the pages of each, and how many.
fn classed(sizes: &[usize], classes: &[[usize; 2]]) -> (Uneven, Store<SizedSlots>) {
    let reader = Uneven::new(sizes);
    let classes = classes.iter().map(|&[pages, slots]| SlotSize {
        bytes: pages * COPY_BLOCK,
        slots,
    });
    let rule = Faded::new(Fading::once(8.0)).unwrap();
    let backend = Arc::new(Backend::new());
    let store = OnDemand::in_sizes(backend, classes.collect(), reader.clone(), rule).unwrap();
    (reader, store)
}

fn ask<P: Room<Backend>>(store: &Store<P>, ids: &[u16]) -> Result<Vec<Lease<Backend>>> {
    store.request(0, ids, Priority::Demand)
}

/// Each lease has its expert's bytes, all of them.
fn check(reader: &Uneven, leases: &[Lease<Backend>]) {
    for lease in leases {
        lease.loaded().wait_host().unwrap();
        let bytes = lease.buffer().to_bytes();
        let record = &bytes[..reader.bytes(lease.key())];
        let want = byte(lease.key());
        assert!(record.iter().all(|&byte| byte == want), "{:?}", lease.key());
    }
}

/// Requests at random, some of guesses, whose leases are held for a while as others come, read by `threads`, in pieces, or in the
/// request: every lease has its expert's bytes from when it is loaded until it goes, and every load that was issued ends.
fn asked_at_random<P>((reader, store): (Uneven, Store<P>), threads: usize, case: &str)
where
    P: Room<Backend> + 'static,
{
    let recording = Recording::new();
    let store = store.with_recording(Arc::clone(&recording));
    let store = store
        .with_all_ready()
        .with_pieces(COPY_BLOCK)
        .with_workers(threads)
        .unwrap();
    let mut draws = Draws::new(5);
    let mut held: Vec<Vec<Lease<Backend>>> = Vec::new();
    let (mut asked, mut refused) = (0, 0);

    for _ in 0..1_500 {
        let layer = u16::try_from(draws.below(4)).unwrap();
        let mut ids: Vec<u16> = (0..20).collect();
        draws.shuffle(&mut ids);
        ids.truncate(1 + draws.below(3));
        let priority = match draws.below(4) {
            0 => Priority::Prefetch,
            _ => Priority::Demand,
        };
        match store.request(layer, &ids, priority) {
            Ok(leases) => {
                let got: Vec<_> = leases.iter().map(|lease| lease.key().expert).collect();
                if priority == Priority::Demand {
                    assert_eq!(got, ids);
                }
                asked += ids.len();
                held.push(leases);
            }
            Err(error) => {
                assert_matches!(error, Error::Pinned(_));
                refused += 1;
            }
        }
        if held.len() > draws.below(4) {
            let leases = held.swap_remove(draws.below(held.len()));
            // Now, and not when it was loaded: nothing wrote there since.
            check(&reader, &leases);
        }
    }
    for leases in held {
        check(&reader, &leases);
    }

    let reads = reader.reads();
    assert!(reads > 500, "{case}: {reads} reads of {asked}");
    assert!(refused < 300, "{case}: {refused} refused");
    // Every slot there is was asked to be ready.
    assert!(store.ready_slots() > 5, "{case}");
    drop(store);
    assert!(recording.settled(Duration::from_secs(5)), "{case}");
}

#[test]
fn every_lease_has_its_experts_bytes_while_it_is_held() {
    let sizes: Vec<usize> = (0..20).map(|expert| 1 + expert * 7 % 9).collect();
    for (clearing, blocks, threads) in [
        (NEIGHBOURS, [1, 60], 0),
        (NEIGHBOURS, [1, 60], 4),
        (NEIGHBOURS, [3, 20], 4),
        (Clearing::Least, [1, 60], 4),
        (Clearing::Least, [3, 20], 0),
    ] {
        let case = format!("{clearing:?} {blocks:?} {threads}");
        asked_at_random(store(&sizes, blocks, clearing), threads, &case);
    }
    for threads in [0, 4] {
        let classes = [[3, 5], [6, 4], [9, 5]];
        asked_at_random(classed(&sizes, &classes), threads, &format!("{threads}"));
    }
}

/// An expert goes to the smallest slot free that holds it, and once there is none, to that of the one worth least of its own size: what
/// is worth less elsewhere stays.
#[test]
fn an_expert_goes_to_the_smallest_slot_that_holds_it() {
    // Experts of 1, 1, 1, 1, 4, 4 and 4 pages, in two slots of one page and two of four.
    let (reader, store) = classed(&[1, 1, 1, 1, 4, 4, 4], &[[4, 2], [1, 2]]);
    let pages = |lease: &Lease<Backend>| lease.buffer().to_bytes().len() / COPY_BLOCK;
    let here = |expert| store.is_reserved(ExpertKey { layer: 0, expert });
    let room = |expert| pages(&ask(&store, &[expert]).unwrap()[0]);

    // 4 is the oldest, 0 and 1 fill the small slots, and 2 borrows a large one.
    assert_eq!([4, 0, 1, 2].map(room), [4, 1, 1, 4]);

    // Nothing is free: 3 takes the place of 0, though 4 is worth less, and 5 that of 4.
    assert_eq!([3, 5].map(room), [1, 4]);
    assert_eq!(
        [0, 1, 2, 3, 4, 5].map(here),
        [false, true, true, true, false, true]
    );
    assert_eq!(reader.reads(), 6);

    // 1 and 3 are in use, so that 0 borrows a large one again: that of 2.
    let held = ask(&store, &[1, 3]).unwrap();
    assert_eq!(room(0), 4);
    assert!(!here(2) && here(5));
    check(&reader, &held);

    // Those that are too large for any slot left fail, and so does a store without slots for them.
    assert_matches!(ask(&store, &[4, 5, 6]), Err(Error::Pinned(_)));
    let few = vec![SlotSize {
        bytes: 3 * COPY_BLOCK,
        slots: 9,
    }];
    let rule = Faded::new(Fading::once(8.0)).unwrap();
    let got = OnDemand::in_sizes(Arc::new(Backend::new()), few, reader, rule);
    assert_matches!(got, Err(ref error) if matches!(cause::<PlacementError>(error), PlacementError::Sizes { .. }));
}

/// A small expert that a request finds in a large slot makes way for a large one of the same request, unless something else uses it.
#[test]
fn a_request_isnt_refused_for_a_slot_that_it_borrowed() {
    // One small slot and one large: 0 takes the small one and 1 the large.
    let (reader, store) = classed(&[1, 1, 4], &[[1, 1], [4, 1]]);
    for id in [0, 1] {
        check(&reader, &ask(&store, &[id]).unwrap());
    }
    let held = ask(&store, &[1]).unwrap();
    assert_matches!(ask(&store, &[1, 2]), Err(Error::Pinned(_)));
    check(&reader, &held);
    drop(held);
    check(&reader, &ask(&store, &[1, 2]).unwrap());
    assert_eq!(reader.reads(), 4);
}

/// Slots given as two sizes of equal bytes are of one: the expert worth least leaves, whichever of them has it.
#[test]
fn slots_of_equal_bytes_are_one_size() {
    let (_, store) = classed(&[1, 1, 1], &[[1, 1], [1, 1]]);
    for id in [0, 1, 0, 2] {
        ask(&store, &[id]).unwrap();
    }
    let here = |expert| store.is_reserved(ExpertKey { layer: 0, expert });
    assert_eq!([0, 1, 2].map(here), [true, false, true]);
}

/// Without slots there is no room, for a rank that runs no experts.
#[test]
fn a_store_without_slots_has_no_room() {
    let (reader, empty) = classed(&[1, 4], &[]);
    assert_eq!(empty.room(), [0, reader.size()]);
    assert_matches!(ask(&empty, &[0]), Err(Error::Pinned(_)));

    let (_, store) = classed(&[1, 4], &[[4, 2]]);
    assert_eq!(store.room(), [1, 8 * COPY_BLOCK]);
}

/// While a lease holds a failed load, one still to come may need its slot: nothing is said to stay.
#[test]
fn nothing_stays_beside_a_failed_load_in_use() {
    let (reader, store) = classed(&[1, 1], &[[1, 2]]);
    store.set_stay(true);
    check(&reader, &ask(&store, &[0]).unwrap());
    assert_eq!(store.stay(0).unwrap().len(), 1);

    reader.0.fail.store(true, Ordering::SeqCst);
    let failed = ask(&store, &[1]).unwrap();
    assert!(failed[0].loaded().wait_host().is_err());
    assert!(store.stay(0).unwrap().is_empty());
    drop(failed);
    assert_eq!(store.stay(0).unwrap().len(), 1);
}

/// As many experts as slots of a few sizes have room for in any order stay, unless one is where a larger one may have to go.
#[test]
fn slots_of_a_few_sizes_have_room_for_what_they_say() {
    let sizes = [1, 1, 1, 4, 4, 1];
    let keys: Vec<_> = (0..6)
        .map(|expert| ExpertKey { layer: 0, expert })
        .collect();
    for (classes, fits) in [
        ([[1, 4], [4, 2]], 6),
        ([[1, 3], [4, 3]], 6),
        ([[1, 3], [4, 2]], 5),
        ([[1, 2], [4, 2]], 4),
        ([[1, 0], [4, 2]], 2),
    ] {
        let (_, store) = classed(&sizes, &classes);
        assert_eq!(store.room_for(&keys).unwrap(), fits, "{classes:?}");
    }

    let mut draws = Draws::new(9);
    for slots in [4, 3] {
        for _ in 0..20 {
            let (reader, store) = classed(&sizes, &[[1, slots], [4, 6 - slots]]);
            store.set_stay(true);
            let mut ids = [0, 1, 2, 3, 4, 5];
            draws.shuffle(&mut ids);
            for id in ids {
                let stays = store.stay(0).unwrap();
                check(&reader, &ask(&store, &[id]).unwrap());
                check(&reader, &stays);
            }
            // With three small slots one of the small experts borrows.
            let stays = if slots == 4 { 6 } else { 0 };
            assert_eq!(store.stay(0).unwrap().len(), stays, "{ids:?}");
            assert_eq!(reader.reads(), 6);
        }
    }
}

/// Expert B is worth least, but the two that are asked for don't both fit where it was: the others leave too.
#[test]
fn a_request_that_fits_only_in_a_cleared_room_gets_one() {
    for clearing in [NEIGHBOURS, Clearing::Least] {
        // [A2 B4 C2], and then X4 and Y4.
        let (reader, store) = store(&[2, 4, 2, 4, 4], [1, 8], clearing);
        for ids in [&[0_u16][..], &[1], &[2], &[0, 2], &[0, 2]] {
            check(&reader, &ask(&store, ids).unwrap());
        }
        assert_eq!(reader.reads(), 3);
        check(&reader, &ask(&store, &[3, 4]).unwrap());
        assert_eq!(reader.reads(), 5, "{clearing:?}");
    }
}

/// An expert that a request finds is in the way of another that it needs: it is read again elsewhere. Unless something else uses it.
#[test]
fn a_request_isnt_refused_for_what_only_it_holds() {
    for clearing in [NEIGHBOURS, Clearing::Least] {
        // [C3 A2, 3 free], and then A with one of 4 pages, which fits on neither side of A.
        let (reader, store) = store(&[3, 2, 4], [1, 8], clearing);
        check(&reader, &ask(&store, &[0]).unwrap());
        let held = ask(&store, &[1]).unwrap();
        check(&reader, &held);
        assert_matches!(ask(&store, &[1, 2]), Err(Error::Pinned(_)), "{clearing:?}");
        // Refused, it leaves what is held as it was.
        check(&reader, &held);
        drop(held);
        check(&reader, &ask(&store, &[1, 2]).unwrap());
    }
}

/// Loads of a request that is tried again are given up unread, those that it starts then are read, and each ends once in the recording.
#[test]
fn loads_of_a_request_tried_again_end_once() {
    let (reader, store) = store(&[2, 4, 2, 4, 4], [1, 8], NEIGHBOURS);
    let recording = Recording::new();
    let store = store.with_recording(Arc::clone(&recording));
    for ids in [&[0_u16][..], &[1], &[2], &[0, 2], &[0, 2], &[3, 4]] {
        check(&reader, &ask(&store, ids).unwrap());
    }

    let (mut issued, mut committed) = (BTreeMap::new(), BTreeSet::new());
    let mut ends: BTreeMap<u64, End> = BTreeMap::new();
    for line in recording.lines() {
        match line.event {
            Event::Issued { load, expert, .. } => assert_eq!(issued.insert(load, expert), None),
            Event::Committed { load } => assert!(committed.insert(load)),
            Event::Ended { load, end } => assert_eq!(ends.insert(load, end), None),
            _ => {}
        }
    }
    assert!(issued.keys().eq(ends.keys()));
    let read = |(load, _): &(&u64, &End)| committed.contains(load);
    let (read, not): (Vec<_>, Vec<_>) = ends.iter().partition(read);
    assert!(read.len() == 5 && read.iter().all(|(_, end)| **end == End::Loaded));
    // The first of 3 and 4 had room where 1 was, until the other had none.
    assert!(
        !not.is_empty()
            && not
                .iter()
                .all(|(load, end)| **end == End::Abandoned && issued[load] > 2)
    );
}

/// While a lease holds a failed load, its expert is loaded beside it, and once that has gone there is a gap: nothing is said to stay, as
/// the other wouldn't fit. A failed load that nobody holds leaves none.
#[test]
fn nothing_stays_around_a_gap() {
    for clearing in [NEIGHBOURS, Clearing::Least] {
        for held in [false, true] {
            let (reader, store) = store(&[2, 6], [1, 8], clearing);
            let both = [0, 1].map(|expert| ExpertKey { layer: 0, expert });
            assert_eq!(store.room_for(&both).unwrap(), 2);
            store.set_stay(true);

            reader.0.fail.store(true, Ordering::SeqCst);
            let failed = ask(&store, &[0]).unwrap();
            assert!(failed[0].loaded().wait_host().is_err());
            reader.0.fail.store(false, Ordering::SeqCst);
            let failed = held.then_some(failed);
            check(&reader, &ask(&store, &[0]).unwrap());
            drop(failed);

            // What stays is held as the other comes.
            let stays = store.stay(0).unwrap();
            assert_eq!(stays.len(), usize::from(!held), "{clearing:?}");
            check(&reader, &ask(&store, &[1]).unwrap());
            check(&reader, &stays);
        }
    }
}

/// A guess that fits nowhere lets few go, whichever leave.
#[test]
fn a_guess_without_room_doesnt_empty_the_store() {
    for clearing in [NEIGHBOURS, Clearing::Least] {
        // Every third page is in use, so that no three are free together.
        let sizes: Vec<usize> = iter::repeat_n(1, 60).chain([3]).collect();
        let (reader, store) = store(&sizes, [1, 60], clearing);
        let all: Vec<u16> = (0..60).collect();
        for expert in &all {
            check(&reader, &ask(&store, &[*expert]).unwrap());
        }
        let third: Vec<u16> = all
            .iter()
            .copied()
            .filter(|expert| expert % 3 == 0)
            .collect();
        let held = ask(&store, &third).unwrap();
        assert!(
            store
                .request(0, &[60], Priority::Prefetch)
                .unwrap()
                .is_empty()
        );
        let here = |expert: &u16| {
            store.is_reserved(ExpertKey {
                layer: 0,
                expert: *expert,
            })
        };
        let left = all.iter().filter(|expert| here(expert)).count();
        assert!(left >= 40, "{clearing:?}: {left}");
        check(&reader, &held);
    }
}

/// Slots that have gone aren't ready, also if all are asked to be since.
#[test]
fn only_slots_there_are_are_ready() {
    let (reader, store) = store(&[1, 1, 2], [1, 2], NEIGHBOURS);
    for ids in [&[0_u16, 1][..], &[2]] {
        check(&reader, &ask(&store, ids).unwrap());
    }
    assert_eq!(store.ready_slots(), 0);
    let store = store.with_all_ready();
    assert_eq!(store.ready_slots(), 1);
    check(&reader, &ask(&store, &[0, 1]).unwrap());
    assert_eq!(store.ready_slots(), 2);
}

/// A read that fails leaves its pages to the next, and its expert is read again.
#[test]
fn a_failed_load_makes_way() {
    let (reader, store) = store(&[4, 4, 8], [1, 8], NEIGHBOURS);
    reader.0.fail.store(true, Ordering::SeqCst);
    let failed = ask(&store, &[0]).unwrap();
    assert!(failed[0].loaded().wait_host().is_err());

    // The lease on it holds its pages, and the same expert goes beside them.
    reader.0.fail.store(false, Ordering::SeqCst);
    check(&reader, &ask(&store, &[0]).unwrap());
    assert_matches!(ask(&store, &[2]), Err(Error::Pinned(_)));
    drop(failed);
    check(&reader, &ask(&store, &[2]).unwrap());
    assert!(!store.is_reserved(ExpertKey {
        layer: 0,
        expert: 0
    }));
}

/// It says how many experts it has room for in any order: at the ends of blocks, pages may be left over.
#[test]
fn it_has_room_for_what_it_says_in_any_order() {
    let sizes = [3, 5, 2, 4, 1, 3];
    let keys: Vec<_> = (0..6)
        .map(|expert| ExpertKey { layer: 0, expert })
        .collect();
    for (blocks, fits) in [
        ([1, 18], 6),
        ([1, 17], 5),
        ([1, 7], 1),
        ([0, 1], 0),
        ([2, 9], 4),
    ] {
        let (_, store) = store(&sizes, blocks, NEIGHBOURS);
        assert_eq!(store.room_for(&keys).unwrap(), fits, "{blocks:?}");
    }

    let mut draws = Draws::new(9);
    for _ in 0..50 {
        let (reader, store) = store(&sizes, [2, 9], NEIGHBOURS);
        store.set_stay(true);
        let mut ids = [0, 1, 2, 3];
        draws.shuffle(&mut ids);
        for id in ids {
            check(&reader, &ask(&store, &[id]).unwrap());
        }
        assert_eq!(store.stay(0).unwrap().len(), 4, "{ids:?}");
        check(&reader, &ask(&store, &ids).unwrap());
        assert_eq!(reader.reads(), 4);
    }
}
