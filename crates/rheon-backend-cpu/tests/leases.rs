//! Expert slots: fills, leases and queued readers pin slots; writes only through fills; batches retain
//! leases.

use std::{assert_matches, sync::Arc};

use rheon_backend_cpu::{Backend, Buffer, ResidentStore};
use rheon_core::{
    Backend as _, Batch as _, Completion as _, DType, Error, ExpertKey, ExpertStore as _,
    MoeCombine as _, PickRows, Priority, Queue as _, Routing, Signal as _, Slot, TensorDesc,
};

const fn key(expert: u16) -> ExpertKey {
    ExpertKey { layer: 0, expert }
}

fn slot() -> Arc<Slot<Backend>> {
    Slot::new(&Backend::new(), 0, &TensorDesc::new(DType::F32, [2])).unwrap()
}

/// Assigns `slot` to `expert` and finishes the load at once.
fn load(slot: &mut Arc<Slot<Backend>>, expert: u16) {
    Slot::assign(slot, key(expert), &Backend::new())
        .unwrap()
        .finish(Ok(()));
}

fn store(slots: u32, experts: u16) -> ResidentStore {
    ResidentStore::new(slots, (0..experts).map(|e| (key(e), vec![f32::from(e); 3]))).unwrap()
}

#[test]
fn outstanding_fill_pins_its_slot() {
    let backend = Backend::new();
    let mut slot = slot();
    let fill = Slot::assign(&mut slot, key(1), &backend).unwrap();
    // A late write from this load can't land in a newer expert: the slot can't be reassigned yet.
    assert_matches!(
        Slot::assign(&mut slot, key(2), &backend),
        Err(Error::Pinned)
    );
    fill.writer().write_f32s(&[1.0, 2.0]).unwrap();
    fill.finish(Ok(()));
    load(&mut slot, 2);
}

#[test]
fn lease_pins_slot_until_dropped() {
    let mut slot = slot();
    load(&mut slot, 1);
    let lease = Slot::lease(&slot).unwrap();
    assert_matches!(
        Slot::assign(&mut slot, key(2), &Backend::new()),
        Err(Error::Pinned)
    );
    drop(lease);
    load(&mut slot, 2);
}

#[test]
fn queued_reader_pins_the_slot_after_its_lease_drops() {
    let backend = Backend::new();
    let queue = backend.new_queue().unwrap();
    let (gate, opened) = backend.host_completion().unwrap();
    let mut slot = slot();
    load(&mut slot, 1);
    let lease = Slot::lease(&slot).unwrap();

    // The expert buffer is passed as an ordinary input, and the lease dropped before the batch runs.
    let mut out = Buffer::from_f32s(&[0.0, 0.0]);
    let mut batch = queue.batch();
    batch.wait(&opened);
    let route = Routing {
        ids: vec![1],
        weights: vec![1.0],
    };
    let rows = [PickRows {
        positions: &[0],
        rows: lease.buffer(),
    }];
    backend
        .moe_combine(&mut batch, &route, &rows, &mut out)
        .unwrap();
    drop(lease);
    let done = queue.commit(batch);
    assert!(Slot::is_busy(&slot));
    assert_matches!(
        Slot::assign(&mut slot, key(2), &backend),
        Err(Error::Pinned)
    );

    gate.complete(Ok(()));
    done.wait_host().unwrap();
    load(&mut slot, 2);
}

#[test]
fn readers_see_the_filled_weights() {
    let mut slot = slot();
    let fill = Slot::assign(&mut slot, key(1), &Backend::new()).unwrap();
    let lease = Slot::lease(&slot).unwrap();
    assert!(lease.loaded().poll().is_none());
    fill.writer().write_f32s(&[3.0, 4.0]).unwrap();
    fill.finish(Ok(()));
    lease.loaded().wait_host().unwrap();
    assert_eq!(lease.buffer().to_f32s(), [3.0, 4.0]);
}

#[test]
fn dropped_fill_abandons_the_load_and_unpins() {
    let mut slot = slot();
    let fill = Slot::assign(&mut slot, key(1), &Backend::new()).unwrap();
    let lease = Slot::lease(&slot).unwrap();
    drop(fill);
    assert_matches!(lease.loaded().wait_host(), Err(Error::Upstream(e)) if matches!(*e, Error::Abandoned));
    drop(lease);
    assert!(!Slot::is_busy(&slot));
}

#[test]
fn unassigned_slot_has_no_lease() {
    assert_matches!(Slot::lease(&slot()), Err(Error::Unassigned));
}

#[test]
fn one_request_gets_a_slot_per_pick() {
    let store = store(2, 4);
    let leases = store.request(0, &[1, 2], Priority::Demand).unwrap();
    assert_eq!(
        leases
            .iter()
            .map(rheon_core::Lease::key)
            .collect::<Vec<_>>(),
        [key(1), key(2)]
    );
    for (lease, want) in leases.iter().zip([1.0, 2.0]) {
        lease.loaded().wait_host().unwrap();
        assert_eq!(lease.buffer().to_f32s(), [want; 3]);
    }
    assert_matches!(store.request(0, &[3], Priority::Demand), Err(Error::Pinned));
}

#[test]
fn request_hits_a_resident_expert() {
    let store = store(1, 2);
    let first = store.request(0, &[1], Priority::Demand).unwrap();
    let again = store.request(0, &[1], Priority::Demand).unwrap();
    assert_eq!(again[0].key(), key(1));
    drop((first, again));
    store.request(0, &[0], Priority::Demand).unwrap();
}

#[test]
fn request_for_more_picks_than_slots_fails() {
    assert_matches!(
        store(1, 4).request(0, &[1, 2], Priority::Demand),
        Err(Error::Pinned)
    );
}

#[test]
fn batch_keeps_lease_pinned_until_it_completes() {
    let backend = Backend::new();
    let queue = backend.new_queue().unwrap();
    let (gate, opened) = backend.host_completion().unwrap();
    let store = store(1, 2);
    let [lease] = <[_; 1]>::try_from(store.request(0, &[1], Priority::Demand).unwrap()).unwrap();

    let mut batch = queue.batch();
    batch.wait(&opened);
    batch.retain(lease);
    let done = queue.commit(batch);
    assert_matches!(store.request(0, &[0], Priority::Demand), Err(Error::Pinned));

    gate.complete(Ok(()));
    done.wait_host().unwrap();
    store.request(0, &[0], Priority::Demand).unwrap();
}

#[test]
fn failed_load_fails_its_reader_and_still_unpins() {
    let backend = Backend::new();
    let queue = backend.new_queue().unwrap();
    let mut slot = slot();
    let fill = Slot::assign(&mut slot, key(1), &backend).unwrap();
    let lease = Slot::lease(&slot).unwrap();

    let mut batch = queue.batch();
    batch.wait(lease.loaded());
    batch.retain(lease);
    let done = queue.commit(batch);
    fill.finish(Err(Error::Backend("checksum mismatch".into())));
    assert_matches!(done.wait_host(), Err(Error::Upstream(_)));
    assert!(!Slot::is_busy(&slot));
}
