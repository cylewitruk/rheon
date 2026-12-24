//! Expert slots: fills, leases and queued readers pin slots; writes only through fills; batches retain
//! leases.

use std::{assert_matches, sync::Arc};

use rheon_backend_cpu::{Backend, Buffer};
use rheon_core::{
    Backend as _, Batch as _, BufferWriter as _, Completion as _, DType, DenseLayout, Error,
    ExpertKey, ExpertStore as _, PickId, Priority, Queue as _, RecordLayout, Resource, RouteRow,
    Routing, Signal as _, Slot, SlotStatus, TensorDesc,
};
use rheon_experts::{MemoryReader, OnDemand};
use rheon_layers::{
    ffn::{SwigluArithmetic, SwigluParams},
    moe::{MoeCombine as _, PickRows, Sum},
};

const fn key(expert: u16) -> ExpertKey {
    ExpertKey { layer: 0, expert }
}

fn slot() -> Arc<Slot<Backend>> {
    slot_at(0)
}

fn slot_at(index: u32) -> Arc<Slot<Backend>> {
    Slot::new(&Backend::new(), index, &TensorDesc::new(DType::F32, [2])).unwrap()
}

/// Failure produced by this test fixture.
#[derive(Debug, thiserror::Error)]
enum FixtureError {
    /// The fixture rejected a checksum.
    #[error("checksum mismatch")]
    Checksum,
    /// Reading the fixture failed.
    #[error("read failed")]
    Read,
}

/// Assigns `slot` to `expert` and finishes the load at once.
fn load(slot: &mut Arc<Slot<Backend>>, expert: u16) {
    Slot::assign(slot, key(expert), &Backend::new())
        .unwrap()
        .finish(Ok(()));
}

fn bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn store(slots: u32, experts: u16) -> OnDemand<Backend, MemoryReader> {
    let layout = RecordLayout::new([(1, 3, DenseLayout::Plain(DType::F32))]).unwrap();
    let mut reader = MemoryReader::new();
    let records = (0..experts).map(|e| (e, bytes(&[f32::from(e); 3])));
    reader.add(0, &layout, records).unwrap();
    OnDemand::new(Arc::new(Backend::new()), slots, reader).unwrap()
}

#[test]
fn outstanding_fill_pins_its_slot() {
    let backend = Backend::new();
    let mut slot = slot_at(7);
    let fill = Slot::assign(&mut slot, key(1), &backend).unwrap();
    // A late write from this load can't land in a newer expert: the slot can't be reassigned yet.
    assert_matches!(
        Slot::assign(&mut slot, key(2), &backend),
        Err(Error::Pinned(Resource::Slot(7)))
    );
    fill.writer().write(0, &bytes(&[1.0, 2.0])).unwrap();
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
        Err(Error::Pinned(_))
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
    let params = SwigluParams {
        dtype: DType::F32,
        hidden: 2,
        intermediate: 1,
        clamp: None,
        stacked: false,
        arithmetic: SwigluArithmetic::DEFAULT,
    };
    let route = Routing {
        rows: vec![RouteRow {
            ids: vec![1],
            weights: vec![1.0],
        }],
        ..Routing::default()
    };
    let rows = [PickRows {
        picks: &[PickId {
            row: 0,
            position: 0,
        }],
        rows: lease.buffer(),
    }];
    backend
        .moe_combine(
            &mut batch,
            &params.activations(),
            &route,
            &rows,
            Sum::Weighted,
            &mut out,
        )
        .unwrap();
    drop(lease);
    let done = queue.commit(batch);
    assert!(Slot::is_busy(&slot));
    assert_matches!(
        Slot::assign(&mut slot, key(2), &backend),
        Err(Error::Pinned(_))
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
    fill.writer().write(0, &bytes(&[3.0, 4.0])).unwrap();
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
    assert_matches!(Slot::lease(&slot()), Err(Error::Unassigned(0)));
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
    assert_matches!(
        store.request(0, &[3], Priority::Demand),
        Err(Error::Pinned(_))
    );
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
        Err(Error::Pinned(_))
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
    assert_matches!(
        store.request(0, &[0], Priority::Demand),
        Err(Error::Pinned(_))
    );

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
    fill.finish(Err(Error::backend(FixtureError::Checksum)));
    assert_matches!(done.wait_host(), Err(Error::Upstream(_)));
    assert!(!Slot::is_busy(&slot));
}

#[test]
fn loading_slot_serves_a_waiting_lease_but_is_not_resident() {
    let mut slots = vec![slot_at(0)];
    let fill = Slot::assign(&mut slots[0], key(1), &Backend::new()).unwrap();
    assert_eq!(slots[0].status(), SlotStatus::Loading(key(1)));

    let lease = Slot::lease(Slot::serving(&slots, key(1)).unwrap()).unwrap();
    assert!(lease.loaded().poll().is_none());

    fill.finish(Ok(()));
    assert_eq!(slots[0].status(), SlotStatus::Resident(key(1)));
    lease.loaded().wait_host().unwrap();
}

#[test]
fn failed_load_serves_no_one_and_a_retry_loads_afresh() {
    let backend = Backend::new();
    let mut slots = vec![slot_at(0), slot_at(1)];
    let fill = Slot::assign(&mut slots[0], key(1), &backend).unwrap();
    let early = Slot::lease(&slots[0]).unwrap();
    fill.finish(Err(Error::backend(FixtureError::Read)));

    assert_eq!(slots[0].status(), SlotStatus::Failed(key(1)));
    assert!(Slot::serving(&slots, key(1)).is_none());

    // The early lease still pins slot 0, so the retry takes slot 1 and succeeds.
    assert_matches!(
        Slot::assign(&mut slots[0], key(1), &backend),
        Err(Error::Pinned(_))
    );
    load(&mut slots[1], 1);
    let retry = Slot::lease(Slot::serving(&slots, key(1)).unwrap()).unwrap();
    retry.loaded().wait_host().unwrap();
    assert_matches!(early.loaded().wait_host(), Err(Error::Upstream(_)));

    // Once nothing uses it, the failed slot is free to take another expert.
    drop(early);
    load(&mut slots[0], 2);
    assert_eq!(slots[0].status(), SlotStatus::Resident(key(2)));
}
