//! Expert slots on Metal: fills, leases and queued readers pin slots; batches retain leases.

#![cfg(target_os = "macos")]

use std::{assert_matches, sync::Arc};

use common::{desc, upload};
use rheon_backend_metal::Backend;
use rheon_core::{
    Backend as _, Batch as _, BufferWriter as _, Completion as _, Error, ExpertKey, Queue as _,
    Signal as _, Slot,
};

mod common;

const fn key(expert: u16) -> ExpertKey {
    ExpertKey { layer: 0, expert }
}

/// Failure produced by this test fixture.
#[derive(Debug, thiserror::Error)]
enum FixtureError {
    /// The fixture rejected a checksum.
    #[error("checksum mismatch")]
    Checksum,
}

/// Assigns `slot` to `expert`, fills it with `bytes`, and finishes the load.
fn load(backend: &Backend, slot: &mut Arc<Slot<Backend>>, expert: u16, bytes: &[u8]) {
    let fill = Slot::assign(slot, key(expert), backend).unwrap();
    fill.writer().write(0, bytes).unwrap();
    fill.finish(Ok(()));
}

fn slot(backend: &Backend) -> Arc<Slot<Backend>> {
    Slot::new(backend, 0, &desc(2)).unwrap()
}

#[test]
fn outstanding_fill_pins_its_slot() {
    let backend = Backend::new().unwrap();
    let mut slot = slot(&backend);
    let fill = Slot::assign(&mut slot, key(1), &backend).unwrap();
    assert_matches!(
        Slot::assign(&mut slot, key(2), &backend),
        Err(Error::Pinned(_))
    );
    fill.writer().write(0, &[1, 2]).unwrap();
    fill.finish(Ok(()));
    load(&backend, &mut slot, 2, &[3, 4]);
}

#[test]
fn a_fill_writes_within_its_slot() {
    let backend = Backend::new().unwrap();
    let mut slot = slot(&backend);
    let fill = Slot::assign(&mut slot, key(1), &backend).unwrap();
    for (offset, bytes) in [(0, &[9; 3][..]), (2, &[9]), (usize::MAX, &[9])] {
        assert_matches!(fill.writer().write(offset, bytes), Err(Error::Mismatch(_)));
    }
    fill.writer().write(1, &[5]).unwrap();
    fill.finish(Ok(()));
    assert_eq!(Slot::lease(&slot).unwrap().buffer().to_bytes(), [0, 5]);
}

#[test]
fn queued_reader_pins_the_slot_after_its_lease_drops() {
    let backend = Backend::new().unwrap();
    let queue = backend.new_queue().unwrap();
    let (gate, opened) = backend.host_completion().unwrap();
    let mut slot = slot(&backend);
    load(&backend, &mut slot, 1, &[1, 2]);
    let lease = Slot::lease(&slot).unwrap();

    // The expert buffer is passed as an ordinary input, and the lease dropped before the batch runs.
    let mut out = backend.alloc(&desc(2)).unwrap();
    let mut batch = queue.batch();
    batch.wait(&opened);
    batch.copy(lease.buffer(), &mut out).unwrap();
    drop(lease);
    let done = queue.commit(batch);
    assert_matches!(
        Slot::assign(&mut slot, key(2), &backend),
        Err(Error::Pinned(_))
    );

    gate.complete(Ok(()));
    done.wait_host().unwrap();
    assert_eq!(out.to_bytes(), [1, 2]);
    load(&backend, &mut slot, 2, &[3, 4]);
}

#[test]
fn a_queued_reader_waits_for_its_fill_and_sees_it() {
    let backend = Backend::new().unwrap();
    let queue = backend.new_queue().unwrap();
    let mut slot = slot(&backend);
    let fill = Slot::assign(&mut slot, key(1), &backend).unwrap();
    let lease = Slot::lease(&slot).unwrap();

    // The read is committed first. It must not keep the fill from writing.
    let mut out = backend.alloc(&desc(2)).unwrap();
    let mut batch = queue.batch();
    batch.wait(lease.loaded());
    batch.copy(lease.buffer(), &mut out).unwrap();
    batch.retain(lease);
    let done = queue.commit(batch);
    fill.writer().write(0, &[3, 4]).unwrap();
    fill.finish(Ok(()));
    done.wait_host().unwrap();
    assert_eq!(out.to_bytes(), [3, 4]);
    assert!(!Slot::is_busy(&slot));
}

#[test]
fn an_empty_batch_keeps_its_lease_until_earlier_work_resolves() {
    let backend = Backend::new().unwrap();
    let queue = backend.new_queue().unwrap();
    let mut slot = slot(&backend);
    load(&backend, &mut slot, 1, &[1, 2]);
    for _ in 0..4 {
        let from = upload(&backend, &vec![7; 64 << 20]);
        let mut to = backend.alloc(&desc(64 << 20)).unwrap();
        let mut batch = queue.batch();
        batch.copy(&from, &mut to).unwrap();
        let work = queue.commit(batch);
        let mut empty = queue.batch();
        empty.retain(Slot::lease(&slot).unwrap());
        let done = queue.commit(empty);
        while done.poll().is_none() {
            // Sampled in this order, so that a free slot seen here was free before its batch resolved.
            let busy = Slot::is_busy(&slot);
            assert!(busy || done.poll().is_some() || work.poll().is_some());
        }
        assert!(!Slot::is_busy(&slot));
    }
}

#[test]
fn failed_load_fails_its_reader_and_still_unpins() {
    let backend = Backend::new().unwrap();
    let queue = backend.new_queue().unwrap();
    let mut slot = slot(&backend);
    let fill = Slot::assign(&mut slot, key(1), &backend).unwrap();
    let lease = Slot::lease(&slot).unwrap();

    let mut out = backend.alloc(&desc(2)).unwrap();
    let mut batch = queue.batch();
    batch.wait(lease.loaded());
    batch.copy(lease.buffer(), &mut out).unwrap();
    batch.retain(lease);
    let done = queue.commit(batch);
    fill.finish(Err(Error::backend(FixtureError::Checksum)));
    assert_matches!(done.wait_host(), Err(Error::Upstream(_)));
    assert!(!Slot::is_busy(&slot));
    assert_eq!(out.to_bytes(), [0, 0]);
}
