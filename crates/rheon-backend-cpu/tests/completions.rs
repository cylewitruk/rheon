//! Completion points: independence, ordering, failure propagation, no unresolved completions.

use std::assert_matches;

use rheon_backend_cpu::{Backend, Buffer};
use rheon_core::{Backend as _, Batch as _, Completion as _, Error, Queue as _, Signal as _};

#[test]
fn reordered_completions_resolve_independently() {
    let backend = Backend::new();
    let (read1, loaded1) = backend.host_completion().unwrap();
    let (read2, loaded2) = backend.host_completion().unwrap();
    let (q1, q2) = (backend.new_queue().unwrap(), backend.new_queue().unwrap());

    let mut out = Buffer::from_f32s(&[0.0]);
    let mut b1 = q1.batch();
    b1.wait(&loaded1);
    b1.write_f32s(&mut out, vec![1.0]).unwrap();
    let done1 = q1.commit(b1);

    let mut b2 = q2.batch();
    b2.wait(&loaded2);
    let done2 = q2.commit(b2);

    // Read 2 finishes first; it must not satisfy the wait on read 1.
    read2.complete(Ok(()));
    done2.wait_host().unwrap();
    assert!(loaded1.poll().is_none());
    assert!(done1.poll().is_none());
    assert_eq!(out.to_f32s(), [0.0]);

    read1.complete(Ok(()));
    done1.wait_host().unwrap();
    assert_eq!(out.to_f32s(), [1.0]);
}

#[test]
fn failed_read_leaves_output_untouched_and_propagates() {
    let backend = Backend::new();
    let queue = backend.new_queue().unwrap();
    let (read, loaded) = backend.host_completion().unwrap();

    let mut out = Buffer::from_f32s(&[0.0]);
    let mut first = queue.batch();
    first.wait(&loaded);
    first.write_f32s(&mut out, vec![1.0]).unwrap();
    let done = queue.commit(first);

    // A downstream batch waiting on the failed one fails with the same cause.
    let mut second = queue.batch();
    second.wait(&done);
    second.write_f32s(&mut out, vec![2.0]).unwrap();
    let downstream = queue.commit(second);

    read.complete(Err(Error::Backend("short read".into())));
    assert_matches!(done.wait_host(), Err(Error::Upstream(e)) if matches!(*e, Error::Backend(_)));
    assert_matches!(downstream.wait_host(), Err(Error::Upstream(e)) if matches!(*e, Error::Backend(_)));
    assert_eq!(out.to_f32s(), [0.0]);
}

#[test]
fn dropped_signal_abandons_completion() {
    let (read, loaded) = Backend::new().host_completion().unwrap();
    drop(read);
    assert_matches!(loaded.wait_host(), Err(Error::Upstream(e)) if matches!(*e, Error::Abandoned));
}

#[test]
fn waiting_before_the_producer_exists_does_not_block_the_submitter() {
    let backend = Backend::new();
    let queue = backend.new_queue().unwrap();
    let (read, loaded) = backend.host_completion().unwrap();

    let mut out = Buffer::from_f32s(&[0.0]);
    let mut first = queue.batch();
    first.wait(&loaded);
    let done1 = queue.commit(first);
    let mut second = queue.batch();
    second.write_f32s(&mut out, vec![1.0]).unwrap();
    let done2 = queue.commit(second);

    // Commits returned; the queue is in order, so the second batch can't have run yet.
    assert!(done2.poll().is_none());
    assert_eq!(out.to_f32s(), [0.0]);

    read.complete(Ok(()));
    done1.wait_host().unwrap();
    done2.wait_host().unwrap();
    assert_eq!(out.to_f32s(), [1.0]);
}

#[test]
fn queued_batches_fail_when_their_producer_is_abandoned() {
    let backend = Backend::new();
    let queue = backend.new_queue().unwrap();
    let (read, loaded) = backend.host_completion().unwrap();
    let mut blocked = queue.batch();
    blocked.wait(&loaded);
    let done1 = queue.commit(blocked);
    let done2 = queue.commit(queue.batch());
    drop(queue);
    drop(read);
    assert_matches!(done1.wait_host(), Err(Error::Upstream(e)) if matches!(*e, Error::Abandoned));
    // The queue is in order: the batch behind it still runs once the worker is free.
    done2.wait_host().unwrap();
}

#[test]
fn write_must_fill_its_buffer() {
    let mut out = Buffer::from_f32s(&[0.0, 0.0]);
    let mut batch = Backend::new().new_queue().unwrap().batch();
    assert_matches!(batch.write_f32s(&mut out, vec![1.0]), Err(Error::Shape(_)));
}
