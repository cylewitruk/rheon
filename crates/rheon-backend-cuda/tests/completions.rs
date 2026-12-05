//! Completion points: independence, ordering, failure propagation, no unresolved completions.

use std::assert_matches;

use common::{desc, upload};
use rheon_backend_cuda::Backend;
use rheon_core::{Backend as _, Batch as _, Completion as _, Error, Queue as _, Signal as _};

mod common;

#[test]
#[ignore = "needs a CUDA device"]
fn reordered_completions_resolve_independently() {
    let backend = Backend::new().unwrap();
    let (read1, loaded1) = backend.host_completion().unwrap();
    let (read2, loaded2) = backend.host_completion().unwrap();
    let (q1, q2) = (backend.new_queue().unwrap(), backend.new_queue().unwrap());

    let one = upload(&backend, &[1]);
    let mut out = backend.alloc(&desc(1)).unwrap();
    let mut b1 = q1.batch();
    b1.wait(&loaded1);
    b1.copy(&one, &mut out).unwrap();
    let done1 = q1.commit(b1);

    let mut b2 = q2.batch();
    b2.wait(&loaded2);
    let done2 = q2.commit(b2);

    // Read 2 finishes first; it must not satisfy the wait on read 1.
    read2.complete(Ok(()));
    done2.wait_host().unwrap();
    assert!(loaded1.poll().is_none());
    assert!(done1.poll().is_none());
    assert_eq!(out.to_bytes().unwrap(), [0]);

    read1.complete(Ok(()));
    done1.wait_host().unwrap();
    assert_eq!(out.to_bytes().unwrap(), [1]);
}

#[test]
#[ignore = "needs a CUDA device"]
fn failed_read_leaves_output_untouched_and_propagates() {
    let backend = Backend::new().unwrap();
    let queue = backend.new_queue().unwrap();
    let (read, loaded) = backend.host_completion().unwrap();

    let (one, two) = (upload(&backend, &[1]), upload(&backend, &[2]));
    let mut out = backend.alloc(&desc(1)).unwrap();
    let mut first = queue.batch();
    first.wait(&loaded);
    first.copy(&one, &mut out).unwrap();
    let done = queue.commit(first);

    // A downstream batch waiting on the failed one fails with the same cause.
    let mut second = queue.batch();
    second.wait(&done);
    second.copy(&two, &mut out).unwrap();
    let downstream = queue.commit(second);

    // One that doesn't wait on it runs, and doesn't fail.
    let mut other = backend.alloc(&desc(1)).unwrap();
    let mut third = queue.batch();
    third.copy(&two, &mut other).unwrap();
    let unrelated = queue.commit(third);

    read.complete(Err(Error::Backend("short read".into())));
    assert_matches!(done.wait_host(), Err(Error::Upstream(e)) if matches!(*e, Error::Backend(_)));
    assert_matches!(downstream.wait_host(), Err(Error::Upstream(e)) if matches!(*e, Error::Backend(_)));
    unrelated.wait_host().unwrap();
    assert_eq!(out.to_bytes().unwrap(), [0]);
    assert_eq!(other.to_bytes().unwrap(), [2]);
}

#[test]
#[ignore = "needs a CUDA device"]
fn a_failure_midway_keeps_what_ran_and_skips_the_rest() {
    let backend = Backend::new().unwrap();
    let queue = backend.new_queue().unwrap();
    let (read, loaded) = backend.host_completion().unwrap();
    let one = upload(&backend, &[1]);
    let [mut before, mut after] = [0, 1].map(|_| backend.alloc(&desc(1)).unwrap());
    let mut batch = queue.batch();
    batch.copy(&one, &mut before).unwrap();
    batch.wait(&loaded);
    batch.copy(&one, &mut after).unwrap();
    let done = queue.commit(batch);
    read.complete(Err(Error::Backend("short read".into())));
    assert_matches!(done.wait_host(), Err(Error::Upstream(_)));
    assert_eq!(before.to_bytes().unwrap(), [1]);
    assert_eq!(after.to_bytes().unwrap(), [0]);
}

#[test]
#[ignore = "needs a CUDA device"]
fn waiting_before_the_producer_exists_does_not_block_the_submitter() {
    let backend = Backend::new().unwrap();
    let queue = backend.new_queue().unwrap();
    let (read, loaded) = backend.host_completion().unwrap();

    let one = upload(&backend, &[1]);
    let mut out = backend.alloc(&desc(1)).unwrap();
    let mut first = queue.batch();
    first.wait(&loaded);
    let done1 = queue.commit(first);
    let mut second = queue.batch();
    second.copy(&one, &mut out).unwrap();
    let done2 = queue.commit(second);

    // Commits returned; the queue is in order, so the second batch can't have run yet.
    assert!(done2.poll().is_none());
    assert_eq!(out.to_bytes().unwrap(), [0]);

    read.complete(Ok(()));
    done1.wait_host().unwrap();
    done2.wait_host().unwrap();
    assert_eq!(out.to_bytes().unwrap(), [1]);
}

#[test]
#[ignore = "needs a CUDA device"]
fn queued_batches_resolve_after_their_queue_is_dropped() {
    let backend = Backend::new().unwrap();
    let queue = backend.new_queue().unwrap();
    let (read, loaded) = backend.host_completion().unwrap();
    let one = upload(&backend, &[1]);
    let mut out = backend.alloc(&desc(1)).unwrap();
    let mut blocked = queue.batch();
    blocked.wait(&loaded);
    let done1 = queue.commit(blocked);
    let mut behind = queue.batch();
    behind.copy(&one, &mut out).unwrap();
    let done2 = queue.commit(behind);
    drop(queue);
    drop(read);
    assert_matches!(done1.wait_host(), Err(Error::Upstream(e)) if matches!(*e, Error::Abandoned));
    // The queue is in order: the batch behind it still runs once the worker is free.
    done2.wait_host().unwrap();
    assert_eq!(out.to_bytes().unwrap(), [1]);
}

#[test]
#[ignore = "needs a CUDA device"]
fn commands_run_in_order_within_and_across_batches() {
    let backend = Backend::new().unwrap();
    let queue = backend.new_queue().unwrap();
    let start: Vec<u8> = (0..=255).cycle().take(1 << 20).collect();
    let first = upload(&backend, &start);
    let mut chain: Vec<_> = (0..17)
        .map(|_| backend.alloc(&desc(start.len())).unwrap())
        .collect();
    let mut done = None;
    let mut from = &first;
    for pair in chain.chunks_mut(2) {
        let mut batch = queue.batch();
        for to in pair {
            batch.copy(from, to).unwrap();
            from = to;
        }
        done = Some(queue.commit(batch));
    }
    done.unwrap().wait_host().unwrap();
    assert!(from.to_bytes().unwrap() == start);
}

#[test]
#[ignore = "needs a CUDA device"]
fn an_empty_batch_resolves_after_the_work_before_it() {
    let backend = Backend::new().unwrap();
    let queue = backend.new_queue().unwrap();
    let from = upload(&backend, &vec![7; 64 << 20]);
    let mut to = backend.alloc(&desc(64 << 20)).unwrap();
    for _ in 0..4 {
        let mut batch = queue.batch();
        batch.copy(&from, &mut to).unwrap();
        let work = queue.commit(batch);
        let empty = queue.commit(queue.batch());
        empty.wait_host().unwrap();
        assert_matches!(work.poll(), Some(Ok(())));
    }
}

#[test]
#[ignore = "needs a CUDA device"]
fn copies_of_any_size_are_exact() {
    let backend = Backend::new().unwrap();
    let queue = backend.new_queue().unwrap();
    for len in [1, 2, 3, 4, 5, 4097] {
        let bytes: Vec<u8> = (1..=255).cycle().take(len).collect();
        let from = upload(&backend, &bytes);
        let mut to = backend.alloc(&desc(len)).unwrap();
        let mut batch = queue.batch();
        batch.copy(&from, &mut to).unwrap();
        queue.commit(batch).wait_host().unwrap();
        assert_eq!(to.to_bytes().unwrap(), bytes);
    }
}

#[test]
#[ignore = "needs a CUDA device"]
fn copies_need_buffers_of_one_size_and_may_be_empty() {
    let backend = Backend::new().unwrap();
    let queue = backend.new_queue().unwrap();
    let from = upload(&backend, &[1, 2]);
    let mut to = backend.alloc(&desc(1)).unwrap();
    let mut batch = queue.batch();
    assert_matches!(batch.copy(&from, &mut to), Err(Error::Shape(_)));
    let nothing = upload(&backend, &[]);
    let mut also_nothing = backend.alloc(&desc(0)).unwrap();
    batch.copy(&nothing, &mut also_nothing).unwrap();
    queue.commit(batch).wait_host().unwrap();
    assert_eq!(also_nothing.to_bytes().unwrap(), [0_u8; 0]);
}
