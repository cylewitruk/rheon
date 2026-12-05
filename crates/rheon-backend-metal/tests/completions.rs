//! Completion points: independence, ordering, failure propagation, no unresolved completions.

#![cfg(target_os = "macos")]

use std::{assert_matches, thread};

use common::{desc, upload};
use rheon_backend_metal::{Backend, Queue};
use rheon_core::{Backend as _, Batch as _, Completion as _, Error, Queue as _, Signal as _};

mod common;

#[test]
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
    assert_eq!(out.to_bytes(), [0]);

    read1.complete(Ok(()));
    done1.wait_host().unwrap();
    assert_eq!(out.to_bytes(), [1]);
}

/// A batch's command buffers end at its waits for what isn't done. Each has its times, once, and only on a queue that takes them.
#[test]
fn a_timed_queue_says_when_the_gpu_ran() {
    let backend = Backend::new().unwrap();
    let one = upload(&backend, &vec![1; 1 << 16]);
    let run = |queue: &Queue| {
        let (read, loaded) = backend.host_completion().unwrap();
        let mut first = backend.alloc(&desc(1 << 16)).unwrap();
        let mut out = backend.alloc(&desc(1 << 16)).unwrap();
        let mut batch = queue.batch();
        let id = batch.id();
        batch.copy(&one, &mut first).unwrap();
        batch.wait(&loaded);
        batch.copy(&first, &mut out).unwrap();
        let done = queue.commit(batch);
        // The first part has to be there before the wait is over.
        while first.to_bytes()[0] == 0 {
            thread::yield_now();
        }
        read.complete(Ok(()));
        done.wait_host().unwrap();
        (queue.take_times(id), queue.take_times(id), out.to_bytes())
    };
    let queue = backend.new_timed_queue().unwrap();
    let (times, again, bytes) = run(&queue);
    assert_eq!((times.len(), again.len()), (2, 0));
    // Committed before it ran, on the same clock. A device may not tell when it ran.
    let before = rheon_backend_metal::host_time();
    assert!(times.iter().all(|ran| ran.committed < before));
    assert!(times.iter().all(|ran| {
        ran.gpu
            .is_none_or(|[start, _]| start >= ran.committed && start < before)
    }));
    let told: Vec<[f64; 2]> = times.into_iter().filter_map(|ran| ran.gpu).collect();
    assert!(told.iter().all(|[start, end]| *start > 0.0 && end >= start));
    if let [first, second] = told[..] {
        assert!(second[0] >= first[1]);
    }
    let (none, _, same) = run(&backend.new_queue().unwrap());
    assert_eq!((none.len(), same), (0, bytes));
    // A batch that fails says nothing about what didn't run.
    let (read, loaded) = backend.host_completion().unwrap();
    let mut out = backend.alloc(&desc(1 << 16)).unwrap();
    let mut batch = queue.batch();
    let id = batch.id();
    batch.wait(&loaded);
    batch.copy(&one, &mut out).unwrap();
    let done = queue.commit(batch);
    read.complete(Err(Error::Abandoned));
    done.wait_host().unwrap_err();
    assert_eq!(queue.take_times(id), []);
}

#[test]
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
    assert_eq!(out.to_bytes(), [0]);
    assert_eq!(other.to_bytes(), [2]);
}

#[test]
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
    assert_eq!(before.to_bytes(), [1]);
    assert_eq!(after.to_bytes(), [0]);
}

#[test]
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
    assert_eq!(out.to_bytes(), [0]);

    read.complete(Ok(()));
    done1.wait_host().unwrap();
    done2.wait_host().unwrap();
    assert_eq!(out.to_bytes(), [1]);
}

#[test]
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
    assert_eq!(out.to_bytes(), [1]);
}

#[test]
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
    assert!(from.to_bytes() == start);
}

#[test]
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
        assert_eq!(to.to_bytes(), bytes);
    }
}

#[test]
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
    assert_eq!(also_nothing.to_bytes(), [0_u8; 0]);
}
