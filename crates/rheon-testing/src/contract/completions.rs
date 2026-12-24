//! Completions and the order of work, with copies.

use std::assert_matches;

use rheon_core::{Batch as _, Completion as _, Error, Queue as _, ReadBack, Signal as _};

use super::Device;
use crate::device::{byte_desc as desc, read_bytes, upload_bytes};

/// Reordered completions resolve independently.
pub fn reordered_completions_resolve_independently<B: ReadBack>(device: &Device<B>) {
    let backend = &device.backend;
    let (read1, loaded1) = backend.host_completion().unwrap();
    let (read2, loaded2) = backend.host_completion().unwrap();
    let (q1, q2) = (backend.new_queue().unwrap(), backend.new_queue().unwrap());

    let one = upload_bytes(backend, &[1]);
    let mut out = backend.alloc(&desc(1)).unwrap();
    let mut b1 = q1.batch();
    b1.wait(&loaded1);
    (device.copy)(&mut b1, &one, &mut out).unwrap();
    let done1 = q1.commit(b1);

    let mut b2 = q2.batch();
    b2.wait(&loaded2);
    let done2 = q2.commit(b2);

    // Read 2 finishes first; it must not satisfy the wait on read 1.
    read2.complete(Ok(()));
    done2.wait_host().unwrap();
    assert!(loaded1.poll().is_none());
    assert!(done1.poll().is_none());
    assert_eq!(read_bytes(backend, &out), [0]);

    read1.complete(Ok(()));
    done1.wait_host().unwrap();
    assert_eq!(read_bytes(backend, &out), [1]);
}

/// A signal dropped before it completes abandons its completion.
pub fn a_dropped_signal_abandons_its_completion<B: ReadBack>(device: &Device<B>) {
    let (read, loaded) = device.backend.host_completion().unwrap();
    drop(read);
    assert_matches!(loaded.wait_host(), Err(Error::Upstream(e)) if matches!(*e, Error::Abandoned));
}

/// Failed read leaves output untouched and propagates.
pub fn failed_read_leaves_output_untouched_and_propagates<B: ReadBack>(device: &Device<B>) {
    let backend = &device.backend;
    let queue = backend.new_queue().unwrap();
    let (read, loaded) = backend.host_completion().unwrap();

    let (one, two) = (upload_bytes(backend, &[1]), upload_bytes(backend, &[2]));
    let mut out = backend.alloc(&desc(1)).unwrap();
    let mut first = queue.batch();
    first.wait(&loaded);
    (device.copy)(&mut first, &one, &mut out).unwrap();
    let done = queue.commit(first);

    // A downstream batch waiting on the failed one fails with the same cause.
    let mut second = queue.batch();
    second.wait(&done);
    (device.copy)(&mut second, &two, &mut out).unwrap();
    let downstream = queue.commit(second);

    // One that doesn't wait on it runs, and doesn't fail.
    let mut other = backend.alloc(&desc(1)).unwrap();
    let mut third = queue.batch();
    (device.copy)(&mut third, &two, &mut other).unwrap();
    let unrelated = queue.commit(third);

    read.complete(Err(Error::Io(std::io::ErrorKind::UnexpectedEof.into())));
    assert_matches!(done.wait_host(), Err(Error::Upstream(e)) if matches!(*e, Error::Io(_)));
    assert_matches!(downstream.wait_host(), Err(Error::Upstream(e)) if matches!(*e, Error::Io(_)));
    unrelated.wait_host().unwrap();
    assert_eq!(read_bytes(backend, &out), [0]);
    assert_eq!(read_bytes(backend, &other), [2]);
}

/// A failure midway keeps what ran and skips the rest.
pub fn a_failure_midway_keeps_what_ran_and_skips_the_rest<B: ReadBack>(device: &Device<B>) {
    let backend = &device.backend;
    let queue = backend.new_queue().unwrap();
    let (read, loaded) = backend.host_completion().unwrap();
    let one = upload_bytes(backend, &[1]);
    let [mut before, mut after] = [0, 1].map(|_| backend.alloc(&desc(1)).unwrap());
    let mut batch = queue.batch();
    (device.copy)(&mut batch, &one, &mut before).unwrap();
    batch.wait(&loaded);
    (device.copy)(&mut batch, &one, &mut after).unwrap();
    let done = queue.commit(batch);
    read.complete(Err(Error::Io(std::io::ErrorKind::UnexpectedEof.into())));
    assert_matches!(done.wait_host(), Err(Error::Upstream(_)));
    assert_eq!(read_bytes(backend, &before), [1]);
    assert_eq!(read_bytes(backend, &after), [0]);
}

/// Waiting before the producer exists does not block the submitter.
pub fn waiting_before_the_producer_exists_does_not_block_the_submitter<B: ReadBack>(
    device: &Device<B>,
) {
    let backend = &device.backend;
    let queue = backend.new_queue().unwrap();
    let (read, loaded) = backend.host_completion().unwrap();

    let one = upload_bytes(backend, &[1]);
    let mut out = backend.alloc(&desc(1)).unwrap();
    let mut first = queue.batch();
    first.wait(&loaded);
    let done1 = queue.commit(first);
    let mut second = queue.batch();
    (device.copy)(&mut second, &one, &mut out).unwrap();
    let done2 = queue.commit(second);

    // Commits returned; the queue is in order, so the second batch can't have run yet.
    assert!(done2.poll().is_none());
    assert_eq!(read_bytes(backend, &out), [0]);

    read.complete(Ok(()));
    done1.wait_host().unwrap();
    done2.wait_host().unwrap();
    assert_eq!(read_bytes(backend, &out), [1]);
}

/// Queued batches resolve after their queue is dropped: the one waiting on a dropped signal fails, and those behind it, empty or
/// not, run once the worker is free.
pub fn queued_batches_resolve_after_their_queue_is_dropped<B: ReadBack>(device: &Device<B>) {
    let backend = &device.backend;
    let one = upload_bytes(backend, &[1]);
    // An empty batch right behind the one that fails, then one that copies; and the other way round.
    for empty_first in [true, false] {
        let queue = backend.new_queue().unwrap();
        let (read, loaded) = backend.host_completion().unwrap();
        let mut out = backend.alloc(&desc(1)).unwrap();
        let mut blocked = queue.batch();
        blocked.wait(&loaded);
        let done = queue.commit(blocked);
        let copy = |queue: &B::Queue, out: &mut B::Buffer| {
            let mut behind = queue.batch();
            (device.copy)(&mut behind, &one, out).unwrap();
            queue.commit(behind)
        };
        let behind = if empty_first {
            [queue.commit(queue.batch()), copy(&queue, &mut out)]
        } else {
            [copy(&queue, &mut out), queue.commit(queue.batch())]
        };
        drop(queue);
        drop(read);
        assert_matches!(done.wait_host(), Err(Error::Upstream(e)) if matches!(*e, Error::Abandoned));
        for done in behind {
            done.wait_host().unwrap();
        }
        assert_eq!(read_bytes(backend, &out), [1], "empty first {empty_first}");
    }
}

/// Commands run in order within and across batches.
pub fn commands_run_in_order_within_and_across_batches<B: ReadBack>(device: &Device<B>) {
    let backend = &device.backend;
    let queue = backend.new_queue().unwrap();
    let start: Vec<u8> = (0..=255).cycle().take(1 << 20).collect();
    let first = upload_bytes(backend, &start);
    let mut chain: Vec<_> = (0..17)
        .map(|_| backend.alloc(&desc(start.len())).unwrap())
        .collect();
    let mut done = None;
    let mut from = &first;
    for pair in chain.chunks_mut(2) {
        let mut batch = queue.batch();
        for to in pair {
            (device.copy)(&mut batch, from, to).unwrap();
            from = to;
        }
        done = Some(queue.commit(batch));
    }
    done.unwrap().wait_host().unwrap();
    assert!(read_bytes(backend, from) == start);
}

/// An empty batch resolves after the work before it.
pub fn an_empty_batch_resolves_after_the_work_before_it<B: ReadBack>(device: &Device<B>) {
    let backend = &device.backend;
    let queue = backend.new_queue().unwrap();
    let from = upload_bytes(backend, &vec![7; 64 << 20]);
    let mut to = backend.alloc(&desc(64 << 20)).unwrap();
    for _ in 0..4 {
        let mut batch = queue.batch();
        (device.copy)(&mut batch, &from, &mut to).unwrap();
        let work = queue.commit(batch);
        let empty = queue.commit(queue.batch());
        empty.wait_host().unwrap();
        assert_matches!(work.poll(), Some(Ok(())));
    }
}

/// Copies of any size are exact.
pub fn copies_of_any_size_are_exact<B: ReadBack>(device: &Device<B>) {
    let backend = &device.backend;
    let queue = backend.new_queue().unwrap();
    for len in [1, 2, 3, 4, 5, 4097] {
        let bytes: Vec<u8> = (1..=255).cycle().take(len).collect();
        let from = upload_bytes(backend, &bytes);
        let mut to = backend.alloc(&desc(len)).unwrap();
        let mut batch = queue.batch();
        (device.copy)(&mut batch, &from, &mut to).unwrap();
        queue.commit(batch).wait_host().unwrap();
        assert_eq!(read_bytes(backend, &to), bytes);
    }
}

/// Copies need buffers of one size and may be empty.
pub fn copies_need_buffers_of_one_size_and_may_be_empty<B: ReadBack>(device: &Device<B>) {
    let backend = &device.backend;
    let queue = backend.new_queue().unwrap();
    let from = upload_bytes(backend, &[1, 2]);
    let mut to = backend.alloc(&desc(1)).unwrap();
    let mut batch = queue.batch();
    assert_matches!(
        (device.copy)(&mut batch, &from, &mut to),
        Err(Error::Mismatch(_))
    );
    let nothing = upload_bytes(backend, &[]);
    let mut also_nothing = backend.alloc(&desc(0)).unwrap();
    (device.copy)(&mut batch, &nothing, &mut also_nothing).unwrap();
    queue.commit(batch).wait_host().unwrap();
    assert_eq!(read_bytes(backend, &also_nothing), [0_u8; 0]);
}
