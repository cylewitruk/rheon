//! Completion points: independence, ordering, failure propagation, no unresolved completions.

#![cfg(target_os = "macos")]

use std::thread;

use common::{desc, device, upload};
use rheon_backend_metal::{Backend, Queue};
use rheon_core::{Backend as _, Batch as _, Completion as _, Error, Queue as _, Signal as _};
use rheon_testing::{completions_contract, handed_contract};

mod common;

completions_contract!(device());
handed_contract!(device());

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
