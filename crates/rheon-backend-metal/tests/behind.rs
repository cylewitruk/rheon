//! Buffers behind each other in one memory.

#![cfg(target_os = "macos")]

use common::{desc, device, upload};
use rheon_backend_metal::Backend;
use rheon_core::{Backend as _, Batch as _, Completion as _, Queue as _, Signal as _};
use rheon_testing::{
    behind_contract,
    contract::behind::{after, freeze, write},
};

mod common;

behind_contract!(device());

/// The host and another queue read what is committed, while a queue still writes the rows behind it.
#[test]
fn neighbors_are_read_while_rows_are_written() {
    let backend = Backend::new().unwrap();
    let len = 1 << 16;
    let mut head = backend.alloc_with_room(&desc(len), len).unwrap();
    write(&mut head, 1);
    let head = freeze(&backend, None, head, len);
    let mut next = after(&backend, &head, len).unwrap();
    let from = upload(&backend, &vec![2; len]);
    let queues = [(); 2].map(|()| backend.new_queue().unwrap());
    let (signal, gate) = backend.host_completion().unwrap();
    let mut batch = queues[0].batch();
    batch.copy(&from, &mut next).unwrap();
    batch.wait(&gate);
    batch.copy(&from, &mut next).unwrap();
    let writes = queues[0].commit(batch);
    let mut seen = backend.alloc(&desc(len)).unwrap();
    let mut batch = queues[1].batch();
    batch.copy(&head, &mut seen).unwrap();
    queues[1].commit(batch).wait_host().unwrap();
    assert_eq!(seen.to_bytes(), head.to_bytes());
    assert_eq!(seen.to_bytes(), vec![1; len]);
    signal.complete(Ok(()));
    writes.wait_host().unwrap();
    assert_eq!(next.to_bytes(), vec![2; len]);
    assert_eq!(head.to_bytes(), vec![1; len]);
}
