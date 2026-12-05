//! Buffers behind each other in one memory.

use std::{sync::Barrier, thread};

use common::{desc, upload};
use rheon_backend_cuda::{Backend, Buffer};
use rheon_core::{
    Backend as _, Batch as _, BufferWriter as _, Completion as _, DeviceBuffer as _, Frozen,
    Queue as _, Signal as _,
};

mod common;

fn after(backend: &Backend, before: &Buffer, len: usize) -> Option<Buffer> {
    backend.alloc_after(before, &desc(len)).unwrap()
}

/// The first buffer of a memory of 32 bytes.
fn first(backend: &Backend, len: usize) -> Buffer {
    backend.alloc_with_room(&desc(len), 32 - len).unwrap()
}

fn write(buffer: &mut Buffer, value: u8) {
    let all = vec![value; buffer.byte_len()];
    buffer.writer().write(0, &all).unwrap();
}

fn freeze(
    backend: &Backend,
    before: Option<&Frozen<Buffer>>,
    buffer: Buffer,
    bytes: usize,
) -> Frozen<Buffer> {
    backend.freeze(before, buffer, bytes).unwrap()
}

/// Whole words, which only write their own bytes.
#[test]
#[ignore = "needs a CUDA device"]
fn buffers_are_put_behind_the_last_one() {
    let backend = Backend::new().unwrap();
    let mut a = first(&backend, 8);
    assert_eq!(a.to_bytes().unwrap(), [0; 8]);
    let mut b = after(&backend, &a, 4).unwrap();
    let mut c = after(&backend, &b, 20).unwrap();
    assert!(after(&backend, &c, 4).is_none());
    for (at, buffer) in [&mut a, &mut b, &mut c].into_iter().enumerate() {
        write(buffer, u8::try_from(at + 1).unwrap());
        assert!(!buffer.in_use());
    }
    assert!(a.writer().write(6, &[9; 4]).is_err());
    assert_eq!(a.to_bytes().unwrap(), [1; 8]);
    assert_eq!(b.to_bytes().unwrap(), [2; 4]);
    assert_eq!(c.to_bytes().unwrap(), [3; 20]);
    assert!(a.id() != b.id() && b.id() != c.id());
    // Nothing else than whole words, and nothing without room.
    let odd = first(&backend, 6);
    assert!(after(&backend, &odd, 4).is_none());
    assert!(after(&backend, &first(&backend, 8), 6).is_none());
    assert!(after(&backend, &backend.alloc(&desc(8)).unwrap(), 4).is_none());
}

/// Also while a queued command uses it, and to one of many that ask at once.
#[test]
#[ignore = "needs a CUDA device"]
fn room_is_given_out_once() {
    let backend = Backend::new().unwrap();
    let a = first(&backend, 8);
    let b = after(&backend, &a, 4).unwrap();
    assert!(after(&backend, &a, 4).is_none());
    let c = after(&backend, &b, 4).unwrap();
    drop(b);
    assert!(after(&backend, &a, 4).is_none());
    drop(c);
    let queue = backend.new_queue().unwrap();
    let (signal, gate) = backend.host_completion().unwrap();
    let from = upload(&backend, &[7; 24]);
    let mut to = after(&backend, &a, 24).unwrap();
    let mut batch = queue.batch();
    batch.wait(&gate);
    batch.copy(&from, &mut to).unwrap();
    assert!(to.in_use() && !a.in_use());
    let done = queue.commit(batch);
    drop(to);
    assert!(after(&backend, &a, 4).is_none());
    signal.complete(Ok(()));
    done.wait_host().unwrap();
    for _ in 0..20 {
        let start = Barrier::new(6);
        let got = thread::scope(|scope| {
            let ask = || {
                start.wait();
                after(&backend, &a, 24)
            };
            let threads: Vec<_> = (0..6).map(|_| scope.spawn(ask)).collect();
            let got = threads.into_iter().map(|t| t.join().unwrap());
            got.flatten().collect::<Vec<_>>()
        });
        assert_eq!(got.len(), 1);
    }
}

#[test]
#[ignore = "needs a CUDA device"]
fn frozen_handles_read_all_and_forks_share_them() {
    let backend = Backend::new().unwrap();
    let mut a = first(&backend, 8);
    write(&mut a, 1);
    let kept = freeze(&backend, None, a, 8);
    let mut b = after(&backend, &kept, 8).unwrap();
    write(&mut b, 2);
    // One word of two.
    let both = freeze(&backend, Some(&kept), b, 4);
    assert_eq!(both.to_bytes().unwrap(), [[1; 4], [1; 4], [2; 4]].concat());
    assert!(after(&backend, &kept, 4).is_none());
    let mut c = after(&backend, &both, 20).unwrap();
    write(&mut c, 3);
    let c = backend.freeze(Some(&kept), c, 20).unwrap_err();
    let c = backend.freeze(Some(&both), c, 6).unwrap_err();
    let all = freeze(&backend, Some(&both), c, 20);
    drop(both);
    assert_eq!(
        all.to_bytes().unwrap()[8..],
        [vec![2; 4], vec![3; 20]].concat()
    );
    drop(all);
    let mut other = after(&backend, &kept, 24).unwrap();
    write(&mut other, 4);
    assert_eq!(kept.to_bytes().unwrap(), [1; 8]);
}
