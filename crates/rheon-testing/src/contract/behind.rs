//! Buffers behind each other in one memory, whole words each.

use std::{sync::Barrier, thread};

use rheon_core::{
    Backend, Batch as _, BufferWriter as _, Completion as _, DeviceBuffer, Frozen, Queue as _,
    ReadBack, Signal as _,
};

use super::Device;
use crate::device::{byte_desc as desc, read_bytes, upload_bytes};

/// A buffer of `len` bytes behind `before` in its memory, if there is room.
pub fn after<B: Backend>(backend: &B, before: &B::Buffer, len: usize) -> Option<B::Buffer> {
    backend.alloc_after(before, &desc(len)).unwrap()
}

/// The first buffer of a memory of 32 bytes.
pub fn first<B: Backend>(backend: &B, len: usize) -> B::Buffer {
    backend.alloc_with_room(&desc(len), 32 - len).unwrap()
}

/// Fills `buffer` with `value`.
pub fn write(buffer: &mut impl DeviceBuffer, value: u8) {
    let all = vec![value; buffer.byte_len()];
    buffer.writer().write(0, &all).unwrap();
}

/// `buffer`'s first `bytes`, frozen behind `before`.
pub fn freeze<B: Backend>(
    backend: &B,
    before: Option<&Frozen<B::Buffer>>,
    buffer: B::Buffer,
    bytes: usize,
) -> Frozen<B::Buffer> {
    backend.freeze(before, buffer, bytes).unwrap()
}

/// Whole words, which only write their own bytes.
pub fn buffers_are_put_behind_the_last_one<B: ReadBack>(device: &Device<B>) {
    let backend = &device.backend;
    let mut a = first(backend, 8);
    assert_eq!(read_bytes(backend, &a), [0; 8]);
    let mut b = after(backend, &a, 4).unwrap();
    let mut c = after(backend, &b, 20).unwrap();
    assert!(after(backend, &c, 4).is_none());
    for (at, buffer) in [&mut a, &mut b, &mut c].into_iter().enumerate() {
        write(buffer, u8::try_from(at + 1).unwrap());
        assert!(!buffer.in_use());
    }
    assert!(a.writer().write(6, &[9; 4]).is_err());
    assert_eq!(read_bytes(backend, &a), [1; 8]);
    assert_eq!(read_bytes(backend, &b), [2; 4]);
    assert_eq!(read_bytes(backend, &c), [3; 20]);
    assert!(a.id() != b.id() && b.id() != c.id());
    // Nothing else than whole words, and nothing without room.
    let odd = first(backend, 6);
    assert!(after(backend, &odd, 4).is_none());
    assert!(after(backend, &first(backend, 8), 6).is_none());
    assert!(after(backend, &backend.alloc(&desc(8)).unwrap(), 4).is_none());
}

/// Also while a queued command uses it, and to one of many that ask at once.
pub fn room_is_given_out_once<B: ReadBack>(device: &Device<B>) {
    let backend = &device.backend;
    let a = first(backend, 8);
    let b = after(backend, &a, 4).unwrap();
    assert!(after(backend, &a, 4).is_none());
    let c = after(backend, &b, 4).unwrap();
    drop(b);
    assert!(after(backend, &a, 4).is_none());
    drop(c);
    let queue = backend.new_queue().unwrap();
    let (signal, gate) = backend.host_completion().unwrap();
    let from = upload_bytes(backend, &[7; 24]);
    let mut to = after(backend, &a, 24).unwrap();
    let mut batch = queue.batch();
    batch.wait(&gate);
    (device.copy)(&mut batch, &from, &mut to).unwrap();
    assert!(to.in_use() && !a.in_use());
    let done = queue.commit(batch);
    drop(to);
    assert!(after(backend, &a, 4).is_none());
    signal.complete(Ok(()));
    done.wait_host().unwrap();
    for _ in 0..20 {
        let start = Barrier::new(6);
        let got = thread::scope(|scope| {
            let ask = || {
                start.wait();
                after(backend, &a, 24)
            };
            let threads: Vec<_> = (0..6).map(|_| scope.spawn(ask)).collect();
            let got = threads.into_iter().map(|t| t.join().unwrap());
            got.flatten().collect::<Vec<_>>()
        });
        assert_eq!(got.len(), 1);
    }
}

/// Frozen handles read all and forks share them.
pub fn frozen_handles_read_all_and_forks_share_them<B: ReadBack>(device: &Device<B>) {
    let backend = &device.backend;
    let mut a = first(backend, 8);
    write(&mut a, 1);
    let kept = freeze(backend, None, a, 8);
    let mut b = after(backend, &kept, 8).unwrap();
    write(&mut b, 2);
    // One word of two.
    let both = freeze(backend, Some(&kept), b, 4);
    assert_eq!(
        read_bytes(backend, &both),
        [[1; 4], [1; 4], [2; 4]].concat()
    );
    assert!(after(backend, &kept, 4).is_none());
    let mut c = after(backend, &both, 20).unwrap();
    write(&mut c, 3);
    let c = backend.freeze(Some(&kept), c, 20).unwrap_err();
    let c = backend.freeze(Some(&both), c, 6).unwrap_err();
    let all = freeze(backend, Some(&both), c, 20);
    drop(both);
    assert_eq!(
        read_bytes(backend, &all)[8..],
        [vec![2; 4], vec![3; 20]].concat()
    );
    drop(all);
    let mut other = after(backend, &kept, 24).unwrap();
    write(&mut other, 4);
    assert_eq!(read_bytes(backend, &kept), [1; 8]);
}
