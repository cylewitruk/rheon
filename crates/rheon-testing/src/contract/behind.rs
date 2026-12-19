//! Buffers behind each other in one memory, whole words each, of the device's word.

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

/// The first buffer of a memory of 8 words of `word` bytes.
pub fn first<B: Backend>(backend: &B, len: usize, word: usize) -> B::Buffer {
    backend.alloc_with_room(&desc(len), 8 * word - len).unwrap()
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

/// Whole words, which only write their own bytes; nothing behind a full memory, or a buffer by itself.
pub fn buffers_are_put_behind_the_last_one<B: ReadBack>(device: &Device<B>) {
    let (backend, w) = (&device.backend, device.word);
    let mut a = first(backend, 2 * w, w);
    assert_eq!(read_bytes(backend, &a), vec![0; 2 * w]);
    let mut b = after(backend, &a, w).unwrap();
    let mut c = after(backend, &b, 5 * w).unwrap();
    assert!(after(backend, &c, w).is_none());
    for (at, buffer) in [&mut a, &mut b, &mut c].into_iter().enumerate() {
        write(buffer, u8::try_from(at + 1).unwrap());
        assert!(!buffer.in_use());
    }
    // A write across the end.
    assert!(
        a.writer()
            .write(2 * w - w.div_ceil(2), &vec![9; w.max(2)])
            .is_err()
    );
    assert_eq!(read_bytes(backend, &a), vec![1; 2 * w]);
    assert_eq!(read_bytes(backend, &b), vec![2; w]);
    assert_eq!(read_bytes(backend, &c), vec![3; 5 * w]);
    assert!(a.id() != b.id() && b.id() != c.id());

    // Nothing else than whole words, and nothing without room.
    if w > 1 {
        let odd = first(backend, w + w / 2, w);
        assert!(after(backend, &odd, w).is_none());
        assert!(after(backend, &first(backend, 2 * w, w), w + w / 2).is_none());
    }
    assert!(after(backend, &backend.alloc(&desc(2 * w)).unwrap(), w).is_none());
}

/// Only the last one has room behind it, however the others go; also while a queued command or a writer uses it, and to one of many
/// that ask at once. A cancelled command gives it back.
pub fn room_is_given_out_once<B: ReadBack>(device: &Device<B>) {
    let (backend, w) = (&device.backend, device.word);
    let a = first(backend, 2 * w, w);
    let b = after(backend, &a, w).unwrap();
    assert!(after(backend, &a, w).is_none());
    let c = after(backend, &b, w).unwrap();
    drop(b);
    assert!(
        after(backend, &a, w).is_none(),
        "another one reaches further"
    );
    drop(c);
    let full = after(backend, &a, 6 * w).unwrap();
    assert!(after(backend, &a, w).is_none());
    drop(full);
    assert!(after(backend, &a, w).is_some());

    // A queued command keeps the bytes it uses, though its buffer is gone.
    let queue = backend.new_queue().unwrap();
    let (signal, gate) = backend.host_completion().unwrap();
    let from = upload_bytes(backend, &vec![7; 6 * w]);
    let mut to = after(backend, &a, 6 * w).unwrap();
    let mut batch = queue.batch();
    batch.wait(&gate);
    (device.copy)(&mut batch, &from, &mut to).unwrap();
    assert!(to.in_use() && !a.in_use());
    let done = queue.commit(batch);
    drop(to);
    assert!(after(backend, &a, w).is_none());
    signal.complete(Ok(()));
    done.wait_host().unwrap();

    // A cancelled one gives them back.
    let mut to = after(backend, &a, 6 * w).unwrap();
    let mut batch = queue.batch();
    (device.copy)(&mut batch, &from, &mut to).unwrap();
    drop(to);
    assert!(after(backend, &a, w).is_none());
    drop(batch);
    assert!(after(backend, &a, w).is_some());

    // A handle that still writes keeps its bytes.
    let mut last = after(backend, &a, 2 * w).unwrap();
    let writer = last.writer();
    drop(last);
    assert!(after(backend, &a, w).is_none());
    drop(writer);
    assert!(after(backend, &a, w).is_some());

    for _ in 0..50 {
        let start = Barrier::new(8);
        let got = thread::scope(|scope| {
            let ask = || {
                start.wait();
                after(backend, &a, 6 * w)
            };
            let threads: Vec<_> = (0..8).map(|_| scope.spawn(ask)).collect();
            let got = threads.into_iter().map(|t| t.join().unwrap());
            got.flatten().collect::<Vec<_>>()
        });
        assert_eq!(got.len(), 1);
    }
}

/// Frozen handles read all, in any order in which the others go, and forks share them; a fork gets no room.
pub fn frozen_handles_read_all_and_forks_share_them<B: ReadBack>(device: &Device<B>) {
    let (backend, w) = (&device.backend, device.word);
    let mut a = first(backend, 2 * w, w);
    write(&mut a, 1);
    let kept = freeze(backend, None, a, 2 * w);
    let mut b = after(backend, &kept, 2 * w).unwrap();
    write(&mut b, 2);
    // One word of two.
    let both = freeze(backend, Some(&kept), b, w);
    assert_eq!(
        read_bytes(backend, &both),
        [vec![1; 2 * w], vec![2; w]].concat()
    );
    assert!(after(backend, &kept, w).is_none(), "a fork gets no room");
    let mut c = after(backend, &both, 5 * w).unwrap();
    write(&mut c, 3);
    let c = backend.freeze(Some(&kept), c, 5 * w).unwrap_err();
    let c = backend.freeze(Some(&both), c, 5 * w + 1).unwrap_err();
    let c = if w > 1 {
        backend.freeze(Some(&both), c, w + w / 2).unwrap_err()
    } else {
        c
    };
    let all = freeze(backend, Some(&both), c, 5 * w);
    drop(both);
    assert_eq!(
        read_bytes(backend, &all)[2 * w..],
        [vec![2; w], vec![3; 5 * w]].concat()
    );
    assert!(after(backend, &all, w).is_none());
    drop(all);
    let mut other = after(backend, &kept, 6 * w).unwrap();
    write(&mut other, 4);
    assert_eq!(read_bytes(backend, &kept), vec![1; 2 * w]);
}

/// A fork frozen whole behind a kept buffer reads both, and the kept one gets no room; once it is gone, the room behind is given out
/// again, and the kept buffer keeps its bytes.
pub fn a_whole_fork_gives_its_room_back_once_gone<B: ReadBack>(device: &Device<B>) {
    let (backend, w) = (&device.backend, device.word);
    let mut a = first(backend, 2 * w, w);
    write(&mut a, 1);
    let kept = freeze(backend, None, a, 2 * w);
    let mut b = after(backend, &kept, 2 * w).unwrap();
    write(&mut b, 2);
    let longer = freeze(backend, Some(&kept), b, 2 * w);
    assert!(after(backend, &kept, w).is_none(), "a fork gets no room");
    assert_eq!(
        read_bytes(backend, &longer),
        [vec![1; 2 * w], vec![2; 2 * w]].concat()
    );
    drop(longer);
    let mut other = after(backend, &kept, 6 * w).unwrap();
    write(&mut other, 3);
    assert_eq!(read_bytes(backend, &kept), vec![1; 2 * w]);
    assert_eq!(read_bytes(backend, &other), vec![3; 6 * w]);
}

/// A frozen handle reads all that was frozen, also once those it was frozen behind are gone; a memory frozen to its end has no room.
pub fn frozen_handles_read_all_whatever_goes_first<B: ReadBack>(device: &Device<B>) {
    let (backend, w) = (&device.backend, device.word);
    let mut a = first(backend, 2 * w, w);
    write(&mut a, 1);
    let a = freeze(backend, None, a, 2 * w);
    let mut b = after(backend, &a, 2 * w).unwrap();
    write(&mut b, 2);
    // One word of two is kept, and the other's room is free.
    let both = freeze(backend, Some(&a), b, w);
    assert_eq!(
        read_bytes(backend, &both),
        [vec![1; 2 * w], vec![2; w]].concat()
    );
    assert!(after(backend, &a, w).is_none());
    drop(a);
    let mut c = after(backend, &both, 5 * w).unwrap();
    write(&mut c, 3);
    let all = freeze(backend, Some(&both), c, 5 * w);
    drop(both);
    assert_eq!(
        read_bytes(backend, &all),
        [vec![1; 2 * w], vec![2; w], vec![3; 5 * w]].concat()
    );
    assert!(after(backend, &all, w).is_none());
}

/// A buffer that can't be frozen is handed back whole: not right behind, longer than it is, of another memory, or in use.
pub fn freezing_what_is_not_there_hands_it_back<B: ReadBack>(device: &Device<B>) {
    let (backend, w) = (&device.backend, device.word);
    let a = freeze(backend, None, first(backend, 2 * w, w), 2 * w);
    let b = after(backend, &a, 2 * w).unwrap();
    let c = after(backend, &b, 2 * w).unwrap();
    let c = backend.freeze(Some(&a), c, 2 * w).unwrap_err();
    let c = backend.freeze(None, c, 3 * w).unwrap_err();
    let elsewhere = backend.freeze(Some(&a), first(backend, 2 * w, w), 2 * w);
    assert_eq!(elsewhere.unwrap_err().byte_len(), 2 * w);
    let mut c = c;
    let writer = c.writer();
    let c = backend.freeze(None, c, 2 * w).unwrap_err();
    let c = Frozen::new(c).unwrap_err();
    drop(writer);
    let c = backend.freeze(None, c, 2 * w).unwrap();

    // What was handed back still holds its bytes.
    drop(c);
    assert!(after(backend, &b, 2 * w).is_some());
    assert_eq!(freeze(backend, Some(&a), b, 2 * w).byte_len(), 4 * w);
}
