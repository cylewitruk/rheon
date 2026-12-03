//! Buffers behind each other in one memory.

use std::{sync::Barrier, thread};

use rheon_backend_cpu::{Backend, Buffer};
use rheon_core::{
    Backend as _, Batch as _, BufferWriter as _, Completion as _, DType, DeviceBuffer as _, Frozen,
    Queue as _, Signal as _, TensorDesc,
};

fn bytes(len: usize) -> TensorDesc {
    TensorDesc::new(DType::U8, [len])
}

fn after(before: &Buffer, len: usize) -> Option<Buffer> {
    Backend::new().alloc_after(before, &bytes(len)).unwrap()
}

/// The first buffer of a memory of 12 bytes.
fn first(len: usize) -> Buffer {
    let backend = Backend::new();
    backend.alloc_with_room(&bytes(len), 12 - len).unwrap()
}

fn write(buffer: &mut Buffer, value: u8) {
    let all = vec![value; buffer.byte_len()];
    buffer.writer().write(0, &all).unwrap();
}

fn freeze(before: Option<&Frozen<Buffer>>, buffer: Buffer, bytes: usize) -> Frozen<Buffer> {
    Backend::new().freeze(before, buffer, bytes).unwrap()
}

/// Buffers are cut from their memory's end on, and only write their own bytes.
#[test]
fn buffers_are_put_behind_the_last_one() {
    let mut a = first(4);
    let mut b = after(&a, 3).unwrap();
    let mut c = after(&b, 5).unwrap();
    // It's full, also for nothing more than a byte.
    assert!(after(&c, 1).is_none());
    assert!(after(&c, 0).is_some());
    for (at, buffer) in [&mut a, &mut b, &mut c].into_iter().enumerate() {
        write(buffer, u8::try_from(at + 1).unwrap());
        assert!(!buffer.in_use());
    }
    assert!(a.writer().write(3, &[9, 9]).is_err());
    assert_eq!(a.to_bytes(), [1; 4]);
    assert_eq!(b.to_bytes(), [2; 3]);
    assert_eq!(c.to_bytes(), [3; 5]);
    assert!(a.id() != b.id() && b.id() != c.id());
    // A buffer by itself has no room.
    assert!(after(&Backend::new().alloc(&bytes(4)).unwrap(), 1).is_none());
}

/// Only the last one has room behind it, however the others go.
#[test]
fn room_is_given_out_once() {
    let head = first(4);
    let b = after(&head, 3).unwrap();
    assert!(after(&head, 1).is_none());
    let c = after(&b, 2).unwrap();
    drop(b);
    assert!(after(&head, 1).is_none(), "another one reaches further");
    drop(c);
    let full = after(&head, 8).unwrap();
    assert!(after(&head, 1).is_none());
    drop(full);
    assert!(after(&head, 1).is_some());
    // A handle that still writes keeps its bytes.
    let mut last = after(&head, 2).unwrap();
    let writer = last.writer();
    drop(last);
    assert!(after(&head, 1).is_none());
    drop(writer);
    assert!(after(&head, 1).is_some());
}

/// Many ask at once, and one gets it.
#[test]
fn room_is_given_to_one_of_many() {
    for _ in 0..50 {
        let a = first(4);
        let start = Barrier::new(8);
        let got = thread::scope(|scope| {
            let ask = || {
                start.wait();
                after(&a, 8)
            };
            let threads: Vec<_> = (0..8).map(|_| scope.spawn(ask)).collect();
            let got = threads.into_iter().map(|t| t.join().unwrap());
            got.flatten().collect::<Vec<_>>()
        });
        assert_eq!(got.len(), 1);
    }
}

/// A frozen handle reads all that was frozen, in any order in which the others go.
#[test]
fn frozen_handles_read_all() {
    let mut a = first(4);
    write(&mut a, 1);
    let a = freeze(None, a, 4);
    let mut b = after(&a, 4).unwrap();
    write(&mut b, 2);
    // Two of four are kept, and the others' room is free.
    let both = freeze(Some(&a), b, 2);
    assert_eq!(both.to_bytes(), [1, 1, 1, 1, 2, 2]);
    assert!(after(&a, 1).is_none());
    drop(a);
    let mut c = after(&both, 6).unwrap();
    write(&mut c, 3);
    let all = freeze(Some(&both), c, 6);
    drop(both);
    assert_eq!(all.to_bytes(), [1, 1, 1, 1, 2, 2, 3, 3, 3, 3, 3, 3]);
    assert!(after(&all, 1).is_none());
}

/// What a checkpoint reads stays, and the room behind it is given out once what went on from it is gone.
#[test]
fn forks_share_what_is_frozen() {
    let mut a = first(4);
    write(&mut a, 1);
    let kept = freeze(None, a, 4);
    let mut b = after(&kept, 4).unwrap();
    write(&mut b, 2);
    let longer = freeze(Some(&kept), b, 4);
    assert!(after(&kept, 1).is_none(), "a fork gets no room");
    assert_eq!(longer.to_bytes()[4..], [2; 4]);
    drop(longer);
    let mut other = after(&kept, 8).unwrap();
    write(&mut other, 3);
    assert_eq!(kept.to_bytes(), [1; 4]);
}

#[test]
fn freezing_what_is_not_there_hands_it_back() {
    let backend = Backend::new();
    let a = freeze(None, first(2), 2);
    let b = after(&a, 2).unwrap();
    let c = after(&b, 2).unwrap();
    // Not right behind, longer than it is, of another memory, and in use.
    let c = backend.freeze(Some(&a), c, 2).unwrap_err();
    let c = backend.freeze(None, c, 3).unwrap_err();
    let elsewhere = first(2);
    let elsewhere = backend.freeze(Some(&a), elsewhere, 2).unwrap_err();
    assert_eq!(elsewhere.byte_len(), 2);
    let mut c = c;
    let writer = c.writer();
    let c = backend.freeze(None, c, 2).unwrap_err();
    let c = Frozen::new(c).unwrap_err();
    drop(writer);
    let c = backend.freeze(None, c, 2).unwrap();
    // What was handed back still holds its bytes.
    drop(c);
    assert!(after(&b, 2).is_some());
    assert_eq!(freeze(Some(&a), b, 2).byte_len(), 4);
}

/// A queued command keeps the bytes it uses, though its buffer is gone; a cancelled one gives them back.
#[test]
fn queued_commands_keep_their_bytes() {
    let backend = Backend::new();
    let a = first(4);
    let queue = backend.new_queue().unwrap();
    let (signal, gate) = backend.host_completion().unwrap();
    let mut b = after(&a, 4).unwrap();
    let mut batch = queue.batch();
    batch.wait(&gate);
    batch.write_f32s(&mut b, vec![1.0]).unwrap();
    assert!(b.in_use() && !a.in_use());
    let done = queue.commit(batch);
    drop(b);
    assert!(after(&a, 4).is_none());
    signal.complete(Ok(()));
    done.wait_host().unwrap();
    let mut c = after(&a, 4).unwrap();
    let mut batch = queue.batch();
    batch.write_f32s(&mut c, vec![1.0]).unwrap();
    drop(c);
    assert!(after(&a, 4).is_none());
    drop(batch);
    assert!(after(&a, 4).is_some());
}
