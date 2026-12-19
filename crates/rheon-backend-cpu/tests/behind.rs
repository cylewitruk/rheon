//! Buffers behind each other in one memory.

use common::device;
use rheon_backend_cpu::{Backend, Buffer};
use rheon_core::{
    Backend as _, Batch as _, BufferWriter as _, Completion as _, DeviceBuffer as _, Queue as _,
    Signal as _,
};
use rheon_testing::{
    behind_contract,
    contract::behind::{after, write},
    device::byte_desc,
};

mod common;

behind_contract!(device());

/// The first buffer, of 4 bytes, of a memory of 12.
fn twelve() -> Buffer {
    Backend::new().alloc_with_room(&byte_desc(4), 8).unwrap()
}

/// Buffers of any length are cut from their memory's end on, and only write their own bytes; a full memory has room for nothing more
/// than a byte, and for nothing at all.
#[test]
fn buffers_of_any_length_are_put_behind_the_last_one() {
    let backend = device().backend;
    let mut a = twelve();
    let mut b = after(&backend, &a, 3).unwrap();
    let mut c = after(&backend, &b, 5).unwrap();
    assert!(after(&backend, &c, 1).is_none());
    assert!(after(&backend, &c, 0).is_some());
    for (at, buffer) in [&mut a, &mut b, &mut c].into_iter().enumerate() {
        write(buffer, u8::try_from(at + 1).unwrap());
    }
    assert!(a.writer().write(3, &[9, 9]).is_err());
    assert_eq!(a.to_bytes(), [1; 4]);
    assert_eq!(b.to_bytes(), [2; 3]);
    assert_eq!(c.to_bytes(), [3; 5]);
}

/// A queued write keeps the bytes it uses, though its buffer is gone; a cancelled one gives them back.
#[test]
fn queued_writes_keep_their_bytes() {
    let backend = device().backend;
    let a = twelve();
    let queue = backend.new_queue().unwrap();
    let (signal, gate) = backend.host_completion().unwrap();
    let mut b = after(&backend, &a, 4).unwrap();
    let mut batch = queue.batch();
    batch.wait(&gate);
    batch.write_f32s(&mut b, vec![1.0]).unwrap();
    assert!(b.in_use() && !a.in_use());
    let done = queue.commit(batch);
    drop(b);
    assert!(after(&backend, &a, 4).is_none());
    signal.complete(Ok(()));
    done.wait_host().unwrap();

    let mut c = after(&backend, &a, 4).unwrap();
    let mut batch = queue.batch();
    batch.write_f32s(&mut c, vec![1.0]).unwrap();
    drop(c);
    assert!(after(&backend, &a, 4).is_none());
    drop(batch);
    assert!(after(&backend, &a, 4).is_some());
}
