//! Buffers, and the host and several queues using the same one.

#![cfg(target_os = "macos")]

use std::{assert_matches, sync::Arc};

use common::{device, upload};
use rheon_backend_metal::Backend;
use rheon_core::{
    Backend as _, Completion as _, DType, DeviceBuffer as _, Error, Frozen, Queue as _, TensorDesc,
};
use rheon_testing::{held_memory_contract, memory_contract, overwrite_contract};

mod common;

memory_contract!(device());
held_memory_contract!(device());
overwrite_contract!(device());

/// A pinned buffer's memory stays where it is, and isn't given to another buffer, after the buffer is dropped; one that shares its
/// memory isn't pinned.
#[test]
fn pinned_memory_is_kept_for_itself() {
    let backend = Backend::new().unwrap();
    let desc = TensorDesc::new(DType::F32, [1 << 14]);
    let buffer = backend.alloc(&desc).unwrap();
    let pinned = buffer.pin().unwrap();
    let (base, len) = pinned.bytes();
    assert!(len >= desc.byte_len());
    // Not cut shorter, so nothing is placed behind it.
    assert!(buffer.in_use());
    let buffer = backend.freeze(None, buffer, 64).unwrap_err();
    drop(buffer);
    let others: Vec<_> = (0..4).map(|_| backend.alloc(&desc).unwrap()).collect();
    for other in &others {
        let (at, _) = other.pin().unwrap().bytes();
        assert_ne!(at, base);
    }
    drop(pinned);
}

/// A part of a pinned buffer is a buffer of those bytes: what the GPU writes there is where the pin says, and what is there is what it
/// reads. Parts only cover whole words within the buffer.
#[test]
fn parts_of_a_pinned_buffer_are_its_bytes() {
    let backend = Backend::new().unwrap();
    let queue = backend.new_queue().unwrap();
    let whole = backend.alloc(&TensorDesc::new(DType::F32, [1024])).unwrap();
    let pinned = whole.pin().unwrap();
    let (base, len) = pinned.bytes();
    // SAFETY: nothing else uses the buffer's bytes.
    let mut part = unsafe { pinned.part(64..64 + 16, None) }.unwrap();
    let from = upload(&backend, &(1..=16).collect::<Vec<u8>>());
    let mut batch = queue.batch();
    batch.copy(&from, &mut part).unwrap();
    queue.commit(batch).wait_host().unwrap();
    // SAFETY: the pin keeps `len` bytes at `base`, and nothing writes them now.
    let seen = unsafe { std::slice::from_raw_parts(base.as_ptr().add(64), 16) };
    assert_eq!(seen, &from.to_bytes()[..]);
    assert_eq!(part.to_bytes(), from.to_bytes());
    for range in [0..0, 2..10, len - 4..len + 4] {
        // SAFETY: as above; nothing is made of these.
        assert_matches!(unsafe { pinned.part(range, None) }, Err(Error::Shape(_)));
    }
}

/// Nothing is joined to, or allocated behind, a part of pinned memory that keeps another device's owner, also once the pin itself
/// is gone: the joined buffer wouldn't keep that owner.
#[test]
fn parts_another_device_lent_are_never_joined_or_extended() {
    let backend = Backend::new().unwrap();
    let whole = backend.alloc(&TensorDesc::new(DType::F32, [64])).unwrap();
    let pinned = whole.pin().unwrap();
    // SAFETY: nothing else uses the buffer's bytes.
    let lent = unsafe { pinned.part(0..16, Some(Arc::new(()))) }.unwrap();
    // SAFETY: as above.
    let next = unsafe { pinned.part(16..32, None) }.unwrap();
    drop((pinned, whole));
    let lent = Frozen::new(lent).unwrap();
    assert!(backend.freeze(Some(&lent), next, 16).is_err());
    assert!(
        backend
            .alloc_after(&lent, &TensorDesc::new(DType::F32, [4]))
            .unwrap()
            .is_none()
    );
}
