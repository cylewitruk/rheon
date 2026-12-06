//! Buffers, and the host and several queues using the same one.

#![cfg(target_os = "macos")]

use std::{assert_matches, sync::Arc, thread, time::Duration};

use common::{desc, upload};
use rheon_backend_metal::Backend;
use rheon_core::{
    Backend as _, Batch as _, BufferWriter as _, Completion as _, DType, DeviceBuffer as _, Error,
    Frozen, Queue as _, Signal as _, TensorDesc,
};

mod common;

const LARGE: usize = 16 << 20;

#[test]
fn buffers_start_zeroed_and_have_the_length_asked_for() {
    let backend = Backend::new().unwrap();
    for len in [0, 1, 5, 4097] {
        let buffer = backend.alloc(&desc(len)).unwrap();
        assert_eq!(buffer.byte_len(), len);
        assert_eq!(buffer.to_bytes(), vec![0; len]);
    }
    for shape in [vec![usize::MAX, 2], vec![usize::MAX / 2]] {
        let too_large = TensorDesc::new(DType::U8, shape);
        assert_matches!(
            backend.alloc(&too_large),
            Err(Error::Shape(_) | Error::Backend(_))
        );
    }
}

#[test]
fn an_overwrite_must_fill_its_buffer() {
    let backend = Backend::new().unwrap();
    let mut buffer = upload(&backend, &[1, 2]);
    assert_matches!(buffer.overwrite(&[3]), Err(Error::Shape(_)));
    assert_matches!(buffer.overwrite(&[3; 3]), Err(Error::Shape(_)));
    assert_eq!(buffer.to_bytes(), [1, 2]);
    buffer.overwrite(&[3, 4]).unwrap();
    assert_eq!(buffer.to_bytes(), [3, 4]);
}

#[test]
fn writers_and_queued_commands_keep_a_buffer_in_use() {
    let backend = Backend::new().unwrap();
    let queue = backend.new_queue().unwrap();
    let from = upload(&backend, &[1]);
    let mut to = backend.alloc(&desc(1)).unwrap();
    let writer = to.writer();
    assert!(to.in_use());
    drop(writer);
    assert!(!to.in_use());

    let mut batch = queue.batch();
    batch.copy(&from, &mut to).unwrap();
    assert!(from.in_use() && to.in_use());
    queue.commit(batch).wait_host().unwrap();
    assert!(!from.in_use() && !to.in_use());

    let mut dropped = queue.batch();
    dropped.copy(&from, &mut to).unwrap();
    drop(dropped);
    assert!(!from.in_use() && !to.in_use());
}

/// A writer kept past a submission must not change memory under the GPU: every copy sees one value throughout.
#[test]
fn a_kept_writer_never_tears_a_copy() {
    let backend = Backend::new().unwrap();
    let queue = backend.new_queue().unwrap();
    let mut from = backend.alloc(&desc(LARGE)).unwrap();
    let mut to = backend.alloc(&desc(LARGE)).unwrap();
    let writer = from.writer();
    for value in 1..=12_u8 {
        let mut batch = queue.batch();
        batch.copy(&from, &mut to).unwrap();
        let done = queue.commit(batch);
        writer.write(0, &vec![value; LARGE]).unwrap();
        done.wait_host().unwrap();
        let copy = to.to_bytes();
        assert!(copy.iter().all(|&b| b == copy[0]), "torn at value {value}");
        assert!(copy[0] == value - 1 || copy[0] == value);
    }
}

/// A write during a long batch waits until its end: the first and last copies see the same value.
#[test]
fn a_write_waits_for_the_whole_batch() {
    let backend = Backend::new().unwrap();
    let queue = backend.new_queue().unwrap();
    let mut from = backend.alloc(&desc(LARGE)).unwrap();
    let mut copies: Vec<_> = (0..8)
        .map(|_| backend.alloc(&desc(LARGE)).unwrap())
        .collect();
    let writer = from.writer();
    for value in 1..=12_u8 {
        let mut batch = queue.batch();
        for to in &mut copies {
            batch.copy(&from, to).unwrap();
        }
        let done = queue.commit(batch);
        thread::sleep(Duration::from_micros(100 * u64::from(value)));
        writer.write(0, &vec![value; LARGE]).unwrap();
        done.wait_host().unwrap();
        let seen = copies[0].to_bytes()[0];
        assert!(seen == value - 1 || seen == value);
        let want = vec![seen; LARGE];
        assert!(copies.iter().all(|copy| copy.to_bytes() == want));
    }
}

/// A host read while copies are queued sees one of them whole.
#[test]
fn a_host_read_never_sees_half_a_copy() {
    let backend = Backend::new().unwrap();
    let queue = backend.new_queue().unwrap();
    let sources = [1, 2].map(|value| upload(&backend, &vec![value; LARGE]));
    let mut to = upload(&backend, &vec![1; LARGE]);
    let mut done = Vec::new();
    for from in sources.iter().cycle().take(24) {
        let mut batch = queue.batch();
        batch.copy(from, &mut to).unwrap();
        done.push(queue.commit(batch));
        let seen = to.to_bytes();
        assert!(seen.iter().all(|&b| b == seen[0]));
    }
    for done in done {
        done.wait_host().unwrap();
    }
    assert!(to.to_bytes().iter().all(|&b| b == 2));
}

/// Two queues that read and write the same two buffers in opposite order.
#[test]
fn queues_that_share_buffers_neither_deadlock_nor_overlap() {
    let backend = Backend::new().unwrap();
    let mut a = upload(&backend, &vec![1; LARGE]);
    let mut b = upload(&backend, &vec![2; LARGE]);
    let (q1, q2) = (backend.new_queue().unwrap(), backend.new_queue().unwrap());
    let mut pending = Vec::new();
    for _ in 0..8 {
        let mut batch = q1.batch();
        batch.copy(&a, &mut b).unwrap();
        pending.push(q1.commit(batch));
        let mut batch = q2.batch();
        batch.copy(&b, &mut a).unwrap();
        pending.push(q2.commit(batch));
    }
    for done in pending {
        done.wait_host().unwrap();
    }
    let (a, b) = (a.to_bytes(), b.to_bytes());
    assert!(a == b);
    assert!(a.iter().all(|&v| v == a[0]));
}

#[test]
fn two_writers_do_not_tear() {
    let backend = Backend::new().unwrap();
    let mut buffer = backend.alloc(&desc(LARGE)).unwrap();
    let writers = [buffer.writer(), buffer.writer()];
    thread::scope(|scope| {
        for (value, writer) in [1_u8, 2].into_iter().zip(writers) {
            scope.spawn(move || {
                for _ in 0..8 {
                    writer.write(0, &vec![value; LARGE]).unwrap();
                }
            });
        }
        for _ in 0..8 {
            let seen = buffer.to_bytes();
            assert!(seen.iter().all(|&v| v == seen[0]));
        }
    });
}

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

/// What a batch keeps is dropped once the batch resolves, not before.
#[test]
fn a_batch_keeps_values_until_it_resolves() {
    let backend = Backend::new().unwrap();
    let queue = backend.new_queue().unwrap();
    let (signal, later) = backend.host_completion().unwrap();
    let kept = Arc::new(());
    let mut batch = queue.batch();
    batch.wait(&later);
    batch.keep(Arc::clone(&kept));
    let done = queue.commit(batch);
    thread::sleep(Duration::from_millis(20));
    assert_eq!(Arc::strong_count(&kept), 2);
    signal.complete(Ok(()));
    done.wait_host().unwrap();
    assert_eq!(Arc::strong_count(&kept), 1);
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
