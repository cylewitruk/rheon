//! Buffers, their writers, and the work that uses them.

use std::{assert_matches, sync::Arc, thread, time::Duration};

use rheon_core::{
    Batch as _, BufferWriter as _, Completion as _, DType, DeviceBuffer as _, Error, Queue as _,
    ReadBack, Signal as _, TensorDesc,
};

use super::Device;
use crate::device::{byte_desc as desc, read_bytes, upload_bytes};

const LARGE: usize = 16 << 20;

/// Buffers start zeroed and have the length asked for.
pub fn buffers_start_zeroed_and_have_the_length_asked_for<B: ReadBack>(device: &Device<B>) {
    let backend = &device.backend;
    for len in [0, 1, 5, 4097] {
        let buffer = backend.alloc(&desc(len)).unwrap();
        assert_eq!(buffer.byte_len(), len);
        assert_eq!(read_bytes(backend, &buffer), vec![0; len]);
    }
    for shape in [vec![usize::MAX, 2], vec![usize::MAX / 2]] {
        let too_large = TensorDesc::new(DType::U8, shape);
        assert_matches!(
            backend.alloc(&too_large),
            Err(Error::Mismatch(_) | Error::Operation(_) | Error::Backend(_))
        );
    }
}

/// An overwrite must fill its buffer.
pub fn an_overwrite_must_fill_its_buffer<B: ReadBack>(device: &Device<B>) {
    let backend = &device.backend;
    let mut buffer = upload_bytes(backend, &[1, 2]);
    assert_matches!(
        (device.overwrite)(&mut buffer, &[3]),
        Err(Error::Shape(_) | Error::Mismatch(_))
    );
    assert_matches!(
        (device.overwrite)(&mut buffer, &[3; 3]),
        Err(Error::Shape(_) | Error::Mismatch(_))
    );
    assert_eq!(read_bytes(backend, &buffer), [1, 2]);
    (device.overwrite)(&mut buffer, &[3, 4]).unwrap();
    assert_eq!(read_bytes(backend, &buffer), [3, 4]);
}

/// Writers and queued commands keep a buffer in use.
pub fn writers_and_queued_commands_keep_a_buffer_in_use<B: ReadBack>(device: &Device<B>) {
    let backend = &device.backend;
    let queue = backend.new_queue().unwrap();
    let from = upload_bytes(backend, &[1]);
    let mut to = backend.alloc(&desc(1)).unwrap();
    let writer = to.writer();
    assert!(to.in_use());
    drop(writer);
    assert!(!to.in_use());

    let mut batch = queue.batch();
    (device.copy)(&mut batch, &from, &mut to).unwrap();
    assert!(from.in_use() && to.in_use());
    queue.commit(batch).wait_host().unwrap();
    assert!(!from.in_use() && !to.in_use());

    let mut dropped = queue.batch();
    (device.copy)(&mut dropped, &from, &mut to).unwrap();
    drop(dropped);
    assert!(!from.in_use() && !to.in_use());
}

/// A writer kept past a submission must not change memory under the GPU: every copy sees one value throughout.
pub fn a_kept_writer_never_tears_a_copy<B: ReadBack>(device: &Device<B>) {
    let backend = &device.backend;
    let queue = backend.new_queue().unwrap();
    let mut from = backend.alloc(&desc(LARGE)).unwrap();
    let mut to = backend.alloc(&desc(LARGE)).unwrap();
    let writer = from.writer();
    for value in 1..=12_u8 {
        let mut batch = queue.batch();
        (device.copy)(&mut batch, &from, &mut to).unwrap();
        let done = queue.commit(batch);
        writer.write(0, &vec![value; LARGE]).unwrap();
        done.wait_host().unwrap();
        let copy = read_bytes(backend, &to);
        assert!(copy.iter().all(|&b| b == copy[0]), "torn at value {value}");
        assert!(copy[0] == value - 1 || copy[0] == value);
    }
}

/// A write during a long batch waits until its end: the first and last copies see the same value.
pub fn a_write_waits_for_the_whole_batch<B: ReadBack>(device: &Device<B>) {
    let backend = &device.backend;
    let queue = backend.new_queue().unwrap();
    let mut from = backend.alloc(&desc(LARGE)).unwrap();
    let mut copies: Vec<_> = (0..8)
        .map(|_| backend.alloc(&desc(LARGE)).unwrap())
        .collect();
    let writer = from.writer();
    for value in 1..=12_u8 {
        let mut batch = queue.batch();
        for to in &mut copies {
            (device.copy)(&mut batch, &from, to).unwrap();
        }
        let done = queue.commit(batch);
        thread::sleep(Duration::from_micros(100 * u64::from(value)));
        writer.write(0, &vec![value; LARGE]).unwrap();
        done.wait_host().unwrap();
        let seen = read_bytes(backend, &copies[0])[0];
        assert!(seen == value - 1 || seen == value);
        let want = vec![seen; LARGE];
        assert!(copies.iter().all(|copy| read_bytes(backend, copy) == want));
    }
}

/// A host read while copies are queued sees one of them whole.
pub fn a_host_read_never_sees_half_a_copy<B: ReadBack>(device: &Device<B>) {
    let backend = &device.backend;
    let queue = backend.new_queue().unwrap();
    let sources = [1, 2].map(|value| upload_bytes(backend, &vec![value; LARGE]));
    let mut to = upload_bytes(backend, &vec![1; LARGE]);
    let mut done = Vec::new();
    for from in sources.iter().cycle().take(24) {
        let mut batch = queue.batch();
        (device.copy)(&mut batch, from, &mut to).unwrap();
        done.push(queue.commit(batch));
        let seen = read_bytes(backend, &to);
        assert!(seen.iter().all(|&b| b == seen[0]));
    }
    for done in done {
        done.wait_host().unwrap();
    }
    assert!(read_bytes(backend, &to).iter().all(|&b| b == 2));
}

/// Two queues that read and write the same two buffers in opposite order.
pub fn queues_that_share_buffers_neither_deadlock_nor_overlap<B: ReadBack>(device: &Device<B>) {
    let backend = &device.backend;
    let mut a = upload_bytes(backend, &vec![1; LARGE]);
    let mut b = upload_bytes(backend, &vec![2; LARGE]);
    let (q1, q2) = (backend.new_queue().unwrap(), backend.new_queue().unwrap());
    let mut pending = Vec::new();
    for _ in 0..8 {
        let mut batch = q1.batch();
        (device.copy)(&mut batch, &a, &mut b).unwrap();
        pending.push(q1.commit(batch));
        let mut batch = q2.batch();
        (device.copy)(&mut batch, &b, &mut a).unwrap();
        pending.push(q2.commit(batch));
    }
    for done in pending {
        done.wait_host().unwrap();
    }
    let (a, b) = (read_bytes(backend, &a), read_bytes(backend, &b));
    assert!(a == b);
    assert!(a.iter().all(|&v| v == a[0]));
}

/// Two writers do not tear.
pub fn two_writers_do_not_tear<B: ReadBack>(device: &Device<B>) {
    let backend = &device.backend;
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
            let seen = read_bytes(backend, &buffer);
            assert!(seen.iter().all(|&v| v == seen[0]));
        }
    });
}

/// What a batch keeps is dropped once the batch resolves, not before.
pub fn a_batch_keeps_values_until_it_resolves<B: ReadBack>(device: &Device<B>) {
    let backend = &device.backend;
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
