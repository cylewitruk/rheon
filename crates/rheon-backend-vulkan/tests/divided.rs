//! Blocks of mapped memory that their user divides. Those of the shared tests that need no copy on the device, and no buffer frozen in
//! part, which this backend hasn't.

#![cfg(target_os = "linux")]

use rheon_backend_vulkan::Backend;
use rheon_core::{
    Backend as _, Blocks as _, BufferWriter as _, DType, DeviceBuffer as _, Error, TensorDesc,
    backend::BufferError, records::COPY_BLOCK,
};
use rheon_testing::{contract::Device, tests_on};

fn device() -> Device<Backend> {
    Device {
        backend: Backend::new().unwrap(),
        copy: |_, _, _| Err(Error::capability(BufferError::MoveRows)),
        overwrite: rheon_backend_vulkan::Buffer::overwrite,
        word: 1,
    }
}

tests_on! {
    [#[ignore = "needs a Vulkan device"]] device(), [rheon_testing::contract::blocks]:
    parts_hold_their_own_bytes,
    a_part_that_cannot_be_is_told_from_one_in_use,
    pieces_of_a_part_written_at_once_all_stay,
    bytes_go_to_one_of_many,
    parts_outlive_their_block,
}

/// A block starts where a copy's records may, whatever its size, holds zeros, and is filled in place, beside the pool's own buffers.
#[test]
#[ignore = "needs a Vulkan device"]
fn a_block_starts_where_a_copy_may() {
    let backend = Backend::new().unwrap();
    for len in [1, 100, COPY_BLOCK, 3 * COPY_BLOCK + 5] {
        let block = backend.block(len).unwrap();
        let mut part = Backend::take(&block, 0..len).unwrap();
        assert!(part.to_bytes().unwrap().iter().all(|&byte| byte == 0));

        let other = backend.alloc(&TensorDesc::new(DType::U8, [len])).unwrap();
        let place = |to: &mut [u8]| {
            assert!(to.as_ptr().addr().is_multiple_of(COPY_BLOCK), "{len}");
            to.fill(7);
            Ok(())
        };
        part.writer().write_with(0, len, place).unwrap();
        assert!(other.to_bytes().unwrap().iter().all(|&byte| byte == 0));
        assert!(part.to_bytes().unwrap().iter().all(|&byte| byte == 7));
    }
}

/// Small pooled buffers occupy separate cache lines even after a slot is reused.
#[test]
#[ignore = "needs a Vulkan device"]
fn small_pooled_slots_have_separate_cache_lines() {
    let backend = Backend::new().unwrap();
    let mut buffers = Vec::new();
    for len in [1, 16, 32, 48, 63, 65, 100] {
        let mut buffer = backend.alloc(&TensorDesc::new(DType::U8, [len])).unwrap();
        buffer
            .writer()
            .write_with(0, len, |bytes| {
                assert!(bytes.as_ptr().addr().is_multiple_of(64), "{len}");
                Ok(())
            })
            .unwrap();
        buffers.push(buffer);
    }

    drop(buffers);
    let mut reused = backend.alloc(&TensorDesc::new(DType::U8, [1])).unwrap();
    reused
        .writer()
        .write_with(0, 1, |bytes| {
            assert!(bytes.as_ptr().addr().is_multiple_of(64));
            Ok(())
        })
        .unwrap();
}

/// The largest block there can be is one that the device's limits allow.
#[test]
#[ignore = "needs a Vulkan device"]
fn a_larger_block_than_the_largest_is_refused() {
    let backend = Backend::new().unwrap();
    let largest = backend.largest_block();
    assert!(largest >= COPY_BLOCK && (largest + COPY_BLOCK).is_multiple_of(COPY_BLOCK));
    assert!(backend.block(largest + (4 << 20)).is_err());
}
