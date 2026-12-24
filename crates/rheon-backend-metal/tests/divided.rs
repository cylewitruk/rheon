//! Blocks of memory that their user divides.

#![cfg(target_os = "macos")]

use std::assert_matches;

use common::device;
use rheon_backend_metal::Backend;
use rheon_core::{Blocks as _, BufferWriter as _, DeviceBuffer as _, Error, records::COPY_BLOCK};
use rheon_testing::blocks_contract;

mod common;

blocks_contract!(device());

/// A block starts where a copy's records may, whatever its size, and is filled in place.
#[test]
fn a_block_starts_where_a_copy_may() {
    let backend = Backend::new().unwrap();
    for len in [1, 100, COPY_BLOCK, 3 * COPY_BLOCK + 5] {
        let block = backend.block(len).unwrap();
        let writer = Backend::take(&block, 0..len).unwrap().writer();
        let place = |to: &mut [u8]| {
            assert!(to.as_ptr().addr().is_multiple_of(COPY_BLOCK), "{len}");
            Ok(())
        };
        writer.write_with(0, len, place).unwrap();
    }
}

/// A part isn't lent to another device, also one that is all of its block: others may have its bytes once it has gone.
#[test]
fn a_part_is_not_pinned() {
    let backend = Backend::new().unwrap();
    let block = backend.block(1 << 16).unwrap();
    for len in [1 << 16, 64] {
        let part = Backend::take(&block, 0..len).unwrap();
        assert_matches!(part.pin(), Err(Error::Operation(_)));
    }
}

/// A block that has gone is used again as other memory is, and only once its parts have gone too.
#[test]
fn a_blocks_memory_is_kept_once_nothing_uses_it() {
    let backend = Backend::new().unwrap();
    backend.keep_freed(1 << 20);
    let block = backend.block(1 << 16).unwrap();
    let part = Backend::take(&block, 64..128).unwrap();
    drop(block);
    assert_eq!(backend.kept_bytes(), 0);
    drop(part);
    let kept = backend.kept_bytes();
    assert!(kept >= 1 << 16, "{kept}");
    let block = backend.block(1 << 16).unwrap();
    assert_eq!(backend.kept_bytes(), 0);
    drop(block);
    assert_eq!(backend.kept_bytes(), kept);
}
