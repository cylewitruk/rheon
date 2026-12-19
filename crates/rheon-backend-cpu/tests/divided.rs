//! Blocks of memory that their user divides.

use common::device;
use rheon_backend_cpu::Backend;
use rheon_core::{Blocks as _, BufferWriter as _, DeviceBuffer as _, records::COPY_BLOCK};
use rheon_testing::blocks_contract;

mod common;

blocks_contract!(device());

/// A block starts where a copy's records may, whatever its size, and is filled in place.
#[test]
fn a_block_starts_where_a_copy_may() {
    for len in [1, 100, COPY_BLOCK, 3 * COPY_BLOCK + 5] {
        let block = Backend::new().block(len).unwrap();
        let writer = Backend::take(&block, 0..len).unwrap().writer();
        let place = |to: &mut [u8]| {
            assert!(to.as_ptr().addr().is_multiple_of(COPY_BLOCK), "{len}");
            Ok(())
        };
        writer.write_with(0, len, place).unwrap();
    }
}
