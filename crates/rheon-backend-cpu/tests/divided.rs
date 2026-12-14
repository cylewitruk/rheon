//! Blocks of memory that their user divides.

use rheon_backend_cpu::{Backend, Batch, Buffer};
use rheon_core::{
    Backend as _, Blocks as _, BufferWriter as _, CacheRows, DeviceBuffer as _, Result,
    records::COPY_BLOCK,
};
use rheon_testing::{blocks_contract, contract::Device};

/// Encodes a copy of a buffer to another of its size, as rows of a byte.
fn copy(batch: &mut Batch, from: &Buffer, to: &mut Buffer) -> Result<()> {
    let rows = CacheRows {
        buffer: from,
        start: 0,
        rows: from.byte_len(),
    };
    Backend::new().move_rows(batch, 1, &[rows], to)
}

/// This backend, as the contract's tests take it.
fn device() -> Device<Backend> {
    Device {
        backend: Backend::new(),
        copy,
        overwrite: |buffer, bytes| buffer.writer().write(0, bytes),
    }
}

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
