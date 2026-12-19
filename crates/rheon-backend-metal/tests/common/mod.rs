//! This backend, for the contract's tests; and buffers of bytes.
#![allow(dead_code, unused_imports, reason = "each test uses some of it")]

use rheon_backend_metal::{Backend, Batch, Buffer};
use rheon_testing::contract::Device;
pub use rheon_testing::device::{byte_desc as desc, upload_bytes as upload};

/// This backend, as the contract's tests take it.
pub fn device() -> Device<Backend> {
    Device {
        backend: Backend::new().unwrap(),
        copy: Batch::copy,
        overwrite: Buffer::overwrite,
        word: 4,
    }
}
