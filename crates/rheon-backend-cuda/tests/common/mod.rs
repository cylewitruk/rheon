//! This backend, for the contract's tests and beside the CPU's; and buffers of bytes.
#![allow(dead_code, unused_imports, reason = "each test uses some of it")]

use rheon_backend_cpu::Backend as Cpu;
use rheon_backend_cuda::{Backend, Batch, Buffer};
pub use rheon_testing::device::{byte_desc as desc, upload_bytes as upload};
use rheon_testing::{contract::Device, ops::Pair};

/// This backend, as the contract's tests take it.
pub fn device() -> Device<Backend> {
    Device {
        backend: Backend::new().unwrap(),
        copy: Batch::copy,
        overwrite: Buffer::overwrite,
        word: 4,
    }
}

/// This backend, and the CPU's to check it against.
pub fn pair() -> Pair<Backend, Cpu> {
    Pair {
        device: Backend::new().unwrap(),
        cpu: Cpu::new(),
    }
}
