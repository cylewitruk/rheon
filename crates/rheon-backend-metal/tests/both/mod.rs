//! This backend beside the CPU's.

#![allow(dead_code, reason = "each test uses some")]

use std::sync::OnceLock;

use rheon_backend_cpu::Backend as Cpu;
use rheon_backend_metal::Backend;
use rheon_core::ReadBack;
use rheon_testing::ops::Pair;

/// A backend that shares compiled kernels with the others.
pub fn metal() -> Backend {
    static SHARED: OnceLock<Backend> = OnceLock::new();
    SHARED.get_or_init(|| Backend::new().unwrap()).clone()
}

/// This backend, and the CPU's to check it against.
pub fn pair() -> Pair<Backend, Cpu> {
    Pair {
        device: metal(),
        cpu: Cpu::new(),
    }
}

/// A backend whose buffers' bytes can be read, without the backend at hand.
pub trait Read: ReadBack {
    fn read(buffer: &Self::Buffer) -> Vec<u8>;
}

impl Read for Backend {
    fn read(buffer: &Self::Buffer) -> Vec<u8> {
        buffer.to_bytes()
    }
}

impl Read for Cpu {
    fn read(buffer: &Self::Buffer) -> Vec<u8> {
        buffer.to_bytes()
    }
}
