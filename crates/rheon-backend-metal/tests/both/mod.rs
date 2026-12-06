//! Running the same calls on the CPU and on Metal.

#![allow(dead_code, reason = "each test uses some")]

use std::sync::OnceLock;

use rheon_backend_cpu::Backend as Cpu;
use rheon_backend_metal::Backend;
use rheon_core::{
    Backend as BackendTrait, Completion as _, DType, Queue as _, Result, TensorDesc, TensorView,
};

use crate::rows::bytes;

/// A backend that shares compiled kernels with the others.
pub fn metal() -> Backend {
    static SHARED: OnceLock<Backend> = OnceLock::new();
    SHARED.get_or_init(|| Backend::new().unwrap()).clone()
}

/// Made-up values around zero, up to `most`.
pub fn values(count: usize, seed: usize, most: f32) -> Vec<f32> {
    let mixed = (0..count).map(|i| (seed * 13 + i * 37 + i * i * 7 + i / 11) % 197);
    mixed
        .map(|v| (f32::from(u8::try_from(v).unwrap()) - 98.0) / 98.0 * most)
        .collect()
}

/// `values` in a buffer of `dtype` and `shape`.
pub fn upload<B: BackendTrait>(
    backend: &B,
    dtype: DType,
    shape: &[usize],
    values: &[f32],
) -> B::Buffer {
    let bytes = bytes(dtype, values);
    let view = TensorView::new(TensorDesc::new(dtype, shape), &bytes).unwrap();
    backend.upload(&view).unwrap()
}

/// Records a batch, and waits for it.
pub fn run<B: BackendTrait>(
    backend: &B,
    record: impl FnOnce(&mut B::Batch) -> Result<()>,
) -> Result<()> {
    let queue = backend.new_queue()?;
    let mut batch = queue.batch();
    record(&mut batch)?;
    queue.commit(batch).wait_host()
}

/// A backend whose buffers' bytes can be read.
pub trait Read: BackendTrait {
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

/// Records one call into a new buffer of `out`, and gives its bytes.
pub fn output<B: Read>(
    backend: &B,
    out: &TensorDesc,
    record: impl FnOnce(&mut B::Batch, &mut B::Buffer) -> Result<()>,
) -> Result<Vec<u8>> {
    let mut buffer = backend.alloc(out)?;
    run(backend, |batch| record(batch, &mut buffer))?;
    Ok(B::read(&buffer))
}
