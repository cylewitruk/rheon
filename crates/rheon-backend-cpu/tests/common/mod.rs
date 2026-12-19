//! The shared helpers, on this backend.
#![allow(dead_code, unused_imports, reason = "each test uses a part of it")]

use rheon_backend_cpu::{Backend, Batch, Buffer, Matrix};
use rheon_core::{
    Backend as _, BufferWriter as _, CacheRows, DType, DeviceBuffer as _, Result, TensorDesc,
};
use rheon_layers::base::LowRankRecord;
use rheon_testing::{contract::Device, device, fixtures, values};
pub use rheon_testing::{
    device::term_usage,
    fixtures::Case,
    values::{
        NAMED_TYPES, TYPES, bf16_steps, bits, close, dot, mixed as values, near, numerical,
        rounded, sigmoid, within,
    },
};

/// Encodes a copy of a buffer to another of its size, as rows of a byte.
fn copy(batch: &mut Batch, from: &Buffer, to: &mut Buffer) -> Result<()> {
    let rows = CacheRows {
        buffer: from,
        start: 0,
        rows: from.byte_len(),
    };
    Backend::new().move_rows(batch, 1, &[rows], to)
}

/// This backend, as the contract's tests take it: its words are bytes, and it overwrites with a writer.
pub fn device() -> Device<Backend> {
    Device {
        backend: Backend::new(),
        copy,
        overwrite: |buffer, bytes| buffer.writer().write(0, bytes),
        word: 1,
    }
}

/// Case `case` of this crate's fixture `file`, in the type named.
pub fn case(file: &str, case: &str, t: (&str, DType)) -> Case {
    fixtures!().case(file, case, t)
}

/// Tensor `name` of this crate's fixture `file`, as `f32`s.
pub fn fixture(file: &str, name: &str) -> Vec<f32> {
    fixtures!(file, name)
}

pub fn round(t: DType, v: f32) -> f32 {
    t.round(v)
}

pub fn buffer(t: DType, values: &[f32]) -> Buffer {
    Buffer::from_bytes(values::bytes(t, values))
}

pub fn read(t: DType, buffer: &Buffer) -> Vec<f32> {
    values::floats(t, &buffer.to_bytes())
}

pub fn empty(desc: &TensorDesc) -> Buffer {
    Backend::new().alloc(desc).unwrap()
}

/// Encodes with `encode`, runs the batch, and returns what `encode` did.
pub fn run<V>(encode: impl FnOnce(&Backend, &mut Batch) -> Result<V>) -> V {
    let backend = Backend::new();
    device::run(&backend, |batch| encode(&backend, batch)).unwrap()
}

pub fn matrix(rows: usize, cols: usize, values: &[f32]) -> Matrix {
    device::matrix(&Backend::new(), DType::F32, [rows, cols], values)
}

/// An `f32` buffer of `len` values.
pub fn f32s(len: usize) -> Buffer {
    device::f32s(&Backend::new(), len)
}

/// A low-rank term of factors `a` (`[rank, inputs]`) and `b` (`[outputs, rank]`).
pub fn low_rank(a: &[f32], b: &[f32], rank: usize, scale: f32) -> LowRankRecord<Backend> {
    device::low_rank(&Backend::new(), a, b, rank, scale)
}
