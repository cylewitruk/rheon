//! Made-up weights and buffers of any backend, for layers run on the CPU and the device alike.

#![allow(dead_code, reason = "each test uses some of these")]

use rheon_core::{Backend, DType, Dense, DenseMatrix, ReadBack, TensorDesc, TensorView};
use rheon_layers_base::Linear;

use crate::values::{bytes, floats};

/// `count` values in `[-98, 98] / scale`, from `seed`.
pub fn values(count: usize, seed: usize, scale: f32) -> Vec<f32> {
    let values = (0..count).map(|i| u8::try_from((i * seed + count) % 197).unwrap());
    values.map(|v| (f32::from(v) - 98.0) / scale).collect()
}

/// A buffer of `values` as `dtype`.
pub fn upload<B: Backend>(backend: &B, dtype: DType, values: &[f32]) -> B::Buffer {
    let bytes = bytes(dtype, values);
    let view = TensorView::new(TensorDesc::new(dtype, [values.len()]), &bytes).unwrap();
    backend.upload(&view).unwrap()
}

/// A buffer of `bytes`.
pub fn upload_bytes<B: Backend>(backend: &B, bytes: &[u8]) -> B::Buffer {
    let view = TensorView::new(TensorDesc::new(DType::U8, [bytes.len()]), bytes).unwrap();
    backend.upload(&view).unwrap()
}

/// `len` bytes that no operation writes, so that unwritten ones show.
pub fn noise<B: Backend>(backend: &B, len: usize) -> B::Buffer {
    upload_bytes(backend, &vec![0xee; len])
}

/// A `[rows, cols]` matrix of made-up values.
pub fn matrix<B: Linear<Dense>>(
    backend: &B,
    dtype: DType,
    [rows, cols]: [usize; 2],
    seed: usize,
) -> B::Matrix {
    matrix_of(
        backend,
        dtype,
        [rows, cols],
        &values(rows * cols, seed, 150.0),
    )
}

/// A `[rows, cols]` matrix of `values`.
pub fn matrix_of<B: Linear<Dense>>(
    backend: &B,
    dtype: DType,
    [rows, cols]: [usize; 2],
    values: &[f32],
) -> B::Matrix {
    let bytes = bytes(dtype, values);
    let view = TensorView::new(TensorDesc::new(dtype, [rows, cols]), &bytes).unwrap();
    backend
        .matrix(&DenseMatrix::new(view).unwrap().into())
        .unwrap()
}

/// An `f32` buffer of `len` made-up values.
pub fn weights<B: Backend>(backend: &B, len: usize, seed: usize) -> B::Buffer {
    upload(backend, DType::F32, &values(len, seed, 120.0))
}

/// `buffer`'s bytes, once its work has completed.
pub fn read<B: ReadBack>(backend: &B, buffer: &B::Buffer) -> Vec<u8> {
    backend.read_back(buffer).unwrap()
}

/// Whether `got` is within a 32nd of `want`'s largest value of it, value by value: what a layer of several functions of the
/// device's own keeps.
#[track_caller]
pub fn close(what: &str, dtype: DType, got: &[u8], want: &[u8]) {
    let (got, want) = (floats(dtype, got), floats(dtype, want));
    assert_eq!(got.len(), want.len(), "{what}");
    let largest = want.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        assert!(
            (g - w).abs() <= largest / 32.0,
            "{what}: value {i}: {g} instead of {w}"
        );
    }
}
