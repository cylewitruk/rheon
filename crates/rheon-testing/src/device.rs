//! Buffers, matrices and batches of any backend.

use rheon_core::{
    Backend, Completion as _, DType, Dense, DenseMatrix, Queue as _, ReadBack, Result, TensorDesc,
    TensorView, WeightArithmetic,
};
use rheon_layers::base::{AddAt, Linear, LowRankRecord, TermUse};

use crate::values;

/// A buffer of `values` as `dtype`.
pub fn upload<B: Backend>(backend: &B, dtype: DType, values: &[f32]) -> B::Buffer {
    shaped(backend, dtype, &[values.len()], values)
}

/// A buffer of `values` as `dtype`, of `shape`.
pub fn shaped<B: Backend>(backend: &B, dtype: DType, shape: &[usize], values: &[f32]) -> B::Buffer {
    let bytes = values::bytes(dtype, values);
    let view = TensorView::new(TensorDesc::new(dtype, shape), &bytes).unwrap();
    backend.upload(&view).unwrap()
}

/// The descriptor of `len` bytes.
pub fn byte_desc(len: usize) -> TensorDesc {
    TensorDesc::new(DType::U8, [len])
}

/// A buffer of `bytes`.
pub fn upload_bytes<B: Backend>(backend: &B, bytes: &[u8]) -> B::Buffer {
    let view = TensorView::new(byte_desc(bytes.len()), bytes).unwrap();
    backend.upload(&view).unwrap()
}

/// A zeroed `f32` buffer of `len` values.
pub fn f32s<B: Backend>(backend: &B, len: usize) -> B::Buffer {
    backend.alloc(&TensorDesc::new(DType::F32, [len])).unwrap()
}

/// `buffer`'s bytes, once its work has completed.
pub fn read_bytes<B: ReadBack>(backend: &B, buffer: &B::Buffer) -> Vec<u8> {
    backend.read_back(buffer).unwrap()
}

/// `buffer`'s values of `dtype`, once its work has completed.
pub fn read<B: ReadBack>(backend: &B, dtype: DType, buffer: &B::Buffer) -> Vec<f32> {
    values::floats(dtype, &read_bytes(backend, buffer))
}

/// Records a batch, and waits for it.
pub fn run<B: Backend, V>(
    backend: &B,
    record: impl FnOnce(&mut B::Batch) -> Result<V>,
) -> Result<V> {
    let queue = backend.new_queue()?;
    let mut batch = queue.batch();
    let out = record(&mut batch)?;
    queue.commit(batch).wait_host()?;
    Ok(out)
}

/// Records one call into a new buffer of `out`, and gives its bytes.
pub fn output<B: ReadBack>(
    backend: &B,
    out: &TensorDesc,
    record: impl FnOnce(&mut B::Batch, &mut B::Buffer) -> Result<()>,
) -> Result<Vec<u8>> {
    let mut buffer = backend.alloc(out)?;
    run(backend, |batch| record(batch, &mut buffer))?;
    backend.read_back(&buffer)
}

/// A `[rows, cols]` matrix of `values` as `dtype`.
pub fn matrix<B: Linear<Dense>>(
    backend: &B,
    dtype: DType,
    [rows, cols]: [usize; 2],
    values: &[f32],
) -> B::Matrix {
    let bytes = values::bytes(dtype, values);
    let view = TensorView::new(TensorDesc::new(dtype, [rows, cols]), &bytes).unwrap();
    backend
        .matrix(&DenseMatrix::new(view).unwrap().into())
        .unwrap()
}

/// A low-rank term of factors `a` (`[rank, inputs]`) and `b` (`[outputs, rank]`).
pub fn low_rank<B: Backend>(
    backend: &B,
    a: &[f32],
    b: &[f32],
    rank: usize,
    scale: f32,
) -> LowRankRecord<B> {
    LowRankRecord {
        a: upload(backend, DType::F32, a),
        b: upload(backend, DType::F32, b),
        rank,
        scale,
    }
}

/// How a product `[outputs, inputs]` of stored weights, on rows of type `t`, takes a term added `at`.
pub const fn term_usage(t: DType, at: AddAt, [outputs, inputs]: [usize; 2]) -> TermUse {
    TermUse {
        dtype: t,
        arithmetic: WeightArithmetic::Stored,
        at,
        inputs,
        outputs,
    }
}

/// `len` bytes that no operation writes, so that unwritten ones show.
pub fn noise<B: Backend>(backend: &B, len: usize) -> B::Buffer {
    upload_bytes(backend, &vec![0xee; len])
}

/// An `f32` buffer of `len` made-up values, from `seed`.
pub fn weights<B: Backend>(backend: &B, len: usize, seed: usize) -> B::Buffer {
    upload(backend, DType::F32, &values::scaled(len, seed, 120.0))
}

/// A `[rows, cols]` matrix of made-up values as `dtype`, from `seed`.
pub fn seeded_matrix<B: Linear<Dense>>(
    backend: &B,
    dtype: DType,
    [rows, cols]: [usize; 2],
    seed: usize,
) -> B::Matrix {
    let values = values::scaled(rows * cols, seed, 150.0);
    matrix(backend, dtype, [rows, cols], &values)
}

/// Runs what `record` records into a buffer of `out`, which starts as `fill` in every byte, and returns its bytes.
pub fn output_over<B: ReadBack>(
    backend: &B,
    out: &TensorDesc,
    fill: u8,
    record: impl FnOnce(&mut B::Batch, &mut B::Buffer) -> Result<()>,
) -> Vec<u8> {
    let filled = vec![fill; out.byte_len()];
    let mut out = backend
        .upload(&TensorView::new(out.clone(), &filled).unwrap())
        .unwrap();
    run(backend, |batch| record(batch, &mut out)).unwrap();
    backend.read_back(&out).unwrap()
}
