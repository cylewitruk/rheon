//! Rows of values, and what operations make of them.

#![allow(dead_code, reason = "each test uses some of it")]

pub mod gpu;

use half::bf16;
use rheon_backend_metal::{Backend, Batch, Buffer};
use rheon_core::{
    Backend as _, Completion as _, DType, Queue as _, Result, TensorDesc, TensorView,
};

pub fn desc(dtype: DType, rows: usize, width: usize) -> TensorDesc {
    TensorDesc::new(dtype, [rows, width])
}

pub fn view(dtype: DType, rows: usize, bytes: &[u8]) -> TensorView<'_> {
    let width = bytes.len() / dtype.size_bytes() / rows;
    TensorView::new(desc(dtype, rows, width), bytes).unwrap()
}

pub fn floats(dtype: DType, bytes: &[u8]) -> Vec<f32> {
    view(dtype, 1, bytes).to_f32s().unwrap()
}

/// `rows × cols` values that repeat a table of 256, `size` bytes each.
pub fn pattern(table: &[u8], size: usize, rows: usize, cols: usize) -> Vec<u8> {
    let table: Vec<&[u8]> = table.chunks(size).collect();
    (0..rows)
        .flat_map(|row| (0..cols).map(move |col| (row * 7 + col * 13) % 256))
        .flat_map(|at| table[at].to_vec())
        .collect()
}

/// Runs what `record` records into a buffer of `out`, which starts as `fill` in every byte, and returns its bytes.
pub fn run(
    backend: &Backend,
    out: &TensorDesc,
    fill: u8,
    record: impl FnOnce(&mut Batch, &mut Buffer) -> Result<()>,
) -> Vec<u8> {
    let queue = backend.new_queue().unwrap();
    let filled = vec![fill; out.byte_len()];
    let mut out = backend
        .upload(&TensorView::new(out.clone(), &filled).unwrap())
        .unwrap();
    let mut batch = queue.batch();
    record(&mut batch, &mut out).unwrap();
    queue.commit(batch).wait_host().unwrap();
    out.to_bytes()
}

/// Checks that `got` is `want`, and says where they differ.
#[track_caller]
pub fn same(name: &str, got: &[u8], want: &[u8], dtype: DType) {
    assert_eq!(got.len(), want.len(), "{name}");
    let size = dtype.size_bytes();
    let wrong: Vec<_> = got
        .chunks(size)
        .zip(want.chunks(size))
        .enumerate()
        .filter(|(_, (got, want))| got != want)
        .collect();
    assert!(
        wrong.is_empty(),
        "{name}: {} of {} differ, first {:?}",
        wrong.len(),
        got.len() / size,
        wrong[0]
    );
}

/// Values as bytes of type `dtype`.
pub fn bytes(dtype: DType, values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|&v| match dtype {
            DType::F32 => v.to_le_bytes().to_vec(),
            _ => bf16::from_f32(v).to_le_bytes().to_vec(),
        })
        .collect()
}
