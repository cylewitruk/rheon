//! Reading matrices made of some of a stored matrix's rows.

mod common;

use std::{assert_matches, collections::HashMap, ops::Range, slice};

use common::{read, run};
use half::bf16;
use rheon_backend_cpu::Backend;
use rheon_core::{
    DType, Dense, Error, HostMatrix as _, QuantFormat, TensorDesc, TensorSource, TensorView,
    WeightArithmetic,
};
use rheon_layers_base::{Linear, Loader};
use rheon_quant_mlx::{Affine, AffineParams};

/// Tensors in memory.
struct Source(HashMap<String, (TensorDesc, Vec<u8>)>);

impl TensorSource for Source {
    fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        let (desc, bytes) = self.0.get(name)?;
        TensorView::new(desc.clone(), bytes).ok()
    }
}

const ROWS: usize = 4;
const COLS: usize = 64;

fn bytes(n: usize, seed: usize) -> Vec<u8> {
    (0..n)
        .map(|i| u8::try_from((i * 31 + seed * 7) % 251).unwrap())
        .collect()
}

fn bf16s(values: impl IntoIterator<Item = f32>) -> Vec<u8> {
    values
        .into_iter()
        .flat_map(|v| bf16::from_f32(v).to_le_bytes())
        .collect()
}

/// Matrix `w`, `[4, 64]`, in f32 and in 4 bits, each row with a scale and bias of its own.
fn source() -> Source {
    let dense: Vec<f32> = (0..ROWS * COLS)
        .map(|i| f32::from(u16::try_from(i).unwrap()) / 7.0 - 9.0)
        .collect();
    let tensors = [
        (
            "dense.weight",
            DType::F32,
            vec![ROWS, COLS],
            dense.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ),
        (
            "affine.weight",
            DType::U32,
            vec![ROWS, COLS / 8],
            bytes(ROWS * COLS / 2, 1),
        ),
        (
            "affine.scales",
            DType::BF16,
            vec![ROWS, 1],
            bf16s([0.5, -0.25, 2.0, 0.125]),
        ),
        (
            "affine.biases",
            DType::BF16,
            vec![ROWS, 1],
            bf16s([1.0, -3.0, 0.75, 6.0]),
        ),
    ];
    Source(
        tensors
            .into_iter()
            .map(|(name, dtype, shape, bytes)| {
                (name.into(), (TensorDesc::new(dtype, shape), bytes))
            })
            .collect(),
    )
}

/// The values of a matrix on the device, by its product with the identity: `[cols, rows]`, transposed back.
fn values<Q: QuantFormat>(matrix: &<Backend as Linear<Q>>::Matrix, rows: usize) -> Vec<f32>
where
    Backend: Linear<Q>,
{
    let identity: Vec<f32> = (0..COLS * COLS)
        .map(|i| f32::from(u8::from(i / COLS == i % COLS)))
        .collect();
    let x = common::buffer(DType::F32, &identity);
    let mut out = common::empty(&TensorDesc::new(DType::F32, [COLS, rows]));
    run(|b, batch| {
        b.matmul(
            batch,
            DType::F32,
            WeightArithmetic::Stored,
            matrix,
            &x,
            &mut out,
        )
    });
    let by_column = read(DType::F32, &out);
    (0..rows)
        .flat_map(|r| by_column.iter().skip(r).step_by(rows).copied())
        .collect()
}

fn gathered<Q: QuantFormat>(format: &Q, name: &str)
where
    Backend: Linear<Q>,
{
    let (backend, source) = (Backend::new(), source());
    let loader = Loader {
        backend: &backend,
        format,
        source: &source,
    };
    let stored = format.matrix(&source, name).unwrap();
    let row = |r: usize| stored.rows(r..r + 1).unwrap().values().unwrap();
    // Interleaved: rows 2 and 3, then 0.
    let matrix = loader.rows(name, [ROWS, COLS], &[2..4, 0..1]).unwrap();
    assert_eq!(
        values::<Q>(&matrix, 3),
        [row(2), row(3), row(0)].concat(),
        "{name}"
    );
    let one = loader
        .rows(name, [ROWS, COLS], slice::from_ref(&(1..2)))
        .unwrap();
    assert_eq!(values::<Q>(&one, 1), row(1), "{name}");
    let past = 3..5;
    for ranges in [
        slice::from_ref(&past),
        &[Range { start: 2, end: 1 }, 0..1],
        &[0..usize::MAX, 0..usize::MAX],
    ] {
        let refused = loader.rows(name, [ROWS, COLS], ranges).err();
        assert_matches!(refused, Some(Error::Shape(_)), "{ranges:?}");
    }
}

#[test]
fn some_rows_of_a_matrix_are_a_matrix() {
    gathered(&Dense, "dense");
    let format = Affine {
        default: Some(AffineParams::new(4, 64).unwrap()),
        overrides: [("dense".to_owned(), None)].into(),
    };
    gathered(&format, "affine");
}

#[test]
fn rows_whose_count_overflows_are_refused() {
    // No bytes, so nothing is allocated before the count is checked.
    let backend = Backend::new();
    let desc = TensorDesc::new(DType::F32, [usize::MAX, 0]);
    let source = Source([("empty.weight".to_owned(), (desc, Vec::new()))].into());
    let loader = Loader {
        backend: &backend,
        format: &Dense,
        source: &source,
    };
    let refused = loader
        .rows("empty", [usize::MAX, 0], &[0..usize::MAX, 0..1])
        .err();
    assert_matches!(refused, Some(Error::Shape(_)));
}
