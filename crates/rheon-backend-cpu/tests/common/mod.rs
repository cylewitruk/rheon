//! Helpers for the layer tests.
#![allow(dead_code, reason = "each test uses a part of it")]

use std::{path::Path, sync::Arc};

use half::bf16;
use rheon_backend_cpu::{Backend, Batch, Buffer, Matrix};
use rheon_core::{
    Backend as _, Completion as _, DType, Dense, DenseMatrix, Queue as _, Result, TensorDesc,
    TensorSource as _, TensorView, WeightArithmetic,
};
use rheon_layers_base::{AddAt, Linear, LowRankRecord, TermUse};
use rheon_weights_safetensors::Safetensors;

pub const TYPES: [DType; 2] = [DType::F32, DType::BF16];

/// With the names that fixtures have for them.
pub const NAMED_TYPES: [(&str, DType); 2] = [("float32", DType::F32), ("bfloat16", DType::BF16)];

/// A case of a fixture, in one type.
pub struct Case {
    pub file: Arc<Safetensors<Vec<u8>>>,
    pub key: String,
    pub dtype: DType,
}

impl Case {
    pub fn new(file: &str, case: &str, (name, dtype): (&str, DType)) -> Self {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"));
        let path = path.join(format!("tests/fixtures/{file}.safetensors"));
        Self {
            file: Arc::new(Safetensors::read(&path).unwrap()),
            key: format!("{case}.{name}"),
            dtype,
        }
    }

    pub fn tensor(&self, name: &str) -> TensorView<'_> {
        self.file.require(&format!("{}.{name}", self.key)).unwrap()
    }

    pub fn floats(&self, name: &str) -> Vec<f32> {
        self.tensor(name).to_f32s().unwrap()
    }

    pub fn ints(&self, name: &str) -> Vec<u32> {
        let tensor = self.tensor(name);
        let words = tensor.bytes().as_chunks().0.iter();
        words.map(|&w| u32::from_le_bytes(w)).collect()
    }

    pub fn buffer(&self, name: &str) -> Buffer {
        Buffer::from_bytes(self.tensor(name).bytes().to_vec())
    }
}

pub fn round(t: DType, v: f32) -> f32 {
    match t {
        DType::BF16 => bf16::from_f32(v).to_f32(),
        _ => v,
    }
}

/// Values without a pattern, that `t` can hold.
pub fn values(t: DType, n: usize, seed: u16) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let v = (i * 37 + usize::from(seed) * 101 + i * i * 7) % 97;
            round(t, f32::from(u16::try_from(v).unwrap()) / 29.0 - 1.6)
        })
        .collect()
}

pub fn buffer(t: DType, values: &[f32]) -> Buffer {
    Buffer::from_bytes(match t {
        DType::BF16 => values
            .iter()
            .flat_map(|&v| bf16::from_f32(v).to_le_bytes())
            .collect(),
        _ => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
    })
}

pub fn read(t: DType, buffer: &Buffer) -> Vec<f32> {
    let bytes = buffer.to_bytes();
    match t {
        DType::BF16 => bytes
            .as_chunks()
            .0
            .iter()
            .map(|&b| bf16::from_le_bytes(b).to_f32())
            .collect(),
        _ => bytes
            .as_chunks()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect(),
    }
}

pub fn empty(desc: &TensorDesc) -> Buffer {
    Backend::new().alloc(desc).unwrap()
}

/// Encodes with `encode`, runs the batch, and returns what `encode` did.
pub fn run<V>(encode: impl FnOnce(&Backend, &mut Batch) -> Result<V>) -> V {
    let backend = Backend::new();
    let queue = backend.new_queue().unwrap();
    let mut batch = queue.batch();
    let out = encode(&backend, &mut batch).unwrap();
    queue.commit(batch).wait_host().unwrap();
    out
}

pub fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

pub fn close(got: &[f32], want: &[f32], tolerance: f32) {
    assert_eq!(got.len(), want.len());
    for (g, w) in got.iter().zip(want) {
        assert!(
            (g - w).abs() <= tolerance * w.abs().max(1.0),
            "{got:?} instead of {want:?}"
        );
    }
}

pub fn matrix(rows: usize, cols: usize, values: &[f32]) -> Matrix {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let view = TensorView::new(TensorDesc::new(DType::F32, [rows, cols]), &bytes).unwrap();
    Linear::<Dense>::matrix(&Backend::new(), &DenseMatrix::new(view).unwrap().into()).unwrap()
}

pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

pub fn sigmoid(v: f32) -> f32 {
    1.0 / (1.0 + (-v).exp())
}

/// Tensor `name` of fixture `file`, in `tests/fixtures`, as `f32`s.
pub fn fixture(file: &str, name: &str) -> Vec<f32> {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("tests/fixtures/{file}.safetensors"));
    let file = Safetensors::read(&path).unwrap();
    file.require(name).unwrap().to_f32s().unwrap()
}

/// The distance between `a` and `b` in steps of `bf16` at the larger's size.
pub fn bf16_steps(a: f32, b: f32) -> f32 {
    let size = a.abs().max(b.abs()).max(f32::MIN_POSITIVE);
    let step = bf16::from_f32(size).to_f32() * 2_f32.powi(-7);
    (a - b).abs() / step
}

/// Whether `got` is within `tolerance` of `want`, relative to the larger of its size and one; or `want` itself, if it isn't finite.
pub fn within(got: f32, want: f32, tolerance: f32) -> bool {
    if !want.is_finite() {
        return got.to_bits() == want.to_bits() || (want.is_nan() && got.is_nan());
    }
    got.is_finite() && (got - want).abs() <= tolerance * want.abs().max(1.0)
}

/// Each value within `tolerance` of `want`'s.
pub fn near(got: &[f32], want: &[f32], tolerance: f32, case: &str) {
    assert_eq!(got.len(), want.len(), "{case}");
    for (n, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert!(
            within(g, w, tolerance),
            "{case}: value {n} is {g} instead of {w}"
        );
    }
}

/// `Σ dy · f(x)` in `f64`, and its derivative along each value of `x` by central differences of step `h`.
pub fn numerical(f: &dyn Fn(&[f32]) -> Vec<f32>, x: &[f32], dy: &[f32], h: f32) -> Vec<f32> {
    let loss = |x: &[f32]| -> f64 {
        f(x).iter()
            .zip(dy)
            .map(|(y, d)| f64::from(*y) * f64::from(*d))
            .sum()
    };
    (0..x.len())
        .map(|i| {
            let moved = |by: f32| {
                let mut x = x.to_vec();
                x[i] += by;
                loss(&x)
            };
            #[expect(clippy::cast_possible_truncation, reason = "a gradient in f32")]
            let slope = ((moved(h) - moved(-h)) / f64::from(2.0 * h)) as f32;
            slope
        })
        .collect()
}

/// An `f32` buffer of `len` values.
pub fn f32s(len: usize) -> Buffer {
    empty(&TensorDesc::new(DType::F32, [len]))
}

/// `values`, rounded to `t`, so that a matrix holds what a model of that type would.
pub fn rounded(t: DType, values: &[f32]) -> Vec<f32> {
    values.iter().map(|&v| round(t, v)).collect()
}

/// A low-rank term of factors `a` (`[rank, inputs]`) and `b` (`[outputs, rank]`).
pub fn low_rank(a: &[f32], b: &[f32], rank: usize, scale: f32) -> LowRankRecord<Backend> {
    LowRankRecord {
        a: buffer(DType::F32, a),
        b: buffer(DType::F32, b),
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
