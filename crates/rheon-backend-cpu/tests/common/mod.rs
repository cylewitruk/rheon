//! Helpers for the layer tests.
#![allow(dead_code, reason = "each test uses a part of it")]

use std::{path::Path, sync::Arc};

use half::bf16;
use rheon_backend_cpu::{Backend, Batch, Buffer, Matrix};
use rheon_core::{
    Backend as _, Completion as _, DType, Dense, DenseMatrix, Queue as _, Result, TensorDesc,
    TensorSource as _, TensorView,
};
use rheon_layers_base::Linear;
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
    Linear::<Dense>::matrix(&Backend::new(), &DenseMatrix::new(view).unwrap()).unwrap()
}

pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

pub fn sigmoid(v: f32) -> f32 {
    1.0 / (1.0 + (-v).exp())
}
