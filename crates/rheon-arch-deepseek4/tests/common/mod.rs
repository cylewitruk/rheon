//! What the tests of the made-up DeepSeek-V4.1 share: its fixtures, sizes and format.

#![allow(dead_code, reason = "each test uses some")]

pub mod compare;
#[cfg(unix)]
pub mod disk;
pub mod layers;
pub mod whole;

use std::path::{Path, PathBuf};

use half::bf16;
use rheon_backend_cpu::Buffer;
use rheon_core::{BlockEncoding, DType, Minifloat, ScaleRule, TensorSource as _};
use rheon_layers::attn::{Frequencies, Scaling};
use rheon_quant_fp::{BlockFloat, INPUT_FLOOR};
use rheon_weights_safetensors::Safetensors;

/// Width of a row of the streams' sum.
pub const HIDDEN: usize = 64;
/// Width of the key-value head.
pub const HEAD: usize = 64;
/// Width of an index key.
pub const KEY: usize = 32;
/// The turning channels of a head.
pub const ROPE: usize = 16;
/// Rows of the window.
pub const WINDOW: usize = 4;
/// Activation type.
pub const T: DType = DType::BF16;
/// The compression ratio of each layer.
pub const RATIOS: [usize; 10] = [0, 0, 2, 2, 2, 2, 1, 1, 1, 1];

/// The directory of the fixtures, from this crate's tests or another's that include these.
pub fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../rheon-arch-deepseek4/tests/fixtures")
}

/// Fixture `name`.
pub fn fixture(name: &str) -> Safetensors<Vec<u8>> {
    Safetensors::read(&fixtures().join(name)).unwrap()
}

/// The checkpoint's format: FP8 with blocks of 32, inputs rounded.
pub fn format() -> BlockFloat {
    let inputs = BlockEncoding::new(
        Minifloat::E4M3,
        32,
        Minifloat::E8M0,
        INPUT_FLOOR,
        ScaleRule::PowerUp,
    )
    .unwrap();
    BlockFloat {
        block: [32, 32],
        inputs: Some(inputs),
        experts: None,
    }
}

/// `bytes`, little-endian `bf16`, as `f32`.
pub fn bf16s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&b| bf16::from_le_bytes(b).to_f32())
        .collect()
}

/// `values` as a buffer of `bf16`.
pub fn bf16_buffer(values: &[f32]) -> Buffer {
    Buffer::from_bytes(
        values
            .iter()
            .flat_map(|&v| bf16::from_f32(v).to_le_bytes())
            .collect(),
    )
}

/// Rows `start..start + rows` of `buffer`, `width` values of `bf16` each.
pub fn rows_of(buffer: &Buffer, start: usize, rows: usize, width: usize) -> Vec<f32> {
    bf16s(&buffer.to_bytes()[start * width * 2..(start + rows) * width * 2])
}

/// The values of integer tensor `name`, `i32`.
pub fn ints(f: &Safetensors<Vec<u8>>, name: &str) -> Vec<i32> {
    (f.require_any(name)
        .unwrap()
        .bytes()
        .as_chunks::<4>()
        .0
        .iter())
    .map(|&b| i32::from_le_bytes(b))
    .collect()
}

/// The frequencies of a layer of compression `ratio`: `YaRN` at the compressed layers' theta, plain at the window's.
pub fn frequencies(ratio: usize) -> Buffer {
    let table = if ratio > 0 {
        Frequencies {
            dim: ROPE,
            theta: 160_000.0,
            scaling: Scaling::Yarn {
                factor: 4.0,
                original: 16,
                beta_fast: 32.0,
                beta_slow: 1.0,
            },
        }
    } else {
        Frequencies {
            dim: ROPE,
            theta: 10_000.0,
            scaling: Scaling::None,
        }
    };
    Buffer::from_f32s(&table.table())
}

/// The fixture's inputs of `layer`'s attention, each row's.
pub fn inputs(layer: usize) -> Vec<f32> {
    bf16s(
        fixture("model_run.safetensors")
            .require(&format!("layers.{layer}.input"))
            .unwrap()
            .bytes(),
    )
}

/// The steps the authors ran, by where each ends: the prompt, then a token at a time.
pub fn authors_cuts() -> Vec<usize> {
    let r = fixture("model_run.safetensors");
    let prompt = usize::try_from(ints(&r, "prompt")[0]).unwrap();
    let tokens = ints(&r, "tokens").len();
    std::iter::once(prompt).chain(prompt + 1..=tokens).collect()
}

/// How many `bf16` values lie between `a` and `b`, both `bf16`, counting from one to the next.
pub fn steps_apart(a: f32, b: f32) -> u32 {
    // The bits of each, ordered as the values are.
    let ordered = |v: f32| {
        let bits = i32::from(bf16::from_f32(v).to_bits().cast_signed());
        if bits < 0 {
            i32::from(i16::MIN) - bits
        } else {
            bits
        }
    };
    ordered(a).abs_diff(ordered(b))
}
