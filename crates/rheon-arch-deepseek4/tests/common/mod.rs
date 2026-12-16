//! What the tests of the made-up DeepSeek-V4.1 share beyond its `testing` module: buffers of the CPU's, and the model read from disk.

#![allow(dead_code, unused_imports, reason = "each test uses some")]

#[cfg(unix)]
pub mod disk;

pub use rheon_arch_deepseek4::testing::*;

use rheon_backend_cpu::Buffer;
use rheon_core::{DType, Profile};
use rheon_layers::attn::{Frequencies, Scaling, Weighting};
use rheon_testing::values;

/// `values` as a buffer of `bf16`.
pub fn bf16_buffer(values: &[f32]) -> Buffer {
    Buffer::from_bytes(values::bytes(T, values))
}

/// Rows `start..start + rows` of `buffer`, `width` values of `bf16` each.
pub fn rows_of(buffer: &Buffer, start: usize, rows: usize, width: usize) -> Vec<f32> {
    let bytes = buffer.to_bytes();
    let size = T.size_bytes();
    values::floats(
        T,
        &bytes[start * width * size..(start + rows) * width * size],
    )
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

/// How a profile's read weighs its picks.
pub fn weighting(profile: Profile) -> Weighting {
    match profile {
        Profile::Replay => Weighting::Blocks {
            slots: 64,
            rounded: DType::BF16,
        },
        Profile::Native => Weighting::Wide,
    }
}
