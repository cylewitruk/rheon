//! Activation element types.

use half::bf16;
use rheon_core::{DType, Error, Result, backend::DeviceBuffer as _};

use crate::Buffer;

/// An activation type. Values are handled as `f32`; those of a narrower type are the `f32`s it can hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Element {
    F32,
    Bf16,
}

impl Element {
    pub fn new(dtype: DType) -> Result<Self> {
        match dtype {
            DType::F32 => Ok(Self::F32),
            DType::BF16 => Ok(Self::Bf16),
            _ => Err(Error::Unsupported("activations other than f32 and bf16")),
        }
    }

    const fn size(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::Bf16 => 2,
        }
    }

    /// `value` rounded to this type, to nearest, ties to even.
    pub fn round(self, value: f32) -> f32 {
        match self {
            Self::F32 => value,
            Self::Bf16 => bf16::from_f32(value).to_f32(),
        }
    }

    /// The values in `buffer`.
    pub fn read(self, buffer: &Buffer) -> Vec<f32> {
        let bytes = buffer.lock();
        match self {
            Self::F32 => decode(&bytes, f32::from_le_bytes),
            Self::Bf16 => decode(&bytes, |b| bf16::from_le_bytes(b).to_f32()),
        }
    }

    /// Overwrites `buffer` with `values`, rounded to this type. They must fill it exactly.
    pub fn write(self, buffer: &Buffer, values: &[f32]) -> Result<()> {
        let bytes = match self {
            Self::F32 => encode(values, f32::to_le_bytes),
            Self::Bf16 => encode(values, |v| bf16::from_f32(v).to_le_bytes()),
        };
        buffer.overwrite(&bytes)
    }

    /// Rows of `width` values in `buffer`. Fails unless they fill it and there is at least one.
    pub fn rows(self, buffer: &Buffer, width: usize) -> Result<usize> {
        let len = buffer.byte_len();
        let row = width.checked_mul(self.size()).unwrap_or(0);
        match len.checked_div(row) {
            Some(rows) if rows > 0 && rows * row == len => Ok(rows),
            _ => Err(Error::Shape(format!(
                "{len} bytes don't hold rows of {width} {self:?}"
            ))),
        }
    }
}

pub fn decode<const N: usize, V>(bytes: &[u8], element: impl Fn([u8; N]) -> V) -> Vec<V> {
    bytes.as_chunks().0.iter().map(|&b| element(b)).collect()
}

fn encode<const N: usize>(values: &[f32], element: impl Fn(f32) -> [u8; N]) -> Vec<u8> {
    values.iter().flat_map(|&v| element(v)).collect()
}
