//! Activation element types.

use std::ops::Range;

use half::bf16;
use rheon_core::{DType, Error, Result, TensorDesc, backend::DeviceBuffer as _};

use crate::{Buffer, StorageError};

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
            _ => Err(Error::capability(StorageError::Activation { dtype })),
        }
    }

    /// This type.
    pub const fn dtype(self) -> DType {
        match self {
            Self::F32 => DType::F32,
            Self::Bf16 => DType::BF16,
        }
    }

    /// `value` rounded to this type, to nearest, ties to even.
    pub fn round(self, value: f32) -> f32 {
        match self {
            Self::F32 => value,
            Self::Bf16 => bf16::from_f32(value).to_f32(),
        }
    }

    /// `value` rounded to this type at once, to nearest, ties to even.
    pub fn round_wide(self, value: f64) -> f32 {
        match self {
            #[expect(clippy::cast_possible_truncation, reason = "rounded")]
            Self::F32 => value as f32,
            Self::Bf16 => self.round(to_odd(value)),
        }
    }

    /// The values in `buffer`.
    pub fn read(self, buffer: &Buffer) -> Vec<f32> {
        self.decode(&buffer.lock())
    }

    /// The values `range` of those in `buffer`.
    pub fn read_part(self, buffer: &Buffer, range: Range<usize>) -> Vec<f32> {
        let size = self.dtype().size_bytes();
        self.decode(&buffer.lock()[range.start * size..range.end * size])
    }

    fn decode(self, bytes: &[u8]) -> Vec<f32> {
        let mut out = Vec::with_capacity(bytes.len() / self.dtype().size_bytes());
        self.extend(bytes, &mut out);
        out
    }

    /// Appends the values in `bytes` to `out`.
    pub fn extend(self, bytes: &[u8], out: &mut Vec<f32>) {
        match self {
            Self::F32 => out.extend(bytes.as_chunks().0.iter().map(|&b| f32::from_le_bytes(b))),
            Self::Bf16 => out.extend(
                bytes
                    .as_chunks()
                    .0
                    .iter()
                    .map(|&b| bf16::from_le_bytes(b).to_f32()),
            ),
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

    /// Overwrites `values` of those in `buffer` from the `first`, with `values`, rounded to this type.
    pub fn write_part(self, buffer: &Buffer, first: usize, values: &[f32]) -> Result<()> {
        let bytes = match self {
            Self::F32 => encode(values, f32::to_le_bytes),
            Self::Bf16 => encode(values, |v| bf16::from_f32(v).to_le_bytes()),
        };
        buffer.overwrite_at(first * self.dtype().size_bytes(), &bytes)
    }

    /// Rows of `width` values in `buffer`. Fails unless they fill it and there is at least one.
    pub fn rows(self, buffer: &Buffer, width: usize) -> Result<usize> {
        TensorDesc::count_rows(self.dtype(), width, buffer.byte_len())
    }
}

/// `value` as `f32`. If that isn't exact, the neighbour whose last bit is one, so that rounding it again is as rounding once.
fn to_odd(value: f64) -> f32 {
    #[expect(clippy::cast_possible_truncation, reason = "the other is taken then")]
    let near = value as f32;
    let (bits, back) = (near.to_bits(), f64::from(near));
    if !near.is_finite() || bits & 1 == 1 || back.total_cmp(&value).is_eq() {
        near
    } else if back.abs() < value.abs() {
        f32::from_bits(bits + 1)
    } else {
        f32::from_bits(bits - 1)
    }
}

pub fn decode<const N: usize, V>(bytes: &[u8], element: impl Fn([u8; N]) -> V) -> Vec<V> {
    bytes.as_chunks().0.iter().map(|&b| element(b)).collect()
}

fn encode<const N: usize>(values: &[f32], element: impl Fn(f32) -> [u8; N]) -> Vec<u8> {
    values.iter().flat_map(|&v| element(v)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_wide_value_is_rounded_once() {
        let half = 1.0 + 2.0_f64.powi(-8);
        let least = f64::from(f32::from_bits(1));
        for (value, bf) in [
            (1.0, 1.0),
            // Half way goes to the even one, and from there the least bit decides.
            (half, 1.0),
            (half + 2.0_f64.powi(-40), 1.0 + 2.0_f32.powi(-7)),
            (half - 2.0_f64.powi(-40), 1.0),
            (half + 2.0_f64.powi(-7), 1.0 + 2.0_f32.powi(-6)),
            (
                half + 2.0_f64.powi(-7) - 2.0_f64.powi(-40),
                1.0 + 2.0_f32.powi(-7),
            ),
            (least / 8.0, 0.0),
            (f64::MAX, f32::INFINITY),
        ] {
            for sign in [1.0_f32, -1.0] {
                let got = Element::Bf16.round_wide(f64::from(sign) * value);
                assert_eq!(got.to_bits(), (sign * bf).to_bits(), "{sign} {value}");
            }
        }
        assert!(Element::Bf16.round_wide(f64::NAN).is_nan());
        assert_eq!(Element::F32.round_wide(0.1).to_bits(), 0.1_f32.to_bits());
    }
}
