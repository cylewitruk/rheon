//! What the kinds of single parts share: their names, made-up values, files and outputs.

use std::{collections::BTreeMap, fs, path::Path};

use crate::{CaseError, Error, Result, RunError};
use half::bf16;
use rheon_bench::{protocol, stats::Draws};
use rheon_core::{DType, TensorDesc, TensorView};
use rheon_weights_safetensors::{Safetensors, write};
use serde::de::DeserializeOwned;

use crate::Float;

/// Rows that samples share, one set after another.
pub const BATCHES: usize = 8;

/// A number from -1 to 1, evenly.
#[expect(clippy::cast_precision_loss, reason = "24 bits")]
pub fn even(draws: &mut Draws) -> f32 {
    (draws.next() >> 40) as f32 / (1_u32 << 23) as f32 - 1.0
}

/// `count` values of `even`, times `scale`.
pub fn evens(draws: &mut Draws, count: usize, scale: f32) -> Vec<f32> {
    (0..count).map(|_| even(draws) * scale).collect()
}

/// Values as the bytes of `float`.
pub fn bytes(float: Float, values: &[f32]) -> Vec<u8> {
    match float {
        Float::Bf16 => values
            .iter()
            .flat_map(|v| bf16::from_f32(*v).to_le_bytes())
            .collect(),
        Float::F32 => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
    }
}

/// Values of `dtype` from their bytes, exactly.
pub fn floats(dtype: DType, bytes: &[u8]) -> Result<Vec<f64>> {
    Ok(match dtype {
        DType::BF16 => (bytes.as_chunks().0.iter())
            .map(|&b| f64::from(bf16::from_le_bytes(b).to_f32()))
            .collect(),
        DType::F32 => (bytes.as_chunks().0.iter())
            .map(|&b| f64::from(f32::from_le_bytes(b)))
            .collect(),
        other => return Err(Error::Case(CaseError::Type(other))),
    })
}

/// A step of `dtype` at `value`: the distance to the next value of its type.
pub fn step(dtype: DType, value: f64) -> f64 {
    let bits = match dtype {
        DType::BF16 => 8,
        _ => 24,
    };
    let exponent = value.abs().max(f64::MIN_POSITIVE).log2().floor();
    2_f64.powf(exponent + 1.0 - f64::from(bits))
}

/// A tensor to write: its name, type, shape and bytes.
pub struct Named {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub bytes: Vec<u8>,
}

impl Named {
    pub fn new(name: impl Into<String>, dtype: DType, shape: &[usize], bytes: Vec<u8>) -> Self {
        Self {
            name: name.into(),
            dtype,
            shape: shape.to_vec(),
            bytes,
        }
    }
}

/// Writes `tensors` to the safetensors file `path`.
pub fn save(path: &Path, tensors: &[Named]) -> Result<()> {
    let views = tensors
        .iter()
        .map(|t| {
            let view = TensorView::new(TensorDesc::new(t.dtype, t.shape.as_slice()), &t.bytes);
            view.map(|view| (t.name.as_str(), view))
                .map_err(Error::from)
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(fs::write(path, write(views, &BTreeMap::new())?)?)
}

/// Reads the safetensors file `path`.
pub fn open(path: &Path) -> Result<Safetensors<Vec<u8>>> {
    Safetensors::read(path).map_err(Error::from)
}

/// Decode a case of the requested kind and borrow its input directory.
pub fn case_of<'a, C: DeserializeOwned>(
    case: &'a protocol::Case,
    kind: &'static str,
) -> Result<(C, &'a Path)> {
    if case.kind != kind {
        return Err(CaseError::Engine(kind, case.kind.clone()).into());
    }
    let folder = case.inputs.as_deref().ok_or(CaseError::Inputs)?;
    Ok((said(case)?, folder))
}

/// What a case's `with` says, as a kind reads it, from an engine's or a checker's case.
pub fn said<C: DeserializeOwned>(case: &protocol::Case) -> Result<C> {
    Ok(serde_json::from_value(case.with.clone())?)
}

/// How far `got` is from `want`, relative to the largest of `want`.
pub fn apart(got: &[f64], want: &[f64]) -> Result<f64> {
    if got.len() != want.len() {
        return Err(Error::Run(RunError::Count(got.len(), want.len())));
    }
    let most = want
        .iter()
        .fold(0.0_f64, |m, v| m.max(v.abs()))
        .max(f64::MIN_POSITIVE);
    let far = got.iter().zip(want).fold(0.0_f64, |m, (g, w)| {
        if g.is_finite() {
            m.max((g - w).abs())
        } else {
            f64::INFINITY
        }
    });
    Ok(far / most)
}

/// The nanoseconds that the device spent on each kernel that `runs` launched, each in a command buffer of its own, added by name.
#[cfg(target_os = "macos")]
pub fn launch_times(runs: &[rheon_backend_metal::Ran]) -> BTreeMap<String, u64> {
    let mut times = BTreeMap::new();
    for ran in runs {
        let (Some([start, end]), [name]) = (ran.gpu, &ran.launches[..]) else {
            continue;
        };
        let nanos = ((end - start).max(0.0) * 1e9).round() as u64;
        *times.entry(format!("gpu {name}")).or_default() += nanos;
    }
    times
}
