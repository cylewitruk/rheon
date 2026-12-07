//! Matrices in MLX's affine format: packed values, and scales and biases in their stored type.

use std::sync::Arc;

use rheon_core::{DType, Error, RecordPart, Result, TensorDesc, TensorView, WeightArithmetic};
use rheon_quant_mlx::{AffineLayout, AffineParams, AffineTensors};

use crate::{
    Backend,
    base::{Element, Family},
    kernels::Arg,
    matrix::{Kind, Matrix, Place, Stored, Values},
    memory::Allocation,
};

const MATMUL: Family = Family::new("affine_matmul_f32", "affine_matmul_bf16");
const MATMUL_TRANSPOSED: Family = Family::new(
    "affine_matmul_transposed_f32",
    "affine_matmul_transposed_bf16",
);
/// Embeddings of rows.
pub const EMBED: Family = Family::new("affine_embed_f32", "affine_embed_bf16");

/// A quantized matrix on the device.
#[derive(Debug)]
pub struct Packed {
    values: Place,
    scales: Place,
    biases: Place,
    /// The type of the scales and biases.
    kind: Kind,
    bits: u8,
    group: usize,
    /// Whether its scales are `bf16`: then embeddings, and rounded products, round each weight to `bf16`.
    pub rounds: bool,
}

/// Checks the three tensors of a matrix against each other and `params`, and that they are `shape`; returns the scales' type.
fn checked(
    [weight, scales, biases]: [&TensorDesc; 3],
    params: AffineParams,
    shape: [usize; 2],
) -> Result<Kind> {
    let held = params.shape(weight, scales, biases)?;
    if held != shape {
        return Err(Error::Shape(format!(
            "a matrix said to be {shape:?} that holds {held:?}"
        )));
    }
    if scales.dtype != biases.dtype {
        return Err(Error::Shape(format!(
            "scales of {:?} and biases of {:?}",
            scales.dtype, biases.dtype
        )));
    }
    Kind::of(scales.dtype)
}

impl Packed {
    /// The quantized matrix of `tensors`, uploaded as they are. Fails for an unquantized one, or one that isn't the shape it says.
    pub fn matrix(backend: &Backend, tensors: &AffineTensors<'_>) -> Result<Matrix> {
        let AffineTensors::Quantized {
            shape,
            weight,
            scales,
            biases,
            params,
        } = tensors
        else {
            return Err(Error::Shape("an unquantized matrix isn't packed".into()));
        };
        let kind = checked(
            [weight.desc(), scales.desc(), biases.desc()],
            *params,
            *shape,
        )?;
        let upload = |view: &TensorView<'_>| -> Result<Place> {
            Ok(Place::owned(rheon_core::Backend::upload(backend, view)?.0))
        };
        let [rows, cols] = *shape;
        Ok(Matrix::new(
            Values::Affine(Self {
                values: upload(weight)?,
                scales: upload(scales)?,
                biases: upload(biases)?,
                kind,
                bits: params.bits(),
                group: params.group_size(),
                rounds: scales.desc().dtype == DType::BF16,
            }),
            rows,
            cols,
        ))
    }

    /// The product's kernel for activations `t` and weights `arithmetic`: rounded weights need `bf16` scales and activations.
    pub fn product(
        &self,
        t: Element,
        arithmetic: WeightArithmetic,
        transposed: bool,
    ) -> Result<&'static str> {
        if arithmetic != WeightArithmetic::Rounded {
            return Ok(t.kernel(if transposed {
                MATMUL_TRANSPOSED
            } else {
                MATMUL
            }));
        }
        if !(self.rounds && t == Element::Bf16) {
            return Err(Error::Unsupported(
                "rounded weights unless scales and activations are bf16",
            ));
        }
        Ok(if transposed {
            "affine_matmul_transposed_rounded_bf16"
        } else {
            "affine_matmul_rounded_bf16"
        })
    }

    /// The matrix's buffers, as arguments: packed values, scales, biases.
    pub fn args(&self) -> [Arg; 3] {
        [&self.values, &self.scales, &self.biases].map(Place::arg)
    }

    /// Its layout, as arguments: bits a value, values a group, and the type of the scales.
    pub fn layout(&self) -> [Arg; 3] {
        [
            Arg::U32(u32::from(self.bits)),
            Arg::U64(self.group as u64),
            self.kind.arg(),
        ]
    }
}

impl Stored for AffineLayout {
    fn matrix(
        &self,
        record: &Arc<Allocation>,
        shape: [usize; 2],
        parts: &[RecordPart],
    ) -> Result<Matrix> {
        match (self, parts) {
            (Self::Dense(layout), _) => layout.matrix(record, shape, parts),
            (Self::Quantized { params, scales }, [weight, scale_part, biases]) => {
                let kind = checked(
                    [&weight.desc, &scale_part.desc, &biases.desc],
                    *params,
                    shape,
                )?;
                let [rows, cols] = shape;
                Ok(Matrix::new(
                    Values::Affine(Packed {
                        values: Place::new(record, weight)?,
                        scales: Place::new(record, scale_part)?,
                        biases: Place::new(record, biases)?,
                        kind,
                        bits: params.bits(),
                        group: params.group_size(),
                        rounds: *scales == DType::BF16,
                    }),
                    rows,
                    cols,
                ))
            }
            (Self::Paletted { .. }, _) => Err(paletted()),
            _ => Err(Error::Shape("a quantized matrix is three tensors".into())),
        }
    }

    fn rounds(&self) -> Option<bool> {
        match self {
            Self::Dense(layout) => layout.rounds(),
            Self::Quantized { scales, .. } | Self::Paletted { scales, .. } => {
                Some(*scales == DType::BF16)
            }
        }
    }
}

/// Matrices whose scales and biases are a palette, which no kernel here reads yet.
pub const fn paletted() -> Error {
    Error::Unsupported("paletted scales and biases on CUDA")
}
