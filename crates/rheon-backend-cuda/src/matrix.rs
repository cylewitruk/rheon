//! Matrices on the device: where their values are, in which type, and how they are packed. A matrix may own its buffers, or be
//! a view of an expert's record in its lease's buffer.

use std::sync::Arc;

use rheon_core::{DType, DenseLayout, Error, Layout, RecordPart, Result, TensorDesc, TensorView};

use crate::{Backend, kernels::Arg, memory::Allocation};

/// The type of stored values, as the kernels name it: weights, scales and biases may be any of these.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    F32 = 0,
    Bf16 = 1,
    F16 = 2,
}

impl Kind {
    /// The kernels' name for `dtype`; others fail.
    pub fn of(dtype: DType) -> Result<Self> {
        match dtype {
            DType::F32 => Ok(Self::F32),
            DType::BF16 => Ok(Self::Bf16),
            DType::F16 => Ok(Self::F16),
            _ => Err(Error::Unsupported(
                "stored values other than f32, bf16 or f16",
            )),
        }
    }

    /// As an argument.
    pub const fn arg(self) -> Arg {
        Arg::U32(self as u32)
    }
}

/// Where values are: bytes of an allocation from a place on.
#[derive(Debug)]
pub struct Place {
    allocation: Arc<Allocation>,
    at: usize,
}

impl Place {
    /// Bytes `range` of `allocation`. Fails unless they are within it and hold `desc`.
    pub fn new(allocation: &Arc<Allocation>, part: &RecordPart) -> Result<Self> {
        let fits = part.range.end <= allocation.len()
            && part.desc.checked_byte_len() == Some(part.range.len());
        if !fits {
            return Err(Error::Shape(format!(
                "{part:?} in {} bytes",
                allocation.len()
            )));
        }
        Ok(Self {
            allocation: Arc::clone(allocation),
            at: part.range.start,
        })
    }

    /// A buffer of its own.
    pub fn owned(allocation: Arc<Allocation>) -> Self {
        Self { allocation, at: 0 }
    }

    /// As an argument the kernel reads.
    pub fn arg(&self) -> Arg {
        Arg::At(Arc::clone(&self.allocation), self.at)
    }
}

/// A matrix on the device, `[rows, cols]`, in any format this backend reads.
#[derive(Debug)]
pub struct Matrix {
    values: Values,
    rows: usize,
    cols: usize,
}

/// How a matrix's values are stored.
#[derive(Debug)]
pub enum Values {
    /// Row-major, in their stored type.
    Dense { weight: Place, kind: Kind },
    /// MLX's affine format.
    #[cfg(feature = "quant-mlx")]
    Affine(crate::affine::Packed),
}

impl Matrix {
    /// A matrix of `values`, `[rows, cols]`, which the caller has checked them to hold.
    pub const fn new(values: Values, rows: usize, cols: usize) -> Self {
        Self { values, rows, cols }
    }

    /// Its values.
    pub const fn values(&self) -> &Values {
        &self.values
    }

    /// Outputs.
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// Inputs.
    pub const fn cols(&self) -> usize {
        self.cols
    }

    /// A dense matrix holding `view`, `[rows, cols]`, in its own type.
    pub fn dense(
        backend: &Backend,
        view: &TensorView<'_>,
        [rows, cols]: [usize; 2],
    ) -> Result<Self> {
        let kind = Kind::of(view.desc().dtype)?;
        if rows == 0
            || cols == 0
            || TensorDesc::new(view.desc().dtype, [rows, cols]) != *view.desc()
        {
            return Err(Error::Shape(format!(
                "{:?} for a [{rows}, {cols}] matrix",
                view.desc()
            )));
        }
        let weight = rheon_core::Backend::upload(backend, view)?;
        Ok(Self {
            values: Values::Dense {
                weight: Place::owned(weight.0),
                kind,
            },
            rows,
            cols,
        })
    }

    /// Whether products with it can round their weights (its scales are bf16); `None` if it isn't quantized.
    pub fn rounds(&self) -> Option<bool> {
        match &self.values {
            Values::Dense { .. } => None,
            #[cfg(feature = "quant-mlx")]
            Values::Affine(packed) => Some(packed.rounds),
        }
    }

    /// Checks that it is `[rows, cols]`.
    pub fn check(&self, rows: usize, cols: usize) -> Result<()> {
        if [self.rows, self.cols] == [rows, cols] {
            Ok(())
        } else {
            Err(Error::Shape(format!(
                "a [{}, {}] matrix where [{rows}, {cols}] is needed",
                self.rows, self.cols
            )))
        }
    }
}

/// A layout of matrices this backend reads from an expert's record.
pub trait Stored: Layout {
    /// The matrix `[rows, cols]` whose tensors, in the order of the layout's parts, are `parts` of `record`.
    fn matrix(
        &self,
        record: &Arc<Allocation>,
        shape: [usize; 2],
        parts: &[RecordPart],
    ) -> Result<Matrix>;
    /// Whether its matrices have rounded products with `bf16` activations; `None` if they aren't quantized.
    fn rounds(&self) -> Option<bool>;
}

impl Stored for DenseLayout {
    fn matrix(
        &self,
        record: &Arc<Allocation>,
        [rows, cols]: [usize; 2],
        parts: &[RecordPart],
    ) -> Result<Matrix> {
        let [weight] = parts else {
            return Err(Error::Shape("an unquantized matrix is one tensor".into()));
        };
        let kind = Kind::of(weight.desc.dtype)?;
        if TensorDesc::new(weight.desc.dtype, [rows, cols]).checked_byte_len()
            != weight.desc.checked_byte_len()
        {
            return Err(Error::Shape(format!(
                "{:?} for a [{rows}, {cols}] matrix",
                weight.desc
            )));
        }
        Ok(Matrix {
            values: Values::Dense {
                weight: Place::new(record, weight)?,
                kind,
            },
            rows,
            cols,
        })
    }

    fn rounds(&self) -> Option<bool> {
        None
    }
}
