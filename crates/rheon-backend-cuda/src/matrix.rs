//! Matrices on the device: where their values are, in which type, and how they are packed. A matrix may own its buffers, or be
//! a view of an expert's record in its lease's buffer.

use std::sync::Arc;

use rheon_core::{DType, DenseLayout, Error, Layout, RecordPart, Result, TensorDesc, TensorView};

#[cfg(feature = "quant-mlx")]
use rheon_layers_base::{CheckedCell, Operand};
use rheon_layers_base::{Reads, Usage};
#[cfg(feature = "quant-mlx")]
use rheon_quant_mlx::AffineLayout;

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

    /// The type it names.
    #[cfg(feature = "quant-mlx")]
    pub const fn dtype(self) -> DType {
        match self {
            Self::F32 => DType::F32,
            Self::Bf16 => DType::BF16,
            Self::F16 => DType::F16,
        }
    }
}

/// Where values are: bytes of an allocation from a place on.
#[derive(Clone, Debug)]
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

    /// Byte `at` of `allocation` on, which the caller has checked it to hold.
    #[cfg(feature = "quant-mlx")]
    pub const fn at(allocation: Arc<Allocation>, at: usize) -> Self {
        Self { allocation, at }
    }

    /// As an argument the kernel reads.
    pub fn arg(&self) -> Arg {
        Arg::At(Arc::clone(&self.allocation), self.at)
    }

    /// Where the device has it.
    #[cfg(feature = "quant-mlx")]
    pub fn address(&self) -> u64 {
        self.allocation.address() + self.at as u64
    }

    /// As an argument the kernel reads through an address in a table.
    #[cfg(feature = "quant-mlx")]
    pub fn held(&self) -> Arg {
        Arg::Held(Arc::clone(&self.allocation))
    }
}

/// A matrix on the device, `[rows, cols]`, in any format this backend reads.
#[derive(Debug)]
pub struct Matrix {
    values: Values,
    rows: usize,
    cols: usize,
    /// How products read it in the usage it was first used in, as decided then.
    #[cfg(feature = "quant-mlx")]
    checked: CheckedCell,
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
        Self {
            values,
            rows,
            cols,
            #[cfg(feature = "quant-mlx")]
            checked: CheckedCell::new(),
        }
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
        let values = Values::Dense {
            weight: Place::owned(weight.0),
            kind,
        };
        Ok(Self::new(values, rows, cols))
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

/// Each of `matrices` as its usage's product reads it, if any is decoded: quantized ones as
/// [`affine::read_all`](crate::affine::read_all) gives them, others as they are. `None`, recording and allocating nothing, if every
/// one is read as it is.
#[cfg(feature = "moe")]
#[cfg_attr(
    not(feature = "quant-mlx"),
    expect(
        clippy::unnecessary_wraps,
        clippy::needless_pass_by_value,
        unused_variables,
        reason = "unquantized matrices are read as they are"
    )
)]
pub fn read_all<'a, I>(
    backend: &Backend,
    batch: &mut crate::Batch,
    matrices: I,
) -> Result<Option<Vec<rheon_layers_base::Read<'a, Matrix>>>>
where
    I: IntoIterator<Item = (&'a Matrix, rheon_layers_base::Usage)>,
    I::IntoIter: Clone,
{
    #[cfg(feature = "quant-mlx")]
    return crate::affine::read_all(backend, batch, matrices);
    #[cfg(not(feature = "quant-mlx"))]
    Ok(None)
}

#[cfg(feature = "quant-mlx")]
impl Operand for Matrix {
    type Layout = AffineLayout;
    type Reader = Backend;

    fn layout(&self) -> AffineLayout {
        match &self.values {
            Values::Affine(packed) => packed.stored(),
            Values::Dense { kind, .. } => AffineLayout::Dense(DenseLayout::Plain(kind.dtype())),
        }
    }

    fn kept(&self) -> &CheckedCell {
        &self.checked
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
    /// Fails unless a kernel of `backend` reads a matrix of it in `usage`, as it is stored.
    fn reads(&self, backend: &Backend, usage: Usage) -> Result<()>;
}

/// Its kernels read what each layout says they read.
impl<L: Stored> Reads<L> for Backend {
    fn reads(&self, usage: Usage, layout: &L) -> Result<()> {
        layout.reads(self, usage)
    }

    /// Every CUDA device gives the same answers.
    fn key(&self) -> u32 {
        0
    }
}

impl Stored for DenseLayout {
    fn matrix(
        &self,
        record: &Arc<Allocation>,
        [rows, cols]: [usize; 2],
        parts: &[RecordPart],
    ) -> Result<Matrix> {
        let (Self::Plain(_), [weight]) = (self, parts) else {
            return Err(Error::Unsupported("escaped matrices on CUDA"));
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
        let values = Values::Dense {
            weight: Place::new(record, weight)?,
            kind,
        };
        Ok(Matrix::new(values, rows, cols))
    }

    fn rounds(&self) -> Option<bool> {
        None
    }

    /// Any weights are the stored ones.
    fn reads(&self, _: &Backend, _: Usage) -> Result<()> {
        match self {
            Self::Plain(dtype) => Kind::of(*dtype).map(drop),
            Self::Escaped { .. } => Err(Error::Unsupported("escaped matrices on CUDA")),
        }
    }
}
