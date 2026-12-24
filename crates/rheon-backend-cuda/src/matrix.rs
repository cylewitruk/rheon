//! Matrices on the device: where their values are, in which type, and how they are packed. A matrix may own its buffers, or be
//! a view of an expert's record in its lease's buffer.

use std::sync::Arc;

use rheon_core::{DType, DenseLayout, Error, Layout, RecordPart, Result, TensorDesc, TensorView};

use rheon_layers::base::{CheckedCell, Operand, Read, Reads, Usage};
#[cfg(feature = "quant-fp")]
use rheon_quant_fp::BlockLayout;
#[cfg(feature = "quant-mlx")]
use rheon_quant_mlx::AffineLayout;

use crate::{Backend, Batch, escaped::Escaped, kernels::Arg, memory::Allocation};

/// A CUDA matrix does not fit its record or operation.
#[derive(Debug, thiserror::Error)]
pub enum MatrixError {
    /// A stored element must be f32, bf16 or f16.
    #[error("unsupported storage type {dtype:?}")]
    Storage {
        /// Element type.
        dtype: DType,
    },
    /// A part exceeds the allocation or has the wrong byte count.
    #[error("{part:?} outside {held} bytes")]
    Part {
        /// Tensor part.
        part: RecordPart,
        /// Available bytes.
        held: usize,
    },
    /// The descriptor or byte count disagrees with the layout.
    #[error("{desc:?} for a [{rows}, {cols}] matrix")]
    Input {
        /// Tensor descriptor.
        desc: TensorDesc,
        /// Number of rows.
        rows: usize,
        /// Number of columns.
        cols: usize,
    },
    /// The matrix dimensions do not match.
    #[error("matrix {actual:?} where {expected:?} is needed")]
    Shape {
        /// Supplied value.
        actual: [usize; 2],
        /// Required value.
        expected: [usize; 2],
    },
    /// The decoder omitted an output.
    #[error("no decoded matrix")]
    Decoded,
    /// The decoder needs escaped matrices.
    #[error("matrices decoded are escaped")]
    Escaped,
    /// The layout requires one tensor.
    #[error("plain matrix has {actual} parts, expected one")]
    Parts {
        /// Supplied value.
        actual: usize,
    },
    /// The kernel cannot read an escaped matrix as stored.
    #[error("escaped matrices read as stored")]
    Stored,
}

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
            _ => Err(Error::capability(MatrixError::Storage { dtype })),
        }
    }

    /// As an argument.
    pub const fn arg(self) -> Arg {
        Arg::U32(self as u32)
    }

    /// The type it names.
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
            return Err(Error::mismatch(MatrixError::Part {
                part: part.clone(),
                held: allocation.len(),
            }));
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
    pub const fn at(allocation: Arc<Allocation>, at: usize) -> Self {
        Self { allocation, at }
    }

    /// As an argument the kernel reads.
    pub fn arg(&self) -> Arg {
        Arg::At(Arc::clone(&self.allocation), self.at)
    }

    /// Where the device has it.
    pub fn address(&self) -> u64 {
        self.allocation.address() + self.at as u64
    }

    /// As an argument the kernel reads through an address in a table.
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
    checked: CheckedCell,
}

/// How a matrix's values are stored.
#[derive(Debug)]
pub enum Values {
    /// Row-major, in their stored type.
    Dense { weight: Place, kind: Kind },
    /// `bf16`, [escaped](rheon_core::escaped).
    Escaped(Escaped),
    /// MLX's affine format.
    #[cfg(feature = "quant-mlx")]
    Affine(crate::affine::Packed),
    /// Small floats with block scales.
    #[cfg(feature = "quant-fp")]
    Blocks(crate::fp::Blocks),
}

impl Matrix {
    /// A matrix of `values`, `[rows, cols]`, which the caller has checked them to hold.
    pub const fn new(values: Values, rows: usize, cols: usize) -> Self {
        Self {
            values,
            rows,
            cols,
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
            return Err(Error::mismatch(MatrixError::Input {
                desc: view.desc().clone(),
                rows,
                cols,
            }));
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
            Values::Dense { .. } | Values::Escaped(_) => None,
            #[cfg(feature = "quant-mlx")]
            Values::Affine(packed) => Some(packed.rounds),
            #[cfg(feature = "quant-fp")]
            Values::Blocks(_) => Some(false),
        }
    }

    /// Checks that it is `[rows, cols]`.
    pub fn check(&self, rows: usize, cols: usize) -> Result<()> {
        if [self.rows, self.cols] == [rows, cols] {
            Ok(())
        } else {
            Err(Error::mismatch(MatrixError::Shape {
                actual: [self.rows, self.cols],
                expected: [rows, cols],
            }))
        }
    }
}

/// The layout products read a matrix in: one of the built formats', each checked as its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MatrixLayout {
    /// Unquantized, plain or escaped.
    Dense(DenseLayout),
    /// MLX's affine format, quantized or paletted.
    #[cfg(feature = "quant-mlx")]
    Affine(AffineLayout),
    /// Small floats with block scales.
    #[cfg(feature = "quant-fp")]
    Blocks(BlockLayout),
}

/// `$body`, with `$layout` the layout that `$matrix_layout` holds.
macro_rules! each_layout {
    ($matrix_layout:expr, |$layout:ident| $body:expr) => {
        match $matrix_layout {
            MatrixLayout::Dense($layout) => $body,
            #[cfg(feature = "quant-mlx")]
            MatrixLayout::Affine($layout) => $body,
            #[cfg(feature = "quant-fp")]
            MatrixLayout::Blocks($layout) => $body,
        }
    };
}

impl Layout for MatrixLayout {
    fn parts(&self, rows: usize, cols: usize) -> Result<Vec<TensorDesc>> {
        each_layout!(self, |layout| layout.parts(rows, cols))
    }

    fn quantized(&self) -> bool {
        each_layout!(self, |layout| layout.quantized())
    }

    fn row_wise(&self) -> bool {
        each_layout!(self, |layout| layout.row_wise())
    }

    fn encoding(&self) -> Option<&'static str> {
        each_layout!(self, |layout| layout.encoding())
    }

    fn decoded(&self) -> Option<Self> {
        match self {
            Self::Dense(layout) => layout.decoded().map(Self::Dense),
            #[cfg(feature = "quant-mlx")]
            Self::Affine(layout) => layout.decoded().map(Self::Affine),
            #[cfg(feature = "quant-fp")]
            Self::Blocks(layout) => layout.decoded().map(Self::Blocks),
        }
    }
}

/// Each layout as its own format reads it.
impl Stored for MatrixLayout {
    fn matrix(
        &self,
        record: &Arc<Allocation>,
        shape: [usize; 2],
        parts: &[RecordPart],
    ) -> Result<Matrix> {
        each_layout!(self, |layout| layout.matrix(record, shape, parts))
    }

    fn rounds(&self) -> Option<bool> {
        each_layout!(self, |layout| layout.rounds())
    }

    fn reads(&self, backend: &Backend, usage: Usage) -> Result<()> {
        each_layout!(self, |layout| layout.reads(backend, usage))
    }
}

impl Operand for Matrix {
    type Layout = MatrixLayout;
    type Reader = Backend;

    fn layout(&self) -> MatrixLayout {
        match &self.values {
            Values::Dense { kind, .. } => MatrixLayout::Dense(DenseLayout::Plain(kind.dtype())),
            Values::Escaped(escaped) => MatrixLayout::Dense(DenseLayout::Escaped {
                escapes: escaped.escapes(),
            }),
            #[cfg(feature = "quant-mlx")]
            Values::Affine(packed) => MatrixLayout::Affine(packed.stored()),
            #[cfg(feature = "quant-fp")]
            Values::Blocks(blocks) => MatrixLayout::Blocks(blocks.stored()),
        }
    }

    fn kept(&self) -> &CheckedCell {
        &self.checked
    }
}

/// `matrix` as `usage`'s product reads it: as it is, allocating nothing, or decoded as [`read_all`] decodes it.
pub fn read<'a>(
    backend: &Backend,
    batch: &mut Batch,
    usage: Usage,
    matrix: &'a Matrix,
) -> Result<Read<'a, Matrix>> {
    rheon_layers::base::read(
        rheon_layers::base::checked(backend, usage, matrix)?,
        |matrix| {
            let mut decoded = decode(backend, batch, &[matrix])?;
            decoded
                .pop()
                .ok_or_else(|| Error::contract(MatrixError::Decoded))
        },
    )
}

/// Each of `matrices` as its usage's product reads it, if any is decoded: as it is, or decoded to its plain layout, those decoded
/// decoded at once, into scratch that the batch holds until it has run. `None`, recording and allocating nothing, if every one is read
/// as it is. Fails, recording nothing, if one isn't read either way.
pub fn read_all<'a, I>(
    backend: &Backend,
    batch: &mut Batch,
    matrices: I,
) -> Result<Option<Vec<Read<'a, Matrix>>>>
where
    I: IntoIterator<Item = (&'a Matrix, Usage)>,
    I::IntoIter: Clone,
{
    let matrices = matrices.into_iter();
    let mut any = false;
    for (matrix, usage) in matrices.clone() {
        any |= rheon_layers::base::checked(backend, usage, matrix)?.decodes();
    }
    if !any {
        return Ok(None);
    }
    let all: Vec<_> = matrices
        .map(|(matrix, usage)| rheon_layers::base::checked(backend, usage, matrix))
        .collect::<Result<_>>()?;
    rheon_layers::base::read_all(all, |decoded| decode(backend, batch, decoded))
}

/// `matrices`, each decoded to its plain layout, in their order: the escaped ones in one launch, the paletted ones in another.
fn decode(backend: &Backend, batch: &mut Batch, matrices: &[&Matrix]) -> Result<Vec<Matrix>> {
    let is_escaped = |matrix: &Matrix| matches!(matrix.values(), Values::Escaped(_));
    let (escaped, others): (Vec<&Matrix>, Vec<&Matrix>) =
        matrices.iter().partition(|matrix| is_escaped(matrix));
    let mut escaped = crate::escaped::decode(backend, batch, &escaped)?.into_iter();
    #[cfg(feature = "quant-mlx")]
    let mut others = crate::affine::decode(backend, batch, &others)?.into_iter();
    #[cfg(not(feature = "quant-mlx"))]
    let mut others = match others[..] {
        [] => Vec::<Matrix>::new().into_iter(),
        _ => return Err(Error::contract(MatrixError::Escaped)),
    };
    (matrices.iter())
        .map(|matrix| {
            if is_escaped(matrix) {
                escaped.next()
            } else {
                others.next()
            }
        })
        .map(|decoded| decoded.ok_or_else(|| Error::contract(MatrixError::Decoded)))
        .collect()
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
        let weight = match (self, parts) {
            (Self::Plain(_), [weight]) => weight,
            (Self::Plain(_), _) => {
                return Err(Error::mismatch(MatrixError::Parts {
                    actual: parts.len(),
                }));
            }
            (Self::Escaped { escapes }, _) => {
                let escaped = Escaped::new(record, [rows, cols], *escapes, parts)?;
                return Ok(Matrix::new(Values::Escaped(escaped), rows, cols));
            }
        };
        let kind = Kind::of(weight.desc.dtype)?;
        if TensorDesc::new(weight.desc.dtype, [rows, cols]).checked_byte_len()
            != weight.desc.checked_byte_len()
        {
            return Err(Error::mismatch(MatrixError::Input {
                desc: weight.desc.clone(),
                rows,
                cols,
            }));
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

    /// Plain weights are the stored ones; every product reads an escaped matrix decoded.
    fn reads(&self, _: &Backend, _: Usage) -> Result<()> {
        match self {
            Self::Plain(dtype) => Kind::of(*dtype).map(drop),
            Self::Escaped { .. } => Err(Error::capability(MatrixError::Stored)),
        }
    }
}
