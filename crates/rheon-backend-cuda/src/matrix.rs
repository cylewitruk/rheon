//! Matrices on the device: where their values are, in which type, and how they are packed. A matrix may own its buffers, or be
//! a view of an expert's record in its lease's buffer.

use std::sync::Arc;

use rheon_core::{DType, DenseLayout, Error, Layout, RecordPart, Result, TensorDesc, TensorView};

use rheon_layers_base::{CheckedCell, Operand, Read, Reads, Usage};
#[cfg(feature = "quant-mlx")]
use rheon_quant_mlx::AffineLayout;

use crate::{Backend, Batch, escaped::Escaped, kernels::Arg, memory::Allocation};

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
            Values::Dense { .. } | Values::Escaped(_) => None,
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

/// The layout products read a matrix in: the affine format's, which holds the dense one, where it is built.
#[cfg(feature = "quant-mlx")]
pub type MatrixLayout = AffineLayout;
/// The layout products read a matrix in.
#[cfg(not(feature = "quant-mlx"))]
pub type MatrixLayout = DenseLayout;

/// `layout` as a [`MatrixLayout`].
#[cfg(feature = "quant-mlx")]
const fn dense_layout(layout: DenseLayout) -> MatrixLayout {
    AffineLayout::Dense(layout)
}

/// `layout` as a [`MatrixLayout`].
#[cfg(not(feature = "quant-mlx"))]
const fn dense_layout(layout: DenseLayout) -> MatrixLayout {
    layout
}

impl Operand for Matrix {
    type Layout = MatrixLayout;
    type Reader = Backend;

    fn layout(&self) -> MatrixLayout {
        match &self.values {
            Values::Dense { kind, .. } => dense_layout(DenseLayout::Plain(kind.dtype())),
            Values::Escaped(escaped) => dense_layout(DenseLayout::Escaped {
                escapes: escaped.escapes(),
            }),
            #[cfg(feature = "quant-mlx")]
            Values::Affine(packed) => packed.stored(),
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
    rheon_layers_base::read(
        rheon_layers_base::checked(backend, usage, matrix)?,
        |matrix| {
            let mut decoded = decode(backend, batch, &[matrix])?;
            decoded
                .pop()
                .ok_or_else(|| Error::Shape("a matrix decoded".into()))
        },
    )
}

/// Each of `matrices` as its usage's product reads it, if any is decoded: as it is, or decoded to its plain layout, those decoded
/// decoded at once, into scratch that the batch holds until it has run. `None`, recording and allocating nothing, if every one is read
/// as it is. Fails, recording nothing, if one isn't read either way.
#[cfg(feature = "moe")]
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
        any |= rheon_layers_base::checked(backend, usage, matrix)?.decodes();
    }
    if !any {
        return Ok(None);
    }
    let all: Vec<_> = matrices
        .map(|(matrix, usage)| rheon_layers_base::checked(backend, usage, matrix))
        .collect::<Result<_>>()?;
    rheon_layers_base::read_all(all, |decoded| decode(backend, batch, decoded))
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
        _ => return Err(Error::Shape("matrices decoded are escaped".into())),
    };
    (matrices.iter())
        .map(|matrix| {
            if is_escaped(matrix) {
                escaped.next()
            } else {
                others.next()
            }
        })
        .map(|decoded| decoded.ok_or_else(|| Error::Shape("a matrix decoded".into())))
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
            (Self::Plain(_), _) => return Err(Error::Shape("a plain matrix is one tensor".into())),
            (Self::Escaped { escapes }, _) => {
                let escaped = Escaped::new(record, [rows, cols], *escapes, parts)?;
                return Ok(Matrix::new(Values::Escaped(escaped), rows, cols));
            }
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

    /// Plain weights are the stored ones; every product reads an escaped matrix decoded.
    fn reads(&self, _: &Backend, _: Usage) -> Result<()> {
        match self {
            Self::Plain(dtype) => Kind::of(*dtype).map(drop),
            Self::Escaped { .. } => Err(Error::Unsupported("escaped matrices read as stored")),
        }
    }
}
