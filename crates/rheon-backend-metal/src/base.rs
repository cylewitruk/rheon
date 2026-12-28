//! Matrices, embeddings, sums and norms.

use std::{fmt, ops::Range, sync::Arc};

use objc2_metal::MTLComputePipelineState as _;

use rheon_core::{
    CacheRows, DType, Dense, DenseLayout, DenseTensors, Error, HostMatrix as _, Layout,
    QuantFormat, RecordPart, Result, TensorDesc, TensorView, WeightArithmetic,
    backend::{Backend as _, Batch as _, Completion as _, DeviceBuffer as _, Queue as _},
};
use rheon_layers::base::{
    Add, BestTokens, Contribution, CopyRows, ExactGroupedLinear, ExactLinear, LayerNorm,
    NormParams, Operation, Read, Reads, RmsNorm, RmsNormOnce, Usage, check_layer_norm,
};

#[cfg(feature = "quant-mlx")]
use crate::affine::{self, Quantized};
#[cfg(feature = "quant-fp")]
use crate::fp::{self, Blocks};
use crate::{
    Backend, Batch, Buffer, KernelError,
    access::Use,
    dispatch::{Arguments, Dispatch, Grid, ValidationError},
    escaped,
    kernels::{Family, Kernel},
    memory::{Allocation, View, WORD},
    queue::{Check, Command, Step},
};

/// A matrix or product does not fit the Metal operation.
#[derive(Debug, thiserror::Error)]
pub enum MatrixError {
    /// The matrix has the wrong shape.
    #[error("matrix {actual:?} where {expected:?} was required")]
    Shape {
        /// Supplied value.
        actual: [usize; 2],
        /// Required value.
        expected: [usize; 2],
    },
    /// Input and output counts differ from the effective shape.
    #[error("matrix {actual:?} after transpose selection, expected {expected:?}")]
    Product {
        /// Supplied value.
        actual: [usize; 2],
        /// Required value.
        expected: [usize; 2],
    },
    /// A matrix has an empty axis.
    #[error("an empty [{rows}, {cols}] matrix")]
    Empty {
        /// Number of rows.
        rows: usize,
        /// Number of columns.
        cols: usize,
    },
    /// There must be at least one group.
    #[error("grouped products of no groups")]
    EmptyGroup,
    /// Grouped matrices must have the same shape.
    #[error("group matrix {actual:?} differs from {expected:?}")]
    Group {
        /// Required value.
        expected: [usize; 2],
        /// Supplied value.
        actual: [usize; 2],
    },
    /// The rows cannot be divided into groups.
    #[error("{rows} rows of {inputs} values as rows of {groups} groups")]
    GroupRows {
        /// Number of rows.
        rows: usize,
        /// Input count.
        inputs: usize,
        /// Number of groups.
        groups: usize,
    },
    /// Record parts must match the dense layout.
    #[error("record parts do not fit [{rows}, {cols}] with layout {layout:?}")]
    Layout {
        /// Number of rows.
        rows: usize,
        /// Number of columns.
        cols: usize,
        /// Matrix storage layout.
        layout: DenseLayout,
    },
    /// An escaped matrix requires six views.
    #[error("an escaped matrix is six tensors")]
    Escaped,
    /// Groups must partition the supplied rows.
    #[error("{rows} rows of {groups} groups")]
    Groups {
        /// Number of rows.
        rows: usize,
        /// Number of groups.
        groups: usize,
    },
}

/// Metal cannot execute the requested matrix operation.
#[derive(Debug, thiserror::Error)]
pub enum ProductError {
    /// The matrix must be unquantized.
    #[error("a quantized matrix as a dense one")]
    Dense,
    /// The backend supports f32 and bf16.
    #[error("unsupported Metal scalar {dtype:?}")]
    Scalar {
        /// Element type.
        dtype: DType,
    },
    /// Weights or values exceed the kernel address range.
    #[error("products past 2^31 bytes of weights, or values, on Metal")]
    Address,
    /// The batch mixes dense and quantized matrices.
    #[error("a quantized matrix among dense ones")]
    Mixed,
    /// Activation and weight types must agree.
    #[error("{activations:?} activations with {weights:?} weights")]
    Types {
        /// Weight type.
        weights: DType,
        /// Activation type.
        activations: DType,
    },
    /// Wide outputs require a dense matrix.
    #[error("quantized products with f32 outputs on Metal")]
    Wide,
    /// A block product cannot add bias.
    #[error("biased products of small floats, on Metal")]
    Bias,
    /// A block matrix cannot serve as an embedding table.
    #[error("embeddings of small floats, on Metal")]
    Embedding,
    /// This product cannot decode an escaped matrix.
    #[error("escaped matrices, but decoded, in this product on Metal")]
    Escaped,
}

/// A Metal operand or index exceeds its representation.
#[derive(Debug, thiserror::Error)]
pub enum SizeError {
    /// The constant exceeds a signed kernel word.
    #[error("{value} is too large for a kernel")]
    Constant {
        /// Supplied value.
        value: usize,
    },
    /// The copy length cannot be represented.
    #[error("{limit} values to copy from")]
    Limit {
        /// Requested copy length.
        limit: usize,
    },
    /// The row width must be a multiple of the element size.
    #[error("odd row width of {width} bytes")]
    Width {
        /// Bytes per row.
        width: usize,
    },
    /// The row range exceeds the buffer.
    #[error("{rows} rows of {width} bytes at row {start} exceed {held} bytes")]
    Range {
        /// First row.
        start: usize,
        /// Number of rows.
        rows: usize,
        /// Bytes per row.
        width: usize,
        /// Available bytes.
        held: usize,
    },
    /// The copy must fill the output.
    #[error("{actual} bytes into {expected}")]
    Copy {
        /// Supplied value.
        actual: usize,
        /// Required value.
        expected: usize,
    },
    /// The row index exceeds 64 bits.
    #[error("a row past 2^64")]
    Row,
    /// The tile index exceeds 32 bits.
    #[error("a tile past 2^32")]
    Tile,
}

/// A matrix on the device, in any format this backend reads.
#[derive(Debug)]
pub struct Matrix(Kind);

#[derive(Debug)]
enum Kind {
    Dense(Unquantized),
    #[cfg(feature = "quant-mlx")]
    Quantized(Quantized),
    #[cfg(feature = "quant-fp")]
    Blocks(Blocks),
}

impl Matrix {
    /// Rows (outputs) and columns (inputs).
    pub const fn shape(&self) -> [usize; 2] {
        match &self.0 {
            Kind::Dense(matrix) => [matrix.shape.rows, matrix.shape.cols],
            #[cfg(feature = "quant-mlx")]
            Kind::Quantized(matrix) => matrix.shape(),
            #[cfg(feature = "quant-fp")]
            Kind::Blocks(matrix) => matrix.shape(),
        }
    }

    /// Fails unless the matrix is `shape`.
    pub fn check_shape(&self, shape: [usize; 2]) -> Result<()> {
        if self.shape() == shape {
            return Ok(());
        }
        let held = self.shape();
        Err(Error::mismatch(MatrixError::Shape {
            actual: held,
            expected: shape,
        }))
    }

    /// Checks that the matrix has the inputs and outputs of `size`.
    fn check_size(&self, transposed: bool, size: Size) -> Result<()> {
        let mut ends = self.shape();
        if transposed {
            ends.reverse();
        }
        if ends == [size.outputs, size.inputs] {
            Ok(())
        } else {
            Err(Error::mismatch(MatrixError::Product {
                actual: ends,
                expected: [size.outputs, size.inputs],
            }))
        }
    }

    /// Whether one launch takes both matrices' rows.
    #[cfg_attr(
        not(feature = "quant-mlx"),
        expect(unused_variables, reason = "unquantized matrices have one each")
    )]
    fn is_picked_with(&self, other: &Self, arithmetic: WeightArithmetic) -> bool {
        match (&self.0, &other.0) {
            #[cfg(feature = "quant-mlx")]
            (Kind::Quantized(a), Kind::Quantized(b)) => {
                arithmetic != WeightArithmetic::Rounded && a.is_like(b)
            }
            _ => false,
        }
    }

    /// The matrix, if it's dense.
    #[cfg_attr(
        not(any(feature = "quant-mlx", feature = "quant-fp")),
        expect(clippy::unnecessary_wraps, reason = "every matrix is unquantized")
    )]
    const fn dense(&self) -> Option<&Unquantized> {
        match &self.0 {
            Kind::Dense(matrix) => Some(matrix),
            #[cfg(feature = "quant-mlx")]
            Kind::Quantized(_) => None,
            #[cfg(feature = "quant-fp")]
            Kind::Blocks(_) => None,
        }
    }

    /// Whether it's one of small floats.
    const fn is_blocks(&self) -> bool {
        match &self.0 {
            #[cfg(feature = "quant-fp")]
            Kind::Blocks(_) => true,
            _ => false,
        }
    }

    /// The matrix, if it's one of small floats.
    #[cfg(feature = "quant-fp")]
    pub const fn blocks(&self) -> Option<&Blocks> {
        match &self.0 {
            Kind::Blocks(matrix) => Some(matrix),
            Kind::Dense(_) => None,
            #[cfg(feature = "quant-mlx")]
            Kind::Quantized(_) => None,
        }
    }

    /// The matrix, if it's quantized.
    #[cfg(feature = "quant-mlx")]
    pub const fn quantized(&self) -> Option<&Quantized> {
        match &self.0 {
            Kind::Quantized(matrix) => Some(matrix),
            Kind::Dense(_) => None,
            #[cfg(feature = "quant-fp")]
            Kind::Blocks(_) => None,
        }
    }

    /// Fails if the matrix is quantized: the rows of such a product may depend on each other, which [`ExactLinear<Dense>`]
    /// rules out.
    #[cfg_attr(
        not(any(feature = "quant-mlx", feature = "quant-fp")),
        expect(clippy::unnecessary_wraps, reason = "every matrix is unquantized")
    )]
    fn unquantized(&self) -> Result<()> {
        match &self.0 {
            Kind::Dense(_) => Ok(()),
            #[cfg(feature = "quant-mlx")]
            Kind::Quantized(_) => Err(Error::capability(ProductError::Dense)),
            #[cfg(feature = "quant-fp")]
            Kind::Blocks(_) => Err(Error::capability(ProductError::Dense)),
        }
    }
}

#[cfg(feature = "quant-fp")]
impl From<Blocks> for Matrix {
    fn from(matrix: Blocks) -> Self {
        Self(Kind::Blocks(matrix))
    }
}

#[cfg(feature = "quant-mlx")]
impl From<Quantized> for Matrix {
    fn from(matrix: Quantized) -> Self {
        Self(Kind::Quantized(matrix))
    }
}

/// An unquantized matrix, `[rows, cols]`: row-major, or `bf16` [escaped](rheon_core::escaped).
#[derive(Debug)]
struct Unquantized {
    weight: Weight,
    shape: Shape,
}

/// An unquantized matrix's weights.
#[derive(Clone, Debug)]
enum Weight {
    /// Row-major values.
    Plain(View),
    /// Escaped.
    Escaped(Box<escaped::Parts>),
}

impl Unquantized {
    /// Its values, row-major: an escaped matrix decoded into scratch that `batch` holds.
    fn plain(&self, backend: &Backend, batch: &mut Batch) -> Result<View> {
        match &self.weight {
            Weight::Plain(view) => Ok(view.clone()),
            // SAFETY: the parts are a matrix of its shape.
            Weight::Escaped(parts) => unsafe {
                escaped::decoded(backend, batch, &self.shape, parts)
            },
        }
    }

    /// What its weights are: whether they're escaped.
    const fn escaped(&self) -> bool {
        matches!(self.weight, Weight::Escaped(_))
    }
}

/// What a dense product's kernel depends on, besides the call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub rows: usize,
    pub cols: usize,
    pub scalar: Scalar,
}

/// The type of scales and activations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scalar {
    /// 32-bit float.
    F32,
    /// 16-bit brain float.
    Bf16,
}

impl Scalar {
    /// Its type.
    pub const fn dtype(self) -> DType {
        match self {
            Self::F32 => DType::F32,
            Self::Bf16 => DType::BF16,
        }
    }

    /// The type `dtype`. Fails for others than `f32` and `bf16`.
    pub fn new(dtype: DType) -> Result<Self> {
        match dtype {
            DType::F32 => Ok(Self::F32),
            DType::BF16 => Ok(Self::Bf16),
            _ => Err(Error::capability(ProductError::Scalar { dtype })),
        }
    }
}

/// The type's name in Metal.
impl fmt::Display for Scalar {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::F32 => "float",
            Self::Bf16 => "bfloat16_t",
        })
    }
}

/// Inputs and outputs of a product, and how many rows it has.
#[derive(Clone, Copy, Debug)]
pub struct Size {
    /// Rows.
    pub rows: usize,
    /// Width of a row of inputs.
    pub inputs: usize,
    /// Width of a row of outputs.
    pub outputs: usize,
    /// Outputs of the logical product this is a part of, which decide how its terms are grouped. Memory goes by
    /// [`outputs`](Self::outputs).
    pub together: usize,
}

impl Size {
    /// The size of a product of `[inputs, outputs]` from `x` to `out`. Fails unless both buffers hold as many rows.
    pub fn new(
        dtype: DType,
        [inputs, outputs]: [usize; 2],
        x: &Buffer,
        out: &Buffer,
    ) -> Result<Self> {
        let rows = TensorDesc::count_rows(dtype, inputs, x.byte_len())?;
        TensorDesc::new(dtype, [rows, outputs]).check_bytes(out.byte_len())?;
        Ok(Self {
            rows,
            inputs,
            outputs,
            together: outputs,
        })
    }

    /// Checks that kernels can address the product's inputs and outputs, and a matrix of `rows` rows of `bits` bits each,
    /// with 32-bit offsets, each up to a kernel's next block.
    pub fn check_offsets(&self, rows: usize, bits: Option<usize>) -> Result<()> {
        let ends = [
            (rows, bits),
            (self.rows, self.inputs.checked_mul(8)),
            (self.rows, self.outputs.checked_mul(8)),
        ];
        for (rows, bits) in ends {
            let end = rows
                .checked_next_multiple_of(64)
                .zip(bits)
                .and_then(|(rows, bits)| rows.checked_mul(bits));
            if end.is_none_or(|end| i32::try_from(end / 8).is_err()) {
                return Err(Error::capability(ProductError::Address));
            }
        }
        Ok(())
    }
}

/// `value`, as kernels take their sizes.
pub fn constant(value: usize) -> Result<i32> {
    i32::try_from(value).map_err(|_| Error::mismatch(SizeError::Constant { value }))
}

/// All of `buffer`.
pub fn view(buffer: &Buffer) -> View {
    View::from(Arc::clone(&buffer.0))
}

/// Copies a tensor to the device, with `padding` zero bytes after it.
pub fn copy(backend: &Backend, tensor: &TensorView<'_>, padding: usize) -> Result<View> {
    let bytes = tensor.bytes();
    let allocation = Allocation::new(backend, bytes.len() + padding)?;
    allocation.write(0, bytes)?;
    Ok(View::from(Arc::new(allocation)))
}

/// An unquantized matrix: an escaped one decoded on the host.
pub fn dense(backend: &Backend, tensors: &DenseTensors<'_>) -> Result<Matrix> {
    let [rows, cols] = tensors.shape();
    if rows == 0 || cols == 0 {
        return Err(Error::mismatch(MatrixError::Empty { rows, cols }));
    }
    let dtype = tensors.layout().dtype();
    let values = tensors.plain_bytes()?;
    let view = TensorView::new(TensorDesc::new(dtype, [rows, cols]), &values)?;
    Ok(Matrix(Kind::Dense(Unquantized {
        shape: Shape {
            rows,
            cols,
            scalar: Scalar::new(dtype)?,
        },
        weight: Weight::Plain(copy(backend, &view, 0)?),
    })))
}

/// A product of `[inputs, outputs]` with `matrix`, from `x` to `out`.
///
/// # Safety
///
/// `x` and `out` must hold the rows of `size`, and the matrix must not be a record's.
#[expect(clippy::too_many_arguments, reason = "one call's arguments")]
#[cfg_attr(
    not(any(feature = "quant-mlx", feature = "quant-fp")),
    expect(
        unused_variables,
        reason = "unquantized matrices have one kind of weights"
    )
)]
pub unsafe fn product(
    backend: &Backend,
    batch: &mut Batch,
    dtype: DType,
    arithmetic: WeightArithmetic,
    transposed: bool,
    matrix: &Matrix,
    x: View,
    out: View,
    size: Size,
) -> Result<()> {
    matrix.check_size(transposed, size)?;
    match &matrix.0 {
        Kind::Dense(matrix) => {
            // SAFETY: as for this function, and the size is checked.
            unsafe { dense_product(backend, batch, dtype, transposed, matrix, x, out, size) }
        }
        #[cfg(feature = "quant-mlx")]
        Kind::Quantized(matrix) => {
            // SAFETY: as for this function, and the size is checked.
            unsafe {
                affine::product(
                    backend, batch, dtype, arithmetic, transposed, matrix, x, out, size,
                )
            }
        }
        #[cfg(feature = "quant-fp")]
        Kind::Blocks(matrix) => {
            // SAFETY: as for this function, and the size is checked.
            unsafe {
                fp::product(
                    backend,
                    batch,
                    dtype,
                    arithmetic,
                    transposed,
                    matrix,
                    [x, out],
                    size,
                    fp::Form::Packed,
                )
            }
        }
    }
}

/// Each of `matrices` as its usage's product reads it, if any is decoded: quantized ones as [`affine::read_all`] gives them, others as
/// they are. `None`, recording and allocating nothing, if every one is read as it is.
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
    batch: &mut Batch,
    matrices: I,
) -> Result<Option<Vec<Read<'a, Matrix>>>>
where
    I: IntoIterator<Item = (&'a Matrix, Usage)>,
    I::IntoIter: Clone,
{
    #[cfg(feature = "quant-mlx")]
    {
        let matrices = matrices.into_iter();
        let quantized = (matrices.clone())
            .filter_map(|(matrix, usage)| matrix.quantized().map(|matrix| (matrix, usage)));
        let Some(read) = affine::read_all(backend, batch, quantized)? else {
            return Ok(None);
        };
        let mut read = read.into_iter();
        Ok(Some(
            matrices
                .map(
                    |(matrix, _)| match matrix.quantized().and_then(|_| read.next()) {
                        Some(Read::Decoded(decoded)) => Read::Decoded(Matrix::from(decoded)),
                        _ => Read::Stored(matrix),
                    },
                )
                .collect(),
        ))
    }
    #[cfg(not(feature = "quant-mlx"))]
    Ok(None)
}

/// Whether [`gathered`] takes rows of `x` in any order: of quantized matrices but small floats, unless their weights are rounded.
pub fn takes_any_rows<'a>(
    arithmetic: WeightArithmetic,
    mut matrices: impl Iterator<Item = &'a Matrix>,
) -> bool {
    arithmetic != WeightArithmetic::Rounded
        && matrices.all(|m| m.unquantized().is_err() && !m.is_blocks())
}

/// Whether [`gathered`] lists `a` and `b` in one launch: dense matrices of one shape, or matrices of small floats alike, on a device
/// that reads by address.
fn listable(backend: &Backend, a: &Matrix, b: &Matrix) -> bool {
    let dense = (a.dense().zip(b.dense()))
        .is_some_and(|(a, b)| a.shape == b.shape && a.escaped() == b.escaped());
    #[cfg(feature = "quant-fp")]
    let dense = dense || (a.blocks().zip(b.blocks())).is_some_and(|(a, b)| a.is_like(b));
    backend.kernels.read_addresses() && dense
}

/// Forward products with experts' matrices, whose rows are picks: with the kernels that MLX's gathers use. Each matrix has the next
/// of the rows, as many as its count. Row `i` of `out` is of row `rows[i]` of `x`.
///
/// # Safety
///
/// `x` must hold the rows that are named, and `out` one of `outputs` values for each. Unless [any rows](takes_any_rows) are taken,
/// those of a matrix must follow each other in `x`.
#[expect(clippy::too_many_arguments, reason = "one call's arguments")]
pub unsafe fn gathered(
    backend: &Backend,
    batch: &mut Batch,
    dtype: DType,
    arithmetic: WeightArithmetic,
    matrices: &[(&Matrix, usize)],
    (x, rows): (&View, &[usize]),
    out: &View,
    [inputs, outputs]: [usize; 2],
) -> Result<()> {
    let listable = |a: &Matrix, b: &Matrix| listable(backend, a, b);
    let mut at = 0;
    for alike in
        matrices.chunk_by(|(a, _), (b, _)| a.is_picked_with(b, arithmetic) || listable(a, b))
    {
        let count = alike.iter().map(|(_, count)| count).sum();
        if count == 0 {
            continue;
        }
        let taken = &rows[at..at + count];
        let size = Size {
            rows: count,
            inputs,
            outputs,
            together: outputs,
        };
        for (matrix, _) in alike {
            matrix.check_size(false, size)?;
        }
        // What these write, and nothing else.
        let out = out.clone().part(dtype, at * outputs, count * outputs);
        at += count;
        let (matrix, _) = alike[0];
        match &matrix.0 {
            Kind::Dense(_) => {
                let ends = [inputs, outputs];
                // SAFETY: as for this function: each matrix's rows follow each other, and the sizes are checked.
                if unsafe { listed(backend, batch, dtype, &[(alike, &out)], (x, taken), ends) }? {
                    continue;
                }
                // A launch a matrix, of its own rows.
                let mut own = 0;
                for &(matrix, count) in alike.iter().filter(|(_, count)| *count > 0) {
                    let matrix = matrix
                        .dense()
                        .ok_or_else(|| Error::capability(ProductError::Mixed))?;
                    let x = x.clone().skip(dtype, taken[own] * inputs);
                    let out = out.clone().part(dtype, own * outputs, count * outputs);
                    let size = Size {
                        rows: count,
                        ..size
                    };
                    // SAFETY: as for this function: the rows follow each other, and the size is checked.
                    unsafe { dense_product(backend, batch, dtype, false, matrix, x, out, size) }?;
                    own += count;
                }
            }
            #[cfg(feature = "quant-mlx")]
            Kind::Quantized(matrix) if arithmetic == WeightArithmetic::Rounded => {
                let x = x.clone().skip(dtype, taken[0] * inputs);
                // SAFETY: as for this function: the rows follow each other, and the size is checked.
                unsafe { affine::gathered(backend, batch, dtype, matrix, x, out, size) }?;
            }
            #[cfg(feature = "quant-mlx")]
            Kind::Quantized(_) => {
                let matrices: Vec<_> = alike
                    .iter()
                    .filter_map(|(matrix, count)| match &matrix.0 {
                        Kind::Quantized(matrix) => Some((matrix, *count)),
                        Kind::Dense(_) => None,
                        #[cfg(feature = "quant-fp")]
                        Kind::Blocks(_) => None,
                    })
                    .collect();
                let x = (x.clone(), taken);
                // SAFETY: as for this function: all that are alike are quantized, and the size is checked.
                unsafe {
                    affine::picked(backend, batch, dtype, arithmetic, &matrices, x, out, size)
                }?;
            }
            #[cfg(feature = "quant-fp")]
            Kind::Blocks(_) => {
                let rows = (x, taken);
                // SAFETY: as for this function: each matrix's rows follow each other, and the sizes are checked.
                unsafe {
                    fp::gathered(backend, batch, dtype, arithmetic, alike, rows, &out, size)
                }?;
            }
        }
    }
    Ok(())
}

/// Two [`gathered`] products of the same rows into `outs`, in one launch where [`listed`] can.
///
/// # Safety
///
/// As for [`gathered`], for each.
#[expect(clippy::too_many_arguments, reason = "one call's arguments")]
pub unsafe fn gathered_both(
    backend: &Backend,
    batch: &mut Batch,
    dtype: DType,
    arithmetic: [WeightArithmetic; 2],
    matrices: [&[(&Matrix, usize)]; 2],
    (x, rows): (&View, &[usize]),
    outs: [&View; 2],
    ends: [usize; 2],
) -> Result<()> {
    let products = [(matrices[0], outs[0]), (matrices[1], outs[1])];
    // SAFETY: as for this function.
    if unsafe { listed(backend, batch, dtype, &products, (x, rows), ends) }? {
        return Ok(());
    }
    // One packing of the rows for both.
    #[cfg(feature = "quant-fp")]
    if !arithmetic.contains(&WeightArithmetic::Rounded)
        // SAFETY: as for this function.
        && unsafe { fp::listed(backend, batch, dtype, &products, (x, rows), ends) }?
    {
        return Ok(());
    }
    for ((matrices, out), arithmetic) in products.into_iter().zip(arithmetic) {
        // SAFETY: as for this function.
        unsafe {
            gathered(
                backend,
                batch,
                dtype,
                arithmetic,
                matrices,
                (x, rows),
                out,
                ends,
            )
        }?;
    }
    Ok(())
}

/// Products of rows that take turns with `matrices`, in one launch. Records nothing, and returns `false`, if no kernel does that.
///
/// # Safety
///
/// `x` and `out` must hold the rows of `size`, and the matrices must not be records'.
#[expect(clippy::too_many_arguments, reason = "one call's arguments")]
#[cfg_attr(
    not(any(feature = "quant-mlx", feature = "quant-fp")),
    expect(
        unused_variables,
        clippy::needless_pass_by_value,
        clippy::unnecessary_wraps,
        reason = "no kernel does it for unquantized matrices"
    )
)]
#[cfg_attr(
    all(feature = "quant-fp", not(feature = "quant-mlx")),
    expect(
        clippy::needless_pass_by_value,
        reason = "small floats' products take the views as they are"
    )
)]
pub unsafe fn turns(
    backend: &Backend,
    batch: &mut Batch,
    dtype: DType,
    arithmetic: WeightArithmetic,
    transposed: bool,
    matrices: &[Matrix],
    views: [View; 2],
    size: Size,
) -> Result<bool> {
    #[cfg(feature = "quant-fp")]
    if !transposed && arithmetic != WeightArithmetic::Rounded {
        for matrix in matrices {
            matrix.check_size(transposed, size)?;
        }
        // SAFETY: as for this function, and the size is checked.
        if unsafe { fp::turns(backend, batch, dtype, matrices, &views, size) }? {
            return Ok(true);
        }
    }
    #[cfg(feature = "quant-mlx")]
    if arithmetic == WeightArithmetic::Stored {
        for matrix in matrices {
            matrix.check_size(transposed, size)?;
        }
        let quantized: Option<Vec<_>> = matrices.iter().map(Matrix::quantized).collect();
        if let Some(quantized) = quantized.filter(|all| all.iter().all(|m| all[0].is_like(m))) {
            // SAFETY: as for this function, and the size is checked.
            return unsafe {
                affine::turns(backend, batch, dtype, transposed, &quantized, views, size)
            };
        }
    }
    Ok(false)
}

/// The product `x · matrixᵀ` of a matrix of `[outputs, inputs]`, whose terms are added in the order of MLX's product with the
/// matrix stored by inputs.
///
/// # Safety
///
/// `x` and `out` must hold the rows of `size`, and the matrix its values, all of whose offsets fit.
pub unsafe fn by_inputs(
    backend: &Backend,
    batch: &mut Batch,
    scalar: Scalar,
    [matrix, x, out]: [View; 3],
    size: Size,
) -> Result<()> {
    let shape = Shape {
        rows: size.inputs,
        cols: size.outputs,
        scalar,
    };
    let chosen = shape.launch(Family::Exchanged, true, size);
    let arguments = vector_arguments(matrix, x, out, size, size.inputs)?;
    // SAFETY: as for this function, and the kernel reads the matrix by outputs. Unused arguments are as for `dense_product`.
    unsafe { launch(backend, batch, &chosen, arguments) }
}

/// The product `x · matrixᵀ` of a matrix of `[outputs, inputs]`, row by row.
///
/// # Safety
///
/// `x` and `out` must hold the rows of `size`, and the matrix its values, all of whose offsets fit.
pub unsafe fn by_outputs(
    backend: &Backend,
    batch: &mut Batch,
    scalar: Scalar,
    [matrix, x, out]: [View; 3],
    size: Size,
) -> Result<()> {
    let shape = Shape {
        rows: size.outputs,
        cols: size.inputs,
        scalar,
    };
    // SAFETY: as for this function.
    unsafe { forward_rows(backend, batch, &shape, [matrix, x, out], size, size.inputs) }
}

/// A product as [`by_inputs`] has it, of an unquantized matrix, and an ordinary one of any other.
#[cfg_attr(
    not(any(feature = "quant-mlx", feature = "quant-fp")),
    expect(
        unused_variables,
        reason = "unquantized matrices have one kind of weights"
    )
)]
pub fn exchanged(
    backend: &Backend,
    batch: &mut Batch,
    dtype: DType,
    arithmetic: WeightArithmetic,
    matrix: &Matrix,
    x: &Buffer,
    out: &Buffer,
) -> Result<()> {
    match &matrix.0 {
        Kind::Dense(dense) => {
            let Shape { rows, cols, scalar } = dense.shape;
            check_dense(scalar, dtype)?;
            let size = Size::new(dtype, [cols, rows], x, out)?;
            size.check_offsets(rows, cols.checked_mul(8))?;
            let views = [dense.plain(backend, batch)?, view(x), view(out)];
            // SAFETY: the buffers hold the rows of `size`, whose offsets are checked.
            unsafe { by_inputs(backend, batch, scalar, views, size) }
        }
        #[cfg(feature = "quant-mlx")]
        Kind::Quantized(_) => {
            whole_product(backend, batch, dtype, arithmetic, false, matrix, x, out)
        }
        #[cfg(feature = "quant-fp")]
        Kind::Blocks(_) => whole_product(backend, batch, dtype, arithmetic, false, matrix, x, out),
    }
}

/// The arguments of a vector kernel, for a matrix whose rows are `stride` values apart.
pub fn vector_arguments(
    matrix: View,
    x: View,
    out: View,
    size: Size,
    stride: usize,
) -> Result<Arguments> {
    let (inputs, outputs) = (constant(size.inputs)?, constant(size.outputs)?);
    Ok(Arguments::default()
        .buffer(0, matrix, Use::Read)
        .buffer(1, x, Use::Read)
        .buffer(3, out, Use::Write)
        .constant(4, inputs.to_ne_bytes())
        .constant(5, outputs.to_ne_bytes())
        .constant(6, constant(stride)?.to_ne_bytes())
        // Each row is a batch of its own, with the same matrix.
        .constant(11, i64::from(inputs).to_ne_bytes())
        .constant(12, 0_i64.to_ne_bytes()))
}

/// Both kinds of weight arithmetic give the same product.
///
/// # Safety
///
/// `x` and `out` must hold the rows of `size`, which must fit the matrix.
#[expect(clippy::too_many_arguments, reason = "one call's arguments")]
unsafe fn dense_product(
    backend: &Backend,
    batch: &mut Batch,
    dtype: DType,
    transposed: bool,
    matrix: &Unquantized,
    x: View,
    out: View,
    size: Size,
) -> Result<()> {
    let Shape { rows, cols, scalar } = matrix.shape;
    check_dense(scalar, dtype)?;
    size.check_offsets(rows, cols.checked_mul(8))?;
    match (&matrix.weight, transposed) {
        (Weight::Plain(weight), false) => {
            let views = [weight.clone(), x, out];
            // SAFETY: as for this function.
            return unsafe { forward_rows(backend, batch, &matrix.shape, views, size, cols) };
        }
        (Weight::Escaped(_), false)
            if backend.decode_from.is_some_and(|from| size.rows >= from) =>
        {
            let views = [matrix.plain(backend, batch)?, x, out];
            // SAFETY: as for this function, the matrix decoded.
            return unsafe { forward_rows(backend, batch, &matrix.shape, views, size, cols) };
        }
        (Weight::Escaped(parts), false) => {
            // SAFETY: as for this function.
            return unsafe {
                escaped::forward(backend, batch, &matrix.shape, parts, [x, out], size)
            };
        }
        (_, true) => {}
    }
    let chosen = matrix.shape.launch(Family::Vector, transposed, size);
    let arguments = vector_arguments(matrix.plain(backend, batch)?, x, out, size, cols)?;
    // SAFETY: the matrix holds `rows × cols` values, `x` and `out` hold the rows of `size`, which fits the matrix, the kernel
    // writes `out` alone, and its arguments without an index here are for batches and sums that this instance doesn't have.
    unsafe { launch(backend, batch, &chosen, arguments) }
}

/// Fails unless products with an unquantized matrix of type `scalar` take activations of type `dtype`.
fn check_dense(scalar: Scalar, dtype: DType) -> Result<()> {
    if Scalar::new(dtype)? == scalar {
        Ok(())
    } else {
        Err(Error::capability(ProductError::Types {
            weights: scalar.dtype(),
            activations: dtype,
        }))
    }
}

/// A product whose `x` and `out` are whole buffers.
#[expect(clippy::too_many_arguments, reason = "one call's arguments")]
pub fn whole_product(
    backend: &Backend,
    batch: &mut Batch,
    dtype: DType,
    arithmetic: WeightArithmetic,
    transposed: bool,
    matrix: &Matrix,
    x: &Buffer,
    out: &Buffer,
) -> Result<()> {
    let [rows, cols] = matrix.shape();
    let ends = if transposed {
        [rows, cols]
    } else {
        [cols, rows]
    };
    let size = Size::new(dtype, ends, x, out)?;
    let (x, out) = (view(x), view(out));
    // SAFETY: `size` is what both hold, and matrices of records don't leave this crate.
    unsafe {
        product(
            backend, batch, dtype, arithmetic, transposed, matrix, x, out, size,
        )
    }
}

/// Products of groups that take turns, a matrix a group, as [`GroupedLinear`](rheon_layers::base::GroupedLinear) says, `T(x ·
/// matrixᵀ)` or, if `transposed`, `T(x · matrix)`, as
/// [`GroupedLinearTransposed`](rheon_layers::base::GroupedLinearTransposed) says: in one launch where a kernel does that, else a
/// launch a group, of the group's rows, which for several rows are swapped to follow each other first, and their products swapped
/// back.
#[expect(clippy::too_many_arguments, reason = "one call's arguments")]
pub fn grouped(
    backend: &Backend,
    batch: &mut Batch,
    dtype: DType,
    arithmetic: WeightArithmetic,
    transposed: bool,
    matrices: &[Matrix],
    x: &Buffer,
    out: &Buffer,
) -> Result<()> {
    let Some(first) = matrices.first() else {
        return Err(Error::mismatch(MatrixError::EmptyGroup));
    };
    let [rows, cols] = first.shape();
    if let Some(other) = matrices.iter().find(|m| m.shape() != [rows, cols]) {
        return Err(Error::mismatch(MatrixError::Group {
            expected: [rows, cols],
            actual: other.shape(),
        }));
    }
    let [inputs, outputs] = if transposed {
        [rows, cols]
    } else {
        [cols, rows]
    };
    let groups = matrices.len();

    // A row of each group is a row here.
    let size = Size::new(dtype, [inputs, outputs], x, out)?;
    if !size.rows.is_multiple_of(groups) {
        return Err(Error::mismatch(MatrixError::GroupRows {
            rows: size.rows,
            inputs,
            groups,
        }));
    }
    let views = [view(x), view(out)];
    // SAFETY: `size` is what both hold, and matrices of records don't leave this crate.
    if unsafe {
        turns(
            backend,
            batch,
            dtype,
            arithmetic,
            transposed,
            matrices,
            views.clone(),
            size,
        )
    }? {
        return Ok(());
    }

    let [x, out] = views;
    let rows = size.rows / groups;
    let scratch = |width| {
        Ok::<_, Error>(view(
            &backend.alloc_unset(&TensorDesc::new(dtype, [size.rows, width]))?,
        ))
    };
    batch.atomically(|batch| {
        // A group's rows follow each other.
        let (by_group, products) = if rows == 1 {
            (x, out.clone())
        } else {
            let by_group = scratch(inputs)?;
            // SAFETY: both hold `rows` rows of groups.
            unsafe {
                swap(
                    backend,
                    batch,
                    dtype,
                    [rows, groups, inputs],
                    x,
                    by_group.clone(),
                )
            }?;
            (by_group, scratch(outputs)?)
        };

        let size = Size { rows, ..size };
        for (group, matrix) in matrices.iter().enumerate() {
            let part = |of: &View, width: usize| {
                of.clone().part(dtype, group * rows * width, rows * width)
            };
            let (x, products) = (part(&by_group, inputs), part(&products, outputs));
            // SAFETY: the views hold the group's rows, and the matrix isn't a record's.
            unsafe {
                product(
                    backend, batch, dtype, arithmetic, transposed, matrix, x, products, size,
                )
            }?;
        }

        if rows > 1 {
            // SAFETY: both hold `rows` rows of groups.
            unsafe {
                swap(
                    backend,
                    batch,
                    dtype,
                    [groups, rows, outputs],
                    products,
                    out,
                )
            }?;
        }
        Ok(())
    })
}

/// Records `[a, b, width]` values as `[b, a, width]`.
///
/// # Safety
///
/// Both views must hold them.
unsafe fn swap(
    backend: &Backend,
    batch: &mut Batch,
    dtype: DType,
    [a, b, width]: [usize; 3],
    from: View,
    to: View,
) -> Result<()> {
    let scalar = Scalar::new(dtype)?;
    let launched = Launch {
        kernel: Kernel::new(Family::Elementwise, "swap_rows", &[scalar.to_string()]),
        grid: Grid::Threads([width, b, a]),
        group: [width.min(32), 1, 1],
    };
    let buffers = [(from, Use::Read), (to, Use::Write)];
    let arguments = Arguments::in_order(buffers, [constant(width)?]);
    // SAFETY: as for this function.
    unsafe { launch(backend, batch, &launched, arguments) }
}

/// Records `to`'s rows of `width` values: row `rows[r]` of `from` for each `r`.
///
/// # Safety
///
/// `from` must hold each row named, and `to` a row for each.
pub unsafe fn take_rows(
    backend: &Backend,
    batch: &mut Batch,
    scalar: Scalar,
    width: usize,
    (from, rows): (View, &[usize]),
    to: View,
) -> Result<()> {
    let table: Result<Vec<_>> = rows
        .iter()
        .map(|&row| constant(row).map(i32::to_ne_bytes))
        .collect();
    let arguments = Arguments::default()
        .buffer(0, from, Use::Read)
        .table(backend, 1, table?.concat())?
        .buffer(2, to, Use::Write)
        .constant(3, constant(width)?.to_ne_bytes());
    let kinds = [scalar, scalar].map(|scalar| scalar.to_string());
    let take = Kernel::new(Family::Elementwise, "embed_dense", &kinds);
    // SAFETY: as for this function.
    unsafe { values(backend, batch, take, [width, rows.len()], arguments) }
}

/// Rows that a SIMD group's products read the weights once for.
const ROWS: usize = 8;

/// SIMD groups of a product of [`summed`].
const SUMMED: usize = 8;

/// The index of the function constant that says [`summed`] adds a bias.
const SUMMED_BIASED: usize = 340;

/// Whether every buffer starts on 16 bytes, so that kernels may read eight values at once.
pub fn aligned(buffers: &[&Buffer]) -> usize {
    usize::from(
        buffers
            .iter()
            .all(|buffer| view(buffer).offset().is_multiple_of(16)),
    )
}

/// Rows of a tile of `rows`, and the power of two that its kernel is made for.
pub fn tile(rows: usize) -> (usize, String) {
    let tile = rows.clamp(1, ROWS);
    (tile, tile.next_power_of_two().to_string())
}

/// Records `out = O(x · matrixᵀ + bias)` for `rows` rows of `x`: `matrix` is `[outputs, inputs]` of `W`, `x` of `T`, `out` of `O`, the
/// bias `f32`, one an output; sums in `f32`, rounded once.
///
/// # Safety
///
/// The buffers must hold what they are for.
#[expect(clippy::too_many_arguments, reason = "the operands of a product")]
pub unsafe fn summed(
    backend: &Backend,
    batch: &mut Batch,
    [w, t, o]: [Scalar; 3],
    [inputs, outputs, rows]: [usize; 3],
    matrix: View,
    bias: Option<&Buffer>,
    x: &Buffer,
    out: &Buffer,
) -> Result<()> {
    if rows == 0 || outputs == 0 {
        return Ok(());
    }
    // Kernels count a row's inputs, and one step of a product past them, in 31 bits.
    constant(inputs + 256 * SUMMED)?;
    let (tile, made) = tile(rows);
    let chosen = Launch {
        kernel: Kernel::new(
            Family::Elementwise,
            "summed",
            &[w.to_string(), t.to_string(), o.to_string(), made],
        )
        .with_constants(&[(SUMMED_BIASED, bias.is_some())]),
        grid: Grid::Groups([outputs, rows.div_ceil(tile), 1]),
        group: [SUMMED * 32, 1, 1],
    };
    let aligned = usize::from(matrix.offset().is_multiple_of(16)) & aligned(&[x]);
    let buffers = [
        (matrix, Use::Read),
        (view(x), Use::Read),
        (view(out), Use::Write),
    ];
    let sizes = [inputs, outputs, rows, aligned].map(constant);
    let [inputs, outputs, rows, aligned] = sizes;
    let mut arguments = Arguments::in_order(buffers, [inputs?, outputs?, rows?, aligned?]);
    if let Some(bias) = bias {
        arguments = arguments.buffer(7, view(bias), Use::Read);
    }
    // SAFETY: as for this function.
    unsafe { launch(backend, batch, &chosen, arguments) }
}

/// Records `out = x · matrixᵀ` in `f32`, unrounded, for rows `x` of `dtype`: a row's bits are the same whatever the rows beside it.
pub fn wide(
    backend: &Backend,
    batch: &mut Batch,
    dtype: DType,
    matrix: &Matrix,
    x: &Buffer,
    out: &Buffer,
) -> Result<()> {
    let scalar = Scalar::new(dtype)?;
    let [outputs, inputs] = matrix.shape();
    let rows = TensorDesc::count_rows(dtype, inputs, x.byte_len())?;
    TensorDesc::new(DType::F32, [rows, outputs]).check_bytes(out.byte_len())?;
    #[cfg_attr(
        not(any(feature = "quant-mlx", feature = "quant-fp")),
        expect(
            clippy::infallible_destructuring_match,
            reason = "the formats' features add other kinds"
        )
    )]
    let dense = match &matrix.0 {
        Kind::Dense(dense) => dense,
        #[cfg(feature = "quant-mlx")]
        Kind::Quantized(_) => return Err(Error::capability(ProductError::Wide)),
        #[cfg(feature = "quant-fp")]
        Kind::Blocks(_) => return Err(Error::capability(ProductError::Wide)),
    };
    let (sizes, weight) = ([inputs, outputs, rows], dense.plain(backend, batch)?);
    // SAFETY: the sizes are checked, and the matrix holds its weights.
    unsafe {
        summed(
            backend,
            batch,
            [dense.shape.scalar, scalar, Scalar::F32],
            sizes,
            weight,
            None,
            x,
            out,
        )
    }
}

/// Records `out = T(x · matrixᵀ + bias)`, the `f32` bias added before the one rounding.
#[expect(clippy::too_many_arguments, reason = "the operands of a product")]
pub fn biased(
    backend: &Backend,
    batch: &mut Batch,
    dtype: DType,
    arithmetic: WeightArithmetic,
    matrix: &Matrix,
    bias: &Buffer,
    x: &Buffer,
    out: &Buffer,
) -> Result<()> {
    let scalar = Scalar::new(dtype)?;
    let [outputs, inputs] = matrix.shape();
    let rows = TensorDesc::count_rows(dtype, inputs, x.byte_len())?;
    TensorDesc::new(dtype, [rows, outputs]).check_bytes(out.byte_len())?;
    TensorDesc::new(DType::F32, [outputs]).check_bytes(bias.byte_len())?;
    match &matrix.0 {
        Kind::Dense(dense) => {
            // Dense weights give the same product with either arithmetic.
            let _ = arithmetic;
            if dense.shape.scalar != scalar {
                return Err(Error::capability(ProductError::Types {
                    weights: dense.shape.scalar.dtype(),
                    activations: scalar.dtype(),
                }));
            }
            let (sizes, weight) = ([inputs, outputs, rows], dense.plain(backend, batch)?);
            // SAFETY: the sizes are checked, and the matrix holds its weights.
            unsafe {
                summed(
                    backend,
                    batch,
                    [scalar; 3],
                    sizes,
                    weight,
                    Some(bias),
                    x,
                    out,
                )
            }
        }
        #[cfg(feature = "quant-mlx")]
        Kind::Quantized(quantized) => {
            let views = [view(bias), view(x), view(out)];
            // SAFETY: the sizes are checked.
            unsafe { affine::biased(backend, batch, dtype, arithmetic, quantized, views, rows) }
        }
        #[cfg(feature = "quant-fp")]
        Kind::Blocks(_) => Err(Error::capability(ProductError::Bias)),
    }
}

/// Records `launch`.
///
/// # Safety
///
/// As for [`Dispatch::new`].
pub unsafe fn launch(
    backend: &Backend,
    batch: &mut Batch,
    launch: &Launch,
    arguments: Arguments,
) -> Result<()> {
    let pipeline = backend.kernels.get(launch.kernel.clone())?;
    // SAFETY: as for this function.
    let dispatch = unsafe { Dispatch::new(pipeline, arguments, launch.grid, launch.group) }?;
    record(backend, batch, dispatch.labelled(launch.kernel.template()));
    Ok(())
}

/// Records `dispatch`, in a command buffer of its own if launches are [apart](Backend::with_launches_apart).
fn record(backend: &Backend, batch: &mut Batch, dispatch: Dispatch) {
    batch.steps.push(Step::Run(Command::Dispatch(dispatch)));
    if backend.apart {
        batch.steps.push(Step::Cut);
    }
}

/// Records a launch of a kernel with a thread per value of `grid`.
///
/// # Safety
///
/// As for [`launch`].
pub unsafe fn values(
    backend: &Backend,
    batch: &mut Batch,
    kernel: Kernel,
    grid: [usize; 2],
    arguments: Arguments,
) -> Result<()> {
    let launched = Launch {
        kernel,
        grid: Grid::Threads([grid[0], grid[1], 1]),
        group: [grid[0].min(32), 1, 1],
    };
    // SAFETY: as for this function.
    unsafe { launch(backend, batch, &launched, arguments) }
}

/// Records a copy of `count` values as another type.
///
/// # Safety
///
/// Both buffers must hold that many.
pub unsafe fn convert(
    backend: &Backend,
    batch: &mut Batch,
    kinds: [Scalar; 2],
    count: usize,
    [x, out]: [View; 2],
) -> Result<()> {
    let kernel = Kernel::new(
        Family::Elementwise,
        "convert",
        &kinds.map(|kind| kind.to_string()),
    );
    let arguments = Arguments::in_order([(x, Use::Read), (out, Use::Write)], []);
    // SAFETY: the kernel uses one value of each buffer per thread.
    unsafe { values(backend, batch, kernel, [count, 1], arguments) }
}

/// The rows of `parts`, `width` values of `dtype` each, next to each other: the one part there is, two that follow each other in memory,
/// or else their copies into a new buffer.
///
/// # Safety
///
/// Each part's buffer must hold its rows.
pub unsafe fn together(
    backend: &Backend,
    batch: &mut Batch,
    dtype: DType,
    width: usize,
    parts: &[CacheRows<'_, Backend>],
) -> Result<View> {
    let bytes = width * dtype.size_bytes();
    let rows =
        |part: &CacheRows<'_, Backend>| view(part.buffer).skip(DType::U8, part.start * bytes);
    let held: Vec<_> = parts.iter().filter(|part| part.rows > 0).collect();
    match &held[..] {
        [only] => return Ok(rows(only)),
        [first, second] => {
            let [len, more] = [first, second].map(|part| part.rows * bytes);
            if let Some(both) = rows(first).joined(len, &rows(second), more) {
                return Ok(both);
            }
        }
        _ => {}
    }
    let total: usize = held.iter().map(|part| part.rows).sum();
    let all = Buffer(Arc::new(Allocation::new(backend, total * bytes)?));
    copy_rows_by_kernel(backend, batch, bytes, parts, &all)?;
    Ok(view(&all))
}

/// Records a copy of `count` values as another type, from those of `x` that start at the index that the first 32-bit word of `place`
/// holds when the work runs. Those past the first `limit` of `x` are zero.
///
/// # Safety
///
/// `x` must hold `limit` values, `out` `count`, and `place` a word.
pub unsafe fn convert_placed(
    backend: &Backend,
    batch: &mut Batch,
    kinds: [Scalar; 2],
    [count, limit]: [usize; 2],
    [x, place, out]: [View; 3],
) -> Result<()> {
    let limit = i32::try_from(limit).map_err(|_| Error::mismatch(SizeError::Limit { limit }))?;
    let kernel = Kernel::new(
        Family::Elementwise,
        "convert_placed",
        &kinds.map(|kind| kind.to_string()),
    );
    let buffers = [(x, Use::Read), (place, Use::Read), (out, Use::Write)];
    let arguments = Arguments::in_order(buffers, [limit]);
    // SAFETY: the kernel writes one value of `out` per thread, reads `place`'s first word, and `x` within `limit`.
    unsafe { values(backend, batch, kernel, [count, 1], arguments) }
}

/// Records the sum of `parts` partial products of `[rows, outputs]` values.
///
/// # Safety
///
/// `sums` must hold the parts, in `f32`, and `out` the outputs.
pub unsafe fn add_parts(
    backend: &Backend,
    batch: &mut Batch,
    scalar: Scalar,
    parts: usize,
    [rows, outputs]: [usize; 2],
    [sums, out]: [View; 2],
) -> Result<()> {
    let kinds = [Scalar::F32, scalar].map(|scalar| scalar.to_string());
    let sum = Launch {
        kernel: Kernel::new(Family::SplitSum, "gemm_splitk_accum", &kinds),
        grid: Grid::Threads([outputs, rows, 1]),
        group: [outputs.min(32), 1, 1],
    };
    let buffers = [(sums, Use::Read), (out, Use::Write)];
    let constants = [parts, rows * outputs, outputs].map(constant);
    let [parts, stride, outputs] = constants;
    let arguments = Arguments::in_order(buffers, [parts?, stride?, outputs?]);
    // SAFETY: the kernel reads a value of every part and writes one, per thread.
    unsafe { launch(backend, batch, &sum, arguments) }
}

/// The function constant that has an embedding check tokens that the device wrote, and where it takes its flag and their limit.
const WRITTEN_TOKENS: usize = 300;
const TOKEN_FLAG: usize = 8;
const TOKEN_LIMIT: usize = 9;

/// Records an embedding of `tokens` from a matrix of `[rows, cols]`, by the launch that `arguments` gives for tokens and their
/// count. Tokens that the host wrote are checked, and copied, before the work; those that the device wrote, by the kernel.
///
/// # Safety
///
/// As for [`Dispatch::new`], given that the kernel reads row `token` of the matrix for each token below `rows`, and with the
/// function constant [`WRITTEN_TOKENS`], a token not below `rows` as row 0, raising the flag at [`TOKEN_FLAG`].
#[expect(clippy::too_many_arguments, reason = "one call's arguments")]
pub unsafe fn embedding(
    backend: &Backend,
    batch: &mut Batch,
    dtype: DType,
    [rows, cols]: [usize; 2],
    kernel: Kernel,
    (tokens, written): (&Buffer, bool),
    out: &Buffer,
    arguments: impl FnOnce(View, View, i32) -> Arguments,
) -> Result<()> {
    let count = TensorDesc::count_rows(DType::U32, 1, tokens.byte_len())?;
    TensorDesc::new(dtype, [count, cols]).check_bytes(out.byte_len())?;
    let (grid, group) = (Grid::Threads([cols, count, 1]), [cols.min(32), 1, 1]);
    if written {
        let arguments = arguments(view(tokens), view(out), constant(cols)?)
            .flag(backend, TOKEN_FLAG, ValidationError::Token)?
            .constant(TOKEN_LIMIT, constant(rows)?.to_ne_bytes());
        let launch = Launch {
            kernel: kernel.with_constants(&[(WRITTEN_TOKENS, true)]),
            grid,
            group,
        };
        // SAFETY: as for this function; the kernel reads a token out of range as row 0, and its flag fails the batch.
        return unsafe { self::launch(backend, batch, &launch, arguments) };
    }
    let checked = Arc::new(Allocation::new(backend, tokens.byte_len())?);
    let arguments = arguments(View::from(Arc::clone(&checked)), view(out), constant(cols)?);
    let label = kernel.template();
    let pipeline = backend.kernels.get(kernel)?;
    // SAFETY: as for this function; the check comes first, and fails the batch unless every token is in range.
    let dispatch = unsafe { Dispatch::new(pipeline, arguments, grid, group) }?;
    batch.steps.push(Step::Check(Check::new(
        Arc::clone(&tokens.0),
        checked,
        rows,
    )));
    record(backend, batch, dispatch.labelled(label));
    Ok(())
}

/// An embedding from a matrix of either kind.
pub fn embed_rows(
    backend: &Backend,
    batch: &mut Batch,
    dtype: DType,
    matrix: &Matrix,
    tokens: (&Buffer, bool),
    out: &Buffer,
) -> Result<()> {
    match &matrix.0 {
        Kind::Dense(dense) => {
            let (weight, shape) = (dense.plain(backend, batch)?, dense.shape);
            let kernel = Kernel::new(
                Family::Elementwise,
                "embed_dense",
                &[shape.scalar, Scalar::new(dtype)?].map(|scalar| scalar.to_string()),
            );
            let arguments = |tokens, out, width| {
                Arguments::in_order(
                    [
                        (weight.clone(), Use::Read),
                        (tokens, Use::Read),
                        (out, Use::Write),
                    ],
                    [width],
                )
            };
            let shape = [shape.rows, shape.cols];
            // SAFETY: the kernel reads row `token` of the matrix, and writes the rows of `out`, whose size is checked.
            unsafe { embedding(backend, batch, dtype, shape, kernel, tokens, out, arguments) }
        }
        #[cfg(feature = "quant-mlx")]
        Kind::Quantized(matrix) => affine::embed(backend, batch, dtype, matrix, tokens, out),
        #[cfg(feature = "quant-fp")]
        Kind::Blocks(_) => Err(Error::capability(ProductError::Embedding)),
    }
}

/// Bytes of the narrowest element whose rows are copied.
const ELEMENT: usize = 2;

/// Each part of `from`, rows `width` bytes wide, that has rows: its buffer, where its bytes start there and in `out`, and how many
/// there are. They must fill the `out` bytes they are copied to.
fn copied_parts<'a>(
    width: usize,
    from: &[CacheRows<'a, Backend>],
    out: usize,
) -> Result<Vec<(&'a Buffer, usize, usize, usize)>> {
    if !width.is_multiple_of(ELEMENT) {
        return Err(Error::capability(SizeError::Width { width }));
    }
    let mut parts = Vec::with_capacity(from.len());
    let mut at = 0_usize;
    for rows in from.iter().filter(|rows| rows.rows > 0) {
        let held = rows.buffer.byte_len();
        let range = rows
            .start
            .checked_mul(width)
            .zip(rows.rows.checked_mul(width));
        let range =
            range.filter(|(start, len)| start.checked_add(*len).is_some_and(|end| end <= held));
        let (start, len) = range.ok_or_else(|| {
            Error::mismatch(SizeError::Range {
                start: rows.start,
                rows: rows.rows,
                width,
                held,
            })
        })?;
        parts.push((rows.buffer, start, at, len));
        at = at.saturating_add(len);
    }
    if at != out {
        return Err(Error::mismatch(SizeError::Copy {
            actual: at,
            expected: out,
        }));
    }
    Ok(parts)
}

/// Records [`CopyRows::copy_rows`] by a kernel, which stays in the compute encoder where a blit would end it: whole words a thread
/// where rows have them, 2-byte elements otherwise.
pub fn copy_rows_by_kernel(
    backend: &Backend,
    batch: &mut Batch,
    width: usize,
    from: &[CacheRows<'_, Backend>],
    out: &Buffer,
) -> Result<()> {
    let parts = copied_parts(width, from, out.byte_len())?;
    let (kind, size) = if width.is_multiple_of(WORD) {
        ("uint", WORD)
    } else {
        ("ushort", ELEMENT)
    };
    let kernel = Kernel::new(Family::Elementwise, "convert", &[kind.into(), kind.into()]);
    let pieces = parts.into_iter().flat_map(|(buffer, from_at, to_at, len)| {
        let pieces = pieces(len, MOST_THREADS * size);
        pieces.map(move |(at, len)| (buffer, from_at + at, to_at + at, len))
    });
    for (buffer, from_at, to_at, len) in pieces {
        // Each copy's own bytes, so that copies of other bytes run together.
        let from = view(buffer).part(DType::U8, from_at, len);
        let to = view(out).part(DType::U8, to_at, len);
        let arguments = Arguments::in_order([(from, Use::Read), (to, Use::Write)], []);
        // SAFETY: both hold `len` bytes from there, which are checked, and the kernel copies one element a thread, as they are.
        unsafe { values(backend, batch, kernel.clone(), [len / size, 1], arguments) }?;
    }
    Ok(())
}

/// Threads that a launch's grid has at most along a side: kernels count them in 32 bits.
const MOST_THREADS: usize = u32::MAX as usize;

/// `len` bytes in pieces of at most `most`, in order: where each starts, and its bytes.
fn pieces(len: usize, most: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..len)
        .step_by(most)
        .map(move |at| (at, most.min(len - at)))
}

/// Of rows of whole 2-byte elements: rows of whole words by blits, others by [`copy_rows_by_kernel`].
impl CopyRows for Backend {
    fn copies(&self, width: usize) -> bool {
        width.is_multiple_of(ELEMENT)
    }

    fn copy_indexed(
        &self,
        batch: &mut Batch,
        width: usize,
        source: &Buffer,
        indices: &[usize],
        out: &mut Buffer,
    ) -> Result<()> {
        rheon_gpu_backward::moe::copy_indexed(self, batch, width, source, indices, out)
    }

    fn copy_rows(
        &self,
        batch: &mut Batch,
        width: usize,
        from: &[CacheRows<'_, Self>],
        out: &mut Buffer,
    ) -> Result<()> {
        // Metal's blits copy whole words.
        if !width.is_multiple_of(WORD) {
            return copy_rows_by_kernel(self, batch, width, from, out);
        }
        let parts = copied_parts(width, from, out.byte_len())?;
        let copies = parts.into_iter().map(|(buffer, from_at, to_at, len)| {
            Step::Run(Command::Copy {
                from: Arc::clone(&buffer.0),
                from_at,
                to: Arc::clone(&out.0),
                to_at,
                len,
            })
        });
        batch.steps.extend(copies);
        Ok(())
    }
}

/// A kernel and how it is launched.
#[derive(Debug, PartialEq, Eq)]
pub struct Launch {
    /// The kernel.
    pub kernel: Kernel,
    /// Its size.
    pub grid: Grid,
    /// Size of a threadgroup.
    pub group: [usize; 3],
}

impl Shape {
    /// The kernel that MLX picks for one row of the logical product, for the rows of `size`.
    pub fn launch(&self, family: Family, transposed: bool, size: Size) -> Launch {
        let Size {
            rows,
            inputs,
            outputs,
            together,
        } = size;
        let (template, blocks, per_group) = if transposed {
            // Outputs that a thread has, or one if there are fewer.
            let tile = if outputs < 4 { 1 } else { 4 };
            let (sm, sn) = if inputs >= 8192 && together >= 2048 {
                (4, 8)
            } else {
                (8, 4)
            };
            let bn = match together {
                2048.. => 16,
                512.. => 4,
                _ => 2,
            };
            ("gemv_t", [1, bn, sm, sn, 4, tile], bn * sn * tile)
        } else {
            let (blocks, per_group) = forward_blocks(size);
            ("gemv", blocks, per_group)
        };
        let [bm, bn, ..] = blocks;
        let mut arguments = vec![self.scalar.to_string()];
        arguments.extend(blocks.map(|block| block.to_string()));
        // Neither an irregular batch, nor added to something.
        arguments.extend([false; 2].map(|flag| flag.to_string()));
        Launch {
            kernel: Kernel::new(family, template, &arguments),
            grid: Grid::Groups([outputs.div_ceil(per_group), 1, rows]),
            group: [32, bn, bm],
        }
    }
}

/// `gemv`'s blocks for one row of a forward product of `size` (`[bm, bn, sm, sn, tm, tn]`), and the outputs a threadgroup has: the
/// logical product's width decides how terms are grouped, the matrix's own outputs how many a thread has.
fn forward_blocks(size: Size) -> ([usize; 6], usize) {
    let tile = if size.outputs < 4 { 1 } else { 4 };
    let [bm, bn, sm, sn] = if size.inputs <= 64 {
        [1, 1, 8, 4]
    } else if size.inputs >= size.together.saturating_mul(16) {
        [1, 8, 1, 32]
    } else {
        [if size.together >= 4096 { 8 } else { 4 }, 1, 1, 32]
    };
    ([bm, bn, sm, sn, tile, 4], bm * sm * tile)
}

/// Rows that share each read of a matrix in [`forward_rows`]: the fastest measured.
pub const TILE: usize = 8;

/// Fewer rows than this run `gemv` with a batch of each row, whose extra threadgroups were as fast or faster at one and two rows.
const SHARED_FROM: usize = 3;

/// The function constant of `gemv_rows` that says its last tile has fewer rows than the others.
pub const ROWS_PARTIAL: usize = 360;

/// The function constant of `gemv_listed` that says it writes two outputs.
const LISTED_BOTH: usize = 361;

impl Shape {
    /// `gemv_rows` for `tiles` tiles of `rows` rows each, of a forward product of `size`.
    fn rows_launch(&self, size: Size, rows: usize, tiles: usize) -> Launch {
        let partial = !size.rows.is_multiple_of(rows);
        self.tiles_launch("gemv_rows", size, [rows, tiles], &[(ROWS_PARTIAL, partial)])
    }

    /// `template`, `gemv_rows` or `gemv_listed`, for `tiles` tiles of up to `rows` rows each, of a forward product of `size`, with
    /// function `constants`.
    pub fn tiles_launch(
        &self,
        template: &'static str,
        size: Size,
        [rows, tiles]: [usize; 2],
        constants: &[(usize, bool)],
    ) -> Launch {
        let (blocks, per_group) = forward_blocks(size);
        let [bm, bn, ..] = blocks;
        let mut arguments = vec![self.scalar.to_string()];
        arguments.extend(blocks.map(|block| block.to_string()));
        arguments.push(rows.to_string());
        Launch {
            kernel: Kernel::new(Family::Rows, template, &arguments).with_constants(constants),
            grid: Grid::Groups([size.outputs.div_ceil(per_group), 1, tiles]),
            group: [32, bn, bm],
        }
    }
}

/// Records the forward product of the rows of `x` with `matrix`, stored by outputs `ld` values apart, into `out`, in one launch: from
/// [`SHARED_FROM`] rows, tiles of up to [`TILE`] rows that share each read of the matrix; below, `gemv` with a batch of each row. Each row
/// gets the bytes `gemv` gives one row of `size`.
///
/// # Safety
///
/// As for [`launch`]: `matrix` holds the matrix, and `x` and `out` the rows of `size`, which fits it.
unsafe fn forward_rows(
    backend: &Backend,
    batch: &mut Batch,
    shape: &Shape,
    [matrix, x, out]: [View; 3],
    size: Size,
    ld: usize,
) -> Result<()> {
    if size.rows < SHARED_FROM {
        let arguments = vector_arguments(matrix, x, out, size, ld)?;
        // SAFETY: as for this function.
        return unsafe {
            launch(
                backend,
                batch,
                &shape.launch(Family::Vector, false, size),
                arguments,
            )
        };
    }
    let tile = size.rows.min(TILE);
    let arguments =
        vector_arguments(matrix, x, out, size, ld)?.constant(7, constant(size.rows)?.to_ne_bytes());
    let chosen = shape.rows_launch(size, tile, size.rows.div_ceil(tile));
    // SAFETY: as for this function: the last tile reads and writes only the rows there are.
    unsafe { launch(backend, batch, &chosen, arguments) }
}

/// Bytes of a tile of `gemv_listed`: its matrix's address, its first row of `x` and of its output (64 bits each), then which output and
/// its rows (32 bits each).
const LISTED: usize = 32;

/// Bytes of a tile of `gemv_listed_escaped`: its matrix's six parts' addresses, then as [`LISTED`]'s, then its escapes' count and four
/// bytes unused.
const LISTED_ESCAPED: usize = 80;

/// Forward products with dense matrices of one shape that each take fewer than [`SHARED_FROM`] rows, in one launch of `gemv_listed`:
/// each of `products` (one or two) writes its own `out`, a row of `outputs` values a row its matrices take, in order. Each matrix takes
/// the next of `rows`, as many as its count, which follow each other in `x`, in one tile, each row with the bytes `gemv` gives it alone.
/// Records nothing, and returns `false`, unless the device reads by address and every matrix is dense, of the product's shape, and takes
/// fewer rows than that: from it, a matrix's own launch shares each read among its rows, which listed tiles were slower at.
///
/// # Safety
///
/// `x` must hold the rows that are named, and each `out` a row for each of its product's rows.
unsafe fn listed<'a>(
    backend: &Backend,
    batch: &mut Batch,
    dtype: DType,
    products: &[(&[(&'a Matrix, usize)], &View)],
    (x, rows): (&View, &[usize]),
    [inputs, outputs]: [usize; 2],
) -> Result<bool> {
    let dense = |&(matrix, count): &(&'a Matrix, usize)| Some((matrix.dense()?, count));
    let lists: Option<Vec<Vec<_>>> = (products.iter())
        .map(|(matrices, _)| matrices.iter().map(dense).collect())
        .collect();
    let Some(lists) = lists.filter(|_| backend.kernels.read_addresses() && products.len() <= 2)
    else {
        return Ok(false);
    };
    let mut all = lists.iter().flatten();
    let Some(&(first, _)) = all.clone().next() else {
        return Ok(true);
    };
    let (shape, in_parts) = (first.shape, first.escaped());
    let alike = |matrix: &Unquantized| matrix.shape == shape && matrix.escaped() == in_parts;
    if !all.all(|(matrix, _)| alike(matrix)) || [shape.rows, shape.cols] != [outputs, inputs] {
        return Ok(false);
    }
    check_dense(shape.scalar, dtype)?;
    let most = lists
        .iter()
        .flatten()
        .map(|&(_, count)| count)
        .max()
        .unwrap_or(0);
    if most >= SHARED_FROM {
        return Ok(false);
    }
    let written: Vec<usize> = (lists.iter())
        .map(|list| list.iter().map(|&(_, count)| count).sum())
        .collect();
    if most == 0 {
        return Ok(true);
    }
    // A tile's offsets are 32-bit from where its rows start, which the table holds in 64 bits.
    let size = Size {
        rows: most,
        inputs,
        outputs,
        together: outputs,
    };
    size.check_offsets(shape.rows, shape.cols.checked_mul(8))?;
    let (mut table, mut partial) = (Vec::new(), false);
    let mut arguments = Arguments::default();
    for (list, out) in lists.iter().zip(0_usize..) {
        let mut at = 0;
        for &(matrix, count) in list.iter().filter(|(_, count)| *count > 0) {
            partial |= count < most;
            let count_of = match &matrix.weight {
                Weight::Plain(weight) => {
                    table.extend(weight.address().to_ne_bytes());
                    arguments = arguments.reached(weight.clone());
                    None
                }
                Weight::Escaped(parts) => {
                    let (addresses, held) = parts.place();
                    table.extend(addresses);
                    for view in parts.views() {
                        arguments = arguments.reached(view.clone());
                    }
                    Some(held)
                }
            };
            for base in [rows[at], at].map(u64::try_from) {
                let base = base.map_err(|_| Error::mismatch(SizeError::Row))?;
                table.extend(base.to_ne_bytes());
            }
            for value in [out, count].map(u32::try_from) {
                let value = value.map_err(|_| Error::mismatch(SizeError::Tile))?;
                table.extend(value.to_ne_bytes());
            }
            if let Some(held) = count_of {
                table.extend([held, 0].into_iter().flat_map(u32::to_ne_bytes));
            }
            at += count;
        }
    }
    let tiles = table.len() / if in_parts { LISTED_ESCAPED } else { LISTED };
    let mut arguments = arguments
        .table(backend, 0, table)?
        .buffer(1, x.clone(), Use::Read)
        .constant(4, constant(inputs)?.to_ne_bytes())
        .constant(5, constant(outputs)?.to_ne_bytes())
        .constant(6, constant(shape.cols)?.to_ne_bytes());
    // Each output as the rows it holds, so that launches beside it may run with it.
    for (((_, out), written), index) in products.iter().zip(written).zip(2..) {
        let out = (*out).clone().part(dtype, 0, written * outputs);
        arguments = arguments.buffer(index, out, Use::Write);
    }
    let constants = [(ROWS_PARTIAL, partial), (LISTED_BOTH, products.len() == 2)];
    let template = if in_parts {
        "gemv_listed_escaped"
    } else {
        "gemv_listed"
    };
    let chosen = shape.tiles_launch(template, size, [most, tiles], &constants);
    // SAFETY: as for this function: each tile's rows are of `x`'s and its output's, and its matrix is among the arguments.
    unsafe { launch(backend, batch, &chosen, arguments) }?;
    Ok(true)
}

/// Where a projection's dense matrices of a layer's experts are, for routes on the device: an entry an expert of `stride` 64-bit
/// words, whose first is zero where the expert isn't there. A plain matrix's entry is its address; an escaped one's, its six parts'
/// addresses (its exponents' for its escapes where it has none) and its escape count.
#[derive(Debug)]
pub struct DensePlaces {
    shape: Shape,
    escaped: bool,
    count: usize,
    table: View,
}

impl DensePlaces {
    /// Where `matrices` are. `None` if there are none, or one isn't dense, of the others' shape and kind, or for activations of type
    /// `dtype`.
    pub fn new(
        backend: &Backend,
        dtype: DType,
        matrices: &[Option<&Matrix>],
    ) -> Result<Option<Self>> {
        let dense: Vec<Option<Option<&Unquantized>>> =
            matrices.iter().map(|m| m.map(Matrix::dense)).collect();
        let Some(first) = dense.iter().flatten().copied().flatten().next() else {
            return Ok(None);
        };
        let (shape, escaped) = (first.shape, first.escaped());
        let alike =
            |m: Option<&Unquantized>| m.is_some_and(|m| m.shape == shape && m.escaped() == escaped);
        let read = backend.kernels.read_addresses();
        if !read
            || !dense.iter().flatten().copied().all(alike)
            || Scalar::new(dtype)? != shape.scalar
        {
            return Ok(None);
        }
        let words = if escaped { 7 } else { 1 };
        let mut bytes = Vec::with_capacity(matrices.len() * words * 8);
        for matrix in &dense {
            match matrix.flatten().map(|m| &m.weight) {
                Some(Weight::Plain(view)) => bytes.extend(view.address().to_ne_bytes()),
                Some(Weight::Escaped(parts)) => {
                    let (addresses, count) = parts.place();
                    bytes.extend(addresses);
                    bytes.extend(u64::from(count).to_ne_bytes());
                }
                None => bytes.resize(bytes.len() + words * 8, 0),
            }
        }
        let table = Allocation::new(backend, bytes.len())?;
        table.write(0, &bytes)?;
        Ok(Some(Self {
            shape,
            escaped,
            count: matrices.len(),
            table: View::from(Arc::new(table)),
        }))
    }

    /// Outputs and inputs of each.
    pub const fn shape(&self) -> [usize; 2] {
        [self.shape.rows, self.shape.cols]
    }

    /// The table, how many experts it has, and the 64-bit words of each one's entry.
    pub const fn table(&self) -> (&View, usize, usize) {
        (&self.table, self.count, if self.escaped { 7 } else { 1 })
    }
}

/// Records each pick's product with its expert's matrix in `places`, unweighted, `gemv`'s bytes for one row: from row `pick / top`
/// of `x`, or row `pick` if `own`, into row `pick` of `out`. An expert that isn't there gives zeros.
///
/// # Safety
///
/// `x` and `out` must hold the rows of `size` (a row a pick), and `found` the experts the table holds.
#[expect(clippy::too_many_arguments, reason = "one call's arguments")]
pub unsafe fn dense_routed(
    backend: &Backend,
    batch: &mut Batch,
    places: &DensePlaces,
    found: &Arc<crate::dispatch::Found>,
    (route, top): (&View, usize),
    own: bool,
    [x, out]: [View; 2],
    size: Size,
) -> Result<()> {
    // The kernel finds a pick's place in 64 bits.
    Size { rows: 1, ..size }.check_offsets(places.shape.rows, places.shape.cols.checked_mul(8))?;
    let arguments = Arguments::default()
        .buffer(0, places.table.clone(), Use::Read)
        .buffer(1, x, Use::Read)
        .buffer(2, out, Use::Write)
        .constant(3, constant(size.inputs)?.to_ne_bytes())
        .constant(4, constant(size.outputs)?.to_ne_bytes())
        .buffer(5, route.clone(), Use::Read)
        .constant(6, constant(top)?.to_ne_bytes())
        .constant(7, constant(places.count)?.to_ne_bytes())
        .found(Arc::clone(found));
    let (blocks, per_group) = forward_blocks(size);
    let [bm, bn, ..] = blocks;
    let mut kinds = vec![places.shape.scalar.to_string()];
    kinds.extend(blocks.map(|block| block.to_string()));
    kinds.extend([own.to_string(), places.escaped.to_string()]);
    let launched = Launch {
        kernel: Kernel::new(Family::Rows, "gemv_routed", &kinds),
        grid: Grid::Groups([size.outputs.div_ceil(per_group), 1, size.rows]),
        group: [32, bn, bm],
    };
    // SAFETY: as for this function: the kernel reads no address but the table's, whose experts `found` holds.
    unsafe { launch(backend, batch, &launched, arguments) }
}

/// A layout of matrices this backend reads from a record.
pub trait Stored: Layout {
    /// The matrix of `rows × cols` whose tensors are `parts` of `record`.
    fn matrix(
        &self,
        shape: [usize; 2],
        parts: &[RecordPart],
        record: &Arc<Allocation>,
    ) -> Result<Matrix>;

    /// Fails unless a kernel of `backend` reads a matrix of it in `usage`, as it is stored.
    fn reads(&self, backend: &Backend, usage: Usage) -> Result<()>;
}

/// Its kernels read what each layout says they read.
impl<L: Stored> Reads<L> for Backend {
    fn reads(&self, usage: Usage, layout: &L) -> Result<()> {
        layout.reads(self, usage)
    }

    /// Its answers depend only on whether its GPU reads by address.
    fn key(&self) -> u32 {
        u32::from(self.kernels.read_addresses())
    }
}

/// An escaped matrix's parts are checked against its layout; products read it in place, or decode it first.
impl Stored for DenseLayout {
    fn matrix(
        &self,
        [rows, cols]: [usize; 2],
        parts: &[RecordPart],
        record: &Arc<Allocation>,
    ) -> Result<Matrix> {
        if rows == 0 || cols == 0 {
            return Err(Error::mismatch(MatrixError::Empty { rows, cols }));
        }
        let wanted = self.parts(rows, cols)?;
        let fits = parts.len() == wanted.len()
            && (parts.iter().zip(&wanted))
                .all(|(part, want)| part.desc == *want && part.range.len() == want.byte_len());
        if !fits {
            return Err(Error::mismatch(MatrixError::Layout {
                rows,
                cols,
                layout: *self,
            }));
        }
        let view = |part: &RecordPart| View::from(Arc::clone(record)).range(&part.range);
        let weight = match self {
            Self::Plain(_) => Weight::Plain(view(&parts[0])?),
            Self::Escaped { escapes } => {
                let views: Vec<_> = parts.iter().map(view).collect::<Result<_>>()?;
                let views: [View; 6] = views
                    .try_into()
                    .map_err(|_| Error::mismatch(MatrixError::Escaped))?;
                Weight::Escaped(Box::new(escaped::Parts::new(
                    views,
                    [rows, cols],
                    *escapes,
                )?))
            }
        };
        Ok(Matrix(Kind::Dense(Unquantized {
            weight,
            shape: Shape {
                rows,
                cols,
                scalar: Scalar::new(self.dtype())?,
            },
        })))
    }

    /// Plain weights are read as stored. Escaped ones, which only records hold, are read in place by forward, gathered and routed
    /// products; others read them decoded ([`Layout::decoded`]), which this backend does once a call. Routes on the device read either
    /// kind by address, which the GPU must do.
    fn reads(&self, backend: &Backend, usage: Usage) -> Result<()> {
        if usage.operation == Operation::Routed && !backend.kernels.read_addresses() {
            return Err(Error::capability(KernelError::Addresses));
        }
        let in_place = matches!(
            usage.operation,
            Operation::Forward | Operation::Gathered | Operation::Routed
        );
        if matches!(self, Self::Escaped { .. }) && !in_place {
            return Err(Error::capability(ProductError::Escaped));
        }
        check_dense(Scalar::new(self.dtype())?, usage.dtype)
    }
}

/// Compute dY · W in f32, including for lower precision forward activations.
pub fn linear_back<F: Format>(
    backend: &Backend,
    batch: &mut Batch,
    dtype: DType,
    arithmetic: WeightArithmetic,
    matrix: &Matrix,
    dy: &Buffer,
    Contribution { out, add }: Contribution<'_, Backend>,
) -> Result<()> {
    let [outputs, inputs] = matrix.shape();
    let rows = TensorDesc::count_rows(DType::F32, outputs, dy.byte_len())?;
    TensorDesc::new(DType::F32, [rows, inputs]).check_bytes(out.byte_len())?;
    linear_back_rows::<F>(
        backend,
        batch,
        (dtype, arithmetic),
        matrix,
        0..rows,
        dy,
        Contribution { out, add },
    )
}

/// Apply a frozen matrix to part of the rows of two gradient buffers.
pub fn linear_back_rows<F: Format>(
    backend: &Backend,
    batch: &mut Batch,
    (dtype, arithmetic): (DType, WeightArithmetic),
    matrix: &Matrix,
    range: Range<usize>,
    dy: &Buffer,
    Contribution { out, add }: Contribution<'_, Backend>,
) -> Result<()> {
    F::check(matrix)?;
    let [outputs, inputs] = matrix.shape();
    rheon_gpu_backward::moe::check_transpose_rows(
        [outputs, inputs],
        [dy.byte_len(), out.byte_len()],
        &range,
    )?;
    let rows = range.len();
    let seed = view(dy).part(DType::F32, range.start * outputs, rows * outputs);
    let result = view(out).part(DType::F32, range.start * inputs, rows * inputs);
    let usage = Usage::new(Operation::LinearBack, dtype, arithmetic);
    let ends = [(seed, Use::Read), (result, Use::Write)];
    let dims = [outputs, inputs, usize::from(add)];
    batch.atomically(|batch| {
        // The weight representation fixes the slots for dY, dX and the shape.
        let (name, args, dy_slot, shape_slot) = match &matrix.0 {
            Kind::Dense(dense) => {
                Scalar::new(usage.dtype)?;
                let weight = dense.plain(backend, batch)?;
                let kind = u64::from(dense.shape.scalar == Scalar::Bf16);
                let args =
                    Arguments::in_order([(weight, Use::Read)], []).constant(3, kind.to_ne_bytes());
                ("grad_dense", args, 1, 4)
            }
            #[cfg(feature = "quant-mlx")]
            Kind::Quantized(q) => (
                "grad_affine",
                affine::gradient(backend, batch, usage, q)?,
                3,
                8,
            ),
            #[cfg(feature = "quant-fp")]
            Kind::Blocks(_) => return Err(Error::capability(fp::BlockProductError::Product)),
        };
        let mut args = args;
        for (at, (v, access)) in ends.into_iter().enumerate() {
            args = args.buffer(dy_slot + at, v, access);
        }
        for (at, n) in dims.into_iter().enumerate() {
            args = args.constant(shape_slot + at, (n as u64).to_ne_bytes());
        }
        let kernel = Kernel::new(Family::Backward, name, &["0".into()]);
        // SAFETY: the checked matrix and gradients cover one dot product per input and row.
        unsafe { values(backend, batch, kernel, [rows * inputs, 1], args) }
    })
}

/// A format whose matrices are [`Matrix`].
pub trait Format: QuantFormat {
    /// Fails unless the matrix is one of the format's.
    fn check(matrix: &Matrix) -> Result<()>;
}

/// Implements the matrix families for a [`Format`], given how it makes a matrix.
macro_rules! matrix_families {
    ($format:ty, |$backend:ident, $tensors:ident| $matrix:expr) => {
        impl rheon_layers::base::Linear<$format> for $crate::Backend {
            type Matrix = $crate::base::Matrix;

            fn matrix(
                &self,
                $tensors: &<$format as rheon_core::QuantFormat>::Tensors<'_>,
            ) -> rheon_core::Result<$crate::base::Matrix> {
                let $backend = self;
                $matrix
            }

            fn shape(&self, matrix: &$crate::base::Matrix) -> [usize; 2] {
                matrix.shape()
            }

            fn matmul(
                &self,
                batch: &mut $crate::Batch,
                dtype: rheon_core::DType,
                arithmetic: rheon_core::WeightArithmetic,
                matrix: &$crate::base::Matrix,
                x: &$crate::Buffer,
                out: &mut $crate::Buffer,
            ) -> rheon_core::Result<()> {
                <$format as $crate::base::Format>::check(matrix)?;
                $crate::base::whole_product(self, batch, dtype, arithmetic, false, matrix, x, out)
            }

            fn matmul_by_inputs(
                &self,
                batch: &mut $crate::Batch,
                dtype: rheon_core::DType,
                arithmetic: rheon_core::WeightArithmetic,
                matrix: &$crate::base::Matrix,
                x: &$crate::Buffer,
                out: &mut $crate::Buffer,
            ) -> rheon_core::Result<()> {
                <$format as $crate::base::Format>::check(matrix)?;
                $crate::base::exchanged(self, batch, dtype, arithmetic, matrix, x, out)
            }

            fn matmul_transposed(
                &self,
                batch: &mut $crate::Batch,
                dtype: rheon_core::DType,
                arithmetic: rheon_core::WeightArithmetic,
                matrix: &$crate::base::Matrix,
                x: &$crate::Buffer,
                out: &mut $crate::Buffer,
            ) -> rheon_core::Result<()> {
                <$format as $crate::base::Format>::check(matrix)?;
                $crate::base::whole_product(self, batch, dtype, arithmetic, true, matrix, x, out)
            }

            fn matmul_wide(
                &self,
                batch: &mut $crate::Batch,
                dtype: rheon_core::DType,
                _: rheon_core::WeightArithmetic,
                matrix: &$crate::base::Matrix,
                x: &$crate::Buffer,
                out: &mut $crate::Buffer,
            ) -> rheon_core::Result<()> {
                <$format as $crate::base::Format>::check(matrix)?;
                // Dense weights give the same product with either arithmetic.
                $crate::base::wide(self, batch, dtype, matrix, x, out)
            }
        }

        impl rheon_layers::base::GroupedLinear<$format> for $crate::Backend {
            fn matmul_grouped(
                &self,
                batch: &mut $crate::Batch,
                dtype: rheon_core::DType,
                arithmetic: rheon_core::WeightArithmetic,
                matrices: &[$crate::base::Matrix],
                x: &$crate::Buffer,
                out: &mut $crate::Buffer,
            ) -> rheon_core::Result<()> {
                for matrix in matrices {
                    <$format as $crate::base::Format>::check(matrix)?;
                }
                $crate::base::grouped(self, batch, dtype, arithmetic, false, matrices, x, out)
            }
        }

        impl rheon_layers::base::GroupedLinearTransposed<$format> for $crate::Backend {
            fn matmul_grouped_transposed(
                &self,
                batch: &mut $crate::Batch,
                dtype: rheon_core::DType,
                arithmetic: rheon_core::WeightArithmetic,
                matrices: &[$crate::base::Matrix],
                x: &$crate::Buffer,
                out: &mut $crate::Buffer,
            ) -> rheon_core::Result<()> {
                for matrix in matrices {
                    <$format as $crate::base::Format>::check(matrix)?;
                }
                $crate::base::grouped(self, batch, dtype, arithmetic, true, matrices, x, out)
            }
        }

        impl rheon_layers::base::BiasedLinear<$format> for $crate::Backend {
            fn matmul_biased(
                &self,
                batch: &mut $crate::Batch,
                dtype: rheon_core::DType,
                arithmetic: rheon_core::WeightArithmetic,
                matrix: &$crate::base::Matrix,
                bias: &$crate::Buffer,
                x: &$crate::Buffer,
                out: &mut $crate::Buffer,
            ) -> rheon_core::Result<()> {
                <$format as $crate::base::Format>::check(matrix)?;
                $crate::base::biased(self, batch, dtype, arithmetic, matrix, bias, x, out)
            }
        }

        impl rheon_layers::base::Embedding<$format> for $crate::Backend {
            fn embed(
                &self,
                batch: &mut $crate::Batch,
                dtype: rheon_core::DType,
                matrix: &$crate::base::Matrix,
                tokens: &$crate::Buffer,
                out: &mut $crate::Buffer,
            ) -> rheon_core::Result<()> {
                <$format as $crate::base::Format>::check(matrix)?;
                $crate::base::embed_rows(self, batch, dtype, matrix, (tokens, false), out)
            }

            fn embed_written(
                &self,
                batch: &mut $crate::Batch,
                dtype: rheon_core::DType,
                matrix: &$crate::base::Matrix,
                tokens: &$crate::Buffer,
                out: &mut $crate::Buffer,
            ) -> rheon_core::Result<()> {
                <$format as $crate::base::Format>::check(matrix)?;
                $crate::base::embed_rows(self, batch, dtype, matrix, (tokens, true), out)
            }
        }
    };
}
matrix_families!(Dense, |backend, tensors| dense(backend, tensors));

impl Format for Dense {
    fn check(matrix: &Matrix) -> Result<()> {
        matrix.unquantized()
    }
}

/// Every row is a batch of its own.
impl ExactLinear<Dense> for Backend {}

/// Each group's products are those of [`ExactLinear<Dense>`].
impl ExactGroupedLinear<Dense> for Backend {}

impl BestTokens for Backend {
    fn best_tokens(
        &self,
        batch: &mut Batch,
        dtype: DType,
        width: usize,
        scores: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        let scalar = Scalar::new(dtype)?;
        let rows = TensorDesc::count_rows(dtype, width, scores.byte_len())?;
        TensorDesc::new(DType::U32, [rows]).check_bytes(out.byte_len())?;
        let kernel = Kernel::new(Family::Elementwise, "best", &[scalar.to_string()]);
        // The kernel reduces whole SIMD groups of 32, at most 32 of them a threadgroup.
        let pipeline = self.kernels.get(kernel.clone())?;
        if pipeline.threadExecutionWidth() != 32 {
            return Err(Error::capability(KernelError::Simd {
                actual: pipeline.threadExecutionWidth(),
            }));
        }
        let most = pipeline.maxTotalThreadsPerThreadgroup().min(1024) / 32 * 32;
        let launched = Launch {
            kernel,
            grid: Grid::Groups([rows, 1, 1]),
            group: [most.min(width.next_multiple_of(32)).max(32), 1, 1],
        };
        let buffers = [(view(scores), Use::Read), (view(out), Use::Write)];
        let arguments = Arguments::in_order(buffers, [constant(width)?]);
        // SAFETY: a group reads its row of `width` scores, and writes its row's word of `out`.
        unsafe { launch(self, batch, &launched, arguments) }
    }
}

impl Add for Backend {
    fn add(
        &self,
        batch: &mut Batch,
        dtype: DType,
        a: &Buffer,
        b: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        let scalar = Scalar::new(dtype)?;
        let len = TensorDesc::count_rows(dtype, 1, a.byte_len())?;
        let desc = TensorDesc::new(dtype, [len]);
        desc.check_bytes(b.byte_len())?;
        desc.check_bytes(out.byte_len())?;
        let kernel = Launch {
            kernel: Kernel::new(Family::Elementwise, "add", &[scalar.to_string()]),
            grid: Grid::Threads([len, 1, 1]),
            group: [len.min(32), 1, 1],
        };
        let buffers = [
            (view(a), Use::Read),
            (view(b), Use::Read),
            (view(out), Use::Write),
        ];
        // SAFETY: the kernel uses one value of each buffer per thread, and they all hold `len`.
        unsafe { launch(self, batch, &kernel, Arguments::in_order(buffers, [])) }
    }
}

/// Widest row that the norm takes in one pass.
const ONE_PASS: usize = 4096;

/// Threads over a wider row, which its sum depends on.
const LOOPED_GROUP: usize = 1024;

/// The norm's kernel for `rows` rows of `width` values.
fn norm(scalar: Scalar, width: usize, rows: usize) -> Launch {
    let (template, group) = if width <= ONE_PASS {
        ("rms_single_row", width.div_ceil(4).next_multiple_of(32))
    } else {
        ("rms_looped", LOOPED_GROUP)
    };
    Launch {
        kernel: Kernel::new(Family::Norm, template, &[scalar.to_string()]),
        grid: Grid::Groups([rows, 1, 1]),
        group: [group, 1, 1],
    }
}

/// The kernel of the norm, in `f32` and without weights, of `rows` rows of `width` values.
pub fn flat_norm(scalar: Scalar, width: usize, rows: usize) -> Launch {
    let threads = width.div_ceil(4).next_multiple_of(32);
    Launch {
        kernel: Kernel::new(Family::Norm, "rms_flat", &[scalar.to_string()]),
        grid: Grid::Groups([rows, 1, 1]),
        group: [threads.min(LOOPED_GROUP), 1, 1],
    }
}

impl RmsNorm for Backend {
    fn rms_norm(
        &self,
        batch: &mut Batch,
        params: &NormParams,
        weight: &Buffer,
        x: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        let scalar = Scalar::new(params.dtype)?;
        let rows = TensorDesc::count_rows(params.dtype, params.width, x.byte_len())?;
        params.rows(rows).check_bytes(out.byte_len())?;
        TensorDesc::new(DType::F32, [params.width]).check_bytes(weight.byte_len())?;
        let arguments = norm_arguments(params, view(weight), 1, x, out)?;
        // SAFETY: `x` and `out` hold `rows` rows of `width` values, the weight holds one, and the kernel writes `out` alone.
        unsafe { launch(self, batch, &norm(scalar, params.width, rows), arguments) }
    }
}

/// The arguments of a norm of `x` into `out`, with `groups` rows of `weight`.
fn norm_arguments(
    params: &NormParams,
    weight: View,
    groups: usize,
    x: &Buffer,
    out: &Buffer,
) -> Result<Arguments> {
    Ok(Arguments::default()
        .buffer(0, view(x), Use::Read)
        .buffer(1, weight, Use::Read)
        .buffer(2, view(out), Use::Write)
        .constant(3, params.eps.to_ne_bytes())
        .constant(4, constant(params.width)?.to_ne_bytes())
        .constant(5, constant(groups)?.to_ne_bytes()))
}

/// The index of the function constant that says a norm rounds once, and of the one that says it has no weight.
const NORM_ONCE: [usize; 2] = [320, 321];

impl RmsNormOnce for Backend {
    fn rms_norm_once(
        &self,
        batch: &mut Batch,
        params: &NormParams,
        weight: Option<&Buffer>,
        x: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        let scalar = Scalar::new(params.dtype)?;
        let rows = TensorDesc::count_rows(params.dtype, params.width, x.byte_len())?;
        params.rows(rows).check_bytes(out.byte_len())?;
        let groups = match weight {
            Some(weight) => {
                let groups = TensorDesc::count_rows(DType::F32, params.width, weight.byte_len())?;
                if groups == 0 || !rows.is_multiple_of(groups) {
                    return Err(Error::mismatch(MatrixError::Groups { rows, groups }));
                }
                groups
            }
            None => 1,
        };
        if rows == 0 {
            return Ok(());
        }
        let [once, unweighted] = NORM_ONCE;
        let mut launched = norm(scalar, params.width, rows);
        launched.kernel = launched
            .kernel
            .with_constants(&[(once, true), (unweighted, weight.is_none())]);
        // An unweighted norm reads no weight; it binds `x` in its place.
        let arguments = norm_arguments(params, view(weight.unwrap_or(x)), groups, x, out)?;
        // SAFETY: `x` and `out` hold `rows` rows of `width` values, the weight `groups` rows that divide them, or isn't read, and the
        // kernel writes `out` alone.
        unsafe { launch(self, batch, &launched, arguments) }
    }
}

/// The index of the function constant that says a layer norm has no bias.
const NORM_UNBIASED: usize = 322;

impl LayerNorm for Backend {
    fn layer_norm(
        &self,
        batch: &mut Batch,
        params: &NormParams,
        weight: &Buffer,
        bias: Option<&Buffer>,
        x: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        let scalar = Scalar::new(params.dtype)?;
        let rows = check_layer_norm::<Self>(params, weight, bias, x, out)?;

        let threads = params.width.div_ceil(8).next_multiple_of(32);
        let launched = Launch {
            kernel: Kernel::new(Family::LayerNorm, "layer_norm", &[scalar.to_string()])
                .with_constants(&[(NORM_UNBIASED, bias.is_none())]),
            grid: Grid::Groups([rows, 1, 1]),
            group: [threads.min(LOOPED_GROUP), 1, 1],
        };
        // A norm without a bias reads none; it binds the weight in its place.
        let arguments = Arguments::default()
            .buffer(0, view(x), Use::Read)
            .buffer(1, view(weight), Use::Read)
            .buffer(2, view(bias.unwrap_or(weight)), Use::Read)
            .buffer(3, view(out), Use::Write)
            .constant(4, constant(params.width)?.to_ne_bytes())
            .constant(5, params.eps.to_ne_bytes());
        // SAFETY: `x` and `out` hold `rows` rows of `width` values, the weight and the bias a value per channel, or the bias isn't
        // read, and the kernel writes `out` alone.
        unsafe { launch(self, batch, &launched, arguments) }
    }
}

/// Whether `backend`'s GPU computes the SIMD groups' 8 × 8 matrices as tiled kernels take them to: a lane holding row `fm`, columns
/// `fn` and `fn + 1`, and each output the chain of multiply-adds over `k` in order (a kernel that compares them, run once a device).
/// False if that kernel doesn't compile there. Kernels that tile take other forms where it is false.
pub fn tiles(backend: &Backend) -> Result<bool> {
    backend.kernels.tiles(|| {
        let kernel = Kernel::new(Family::Elementwise, "tiles_qualify", &["float".into()]);
        if backend.kernels.get(kernel.clone()).is_err() {
            return Ok(false);
        }
        let differed = backend.alloc(&TensorDesc::new(DType::U32, [32]))?;
        let probe = Launch {
            kernel,
            grid: Grid::Groups([1, 1, 1]),
            group: [32, 1, 1],
        };
        let arguments = Arguments::default().buffer(0, view(&differed), Use::Write);
        let queue = backend.new_queue()?;
        let mut batch = queue.batch();
        // SAFETY: the kernel writes a word a lane, of the 32 the buffer holds.
        unsafe { launch(backend, &mut batch, &probe, arguments) }?;
        queue.commit(batch).wait_host()?;
        Ok(differed.to_bytes().iter().all(|&byte| byte == 0))
    })
}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use rheon_core::{
        Backend as _, Batch as _, Completion as _, Dense, Queue as _, WeightArithmetic::Stored,
    };
    use rheon_layers::base::{
        Add as _, CopyRows as _, Embedding, Linear, NormParams, RmsNorm as _,
    };
    use rheon_queue::worker::HostCheck as _;

    use crate::buffer;

    use super::Matrix;
    use super::{
        Backend, Batch, Buffer, CacheRows, Command, DType, Error, Family, Grid, Kind, MOST_THREADS,
        Result, Scalar, Shape, Size, Step, TensorDesc, TensorView, Unquantized, Use, View, WORD,
        copy_rows_by_kernel, dense_product, norm, pieces,
    };
    use rheon_core::DenseMatrix;

    fn shape([rows, cols]: [usize; 2]) -> Shape {
        Shape {
            rows,
            cols,
            scalar: Scalar::Bf16,
        }
    }

    /// Kernel and threadgroups of a product of `rows` rows, without the arguments that all share.
    fn choice(transposed: bool, size: [usize; 2], rows: usize) -> (String, Grid, [usize; 3]) {
        let [outputs, inputs] = if transposed { [size[1], size[0]] } else { size };
        let call = Size {
            rows,
            inputs,
            outputs,
            together: outputs,
        };
        let launch = shape(size).launch(Family::Vector, transposed, call);
        let name = launch.kernel.to_string();
        let name = name
            .replace("bfloat16_t, ", "")
            .replace(", false, false", "");
        (name, launch.grid, launch.group)
    }

    #[test]
    fn forward_products_use_mlxs_blocks_for_one_row() {
        for (size, want, groups, group) in [
            ([40, 64], "gemv<1, 1, 8, 4, 4, 4>", 2, [32, 1, 1]),
            ([40, 65], "gemv<4, 1, 1, 32, 4, 4>", 3, [32, 1, 4]),
            ([5, 79], "gemv<4, 1, 1, 32, 4, 4>", 1, [32, 1, 4]),
            ([5, 80], "gemv<1, 8, 1, 32, 4, 4>", 2, [32, 8, 1]),
            ([3, 100], "gemv<1, 8, 1, 32, 1, 4>", 3, [32, 8, 1]),
            ([4095, 128], "gemv<4, 1, 1, 32, 4, 4>", 256, [32, 1, 4]),
            ([4096, 128], "gemv<8, 1, 1, 32, 4, 4>", 128, [32, 1, 8]),
            ([4096, 64], "gemv<1, 1, 8, 4, 4, 4>", 128, [32, 1, 1]),
        ] {
            let grid = Grid::Groups([groups, 1, 7]);
            assert_eq!(
                choice(false, size, 7),
                (want.into(), grid, group),
                "{size:?}"
            );
        }
    }

    /// The width of a stack decides how terms are grouped, and the matrix's own width which outputs there are.
    #[test]
    fn parts_of_a_stack_keep_their_own_tiles_and_groups() {
        let launch = |outputs, together| {
            let size = Size {
                rows: 7,
                inputs: 320,
                outputs,
                together,
            };
            let launch = shape([outputs, 320]).launch(Family::Vector, false, size);
            (launch.kernel.to_string(), launch.grid)
        };
        for (outputs, together, want, groups) in [
            (
                20,
                20,
                "gemv<bfloat16_t, 1, 8, 1, 32, 4, 4, false, false>",
                5,
            ),
            (
                20,
                40,
                "gemv<bfloat16_t, 4, 1, 1, 32, 4, 4, false, false>",
                2,
            ),
            (3, 6, "gemv<bfloat16_t, 1, 8, 1, 32, 1, 4, false, false>", 3),
        ] {
            let grid = Grid::Groups([groups, 1, 7]);
            assert_eq!(launch(outputs, together), (want.into(), grid));
        }
    }

    #[test]
    fn transposed_products_use_mlxs_blocks_for_one_row() {
        for (size, want, groups, group) in [
            ([70, 3], "gemv_t<1, 2, 8, 4, 4, 1>", 1, [32, 2, 1]),
            ([70, 4], "gemv_t<1, 2, 8, 4, 4, 4>", 1, [32, 2, 1]),
            ([70, 511], "gemv_t<1, 2, 8, 4, 4, 4>", 16, [32, 2, 1]),
            ([70, 512], "gemv_t<1, 4, 8, 4, 4, 4>", 8, [32, 4, 1]),
            ([70, 2047], "gemv_t<1, 4, 8, 4, 4, 4>", 32, [32, 4, 1]),
            ([70, 2048], "gemv_t<1, 16, 8, 4, 4, 4>", 8, [32, 16, 1]),
            ([8191, 2048], "gemv_t<1, 16, 8, 4, 4, 4>", 8, [32, 16, 1]),
            ([8192, 2048], "gemv_t<1, 16, 4, 8, 4, 4>", 4, [32, 16, 1]),
            ([8192, 2047], "gemv_t<1, 4, 8, 4, 4, 4>", 32, [32, 4, 1]),
        ] {
            let grid = Grid::Groups([groups, 1, 7]);
            assert_eq!(
                choice(true, size, 7),
                (want.into(), grid, group),
                "{size:?}"
            );
        }
    }

    #[test]
    fn norms_take_one_pass_up_to_4096_values() {
        for (width, want, group) in [
            (1, "rms_single_row<bfloat16_t>", 32),
            (128, "rms_single_row<bfloat16_t>", 32),
            (129, "rms_single_row<bfloat16_t>", 64),
            (4096, "rms_single_row<bfloat16_t>", 1024),
            (4097, "rms_looped<bfloat16_t>", 1024),
        ] {
            let launch = norm(Scalar::Bf16, width, 3);
            assert_eq!(launch.kernel.to_string(), want, "{width}");
            assert_eq!(launch.grid, Grid::Groups([3, 1, 1]));
            assert_eq!(launch.group, [group, 1, 1], "{width}");
        }
    }

    #[test]
    fn offsets_count_every_row_of_the_call() {
        let check = |rows, inputs, outputs, matrix: (usize, usize)| {
            let size = Size {
                rows,
                inputs,
                outputs,
                together: outputs,
            };
            size.check_offsets(matrix.0, Some(matrix.1 * 8))
        };
        check(64, 1 << 20, 1 << 10, (1 << 10, 1 << 20)).unwrap();
        for (rows, inputs, outputs, matrix) in [
            (1 << 11, 1 << 20, 1, (1, 1)),
            (1 << 11, 1, 1 << 20, (1, 1)),
            (1, 1, 1, (1 << 11, 1 << 20)),
            (usize::MAX, 1, 1, (1, 1)),
            // Up to the next block of 64 rows.
            ((1 << 11) - 63, 1 << 20, 1, (1, 1)),
        ] {
            let got = check(rows, inputs, outputs, matrix);
            assert_matches!(
                got,
                Err(Error::Capability(_)),
                "{rows}, {inputs}, {outputs}"
            );
        }
    }

    /// The launches that `record` records.
    fn recorded(
        backend: &Backend,
        record: impl FnOnce(&mut Batch) -> Result<()>,
    ) -> Vec<(usize, Vec<(u64, Use)>)> {
        let mut batch = backend.new_queue().unwrap().batch();
        record(&mut batch).unwrap();
        batch.launches()
    }

    #[test]
    fn launches_say_what_they_read_and_write() {
        let backend = Backend::new().unwrap();
        let bytes = [0; 2 * 4 * 2];
        let view = TensorView::new(TensorDesc::new(DType::BF16, [2, 4]), &bytes).unwrap();
        let matrix = DenseMatrix::new(view).unwrap();
        let matrix = Linear::<Dense>::matrix(&backend, &matrix.into()).unwrap();
        let Kind::Dense(Unquantized {
            weight: super::Weight::Plain(weight),
            ..
        }) = &matrix.0
        else {
            panic!("{matrix:?}")
        };
        let weight = weight.allocation().id();
        let (wide, mut narrow) = (
            buffer(&backend, DType::BF16, [4]),
            buffer(&backend, DType::BF16, [2]),
        );
        let (wide_id, narrow_id) = (wide.0.id(), narrow.0.id());
        let got = recorded(&backend, |batch| {
            Linear::<Dense>::matmul(
                &backend,
                batch,
                DType::BF16,
                Stored,
                &matrix,
                &wide,
                &mut narrow,
            )
        });
        let want = vec![
            (weight, Use::Read),
            (wide_id, Use::Read),
            (narrow_id, Use::Write),
        ];
        assert_eq!(got, [(0, want)]);

        let ids = buffer(&backend, DType::U32, [1]);
        let mut out = buffer(&backend, DType::BF16, [4]);
        let (ids_id, out_id) = (ids.0.id(), out.0.id());
        let got = recorded(&backend, |batch| {
            Embedding::<Dense>::embed(&backend, batch, DType::BF16, &matrix, &ids, &mut out)
        });
        // The launch reads a copy of the tokens, after their check.
        let [(1, launch)] = &got[..] else {
            panic!("{got:?}")
        };
        let [(read, Use::Read), (copy, Use::Read), (written, Use::Write)] = launch[..] else {
            panic!("{launch:?}")
        };
        assert_eq!((read, written), (weight, out_id));
        assert!(![ids_id, weight, out_id].contains(&copy));

        let got = recorded(&backend, |batch| {
            backend.add(batch, DType::BF16, &wide, &wide, &mut out)
        });
        let want = vec![
            (wide_id, Use::Read),
            (wide_id, Use::Read),
            (out_id, Use::Write),
        ];
        assert_eq!(got, [(0, want)]);

        let norm = buffer(&backend, DType::F32, [4]);
        let norm_id = norm.0.id();
        let params = NormParams {
            dtype: DType::BF16,
            width: 4,
            eps: 0.0,
        };
        let got = recorded(&backend, |batch| {
            backend.rms_norm(batch, &params, &norm, &wide, &mut out)
        });
        let want = vec![
            (wide_id, Use::Read),
            (norm_id, Use::Read),
            (out_id, Use::Write),
        ];
        assert_eq!(got, [(0, want)]);
    }

    /// A token changed between the check and the launch isn't used.
    #[test]
    fn launches_use_the_tokens_that_were_checked() {
        let backend = Backend::new().unwrap();
        let queue = backend.new_queue().unwrap();
        let values: Vec<u8> = (0..4_u8).flat_map(|v| f32::from(v).to_le_bytes()).collect();
        let view = TensorView::new(TensorDesc::new(DType::F32, [4, 1]), &values).unwrap();
        let matrix = DenseMatrix::new(view).unwrap();
        let matrix = Linear::<Dense>::matrix(&backend, &matrix.into()).unwrap();
        let mut ids = buffer(&backend, DType::U32, [2]);
        let mut out = buffer(&backend, DType::F32, [2]);
        ids.overwrite(&[3, 0, 0, 0, 1, 0, 0, 0]).unwrap();
        let mut batch = queue.batch();
        Embedding::<Dense>::embed(&backend, &mut batch, DType::F32, &matrix, &ids, &mut out)
            .unwrap();
        let Step::Check(check) = batch.steps.remove(0) else {
            panic!("no check")
        };
        check.run().unwrap();
        ids.overwrite(&[2, 0, 0, 0, 0, 0, 0, 0]).unwrap();
        queue.commit(batch).wait_host().unwrap();
        assert_eq!(out.to_bytes(), [&values[12..], &values[4..8]].concat());
    }

    /// Copies by a kernel are launches, of whole words or 2-byte elements, with the bytes of `CopyRows`' blits and of its own kernel.
    /// `CopyRows` copies rows of whole words by blits, and other rows by the kernel.
    #[test]
    fn rows_copied_by_a_kernel_are_copied_rows() {
        let backend = Backend::new().unwrap();
        let queue = backend.new_queue().unwrap();
        let bytes: Vec<u8> = (0..96_u8).map(|i| i.wrapping_mul(37)).collect();
        let mut held = buffer(&backend, DType::U8, [96]);
        held.overwrite(&bytes).unwrap();
        let launches = |batch: &Batch| {
            (batch.steps.iter()).all(|step| matches!(step, Step::Run(Command::Dispatch(_))))
        };
        let blits = |batch: &Batch| {
            (batch.steps.iter()).all(|step| matches!(step, Step::Run(Command::Copy { .. })))
        };
        for width in [2, 4, 8, 10] {
            let from = [(5, 2), (0, 0), (1, 3)].map(|(start, rows)| CacheRows {
                buffer: &held,
                start,
                rows,
            });
            let want = [&bytes[5 * width..7 * width], &bytes[width..4 * width]].concat();
            let [by_kernel, mut copied] =
                [(); 2].map(|()| buffer(&backend, DType::U8, [5 * width]));

            // By the kernel, and by `CopyRows`, each in a batch of its own.
            let mut batch = queue.batch();
            copy_rows_by_kernel(&backend, &mut batch, width, &from, &by_kernel).unwrap();
            assert!(launches(&batch), "{width}");
            queue.commit(batch).wait_host().unwrap();

            let mut batch = queue.batch();
            backend
                .copy_rows(&mut batch, width, &from, &mut copied)
                .unwrap();
            if width.is_multiple_of(WORD) {
                assert!(blits(&batch), "{width}");
            } else {
                assert!(launches(&batch), "{width}");
            }
            queue.commit(batch).wait_host().unwrap();

            assert_eq!(by_kernel.to_bytes(), want, "{width}, by the kernel");
            assert_eq!(copied.to_bytes(), want, "{width}, by `CopyRows`");
        }
    }

    /// A copy's bytes go in pieces of at most so many, in order, each but the last full.
    #[test]
    fn copies_go_in_pieces_a_launch_can_count() {
        assert_eq!(pieces(0, 4).count(), 0);
        assert_eq!(pieces(3, 4).collect::<Vec<_>>(), [(0, 3)]);
        assert_eq!(pieces(8, 4).collect::<Vec<_>>(), [(0, 4), (4, 4)]);
        assert_eq!(pieces(10, 4).collect::<Vec<_>>(), [(0, 4), (4, 4), (8, 2)]);
        // A word-aligned segment of 16 GiB or more, which a single launch can't count.
        let words = MOST_THREADS * WORD;
        let huge: Vec<_> = pieces(words + 2 * WORD, words).collect();
        assert_eq!(huge, [(0, words), (words, 2 * WORD)]);
    }

    /// Values of `dtype`, about 1, from a fixed sequence.
    fn values(dtype: DType, count: usize, seed: u64) -> Vec<u8> {
        let mut state = seed;
        (0..count)
            .flat_map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                #[expect(clippy::cast_precision_loss, reason = "a value about 1")]
                let v = ((state >> 40) as f32 / (1 << 23) as f32) * 2.0 - 1.0;
                match dtype {
                    DType::F32 => v.to_le_bytes().to_vec(),
                    _ => half::bf16::from_f32(v).to_le_bytes().to_vec(),
                }
            })
            .collect()
    }

    /// `out`'s bytes after `record` writes it, from a buffer filled with `poison`.
    fn written(
        backend: &Backend,
        mut out: Buffer,
        poison: u8,
        record: impl FnOnce(&mut Batch, View) -> Result<()>,
    ) -> Vec<u8> {
        out.overwrite(&vec![poison; out.to_bytes().len()]).unwrap();
        let queue = backend.new_queue().unwrap();
        let mut batch = queue.batch();
        record(&mut batch, super::view(&out)).unwrap();
        queue.commit(batch).wait_host().unwrap();
        out.to_bytes()
    }

    /// The forward product of `x`'s rows with `matrix` (its bytes, `[outputs, inputs]` of `dtype`, a part of a stack `together` wide)
    /// by `gemv` with a batch of each row, and by each path that now runs `gemv_rows`: `forward_rows` itself, experts' gathered
    /// products where the matrix is whole, and the residual's projection by outputs. Each output is first filled with a byte of its
    /// own. Fails unless all are equal.
    fn same_as_gemv(
        backend: &Backend,
        dtype: DType,
        matrix: &[u8],
        [outputs, inputs, together]: [usize; 3],
        x: &Buffer,
        rows: usize,
    ) {
        let scalar = Scalar::new(dtype).unwrap();
        let mut weights = buffer(backend, dtype, [outputs, inputs]);
        weights.overwrite(matrix).unwrap();
        let shape = Shape {
            rows: outputs,
            cols: inputs,
            scalar,
        };
        let size = Size {
            rows,
            inputs,
            outputs,
            together,
        };
        let out = || buffer(backend, dtype, [rows, outputs]);
        let views = |out: View| [super::view(&weights), super::view(x), out];
        let want = written(backend, out(), 0xa5, |batch, out| {
            let [matrix, x, out] = views(out);
            let arguments = super::vector_arguments(matrix, x, out, size, inputs)?;
            let chosen = shape.launch(Family::Vector, false, size);
            // SAFETY: the buffers hold the matrix and the rows of `size`, which fits it.
            unsafe { super::launch(backend, batch, &chosen, arguments) }
        });
        let named = format!("{dtype:?} {outputs}x{inputs} of {together}, {rows} rows");
        let shared = written(backend, out(), 0x5a, |batch, out| {
            // SAFETY: the buffers hold the matrix and the rows of `size`, which fits it.
            unsafe { super::forward_rows(backend, batch, &shape, views(out), size, inputs) }
        });
        assert_eq!(want, shared, "forward_rows, {named}");
        {
            let projected = written(backend, out(), 0x3c, |batch, out| {
                // SAFETY: the buffers hold the matrix and the rows of `size`, which fits it.
                unsafe { super::by_outputs(backend, batch, scalar, views(out), size) }
            });
            assert_eq!(want, projected, "by outputs, {named}");
        }
        if together == outputs {
            let view = TensorView::new(TensorDesc::new(dtype, [outputs, inputs]), matrix).unwrap();
            let held =
                Linear::<Dense>::matrix(backend, &DenseMatrix::new(view).unwrap().into()).unwrap();
            let picked: Vec<usize> = (0..rows).collect();
            let gathered = written(backend, out(), 0xc3, |batch, out| {
                // SAFETY: the buffers hold the matrix and the rows of `size`, which fits it.
                unsafe {
                    super::gathered(
                        backend,
                        batch,
                        dtype,
                        Stored,
                        &[(&held, rows)],
                        (&super::view(x), &picked),
                        &out,
                        [inputs, outputs],
                    )
                }
            });
            assert_eq!(want, gathered, "gathered, {named}");
        }
    }

    /// `gemv_rows` against `gemv` for every template `Shape::launch` picks for a forward product, with full input blocks and tails, both
    /// types Metal's products take, tiles whole and partial, one output, and slices of stacks (`together` above the outputs).
    #[test]
    fn shared_reads_give_gemvs_bytes() {
        let backend = Backend::new().unwrap();
        // [outputs, inputs, together], and the template each picks.
        let cases = [
            ([40, 64, 40], "1, 1, 8, 4, 4, 4"),
            ([40, 63, 40], "1, 1, 8, 4, 4, 4"),
            ([3, 48, 3], "1, 1, 8, 4, 1, 4"),
            ([20, 330, 20], "1, 8, 1, 32, 4, 4"),
            ([5, 1025, 5], "1, 8, 1, 32, 4, 4"),
            ([3, 100, 3], "1, 8, 1, 32, 1, 4"),
            ([1, 128, 1], "1, 8, 1, 32, 1, 4"),
            ([40, 65, 40], "4, 1, 1, 32, 4, 4"),
            ([37, 200, 37], "4, 1, 1, 32, 4, 4"),
            ([20, 320, 40], "4, 1, 1, 32, 4, 4"),
            ([3, 320, 40], "4, 1, 1, 32, 1, 4"),
            ([4100, 129, 4100], "8, 1, 1, 32, 4, 4"),
            ([3, 129, 4100], "8, 1, 1, 32, 1, 4"),
        ];
        for dtype in [DType::F32, DType::BF16] {
            let scalar = Scalar::new(dtype).unwrap();
            for ([outputs, inputs, together], template) in cases {
                let matrix = values(dtype, outputs * inputs, 7);
                for rows in (1..=17).chain([24, 33]) {
                    let size = Size {
                        rows,
                        inputs,
                        outputs,
                        together,
                    };
                    let shape = Shape {
                        rows: outputs,
                        cols: inputs,
                        scalar,
                    };
                    let launch = shape.launch(Family::Vector, false, size);
                    assert!(launch.kernel.to_string().contains(template), "{launch:?}");
                    let mut x = buffer(&backend, dtype, [rows, inputs]);
                    x.overwrite(&values(dtype, rows * inputs, 11 + rows as u64))
                        .unwrap();
                    same_as_gemv(
                        &backend,
                        dtype,
                        &matrix,
                        [outputs, inputs, together],
                        &x,
                        rows,
                    );
                }
            }
        }
    }

    /// A timed command buffer counts its steps: launches on whole buffers each take one; launches on parts of a buffer take one
    /// together, and one more after a barrier; a copy between launches takes one, and so starts the next launches' step.
    #[test]
    fn steps_count_launches_that_wait() {
        /// A launch from a row to a row: whole buffers, or the parts of `outs` at these rows (`None` reads the whole first row).
        enum Op {
            Whole(usize),
            Parts(Option<usize>, usize),
            Copy,
        }
        let backend = Backend::new().unwrap();
        let queue = backend.new_timed_queue().unwrap();
        let dtype = DType::F32;
        let n = 8;
        let mut weights = buffer(&backend, dtype, [n, n]);
        weights.overwrite(&values(dtype, n * n, 3)).unwrap();
        let shape = Shape {
            rows: n,
            cols: n,
            scalar: Scalar::new(dtype).unwrap(),
        };
        let size = Size {
            rows: 1,
            inputs: n,
            outputs: n,
            together: n,
        };
        let mut rows = [0, 1].map(|_| buffer(&backend, dtype, [1, n]));
        let outs = buffer(&backend, dtype, [3, n]);
        let cases = [
            (vec![Op::Whole(0), Op::Whole(1), Op::Whole(0)], 3),
            (
                vec![Op::Parts(None, 0), Op::Parts(None, 1), Op::Parts(None, 2)],
                1,
            ),
            (vec![Op::Parts(None, 0), Op::Parts(Some(0), 1)], 2),
            (vec![Op::Parts(None, 0), Op::Copy, Op::Parts(None, 1)], 3),
        ];
        for (ops, steps) in cases {
            let mut batch = queue.batch();
            for op in &ops {
                let (x, out) = match *op {
                    Op::Whole(at) => (super::view(&rows[at]), super::view(&rows[1 - at])),
                    Op::Parts(from, to) => {
                        let part = |row| super::view(&outs).part(dtype, row * n, n);
                        (from.map_or_else(|| super::view(&rows[0]), part), part(to))
                    }
                    Op::Copy => {
                        let [from, to] = &mut rows;
                        batch.copy(from, to).unwrap();
                        continue;
                    }
                };
                let arguments =
                    super::vector_arguments(super::view(&weights), x, out, size, n).unwrap();
                let chosen = shape.launch(Family::Vector, false, size);
                // SAFETY: the buffers hold the matrix and a row of `size`, and `outs` a row for each launch.
                unsafe { super::launch(&backend, &mut batch, &chosen, arguments).unwrap() };
            }
            let id = batch.id();
            queue.commit(batch).wait_host().unwrap();
            let ran = queue.take_times(id);
            let counted: usize = ran.iter().map(|ran| ran.steps).sum();
            assert_eq!(counted, steps, "{} operations", ops.len());
        }
    }

    /// The GPU time of a command buffer of 1 to 1,000 launches of `gemv` of one row with a 32 × 32 matrix, over their count: each
    /// launch reading the one before it (a barrier between) or all reading the same row (none); and the time from committing the buffer
    /// until the host sees it done. Medians of 30 rounds after 5.
    #[test]
    #[ignore = "a measurement, in release"]
    fn launch_cost() {
        let backend = Backend::new().unwrap();
        let queue = backend.new_timed_queue().unwrap();
        let dtype = DType::BF16;
        let n = 32;
        let mut weights = buffer(&backend, dtype, [n, n]);
        weights.overwrite(&values(dtype, n * n, 3)).unwrap();
        let shape = Shape {
            rows: n,
            cols: n,
            scalar: Scalar::new(dtype).unwrap(),
        };
        let size = Size {
            rows: 1,
            inputs: n,
            outputs: n,
            together: n,
        };
        let mut rows = [0, 1].map(|_| buffer(&backend, dtype, [1, n]));
        for row in &mut rows {
            row.overwrite(&values(dtype, n, 5)).unwrap();
        }
        let outs = buffer(&backend, dtype, [1000, n]);
        let median = |mut v: Vec<f64>| {
            v.sort_by(f64::total_cmp);
            v[v.len() / 2]
        };
        for chained in [true, false] {
            for launches in [1, 10, 100, 1000] {
                let (mut gpu, mut wall) = (Vec::new(), Vec::new());
                for round in 0..35 {
                    let mut batch = queue.batch();
                    for at in 0..launches {
                        let (x, out) = if chained {
                            (super::view(&rows[at % 2]), super::view(&rows[1 - at % 2]))
                        } else {
                            let out = super::view(&outs).part(dtype, at * n, n);
                            (super::view(&rows[0]), out)
                        };
                        let arguments =
                            super::vector_arguments(super::view(&weights), x, out, size, n)
                                .unwrap();
                        let chosen = shape.launch(Family::Vector, false, size);
                        // SAFETY: the buffers hold the matrix and a row of `size`, and `outs` a row for each launch.
                        unsafe { super::launch(&backend, &mut batch, &chosen, arguments).unwrap() };
                    }
                    let id = batch.id();
                    let began = std::time::Instant::now();
                    queue.commit(batch).wait_host().unwrap();
                    let took = began.elapsed().as_secs_f64() * 1e6;
                    let ran = queue.take_times(id);
                    if round >= 5 {
                        let times: Vec<_> =
                            ran.iter().map(|ran| ran.gpu.expect("GPU times")).collect();
                        assert!(!times.is_empty(), "no command buffer timed");
                        gpu.push(
                            times
                                .iter()
                                .map(|[start, end]| (end - start) * 1e6)
                                .sum::<f64>(),
                        );
                        wall.push(took);
                    }
                }
                let [gpu, wall] = [gpu, wall].map(median);
                println!(
                    "{}, {launches} launches: GPU {gpu:.1} µs ({:.2} a launch), commit to done {wall:.1} µs",
                    if chained { "chained" } else { "independent" },
                    gpu / f64::from(u32::try_from(launches).unwrap())
                );
            }
        }
    }

    /// Time a launch of `gemv` with a batch of each row against `gemv_rows`, for the shapes decoding runs most, which sets
    /// [`SHARED_FROM`]: from committing a batch of 200 launches of one matrix (20 of the largest) until it has run, the two kernels'
    /// batches alternating, medians of 40 rounds after 10.
    #[test]
    #[ignore = "a measurement, in release"]
    fn shared_reads_time_like_gemv_for_few_rows() {
        let backend = Backend::new().unwrap();
        let queue = backend.new_queue().unwrap();
        let dtype = DType::BF16;
        let scalar = Scalar::new(dtype).unwrap();
        for [outputs, inputs] in [
            [512, 2048],
            [2048, 512],
            [2048, 2048],
            [4096, 2048],
            [2048, 4096],
            [151_936, 2048],
        ] {
            let mut weights = buffer(&backend, dtype, [outputs, inputs]);
            weights
                .overwrite(&values(dtype, outputs * inputs, 3))
                .unwrap();
            let shape = Shape {
                rows: outputs,
                cols: inputs,
                scalar,
            };
            for rows in [1, 2, 3, 4, 6] {
                let size = Size {
                    rows,
                    inputs,
                    outputs,
                    together: outputs,
                };
                let mut x = buffer(&backend, dtype, [rows, inputs]);
                x.overwrite(&values(dtype, rows * inputs, 5)).unwrap();
                let out = buffer(&backend, dtype, [rows, outputs]);
                let launches = if outputs > 100_000 { 20 } else { 200 };
                let time = |shared: bool| {
                    let mut batch = queue.batch();
                    for _ in 0..launches {
                        let [matrix, x, out] = [&weights, &x, &out].map(super::view);
                        let arguments =
                            super::vector_arguments(matrix, x, out, size, inputs).unwrap();
                        let chosen = if shared {
                            let tile = rows.min(super::TILE);
                            let arguments =
                                arguments.constant(7, super::constant(rows).unwrap().to_ne_bytes());
                            (
                                shape.rows_launch(size, tile, rows.div_ceil(tile)),
                                arguments,
                            )
                        } else {
                            (shape.launch(Family::Vector, false, size), arguments)
                        };
                        // SAFETY: the buffers hold the matrix and the rows of `size`, which fits it.
                        unsafe {
                            super::launch(&backend, &mut batch, &chosen.0, chosen.1).unwrap();
                        };
                    }
                    let began = std::time::Instant::now();
                    queue.commit(batch).wait_host().unwrap();
                    began.elapsed().as_secs_f64() * 1e6 / f64::from(launches)
                };
                let mut times = [Vec::new(), Vec::new()];
                for round in 0..50 {
                    for shared in [round % 2 == 0, round % 2 != 0] {
                        let t = time(shared);
                        if round >= 10 {
                            times[usize::from(shared)].push(t);
                        }
                    }
                }
                let median = |v: &mut Vec<f64>| {
                    v.sort_by(f64::total_cmp);
                    v[v.len() / 2]
                };
                let [plain, shared] = times.each_mut().map(median);
                println!(
                    "{outputs}x{inputs}, {rows} rows: gemv {plain:.2} µs, gemv_rows {shared:.2} µs a launch, {:+.2}%",
                    100.0 * (shared / plain - 1.0)
                );
            }
        }
    }

    /// Every `bf16` matrix, or matrix of a stack, of the checkpoint in the folder `RHEON_CHECKPOINT` whose name contains `RHEON_MATCH`, at
    /// 1, 2 and 16 rows, as [`shared_reads_give_gemvs_bytes`] checks made-up ones; and a stack's matrices listed as experts, as
    /// [`listed_experts_give_gemvs_bytes`] checks made-up ones.
    #[test]
    #[ignore = "needs a checkpoint, its folder named by RHEON_CHECKPOINT and its tensors chosen by RHEON_MATCH"]
    fn shared_reads_give_gemvs_bytes_for_a_checkpoint() {
        use rheon_core::TensorSource as _;
        let dir = std::path::PathBuf::from(std::env::var("RHEON_CHECKPOINT").unwrap());
        let wanted = std::env::var("RHEON_MATCH").unwrap();
        // SAFETY: nothing changes the checkpoint's files while the test runs.
        let checkpoint = unsafe { rheon_weights_safetensors::Checkpoint::map(&dir) }.unwrap();
        let backend = Backend::new().unwrap();
        let dtype = DType::BF16;
        let names: Vec<String> = checkpoint
            .names()
            .filter(|name| name.contains(&wanted))
            .map(str::to_string)
            .collect();
        let (mut matrices, mut listed) = (0, 0);
        for name in &names {
            let tensor = checkpoint.tensor(name).unwrap();
            let (stack, [outputs, inputs]) = match tensor.desc().shape[..] {
                [outputs, inputs] => (1, [outputs, inputs]),
                [stack, outputs, inputs] => (stack, [outputs, inputs]),
                _ => continue,
            };
            if tensor.desc().dtype != dtype {
                continue;
            }
            let bytes = outputs * inputs * dtype.size_bytes();
            for at in 0..stack {
                let matrix = &tensor.bytes()[at * bytes..(at + 1) * bytes];
                for rows in [1, 2, 16] {
                    let mut x = buffer(&backend, dtype, [rows, inputs]);
                    x.overwrite(&values(dtype, rows * inputs, (at * 3 + rows) as u64))
                        .unwrap();
                    same_as_gemv(
                        &backend,
                        dtype,
                        matrix,
                        [outputs, inputs, outputs],
                        &x,
                        rows,
                    );
                }
                matrices += 1;
            }
            // A stack's matrices as the experts of one call, 64 at a time (more tiles than go inline), at 1, 2 and 16 rows each (listed
            // at 1 and 2, an expert's own launch at 16): whole, as down
            // is, and each matrix's halves as gate and up, as a stack of both is.
            if stack > 1 {
                let slices: Vec<&[u8]> = tensor.bytes().chunks_exact(bytes).collect();
                for group in slices.chunks(64) {
                    for rows in [1, 2, 16] {
                        let counts = vec![rows; group.len()];
                        listed_same_as_gemv(
                            &backend,
                            dtype,
                            [outputs, inputs],
                            [group, group],
                            &counts,
                        );
                        if outputs.is_multiple_of(2) {
                            let half = bytes / 2;
                            let [gates, ups]: [Vec<&[u8]>; 2] = [0, 1]
                                .map(|h| group.iter().map(|m| &m[h * half..][..half]).collect());
                            let shape = [outputs / 2, inputs];
                            listed_same_as_gemv(&backend, dtype, shape, [&gates, &ups], &counts);
                        }
                    }
                    listed += group.len();
                }
            }
        }
        assert!(matrices > 0, "no bf16 matrix named like {wanted:?}");
        println!(
            "{matrices} matrices of {} tensors, each at 1, 2 and 16 rows: gemv's bytes; {listed} of stacks as calls' experts, whole and in halves",
            names.len()
        );
    }

    /// Each matrix with its count.
    fn listed<'m>(matrices: &'m [Matrix], counts: &[usize]) -> Vec<(&'m Matrix, usize)> {
        matrices.iter().zip(counts.iter().copied()).collect()
    }

    /// Experts' gate and up (`matrices`, each `[outputs, inputs]` of `dtype`, `counts` rows each) in one listed launch, each to its own
    /// output, and the gates alone in another: every row gets the bytes `gemv` gives it alone with its expert's matrix, outputs filled
    /// with a byte of their own first. Fails unless all are equal.
    #[expect(clippy::too_many_lines, reason = "one oracle, its arms side by side")]
    fn listed_same_as_gemv(
        backend: &Backend,
        dtype: DType,
        [outputs, inputs]: [usize; 2],
        matrices: [&[&[u8]]; 2],
        counts: &[usize],
    ) {
        let named = format!(
            "{dtype:?} {outputs}x{inputs}, {counts:?} rows, addresses {}",
            backend.kernels.read_addresses()
        );
        let total: usize = counts.iter().sum();
        let matrix = |bytes: &&[u8]| {
            let view = TensorView::new(TensorDesc::new(dtype, [outputs, inputs]), bytes).unwrap();
            Linear::<Dense>::matrix(backend, &DenseMatrix::new(view).unwrap().into()).unwrap()
        };
        let [gates, ups]: [Vec<_>; 2] = matrices.map(|list| list.iter().map(matrix).collect());
        let mut x = buffer(backend, dtype, [total, inputs]);
        x.overwrite(&values(dtype, total * inputs, 99)).unwrap();
        let rows: Vec<usize> = (0..total).collect();
        let run = |record: &dyn Fn(&mut Batch, [View; 2]) -> Result<()>| {
            let outs = [0xa5, 0x5a].map(|poison| {
                let mut out = buffer(backend, dtype, [total, outputs]);
                out.overwrite(&vec![poison; total * outputs * dtype.size_bytes()])
                    .unwrap();
                out
            });
            let queue = backend.new_queue().unwrap();
            let mut batch = queue.batch();
            record(&mut batch, [&outs[0], &outs[1]].map(super::view)).unwrap();
            queue.commit(batch).wait_host().unwrap();
            outs.map(|out| out.to_bytes())
        };
        // Each expert's rows alone, with `gemv` and a batch of each row.
        let want = run(&|batch, outs| {
            let mut at = 0;
            for (e, &count) in counts.iter().enumerate().filter(|(_, count)| **count > 0) {
                for (matrices, out) in [(&gates, &outs[0]), (&ups, &outs[1])] {
                    let size = Size {
                        rows: count,
                        inputs,
                        outputs,
                        together: outputs,
                    };
                    let dense = matrices[e].dense().unwrap();
                    let x = super::view(&x).skip(dtype, at * inputs);
                    let out = out.clone().part(dtype, at * outputs, count * outputs);
                    let super::Weight::Plain(weight) = &dense.weight else {
                        unreachable!("plain");
                    };
                    let arguments = super::vector_arguments(weight.clone(), x, out, size, inputs)?;
                    let chosen = dense.shape.launch(Family::Vector, false, size);
                    // SAFETY: the buffers hold the matrix and the expert's rows.
                    unsafe { super::launch(backend, batch, &chosen, arguments) }?;
                }
                at += count;
            }
            Ok(())
        });
        let [gates, ups] = [listed(&gates, counts), listed(&ups, counts)];
        let got = run(&|batch, outs| {
            // SAFETY: `x` holds every row, which follow each other, and each output a row for each.
            unsafe {
                super::gathered_both(
                    backend,
                    batch,
                    dtype,
                    [Stored; 2],
                    [&gates, &ups],
                    (&super::view(&x), &rows),
                    [&outs[0], &outs[1]],
                    [inputs, outputs],
                )
            }
        });
        assert_eq!(want, got, "gate and up, {named}");
        let alone = run(&|batch, outs| {
            // SAFETY: as above.
            unsafe {
                super::gathered(
                    backend,
                    batch,
                    dtype,
                    Stored,
                    &gates,
                    (&super::view(&x), &rows),
                    &outs[0],
                    [inputs, outputs],
                )
            }
        });
        assert_eq!(want[0], alone[0], "one product, {named}");
        // The same matrices escaped, where they can be.
        let escaped = |list: &[&[u8]]| -> Option<Vec<Matrix>> {
            list.iter()
                .map(|bytes| escaped_matrix(backend, dtype, bytes, [outputs, inputs]))
                .collect()
        };
        let (Some(gates), Some(ups)) = (escaped(matrices[0]), escaped(matrices[1])) else {
            return;
        };
        let [gates, ups] = [listed(&gates, counts), listed(&ups, counts)];
        let got = run(&|batch, outs| {
            // SAFETY: as above.
            unsafe {
                super::gathered_both(
                    backend,
                    batch,
                    dtype,
                    [Stored; 2],
                    [&gates, &ups],
                    (&super::view(&x), &rows),
                    [&outs[0], &outs[1]],
                    [inputs, outputs],
                )
            }
        });
        assert_eq!(want, got, "escaped gate and up, {named}");
    }

    /// Values of a `bf16` matrix that escape: most of few exponents, some far smaller.
    fn escaping(count: usize, seed: u64) -> Vec<u8> {
        let base = values(DType::BF16, count, seed);
        (base.as_chunks::<2>().0.iter().enumerate())
            .flat_map(|(at, pair)| {
                let value = half::bf16::from_le_bytes(*pair).to_f32();
                let scaled = if at % 11 == 4 {
                    value * 2.0_f32.powi(-30 - i32::try_from(at % 9).unwrap())
                } else {
                    value
                };
                half::bf16::from_f32(scaled).to_le_bytes()
            })
            .collect()
    }

    /// Every product of an escaped `bf16` matrix gives the plain one's bytes: forward in place, at every template an escaped matrix
    /// picks, its last tile whole and partial, and decoded first from a number of rows; transposed, biased and as embeddings decoded
    /// first.
    #[test]
    fn escaped_products_give_the_plain_ones_bytes() {
        // Read in place, and decoded first from 4 rows.
        for backend in [
            Backend::new().unwrap(),
            Backend::new().unwrap().with_escaped_decoded_from(Some(4)),
        ] {
            let dtype = DType::BF16;
            for [outputs, inputs] in [[20, 128], [5, 1152], [3, 256], [48, 2048], [4096, 128]] {
                let bytes = escaping(outputs * inputs, 7);
                let view =
                    TensorView::new(TensorDesc::new(dtype, [outputs, inputs]), &bytes).unwrap();
                let plain =
                    Linear::<Dense>::matrix(&backend, &DenseMatrix::new(view).unwrap().into())
                        .unwrap();
                let escaped = escaped_matrix(&backend, dtype, &bytes, [outputs, inputs]).unwrap();
                let named = format!("{outputs}x{inputs}");
                for rows in [1, 2, 3, 8, 9, 16, 17, 32, 64, 128] {
                    for transposed in [false, true] {
                        let [ins, outs] = if transposed {
                            [outputs, inputs]
                        } else {
                            [inputs, outputs]
                        };
                        let mut x = buffer(&backend, dtype, [rows, ins]);
                        x.overwrite(&values(dtype, rows * ins, 3)).unwrap();
                        let size = Size {
                            rows,
                            inputs: ins,
                            outputs: outs,
                            together: outs,
                        };
                        let product = |matrix: &Matrix, poison| {
                            written(
                                &backend,
                                buffer(&backend, dtype, [rows, outs]),
                                poison,
                                |batch, out| {
                                    // SAFETY: the buffers hold the matrix and the rows of `size`, which fits it.
                                    unsafe {
                                        super::dense_product(
                                            &backend,
                                            batch,
                                            dtype,
                                            transposed,
                                            matrix.dense().unwrap(),
                                            super::view(&x),
                                            out,
                                            size,
                                        )
                                    }
                                },
                            )
                        };
                        assert_eq!(
                            product(&escaped, 0x5a),
                            product(&plain, 0xa5),
                            "{named}, {rows} rows, transposed {transposed}"
                        );
                    }
                }
                // Biased, and rows as embeddings.
                let mut x = buffer(&backend, dtype, [2, inputs]);
                x.overwrite(&values(dtype, 2 * inputs, 5)).unwrap();
                let mut bias = buffer(&backend, DType::F32, [outputs]);
                bias.overwrite(&values(DType::F32, outputs, 6)).unwrap();
                let biased = |matrix: &Matrix| {
                    let out = buffer(&backend, dtype, [2, outputs]);
                    let queue = backend.new_queue().unwrap();
                    let mut batch = queue.batch();
                    super::biased(&backend, &mut batch, dtype, Stored, matrix, &bias, &x, &out)
                        .unwrap();
                    queue.commit(batch).wait_host().unwrap();
                    out.to_bytes()
                };
                assert_eq!(biased(&escaped), biased(&plain), "{named}, biased");
                let tokens = buffer(&backend, DType::U32, [3]);
                let ids: Vec<u8> = [0_u32, u32::try_from(outputs - 1).unwrap(), 1]
                    .iter()
                    .flat_map(|t| t.to_le_bytes())
                    .collect();
                let mut tokens = tokens;
                tokens.overwrite(&ids).unwrap();
                let embedded = |matrix: &Matrix| {
                    let out = buffer(&backend, dtype, [3, inputs]);
                    let queue = backend.new_queue().unwrap();
                    let mut batch = queue.batch();
                    super::embed_rows(&backend, &mut batch, dtype, matrix, (&tokens, false), &out)
                        .unwrap();
                    queue.commit(batch).wait_host().unwrap();
                    out.to_bytes()
                };
                assert_eq!(embedded(&escaped), embedded(&plain), "{named}, embedded");
            }
        }
    }

    /// A call of plain and escaped experts, listed or an expert's own launch: each row the bytes it has with the plain matrices.
    #[test]
    fn plain_and_escaped_experts_in_one_call() {
        let backend = Backend::new().unwrap();
        let (dtype, [outputs, inputs]) = (DType::BF16, [48, 256]);
        let bytes: Vec<_> = (0..4)
            .map(|seed| escaping(outputs * inputs, seed))
            .collect();
        let plain: Vec<Matrix> = (bytes.iter())
            .map(|b| {
                let view = TensorView::new(TensorDesc::new(dtype, [outputs, inputs]), b).unwrap();
                Linear::<Dense>::matrix(&backend, &DenseMatrix::new(view).unwrap().into()).unwrap()
            })
            .collect();
        let mixed: Vec<Matrix> = (bytes.iter().enumerate())
            .map(|(at, b)| {
                if at % 3 == 0 {
                    let view =
                        TensorView::new(TensorDesc::new(dtype, [outputs, inputs]), b).unwrap();
                    Linear::<Dense>::matrix(&backend, &DenseMatrix::new(view).unwrap().into())
                        .unwrap()
                } else {
                    escaped_matrix(&backend, dtype, b, [outputs, inputs]).unwrap()
                }
            })
            .collect();
        for counts in [[1, 2, 1, 2], [1, 4, 3, 2]] {
            let total: usize = counts.iter().sum();
            let mut x = buffer(&backend, dtype, [total, inputs]);
            x.overwrite(&values(dtype, total * inputs, 8)).unwrap();
            let rows: Vec<usize> = (0..total).collect();
            let product = |matrices: &[Matrix], poison| {
                let matrices = listed(matrices, &counts);
                written(
                    &backend,
                    buffer(&backend, dtype, [total, outputs]),
                    poison,
                    |batch, out| {
                        // SAFETY: `x` holds every row, which follow each other, and `out` a row for each.
                        unsafe {
                            super::gathered(
                                &backend,
                                batch,
                                dtype,
                                Stored,
                                &matrices,
                                (&super::view(&x), &rows),
                                &out,
                                [inputs, outputs],
                            )
                        }
                    },
                )
            };
            assert_eq!(product(&mixed, 0x5a), product(&plain, 0xa5), "{counts:?}");
        }
    }

    /// GPU time of 16 escaped experts' gate projections (two layers' worth of picks' gate and up), each an expert's own launch, read in place against decoded first and
    /// then read plain, at 4 to 128 rows an expert, Qwen4's expert shape. Medians of 20 rounds after 5, from a second pass over the counts.
    #[test]
    #[ignore = "a measurement, in release"]
    fn escaped_in_place_against_decoded_first() {
        let backend = Backend::new().unwrap();
        let queue = backend.new_timed_queue().unwrap();
        let (dtype, [outputs, inputs]) = (DType::BF16, [512, 2048]);
        let experts: Vec<Matrix> = (0..16_u64)
            .map(|seed| {
                escaped_matrix(
                    &backend,
                    dtype,
                    &escaping(outputs * inputs, seed),
                    [outputs, inputs],
                )
                .unwrap()
            })
            .collect();
        let time = |record: &dyn Fn(&mut Batch) -> Result<()>| {
            let mut times = Vec::new();
            for round in 0..25 {
                let mut batch = queue.batch();
                record(&mut batch).unwrap();
                let id = batch.id();
                queue.commit(batch).wait_host().unwrap();
                let ran = queue.take_times(id);
                if round >= 5 {
                    times.push(
                        ran.iter()
                            .map(|ran| ran.gpu.map(|[a, b]| (b - a) * 1e6).expect("GPU times"))
                            .sum::<f64>(),
                    );
                }
            }
            times.sort_by(f64::total_cmp);
            times[times.len() / 2]
        };
        for (pass, rows) in [0, 1]
            .into_iter()
            .flat_map(|pass| [4, 8, 12, 16, 24, 32, 64, 128].map(|rows| (pass, rows)))
        {
            let mut x = buffer(&backend, dtype, [rows, inputs]);
            x.overwrite(&values(dtype, rows * inputs, 2)).unwrap();
            let out = buffer(&backend, dtype, [16 * rows, outputs]);
            let part = |e: usize| super::view(&out).part(dtype, e * rows * outputs, rows * outputs);
            let size = Size {
                rows,
                inputs,
                outputs,
                together: outputs,
            };
            let in_place = time(&|batch| {
                for (e, matrix) in experts.iter().enumerate() {
                    // SAFETY: the buffers hold the rows of `size`, which fits the matrix.
                    unsafe {
                        super::dense_product(
                            &backend,
                            batch,
                            dtype,
                            false,
                            matrix.dense().unwrap(),
                            super::view(&x),
                            part(e),
                            size,
                        )
                    }?;
                }
                Ok(())
            });
            let decoded = time(&|batch| {
                for (e, matrix) in experts.iter().enumerate() {
                    let dense = matrix.dense().unwrap();
                    let weight = dense.plain(&backend, batch)?;
                    // SAFETY: as above, the weight decoded.
                    unsafe {
                        super::forward_rows(
                            &backend,
                            batch,
                            &dense.shape,
                            [weight, super::view(&x), part(e)],
                            size,
                            inputs,
                        )
                    }?;
                }
                Ok(())
            });
            if pass == 0 {
                continue;
            }
            println!(
                "{rows} rows an expert: in place {in_place:.0} µs, decoded first {decoded:.0} µs, {:+.1}%",
                100.0 * (decoded / in_place - 1.0)
            );
        }
    }

    /// Dense experts' places for routes on the device need a GPU that reads by address; without, there are none, and the route lands.
    #[cfg(feature = "quant-mlx")]
    #[test]
    fn dense_places_need_reads_by_address() {
        let backend = Backend::new().unwrap();
        let (dtype, shape) = (DType::BF16, [16, 128]);
        let bytes = escaping(shape[0] * shape[1], 1);
        let matrix = escaped_matrix(&backend, dtype, &bytes, shape).unwrap();
        let matrices = [Some(&matrix), None];
        let with = super::DensePlaces::new(&backend, dtype, &matrices).unwrap();
        assert_eq!(with.is_some(), backend.kernels.read_addresses());
        let without = backend.clone().without_addresses();
        assert!(
            super::DensePlaces::new(&without, dtype, &matrices)
                .unwrap()
                .is_none()
        );
        let usage = super::Usage::new(super::Operation::Routed, dtype, Stored);
        let layout = rheon_core::DenseLayout::Plain(dtype);
        assert!(super::Stored::reads(&layout, &without, usage).is_err());
    }

    /// The decoder gives the host's decode; a corrupt count reads a wrong exponent but stays within the escapes.
    #[test]
    fn the_decoder_is_the_hosts_and_stays_within_the_escapes() {
        let backend = Backend::new().unwrap();
        let (dtype, shape) = (DType::BF16, [6, 384]);
        let bytes = escaping(shape[0] * shape[1], 9);
        let view = TensorView::new(TensorDesc::new(dtype, shape), &bytes).unwrap();
        let (layout, parts) =
            rheon_core::escape(&rheon_core::DenseLayout::Plain(dtype), shape, &[view])
                .unwrap()
                .unwrap();
        let rheon_core::DenseLayout::Escaped { escapes } = layout else {
            unreachable!("escaped");
        };
        assert!(escapes > 0);
        let decode = |parts: &[Vec<u8>]| {
            let descs = rheon_core::escaped::parts(shape[0], shape[1], escapes).unwrap();
            let views: Vec<View> = (descs.into_iter().zip(parts))
                .map(|(desc, bytes)| {
                    super::copy(&backend, &TensorView::new(desc, bytes).unwrap(), 0).unwrap()
                })
                .collect();
            let parts =
                crate::escaped::Parts::new(views.try_into().unwrap(), shape, escapes).unwrap();
            let queue = backend.new_queue().unwrap();
            let mut batch = queue.batch();
            let matrix_shape = Shape {
                rows: shape[0],
                cols: shape[1],
                scalar: Scalar::Bf16,
            };
            // SAFETY: the parts are a matrix of the shape.
            let out =
                unsafe { crate::escaped::decoded(&backend, &mut batch, &matrix_shape, &parts) }
                    .unwrap();
            queue.commit(batch).wait_host().unwrap();
            out.allocation().read()
        };
        assert_eq!(decode(&parts), bytes);
        // Every row's start past the escapes: each escape reads the last one, within the tensor.
        let mut corrupt = parts.clone();
        for row in 0..shape[0] {
            corrupt[3][row * 4..][..4].copy_from_slice(&u32::MAX.to_le_bytes());
        }
        let got = decode(&corrupt);
        let last = *parts[4].last().unwrap();
        let host = |codes: &[u8], at: usize| {
            let next = codes.get(at * 3 / 8 + 1).copied().unwrap_or(0);
            ((u16::from(codes[at * 3 / 8]) | (u16::from(next) << 8)) >> (at * 3 % 8)) & 7
        };
        let row_codes = shape[1] / 8 * 3;
        for (at, (got, want)) in got
            .as_chunks::<2>()
            .0
            .iter()
            .zip(bytes.as_chunks::<2>().0)
            .enumerate()
        {
            let (row, col) = (at / shape[1], at % shape[1]);
            let code = host(&parts[1][row * row_codes..], col);
            let want = u16::from_le_bytes(*want);
            let want = if code == 7 {
                (want & 0x807f) | (u16::from(last) << 7)
            } else {
                want
            };
            assert_eq!(u16::from_le_bytes(*got), want, "{row}, {col}");
        }
    }

    /// A matrix without escapes whose code says escape reads exponents[7], a zero.
    #[test]
    fn a_matrix_without_escapes_reads_a_zero_exponent_for_a_corrupt_code() {
        let backend = Backend::new().unwrap();
        let (dtype, shape) = (DType::BF16, [2, 128]);
        let bytes: Vec<u8> = (0..256_u16)
            .flat_map(|i| ((120 + i % 7) << 7 | (i % 128)).to_le_bytes())
            .collect();
        let view = TensorView::new(TensorDesc::new(dtype, shape), &bytes).unwrap();
        let (layout, mut parts) =
            rheon_core::escape(&rheon_core::DenseLayout::Plain(dtype), shape, &[view])
                .unwrap()
                .unwrap();
        assert_eq!(layout, rheon_core::DenseLayout::Escaped { escapes: 0 });
        // Weight 0's code, 7.
        parts[1][0] |= 7;
        let descs = rheon_core::escaped::parts(shape[0], shape[1], 0).unwrap();
        let views: Vec<View> = (descs.into_iter().zip(&parts))
            .map(|(desc, bytes)| {
                super::copy(&backend, &TensorView::new(desc, bytes).unwrap(), 0).unwrap()
            })
            .collect();
        let parts_on = crate::escaped::Parts::new(views.try_into().unwrap(), shape, 0).unwrap();
        let queue = backend.new_queue().unwrap();
        let mut batch = queue.batch();
        let matrix_shape = Shape {
            rows: shape[0],
            cols: shape[1],
            scalar: Scalar::Bf16,
        };
        // SAFETY: the parts are a matrix of the shape.
        let out =
            unsafe { crate::escaped::decoded(&backend, &mut batch, &matrix_shape, &parts_on) }
                .unwrap();
        queue.commit(batch).wait_host().unwrap();
        let got = out.allocation().read();
        assert_eq!(
            u16::from_le_bytes([got[0], got[1]]),
            u16::from_le_bytes([bytes[0], bytes[1]]) & 0x807f
        );
        assert_eq!(got[2..], bytes[2..]);
    }

    /// An escaped record, its parts packed as a record lays them out, read through the loader, gives the plain matrix's products.
    #[test]
    fn a_packed_escaped_record_gives_the_plain_products() {
        let backend = Backend::new().unwrap();
        let (dtype, shape) = (DType::BF16, [64, 256]);
        let bytes = escaping(shape[0] * shape[1], 12);
        let view = TensorView::new(TensorDesc::new(dtype, shape), &bytes).unwrap();
        let (layout, parts) = rheon_core::escape(
            &rheon_core::DenseLayout::Plain(dtype),
            shape,
            std::slice::from_ref(&view),
        )
        .unwrap()
        .unwrap();
        let record = rheon_core::RecordLayout::new([(shape[0], shape[1], layout)]).unwrap();
        let packed = record.pack(parts.iter().map(Vec::as_slice)).unwrap();
        let allocation =
            std::sync::Arc::new(super::Allocation::new(&backend, packed.len()).unwrap());
        allocation.write(0, &packed).unwrap();
        let matrix =
            super::Stored::matrix(&layout, shape, &record.matrices()[0].parts, &allocation)
                .unwrap();
        let plain =
            Linear::<Dense>::matrix(&backend, &DenseMatrix::new(view).unwrap().into()).unwrap();
        for rows in [1, 2, 5, 16] {
            let mut x = buffer(&backend, dtype, [rows, shape[1]]);
            x.overwrite(&values(dtype, rows * shape[1], 3)).unwrap();
            let size = Size {
                rows,
                inputs: shape[1],
                outputs: shape[0],
                together: shape[0],
            };
            let product = |matrix: &Matrix, poison| {
                written(
                    &backend,
                    buffer(&backend, dtype, [rows, shape[0]]),
                    poison,
                    |batch, out| {
                        // SAFETY: the buffers hold the matrix and the rows of `size`, which fits it.
                        unsafe {
                            super::dense_product(
                                &backend,
                                batch,
                                dtype,
                                false,
                                matrix.dense().unwrap(),
                                super::view(&x),
                                out,
                                size,
                            )
                        }
                    },
                )
            };
            assert_eq!(product(&matrix, 0x5a), product(&plain, 0xa5), "{rows} rows");
        }
        // Read in place where dispatch reads it in place; elsewhere decoded, to a plain bf16 matrix.
        let usage = |operation| super::Usage::new(operation, dtype, Stored);
        for (operation, in_place) in [
            (super::Operation::Forward, true),
            (super::Operation::Gathered, true),
            (super::Operation::Routed, true),
            (super::Operation::Transposed, false),
            (super::Operation::Biased, false),
            (super::Operation::Embedding, false),
            (super::Operation::Turns, false),
            (super::Operation::Picked, false),
        ] {
            let read = rheon_layers::base::reading(&backend, usage(operation), &layout).unwrap();
            let want = if in_place {
                rheon_layers::base::Reading::Direct
            } else {
                rheon_layers::base::Reading::Decode(rheon_core::DenseLayout::Plain(dtype))
            };
            assert_eq!(read, want, "{operation:?}");
        }
    }

    /// The matrix of `bytes`, `shape` of `dtype`, escaped, its parts each a buffer of its own; `None` if it can't be.
    fn escaped_matrix(
        backend: &Backend,
        dtype: DType,
        bytes: &[u8],
        shape: [usize; 2],
    ) -> Option<Matrix> {
        let view = TensorView::new(TensorDesc::new(dtype, shape), bytes).unwrap();
        let (layout, parts) =
            rheon_core::escape(&rheon_core::DenseLayout::Plain(dtype), shape, &[view]).unwrap()?;
        let rheon_core::DenseLayout::Escaped { escapes } = layout else {
            unreachable!("escaped");
        };
        let descs = rheon_core::escaped::parts(shape[0], shape[1], escapes).unwrap();
        let views: Vec<View> = (descs.into_iter().zip(&parts))
            .map(|(desc, bytes)| {
                super::copy(backend, &TensorView::new(desc, bytes).unwrap(), 0).unwrap()
            })
            .collect();
        let parts = crate::escaped::Parts::new(views.try_into().unwrap(), shape, escapes).unwrap();
        Some(Matrix(Kind::Dense(Unquantized {
            weight: super::Weight::Escaped(Box::new(parts)),
            shape: Shape {
                rows: shape[0],
                cols: shape[1],
                scalar: Scalar::Bf16,
            },
        })))
    }

    /// [`listed_same_as_gemv`] for every template, both types: experts of 0 to 2 rows, listed, one launch a call; of 0 to 17, which
    /// launch an expert from 3 rows; and without reads by address, where the experts launch one by one.
    #[test]
    fn listed_experts_give_gemvs_bytes() {
        let calls = [[1, 2, 0, 2, 1, 1, 2, 1], [3, 0, 5, 1, 9, 2, 17, 8]];
        // More tiles than a launch takes inline.
        let many = [1; 200];
        for backend in [
            Backend::new().unwrap(),
            Backend::new().unwrap().without_addresses(),
        ] {
            for dtype in [DType::F32, DType::BF16] {
                for [outputs, inputs] in [
                    [40, 64],
                    [3, 48],
                    [20, 330],
                    [5, 1025],
                    [48, 512],
                    [64, 4096],
                    [4096, 130],
                    [5, 1152],
                    [3, 256],
                    [4096, 128],
                ] {
                    let bytes: Vec<_> = (0..16)
                        .map(|seed| values(dtype, outputs * inputs, seed))
                        .collect();
                    let slices: Vec<&[u8]> = bytes.iter().map(Vec::as_slice).collect();
                    let (gates, ups) = slices.split_at(8);
                    for counts in &calls {
                        listed_same_as_gemv(
                            &backend,
                            dtype,
                            [outputs, inputs],
                            [gates, ups],
                            counts,
                        );
                    }
                    if [outputs, inputs] == [40, 64] {
                        let lists = [gates, ups].map(|list| list.repeat(25));
                        listed_same_as_gemv(
                            &backend,
                            dtype,
                            [outputs, inputs],
                            [&lists[0], &lists[1]],
                            &many,
                        );
                    }
                }
            }
        }
    }

    /// GPU time of a call of experts' gate and up, as dispatched (listed where every expert takes fewer than [`SHARED_FROM`] rows)
    /// against a launch per expert (the device read as if it couldn't by address),
    /// for Qwen4's expert shapes: a prompt chunk's picks (512 rows, 8 picks each over 256 experts, counts from a fixed draw) and a
    /// decode round's (16 experts of one or two rows). Medians of 20 rounds after 5.
    #[test]
    #[ignore = "a measurement, in release"]
    fn listed_time_like_per_expert() {
        let dtype = DType::BF16;
        let mut state = 7_u64;
        let mut prompt = vec![0_usize; 256];
        for _ in 0..512 * 8 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            // Skewed: lower experts picked more often.
            let draw = (state >> 33) % 65_536;
            prompt[usize::try_from(draw * draw / 65_536 * 256 / 65_536).unwrap()] += 1;
        }
        let decode: Vec<usize> = (0..16).map(|e| 1 + e % 2).collect();
        let backend_lists = Backend::new().unwrap().kernels.read_addresses();
        let cases = [
            ("prompt", prompt),
            ("decode", decode),
            ("16 each", vec![16; 256]),
            ("8 each", vec![8; 256]),
            ("1 each", vec![1; 64]),
        ];
        for (name, counts) in cases {
            let total: usize = counts.iter().sum();
            for [outputs, inputs] in [[512, 2048], [2048, 512]] {
                let mut times = Vec::new();
                for backend in [
                    Backend::new().unwrap(),
                    Backend::new().unwrap().without_addresses(),
                ] {
                    let queue = backend.new_timed_queue().unwrap();
                    let matrix = |seed| {
                        let bytes = values(dtype, outputs * inputs, seed);
                        let view =
                            TensorView::new(TensorDesc::new(dtype, [outputs, inputs]), &bytes)
                                .unwrap();
                        Linear::<Dense>::matrix(&backend, &DenseMatrix::new(view).unwrap().into())
                            .unwrap()
                    };
                    let [gates, ups]: [Vec<_>; 2] = [0, 1].map(|at| {
                        (0..counts.len() as u64)
                            .map(|e| matrix(e * 2 + at))
                            .collect()
                    });
                    let mut x = buffer(&backend, dtype, [total, inputs]);
                    x.overwrite(&values(dtype, total * inputs, 9)).unwrap();
                    let outs = [0, 1].map(|_| buffer(&backend, dtype, [total, outputs]));
                    let rows: Vec<usize> = (0..total).collect();
                    let [gates, ups] = [listed(&gates, &counts), listed(&ups, &counts)];
                    let mut gpu = Vec::new();
                    for round in 0..25 {
                        let mut batch = queue.batch();
                        // SAFETY: `x` holds every row, which follow each other, and each output a row for each.
                        unsafe {
                            super::gathered_both(
                                &backend,
                                &mut batch,
                                dtype,
                                [Stored; 2],
                                [&gates, &ups],
                                (&super::view(&x), &rows),
                                [&outs[0], &outs[1]].map(super::view).each_ref(),
                                [inputs, outputs],
                            )
                        }
                        .unwrap();
                        let id = batch.id();
                        queue.commit(batch).wait_host().unwrap();
                        let ran = queue.take_times(id);
                        if round >= 5 {
                            gpu.push(
                                ran.iter()
                                    .map(|ran| {
                                        ran.gpu.map(|[a, b]| (b - a) * 1e6).expect("GPU times")
                                    })
                                    .sum::<f64>(),
                            );
                        }
                    }
                    gpu.sort_by(f64::total_cmp);
                    times.push(gpu[gpu.len() / 2]);
                }
                println!(
                    "{name}, {outputs}x{inputs}, {total} rows over {} experts: {} {:.1} µs, per expert {:.1} µs, {:+.1}%",
                    counts.iter().filter(|&&c| c > 0).count(),
                    if backend_lists && counts.iter().all(|&c| c < super::SHARED_FROM) {
                        "listed"
                    } else {
                        "an expert's own launch (as dispatched)"
                    },
                    times[0],
                    times[1],
                    100.0 * (times[0] / times[1] - 1.0)
                );
            }
        }
    }

    /// Listed experts whose matrix's offsets don't fit record nothing; experts whose rows only together pass 2^31 bytes of `x`, or
    /// start at row 2^31, are listed, as each tile's offsets start at its own rows. Nothing is committed: no buffer holds those rows.
    #[test]
    fn listed_offsets_are_a_matrix_and_a_tile() {
        let backend = Backend::new().unwrap();
        let small = buffer(&backend, DType::BF16, [1]);
        // Room for each expert's outputs.
        let out = buffer(&backend, DType::BF16, [2, 65_536]);
        let matrix = |[rows, cols]: [usize; 2]| {
            Matrix(Kind::Dense(Unquantized {
                weight: super::Weight::Plain(super::view(&small)),
                shape: shape([rows, cols]),
            }))
        };
        let far = [600_000, 1 << 31];
        let cases = [
            ([65_536, 65_536], 0, false),
            ([4096, 4096], far[0], true),
            ([16, 16], far[1], true),
        ];
        for (ends, far, listed) in cases {
            // Without reads by address, each expert's rows are a view of `x`'s own, which this one doesn't hold.
            if listed && !backend.kernels.read_addresses() {
                continue;
            }
            let matrix = matrix(ends);
            let mut batch = backend.new_queue().unwrap().batch();
            // SAFETY: nothing is committed.
            let got = unsafe {
                super::gathered(
                    &backend,
                    &mut batch,
                    DType::BF16,
                    Stored,
                    &[(&matrix, 1), (&matrix, 1)],
                    (&super::view(&small), &[0, far]),
                    &super::view(&out),
                    ends,
                )
            };
            if listed {
                got.unwrap();
                assert_eq!(batch.launches().len(), 1);
            } else {
                assert_matches!(got, Err(Error::Capability(_)));
                assert!(batch.steps.is_empty());
            }
        }
    }

    /// The shape is far larger than the buffer, so a launch would go out of bounds.
    #[test]
    fn products_whose_offsets_do_not_fit_record_nothing() {
        let backend = Backend::new().unwrap();
        let small = buffer(&backend, DType::BF16, [1]);
        let matrix = Unquantized {
            weight: super::Weight::Plain(super::view(&small)),
            shape: shape([65_536, 65_536]),
        };
        let x = buffer(&backend, DType::BF16, [65_536]);
        for transposed in [false, true] {
            let mut batch = backend.new_queue().unwrap().batch();
            let view = || super::view(&x);
            let size = Size {
                rows: 1,
                inputs: 65_536,
                outputs: 65_536,
                together: 65_536,
            };
            let dtype = DType::BF16;
            let (batch_, x, out) = (&mut batch, view(), view());
            // SAFETY: nothing is committed.
            let got = unsafe {
                dense_product(&backend, batch_, dtype, transposed, &matrix, x, out, size)
            };
            assert_matches!(got, Err(Error::Capability(_)));
            assert!(batch.steps.is_empty());
        }
    }
}
