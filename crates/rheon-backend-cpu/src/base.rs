//! Matrices, embeddings and norms.

#[cfg(feature = "quant-fp")]
use std::array;
use std::{
    borrow::Cow,
    ops::Range,
    sync::{Arc, Mutex, PoisonError},
};

use rheon_core::{
    BlockEncoding, CacheRows, Completion as _, DType, Dense, DenseLayout, DenseTensors, Error,
    EscapedMatrix, HostMatrix as _, Layout, Lease, QuantFormat, Result, TensorDesc, TensorView,
    WeightArithmetic, backend::DeviceBuffer as _,
};
use rheon_layers::base::{
    Add, BestTokens, BiasedLinear, Binary, ChooseTokens, Choosing, CopyRows, Elementwise,
    Embedding, ExactGroupedLinear, ExactLinear, GroupedLinear, GroupedLinearTransposed, LayerNorm,
    Linear, NormParams, Outcome, Reads, RmsNorm, RmsNormOnce, RoundBlocks, RowBlockMax, Unary,
    Usage, check_layer_norm, check_pack_blocks, check_round_blocks, check_row_block_max,
};

#[cfg(feature = "quant-mlx")]
use half::bf16;
#[cfg(feature = "quant-fp")]
use rheon_core::arithmetic::{TOGETHER, dot_each, dots_of};
#[cfg(feature = "quant-fp")]
use rheon_quant_fp::{BlockFloat, BlockLayout, BlockTensors, Split};
#[cfg(feature = "quant-mlx")]
use rheon_quant_mlx::{Affine, AffineLayout, AffineTensors, AffineWeight};
use rheon_sample::{Chooser, Limit, choose_counted};

use crate::{
    Backend, Batch, Buffer, Command, Uses, cores,
    element::{Element, decode},
    math::{dots, inverse_rms, layer_norm, rms_norm, unary},
    moe::Stored as RecordPartMatrix,
};

/// The CPU cannot load or use a matrix with these dimensions.
#[derive(Debug, thiserror::Error)]
pub enum MatrixError {
    /// The shape is empty or does not match the value count.
    #[error("{actual} values for a [{rows}, {cols}] matrix")]
    Dense {
        /// Number of rows.
        rows: usize,
        /// Number of columns.
        cols: usize,
        /// Observed value.
        actual: usize,
    },
    /// A block matrix has an empty axis.
    #[error("empty [{rows}, {cols}] matrix")]
    Empty {
        /// Number of rows.
        rows: usize,
        /// Number of columns.
        cols: usize,
    },
    /// The requested embedding row is absent.
    #[error("token {row} of {rows}")]
    Token {
        /// Row index.
        row: usize,
        /// Number of rows.
        rows: usize,
    },
    /// The matrix dimensions do not fit the operation.
    #[error("a {actual:?} matrix where {expected:?} is needed")]
    Shape {
        /// Observed value.
        actual: [usize; 2],
        /// Required value.
        expected: [usize; 2],
    },
    /// The layout requires a fixed number of tensors.
    #[error("{actual} tensor parts, expected {expected}")]
    Parts {
        /// Observed value.
        actual: usize,
        /// Required value.
        expected: usize,
    },
    /// The escaped matrix dimensions or exception count are wrong.
    #[error(
        "escaped matrix {actual:?} with {escapes} escapes, expected {expected:?} with {declared}"
    )]
    Escaped {
        /// Observed value.
        actual: [usize; 2],
        /// Required value.
        expected: [usize; 2],
        /// Number of exceptions in the tensor.
        escapes: usize,
        /// Exception count in the layout.
        declared: usize,
    },
    /// Grouped products need at least one matrix.
    #[error("grouped products of no groups")]
    EmptyGroup,
    /// Grouped matrices require the same dimensions.
    #[error("group matrix {actual:?} differs from {expected:?}")]
    Group {
        /// Observed value.
        actual: [usize; 2],
        /// Required value.
        expected: [usize; 2],
    },
}

/// Unsupported CPU scalar or storage arithmetic.
#[derive(Debug, thiserror::Error)]
pub enum StorageError {
    /// Rounded products need both operands in bf16.
    #[error(
        "rounded weights need bf16 scales and activations, got {dtype:?} activations, bf16 scales: {scales_bf16}"
    )]
    Rounded {
        /// Element type.
        dtype: DType,
        /// Whether the scale type supports bf16 rounding.
        scales_bf16: bool,
    },
    /// Escaped weights are unsupported inside a block layout.
    #[error("escaped matrices in a block layout")]
    EscapedBlock,
    /// Activations must be f32 or bf16.
    #[error("unsupported activation type {dtype:?}")]
    Activation {
        /// Element type.
        dtype: DType,
    },
    /// Plain weights must be floating point.
    #[error("unsupported plain weight type {dtype:?}")]
    Weights {
        /// Element type.
        dtype: DType,
    },
    /// Scales must be floating point.
    #[error("unsupported scale type {dtype:?}")]
    Scales {
        /// Element type.
        dtype: DType,
    },
}

/// Rows of an operation do not fit the supplied buffers.
#[derive(Debug, thiserror::Error)]
pub enum RowsError {
    /// The requested rows exceed the source.
    #[error("{rows} rows of {width} bytes at row {start} of a {held}-byte buffer")]
    Slice {
        /// Starting offset.
        start: usize,
        /// Number of rows.
        rows: usize,
        /// Row width.
        width: usize,
        /// Available bytes in the input buffer.
        held: usize,
    },
    /// The copied rows must fill the output.
    #[error("{actual} bytes into {expected}")]
    Copy {
        /// Observed value.
        actual: usize,
        /// Required value.
        expected: usize,
    },
    /// Token selection requires scores for a row.
    #[error("a choice of no rows")]
    Empty,
    /// Operands must have the same byte count.
    #[error("{expected} and {actual} bytes")]
    Length {
        /// Required value.
        expected: usize,
        /// Observed value.
        actual: usize,
    },
    /// Weight groups must evenly divide rows.
    #[error("{rows} rows of {groups} groups")]
    Groups {
        /// Number of rows.
        rows: usize,
        /// Number of weight groups.
        groups: usize,
    },
    /// A token does not index the map.
    #[error("token {token} past a map of {entries}")]
    TokenMap {
        /// Token index.
        token: u32,
        /// Available entries.
        entries: usize,
    },
}

/// A matrix in host memory, in any format this backend reads.
#[derive(Clone, Debug)]
pub struct Matrix {
    values: Values,
    rows: usize,
    cols: usize,
}

#[derive(Clone, Debug)]
enum Values {
    /// `f32`, row-major.
    Dense(Arc<[f32]>),
    /// Parts of a resident record, decoded at first use on the queue.
    Resident(Arc<ResidentMatrix>),
    #[cfg(feature = "quant-mlx")]
    Affine(Arc<AffineWeight<'static>>),
    /// Small floats with block scales, apart from their scales; a product that rounds its input, as `inputs` says, follows
    /// [`blocks_product`], and one that doesn't is that of the decoded values.
    #[cfg(feature = "quant-fp")]
    Blocks {
        split: Arc<Split>,
        inputs: Option<BlockEncoding>,
    },
}

/// Reads a leased matrix at execution, sharing its decoded values across that expert's commands.
#[derive(Debug)]
struct ResidentMatrix {
    lease: Lease<Backend>,
    stored: RecordPartMatrix,
    rounds: Option<bool>,
    ready: Mutex<Option<Matrix>>,
}

impl Matrix {
    /// An expert matrix whose lease keeps the base record available up to its last command.
    pub fn leased(stored: RecordPartMatrix, rounds: Option<bool>, lease: Lease<Backend>) -> Self {
        let [rows, cols] = stored.shape();
        Self {
            values: Values::Resident(Arc::new(ResidentMatrix {
                lease,
                stored,
                rounds,
                ready: Mutex::new(None),
            })),
            rows,
            cols,
        }
    }

    /// Grants a command read access to the leased part before it materializes it.
    pub(super) fn read_by(&self, uses: &mut Uses) -> Self {
        if let Values::Resident(matrix) = &self.values {
            drop(matrix.lease.buffer().read_by(uses));
        }
        self.clone()
    }

    /// The matrix a command reads. Ordinary matrices already hold their values.
    pub fn materialized(&self) -> Result<Cow<'_, Self>> {
        let Values::Resident(resident) = &self.values else {
            return Ok(Cow::Borrowed(self));
        };
        let mut ready = resident
            .ready
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(matrix) = ready.as_ref() {
            return Ok(Cow::Owned(matrix.clone()));
        }

        resident.lease.loaded().wait_host()?;
        let matrix = resident.stored.load(&resident.lease.buffer().lock())?;
        *ready = Some(matrix.clone());
        Ok(Cow::Owned(matrix))
    }

    /// A matrix of `rows × cols` values, row-major.
    fn dense(values: Vec<f32>, [rows, cols]: [usize; 2]) -> Result<Self> {
        if rows == 0 || cols == 0 || Some(values.len()) != rows.checked_mul(cols) {
            return Err(Error::mismatch(MatrixError::Dense {
                rows,
                cols,
                actual: values.len(),
            }));
        }
        Ok(Self {
            values: Values::Dense(values.into()),
            rows,
            cols,
        })
    }

    /// The matrix of `tensors`: apart from its scales, if quantized; else decoded.
    #[cfg(feature = "quant-fp")]
    fn blocks(tensors: &BlockTensors<'_>) -> Result<Self> {
        let [rows, cols] = tensors.shape();
        if rows == 0 || cols == 0 {
            return Err(Error::mismatch(MatrixError::Empty { rows, cols }));
        }
        let Some(split) = tensors.split() else {
            return Self::dense(tensors.values()?, [rows, cols]);
        };
        let inputs = tensors.inputs();
        if let Some(inputs) = inputs {
            inputs.packed(cols)?;
        }
        Ok(Self {
            values: Values::Blocks {
                split: Arc::new(split),
                inputs,
            },
            rows,
            cols,
        })
    }

    #[cfg(feature = "quant-mlx")]
    fn affine(weight: AffineWeight<'_>) -> Self {
        Self {
            rows: weight.rows(),
            cols: weight.cols(),
            values: Values::Affine(Arc::new(weight.into_owned())),
        }
    }

    /// Whether products with the matrix can use the weights that `arithmetic` names, with activations of type `t`.
    pub fn check_arithmetic(&self, t: Element, arithmetic: WeightArithmetic) -> Result<()> {
        let rounds = match &self.values {
            Values::Dense(_) => None,
            Values::Resident(resident) => resident.rounds,
            #[cfg(feature = "quant-mlx")]
            Values::Affine(weight) => Some(weight.rounds()),
            #[cfg(feature = "quant-fp")]
            Values::Blocks { .. } => Some(false),
        };
        check_rounded(t, arithmetic, rounds)
    }

    /// `T(x · matrixᵀ)` for one row.
    ///
    /// # Panics
    ///
    /// If `x` isn't as wide as the matrix, or the matrix can't use those weights.
    pub fn product(&self, t: Element, arithmetic: WeightArithmetic, x: &[f32]) -> Vec<f32> {
        let out = self.sums(arithmetic, x);
        out.into_iter().map(|v| t.round(v)).collect()
    }

    /// The same, not rounded.
    fn sums(&self, arithmetic: WeightArithmetic, x: &[f32]) -> Vec<f32> {
        assert_eq!(x.len(), self.cols, "checked when encoded");
        match (&self.values, arithmetic) {
            (Values::Dense(values), _) => dots(values.chunks_exact(self.cols), x),
            (Values::Resident(_), _) => self
                .materialized()
                .expect("checked when materialized")
                .sums(arithmetic, x),
            #[cfg(feature = "quant-fp")]
            (Values::Blocks { split, inputs }, arithmetic) => {
                assert_ne!(
                    arithmetic,
                    WeightArithmetic::Rounded,
                    "checked when encoded"
                );
                match inputs {
                    Some(inputs) => blocks_product(split, inputs, x),
                    None => dots_of(self.rows, |row| split.row(row), x),
                }
            }
            #[cfg(feature = "quant-mlx")]
            (Values::Affine(weight), WeightArithmetic::Stored | WeightArithmetic::Fused) => {
                weight.matvec(x).expect("checked when encoded")
            }
            #[cfg(feature = "quant-mlx")]
            (Values::Affine(weight), WeightArithmetic::Rounded) => weight
                .matvec_rounded(&narrow(x))
                .expect("checked when encoded"),
        }
    }

    /// `T(x · matrix)` for one row.
    ///
    /// # Panics
    ///
    /// If `x` isn't as wide as the matrix is tall, or the matrix can't use those weights.
    pub fn transposed_product(
        &self,
        t: Element,
        arithmetic: WeightArithmetic,
        x: &[f32],
    ) -> Vec<f32> {
        let out = self.transposed_sums(arithmetic, x);
        out.into_iter().map(|v| t.round(v)).collect()
    }

    /// [`transposed_product`](Self::transposed_product) if `transposed`, else [`product`](Self::product).
    pub fn oriented_product(
        &self,
        t: Element,
        arithmetic: WeightArithmetic,
        transposed: bool,
        x: &[f32],
    ) -> Vec<f32> {
        if transposed {
            self.transposed_product(t, arithmetic, x)
        } else {
            self.product(t, arithmetic, x)
        }
    }

    /// The widths of a product's rows, `[inputs, outputs]`, or of a transposed one's.
    const fn ends(&self, transposed: bool) -> [usize; 2] {
        if transposed {
            [self.rows, self.cols]
        } else {
            [self.cols, self.rows]
        }
    }

    /// `x · matrix`, not rounded, with the weights a product with `arithmetic` uses: each output sums its column over the rows, in
    /// order, in `f32`. With [`Rounded`](WeightArithmetic::Rounded) weights, `x` may hold values its type can't. A matrix whose products
    /// round their input in blocks doesn't round `x`.
    ///
    /// # Panics
    ///
    /// If `x` isn't as wide as the matrix is tall, or the matrix can't use those weights.
    pub fn transposed_sums(&self, arithmetic: WeightArithmetic, x: &[f32]) -> Vec<f32> {
        assert_eq!(x.len(), self.rows, "checked when encoded");
        match (&self.values, arithmetic) {
            (Values::Dense(values), _) => transposed(values.chunks_exact(self.cols), self.cols, x),
            (Values::Resident(_), _) => self
                .materialized()
                .expect("checked when materialized")
                .transposed_sums(arithmetic, x),
            #[cfg(feature = "quant-fp")]
            (Values::Blocks { split, .. }, arithmetic) => {
                assert_ne!(
                    arithmetic,
                    WeightArithmetic::Rounded,
                    "checked when encoded"
                );
                transposed((0..self.rows).map(|row| split.row(row)), self.cols, x)
            }
            #[cfg(feature = "quant-mlx")]
            (Values::Affine(weight), WeightArithmetic::Stored | WeightArithmetic::Fused) => {
                weight.vecmat(x).expect("checked when encoded")
            }
            #[cfg(feature = "quant-mlx")]
            (Values::Affine(weight), WeightArithmetic::Rounded) => weight
                .vecmat_rounded_weights(x)
                .expect("checked when encoded"),
        }
    }

    /// Inputs.
    pub const fn cols(&self) -> usize {
        self.cols
    }

    /// Row `row`, as an embedding. Fails if there is none.
    fn embedding(&self, row: usize) -> Result<Vec<f32>> {
        if row >= self.rows {
            return Err(Error::mismatch(MatrixError::Token {
                row,
                rows: self.rows,
            }));
        }
        Ok(match &self.values {
            Values::Dense(values) => values[row * self.cols..][..self.cols].to_vec(),
            Values::Resident(_) => self.materialized()?.embedding(row)?,
            #[cfg(feature = "quant-fp")]
            Values::Blocks { split, .. } => split.row(row),
            #[cfg(feature = "quant-mlx")]
            Values::Affine(weight) => weight.embedding(row),
        })
    }

    /// Outputs.
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// Multiplications of a row's product.
    pub const fn work(&self) -> usize {
        self.rows * self.cols
    }

    /// Checks that the matrix is `[rows, cols]`.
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

/// `split · x`, `x` rounded by `inputs`: as the reference's block-scaled products, for each run of a row's elements that share both
/// the input's scale and the weights', ending at the nearer of their blocks' ends, the sum of the elements' products, times the
/// input's scale, times the weights', added in order in `f32`.
#[cfg(feature = "quant-fp")]
fn blocks_product(split: &Split, inputs: &BlockEncoding, x: &[f32]) -> Vec<f32> {
    let (cols, block) = (split.cols, inputs.block());
    let (mut elements, mut scales) = (vec![0.0; cols], vec![0.0; cols / block]);
    inputs
        .split(x, &mut elements, &mut scales)
        .expect("checked when encoded");

    let input = (block, &elements[..], &scales[..]);
    let rows = split.elements.len() / cols;
    let whole = rows - rows % TOGETHER;
    let mut sums = Vec::with_capacity(rows);
    for first in (0..whole).step_by(TOGETHER) {
        sums.extend(blocks_rows::<TOGETHER>(split, first, input));
    }
    for row in whole..rows {
        sums.extend(blocks_rows::<1>(split, row, input));
    }
    sums
}

/// [`blocks_product`] for `N` rows, starting at row `first`. The input is split into `elements` and one of `scales` per `block`.
#[cfg(feature = "quant-fp")]
fn blocks_rows<const N: usize>(
    split: &Split,
    first: usize,
    (block, elements, scales): (usize, &[f32], &[f32]),
) -> [f32; N] {
    let (cols, per_row) = (split.cols, split.cols / split.block);
    let rows: [&[f32]; N] = array::from_fn(|r| &split.elements[(first + r) * cols..][..cols]);
    let weights: [&[f32]; N] =
        array::from_fn(|r| &split.scales[(first + r) * per_row..][..per_row]);

    let (mut sums, mut at) = ([0.0_f32; N], 0);
    while at < cols {
        let end = (at / block + 1) * block;
        let end = end.min((at / split.block + 1) * split.block);
        let runs = dot_each(rows.map(|row| &row[at..end]), &elements[at..end]);
        for ((sum, run), weights) in sums.iter_mut().zip(runs).zip(weights) {
            *sum += run * scales[at / block] * weights[at / split.block];
        }
        at = end;
    }
    sums
}

/// `x · rows`, rows of `cols` columns: each output sums its column over the rows, in order, in `f32`.
pub fn transposed<R: AsRef<[f32]>>(
    rows: impl Iterator<Item = R>,
    cols: usize,
    x: &[f32],
) -> Vec<f32> {
    let mut out = vec![0.0_f32; cols];
    for (x, row) in x.iter().zip(rows) {
        for (o, w) in out.iter_mut().zip(row.as_ref()) {
            *o += x * w;
        }
    }
    out
}

/// `x`, whose values are `bf16` ones.
#[cfg(feature = "quant-mlx")]
fn narrow(x: &[f32]) -> Vec<bf16> {
    x.iter().map(|&v| bf16::from_f32(v)).collect()
}

/// Whether a matrix with these [`rounds`](Stored::rounds) can use the weights that `arithmetic` names.
pub fn check_rounded(t: Element, arithmetic: WeightArithmetic, rounds: Option<bool>) -> Result<()> {
    let rounded = rounds.filter(|_| arithmetic == WeightArithmetic::Rounded);
    if rounded.is_none_or(|rounds| rounds && t == Element::Bf16) {
        Ok(())
    } else {
        Err(Error::capability(StorageError::Rounded {
            dtype: t.dtype(),
            scales_bf16: rounds == Some(true),
        }))
    }
}

pub enum Op {
    Product {
        t: Element,
        arithmetic: WeightArithmetic,
        transposed: bool,
        matrix: Matrix,
        x: Buffer,
        out: Buffer,
    },
    Biased {
        t: Element,
        arithmetic: WeightArithmetic,
        matrix: Matrix,
        bias: Buffer,
        x: Buffer,
        out: Buffer,
    },
    /// Products of groups that take turns, a matrix a group.
    Grouped {
        t: Element,
        arithmetic: WeightArithmetic,
        transposed: bool,
        matrices: Vec<Matrix>,
        x: Buffer,
        out: Buffer,
    },
    /// A product with an `f32` addend added to its sums before they are rounded.
    Plus {
        t: Element,
        arithmetic: WeightArithmetic,
        matrix: Matrix,
        x: Buffer,
        addend: Buffer,
        out: Buffer,
    },
    /// A product of rows of `t` with `f32` outputs, not rounded.
    Wide {
        t: Element,
        arithmetic: WeightArithmetic,
        matrix: Matrix,
        x: Buffer,
        out: Buffer,
    },
    Embed {
        t: Element,
        matrix: Matrix,
        tokens: Buffer,
        out: Buffer,
    },
    /// Parts of buffers, in bytes.
    Copy {
        from: Vec<(Buffer, Range<usize>)>,
        out: Buffer,
    },
    Picks(Picks),
    Unary {
        t: Element,
        op: Unary,
        x: Buffer,
        out: Buffer,
    },
    Binary {
        t: Element,
        op: Binary,
        a: Buffer,
        b: Buffer,
        out: Buffer,
    },
    ScaleRows {
        t: Element,
        width: usize,
        scales: Buffer,
        x: Buffer,
        out: Buffer,
    },
    Add {
        t: Element,
        a: Buffer,
        b: Buffer,
        out: Buffer,
    },
    RmsNorm {
        t: Element,
        params: NormParams,
        weight: Buffer,
        x: Buffer,
        out: Buffer,
    },
    RmsNormOnce {
        t: Element,
        params: NormParams,
        weight: Option<Buffer>,
        x: Buffer,
        out: Buffer,
    },
    LayerNorm {
        t: Element,
        params: NormParams,
        weight: Buffer,
        bias: Option<Buffer>,
        x: Buffer,
        out: Buffer,
    },
    RowBlockMax {
        width: usize,
        block: usize,
        x: Buffer,
        out: Buffer,
    },
    RoundBlocks {
        t: Element,
        encoding: BlockEncoding,
        x: Buffer,
        out: Buffer,
    },
    PackBlocks {
        t: Element,
        encoding: BlockEncoding,
        x: Buffer,
        values: Buffer,
        scales: Buffer,
    },
}

impl Op {
    #[expect(clippy::too_many_lines, reason = "one arm per command")]
    pub fn run(self) -> Result<()> {
        match self {
            Self::Product {
                t,
                arithmetic,
                transposed,
                matrix,
                x,
                out,
            } => {
                let matrix = matrix.materialized()?;
                let [width, _] = matrix.ends(transposed);
                let x = t.read(&x);
                let rows: Vec<_> = x.chunks_exact(width).collect();
                let values = cores::flat_map(&rows, matrix.work(), |x| {
                    matrix.oriented_product(t, arithmetic, transposed, x)
                });
                t.write(&out, &values)
            }
            Self::Grouped {
                t,
                arithmetic,
                transposed,
                matrices,
                x,
                out,
            } => {
                let matrices = matrices
                    .iter()
                    .map(Matrix::materialized)
                    .collect::<Result<Vec<_>>>()?;
                let width = matrices.first().map_or(1, |m| m.ends(transposed)[0]);
                let x = t.read(&x);
                let rows: Vec<_> = (x.chunks_exact(width))
                    .zip(matrices.iter().cycle())
                    .collect();
                let work = matrices.first().map_or(0, |matrix| matrix.work());
                let values = cores::flat_map(&rows, work, |(x, matrix)| {
                    matrix.oriented_product(t, arithmetic, transposed, x)
                });
                t.write(&out, &values)
            }
            Self::Biased {
                t,
                arithmetic,
                matrix,
                bias,
                x,
                out,
            } => {
                let matrix = matrix.materialized()?;
                let bias = bias.f32s();
                let x = t.read(&x);
                let rows: Vec<_> = x.chunks_exact(matrix.cols).collect();
                let values = cores::flat_map(&rows, matrix.work(), |x| {
                    let sums = matrix.sums(arithmetic, x);
                    sums.into_iter().zip(&bias).map(|(v, b)| v + b)
                });
                t.write(&out, &values)
            }
            Self::Plus {
                t,
                arithmetic,
                matrix,
                x,
                addend,
                out,
            } => {
                let matrix = matrix.materialized()?;
                let addend = addend.f32s();
                let rows = t.read(&x);
                let rows: Vec<_> = (rows.chunks_exact(matrix.cols))
                    .zip(addend.chunks_exact(matrix.rows))
                    .collect();
                let values = cores::flat_map(&rows, matrix.work(), |(x, addend)| {
                    let sums = matrix.sums(arithmetic, x);
                    // A zero is added as `-0.0`, which leaves every sum's bits as they are.
                    let pairs = sums.into_iter().zip(addend);
                    pairs.map(|(v, &a)| v + if a == 0.0 { -0.0 } else { a })
                });
                t.write(&out, &values)
            }
            Self::Wide {
                t,
                arithmetic,
                matrix,
                x,
                out,
            } => {
                let matrix = matrix.materialized()?;
                let x = t.read(&x);
                let rows: Vec<_> = x.chunks_exact(matrix.cols).collect();
                let values = cores::flat_map(&rows, matrix.work(), |x| matrix.sums(arithmetic, x));
                Element::F32.write(&out, &values)
            }
            Self::Embed {
                t,
                matrix,
                tokens,
                out,
            } => {
                let matrix = matrix.materialized()?;
                let mut values = Vec::new();
                for token in decode(&tokens.lock(), u32::from_le_bytes) {
                    values.extend(matrix.embedding(token as usize)?);
                }
                t.write(&out, &values)
            }
            Self::Copy { from, out } => copied(from, &out),
            Self::Picks(picks) => picks.run(),
            Self::Unary { t, op, x, out } => each(t, &x, &out, |v| unary(t, op, v)),
            Self::Binary { t, op, a, b, out } => binary(t, op, [&a, &b], &out),
            Self::ScaleRows {
                t,
                width,
                scales,
                x,
                out,
            } => scale_rows(t, width, [&scales, &x], &out),
            Self::Add { t, a, b, out } => binary(t, Binary::Add, [&a, &b], &out),
            Self::RmsNorm {
                t,
                params,
                weight,
                x,
                out,
            } => {
                let weight = weight.f32s();
                let values: Vec<f32> = t
                    .read(&x)
                    .chunks_exact(params.width)
                    .flat_map(|x| rms_norm(t, x, &weight, params.eps))
                    .collect();
                t.write(&out, &values)
            }
            Self::RmsNormOnce {
                t,
                params,
                weight,
                x,
                out,
            } => {
                let ones = vec![1.0; params.width];
                let weight = weight.map_or(ones, |weight| weight.f32s());
                let groups = weight.chunks_exact(params.width).cycle();
                let values: Vec<f32> = t
                    .read(&x)
                    .chunks_exact(params.width)
                    .zip(groups)
                    .flat_map(|(x, weight)| {
                        let inverse = inverse_rms(x, params.eps);
                        x.iter().zip(weight).map(move |(x, w)| x * inverse * w)
                    })
                    .collect();
                t.write(&out, &values)
            }
            Self::LayerNorm {
                t,
                params,
                weight,
                bias,
                x,
                out,
            } => {
                let weight = weight.f32s();
                let bias = bias.map(|bias| bias.f32s());
                let values: Vec<f32> = t
                    .read(&x)
                    .chunks_exact(params.width)
                    .flat_map(|x| layer_norm(t, x, &weight, bias.as_deref(), params.eps))
                    .collect();
                t.write(&out, &values)
            }
            Self::RowBlockMax {
                width,
                block,
                x,
                out,
            } => {
                let values: Vec<f32> = (x.f32s().chunks_exact(width))
                    .flat_map(|row| {
                        row.chunks(block).map(|values| {
                            // NaN if any value isn't one; `+0` over `-0`; a missing value is -∞, which changes no maximum.
                            values.iter().fold(f32::NEG_INFINITY, |top, &v| {
                                if v.is_nan() || top.is_nan() {
                                    f32::NAN
                                } else if v.total_cmp(&top).is_gt() {
                                    v
                                } else {
                                    top
                                }
                            })
                        })
                    })
                    .collect();
                Element::F32.write(&out, &values)
            }
            Self::RoundBlocks {
                t,
                encoding,
                x,
                out,
            } => {
                let mut values = t.read(&x);
                encoding.round(&mut values)?;
                t.write(&out, &values)
            }
            Self::PackBlocks {
                t,
                encoding,
                x,
                values,
                scales,
            } => {
                let row = t.read(&x);
                let (mut packed, mut codes) =
                    (vec![0; values.byte_len()], vec![0; scales.byte_len()]);
                encoding.pack(&row, &mut packed, &mut codes)?;
                values.overwrite(&packed)?;
                scales.overwrite(&codes)
            }
        }
    }
}

/// Overwrites `out` with the parts `from`, one after another.
fn copied(from: Vec<(Buffer, Range<usize>)>, out: &Buffer) -> Result<()> {
    let mut bytes = Vec::with_capacity(out.byte_len());
    for (buffer, part) in from {
        bytes.extend(&buffer.lock()[part]);
    }
    out.overwrite(&bytes)
}

/// A layout of matrices this backend reads.
pub trait Stored: Layout {
    /// The matrix of `rows × cols` whose tensors, in the order of the layout's parts, are `parts`.
    fn matrix(&self, shape: [usize; 2], parts: &[TensorView<'_>]) -> Result<Matrix>;
    /// A function that does this, for a queued command, which can't name the layout.
    fn loader(&self) -> Loader;
    /// Whether its matrices have rounded products with `bf16` activations; `None` if they aren't quantized.
    fn rounds(&self) -> Option<bool>;
    /// Fails unless its values are of a type this backend reads.
    fn values(&self) -> Result<()>;
}

/// Checks a matrix component against the supported floating-point formats.
fn floats(dtype: DType, unsupported: StorageError) -> Result<()> {
    match dtype {
        DType::F32 | DType::F16 | DType::BF16 => Ok(()),
        _ => Err(Error::capability(unsupported)),
    }
}

/// A layout of matrices, held by a queued command.
#[derive(Clone, Copy, Debug)]
pub enum Loader {
    /// Unquantized.
    Dense(DenseLayout),
    /// In MLX's affine format.
    #[cfg(feature = "quant-mlx")]
    Affine(AffineLayout),
    /// In small floats with block scales.
    #[cfg(feature = "quant-fp")]
    Blocks(BlockLayout),
}

impl Loader {
    /// The matrix of `rows × cols` whose tensors are `parts`.
    pub fn matrix(self, shape: [usize; 2], parts: &[TensorView<'_>]) -> Result<Matrix> {
        match self {
            Self::Dense(layout) => layout.matrix(shape, parts),
            #[cfg(feature = "quant-mlx")]
            Self::Affine(layout) => layout.matrix(shape, parts),
            #[cfg(feature = "quant-fp")]
            Self::Blocks(layout) => layout.matrix(shape, parts),
        }
    }
}

/// Its products read every layout it stores whose values it reads, as their activations' type and the matrix's rounding allow.
impl<L: Stored> Reads<L> for Backend {
    fn reads(&self, usage: Usage, layout: &L) -> Result<()> {
        layout.values()?;
        check_rounded(
            Element::new(usage.dtype)?,
            usage.arithmetic,
            layout.rounds(),
        )
    }

    fn key(&self) -> u32 {
        0
    }
}

/// An escaped matrix is decoded, as its products' values.
impl Stored for DenseLayout {
    fn matrix(&self, shape: [usize; 2], parts: &[TensorView<'_>]) -> Result<Matrix> {
        match (self, parts) {
            (Self::Plain(_), [weight]) => Matrix::dense(weight.to_f32s()?, shape),
            (Self::Escaped { escapes }, parts) => {
                let parts: [TensorView<'_>; 6] = parts.to_vec().try_into().map_err(|_| {
                    Error::mismatch(MatrixError::Parts {
                        actual: parts.len(),
                        expected: 6,
                    })
                })?;
                let matrix = EscapedMatrix::new(parts)?;
                if matrix.parts()[4].desc().numel() != *escapes || matrix.shape() != shape {
                    return Err(Error::mismatch(MatrixError::Escaped {
                        actual: matrix.shape(),
                        expected: shape,
                        escapes: matrix.parts()[4].desc().numel(),
                        declared: *escapes,
                    }));
                }
                let values = matrix.decode()?;
                let values = TensorView::new(TensorDesc::new(DType::BF16, shape), &values)?;
                Matrix::dense(values.to_f32s()?, shape)
            }
            _ => Err(Error::mismatch(MatrixError::Parts {
                actual: parts.len(),
                expected: 1,
            })),
        }
    }

    fn loader(&self) -> Loader {
        Loader::Dense(*self)
    }

    fn rounds(&self) -> Option<bool> {
        None
    }

    /// Plain values in a float type; escaped ones decode to `bf16`.
    fn values(&self) -> Result<()> {
        match self {
            Self::Plain(dtype) => floats(*dtype, StorageError::Weights { dtype: *dtype }),
            Self::Escaped { .. } => Ok(()),
        }
    }
}

#[cfg(feature = "quant-mlx")]
impl Stored for AffineLayout {
    fn matrix(&self, shape: [usize; 2], parts: &[TensorView<'_>]) -> Result<Matrix> {
        match (self, parts) {
            (Self::Dense(layout), _) => layout.matrix(shape, parts),
            (Self::Quantized { params, .. }, [weight, scales, biases]) => {
                let matrix = Matrix::affine(AffineWeight::new(weight, scales, biases, *params)?);
                matrix.check(shape[0], shape[1])?;
                Ok(matrix)
            }
            (Self::Paletted { params, .. }, [weight, palette, indices]) => {
                let paletted = AffineWeight::paletted(weight, palette, indices, 0, *params)?;
                let matrix = Matrix::affine(paletted);
                matrix.check(shape[0], shape[1])?;
                Ok(matrix)
            }
            _ => Err(Error::mismatch(MatrixError::Parts {
                actual: parts.len(),
                expected: 3,
            })),
        }
    }

    fn loader(&self) -> Loader {
        Loader::Affine(*self)
    }

    fn rounds(&self) -> Option<bool> {
        match self {
            Self::Dense(layout) => layout.rounds(),
            Self::Quantized { scales, .. } | Self::Paletted { scales, .. } => {
                Some(*scales == DType::BF16)
            }
        }
    }

    fn values(&self) -> Result<()> {
        match self {
            Self::Dense(layout) => layout.values(),
            Self::Quantized { scales, .. } | Self::Paletted { scales, .. } => {
                floats(*scales, StorageError::Scales { dtype: *scales })
            }
        }
    }
}

#[cfg(feature = "quant-fp")]
impl Stored for BlockLayout {
    fn matrix(&self, shape: [usize; 2], parts: &[TensorView<'_>]) -> Result<Matrix> {
        Matrix::blocks(&BlockTensors::new(*self, shape, parts)?)
    }

    fn loader(&self) -> Loader {
        Loader::Blocks(*self)
    }

    /// Products with quantized matrices use their decoded values alone.
    fn rounds(&self) -> Option<bool> {
        self.quantized().then_some(false)
    }

    /// Escaped matrices aren't a block layout's.
    fn values(&self) -> Result<()> {
        match self {
            Self::Dense(DenseLayout::Escaped { .. }) => {
                Err(Error::capability(StorageError::EscapedBlock))
            }
            Self::Dense(layout) => layout.values(),
            _ => Ok(()),
        }
    }
}

/// Implements the matrix families for a format whose matrices are [`Matrix`].
macro_rules! matrix_families {
    ($(#[$cfg:meta])* $format:ty, |$tensors:ident| $matrix:expr) => {
        $(#[$cfg])*
        impl Linear<$format> for Backend {
            type Matrix = Matrix;

            fn matrix(&self, $tensors: &<$format as QuantFormat>::Tensors<'_>) -> Result<Matrix> {
                $matrix
            }

            fn shape(&self, matrix: &Matrix) -> [usize; 2] {
                [matrix.rows, matrix.cols]
            }

            fn matmul(
                &self,
                batch: &mut Batch,
                dtype: DType,
                arithmetic: WeightArithmetic,
                matrix: &Matrix,
                x: &Buffer,
                out: &mut Buffer,
            ) -> Result<()> {
                product(batch, dtype, arithmetic, false, matrix, x, out)
            }

            fn matmul_transposed(
                &self,
                batch: &mut Batch,
                dtype: DType,
                arithmetic: WeightArithmetic,
                matrix: &Matrix,
                x: &Buffer,
                out: &mut Buffer,
            ) -> Result<()> {
                product(batch, dtype, arithmetic, true, matrix, x, out)
            }

            fn matmul_plus(
                &self,
                batch: &mut Batch,
                dtype: DType,
                arithmetic: WeightArithmetic,
                matrix: &Matrix,
                [x, addend]: [&Buffer; 2],
                out: &mut Buffer,
            ) -> Result<()> {
                plus(batch, dtype, arithmetic, matrix, [x, addend], out)
            }

            fn matmul_wide(
                &self,
                batch: &mut Batch,
                dtype: DType,
                arithmetic: WeightArithmetic,
                matrix: &Matrix,
                x: &Buffer,
                out: &mut Buffer,
            ) -> Result<()> {
                wide(batch, dtype, arithmetic, matrix, x, out)
            }
        }

        $(#[$cfg])*
        impl GroupedLinear<$format> for Backend {
            fn matmul_grouped(
                &self,
                batch: &mut Batch,
                dtype: DType,
                arithmetic: WeightArithmetic,
                matrices: &[Matrix],
                x: &Buffer,
                out: &mut Buffer,
            ) -> Result<()> {
                grouped(batch, (dtype, arithmetic), false, matrices, x, out)
            }
        }

        $(#[$cfg])*
        impl GroupedLinearTransposed<$format> for Backend {
            fn matmul_grouped_transposed(
                &self,
                batch: &mut Batch,
                dtype: DType,
                arithmetic: WeightArithmetic,
                matrices: &[Matrix],
                x: &Buffer,
                out: &mut Buffer,
            ) -> Result<()> {
                grouped(batch, (dtype, arithmetic), true, matrices, x, out)
            }
        }

        /// Every group's row is computed on its own, in a fixed order.
        $(#[$cfg])*
        impl ExactGroupedLinear<$format> for Backend {}

        $(#[$cfg])*
        impl BiasedLinear<$format> for Backend {
            fn matmul_biased(
                &self,
                batch: &mut Batch,
                dtype: DType,
                arithmetic: WeightArithmetic,
                matrix: &Matrix,
                bias: &Buffer,
                x: &Buffer,
                out: &mut Buffer,
            ) -> Result<()> {
                biased(batch, dtype, arithmetic, matrix, bias, (x, out))
            }
        }

        /// Every row is computed on its own, in a fixed order.
        $(#[$cfg])*
        impl ExactLinear<$format> for Backend {}

        $(#[$cfg])*
        impl Embedding<$format> for Backend {
            fn embed(
                &self,
                batch: &mut Batch,
                dtype: DType,
                matrix: &Matrix,
                tokens: &Buffer,
                out: &mut Buffer,
            ) -> Result<()> {
                embed(batch, dtype, matrix, tokens, out)
            }
        }
    };
}

matrix_families!(Dense, |tensors| dense(tensors));
matrix_families!(
    #[cfg(feature = "quant-mlx")]
    Affine,
    |tensors| match tensors {
        AffineTensors::Dense(matrix) => dense(matrix),
        AffineTensors::Quantized {
            weight,
            scales,
            biases,
            params,
            ..
        } => Ok(Matrix::affine(AffineWeight::new(
            weight, scales, biases, *params
        )?)),
        AffineTensors::Paletted {
            weight,
            palette,
            indices,
            offset,
            params,
            ..
        } => Ok(Matrix::affine(AffineWeight::paletted(
            weight, palette, indices, *offset, *params
        )?)),
    }
);

matrix_families!(
    #[cfg(feature = "quant-fp")]
    BlockFloat,
    |tensors| Matrix::blocks(tensors)
);

/// Encodes `out = x · matrixᵀ`, `x` of type `dtype`, `out` `f32`, not rounded.
fn wide(
    batch: &mut Batch,
    dtype: DType,
    arithmetic: WeightArithmetic,
    matrix: &Matrix,
    x: &Buffer,
    out: &mut Buffer,
) -> Result<()> {
    let mut uses = Uses::default();
    let t = Element::new(dtype)?;
    let rows = t.rows(x, matrix.cols)?;
    TensorDesc::new(DType::F32, [rows, matrix.rows]).check_bytes(out.byte_len())?;
    matrix.check_arithmetic(t, arithmetic)?;
    batch.run(
        Command::Base(Op::Wide {
            t,
            arithmetic,
            matrix: matrix.read_by(&mut uses),
            x: x.read_by(&mut uses),
            out: out.written_by(&mut uses),
        }),
        uses,
    );
    Ok(())
}

fn dense(tensors: &DenseTensors<'_>) -> Result<Matrix> {
    Matrix::dense(tensors.values()?, tensors.shape())
}

fn product(
    batch: &mut Batch,
    dtype: DType,
    arithmetic: WeightArithmetic,
    transposed: bool,
    matrix: &Matrix,
    x: &Buffer,
    out: &mut Buffer,
) -> Result<()> {
    let mut uses = Uses::default();
    let t = Element::new(dtype)?;
    let [from, to] = matrix.ends(transposed);
    let rows = t.rows(x, from)?;
    TensorDesc::new(dtype, [rows, to]).check_bytes(out.byte_len())?;
    matrix.check_arithmetic(t, arithmetic)?;
    batch.run(
        Command::Base(Op::Product {
            t,
            arithmetic,
            transposed,
            matrix: matrix.read_by(&mut uses),
            x: x.read_by(&mut uses),
            out: out.written_by(&mut uses),
        }),
        uses,
    );
    Ok(())
}

fn grouped(
    batch: &mut Batch,
    (dtype, arithmetic): (DType, WeightArithmetic),
    transposed: bool,
    matrices: &[Matrix],
    x: &Buffer,
    out: &mut Buffer,
) -> Result<()> {
    let mut uses = Uses::default();
    let t = Element::new(dtype)?;
    let Some(first) = matrices.first() else {
        return Err(Error::mismatch(MatrixError::EmptyGroup));
    };
    if let Some(other) = matrices
        .iter()
        .find(|m| [m.rows, m.cols] != [first.rows, first.cols])
    {
        return Err(Error::mismatch(MatrixError::Group {
            actual: [other.rows, other.cols],
            expected: [first.rows, first.cols],
        }));
    }
    let (groups, [from, to]) = (matrices.len(), first.ends(transposed));
    let rows = t.rows(x, groups * from)?;
    TensorDesc::new(dtype, [rows, groups * to]).check_bytes(out.byte_len())?;
    for matrix in matrices {
        matrix.check_arithmetic(t, arithmetic)?;
    }
    batch.run(
        Command::Base(Op::Grouped {
            t,
            arithmetic,
            transposed,
            matrices: matrices
                .iter()
                .map(|matrix| matrix.read_by(&mut uses))
                .collect(),
            x: x.read_by(&mut uses),
            out: out.written_by(&mut uses),
        }),
        uses,
    );
    Ok(())
}

fn biased(
    batch: &mut Batch,
    dtype: DType,
    arithmetic: WeightArithmetic,
    matrix: &Matrix,
    bias: &Buffer,
    (x, out): (&Buffer, &mut Buffer),
) -> Result<()> {
    let mut uses = Uses::default();
    let t = Element::new(dtype)?;
    let rows = t.rows(x, matrix.cols)?;
    TensorDesc::new(dtype, [rows, matrix.rows]).check_bytes(out.byte_len())?;
    TensorDesc::new(DType::F32, [matrix.rows]).check_bytes(bias.byte_len())?;
    matrix.check_arithmetic(t, arithmetic)?;
    batch.run(
        Command::Base(Op::Biased {
            t,
            arithmetic,
            matrix: matrix.read_by(&mut uses),
            bias: bias.read_by(&mut uses),
            x: x.read_by(&mut uses),
            out: out.written_by(&mut uses),
        }),
        uses,
    );
    Ok(())
}

fn plus(
    batch: &mut Batch,
    dtype: DType,
    arithmetic: WeightArithmetic,
    matrix: &Matrix,
    [x, addend]: [&Buffer; 2],
    out: &mut Buffer,
) -> Result<()> {
    let mut uses = Uses::default();
    let t = Element::new(dtype)?;
    let rows = t.rows(x, matrix.cols)?;
    TensorDesc::new(dtype, [rows, matrix.rows]).check_bytes(out.byte_len())?;
    TensorDesc::new(DType::F32, [rows, matrix.rows]).check_bytes(addend.byte_len())?;
    matrix.check_arithmetic(t, arithmetic)?;
    batch.run(
        Command::Base(Op::Plus {
            t,
            arithmetic,
            matrix: matrix.read_by(&mut uses),
            x: x.read_by(&mut uses),
            addend: addend.read_by(&mut uses),
            out: out.written_by(&mut uses),
        }),
        uses,
    );
    Ok(())
}

fn embed(
    batch: &mut Batch,
    dtype: DType,
    matrix: &Matrix,
    tokens: &Buffer,
    out: &mut Buffer,
) -> Result<()> {
    let mut uses = Uses::default();
    let t = Element::new(dtype)?;
    let rows = Element::F32.rows(tokens, 1)?;
    TensorDesc::new(dtype, [rows, matrix.cols]).check_bytes(out.byte_len())?;
    batch.run(
        Command::Base(Op::Embed {
            t,
            matrix: matrix.read_by(&mut uses),
            tokens: tokens.read_by(&mut uses),
            out: out.written_by(&mut uses),
        }),
        uses,
    );
    Ok(())
}

impl CopyRows for Backend {
    fn copy_rows(
        &self,
        batch: &mut Batch,
        width: usize,
        from: &[CacheRows<'_, Self>],
        out: &mut Buffer,
    ) -> Result<()> {
        let mut uses = Uses::default();
        let mut total = 0_usize;
        let from = from
            .iter()
            .map(|r| {
                let end = r.start.checked_add(r.rows);
                let part =
                    end.and_then(|end| Some(r.start.checked_mul(width)?..end.checked_mul(width)?));
                let part = part.filter(|part| part.end <= r.buffer.byte_len());
                let part = part.ok_or_else(|| {
                    Error::mismatch(RowsError::Slice {
                        start: r.start,
                        rows: r.rows,
                        width,
                        held: r.buffer.byte_len(),
                    })
                })?;
                total = total.saturating_add(part.len());
                Ok((r.buffer.read_by(&mut uses), part))
            })
            .collect::<Result<_>>()?;
        if total != out.byte_len() {
            return Err(Error::mismatch(RowsError::Copy {
                actual: total,
                expected: out.byte_len(),
            }));
        }
        batch.run(
            Command::Base(Op::Copy {
                from,
                out: out.written_by(&mut uses),
            }),
            uses,
        );
        Ok(())
    }
}

/// Best tokens, and tokens chosen.
pub enum Picks {
    Best(Best),
    Choose(Choose),
}

impl Picks {
    fn run(self) -> Result<()> {
        match self {
            Self::Best(best) => best.run(),
            Self::Choose(choose) => choose.run(),
        }
    }
}

/// Each row's best token of `scores`, into `out`.
pub struct Best {
    t: Element,
    width: usize,
    scores: Buffer,
    out: Buffer,
}

impl Best {
    fn run(self) -> Result<()> {
        let scores = self.t.read(&self.scores);
        let rows = scores.chunks(self.width);
        let best = rows.map(|row| rheon_core::best_token(row.iter().copied()));
        self.out
            .overwrite(&best.flat_map(u32::to_le_bytes).collect::<Vec<_>>())
    }
}

/// The choice of the last row of `scores`, into `out`, as the host chooser makes it.
pub struct Choose {
    t: Element,
    width: usize,
    scores: Buffer,
    chooser: Chooser,
    position: u64,
    counts: Vec<(u32, u32)>,
    out: Buffer,
}

impl Choose {
    fn run(self) -> Result<()> {
        let scores = self.t.read(&self.scores);
        let row = &scores[scores.len().saturating_sub(self.width)..];
        let chosen = if row.iter().any(|score| score.is_nan()) {
            Outcome::NotNumbers
        } else {
            match choose_counted(
                row,
                &self.chooser,
                &Limit::None,
                &self.counts,
                self.position,
            ) {
                Ok(pick) => Outcome::Pick(pick.token),
                Err(_) => Outcome::NothingLeft,
            }
        };
        self.out.overwrite(
            &chosen
                .words()
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<_>>(),
        )
    }
}

impl BestTokens for Backend {
    fn best_tokens(
        &self,
        batch: &mut Batch,
        dtype: DType,
        width: usize,
        scores: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        let mut uses = Uses::default();
        let t = Element::new(dtype)?;
        let rows = t.rows(scores, width)?;
        TensorDesc::new(DType::U32, [rows]).check_bytes(out.byte_len())?;
        batch.run(
            Command::Base(Op::Picks(Picks::Best(Best {
                t,
                width,
                scores: scores.read_by(&mut uses),
                out: out.written_by(&mut uses),
            }))),
            uses,
        );
        Ok(())
    }
}

/// The host chooser, which chooses every pick without log probabilities.
impl ChooseTokens for Backend {
    fn chooses(&self, chooser: &Chooser, dtype: DType, _: usize) -> bool {
        chooser.logprobs.is_none() && Element::new(dtype).is_ok()
    }

    fn choose_tokens(
        &self,
        batch: &mut Batch,
        dtype: DType,
        width: usize,
        scores: &Buffer,
        choosing: Choosing<'_>,
        out: &mut Buffer,
    ) -> Result<()> {
        let mut uses = Uses::default();
        let t = Element::new(dtype)?;
        if t.rows(scores, width)? == 0 {
            return Err(Error::mismatch(RowsError::Empty));
        }
        TensorDesc::new(DType::U32, [2]).check_bytes(out.byte_len())?;
        batch.run(
            Command::Base(Op::Picks(Picks::Choose(Choose {
                t,
                width,
                scores: scores.read_by(&mut uses),
                chooser: choosing.chooser.clone(),
                position: choosing.position,
                counts: choosing.counts.to_vec(),
                out: out.written_by(&mut uses),
            }))),
            uses,
        );
        Ok(())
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
        let mut uses = Uses::default();
        let t = Element::new(dtype)?;
        let len = TensorDesc::new(dtype, [t.rows(a, 1)?]);
        len.check_bytes(b.byte_len())?;
        len.check_bytes(out.byte_len())?;
        batch.run(
            Command::Base(Op::Add {
                t,
                a: a.read_by(&mut uses),
                b: b.read_by(&mut uses),
                out: out.written_by(&mut uses),
            }),
            uses,
        );
        Ok(())
    }
}

impl Elementwise for Backend {
    fn unary(
        &self,
        batch: &mut Batch,
        dtype: DType,
        op: Unary,
        x: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        let mut uses = Uses::default();
        let t = Element::new(dtype)?;
        same_size(t, &[x, out])?;
        batch.run(
            Command::Base(Op::Unary {
                t,
                op,
                x: x.read_by(&mut uses),
                out: out.written_by(&mut uses),
            }),
            uses,
        );
        Ok(())
    }

    fn binary(
        &self,
        batch: &mut Batch,
        dtype: DType,
        op: Binary,
        a: &Buffer,
        b: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        let mut uses = Uses::default();
        let t = Element::new(dtype)?;
        same_size(t, &[a, b, out])?;
        batch.run(
            Command::Base(Op::Binary {
                t,
                op,
                a: a.read_by(&mut uses),
                b: b.read_by(&mut uses),
                out: out.written_by(&mut uses),
            }),
            uses,
        );
        Ok(())
    }

    fn scale_rows(
        &self,
        batch: &mut Batch,
        dtype: DType,
        width: usize,
        scales: &Buffer,
        x: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        let mut uses = Uses::default();
        let t = Element::new(dtype)?;
        let rows = t.rows(x, width)?;
        TensorDesc::new(dtype, [rows]).check_bytes(scales.byte_len())?;
        same_size(t, &[x, out])?;
        batch.run(
            Command::Base(Op::ScaleRows {
                t,
                width,
                scales: scales.read_by(&mut uses),
                x: x.read_by(&mut uses),
                out: out.written_by(&mut uses),
            }),
            uses,
        );
        Ok(())
    }
}

/// `out = T(f(x))` for each value.
fn each(t: Element, x: &Buffer, out: &Buffer, f: impl Fn(f32) -> f32) -> Result<()> {
    let values = t.read(x).into_iter().map(f);
    t.write(out, &values.collect::<Vec<_>>())
}

/// `out = T(x · scales[r])` for each value of row `r` of `x`, `width` wide.
fn scale_rows(t: Element, width: usize, [scales, x]: [&Buffer; 2], out: &Buffer) -> Result<()> {
    let (scales, x) = (t.read(scales), t.read(x));
    let rows = x.chunks_exact(width).zip(scales);
    let values = rows.flat_map(|(row, s)| row.iter().map(move |v| v * s));
    t.write(out, &values.collect::<Vec<_>>())
}

/// `out = T(op(a, b))` for each value.
fn binary(t: Element, op: Binary, [a, b]: [&Buffer; 2], out: &Buffer) -> Result<()> {
    let (a, b) = (t.read(a), t.read(b));
    let values = a.iter().zip(&b).map(|(a, b)| match op {
        Binary::Add => a + b,
        Binary::Multiply => a * b,
    });
    t.write(out, &values.collect::<Vec<_>>())
}

/// Checks that `buffers` are as long as each other, in whole values of `t`.
pub fn same_size(t: Element, buffers: &[&Buffer]) -> Result<()> {
    let len = buffers[0].byte_len();
    TensorDesc::count_rows(t.dtype(), 1, len)?;
    match buffers.iter().find(|b| b.byte_len() != len) {
        None => Ok(()),
        Some(other) => Err(Error::mismatch(RowsError::Length {
            expected: len,
            actual: other.byte_len(),
        })),
    }
}

impl RowBlockMax for Backend {
    fn row_block_max(
        &self,
        batch: &mut Batch,
        width: usize,
        block: usize,
        x: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        let mut uses = Uses::default();
        check_row_block_max::<Self>(width, block, x, out)?;
        batch.run(
            Command::Base(Op::RowBlockMax {
                width,
                block,
                x: x.read_by(&mut uses),
                out: out.written_by(&mut uses),
            }),
            uses,
        );
        Ok(())
    }
}

impl RoundBlocks for Backend {
    fn round_blocks(
        &self,
        batch: &mut Batch,
        dtype: DType,
        encoding: &BlockEncoding,
        x: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        let mut uses = Uses::default();
        let t = Element::new(dtype)?;
        check_round_blocks::<Self>(dtype, encoding, x, out)?;
        batch.run(
            Command::Base(Op::RoundBlocks {
                t,
                encoding: *encoding,
                x: x.read_by(&mut uses),
                out: out.written_by(&mut uses),
            }),
            uses,
        );
        Ok(())
    }

    fn pack_blocks(
        &self,
        batch: &mut Batch,
        dtype: DType,
        encoding: &BlockEncoding,
        x: &Buffer,
        values: &mut Buffer,
        scales: &mut Buffer,
    ) -> Result<()> {
        let mut uses = Uses::default();
        let t = Element::new(dtype)?;
        check_pack_blocks::<Self>(dtype, encoding, x, values, scales)?;
        batch.run(
            Command::Base(Op::PackBlocks {
                t,
                encoding: *encoding,
                x: x.read_by(&mut uses),
                values: values.written_by(&mut uses),
                scales: scales.written_by(&mut uses),
            }),
            uses,
        );
        Ok(())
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
        let mut uses = Uses::default();
        let t = Element::new(params.dtype)?;
        let rows = t.rows(x, params.width)?;
        params.rows(rows).check_bytes(out.byte_len())?;
        TensorDesc::new(DType::F32, [params.width]).check_bytes(weight.byte_len())?;
        batch.run(
            Command::Base(Op::RmsNorm {
                t,
                params: *params,
                weight: weight.read_by(&mut uses),
                x: x.read_by(&mut uses),
                out: out.written_by(&mut uses),
            }),
            uses,
        );
        Ok(())
    }
}

impl RmsNormOnce for Backend {
    fn rms_norm_once(
        &self,
        batch: &mut Batch,
        params: &NormParams,
        weight: Option<&Buffer>,
        x: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        let mut uses = Uses::default();
        let t = Element::new(params.dtype)?;
        let rows = t.rows(x, params.width)?;
        params.rows(rows).check_bytes(out.byte_len())?;
        if let Some(weight) = weight {
            let groups = TensorDesc::count_rows(DType::F32, params.width, weight.byte_len())?;
            if !rows.is_multiple_of(groups) {
                return Err(Error::mismatch(RowsError::Groups { rows, groups }));
            }
        }
        batch.run(
            Command::Base(Op::RmsNormOnce {
                t,
                params: *params,
                weight: weight.map(|b| b.read_by(&mut uses)),
                x: x.read_by(&mut uses),
                out: out.written_by(&mut uses),
            }),
            uses,
        );
        Ok(())
    }
}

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
        let mut uses = Uses::default();
        let t = Element::new(params.dtype)?;
        check_layer_norm::<Self>(params, weight, bias, x, out)?;
        batch.run(
            Command::Base(Op::LayerNorm {
                t,
                params: *params,
                weight: weight.read_by(&mut uses),
                bias: bias.map(|b| b.read_by(&mut uses)),
                x: x.read_by(&mut uses),
                out: out.written_by(&mut uses),
            }),
            uses,
        );
        Ok(())
    }
}
