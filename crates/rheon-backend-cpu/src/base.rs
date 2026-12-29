//! Matrices, embeddings and norms.

#[cfg(feature = "quant-fp")]
use std::array;
use std::{
    borrow::Cow,
    mem,
    ops::Range,
    ptr,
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
use rheon_core::arithmetic::TOGETHER;
#[cfg(feature = "quant-fp")]
use rheon_core::arithmetic::{dot_each, dots_of};
#[cfg(feature = "quant-fp")]
use rheon_quant_fp::{BlockFloat, BlockLayout, BlockTensors, Split};
#[cfg(feature = "quant-mlx")]
use rheon_quant_mlx::{Affine, AffineLayout, AffineTensors, AffineWeight, GroupedInputs};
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

/// A matrix in host memory that owns its values, in any format this backend reads.
pub type Matrix = Weights<'static>;

/// A matrix in any format this backend reads. It owns its values, or reads them where they are stored, such as in an expert's record.
/// One that reads them there is cheap to load, but decodes its rows again for each command that uses it.
#[derive(Clone, Debug)]
pub struct Weights<'a> {
    values: Values<'a>,
    rows: usize,
    cols: usize,
}

#[derive(Clone, Debug)]
enum Values<'a> {
    /// `f32`, row-major.
    Dense(Arc<Vec<f32>>),
    /// Floats of any type, `[rows, cols]`, where they are stored.
    StoredDense(TensorView<'a>),
    /// Parts of a resident record, decoded at first use on the queue.
    Resident(Arc<ResidentMatrix>),
    #[cfg(feature = "quant-mlx")]
    Affine(Arc<AffineWeight<'a>>),
    /// Small floats with block scales, apart from their scales; a product that rounds its input, as `inputs` says, follows
    /// [`blocks_product`], and one that doesn't is that of the decoded values.
    #[cfg(feature = "quant-fp")]
    Blocks {
        split: Arc<Split>,
        inputs: Option<BlockEncoding>,
    },
    /// The same, where they are stored.
    #[cfg(feature = "quant-fp")]
    StoredBlocks(BlockTensors<'a>),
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
}

impl<'a> Weights<'a> {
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
        let record = resident.lease.buffer().lock();
        let matrix = resident.stored.load(&record)?.into_owned()?;
        *ready = Some(matrix.clone());
        Ok(Cow::Owned(matrix))
    }

    /// A matrix of `rows × cols` values, row-major.
    fn dense(values: Vec<f32>, [rows, cols]: [usize; 2]) -> Result<Self> {
        Self::check_values(values.len(), [rows, cols])?;
        Ok(Self {
            values: Values::Dense(Arc::new(values)),
            rows,
            cols,
        })
    }

    /// The matrix of `rows × cols` floats in `tensor`, read there.
    fn stored_dense(tensor: &TensorView<'a>, [rows, cols]: [usize; 2]) -> Result<Self> {
        Self::check_values(tensor.desc().numel(), [rows, cols])?;
        let tensor = TensorView::new(
            TensorDesc::new(tensor.desc().dtype, [rows, cols]),
            tensor.bytes(),
        )?;
        // Decoding no rows checks the type.
        tensor.slice(0..0)?.to_f32s()?;
        Ok(Self {
            values: Values::StoredDense(tensor),
            rows,
            cols,
        })
    }

    /// Fails unless `count` values make up a matrix of `rows × cols` that isn't empty.
    fn check_values(count: usize, [rows, cols]: [usize; 2]) -> Result<()> {
        if rows == 0 || cols == 0 || Some(count) != rows.checked_mul(cols) {
            return Err(Error::mismatch(MatrixError::Dense {
                rows,
                cols,
                actual: count,
            }));
        }
        Ok(())
    }

    /// The matrix of `tensors`, read there.
    #[cfg(feature = "quant-fp")]
    fn blocks(tensors: BlockTensors<'a>) -> Result<Self> {
        let [rows, cols] = tensors.shape();
        if rows == 0 || cols == 0 {
            return Err(Error::mismatch(MatrixError::Empty { rows, cols }));
        }
        if !tensors.layout().quantized() {
            return Self::stored_dense(&tensors.parts()[0], [rows, cols]);
        }
        if let Some(inputs) = tensors.inputs() {
            inputs.packed(cols)?;
        }
        Ok(Self {
            values: Values::StoredBlocks(tensors),
            rows,
            cols,
        })
    }

    #[cfg(feature = "quant-mlx")]
    fn affine(weight: AffineWeight<'a>) -> Self {
        Self {
            rows: weight.rows(),
            cols: weight.cols(),
            values: Values::Affine(Arc::new(weight)),
        }
    }

    /// The same matrix, owning its values: decoded, or for affine ones, copied with decoded scales and biases.
    pub fn into_owned(self) -> Result<Matrix> {
        let values = match self.values {
            Values::Dense(values) => Values::Dense(values),
            Values::StoredDense(tensor) => Values::Dense(Arc::new(tensor.to_f32s()?)),
            Values::Resident(resident) => Values::Resident(resident),
            #[cfg(feature = "quant-mlx")]
            Values::Affine(weight) => {
                Values::Affine(Arc::new(Arc::unwrap_or_clone(weight).into_owned()))
            }
            #[cfg(feature = "quant-fp")]
            Values::Blocks { split, inputs } => Values::Blocks { split, inputs },
            #[cfg(feature = "quant-fp")]
            Values::StoredBlocks(tensors) => Values::Blocks {
                split: Arc::new(
                    tensors
                        .split()
                        .unwrap_or_else(|| unreachable!("a quantized matrix")),
                ),
                inputs: tensors.inputs(),
            },
        };
        Ok(Weights {
            values,
            rows: self.rows,
            cols: self.cols,
        })
    }

    /// Whether [`outputs`](Self::outputs) decodes or unpacks the matrix's rows, once for all rows of inputs that it gets.
    const fn decodes_rows(&self) -> bool {
        match self.values {
            Values::StoredDense(_) => true,
            #[cfg(feature = "quant-mlx")]
            Values::Affine(_) => true,
            #[cfg(feature = "quant-fp")]
            Values::StoredBlocks(_) => true,
            _ => false,
        }
    }

    /// Whether products with the matrix can use the weights that `arithmetic` names, with activations of type `t`.
    pub fn check_arithmetic(&self, t: Element, arithmetic: WeightArithmetic) -> Result<()> {
        let rounds = match &self.values {
            Values::Dense(_) | Values::StoredDense(_) => None,
            Values::Resident(resident) => resident.rounds,
            #[cfg(feature = "quant-mlx")]
            Values::Affine(weight) => Some(weight.rounds()),
            #[cfg(feature = "quant-fp")]
            Values::Blocks { .. } | Values::StoredBlocks(_) => Some(false),
        };
        check_rounded(t, arithmetic, rounds)
    }

    /// `T(x · matrixᵀ)` for one row, shared between the cores if it is large enough.
    ///
    /// # Panics
    ///
    /// If `x` isn't as wide as the matrix, or the matrix can't use those weights.
    pub fn product(&self, t: Element, arithmetic: WeightArithmetic, x: &[f32]) -> Vec<f32> {
        let sums = products(&[(self, arithmetic, x)]);
        sums.into_iter().map(|v| t.round(v)).collect()
    }

    /// Prepares `x` for [`outputs`](Self::outputs) with the same `arithmetic`.
    fn input<'x>(&self, arithmetic: WeightArithmetic, x: &'x [f32]) -> Input<'x> {
        assert_eq!(x.len(), self.cols, "checked when encoded");
        #[cfg(feature = "quant-fp")]
        let blocks = |inputs: Option<BlockEncoding>| {
            assert_ne!(
                arithmetic,
                WeightArithmetic::Rounded,
                "checked when encoded"
            );
            inputs.map_or(Input::Plain(x), |inputs| Input::blocks(&inputs, x))
        };
        match (&self.values, arithmetic) {
            #[cfg(feature = "quant-fp")]
            (Values::Blocks { inputs, .. }, _) => blocks(*inputs),
            #[cfg(feature = "quant-fp")]
            (Values::StoredBlocks(tensors), _) => blocks(tensors.inputs()),
            #[cfg(feature = "quant-mlx")]
            (Values::Affine(weight), WeightArithmetic::Stored | WeightArithmetic::Fused) => {
                Input::Grouped(weight.inputs(x).expect("checked when encoded"))
            }
            #[cfg(feature = "quant-mlx")]
            (Values::Affine(weight), WeightArithmetic::Rounded) => {
                assert!(weight.rounds(), "checked when encoded");
                Input::Rounded(x.iter().map(|&v| bf16::from_f32(v).to_f32()).collect())
            }
            (Values::Dense(_) | Values::StoredDense(_), _) => Input::Plain(x),
            (Values::Resident(_), _) => unreachable!("materialized by `products`"),
        }
    }

    /// The outputs `rows` of the product with each of `inputs`, one after another, not rounded.
    fn outputs(&self, inputs: &[Input<'_>], rows: Range<usize>) -> Vec<f32> {
        match &self.values {
            Values::Dense(values) => {
                let values = &values[rows.start * self.cols..rows.end * self.cols];
                (inputs.iter())
                    .flat_map(|input| dots(values.chunks_exact(self.cols), input.plain()))
                    .collect()
            }
            Values::StoredDense(tensor) => {
                let mut values = Vec::new();
                in_parts(inputs, rows, |part| {
                    values.clear();
                    let decoded =
                        (tensor.slice(part)).and_then(|part| part.extend_f32s(&mut values));
                    decoded.expect("checked when loaded");
                    (inputs.iter())
                        .map(|input| dots(values.chunks_exact(self.cols), input.plain()))
                        .collect()
                })
            }
            Values::Resident(_) => unreachable!("materialized by `products`"),
            #[cfg(feature = "quant-mlx")]
            Values::Affine(weight) => {
                if let [Input::Rounded(_), ..] = inputs {
                    let inputs: Vec<_> = inputs.iter().map(Input::rounded).collect();
                    weight.outputs_rounded(&inputs, rows)
                } else {
                    let inputs: Vec<_> = inputs.iter().map(Input::grouped).collect();
                    weight.outputs(&inputs, rows)
                }
            }
            #[cfg(feature = "quant-fp")]
            Values::Blocks { split, .. } => (inputs.iter())
                .flat_map(|input| blocks_outputs(split, input, rows.clone()))
                .collect(),
            #[cfg(feature = "quant-fp")]
            Values::StoredBlocks(tensors) => in_parts(inputs, rows, |part| {
                let count = part.len();
                let part = tensors.rows(part).expect("rows of the matrix");
                if tensors.inputs().is_none() {
                    let values = part.values().expect("a quantized matrix");
                    return (inputs.iter())
                        .map(|input| dots(values.chunks_exact(self.cols), input.plain()))
                        .collect();
                }
                let split = part.split().expect("a quantized matrix");
                (inputs.iter())
                    .map(|input| blocks_outputs(&split, input, 0..count))
                    .collect()
            }),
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

    /// The [`products`] of the matrix with each row of `x`.
    pub fn rows_products(&self, arithmetic: WeightArithmetic, x: &[f32]) -> Vec<f32> {
        let rows = x.chunks_exact(self.cols);
        products(&rows.map(|x| (self, arithmetic, x)).collect::<Vec<_>>())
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
            (Values::StoredDense(_), _) => self.transposed_stored(x),
            #[cfg(feature = "quant-fp")]
            (Values::StoredBlocks(_), arithmetic) => {
                assert_ne!(
                    arithmetic,
                    WeightArithmetic::Rounded,
                    "checked when encoded"
                );
                self.transposed_stored(x)
            }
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

    /// [`transposed_sums`](Self::transposed_sums) for a matrix that [`decodes_rows`](Self::decodes_rows).
    fn transposed_stored(&self, x: &[f32]) -> Vec<f32> {
        let rows = (0..self.rows).map(|row| self.embedding(row).expect("a row of the matrix"));
        transposed(rows, self.cols, x)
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
            Values::StoredDense(tensor) => tensor.index(row)?.to_f32s()?,
            #[cfg(feature = "quant-fp")]
            Values::StoredBlocks(tensors) => tensors.rows(row..row + 1)?.values()?,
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

/// A row of inputs, prepared for products with one matrix.
enum Input<'a> {
    Plain(&'a [f32]),
    #[cfg(feature = "quant-mlx")]
    Grouped(GroupedInputs<'a>),
    /// Rounded to `bf16`.
    #[cfg(feature = "quant-mlx")]
    Rounded(Vec<f32>),
    /// Split into elements, and a scale per `block` of them.
    #[cfg(feature = "quant-fp")]
    Blocks {
        block: usize,
        elements: Vec<f32>,
        scales: Vec<f32>,
    },
}

impl Input<'_> {
    /// The row, not prepared.
    fn plain(&self) -> &[f32] {
        match self {
            Self::Plain(x) => x,
            #[cfg(any(feature = "quant-fp", feature = "quant-mlx"))]
            _ => unreachable!("an input prepared for another matrix"),
        }
    }

    #[cfg(feature = "quant-mlx")]
    fn grouped(&self) -> &GroupedInputs<'_> {
        match self {
            Self::Grouped(inputs) => inputs,
            _ => unreachable!("an input prepared for another matrix"),
        }
    }

    #[cfg(feature = "quant-mlx")]
    fn rounded(&self) -> &[f32] {
        match self {
            Self::Rounded(x) => x,
            _ => unreachable!("an input prepared for another matrix"),
        }
    }

    /// `x` rounded by `encoding`.
    #[cfg(feature = "quant-fp")]
    fn blocks(encoding: &BlockEncoding, x: &[f32]) -> Self {
        let block = encoding.block();
        let (mut elements, mut scales) = (vec![0.0; x.len()], vec![0.0; x.len() / block]);
        encoding
            .split(x, &mut elements, &mut scales)
            .expect("checked when encoded");
        Self::Blocks {
            block,
            elements,
            scales,
        }
    }
}

/// The [`products`] of each matrix with its row, or its transposed products if `transposed`. Those are shared a row at a time.
fn oriented_products(
    arithmetic: WeightArithmetic,
    transposed: bool,
    rows: Vec<(&Matrix, &[f32])>,
) -> Vec<f32> {
    if transposed {
        let work = rows.first().map_or(0, |(m, _)| m.work());
        cores::flat_map(&rows, work, |(m, x)| m.transposed_sums(arithmetic, x))
    } else {
        products(
            &rows
                .into_iter()
                .map(|(m, x)| (m, arithmetic, x))
                .collect::<Vec<_>>(),
        )
    }
}

/// The most outputs of a product that a thread computes at a time in [`products`]. A multiple of the rows that `dots` processes
/// together.
const TILE: usize = 64;

/// The multiplications of a tile from which on it gets fewer outputs than [`TILE`], so that matrices with few outputs are divided too.
const ENOUGH: usize = 1 << 19;

/// The most rows of inputs that a tile multiplies by a matrix whose rows it decodes. They share the decoded rows.
const SHARING: usize = 16;

/// The outputs `rows` of each of `inputs`, one after another. `part` computes a few of the rows at a time, so that decoded rows stay in
/// the cache, and returns their outputs for each input.
fn in_parts(
    inputs: &[Input<'_>],
    rows: Range<usize>,
    mut part: impl FnMut(Range<usize>) -> Vec<Vec<f32>>,
) -> Vec<f32> {
    let mut outputs = vec![Vec::with_capacity(rows.len()); inputs.len()];
    for first in rows.clone().step_by(TOGETHER) {
        let sums = part(first..(first + TOGETHER).min(rows.end));
        for (outputs, sums) in outputs.iter_mut().zip(sums) {
            outputs.extend(sums);
        }
    }
    outputs.concat()
}

/// The products of each matrix with its row, `x · matrixᵀ`, not rounded, one after another. The outputs of all products are shared
/// between the cores in tiles, so a single row uses several cores too. Each output is computed by one thread.
///
/// Consecutive products with the same matrix share the work of decoding its rows.
///
/// # Panics
///
/// If a row isn't as wide as its matrix, or a matrix can't use those weights.
pub fn products(work: &[(&Weights<'_>, WeightArithmetic, &[f32])]) -> Vec<f32> {
    // A resident matrix is decoded here, before its outputs are shared.
    let matrices: Vec<_> = (work.iter())
        .map(|(m, ..)| m.materialized().expect("checked when materialized"))
        .collect();

    let widest = matrices.iter().map(|m| m.cols).max().unwrap_or(0);
    let rows: Vec<_> = (matrices.iter().zip(work))
        .map(|(m, &(_, arithmetic, x))| (&**m, arithmetic, x))
        .collect();
    let inputs = cores::flat_map(&rows, widest, |(m, arithmetic, x)| [m.input(arithmetic, x)]);

    // Rows of inputs that share a tile share the rows it decodes. If there are many, it computes fewer outputs of each.
    let (mut tiles, mut at) = (Vec::new(), 0);
    for same in work.chunk_by(|a, b| ptr::eq(a.0, b.0) && a.1 == b.1) {
        let matrix = &*matrices[at];
        let sharing = if matrix.decodes_rows() { SHARING } else { 1 };
        let end = at + same.len();
        for start in (at..end).step_by(sharing) {
            let end = (start + sharing).min(end);
            let height = (ENOUGH / (matrix.cols * (end - start))).next_multiple_of(TOGETHER);
            let height = height.clamp(TOGETHER, TILE);
            tiles.extend((0..matrix.rows).step_by(height).map(|first| Tile {
                products: [start, end],
                outputs: [first, (first + height).min(matrix.rows)],
            }));
        }
        at = end;
    }

    let most = tiles.iter().map(Tile::len).max().unwrap_or(0);
    let computed = cores::flat_map(&tiles, most * widest, |tile| {
        let ([start, end], [first, last]) = (tile.products, tile.outputs);
        matrices[start].outputs(&inputs[start..end], first..last)
    });
    // Without sharing, the outputs are in order already.
    if tiles
        .iter()
        .all(|tile| tile.products[1] - tile.products[0] == 1)
    {
        return computed;
    }

    // Put each product's outputs together.
    let starts: Vec<usize> = (matrices.iter())
        .scan(0, |next, m| Some(mem::replace(next, *next + m.rows)))
        .collect();
    let mut sums = vec![0.0; computed.len()];
    let mut computed = &computed[..];
    for tile in tiles {
        let ([start, end], [first, last]) = (tile.products, tile.outputs);
        for at in &starts[start..end] {
            let (values, rest) = computed.split_at(last - first);
            sums[at + first..at + last].copy_from_slice(values);
            computed = rest;
        }
    }
    sums
}

/// The part of [`products`] that a thread computes at a time: some outputs of consecutive products with one matrix. Each pair has a
/// first index and the one after the last.
#[derive(Clone, Copy)]
struct Tile {
    products: [usize; 2],
    outputs: [usize; 2],
}

impl Tile {
    /// The number of outputs it computes in all.
    const fn len(&self) -> usize {
        (self.products[1] - self.products[0]) * (self.outputs[1] - self.outputs[0])
    }
}

/// The outputs `rows` of the product of `split` with `input`.
#[cfg(feature = "quant-fp")]
fn blocks_outputs(split: &Split, input: &Input<'_>, rows: Range<usize>) -> Vec<f32> {
    match input {
        Input::Plain(x) => dots_of(rows.len(), |row| split.row(rows.start + row), x),
        Input::Blocks {
            block,
            elements,
            scales,
        } => blocks_product(split, (*block, elements, scales), rows),
        #[cfg(feature = "quant-mlx")]
        _ => unreachable!("an input prepared for another matrix"),
    }
}

/// The outputs `rows` of `split · x`, with `x` split into `elements` and a scale per `block`. Follows the reference's block-scaled
/// products: a run of elements ends where a block of the input or of the weights ends. The products in a run are added first. The sum
/// is multiplied by the input's scale, then by the weights' scale, and added to the output in `f32`.
#[cfg(feature = "quant-fp")]
fn blocks_product(split: &Split, input: (usize, &[f32], &[f32]), rows: Range<usize>) -> Vec<f32> {
    let whole = rows.end - rows.len() % TOGETHER;
    let mut sums = Vec::with_capacity(rows.len());
    for first in (rows.start..whole).step_by(TOGETHER) {
        sums.extend(blocks_rows::<TOGETHER>(split, first, input));
    }
    for row in whole..rows.end {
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
                let rows = x.chunks_exact(width).map(|x| (&*matrix, x)).collect();
                t.write(&out, &oriented_products(arithmetic, transposed, rows))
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
                let matrices = matrices.iter().map(|matrix| &**matrix).cycle();
                let rows = matrices.zip(x.chunks_exact(width)).collect();
                t.write(&out, &oriented_products(arithmetic, transposed, rows))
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
                let mut values = matrix.rows_products(arithmetic, &x);
                for row in values.chunks_exact_mut(matrix.rows) {
                    row.iter_mut().zip(&bias).for_each(|(v, b)| *v += b);
                }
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
                let mut values = matrix.rows_products(arithmetic, &t.read(&x));
                for (v, &a) in values.iter_mut().zip(&addend) {
                    // A zero is added as `-0.0`, which leaves every sum's bits as they are.
                    *v += if a == 0.0 { -0.0 } else { a };
                }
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
                Element::F32.write(&out, &matrix.rows_products(arithmetic, &t.read(&x)))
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
    /// The matrix of `rows × cols` whose tensors, in the order of the layout's parts, are `parts`, read there.
    fn matrix<'a>(&self, shape: [usize; 2], parts: &[TensorView<'a>]) -> Result<Weights<'a>>;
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
    /// The matrix of `rows × cols` whose tensors are `parts`, read there.
    pub fn matrix<'a>(self, shape: [usize; 2], parts: &[TensorView<'a>]) -> Result<Weights<'a>> {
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

/// An escaped matrix is decoded when it is loaded, as its products' values.
impl Stored for DenseLayout {
    fn matrix<'a>(&self, shape: [usize; 2], parts: &[TensorView<'a>]) -> Result<Weights<'a>> {
        match (self, parts) {
            (Self::Plain(_), [weight]) => Weights::stored_dense(weight, shape),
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
                Weights::dense(values.to_f32s()?, shape)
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
    fn matrix<'a>(&self, shape: [usize; 2], parts: &[TensorView<'a>]) -> Result<Weights<'a>> {
        match (self, parts) {
            (Self::Dense(layout), _) => layout.matrix(shape, parts),
            (Self::Quantized { params, .. }, [weight, scales, biases]) => {
                let matrix = Weights::affine(AffineWeight::new(weight, scales, biases, *params)?);
                matrix.check(shape[0], shape[1])?;
                Ok(matrix)
            }
            (Self::Paletted { params, .. }, [weight, palette, indices]) => {
                let paletted = AffineWeight::paletted(weight, palette, indices, 0, *params)?;
                let matrix = Weights::affine(paletted);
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
    fn matrix<'a>(&self, shape: [usize; 2], parts: &[TensorView<'a>]) -> Result<Weights<'a>> {
        Weights::blocks(BlockTensors::new(*self, shape, parts)?)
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
        } => Weights::affine(AffineWeight::new(weight, scales, biases, *params)?).into_owned(),
        AffineTensors::Paletted {
            weight,
            palette,
            indices,
            offset,
            params,
            ..
        } => Weights::affine(AffineWeight::paletted(
            weight, palette, indices, *offset, *params
        )?)
        .into_owned(),
    }
);

matrix_families!(
    #[cfg(feature = "quant-fp")]
    BlockFloat,
    |tensors| Weights::blocks(tensors.clone())?.into_owned()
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

#[cfg(test)]
mod tests {
    use std::slice;

    use super::*;

    /// Wide enough that the products of several rows use several threads.
    const COLS: usize = 1024;

    /// Values with different magnitudes and signs.
    fn values(count: usize) -> Vec<f32> {
        (0..count)
            .map(|i| f32::from(u8::try_from(i * 37 % 251).unwrap()) / 73.0 - 1.6)
            .collect()
    }

    /// Bytes with every value but those of small floats that aren't numbers.
    #[cfg(any(feature = "quant-fp", feature = "quant-mlx"))]
    fn codes(count: usize) -> Vec<u8> {
        (0..count)
            .map(|i| u8::try_from((i * 113 + i / 256 * 31) % 256).unwrap())
            .map(|code| if code & 0x7f == 0x7f { 1 } else { code })
            .collect()
    }

    fn bits(values: &[f32]) -> Vec<u32> {
        values.iter().map(|v| v.to_bits()).collect()
    }

    /// Checks that `matrix`'s products have the same bits as each output computed alone from its decoded values. There are more rows
    /// of inputs than share decoded rows.
    fn check(matrix: Weights<'_>, arithmetic: WeightArithmetic) {
        let x: Vec<f32> = (values((SHARING + 1) * COLS).into_iter())
            .map(|v| Element::Bf16.round(v))
            .collect();
        let decoded = matrix.clone().into_owned().unwrap();

        let alone: Vec<f32> = (x.as_chunks::<COLS>().0.iter())
            .flat_map(|x| {
                let input = decoded.input(arithmetic, x);
                (0..decoded.rows)
                    .flat_map(|row| decoded.outputs(slice::from_ref(&input), row..row + 1))
                    .collect::<Vec<_>>()
            })
            .collect();

        for matrix in [matrix, decoded] {
            let shared = matrix.rows_products(arithmetic, &x);
            assert_eq!(bits(&shared), bits(&alone), "{} outputs", matrix.rows);
        }
    }

    /// Numbers of outputs around the ends of tiles.
    const OUTPUTS: [usize; 7] = [1, 63, 64, 65, 127, 128, 129];

    /// The matrix of `outputs` × [`COLS`] in `layout`, whose parts have the bytes that `bytes` makes for them.
    fn stored<'a>(
        layout: &impl Stored,
        outputs: usize,
        bytes: impl Fn(usize, &TensorDesc) -> Vec<u8>,
        kept: &'a mut Vec<(TensorDesc, Vec<u8>)>,
    ) -> Weights<'a> {
        let descs = layout.parts(outputs, COLS).unwrap();
        *kept = (descs.into_iter().enumerate())
            .map(|(at, desc)| (desc.clone(), bytes(at, &desc)))
            .collect();
        let parts: Vec<_> = (kept.iter())
            .map(|(desc, bytes)| TensorView::new(desc.clone(), bytes).unwrap())
            .collect();
        layout.matrix([outputs, COLS], &parts).unwrap()
    }

    /// The bytes of `desc`'s floats.
    fn floats_of(desc: &TensorDesc) -> Vec<u8> {
        let values = values(desc.numel());
        match desc.dtype {
            DType::BF16 => (values.iter())
                .flat_map(|&v| half::bf16::from_f32(v).to_le_bytes())
                .collect(),
            _ => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        }
    }

    #[test]
    fn dense_products_are_the_same_in_tiles() {
        for (outputs, dtype) in (OUTPUTS.into_iter())
            .flat_map(|outputs| [(outputs, DType::F32), (outputs, DType::BF16)])
        {
            let layout = DenseLayout::Plain(dtype);
            let mut kept = Vec::new();
            let matrix = stored(&layout, outputs, |_, desc| floats_of(desc), &mut kept);
            check(matrix, WeightArithmetic::Stored);
        }
    }

    #[cfg(feature = "quant-mlx")]
    #[test]
    fn affine_products_are_the_same_in_tiles() {
        use rheon_quant_mlx::AffineParams;

        for (outputs, width) in OUTPUTS.into_iter().flat_map(|n| [(n, 4), (n, 6)]) {
            let layout = AffineLayout::Quantized {
                params: AffineParams::new(width, 64).unwrap(),
                scales: DType::BF16,
            };
            let bytes = |at, desc: &TensorDesc| match at {
                0 => codes(desc.numel() * 4),
                _ => floats_of(desc),
            };
            let mut kept = Vec::new();
            let matrix = stored(&layout, outputs, bytes, &mut kept);

            for arithmetic in [WeightArithmetic::Stored, WeightArithmetic::Rounded] {
                check(matrix.clone(), arithmetic);
            }
        }
    }

    #[cfg(feature = "quant-mlx")]
    #[test]
    fn products_of_several_matrices_keep_their_order() {
        use rheon_quant_mlx::AffineParams;

        let affine = AffineLayout::Quantized {
            params: AffineParams::new(4, 64).unwrap(),
            scales: DType::BF16,
        };
        let bytes = |at, desc: &TensorDesc| match at {
            0 => codes(desc.numel() * 4),
            _ => floats_of(desc),
        };
        let (mut kept_small, mut kept_large, mut kept_plain) = (Vec::new(), Vec::new(), Vec::new());
        let dense = DenseLayout::Plain(DType::F32);
        let small = stored(&affine, 9, bytes, &mut kept_small);
        let large = stored(&affine, 130, bytes, &mut kept_large);
        let plain = stored(&dense, 70, |_, desc| floats_of(desc), &mut kept_plain);
        let x = values(COLS);
        let x: Vec<f32> = x.into_iter().map(|v| Element::Bf16.round(v)).collect();
        let y: Vec<f32> = x.iter().map(|v| -2.0 * v).collect();

        // The same matrix with other weights or after another matrix, and several rows in a row.
        let (as_stored, rounded) = (WeightArithmetic::Stored, WeightArithmetic::Rounded);
        let work = [
            (&large, as_stored, &x[..]),
            (&large, as_stored, &y),
            (&large, rounded, &y),
            (&small, rounded, &x),
            (&plain, as_stored, &x),
            (&plain, as_stored, &y),
            (&large, as_stored, &y),
        ];
        let together = products(&work);

        let alone: Vec<f32> = work.iter().flat_map(|one| products(&[*one])).collect();
        assert_eq!(bits(&together), bits(&alone));
    }

    #[cfg(feature = "quant-fp")]
    #[test]
    fn block_products_are_the_same_in_tiles() {
        use rheon_core::{Minifloat, ScaleRule};

        let rounds = BlockEncoding::new(
            Minifloat::E4M3,
            32,
            Minifloat::E8M0,
            1e-4,
            ScaleRule::PowerUp,
        )
        .unwrap();
        // Rows of the first layout share scales, five at a time, but the first two rows have their own.
        let layouts = |inputs| {
            [
                BlockLayout::Fp8 {
                    block: [5, 64],
                    offset: 3,
                    inputs,
                },
                BlockLayout::Fp4 { block: 32, inputs },
            ]
        };
        let bytes = |at, desc: &TensorDesc| match at {
            0 => codes(desc.numel()),
            // Scales near one.
            _ => (0..desc.numel())
                .map(|i| 120 + u8::try_from(i * 7 % 11).unwrap())
                .collect(),
        };

        for (outputs, inputs) in (OUTPUTS.into_iter()).flat_map(|n| [(n, None), (n, Some(rounds))])
        {
            for layout in layouts(inputs) {
                let mut kept = Vec::new();
                let matrix = stored(&layout, outputs, bytes, &mut kept);
                check(matrix, WeightArithmetic::Stored);
            }
        }
    }

    #[test]
    fn stored_rows_are_transposed_and_embedded_as_decoded() {
        let mut kept = Vec::new();
        let layout = DenseLayout::Plain(DType::BF16);
        let matrix = stored(&layout, 5, |_, desc| floats_of(desc), &mut kept);
        let decoded = matrix.clone().into_owned().unwrap();

        let sums = |matrix: &Weights<'_>| {
            matrix.transposed_sums(WeightArithmetic::Stored, &[0.5, -1.0, 2.0, 0.0, 3.0])
        };
        assert_eq!(bits(&sums(&matrix)), bits(&sums(&decoded)));
        assert_eq!(matrix.embedding(4).unwrap(), decoded.embedding(4).unwrap());
    }
}
