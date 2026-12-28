//! Matrices, embeddings, norms and functions of each value.

use std::sync::Arc;

#[cfg(feature = "quant-mlx")]
use crate::affine;
use half::bf16;
use rheon_core::{
    CacheRows, DType, Dense, Error, HostMatrix as _, Profile, QuantFormat, Result, TensorDesc,
    WeightArithmetic,
    backend::{Backend as _, Batch as _, DeviceBuffer as _},
};
use rheon_layers::base::{
    Add, AddTerm, BestTokens, BiasedLinear, Binary, CopyRows, Elementwise, Embedding,
    ExactGroupedLinear, ExactLinear, GroupedLinear, GroupedLinearTransposed, LayerNorm, Linear,
    LowRankProduct, NormParams, Operation, Read, RmsNorm, RmsNormOnce, Unary, Usage,
    check_layer_norm, check_tokens,
};
use rheon_queue::worker::HostCheck;
#[cfg(feature = "quant-mlx")]
use std::slice;

use crate::{
    Backend, Batch, Buffer, Candidate,
    kernels::{Arg, Function, Launch},
    matrix::{self, Matrix, Values},
    memory::Allocation,
    projections,
    queue::{Command, Step},
};

/// An operand does not fit the CUDA operation.
#[derive(Debug, thiserror::Error)]
pub enum OperandError {
    /// Only f32 and bf16 activations are supported.
    #[error("unsupported activation type {dtype:?}")]
    Element {
        /// Element type.
        dtype: DType,
    },
    /// Wide products need dense weights.
    #[error("products with f32 outputs of quantized matrices, on CUDA")]
    Wide,
    /// The requested rows exceed their buffer.
    #[error("{rows} rows of {width} bytes at row {start} exceed {held} bytes")]
    Slice {
        /// Starting offset.
        start: usize,
        /// Number of rows.
        rows: usize,
        /// Row width.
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
    /// An expert pick is absent from the list.
    #[error("a pick of an unlisted expert")]
    Unlisted,
    /// The token width exceeds 32 bits.
    #[error("rows of {width} tokens")]
    Tokens {
        /// Row width.
        width: usize,
    },
    /// Operand sizes must agree.
    #[error("buffer has {actual} bytes, expected {expected}")]
    Size {
        /// Supplied value.
        actual: usize,
        /// Required value.
        expected: usize,
    },
    /// The byte count does not represent whole elements.
    #[error("{len} bytes of {dtype:?}")]
    Length {
        /// Requested length.
        len: usize,
        /// Element type.
        dtype: DType,
    },
    /// Grouped products require at least one matrix.
    #[error("grouped products of no groups")]
    EmptyGroup,
    /// Grouped matrices must have equal dimensions.
    #[error("shape {actual:?} differs from {expected:?}")]
    Group {
        /// Supplied value.
        actual: [usize; 2],
        /// Required value.
        expected: [usize; 2],
    },
    /// The grouped width exceeds the address space.
    #[error("width {width} times {groups} groups overflows")]
    Width {
        /// Number of weight groups.
        groups: usize,
        /// Row width.
        width: usize,
    },
    /// The kernel needs contiguous rows.
    #[error("rows apart in this product, on CUDA")]
    Disjoint,
    /// The weight groups do not fit the rows.
    #[error("{rows} rows of {groups} weight groups (twice: {twice})")]
    Groups {
        /// Number of rows.
        rows: usize,
        /// Number of weight groups.
        groups: usize,
        /// Whether the weights are applied twice.
        twice: bool,
    },
    /// The product requires a decoded matrix.
    #[error("an escaped matrix read as stored")]
    Escaped,
    /// The kernel requires native attention arithmetic.
    #[error("replaying latent attention rounding on CUDA")]
    ReplayAttention,
    /// The kernel requires native recurrent arithmetic.
    #[error("replaying recurrent layer rounding on CUDA")]
    ReplayRecurrent,
}

/// The activation types the kernels have.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Element {
    F32,
    Bf16,
}

impl Element {
    /// The kernels' type for `dtype`; others fail.
    pub fn new(dtype: DType) -> Result<Self> {
        match dtype {
            DType::F32 => Ok(Self::F32),
            DType::BF16 => Ok(Self::Bf16),
            _ => Err(Error::capability(OperandError::Element { dtype })),
        }
    }

    /// The type.
    pub const fn dtype(self) -> DType {
        match self {
            Self::F32 => DType::F32,
            Self::Bf16 => DType::BF16,
        }
    }

    /// Kernel `family` for this type.
    pub const fn kernel(self, family: Family) -> &'static str {
        match self {
            Self::F32 => family.0,
            Self::Bf16 => family.1,
        }
    }

    /// `v` rounded to this type, as the kernels round.
    pub fn round(self, v: f32) -> f32 {
        match self {
            Self::F32 => v,
            Self::Bf16 => bf16::from_f32(v).to_f32(),
        }
    }

    /// Rows of `width` values in `buffer`. Fails unless they fill it and there is at least one.
    pub fn rows(self, buffer: &Buffer, width: usize) -> Result<usize> {
        TensorDesc::count_rows(self.dtype(), width, buffer.byte_len())
    }
}

/// A kernel's names for `f32` and `bf16`.
#[derive(Clone, Copy, Debug)]
pub struct Family(&'static str, &'static str);

impl Family {
    /// The kernel named `f32` for `f32` activations, and `bf16` for `bf16` ones.
    pub const fn new(f32: &'static str, bf16: &'static str) -> Self {
        Self(f32, bf16)
    }
}

macro_rules! family {
    ($name:literal) => {
        Family::new(concat!($name, "_f32"), concat!($name, "_bf16"))
    };
}

const MATMUL: Family = family!("matmul");
const MATMUL_WIDE: Family = family!("matmul_wide");
const MATMUL_BIASED: Family = family!("matmul_biased");
const MATMUL_TRANSPOSED: Family = family!("matmul_transposed");
const EMBED: Family = family!("embed");
const BINARY: Family = family!("binary");
const UNARY: Family = family!("unary");
const SCALE_ROWS: Family = family!("scale_rows");
const RMS_NORM: Family = family!("rms_norm");
const LAYER_NORM: Family = family!("layer_norm");
const PERMUTE: Family = family!("permute");
const BEST: Family = family!("best");
const LOW_RANK_DOWN: Family = family!("low_rank_down");
const LOW_RANK_UP: Family = Family::new("low_rank_up", "low_rank_up");
const ADD_TERM: Family = family!("add_term");

/// Records `launch` in `batch`.
pub fn record(batch: &mut Batch, launch: Launch) {
    batch.steps.push(Step::Run(Command::Launch(launch)));
}

/// Require Native for an operation without a Replay implementation.
pub fn native(profile: Profile, what: OperandError) -> Result<()> {
    match profile {
        Profile::Native => Ok(()),
        Profile::Replay => Err(Error::capability(what)),
    }
}

pub fn u64_of(n: usize) -> u64 {
    n as u64
}

impl Backend {
    /// Encodes `out = T(x · matrixᵀ + bias)`, or `T(x · matrix)` if `transposed` (without a bias).
    #[expect(clippy::too_many_arguments, reason = "the operands of a product")]
    fn product(
        &self,
        batch: &mut Batch,
        dtype: DType,
        arithmetic: WeightArithmetic,
        transposed: bool,
        matrix: &Matrix,
        bias: Option<&Buffer>,
        [x, out]: [&Buffer; 2],
    ) -> Result<()> {
        let t = Element::new(dtype)?;
        let (from, to) = if transposed {
            (matrix.rows(), matrix.cols())
        } else {
            (matrix.cols(), matrix.rows())
        };
        let rows = t.rows(x, from)?;
        TensorDesc::new(dtype, [rows, to]).check_bytes(out.byte_len())?;
        if let Some(bias) = bias {
            TensorDesc::new(DType::F32, [matrix.rows()]).check_bytes(bias.byte_len())?;
        }
        let args = [Arg::In(Arc::clone(&x.0)), Arg::Out(Arc::clone(&out.0))];
        // A decode the product reads, with it or not at all.
        batch.atomically(|batch| {
            let launch = product_launch(
                self, batch, t, arithmetic, transposed, matrix, bias, args, rows,
            )?;
            record(batch, launch);
            Ok(())
        })
    }

    /// Encodes `out = x · matrixᵀ` in `f32`, not rounded, for a dense matrix.
    fn wide(
        &self,
        batch: &mut Batch,
        dtype: DType,
        arithmetic: WeightArithmetic,
        matrix: &Matrix,
        [x, out]: [&Buffer; 2],
    ) -> Result<()> {
        let t = Element::new(dtype)?;
        let rows = t.rows(x, matrix.cols())?;
        TensorDesc::new(DType::F32, [rows, matrix.rows()]).check_bytes(out.byte_len())?;
        let usage = Usage::new(Operation::Forward, dtype, arithmetic);
        // A decode the product reads, with it or not at all.
        batch.atomically(|batch| {
            let matrix = matrix::read(self, batch, usage, matrix)?;
            let Values::Dense { weight, kind } = matrix.values() else {
                return Err(Error::capability(OperandError::Wide));
            };
            let mut args = vec![
                Arg::In(Arc::clone(&x.0)),
                weight.arg(),
                kind.arg(),
                Arg::Out(Arc::clone(&out.0)),
            ];
            args.extend([rows, matrix.cols(), matrix.rows()].map(|n| Arg::U64(u64_of(n))));
            let launch = launch_over(self, t, MATMUL_WIDE, rows * matrix.rows(), args)?;
            record(batch, launch);
            Ok(())
        })
    }

    /// Encodes the rows of `matrix` that `tokens` name into `out`, once the tokens are checked.
    fn embedding(
        &self,
        batch: &mut Batch,
        dtype: DType,
        matrix: &Matrix,
        tokens: &Buffer,
        out: &Buffer,
    ) -> Result<()> {
        let t = Element::new(dtype)?;
        let rows = TensorDesc::count_rows(DType::U32, 1, tokens.byte_len())?;
        TensorDesc::new(dtype, [rows, matrix.cols()]).check_bytes(out.byte_len())?;
        let checked = rheon_core::Backend::alloc_unset(self, &TensorDesc::new(DType::U32, [rows]))?;
        let shape = [rows, matrix.cols()].map(|n| Arg::U64(u64_of(n)));
        let (ids, to) = (
            Arg::In(Arc::clone(&checked.0)),
            Arg::Out(Arc::clone(&out.0)),
        );
        // A decode the embedding reads, with it or not at all.
        batch.atomically(|batch| {
            let usage = Usage::new(Operation::Embedding, dtype, WeightArithmetic::Stored);
            let matrix = matrix::read(self, batch, usage, matrix)?;
            let launch = match matrix.values() {
                Values::Dense { weight, kind } => {
                    let mut args = vec![weight.arg(), kind.arg(), ids, to];
                    args.extend(shape);
                    launch_over(self, t, EMBED, rows * matrix.cols(), args)?
                }
                Values::Escaped(_) => return Err(stored_escaped()),
                #[cfg(feature = "quant-fp")]
                Values::Blocks(_) => {
                    return Err(crate::fp::refused(Operation::Embedding));
                }
                #[cfg(feature = "quant-mlx")]
                Values::Affine(packed) => {
                    let mut args: Vec<Arg> = packed.args()?.into();
                    args.extend([ids, to]);
                    args.extend(shape);
                    args.extend(packed.layout());
                    args.push(Arg::U32(u32::from(packed.rounds)));
                    Launch::over(
                        &self.device,
                        kernel(self, t.kernel(crate::affine::EMBED))?,
                        u64_of(rows * matrix.cols()),
                        args,
                    )?
                }
            };
            batch.steps.push(Step::Check(Check::Tokens(Tokens {
                written: Arc::clone(&tokens.0),
                checked: checked.0,
                limit: matrix.rows(),
            })));
            record(batch, launch);
            Ok(())
        })
    }
}

/// Implements the matrix families for a format whose matrices are [`Matrix`].
macro_rules! matrix_families {
    ($(#[$cfg:meta])* $format:ty, |$backend:ident, $tensors:ident| $matrix:expr) => {
        $(#[$cfg])*
        impl Linear<$format> for Backend {
            type Matrix = Matrix;

            fn matrix(&self, $tensors: &<$format as QuantFormat>::Tensors<'_>) -> Result<Matrix> {
                let $backend = self;
                $matrix
            }

            fn shape(&self, matrix: &Matrix) -> [usize; 2] {
                [matrix.rows(), matrix.cols()]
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
                self.product(batch, dtype, arithmetic, false, matrix, None, [x, out])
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
                self.product(batch, dtype, arithmetic, true, matrix, None, [x, out])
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
                self.wide(batch, dtype, arithmetic, matrix, [x, out])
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
                grouped(self, batch, (dtype, arithmetic), false, matrices, x, out)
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
                grouped(self, batch, (dtype, arithmetic), true, matrices, x, out)
            }
        }

        /// Each output has a fixed order independent of the call’s row count.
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
                self.product(batch, dtype, arithmetic, false, matrix, Some(bias), [x, out])
            }
        }

        /// Each output has a fixed order independent of the call’s row count.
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
                self.embedding(batch, dtype, matrix, tokens, out)
            }
        }
    };
}

matrix_families!(Dense, |backend, tensors| dense(backend, tensors));
matrix_families!(
    #[cfg(feature = "quant-mlx")]
    rheon_quant_mlx::Affine,
    |backend, tensors| match tensors {
        rheon_quant_mlx::AffineTensors::Dense(matrix) => dense(backend, matrix),
        quantized @ rheon_quant_mlx::AffineTensors::Quantized { .. } => {
            crate::affine::Packed::matrix(backend, quantized)
        }
        paletted @ rheon_quant_mlx::AffineTensors::Paletted { .. } => {
            crate::affine::Packed::matrix(backend, paletted)
        }
    }
);
matrix_families!(
    #[cfg(feature = "quant-fp")]
    rheon_quant_fp::BlockFloat,
    |backend, tensors| crate::fp::matrix(backend, tensors)
);

impl CopyRows for Backend {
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
        let mut copies = Vec::with_capacity(from.len());
        let mut total = 0_usize;
        for rows in from {
            let end = rows.start.checked_add(rows.rows);
            let part =
                end.and_then(|end| Some(rows.start.checked_mul(width)?..end.checked_mul(width)?));
            let part =
                part.filter(|part| part.end <= rheon_core::DeviceBuffer::byte_len(rows.buffer));
            let part = part.ok_or_else(|| {
                Error::mismatch(OperandError::Slice {
                    start: rows.start,
                    rows: rows.rows,
                    width,
                    held: rows.buffer.byte_len(),
                })
            })?;
            if !part.is_empty() {
                copies.push(Command::Copy {
                    from: Arc::clone(&rows.buffer.0),
                    from_at: part.start,
                    to: Arc::clone(&out.0),
                    to_at: total,
                    len: part.len(),
                });
            }
            total = total.saturating_add(part.len());
        }
        if total != out.byte_len() {
            return Err(Error::mismatch(OperandError::Copy {
                actual: total,
                expected: out.byte_len(),
            }));
        }
        batch.steps.extend(copies.into_iter().map(Step::Run));
        Ok(())
    }
}

/// A check on the host, in a batch, of what the work before it wrote: it fails the batch, or writes what kernels after it read.
#[derive(Debug)]
pub enum Check {
    Tokens(Tokens),
    /// Check the invalid-pick flag that the routes before it share.
    Route(Arc<Allocation>),
    Picked(crate::attn::Picked),
}

impl HostCheck for Check {
    fn run(&self) -> Result<()> {
        match self {
            Self::Tokens(tokens) => tokens.run(),
            Self::Route(flag) => {
                if flag.read()? == [0; 4] {
                    Ok(())
                } else {
                    Err(Error::contract(OperandError::Unlisted))
                }
            }
            Self::Picked(picked) => picked.run(),
        }
    }
}

/// Checks tokens on the host and copies them, for a kernel that can't reject any.
#[derive(Debug)]
pub struct Tokens {
    pub written: Arc<Allocation>,
    pub checked: Arc<Allocation>,
    /// What every token has to be below.
    pub limit: usize,
}

impl Tokens {
    fn run(&self) -> Result<()> {
        let bytes = self.written.read()?;
        check_tokens(&bytes, self.limit)?;
        self.checked.write(0, &bytes)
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
        self.binary(batch, dtype, Binary::Add, a, b, out)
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
        let t = Element::new(dtype)?;
        // A token is a `u32`, below the one that says there is none.
        if u32::try_from(width).is_err() {
            return Err(Error::mismatch(OperandError::Tokens { width }));
        }
        let rows = t.rows(scores, width)?;
        TensorDesc::new(DType::U32, [rows]).check_bytes(out.byte_len())?;
        let mut args = vec![Arg::In(Arc::clone(&scores.0)), Arg::Out(Arc::clone(&out.0))];
        args.extend([rows, width].map(|n| Arg::U64(u64_of(n))));
        let launch = if self.candidate == Candidate::Reductions {
            launch_warps(self, t, family!("warp_best"), rows, args)?
        } else {
            launch_over(self, t, BEST, rows, args)?
        };
        record(batch, launch);
        Ok(())
    }
}

/// Its sums in the CPU's order, with contraction off: the CPU's bytes.
impl LowRankProduct for Backend {
    fn low_rank(
        &self,
        batch: &mut Batch,
        dtype: DType,
        x: &Buffer,
        [a, b]: [&Buffer; 2],
        (rank, scale): (usize, f32),
        out: &mut Buffer,
    ) -> Result<()> {
        let t = Element::new(dtype)?;
        let inputs = TensorDesc::count_rows(DType::F32, rank, a.byte_len())?;
        let outputs = TensorDesc::count_rows(DType::F32, rank, b.byte_len())?;
        let rows = t.rows(x, inputs)?;
        TensorDesc::new(DType::F32, [rows, outputs]).check_bytes(out.byte_len())?;
        let low = self.alloc_unset(&TensorDesc::new(DType::F32, [rows, rank]))?;
        let mut args = vec![
            Arg::In(Arc::clone(&x.0)),
            Arg::In(Arc::clone(&a.0)),
            Arg::Out(Arc::clone(&low.0)),
        ];
        args.extend([rows, inputs, rank].map(|n| Arg::U64(u64_of(n))));
        let down = launch_over(self, t, LOW_RANK_DOWN, rows * rank, args)?;
        let mut args = vec![
            Arg::In(Arc::clone(&low.0)),
            Arg::In(Arc::clone(&b.0)),
            Arg::Out(Arc::clone(&out.0)),
        ];
        args.extend([rows, rank, outputs].map(|n| Arg::U64(u64_of(n))));
        args.push(Arg::F32(scale));
        let up = launch_over(self, t, LOW_RANK_UP, rows * outputs, args)?;
        record(batch, down);
        record(batch, up);
        Ok(())
    }
}

/// A zero added as `-0.0`, in `f32`, as the CPU's.
impl AddTerm for Backend {
    fn add_term(
        &self,
        batch: &mut Batch,
        dtype: DType,
        term: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        let t = Element::new(dtype)?;
        let n = t.rows(out, 1)?;
        TensorDesc::new(DType::F32, [n]).check_bytes(term.byte_len())?;
        let args = vec![
            Arg::In(Arc::clone(&term.0)),
            Arg::Out(Arc::clone(&out.0)),
            Arg::U64(u64_of(n)),
        ];
        record(batch, launch_over(self, t, ADD_TERM, n, args)?);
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
        record_norm(self, batch, params, Some(weight), [x, out], true)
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
        record_norm(self, batch, params, weight, [x, out], false)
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
        let t = Element::new(params.dtype)?;
        let rows = check_layer_norm::<Self>(params, weight, bias, x, out)?;
        let bias = bias.map_or(Arg::Null, |bias| Arg::In(Arc::clone(&bias.0)));
        let args = vec![
            Arg::In(Arc::clone(&x.0)),
            Arg::In(Arc::clone(&weight.0)),
            bias,
            Arg::Out(Arc::clone(&out.0)),
            Arg::U64(u64_of(rows)),
            Arg::U64(u64_of(params.width)),
            Arg::F32(params.eps),
        ];
        let launch = if self.candidate == Candidate::Reductions {
            launch_warps(self, t, family!("warp_layer"), rows, args)?
        } else {
            launch_over(self, t, LAYER_NORM, rows, args)?
        };
        record(batch, launch);
        Ok(())
    }
}

/// `op` as the kernels take it: its code, its setting, its limits rounded to `t`, and which limits there are.
pub fn unary_args(t: Element, op: Unary) -> (u32, f32, f32, f32, u32) {
    match op {
        Unary::Copy => (0, 0.0, 0.0, 0.0, 0),
        Unary::Silu => (1, 0.0, 0.0, 0.0, 0),
        Unary::Sigmoid => (2, 0.0, 0.0, 0.0, 0),
        Unary::Relu => (3, 0.0, 0.0, 0.0, 0),
        Unary::Square => (4, 0.0, 0.0, 0.0, 0),
        Unary::Tanh => (5, 0.0, 0.0, 0.0, 0),
        Unary::Scale(by) => (6, by, 0.0, 0.0, 0),
        Unary::Offset(by) => (7, by, 0.0, 0.0, 0),
        Unary::Clamp { low, high } => (
            8,
            0.0,
            low.map_or(0.0, |v| t.round(v)),
            high.map_or(0.0, |v| t.round(v)),
            u32::from(low.is_some()) | (u32::from(high.is_some()) << 1),
        ),
    }
}

/// Fails unless the buffers all have one size.
fn same_size(t: Element, buffers: &[&Buffer]) -> Result<usize> {
    let len = buffers[0].byte_len();
    if let Some(other) = buffers.iter().find(|b| b.byte_len() != len) {
        return Err(Error::mismatch(OperandError::Size {
            actual: other.byte_len(),
            expected: len,
        }));
    }
    TensorDesc::count_rows(t.dtype(), 1, len).or_else(|_| {
        if len == 0 {
            Ok(0)
        } else {
            Err(Error::mismatch(OperandError::Length {
                len,
                dtype: t.dtype(),
            }))
        }
    })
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
        let t = Element::new(dtype)?;
        let n = same_size(t, &[x, out])?;
        let (code, by, low, high, limits) = unary_args(t, op);
        let launch = launch_over(
            self,
            t,
            UNARY,
            n,
            vec![
                Arg::U32(code),
                Arg::F32(by),
                Arg::F32(low),
                Arg::F32(high),
                Arg::U32(limits),
                Arg::In(Arc::clone(&x.0)),
                Arg::Out(Arc::clone(&out.0)),
                Arg::U64(u64_of(n)),
            ],
        )?;
        record(batch, launch);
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
        let t = Element::new(dtype)?;
        let n = same_size(t, &[a, b, out])?;
        let code = match op {
            Binary::Add => 0,
            Binary::Multiply => 1,
        };
        let launch = launch_over(
            self,
            t,
            BINARY,
            n,
            vec![
                Arg::U32(code),
                Arg::In(Arc::clone(&a.0)),
                Arg::In(Arc::clone(&b.0)),
                Arg::Out(Arc::clone(&out.0)),
                Arg::U64(u64_of(n)),
            ],
        )?;
        record(batch, launch);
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
        let t = Element::new(dtype)?;
        let rows = t.rows(x, width)?;
        TensorDesc::new(dtype, [rows]).check_bytes(scales.byte_len())?;
        same_size(t, &[x, out])?;
        let launch = launch_over(
            self,
            t,
            SCALE_ROWS,
            rows * width,
            vec![
                Arg::In(Arc::clone(&scales.0)),
                Arg::In(Arc::clone(&x.0)),
                Arg::Out(Arc::clone(&out.0)),
                Arg::U64(u64_of(rows)),
                Arg::U64(u64_of(width)),
            ],
        )?;
        record(batch, launch);
        Ok(())
    }
}

/// Kernel `name`.
pub fn kernel(backend: &Backend, name: &'static str) -> Result<Function> {
    backend.kernels.function(&backend.device, name)
}

/// Records `T(x · matrixᵀ)` for every row of `x` into a new buffer of `rows × matrix.rows()`.
pub fn project(
    backend: &Backend,
    batch: &mut Batch,
    t: Element,
    arithmetic: WeightArithmetic,
    matrix: &Matrix,
    x: &Buffer,
    rows: usize,
) -> Result<Buffer> {
    let out = rheon_core::Backend::alloc_unset(
        backend,
        &TensorDesc::new(t.dtype(), [rows, matrix.rows()]),
    )?;
    let args = [Arg::In(Arc::clone(&x.0)), Arg::Out(Arc::clone(&out.0))];
    batch.atomically(|batch| {
        let launch = product_launch(
            backend, batch, t, arithmetic, false, matrix, None, args, rows,
        )?;
        record(batch, launch);
        Ok(())
    })?;
    Ok(out)
}

/// Encodes the products of `x`'s groups, `[rows, groups, inputs]`, with `matrices`, one a group, into `out`, `[rows, groups,
/// outputs]`, `T(x · matrixᵀ)` or, if `transposed`, `T(x · matrix)`: a launch a group, on its slice of each row. Products of
/// several rows whose kernels take rows only one after another (every transposed one, and forward ones of some formats) are
/// multiplied [`apart`].
pub fn grouped(
    backend: &Backend,
    batch: &mut Batch,
    (dtype, arithmetic): (DType, WeightArithmetic),
    transposed: bool,
    matrices: &[Matrix],
    x: &Buffer,
    out: &mut Buffer,
) -> Result<()> {
    let t = Element::new(dtype)?;
    let Some(first) = matrices.first() else {
        return Err(Error::mismatch(OperandError::EmptyGroup));
    };
    let shape = [first.rows(), first.cols()];
    if let Some(other) = matrices.iter().find(|m| [m.rows(), m.cols()] != shape) {
        return Err(Error::mismatch(OperandError::Group {
            actual: [other.rows(), other.cols()],
            expected: shape,
        }));
    }
    let ends @ [inputs, outputs] = if transposed {
        shape
    } else {
        [shape[1], shape[0]]
    };
    let groups = matrices.len();
    let stride = |width| {
        groups
            .checked_mul(width)
            .ok_or_else(|| Error::mismatch(OperandError::Width { groups, width }))
    };
    let strides = [stride(inputs)?, stride(outputs)?];
    let rows = t.rows(x, strides[0])?;
    TensorDesc::new(dtype, [rows, strides[1]]).check_bytes(out.byte_len())?;
    let operation = if transposed {
        Operation::Transposed
    } else {
        Operation::Turns
    };
    let usage = Usage::new(operation, dtype, arithmetic);

    if backend.candidate == Candidate::Projections
        && let Some(launch) = projections::dense(
            backend,
            t,
            matrices,
            [x, out],
            [rows, inputs, outputs],
            transposed,
        )?
    {
        record(batch, launch);
        return Ok(());
    }

    #[cfg(feature = "quant-mlx")]
    if backend.candidate == Candidate::Projections
        && !transposed
        && matrices
            .iter()
            .any(|m| affine::tiled(backend, t, arithmetic, m))
    {
        return batch.atomically(|batch| {
            // Let each mixed group choose its own arithmetic and decoding,
            // exactly as in a standalone product, even for a single row.
            if !matrices
                .iter()
                .all(|m| affine::tiled(backend, t, arithmetic, m))
            {
                let stored = Groups {
                    stored: matrices,
                    read: None,
                };
                let operands = ((t, arithmetic), false, stored);
                return apart(backend, batch, operands, [x, out], (rows, ends));
            }
            let args = [Arg::In(Arc::clone(&x.0)), Arg::Out(Arc::clone(&out.0))];
            let launch = affine::projections(backend, batch, matrices, args, None, rows)?;
            record(batch, launch);
            Ok(())
        });
    }

    // Decodes the products read, with them or not at all.
    batch.atomically(|batch| {
        // Each matrix as its product reads it, those decoded decoded together.
        let read = matrix::read_all(backend, batch, matrices.iter().map(|m| (m, usage)))?;
        let read = Groups {
            stored: matrices,
            read: read.as_deref(),
        };
        let in_place = !transposed && (0..groups).all(|g| takes_strides(read.at(g).values()));
        if rows > 1 && !in_place {
            let operands = ((t, arithmetic), transposed, read);
            return apart(backend, batch, operands, [x, out], (rows, ends));
        }

        let size = dtype.size_bytes();
        for group in 0..groups {
            let matrix = read.at(group);
            let args = [
                Arg::At(Arc::clone(&x.0), group * inputs * size),
                Arg::OutAt(Arc::clone(&out.0), group * outputs * size),
            ];
            let launch = launch_of(
                backend,
                batch,
                (t, arithmetic),
                (transposed, None),
                matrix,
                args,
                (rows, strides),
            )?;
            record(batch, launch);
        }
        Ok(())
    })
}

/// The groups' matrices as their products read them: as stored, unless some are decoded.
#[derive(Clone, Copy)]
struct Groups<'a, 'm> {
    stored: &'a [Matrix],
    read: Option<&'a [Read<'m, Matrix>]>,
}

impl Groups<'_, '_> {
    /// Group `group`'s matrix.
    fn at(&self, group: usize) -> &Matrix {
        self.read.map_or(&self.stored[group], |read| &*read[group])
    }
}

/// Records grouped products of `rows` rows apart: each group's rows swapped to follow each other, multiplied in a launch a group, and
/// swapped back into `out`. The matrices are read as their products read them.
fn apart(
    backend: &Backend,
    batch: &mut Batch,
    ((t, arithmetic), transposed, matrices): ((Element, WeightArithmetic), bool, Groups<'_, '_>),
    [x, out]: [&Buffer; 2],
    (rows, [inputs, outputs]): (usize, [usize; 2]),
) -> Result<()> {
    let (groups, size) = (matrices.stored.len(), t.dtype().size_bytes());
    let by_group = permuted(backend, batch, t, x, [rows, groups, inputs])?;
    // For raw forward groups the projection candidate can consume palettes
    // directly. Other products already have their resolved representation.
    let product =
        if backend.candidate == Candidate::Projections && !transposed && matrices.read.is_none() {
            product_launch
        } else {
            read_launch
        };
    let products = rheon_core::Backend::alloc_unset(
        backend,
        &TensorDesc::new(t.dtype(), [groups * rows, outputs]),
    )?;
    for group in 0..groups {
        let matrix = matrices.at(group);
        let args = [
            Arg::At(Arc::clone(&by_group.0), group * rows * inputs * size),
            Arg::OutAt(Arc::clone(&products.0), group * rows * outputs * size),
        ];
        let launch = product(
            backend, batch, t, arithmetic, transposed, matrix, None, args, rows,
        )?;
        record(batch, launch);
    }
    permute(backend, batch, t, &products, [groups, rows, outputs], out)
}

/// Records `x`, as `[a, b, width]`, into `out` as `[b, a, width]`.
fn permute(
    backend: &Backend,
    batch: &mut Batch,
    t: Element,
    x: &Buffer,
    [a, b, width]: [usize; 3],
    out: &Buffer,
) -> Result<()> {
    let mut args = vec![Arg::In(Arc::clone(&x.0)), Arg::Out(Arc::clone(&out.0))];
    args.extend([a, b, width].map(|n| Arg::U64(u64_of(n))));
    record(
        batch,
        launch_over(backend, t, PERMUTE, a * b * width, args)?,
    );
    Ok(())
}

/// Records `x`, as `[a, b, width]`, into a new buffer as `[b, a, width]`.
pub fn permuted(
    backend: &Backend,
    batch: &mut Batch,
    t: Element,
    x: &Buffer,
    [a, b, width]: [usize; 3],
) -> Result<Buffer> {
    let out =
        rheon_core::Backend::alloc_unset(backend, &TensorDesc::new(t.dtype(), [b, a, width]))?;
    permute(backend, batch, t, x, [a, b, width], &out)?;
    Ok(out)
}

/// A launch of `family` for `t` with a thread for each of `n` values.
pub fn launch_over(
    backend: &Backend,
    t: Element,
    family: Family,
    n: usize,
    args: Vec<Arg>,
) -> Result<Launch> {
    Launch::over(
        &backend.device,
        kernel(backend, t.kernel(family))?,
        u64_of(n),
        args,
    )
}

/// One block of exactly one warp per independent reduction.
pub fn launch_warps(
    backend: &Backend,
    t: Element,
    family: Family,
    n: usize,
    args: Vec<Arg>,
) -> Result<Launch> {
    Launch::blocks(
        &backend.device,
        kernel(backend, t.kernel(family))?,
        u64_of(n),
        32,
        args,
    )
}

/// A launch of `T(x · matrixᵀ + bias)`, or `T(x · matrix)` if `transposed` (without a bias), for `rows` rows of `x` into `out`,
/// which may be places in buffers, after a decode of the matrix that `batch` gets if the product reads it decoded, and a packing of
/// the input if it reads it packed: the caller records all or none. Their sizes are checked by the caller.
#[expect(clippy::too_many_arguments, reason = "the operands of a product")]
pub fn product_launch(
    backend: &Backend,
    batch: &mut Batch,
    t: Element,
    arithmetic: WeightArithmetic,
    transposed: bool,
    matrix: &Matrix,
    bias: Option<&Buffer>,
    args: [Arg; 2],
    rows: usize,
) -> Result<Launch> {
    #[cfg(feature = "quant-mlx")]
    if !transposed && affine::tiled(backend, t, arithmetic, matrix) {
        return affine::projections(backend, batch, slice::from_ref(matrix), args, bias, rows);
    }
    let operation = match (transposed, bias) {
        (true, _) => Operation::Transposed,
        (false, None) => Operation::Forward,
        (false, Some(_)) => Operation::Biased,
    };
    let usage = Usage::new(operation, t.dtype(), arithmetic);
    let matrix = matrix::read(backend, batch, usage, matrix)?;
    read_launch(
        backend, batch, t, arithmetic, transposed, &matrix, bias, args, rows,
    )
}

/// [`product_launch`] with a matrix that its kernel reads as it is: a packing of the input, if it reads one, `batch` gets.
#[expect(clippy::too_many_arguments, reason = "the operands of a product")]
pub fn read_launch(
    backend: &Backend,
    batch: &mut Batch,
    t: Element,
    arithmetic: WeightArithmetic,
    transposed: bool,
    matrix: &Matrix,
    bias: Option<&Buffer>,
    args: [Arg; 2],
    rows: usize,
) -> Result<Launch> {
    let ends = if transposed {
        [matrix.rows(), matrix.cols()]
    } else {
        [matrix.cols(), matrix.rows()]
    };
    launch_of(
        backend,
        batch,
        (t, arithmetic),
        (transposed, bias),
        matrix,
        args,
        (rows, ends),
    )
}

/// [`read_launch`] of rows `strides` values apart in the input and in the output: a dense or block product's forward rows may be
/// any, others' follow each other.
fn launch_of(
    backend: &Backend,
    batch: &mut Batch,
    (t, arithmetic): (Element, WeightArithmetic),
    (transposed, bias): (bool, Option<&Buffer>),
    matrix: &Matrix,
    [x, out]: [Arg; 2],
    (rows, strides): (usize, [usize; 2]),
) -> Result<Launch> {
    let (from, to) = if transposed {
        (matrix.rows(), matrix.cols())
    } else {
        (matrix.cols(), matrix.rows())
    };
    let apart = rows > 1 && strides != [from, to];
    let shape = [rows, from, to].map(|n| Arg::U64(u64_of(n)));
    match matrix.values() {
        Values::Dense { weight, kind } => {
            let (family, any_rows) = match (transposed, bias) {
                (true, _) => (MATMUL_TRANSPOSED, false),
                (false, None) => (MATMUL, true),
                (false, Some(_)) => (MATMUL_BIASED, false),
            };
            if apart && !any_rows {
                return Err(rows_apart());
            }
            if backend.candidate == Candidate::Rows && !transposed && rows > 1 {
                let family = Family::new("dense_rows_f32", "dense_rows_bf16");
                let mut args = vec![
                    x,
                    weight.arg(),
                    kind.arg(),
                    bias.map_or(Arg::Null, Arg::input),
                    out,
                ];
                args.extend(shape);
                args.extend(strides.map(|n| Arg::U64(u64_of(n))));
                return launch_over(backend, t, family, rows.div_ceil(4) * to, args);
            }
            let mut args = vec![x, weight.arg(), kind.arg()];
            args.extend(bias.map(|bias| Arg::In(Arc::clone(&bias.0))));
            args.push(out);
            args.extend(shape);
            if any_rows {
                args.extend(strides.map(|n| Arg::U64(u64_of(n))));
            }
            let _ = (arithmetic, &batch);
            launch_over(backend, t, family, rows * to, args)
        }
        Values::Escaped(_) => Err(stored_escaped()),
        #[cfg(feature = "quant-mlx")]
        Values::Affine(packed) => {
            if apart {
                return Err(rows_apart());
            }
            let name = packed.product(t, arithmetic, transposed)?;
            let mut args = vec![x];
            args.extend(packed.args()?);
            if !transposed {
                args.push(bias.map_or(Arg::Null, |bias| Arg::In(Arc::clone(&bias.0))));
            }
            args.push(out);
            args.extend(shape);
            args.extend(packed.layout());
            Launch::over(
                &backend.device,
                kernel(backend, name)?,
                u64_of(rows * to),
                args,
            )
        }
        #[cfg(feature = "quant-fp")]
        Values::Blocks(blocks) => match (transposed, bias) {
            (true, _) => Err(crate::fp::refused(Operation::Transposed)),
            (false, Some(_)) => Err(crate::fp::refused(Operation::Biased)),
            (false, None) => blocks.product(
                backend,
                batch,
                (t, arithmetic),
                [to, from],
                [x, out],
                (rows, strides),
            ),
        },
    }
}

/// Whether forward products of `values` take rows any number of values apart.
const fn takes_strides(values: &Values) -> bool {
    match values {
        Values::Dense { .. } => true,
        Values::Escaped(_) => false,
        #[cfg(feature = "quant-mlx")]
        Values::Affine(_) => false,
        #[cfg(feature = "quant-fp")]
        Values::Blocks(_) => true,
    }
}

/// Rows that don't follow each other, in a product whose kernel takes only those that do.
fn rows_apart() -> Error {
    Error::capability(OperandError::Disjoint)
}

/// Records the RMS norm of each row of `x` into `out`: `T(weight · T(x · r))`, or with one rounding unless `twice`.
pub fn record_norm(
    backend: &Backend,
    batch: &mut Batch,
    params: &NormParams,
    weight: Option<&Buffer>,
    [x, out]: [&Buffer; 2],
    twice: bool,
) -> Result<()> {
    let t = Element::new(params.dtype)?;
    let rows = t.rows(x, params.width)?;
    params.rows(rows).check_bytes(out.byte_len())?;
    let (weight, groups) = match weight {
        Some(weight) => {
            let groups = TensorDesc::count_rows(DType::F32, params.width, weight.byte_len())?;
            if (twice && groups != 1) || !rows.is_multiple_of(groups) {
                return Err(Error::mismatch(OperandError::Groups {
                    rows,
                    groups,
                    twice,
                }));
            }
            (Arg::In(Arc::clone(&weight.0)), groups)
        }
        None => (Arg::Null, 1),
    };

    let args = vec![
        Arg::In(Arc::clone(&x.0)),
        weight,
        Arg::Out(Arc::clone(&out.0)),
        Arg::U64(u64_of(params.width)),
        Arg::F32(params.eps),
        Arg::U32(u32::from(twice)),
        Arg::U64(u64_of(groups)),
    ];
    let launch = if backend.candidate == Candidate::Reductions {
        launch_warps(backend, t, family!("warp_rms"), rows, args)?
    } else {
        let function = kernel(backend, t.kernel(RMS_NORM))?;
        Launch::rows(&backend.device, function, u64_of(rows), args)?
    };
    record(batch, launch);
    Ok(())
}

/// Record the warp norm's forward inverse for each row.
pub fn warp_norm_inverses(
    backend: &Backend,
    batch: &mut Batch,
    params: &NormParams,
    x: &Buffer,
) -> Result<Buffer> {
    let t = Element::new(params.dtype)?;
    let rows = t.rows(x, params.width)?;
    let inverses = backend.alloc_unset(&TensorDesc::new(DType::F32, [rows]))?;
    let args = vec![
        Arg::input(x),
        Arg::output(&inverses),
        Arg::U64(u64_of(params.width)),
        Arg::F32(params.eps),
    ];
    let launch = launch_warps(backend, t, family!("warp_rms_inverse"), rows, args)?;
    record(batch, launch);
    Ok(inverses)
}

/// An escaped matrix where one is read as stored: products decode it first.
pub fn stored_escaped() -> Error {
    Error::mismatch(OperandError::Escaped)
}

/// An unquantized matrix: an escaped one decoded on the host.
pub fn dense(backend: &Backend, tensors: &rheon_core::DenseTensors<'_>) -> Result<Matrix> {
    let values = tensors.plain_bytes()?;
    let view = rheon_core::TensorView::new(
        TensorDesc::new(tensors.layout().dtype(), tensors.shape()),
        &values,
    )?;
    Matrix::dense(backend, &view, tensors.shape())
}
