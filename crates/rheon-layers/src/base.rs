//! Matrices, embeddings and norms.
//!
//! `T` is the activation type (`bf16` or `f32`). Every family says where it rounds to `T`; everything else is
//! computed in `f32`.

mod back;
mod choose;
mod files;
pub mod load;
mod reads;
mod stacked;
mod stats;
mod term;
mod term_back;

pub use back::{
    AdamParams, AdamStep, AddGradient, Contribution, ElementwiseBack, ExactLinearBack, GradOrder,
    LinearBack, LinearGrad, RmsNormBack, RmsNormOnceBack, Running, Shares, copy_gradient,
};
pub use choose::{
    ChoiceError, Choices, ChooseTokens, Choosing, ChoosingOn, OnDevice, OnHost, Outcome,
    kernel_chooses, kernel_counts, kernel_settings,
};
pub use files::{
    Adapted, Fill, Gather, SavesTerms, SlotVisit, TermFile, TermFileError, TermRecords, Version,
    Written, adapted_of, decode, encode, name_adapted, within,
};
pub use load::Loader;
pub use reads::{
    Checked, CheckedCell, Operand, Operation, Read, ReadError, Reading, Reads, Usage, checked,
    read, read_all, reading,
};
pub use stacked::{GroupError, Keep, Member, Stacked, StacksTerms, encode_group};
pub use stats::{TokenStats, TokenStatsBack};
pub use term::{
    AddAt, AddTerm, ExactTerm, GroupTerm, LowRank, LowRankProduct, LowRankRecord, LowRankStacked,
    NoTerm, Term, TermError, TermSlot, TermUse, borrow_slot, check_slot, product_with, rounded,
    slot_use,
};
pub use term_back::{
    ExactTermBack, LowRankBack, LowRankGradient, LowRankGrads, LowRankOuts, ProductGrads,
    TermAsked, TermBack, TermBackError, TermGrads, TermRows, TrainedSlot, check_base,
    product_again_with, product_back_with, record_slot, trained_slot, trains,
};

use rheon_core::{
    Backend, Batch as _, BlockEncoding, CacheRows, DType, DeviceBuffer as _, Error, QuantFormat,
    Result, SequenceState, TensorDesc, WeightArithmetic,
    ir::{Block, Bound, Stage},
    lower::{Lower, LowerCx},
};

/// Optional product operations and buffer requirements.
#[derive(Debug, thiserror::Error)]
pub enum ProductError {
    /// The backend cannot add to the accumulator.
    #[error("adding to a product's sums before its rounding")]
    Accumulation,
    /// The product cannot return wide outputs.
    #[error("products with f32 outputs")]
    WideOutputs,
    /// The biased product cannot apply this term.
    #[error("a term on a biased product added inside its rounding, or that reads its base output")]
    BiasedTerm,
    /// A token exceeds the vocabulary.
    #[error("token {token} of {limit}")]
    Token {
        /// Token identifier.
        token: u32,
        /// Upper bound.
        limit: usize,
    },
    /// Retained or output slots do not fit.
    #[error(
        "slot {slot}, {kept} retained and {next} output bytes for {rows} rows of {bytes} bytes"
    )]
    Slots {
        /// Slot index.
        slot: usize,
        /// Bytes retained in the slot.
        kept: usize,
        /// Bytes needed for the output.
        next: usize,
        /// Byte count.
        bytes: usize,
        /// Number of rows.
        rows: usize,
    },
    /// Operand and output lengths differ.
    #[error("{actual} and {expected} bytes")]
    Bytes {
        /// Observed value.
        actual: usize,
        /// Required value.
        expected: usize,
    },
    /// Packed values or scales have the wrong length.
    #[error("{count} values packed in {packed:?} bytes, not {values} and {scales}")]
    Packed {
        /// Number of entries.
        count: usize,
        /// Expected value and scale bytes.
        packed: (usize, usize),
        /// Number of values.
        values: usize,
        /// Scale storage in bytes.
        scales: usize,
    },
    /// The block width is zero.
    #[error("blocks of no values")]
    ZeroBlock,
}

/// Products with matrices in format `Q`. Each call says which weights it uses; one the backend can't compute fails.
pub trait Linear<Q: QuantFormat>: Backend {
    /// A matrix in this backend's layout. One type covers every matrix of a checkpoint in this format, including
    /// those it leaves unquantized.
    type Matrix: Send + Sync + 'static;

    /// Copies a host matrix of `[outputs, inputs]` to the device.
    fn matrix(&self, tensors: &Q::Tensors<'_>) -> Result<Self::Matrix>;

    /// The shape of `matrix`, `[outputs, inputs]`.
    fn shape(&self, matrix: &Self::Matrix) -> [usize; 2];

    /// Encodes `out = T(x · matrixᵀ)`: each row of inputs to a row of outputs, accumulated in `f32`.
    fn matmul(
        &self,
        batch: &mut Self::Batch,
        dtype: DType,
        arithmetic: WeightArithmetic,
        matrix: &Self::Matrix,
        x: &Self::Buffer,
        out: &mut Self::Buffer,
    ) -> Result<()>;

    /// Encodes `out = T(x · matrixᵀ)` as [`matmul`](Self::matmul) does, each output's terms added in the order of a product with the
    /// matrix stored by inputs, `[inputs, outputs]`, where the backend has such an order. By default `matmul`.
    fn matmul_by_inputs(
        &self,
        batch: &mut Self::Batch,
        dtype: DType,
        arithmetic: WeightArithmetic,
        matrix: &Self::Matrix,
        x: &Self::Buffer,
        out: &mut Self::Buffer,
    ) -> Result<()> {
        self.matmul(batch, dtype, arithmetic, matrix, x, out)
    }

    /// Encodes `out = T(x · matrix)`: each row of outputs to a row of inputs, accumulated in `f32`.
    fn matmul_transposed(
        &self,
        batch: &mut Self::Batch,
        dtype: DType,
        arithmetic: WeightArithmetic,
        matrix: &Self::Matrix,
        x: &Self::Buffer,
        out: &mut Self::Buffer,
    ) -> Result<()>;

    /// Encodes `out = T(x · matrixᵀ + addend)`, where `operands` are `x` and `addend`, `f32`, a value for each output: each output's
    /// sum and its addend rounded once, as a term added inside its product's rounding is ([`AddAt::Inside`]). An addend's zero is
    /// added as `−0.0`, which leaves the sum as it is, both zeros included. By default refused: a backend whose kernels add there
    /// says so.
    fn matmul_plus(
        &self,
        batch: &mut Self::Batch,
        dtype: DType,
        arithmetic: WeightArithmetic,
        matrix: &Self::Matrix,
        operands: [&Self::Buffer; 2],
        out: &mut Self::Buffer,
    ) -> Result<()> {
        let _ = (batch, dtype, arithmetic, matrix, operands, out);
        Err(Error::capability(ProductError::Accumulation))
    }

    /// Encodes `out = x · matrixᵀ` for rows `x` of type `dtype`, `out` `f32`, its sums accumulated in `f32` and not rounded. By default
    /// refused: a backend whose kernels write `f32` sums says so.
    fn matmul_wide(
        &self,
        batch: &mut Self::Batch,
        dtype: DType,
        arithmetic: WeightArithmetic,
        matrix: &Self::Matrix,
        x: &Self::Buffer,
        out: &mut Self::Buffer,
    ) -> Result<()> {
        let _ = (batch, dtype, arithmetic, matrix, x, out);
        Err(Error::capability(ProductError::WideOutputs))
    }
}

/// Products that a bias is added to.
pub trait BiasedLinear<Q: QuantFormat>: Linear<Q> {
    /// Encodes `out = T(x · matrixᵀ + bias)`, rounded once. `bias` is `f32`, one value per output.
    #[expect(clippy::too_many_arguments, reason = "the operands of a product")]
    fn matmul_biased(
        &self,
        batch: &mut Self::Batch,
        dtype: DType,
        arithmetic: WeightArithmetic,
        matrix: &Self::Matrix,
        bias: &Self::Buffer,
        x: &Self::Buffer,
        out: &mut Self::Buffer,
    ) -> Result<()>;
}

/// Products of groups that take turns: group `g` of each row of `x`, `[rows, groups, inputs]`, times `matrices[g]` (`[outputs,
/// inputs]` each) into group `g` of the row's output, `[rows, groups, outputs]`, accumulated in `f32`. Each group's rows have the
/// bytes [`Linear::matmul`] gives them alone.
pub trait GroupedLinear<Q: QuantFormat>: Linear<Q> {
    /// Encodes the products of `x`'s groups with `matrices`, one a group, into `out`.
    fn matmul_grouped(
        &self,
        batch: &mut Self::Batch,
        dtype: DType,
        arithmetic: WeightArithmetic,
        matrices: &[Self::Matrix],
        x: &Self::Buffer,
        out: &mut Self::Buffer,
    ) -> Result<()>;
}

/// Grouped products by the transposed matrices: a capability of its own, so that a backend without it still runs grouped products.
///
/// ```compile_fail,E0277
/// use rheon_core::Dense;
/// use rheon_layers::base::{GroupedLinear, GroupedLinearTransposed};
///
/// fn transposed<B: GroupedLinearTransposed<Dense>>(_: &B) {}
/// // The grouped product isn't its transposed form.
/// fn grouped<B: GroupedLinear<Dense>>(backend: &B) {
///     transposed(backend);
/// }
/// ```
#[diagnostic::on_unimplemented(
    message = "`{Self}` has no transposed grouped products of `{Q}`",
    label = "a transposed grouped product needs `GroupedLinearTransposed<{Q}>`"
)]
pub trait GroupedLinearTransposed<Q: QuantFormat>: GroupedLinear<Q> {
    /// Encodes `T(x · matrices[g])` for each group `g`: `x` is `[rows, groups, outputs]` and `out` `[rows, groups, inputs]`. Each
    /// group's rows have the bytes [`Linear::matmul_transposed`] gives them alone.
    fn matmul_grouped_transposed(
        &self,
        batch: &mut Self::Batch,
        dtype: DType,
        arithmetic: WeightArithmetic,
        matrices: &[Self::Matrix],
        x: &Self::Buffer,
        out: &mut Self::Buffer,
    ) -> Result<()>;
}

/// Grouped products whose rows don't depend on the other rows of the call, as exact mode requires: transposed ones too, where the
/// backend has them ([`GroupedLinearTransposed`]).
pub trait ExactGroupedLinear<Q: QuantFormat>: GroupedLinear<Q> {}

/// A matrix, and what is added to its products, if anything.
#[derive(Debug)]
pub struct Product<M, B: Backend> {
    /// The matrix, `[outputs, inputs]`.
    pub matrix: M,
    /// One `f32` per output.
    pub bias: Option<B::Buffer>,
}

impl<M, B: Backend> Product<M, B> {
    /// A bias is added before rounding. Only terms added afterward without reading the base can follow it.
    fn refuses_term<T: Term<B>>(&self, at: AddAt) -> bool {
        self.bias.is_some() && (T::READS_BASE || at != AddAt::Rounded)
    }

    /// Encodes `out = T(x · matrixᵀ + bias)`.
    pub fn encode<Q: QuantFormat>(
        &self,
        backend: &B,
        batch: &mut B::Batch,
        dtype: DType,
        arithmetic: WeightArithmetic,
        x: &B::Buffer,
        out: &mut B::Buffer,
    ) -> Result<()>
    where
        B: BiasedLinear<Q, Matrix = M>,
    {
        match &self.bias {
            None => backend.matmul(batch, dtype, arithmetic, &self.matrix, x, out),
            Some(bias) => {
                backend.matmul_biased(batch, dtype, arithmetic, &self.matrix, bias, x, out)
            }
        }
    }

    /// Encodes the product with `term`, if it has one, as [`Term::product`] does, with its bias added before a term added after the
    /// base's rounding; without one, [`encode`](Self::encode). `usage` gives the product's arithmetic and widths. Either all of it
    /// is encoded, or, if it fails, none. A biased product doesn't yet take a term added inside its rounding, or one that reads the
    /// base output.
    pub fn encode_with<Q: QuantFormat, T: Term<B>>(
        &self,
        backend: &B,
        batch: &mut B::Batch,
        usage: TermUse,
        term: Option<&T::Record>,
        x: &B::Buffer,
        out: &mut B::Buffer,
    ) -> Result<()>
    where
        B: BiasedLinear<Q, Matrix = M>,
    {
        let Some(record) = term else {
            return self.encode::<Q>(backend, batch, usage.dtype, usage.arithmetic, x, out);
        };
        usage.check::<B, Q>(backend, &self.matrix)?;
        batch.atomically(|batch| match &self.bias {
            None => T::product::<Q>(backend, batch, usage, &self.matrix, record, x, out),
            Some(_) if self.refuses_term::<T>(usage.at) => {
                Err(Error::capability(ProductError::BiasedTerm))
            }
            Some(_) => {
                self.encode::<Q>(backend, batch, usage.dtype, usage.arithmetic, x, out)?;
                T::add(backend, batch, usage, record, x, out)
            }
        })
    }
    /// Encodes the product with the term in `slot`, if any, as [`encode_with`](Self::encode_with) does, at the matrix's widths.
    pub fn encode_slot<Q: QuantFormat, T: Term<B>>(
        &self,
        backend: &B,
        batch: &mut B::Batch,
        arithmetic: (DType, WeightArithmetic),
        slot: TermSlot<&T::Record>,
        x: &B::Buffer,
        out: &mut B::Buffer,
    ) -> Result<()>
    where
        B: BiasedLinear<Q, Matrix = M>,
    {
        let Some((record, _)) = slot else {
            let (dtype, arithmetic) = arithmetic;
            return self.encode::<Q>(backend, batch, dtype, arithmetic, x, out);
        };
        let usage = slot_use::<B, Q, _>(backend, arithmetic, &self.matrix, &slot);
        self.encode_with::<Q, T>(backend, batch, usage, Some(record), x, out)
    }

    /// Fails unless the term in `slot`, if any, fits the matrix.
    pub fn check_slot<Q: QuantFormat, T: Term<B>>(
        &self,
        backend: &B,
        slot: &TermSlot<T::Record>,
    ) -> Result<()>
    where
        B: Linear<Q, Matrix = M>,
    {
        check_slot::<B, Q, T>(backend, &self.matrix, slot)
    }
}

/// Products whose rows don't depend on the other rows of the call, as exact mode requires: each of [`Linear`]'s, and, where the
/// backend has them, those with a bias ([`BiasedLinear`]). An embedding's rows are looked up by row ([`Embedding::embed`]).
pub trait ExactLinear<Q: QuantFormat>: Linear<Q> {}

/// Token embeddings: rows of a matrix.
pub trait Embedding<Q: QuantFormat>: Linear<Q> {
    /// Encodes row `tokens[i]` of `matrix`, rounded to `T`, as row `i` of `out`. `tokens` are `u32`.
    fn embed(
        &self,
        batch: &mut Self::Batch,
        dtype: DType,
        matrix: &Self::Matrix,
        tokens: &Self::Buffer,
        out: &mut Self::Buffer,
    ) -> Result<()>;

    /// The same, for tokens that the device wrote: checked on the device, before the weights are read. A token out of range fails
    /// the batch. By default, as [`embed`](Self::embed).
    fn embed_written(
        &self,
        batch: &mut Self::Batch,
        dtype: DType,
        matrix: &Self::Matrix,
        tokens: &Self::Buffer,
        out: &mut Self::Buffer,
    ) -> Result<()> {
        self.embed(batch, dtype, matrix, tokens, out)
    }
}

/// Fails unless each of `tokens`, `u32`s, is below `limit`: rows of a matrix of `limit` rows.
pub fn check_tokens(tokens: &[u8], limit: usize) -> Result<()> {
    for token in tokens.as_chunks().0 {
        let token = u32::from_le_bytes(*token);
        if usize::try_from(token).is_ok_and(|token| token < limit) {
            continue;
        }
        return Err(Error::mismatch(ProductError::Token { token, limit }));
    }
    Ok(())
}

/// Copies of rows.
pub trait CopyRows: Backend {
    /// Encodes the rows of `from`, each `width` bytes wide, one after another into `out`, which they fill, bit for bit.
    fn copy_rows(
        &self,
        batch: &mut Self::Batch,
        width: usize,
        from: &[CacheRows<'_, Self>],
        out: &mut Self::Buffer,
    ) -> Result<()>;

    /// Copies named rows of one buffer in the order given, including repetitions.
    fn copy_indexed(
        &self,
        batch: &mut Self::Batch,
        width: usize,
        source: &Self::Buffer,
        indices: &[usize],
        out: &mut Self::Buffer,
    ) -> Result<()> {
        let from: Vec<_> = indices
            .iter()
            .map(|&start| CacheRows {
                buffer: source,
                start,
                rows: 1,
            })
            .collect();
        self.copy_rows(batch, width, &from, out)
    }

    /// Whether it copies rows `width` bytes wide. By default, any.
    fn copies(&self, width: usize) -> bool {
        let _ = width;
        true
    }
}

/// Each row's best token.
pub trait BestTokens: Backend {
    /// Encodes the [`best_token`](rheon_core::best_token) of each row of `width` scores of type `dtype` in `scores` into `out`, a
    /// little-endian `u32` a row, which it fills.
    fn best_tokens(
        &self,
        batch: &mut Self::Batch,
        dtype: DType,
        width: usize,
        scores: &Self::Buffer,
        out: &mut Self::Buffer,
    ) -> Result<()>;
}

/// Lowers [`Block::Best`] after a head of `width` scores of type `dtype`, for any architecture whose plans pick.
#[derive(Clone, Copy, Debug)]
pub struct Picker<'a, B> {
    /// Where the best tokens go.
    pub backend: &'a B,
    /// The scores' type.
    pub dtype: DType,
    /// Scores a row.
    pub width: usize,
}

impl<B: BestTokens, S: SequenceState> Lower<B, S> for Picker<'_, B> {
    fn owns(&self, block: &Block) -> bool {
        *block == Block::Best
    }

    fn lower(&self, stage: &Stage, cx: &mut LowerCx<'_, B, S>) -> Result<()> {
        let scores = cx.values.buffer(stage.inputs[0])?;
        let rows = TensorDesc::count_rows(self.dtype, self.width, scores.byte_len())?;
        let mut best = self
            .backend
            .alloc_unset(&TensorDesc::new(DType::U32, [rows]))?;
        (self.backend).best_tokens(cx.batch, self.dtype, self.width, scores, &mut best)?;
        cx.values.bind(stage.outputs[0], Bound::Buffer(best))
    }
}

/// Sums of activations.
pub trait Add: Backend {
    /// Encodes `out = T(a + b)`, elementwise.
    fn add(
        &self,
        batch: &mut Self::Batch,
        dtype: DType,
        a: &Self::Buffer,
        b: &Self::Buffer,
        out: &mut Self::Buffer,
    ) -> Result<()>;
}

/// Settings of a norm: an [`RmsNorm`], [`RmsNormOnce`] or [`LayerNorm`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NormParams {
    /// Activation type.
    pub dtype: DType,
    /// Width of a row.
    pub width: usize,
    /// Added to the mean square, or to a [`LayerNorm`]'s variance.
    pub eps: f32,
}

impl NormParams {
    /// Descriptor of `n` rows.
    pub fn rows(&self, n: usize) -> TensorDesc {
        TensorDesc::new(self.dtype, [n, self.width])
    }
}

/// Root-mean-square normalization.
pub trait RmsNorm: Backend {
    /// Encodes `T(weight · T(x / sqrt(mean(x²) + eps)))` for each row of `x`. `weight` is `f32`. A row's sum is in an order fixed by
    /// the width alone, so a row is the same whatever else is in the call.
    fn rms_norm(
        &self,
        batch: &mut Self::Batch,
        params: &NormParams,
        weight: &Self::Buffer,
        x: &Self::Buffer,
        out: &mut Self::Buffer,
    ) -> Result<()>;
}

/// Where a norm with a weight rounds to `T`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NormRounding {
    /// After normalizing and after weighing, `T(weight · T(normalized))`, as [`RmsNorm`].
    #[default]
    Twice,
    /// Once, `T(normalized · weight)`, as [`RmsNormOnce`].
    Once,
}

/// One sequence's part of a step, and a tensor of a fixed size that it keeps after its last row, such as a window of the rows before.
#[derive(Debug)]
pub struct KeptTensor<'a, B: Backend> {
    /// Place of its first row.
    pub start: usize,
    /// Its rows.
    pub rows: usize,
    /// The tensor before the step, in slot `slot` of the buffer.
    pub kept: &'a B::Buffer,
    /// Which slot of `kept` it is in. A step that wrote [one for every row](Self::every_row) leaves several.
    pub slot: usize,
    /// The tensor after the step: in slot `r`, after row `r`, if `every_row`; else in slot 0, after the last.
    pub next: &'a mut B::Buffer,
    /// Whether the step writes it after every row, so that any first part of the rows can be kept.
    pub every_row: bool,
}

impl<B: Backend> KeptTensor<'_, B> {
    /// Slots that the step writes.
    pub const fn slots(&self) -> usize {
        if self.every_row { self.rows } else { 1 }
    }

    /// Checks that `kept` holds slot `slot` and `next` all the step's slots of a tensor `bytes` long, which may be none.
    pub fn check(&self, bytes: usize) -> Result<()> {
        let held = self.kept.byte_len().checked_div(bytes);
        let wrote = self.slots().checked_mul(bytes);
        let kept = bytes == 0 || held.is_some_and(|held| self.slot < held);
        if !kept || wrote != Some(self.next.byte_len()) {
            return Err(Error::mismatch(ProductError::Slots {
                slot: self.slot,
                kept: self.kept.byte_len(),
                next: self.next.byte_len(),
                bytes,
                rows: self.rows,
            }));
        }
        Ok(())
    }
}

/// Root-mean-square normalization that rounds once, and may have no weight.
pub trait RmsNormOnce: Backend {
    /// Encodes `T(x / sqrt(mean(x²) + eps) · weight)` for each row of `x`. `weight` is `f32`: one row, or `k` rows, of which row `i`
    /// of `x` takes row `i % k`, as groups of a wider row each have their own; `x` has a multiple of `k` rows. A row's sum is in an
    /// order fixed by the width alone, so a row is the same whatever else is in the call.
    fn rms_norm_once(
        &self,
        batch: &mut Self::Batch,
        params: &NormParams,
        weight: Option<&Self::Buffer>,
        x: &Self::Buffer,
        out: &mut Self::Buffer,
    ) -> Result<()>;
}

/// Layer normalization, with a weight and perhaps a bias.
pub trait LayerNorm: Backend {
    /// Encodes `T(weight · ((x − mean) · inverse) + bias)` for each row of `x`, `inverse = (variance + eps)^-1/2`, rounded once: the
    /// row's mean and population variance (divided by the width) in `f32`. `weight` and `bias` are `f32`, a value per channel; without a
    /// bias nothing is added. A row's sums are in an order fixed by the width alone, so a row is the same whatever else is in the call.
    fn layer_norm(
        &self,
        batch: &mut Self::Batch,
        params: &NormParams,
        weight: &Self::Buffer,
        bias: Option<&Self::Buffer>,
        x: &Self::Buffer,
        out: &mut Self::Buffer,
    ) -> Result<()>;
}

/// Checks the sizes of a [`LayerNorm::layer_norm`] call, before anything is encoded: whole rows of `params` in `x`, as many in `out`, and
/// a weight, and a bias if there is one, of an `f32` per channel. Returns the number of rows.
pub fn check_layer_norm<B: Backend>(
    params: &NormParams,
    weight: &B::Buffer,
    bias: Option<&B::Buffer>,
    x: &B::Buffer,
    out: &B::Buffer,
) -> Result<usize> {
    let rows = TensorDesc::count_rows(params.dtype, params.width, x.byte_len())?;
    params.rows(rows).check_bytes(out.byte_len())?;
    let channels = TensorDesc::new(DType::F32, [params.width]);
    channels.check_bytes(weight.byte_len())?;
    bias.map_or(Ok(()), |bias| channels.check_bytes(bias.byte_len()))?;
    Ok(rows)
}

/// Softmax in `f32`, scaled by the largest value.
pub fn softmax(values: &mut [f32]) {
    let top = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    for v in &mut *values {
        *v = (*v - top).exp();
    }
    let total: f32 = values.iter().sum();
    for v in values {
        *v /= total;
    }
}

/// Rows rounded in blocks of small floats, each block with its scale, as a [`BlockEncoding`] says.
pub trait RoundBlocks: Backend {
    /// Encodes `out = T(v)` for each value of `x`, whole blocks of `encoding`, `v` the value as packing and unpacking it gives it,
    /// but in a block with an infinity ([`BlockEncoding::round`]).
    fn round_blocks(
        &self,
        batch: &mut Self::Batch,
        dtype: DType,
        encoding: &BlockEncoding,
        x: &Self::Buffer,
        out: &mut Self::Buffer,
    ) -> Result<()>;

    /// Encodes `x`, whole blocks of `encoding`, packed ([`BlockEncoding::pack`]): its values' codes into `values` and its scales'
    /// codes into `scales`, a byte per block.
    fn pack_blocks(
        &self,
        batch: &mut Self::Batch,
        dtype: DType,
        encoding: &BlockEncoding,
        x: &Self::Buffer,
        values: &mut Self::Buffer,
        scales: &mut Self::Buffer,
    ) -> Result<()>;
}

/// Checks the sizes of a [`RoundBlocks::round_blocks`] call, before anything is encoded: `x` and `out` values of `dtype` alike, whole
/// blocks of `encoding`. Returns the number of values.
pub fn check_round_blocks<B: Backend>(
    dtype: DType,
    encoding: &BlockEncoding,
    x: &B::Buffer,
    out: &B::Buffer,
) -> Result<usize> {
    let count = TensorDesc::count_rows(dtype, 1, x.byte_len())?;
    if out.byte_len() != x.byte_len() {
        return Err(Error::mismatch(ProductError::Bytes {
            actual: x.byte_len(),
            expected: out.byte_len(),
        }));
    }
    encoding.packed(count)?;
    Ok(count)
}

/// Checks the sizes of a [`RoundBlocks::pack_blocks`] call, before anything is encoded: `x` values of `dtype`, whole blocks of
/// `encoding`, and `values` and `scales` as long as their packing. Returns the number of values.
pub fn check_pack_blocks<B: Backend>(
    dtype: DType,
    encoding: &BlockEncoding,
    x: &B::Buffer,
    values: &B::Buffer,
    scales: &B::Buffer,
) -> Result<usize> {
    let count = TensorDesc::count_rows(dtype, 1, x.byte_len())?;
    let packed = encoding.packed(count)?;
    if packed != (values.byte_len(), scales.byte_len()) {
        return Err(Error::mismatch(ProductError::Packed {
            count,
            packed,
            values: values.byte_len(),
            scales: scales.byte_len(),
        }));
    }
    Ok(count)
}

/// The largest value of each block of a row.
pub trait RowBlockMax: Backend {
    /// Encodes `out`, `[rows, ceil(width / block)]` `f32`: of each row of `x`, `[rows, width]` `f32`, the largest of each block of
    /// `block` values, from the first, the last block's missing values counting as -∞, `+0` larger than `-0`; NaN if one of its
    /// values isn't a number.
    fn row_block_max(
        &self,
        batch: &mut Self::Batch,
        width: usize,
        block: usize,
        x: &Self::Buffer,
        out: &mut Self::Buffer,
    ) -> Result<()>;
}

/// Checks the sizes of a [`RowBlockMax::row_block_max`] call, before anything is encoded. Returns the number of rows.
pub fn check_row_block_max<B: Backend>(
    width: usize,
    block: usize,
    x: &B::Buffer,
    out: &B::Buffer,
) -> Result<usize> {
    if block == 0 {
        return Err(Error::mismatch(ProductError::ZeroBlock));
    }
    let rows = TensorDesc::count_rows(DType::F32, width, x.byte_len())?;
    TensorDesc::new(DType::F32, [rows, width.div_ceil(block)]).check_bytes(out.byte_len())?;
    Ok(rows)
}

/// A function of two values, computed in `f32` and rounded to `T`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Binary {
    /// Their sum.
    Add,
    /// Their product.
    Multiply,
}

/// Functions of each value of buffers. `T` is the type of activations.
pub trait Elementwise: Backend {
    /// Encodes `out = T(op(x))` for each value.
    fn unary(
        &self,
        batch: &mut Self::Batch,
        dtype: DType,
        op: Unary,
        x: &Self::Buffer,
        out: &mut Self::Buffer,
    ) -> Result<()>;

    /// Encodes `out = T(op(a, b))` for each value.
    fn binary(
        &self,
        batch: &mut Self::Batch,
        dtype: DType,
        op: Binary,
        a: &Self::Buffer,
        b: &Self::Buffer,
        out: &mut Self::Buffer,
    ) -> Result<()>;

    /// Encodes `out = T(x · scales[r])` for each value of row `r` of `x`, `width` wide; `scales` has a value of type `T` per row.
    fn scale_rows(
        &self,
        batch: &mut Self::Batch,
        dtype: DType,
        width: usize,
        scales: &Self::Buffer,
        x: &Self::Buffer,
        out: &mut Self::Buffer,
    ) -> Result<()>;
}

/// A function of each value, computed in `f32`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Unary {
    /// The value.
    Copy,
    /// `v · sigmoid(v)`.
    Silu,
    /// `1 / (1 + exp(-v))`.
    Sigmoid,
    /// `max(v, 0)`.
    Relu,
    /// `v · v`.
    Square,
    /// `tanh(v)`.
    Tanh,
    /// The value times a setting.
    Scale(f32),
    /// The value plus a setting.
    Offset(f32),
    /// The value, no less than `T(low)` and no more than `T(high)`, if they are given. NaN stays.
    Clamp {
        /// The least value.
        low: Option<f32>,
        /// The greatest value.
        high: Option<f32>,
    },
}
