//! Attention: [steps](Attend) that it's put together from, and latent attention (MLA) without positions, dense or sparse.
//!
//! # Latent attention
//!
//! `T` is the activation type; `T(…)` rounds to it and everything else is `f32`. Keys and values are one latent per
//! position, shared by all heads. For a row at zero-based position `i` of its sequence:
//!
//! - The query goes down, through an RMSNorm and up to `H` heads of `N`, then by each head's key matrix into latent
//!   space. The row's own latent is `RMSNorm(kv · x)`. A step's latents join the cache before any of its rows attend.
//! - It reads the first `n = i + 1` keys, or a choice of them ([`PooledIndex`]) when there are more than `topk`.
//! - Scores are scaled by `N^-1/2`. [`Rounding`] says where the attention rounds.
//! - The result goes through each head's value matrix, then the output projection.
//!
//! With a pooled index, each position also stores an index key `T(LayerNorm(index key · x))` ([`PooledIndex::key_norm`]) and a gate
//! `T(gate · x)`. When a block of `p` positions completes, its pooled key is the softmax over the block (gate plus a
//! learned offset per position, each channel on its own) of its index keys, rounded to `T`. A block's score for a row
//! is the sum over its heads of a weight times `relu(q_h · pooled)`, and `relu` keeps NaN:
//!
//! - [`Profile::Native`] calculates it in `f32`: `Σ_h (T(weight · x)_h · heads^-1/2) · relu((q_h · pooled) · dim^-1/2)`, heads in order.
//! - [`Profile::Replay`] rounds: `Σ_h T(w_h · relu(T(q_h · pooled)))`, where `w = T(T(weight · x) · T((heads · dim)^-1/2))`. Heads are added in
//!   lanes, 8 (or all, if fewer) under 32 heads and 32 from there: lane `l` adds every 8th (or 32nd) head from `l` on, each sum rounded to `T`.
//!   Then 8 lanes are added one after another, rounded each time, and 32 as one sum in `f32`, neighbours first, rounded once.
//!
//! Both are [`IndexScores`] with [`PooledIndex::score_params`].
//!
//! The row reads its best `topk / p` complete blocks, best first and each block's positions in order, then the positions of
//! its unfinished block if the index says so. A better block has a higher score, or the same score and a lower position; NaN is worst.

mod attend;
mod index;
mod pool;
mod rotate;
pub mod sources;

use std::ops::Range;

use rheon_core::{
    Backend, DType, DeviceBuffer as _, Error, Profile, Result, TensorDesc, WeightArithmetic,
};

use crate::base::NormParams;

pub use rheon_core::CacheRows;

pub use attend::{
    Attend, AttendBack, AttendError, AttendGradients, AttendParams, AttendPicked, Combine,
    Combining, HeadWidths, KeyedGradients, KeyedRows, PickError, PickOrder, PickedReads,
    PickedSource, ScoreStep, Sink, Softmax, UNPICKED, Weighting, check_attend, check_attend_back,
    check_attend_picked, range_picks,
};
pub use index::{
    BlockOrder, DotOrder, ExpandBlocks, HeadSum, IndexError, IndexScores, PoolKeys,
    RectifiedParams, RectifiedScores, ScoreParams, ScoredRows, best_blocks, check_expand_blocks,
    check_index_scores, check_pool_keys, check_rectified_scores,
};
pub use pool::{
    MaskBlocks, PickBest, PickParams, PoolError, PoolGated, PoolParams, SumFrom, check_mask_blocks,
    check_pick_best, check_pool_gated,
};
pub use rotate::{
    Channels, Frequencies, Pairs, Rotate, RotateBack, RotateParams, RotationError, Scaling, Span,
    Unrotate, check_rotate,
};
pub use sources::Sources;

/// Cache, head and index requirements of latent attention.
#[derive(Debug, thiserror::Error)]
pub enum LatentError {
    /// The pooled index has inconsistent dimensions.
    #[error("invalid pooled index {params:?}")]
    Index {
        /// Supplied settings.
        params: PooledIndex,
    },
    /// The row range exceeds storage.
    #[error("rows {start} + {rows} of {held}")]
    Rows {
        /// Starting offset.
        start: usize,
        /// Number of rows.
        rows: usize,
        /// Available rows.
        held: usize,
    },
    /// The unfinished block is absent from the cache.
    #[error("the unfinished block isn't cached")]
    MissingPartial,
    /// The pooled count disagrees with the current position.
    #[error("{blocks} pooled blocks for {start} positions")]
    Blocks {
        /// Blocks.
        blocks: usize,
        /// Starting offset.
        start: usize,
    },
    /// Completed blocks have no output space.
    #[error("nowhere to write {completed} pooled blocks")]
    NoSpace {
        /// Completed blocks.
        completed: usize,
    },
    /// A projection size overflows.
    #[error("latent attention of {params:?}")]
    Dimensions {
        /// Supplied settings.
        params: LatentParams,
    },
    /// Each head needs key and value matrices.
    #[error("{keys} key and {values} value matrices for {heads} heads")]
    Matrices {
        /// Attention head count.
        heads: usize,
        /// Keys.
        keys: usize,
        /// Number of values.
        values: usize,
    },
    /// The index and its weights must be provided together.
    #[error("an index needs weights, and weights an index")]
    IndexWeights,
    /// The index and its cache must be provided together.
    #[error("an index needs its cache, and a cache its index")]
    IndexCache,
    /// Sequence spans do not cover the input.
    #[error("{total} rows of sequences for {rows} rows")]
    Sequences {
        /// Combined row count.
        total: usize,
        /// Number of rows.
        rows: usize,
    },
    /// Native attention requires one rounding.
    #[error("native attention that rounds in stages")]
    NativeRounding,
}

/// Sizes and settings of a latent-attention layer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentParams {
    /// Activation type, `T`.
    pub dtype: DType,
    /// Width of a row of activations.
    pub hidden: usize,
    /// Heads, `H`.
    pub heads: usize,
    /// Width of a head's query, `N`.
    pub query: usize,
    /// Width of a head's value.
    pub value: usize,
    /// Width of a latent.
    pub latent: usize,
    /// Epsilon of the RMS norms.
    pub norm_eps: f32,
    /// Makes the attention sparse.
    pub index: Option<PooledIndex>,
}

impl LatentParams {
    /// Descriptor of `n` rows of activations.
    pub fn rows(&self, n: usize) -> TensorDesc {
        TensorDesc::new(self.dtype, [n, self.hidden])
    }

    /// What scores are scaled by, `N^-1/2`.
    pub fn scale(&self) -> f32 {
        reciprocal_root(&[self.query])
    }

    /// Descriptor of the latents of `n` positions.
    pub fn latents(&self, n: usize) -> TensorDesc {
        TensorDesc::new(self.dtype, [n, self.latent])
    }
}

/// Chooses which keys a row reads, by scoring blocks of them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PooledIndex {
    /// Heads of the index query.
    pub heads: usize,
    /// Width of an index key.
    pub dim: usize,
    /// Keys a row reads at most, besides its unfinished block's. A multiple of `block`.
    pub topk: usize,
    /// Positions per block, `p`.
    pub block: usize,
    /// Whether a row always reads its unfinished block.
    pub tail: bool,
}

impl PooledIndex {
    /// What [`Profile::Native`] scales head weights and scores by: `heads^-1/2` and `dim^-1/2`.
    pub fn scales(&self) -> [f32; 2] {
        [self.heads, self.dim].map(|n| reciprocal_root(&[n]))
    }

    /// Descriptor of `n` index keys, gates or pooled keys.
    pub fn keys(&self, dtype: DType, n: usize) -> TensorDesc {
        TensorDesc::new(dtype, [n, self.dim])
    }

    /// Settings of the index keys' [`LayerNorm`](crate::base::LayerNorm), of type `dtype`: epsilon `1e-6`.
    pub const fn key_norm(&self, dtype: DType) -> NormParams {
        NormParams {
            dtype,
            width: self.dim,
            eps: 1e-6,
        }
    }

    /// What [`Profile::Replay`] scales head weights by, `(heads · dim)^-1/2`, before it is rounded to `T`.
    pub fn scale(&self) -> f32 {
        reciprocal_root(&[self.heads, self.dim])
    }

    /// Settings of the [`IndexScores`] of its blocks, `places` a row, in `T`, `dtype`. [`Profile::Native`] scales head weights and
    /// products by [`scales`](Self::scales), adds heads in order and products in split sums; [`Profile::Replay`] scales head weights by
    /// [`scale`](Self::scale) rounded to `T`, interleaves the heads and adds products as a matrix product.
    pub fn score_params(&self, dtype: DType, profile: Profile, places: usize) -> ScoreParams {
        let (scale, inner, head_sum, dots) = match profile {
            Profile::Native => {
                let [weights, products] = self.scales();
                (weights, Some(products), HeadSum::InOrder, DotOrder::Split)
            }
            Profile::Replay => (
                dtype.round(self.scale()),
                None,
                HeadSum::Interleaved,
                DotOrder::Product,
            ),
        };
        ScoreParams {
            dtype,
            heads: self.heads,
            dim: self.dim,
            scale,
            inner,
            head_sum,
            dots,
            profile,
            places,
        }
    }

    /// Whether the sizes fit each other and `usize`: nothing is empty, `topk` is a number of blocks, and a block's keys, a row's heads
    /// and a row of [`picks`](Self::picks) are sizes.
    pub fn check(&self) -> Result<()> {
        let empty = self.block == 0 || self.dim == 0 || self.heads == 0;
        let sized = self.block.checked_mul(self.dim).is_some()
            && self.heads.checked_mul(self.dim).is_some()
            && self
                .topk
                .checked_add(self.block.saturating_sub(1))
                .is_some();
        if !empty && sized && self.topk.is_multiple_of(self.block) {
            Ok(())
        } else {
            Err(Error::mismatch(LatentError::Index { params: *self }))
        }
    }

    /// Places a row reads at most: `topk`, and those of its unfinished block if it reads them.
    pub const fn picks(&self) -> usize {
        self.topk
            + if self.tail {
                self.block.saturating_sub(1)
            } else {
                0
            }
    }

    /// Blocks that positions `start..start + rows` complete.
    pub const fn completed(&self, start: usize, rows: usize) -> usize {
        (start + rows) / self.block - start / self.block
    }

    /// How many places the row at `place` reads, as [`ExpandBlocks`] places them: those of its first or best `min((place + 1) / block,
    /// topk / block)` complete blocks, then, if it reads its unfinished block, those of it through `place`.
    pub const fn reads(&self, place: usize) -> usize {
        let seen = (place + 1) / self.block;
        let blocks = if seen < self.topk / self.block {
            seen
        } else {
            self.topk / self.block
        };
        let unfinished = if self.tail {
            place + 1 - seen * self.block
        } else {
            0
        };
        blocks * self.block + unfinished
    }

    /// The places that the row at `place` reads if it doesn't [rank](Self::ranks), ascending, as [`ExpandBlocks`] lists them: its
    /// first complete blocks, then, if it reads its unfinished block, that block's places through `place`. With no blocks kept, that
    /// block's alone.
    pub const fn unranked(&self, place: usize) -> Range<usize> {
        let reads = self.reads(place);
        let end = if self.tail { place + 1 } else { reads };
        end - reads..end
    }

    /// Whether the row at `place` ranks its blocks, and reads those it keeps in `order`, if it keeps any (`topk ≥ block`):
    /// [`ByScore`](BlockOrder::ByScore) once it sees more than `topk` places, [`ByPlace`](BlockOrder::ByPlace) once it sees more
    /// complete blocks than it keeps. Any other row reads its first blocks.
    pub const fn ranks(&self, place: usize, order: BlockOrder) -> bool {
        let keep = self.topk / self.block;
        keep > 0
            && match order {
                BlockOrder::ByScore => place + 1 > self.topk,
                BlockOrder::ByPlace => (place + 1) / self.block > keep,
            }
    }
}

/// Weights of a latent-attention layer. Matrices are `M`, the rest `f32` buffers.
#[derive(Debug)]
pub struct LatentWeights<M, B: Backend> {
    /// Query down, `[q rank, hidden]`.
    pub q_a: M,
    /// Weight of the query norm, `[q rank]`.
    pub q_norm: B::Buffer,
    /// Query up, `[heads · query, q rank]`.
    pub q_b: M,
    /// Latent, `[latent, hidden]`.
    pub kv_a: M,
    /// Weight of the latent norm, `[latent]`.
    pub kv_norm: B::Buffer,
    /// Each head's key matrix, `[query, latent]`.
    pub keys: Vec<M>,
    /// Each head's value matrix, `[value, latent]`.
    pub values: Vec<M>,
    /// Output projection, `[hidden, heads · value]`.
    pub o: M,
    /// Weights of the index, if there is one.
    pub index: Option<IndexWeights<M, B>>,
}

/// Weights of a [`PooledIndex`].
#[derive(Debug)]
pub struct IndexWeights<M, B: Backend> {
    /// Index query from the normalized low-rank query, `[heads · dim, q rank]`.
    pub query: M,
    /// Index key, `[dim, hidden]`.
    pub key: M,
    /// Weight of the index key's layer norm, `[dim]`.
    pub key_norm: B::Buffer,
    /// Offset of the index key's layer norm, `[dim]`.
    pub key_bias: B::Buffer,
    /// Head weights, `[heads, hidden]`.
    pub weight: M,
    /// Gate, `[dim, hidden]`.
    pub gate: M,
    /// Offset of each position in a block, `[block, dim]`.
    pub offsets: B::Buffer,
}

/// Where a latent-attention layer rounds, and which weights each product uses, named as in [`LatentWeights`] and [`IndexWeights`]. One
/// choice serves all heads.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LatentArithmetic {
    /// How the index scores blocks. `Native` also asks for [`Rounding::Once`] in every chunk.
    pub profile: Profile,
    /// Query down.
    pub q_a: WeightArithmetic,
    /// Query up.
    pub q_b: WeightArithmetic,
    /// Latent.
    pub kv_a: WeightArithmetic,
    /// Key matrices, used transposed.
    pub keys: WeightArithmetic,
    /// Value matrices.
    pub values: WeightArithmetic,
    /// Output projection.
    pub o: WeightArithmetic,
    /// Index query.
    pub query: WeightArithmetic,
    /// Index key.
    pub key: WeightArithmetic,
    /// Head weights of the index.
    pub weight: WeightArithmetic,
    /// Gate of the index.
    pub gate: WeightArithmetic,
}

/// Where attention rounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rounding {
    /// Softmax and weighted sum in `f32`, then `T`.
    Once,
    /// Scores `T(T(T(scale) · q) · key)`, weights `T(softmax)`, then `T(weights · keys)`.
    Staged,
}

/// Consecutive rows of a step that attend together.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Chunk {
    /// Number of rows.
    pub rows: usize,
    /// Where all of them round, including those that read all their keys.
    pub rounding: Rounding,
}

/// One sequence's part of a step: its rows and its cache.
#[derive(Debug)]
pub struct LatentState<'a, B: Backend> {
    /// The step's rows, in order.
    pub chunks: Vec<Chunk>,
    /// Committed latents, oldest first; their rows are the sequence's position.
    pub latents: Vec<CacheRows<'a, B>>,
    /// The step's latents, one per row.
    pub next_latents: &'a mut B::Buffer,
    /// The index's part, if there is one.
    pub index: Option<IndexState<'a, B>>,
}

/// One sequence's index, and the step's part of it.
#[derive(Debug)]
pub struct IndexState<'a, B: Backend> {
    /// Committed index keys, from the first position of the unfinished block at the latest.
    pub keys: Vec<CacheRows<'a, B>>,
    /// Committed gates, as `keys`.
    pub gates: Vec<CacheRows<'a, B>>,
    /// Committed pooled keys of every complete block.
    pub pooled: Vec<CacheRows<'a, B>>,
    /// The step's index keys, one per row.
    pub next_keys: &'a mut B::Buffer,
    /// The step's gates, one per row.
    pub next_gates: &'a mut B::Buffer,
    /// Pooled keys of the blocks the step completes; `None` if it completes none.
    pub next_pooled: Option<&'a mut B::Buffer>,
}

/// The product of `n^-1/2` for each size, computed in `f64`.
/// `∏ n^-1/2` of `sizes`, in `f64`, rounded to `f32`.
pub fn reciprocal_root(sizes: &[usize]) -> f32 {
    #[expect(clippy::cast_precision_loss, reason = "head sizes are far below 2^53")]
    let product: f64 = sizes.iter().map(|&n| (n as f64).sqrt().recip()).product();
    #[expect(clippy::cast_possible_truncation, reason = "rounded to f32")]
    let product = product as f32;
    product
}

/// Checks cached rows of `width` against their buffers, and returns how many there are.
pub fn check_rows<B: Backend>(
    dtype: DType,
    rows: &[CacheRows<'_, B>],
    width: usize,
) -> Result<usize> {
    let mut total: usize = 0;
    for r in rows.iter().filter(|r| r.rows > 0) {
        let held = TensorDesc::count_rows(dtype, width, r.buffer.byte_len())?;
        if r.start.checked_add(r.rows).is_none_or(|end| end > held) {
            return Err(Error::mismatch(LatentError::Rows {
                start: r.start,
                rows: r.rows,
                held,
            }));
        }
        total = total.saturating_add(r.rows);
    }
    Ok(total)
}

/// The first `count` rows of `parts`, or all if there are fewer, leaving out parts of none.
pub fn first_rows<'a, B: Backend>(
    parts: &[CacheRows<'a, B>],
    count: usize,
) -> Vec<CacheRows<'a, B>> {
    let mut left = count;
    let parts = parts.iter().filter(|part| part.rows > 0).map_while(|part| {
        let rows = part.rows.min(left);
        left -= rows;
        (rows > 0).then_some(CacheRows { rows, ..*part })
    });
    parts.collect()
}

/// The last `count` rows of `parts`, or all if there are fewer, leaving out parts of none.
pub fn last_rows<'a, B: Backend>(
    parts: &[CacheRows<'a, B>],
    count: usize,
) -> Vec<CacheRows<'a, B>> {
    let mut left = count;
    let parts = parts
        .iter()
        .rev()
        .filter(|part| part.rows > 0)
        .map_while(|part| {
            let rows = part.rows.min(left);
            left -= rows;
            (rows > 0).then_some(CacheRows {
                start: part.start + part.rows - rows,
                rows,
                ..*part
            })
        });
    let mut parts: Vec<_> = parts.collect();
    parts.reverse();
    parts
}

/// Checks one sequence's index against its position and rows.
fn check_index<B: Backend>(
    p: &LatentParams,
    index: &PooledIndex,
    state: &IndexState<'_, B>,
    start: usize,
    rows: usize,
) -> Result<()> {
    let begun = start % index.block;
    for rows in [&state.keys, &state.gates] {
        if check_rows(p.dtype, rows, index.dim)? < begun {
            return Err(Error::mismatch(LatentError::MissingPartial));
        }
    }
    let blocks = check_rows(p.dtype, &state.pooled, index.dim)?;
    if blocks != start / index.block {
        return Err(Error::mismatch(LatentError::Blocks { blocks, start }));
    }
    for buffer in [&*state.next_keys, &*state.next_gates] {
        index.keys(p.dtype, rows).check_bytes(buffer.byte_len())?;
    }
    let completed = index.completed(start, rows);
    match &state.next_pooled {
        Some(buffer) => index
            .keys(p.dtype, completed)
            .check_bytes(buffer.byte_len()),
        None if completed == 0 => Ok(()),
        None => Err(Error::mismatch(LatentError::NoSpace { completed })),
    }
}

/// Checks the sizes of a step of latent attention, except its matrices', before anything is encoded. `rank` is the width of the
/// low-rank query. Returns the number of rows.
pub fn check_latent<M, B: Backend>(
    params: &LatentParams,
    weights: &LatentWeights<M, B>,
    rank: usize,
    x: &B::Buffer,
    sequences: &[LatentState<'_, B>],
    out: &B::Buffer,
) -> Result<usize> {
    let (p, w) = (params, weights);
    let index = p.index.map_or([0; 3], |i| [i.heads, i.dim, i.block]);
    let products = [
        (p.heads, p.query),
        (p.heads, p.value),
        (p.heads, p.latent),
        (index[0], index[1]),
        (index[1], index[2]),
    ];
    if products.iter().any(|(a, b)| a.checked_mul(*b).is_none()) {
        return Err(Error::mismatch(LatentError::Dimensions { params: *params }));
    }
    let f32s = |buffer: &B::Buffer, len: usize| {
        TensorDesc::new(DType::F32, [len]).check_bytes(buffer.byte_len())
    };
    f32s(&w.q_norm, rank)?;
    f32s(&w.kv_norm, p.latent)?;
    if p.heads == 0 || [w.keys.len(), w.values.len()] != [p.heads; 2] {
        return Err(Error::mismatch(LatentError::Matrices {
            heads: p.heads,
            keys: w.keys.len(),
            values: w.values.len(),
        }));
    }
    match (&p.index, &w.index) {
        (None, None) => {}
        (Some(i), Some(w)) => {
            if i.block == 0 || i.topk == 0 || !i.topk.is_multiple_of(i.block) || i.heads == 0 {
                return Err(Error::mismatch(LatentError::Index { params: *i }));
            }
            f32s(&w.key_norm, i.dim)?;
            f32s(&w.key_bias, i.dim)?;
            TensorDesc::new(DType::F32, [i.block, i.dim]).check_bytes(w.offsets.byte_len())?;
        }
        _ => {
            return Err(Error::mismatch(LatentError::IndexWeights));
        }
    }
    let rows = TensorDesc::count_rows(p.dtype, p.hidden, x.byte_len())?;
    params.rows(rows).check_bytes(out.byte_len())?;
    let mut total: usize = 0;
    for s in sequences {
        let rows = s
            .chunks
            .iter()
            .fold(0_usize, |all, chunk| all.saturating_add(chunk.rows));
        let start = check_rows(p.dtype, &s.latents, p.latent)?;
        params
            .latents(rows)
            .check_bytes(s.next_latents.byte_len())?;
        match (&p.index, &s.index) {
            (None, None) => {}
            (Some(index), Some(state)) => check_index(params, index, state, start, rows)?,
            _ => {
                return Err(Error::mismatch(LatentError::IndexCache));
            }
        }
        total = total.saturating_add(rows);
    }
    if total != rows {
        return Err(Error::mismatch(LatentError::Sequences { total, rows }));
    }
    Ok(rows)
}

/// Checks that every chunk rounds as `profile` asks for.
pub fn check_rounding<B: Backend>(
    profile: Profile,
    sequences: &[LatentState<'_, B>],
) -> Result<()> {
    let mut chunks = sequences.iter().flat_map(|s| &s.chunks);
    if profile == Profile::Native && chunks.any(|c| c.rounding != Rounding::Once) {
        return Err(Error::request(LatentError::NativeRounding));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::PooledIndex;

    #[test]
    fn rows_read_their_kept_blocks_and_their_unfinished_one() {
        let index = PooledIndex {
            heads: 1,
            dim: 1,
            topk: 8,
            block: 4,
            tail: true,
        };
        // Every place up to `topk`; then two blocks and the unfinished one's places.
        let reads: Vec<usize> = [0, 3, 7, 8, 10, 11, 12, 21].map(|p| index.reads(p)).into();
        assert_eq!(reads, [1, 4, 8, 9, 11, 8, 9, 10]);

        // Without its tail, complete blocks alone; and none kept, the unfinished block alone.
        let without = PooledIndex {
            tail: false,
            ..index
        };
        assert_eq!([2, 21].map(|p| without.reads(p)), [0, 8]);
        let none = PooledIndex { topk: 0, ..index };
        assert_eq!([2, 21].map(|p| none.reads(p)), [3, 2]);
    }
}
