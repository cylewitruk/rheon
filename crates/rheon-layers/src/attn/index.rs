//! Indexes: keys of blocks, their scores, and the places of the blocks a row reads, apart from the attention that reads them.

use std::slice;

use rheon_core::{Backend, DType, DeviceBuffer as _, Error, Profile, Result, TensorDesc, rank};

use crate::attn::{CacheRows, PooledIndex, Span, UNPICKED, check_rows};

/// Index spans, score operands and ranking counts.
#[derive(Debug, thiserror::Error)]
pub enum IndexError {
    /// A span exceeds the pick index space.
    #[error("rows {start} + {rows}")]
    Span {
        /// Starting offset.
        start: usize,
        /// Number of rows.
        rows: usize,
    },
    /// Ranked rows require block identifiers.
    #[error("no ids for {ranked} rows that rank")]
    MissingIds {
        /// Rows to rank.
        ranked: usize,
    },
    /// The rectified head width is zero or overflows.
    #[error("invalid rectified scores for {params:?}")]
    Rectified {
        /// Supplied settings.
        params: RectifiedParams,
    },
    /// Sequence spans do not cover the input.
    #[error("{total} rows of sequences for {rows} rows")]
    Sequences {
        /// Combined row count.
        total: usize,
        /// Number of rows.
        rows: usize,
    },
    /// The score head width is zero or overflows.
    #[error("invalid scores for {params:?}")]
    Scores {
        /// Supplied settings.
        params: ScoreParams,
    },
    /// Weight and query row counts differ.
    #[error("{weighted} rows of weights for {rows}")]
    Weights {
        /// Number of weight rows.
        weighted: usize,
        /// Number of rows.
        rows: usize,
    },
    /// Each query row needs a count.
    #[error("{actual} counts for {rows} rows")]
    Counts {
        /// Observed value.
        actual: usize,
        /// Number of rows.
        rows: usize,
    },
    /// Scores exceed the available places.
    #[error("{actual} scores for {places} places")]
    Places {
        /// Observed value.
        actual: usize,
        /// Available places.
        places: usize,
    },
}

/// The order in which a row reads the blocks it keeps; it also says which rows rank ([`PooledIndex::ranks`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BlockOrder {
    /// The best first, as [`rank`] ranks them.
    ByScore,
    /// The earliest first.
    #[default]
    ByPlace,
}

/// Of `seen` complete blocks, the best `keep`, or all of them if there are no more, into `out` in `order`. `score` gives a block's
/// score; it is asked of every block, once, only if the choice or the order needs it: not if none are kept, nor if all are and they are
/// read by place, nor if there is one. The best are those that [`rank`] puts first. `scored` is scratch, reused across rows.
pub fn best_blocks(
    seen: usize,
    keep: usize,
    order: BlockOrder,
    mut score: impl FnMut(usize) -> f32,
    scored: &mut Vec<(f32, usize)>,
    out: &mut Vec<usize>,
) {
    out.clear();
    let keep = keep.min(seen);
    if keep == 0 {
        return;
    }
    if keep == seen && (order == BlockOrder::ByPlace || seen == 1) {
        out.extend(0..seen);
        return;
    }
    scored.clear();
    scored.extend((0..seen).map(|block| (score(block), block)));
    if keep < seen {
        scored.select_nth_unstable_by(keep - 1, rank);
        scored.truncate(keep);
    }
    match order {
        BlockOrder::ByScore => scored.sort_unstable_by(rank),
        BlockOrder::ByPlace => scored.sort_unstable_by_key(|&(_, block)| block),
    }
    out.extend(scored.iter().map(|&(_, block)| block));
}

/// The mean key of each block.
pub trait PoolKeys: Backend {
    /// Encodes `T(Σ / block)` of each complete block of each sequence's rows, `index.dim` wide, summed in `f32` from the block's first
    /// row on. A sequence's rows begin with a block; those after its last complete block are left. The first sequence's blocks come
    /// first.
    fn pool_keys(
        &self,
        batch: &mut Self::Batch,
        dtype: DType,
        index: &PooledIndex,
        sequences: &[&[CacheRows<'_, Self>]],
        out: &mut Self::Buffer,
    ) -> Result<()>;
}

/// Checks the sizes of a [`PoolKeys::pool_keys`] call, and gives each sequence's blocks.
pub fn check_pool_keys<B: Backend>(
    dtype: DType,
    index: &PooledIndex,
    sequences: &[&[CacheRows<'_, B>]],
    out: &B::Buffer,
) -> Result<Vec<usize>> {
    index.check()?;
    let blocks = (sequences.iter())
        .map(|rows| Ok(check_rows(dtype, rows, index.dim)? / index.block))
        .collect::<Result<Vec<_>>>()?;
    index
        .keys(dtype, blocks.iter().sum())
        .check_bytes(out.byte_len())?;
    Ok(blocks)
}

/// Places of the blocks that each row reads.
pub trait ExpandBlocks: Backend {
    /// Encodes `out`, `[rows, `[`picks`](PooledIndex::picks)`]` little-endian `u32`: for each row, at place `p` of its sequence
    /// (`spans`, in order), the places of each block it reads, in order, then, if `index.tail`, those of its unfinished block through
    /// `p`, then [`UNPICKED`]. A row that [ranks](PooledIndex::ranks) in `order` reads its row of `ids` up to its first [`UNPICKED`] or
    /// id of a block it doesn't see; `ids` has a row of `keep = topk / block` `u32` for each such row, in order, and is given if there is
    /// one. Any other row reads its first `min((p + 1) / block, keep)`.
    fn expand_blocks(
        &self,
        batch: &mut Self::Batch,
        index: &PooledIndex,
        order: BlockOrder,
        spans: &[Span],
        ids: Option<&Self::Buffer>,
        out: &mut Self::Buffer,
    ) -> Result<()>;
}

/// Checks the sizes of an [`ExpandBlocks::expand_blocks`] call, before anything is encoded. Returns the number of rows.
pub fn check_expand_blocks<B: Backend>(
    index: &PooledIndex,
    order: BlockOrder,
    spans: &[Span],
    ids: Option<&B::Buffer>,
    out: &B::Buffer,
) -> Result<usize> {
    index.check()?;
    let keep = index.topk / index.block;
    let (mut rows, mut ranked): (usize, usize) = (0, 0);
    for span in spans {
        // The last place must fit a pick.
        let end = span.start.checked_add(span.rows);
        if end.is_none_or(|end| end > UNPICKED as usize) {
            return Err(Error::mismatch(IndexError::Span {
                start: span.start,
                rows: span.rows,
            }));
        }
        rows = rows.saturating_add(span.rows);
        ranked += (span.start..span.start + span.rows)
            .filter(|&p| index.ranks(p, order))
            .count();
    }
    match ids {
        Some(ids) => TensorDesc::new(DType::U32, [ranked, keep]).check_bytes(ids.byte_len())?,
        None if ranked > 0 => {
            return Err(Error::mismatch(IndexError::MissingIds { ranked }));
        }
        None => {}
    }
    TensorDesc::new(DType::U32, [rows, index.picks()]).check_bytes(out.byte_len())?;
    Ok(rows)
}

/// Sizes and arithmetic of [`RectifiedScores`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RectifiedParams {
    /// Type of queries and keys, `T`.
    pub dtype: DType,
    /// Heads of a query.
    pub heads: usize,
    /// Width of a head and a key.
    pub dim: usize,
    /// What a row's sum is divided by.
    pub divisor: f32,
    /// Scores of a row.
    pub places: usize,
}

/// Scores of keys by the sum of a row's rectified heads.
pub trait RectifiedScores: Backend {
    /// Encodes `out`, `[rows, places]` `f32`: of each row `r` of `queries` (rows of `heads · dim`, `T`), the row of a sequence of
    /// `sequences` in their order, the score of each of that sequence's first `min(counts[r], keys)` keys `k`: `(Σ_h max(q_h · k,
    /// 0)) / divisor`, the heads added in `f32` from the first, `max` keeping NaN. Its other places are unspecified.
    fn rectified_scores(
        &self,
        batch: &mut Self::Batch,
        params: &RectifiedParams,
        queries: &CacheRows<'_, Self>,
        sequences: &[ScoredRows<'_, Self>],
        counts: &[usize],
        out: &mut Self::Buffer,
    ) -> Result<()>;
}

/// Checks the sizes of a [`RectifiedScores::rectified_scores`] call, before anything is encoded. Returns the number of rows.
pub fn check_rectified_scores<B: Backend>(
    params: &RectifiedParams,
    queries: &CacheRows<'_, B>,
    sequences: &[ScoredRows<'_, B>],
    counts: &[usize],
    out: &B::Buffer,
) -> Result<usize> {
    let width = params.heads.checked_mul(params.dim).filter(|&w| w > 0);
    let width = width.ok_or_else(|| Error::mismatch(IndexError::Rectified { params: *params }))?;
    let rows = check_rows(params.dtype, slice::from_ref(queries), width)?;
    TensorDesc::new(DType::F32, [rows, params.places]).check_bytes(out.byte_len())?;
    let keys = check_sequences(params.dtype, params.dim, sequences, rows)?;
    check_counts(counts, sequences, &keys, params.places)?;
    Ok(rows)
}

/// Checks `sequences`' keys, `dim` wide, against their buffers, and that their rows are `rows` in all. Returns each one's keys.
fn check_sequences<B: Backend>(
    dtype: DType,
    dim: usize,
    sequences: &[ScoredRows<'_, B>],
    rows: usize,
) -> Result<Vec<usize>> {
    let keys = (sequences.iter())
        .map(|s| check_rows(dtype, &s.keys, dim))
        .collect::<Result<Vec<_>>>()?;
    let total = sequences
        .iter()
        .fold(0_usize, |n, s| n.saturating_add(s.rows));
    if total != rows {
        return Err(Error::mismatch(IndexError::Sequences { total, rows }));
    }
    Ok(keys)
}

/// How the heads' terms of a score are added.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HeadSum {
    /// One after another in `f32`, from `+0`; the sum is rounded once.
    #[default]
    InOrder,
    /// Head `h` to lane `h mod lanes`, each lane from `+0` with each addition rounded: `min(heads, 8)` lanes under 32 heads, 32 from 32
    /// on. Then fewer than 32 lanes are added one after another from the first, each addition rounded; 32 in `f32`, neighbours first
    /// (lanes `2i` and `2i + 1`, then those sums' pairs, and so on), the sum rounded once.
    Interleaved,
}

/// The order in which a head's product with a key adds its channels' products. It is a preference: a backend without a form for an
/// order, or for a call's type and sizes, adds them in sequence, as [`Sequential`](Self::Sequential). Which backend honours which:
///
/// | Order | CPU | Metal | CUDA |
/// | ---- | ---- | ---- | ---- |
/// | `Sequential` | Yes | Yes | Yes |
/// | `Split` | In sequence | Yes | In sequence |
/// | `Blocked` | In sequence | `bf16` and `f16`, heads and width multiples of 8, width to 256, GPU tiles; else in sequence | In sequence |
/// | `Product` | In sequence | In [`Profile::Replay`], or of `f32`; else in sequence | In sequence |
///
/// Heads [`Interleaved`](HeadSum::Interleaved) are added on the CPU, Metal and CUDA.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DotOrder {
    /// One after another, from `-0`.
    Sequential,
    /// In interleaved partial sums, then those combined.
    Split,
    /// Keys and heads multiplied together, in blocks of channels.
    #[default]
    Blocked,
    /// As a matrix product of a row's heads by its keys adds them, at the row's own count of keys.
    Product,
}

/// Sizes and arithmetic of [`IndexScores`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScoreParams {
    /// Type of queries, weights and keys, `T`.
    pub dtype: DType,
    /// Heads of a query.
    pub heads: usize,
    /// Width of a head and a key.
    pub dim: usize,
    /// What the head weights are scaled by.
    pub scale: f32,
    /// What each head's product with a key is scaled by inside the `max`, if anything.
    pub inner: Option<f32>,
    /// How the heads' terms are added.
    pub head_sum: HeadSum,
    /// How a head's product with a key is added.
    pub dots: DotOrder,
    /// How it rounds.
    pub profile: Profile,
    /// Scores of a row.
    pub places: usize,
}

/// Rows of a step of one sequence, and the keys they score, oldest first.
#[derive(Debug)]
pub struct ScoredRows<'a, B: Backend> {
    /// Rows of the step.
    pub rows: usize,
    /// Keys, `dim` wide.
    pub keys: Vec<CacheRows<'a, B>>,
}

/// Scores of keys, each row's, by weighted heads.
pub trait IndexScores: Backend {
    /// Encodes `out`, `[rows, places]` `f32`: of each row `r` of `queries` (rows of `heads · dim`, `T`) and `weights` (rows of `heads`,
    /// `T`), the row of a sequence of `sequences` in their order, the score of each of that sequence's first `min(counts[r], keys)`
    /// keys `k`: `Σ_h w_h · max(s · (q_h · k), 0)`, `w = weights · scale`, `s` the `inner` scale or 1, `max` keeping NaN; the products
    /// `q_h · k` added as `dots` says and the heads' terms as `head_sum` says. [`Profile::Replay`] rounds each `q_h · k`, `s · (q_h ·
    /// k)`, `w_h`, term and sum to `T`; [`Profile::Native`] keeps all in `f32`. Its other places score -∞.
    #[expect(clippy::too_many_arguments, reason = "the operands of a score")]
    fn index_scores(
        &self,
        batch: &mut Self::Batch,
        params: &ScoreParams,
        queries: &CacheRows<'_, Self>,
        weights: &CacheRows<'_, Self>,
        sequences: &[ScoredRows<'_, Self>],
        counts: &[usize],
        out: &mut Self::Buffer,
    ) -> Result<()>;
}

/// Checks the sizes of an [`IndexScores::index_scores`] call, before anything is encoded. Returns the number of rows.
pub fn check_index_scores<B: Backend>(
    params: &ScoreParams,
    queries: &CacheRows<'_, B>,
    weights: &CacheRows<'_, B>,
    sequences: &[ScoredRows<'_, B>],
    counts: &[usize],
    out: &B::Buffer,
) -> Result<usize> {
    let width = params.heads.checked_mul(params.dim).filter(|&w| w > 0);
    let width = width.ok_or_else(|| Error::mismatch(IndexError::Scores { params: *params }))?;
    let rows = check_rows(params.dtype, slice::from_ref(queries), width)?;
    let weighted = check_rows(params.dtype, slice::from_ref(weights), params.heads)?;
    if weighted != rows {
        return Err(Error::mismatch(IndexError::Weights { weighted, rows }));
    }
    TensorDesc::new(DType::F32, [rows, params.places]).check_bytes(out.byte_len())?;
    let keys = check_sequences(params.dtype, params.dim, sequences, rows)?;
    check_counts(counts, sequences, &keys, params.places)?;
    Ok(rows)
}

/// Checks that there is a count for each row of `sequences`, each of which has `keys`, and that each row's scores fit its `places`.
fn check_counts<B: Backend>(
    counts: &[usize],
    sequences: &[ScoredRows<'_, B>],
    keys: &[usize],
    places: usize,
) -> Result<()> {
    let rows: usize = sequences.iter().map(|s| s.rows).sum();
    if counts.len() != rows {
        return Err(Error::mismatch(IndexError::Counts {
            actual: counts.len(),
            rows,
        }));
    }
    let mut counts = counts.iter();
    for (s, &keys) in sequences.iter().zip(keys) {
        for &count in counts.by_ref().take(s.rows) {
            if count.min(keys) > places {
                return Err(Error::mismatch(IndexError::Places {
                    actual: count.min(keys),
                    places,
                }));
            }
        }
    }
    Ok(())
}
