//! Indexes: keys of blocks, their scores, and the places of the blocks a row reads, apart from the attention that reads them.

use std::slice;

use rheon_core::{Backend, DType, DeviceBuffer as _, Error, Profile, Result, TensorDesc, rank};

use crate::attn::{CacheRows, PooledIndex, Span, UNPICKED, check_rows};

/// The order in which a row reads the blocks it keeps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockOrder {
    /// The best first, as [`rank`] ranks them.
    ByScore,
    /// The earliest first.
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
    /// `p`, then [`UNPICKED`]. A row that sees more of its `(p + 1) / block` complete blocks than `keep = topk / block > 0` reads its row of
    /// `ids` up to its first [`UNPICKED`] or id of a block it doesn't see; `ids` has a row of `keep` `u32` for each such row, in order,
    /// and is given if there is one. Any other row reads its first `min((p + 1) / block, keep)`.
    fn expand_blocks(
        &self,
        batch: &mut Self::Batch,
        index: &PooledIndex,
        spans: &[Span],
        ids: Option<&Self::Buffer>,
        out: &mut Self::Buffer,
    ) -> Result<()>;
}

/// Checks the sizes of an [`ExpandBlocks::expand_blocks`] call, before anything is encoded. Returns the number of rows.
pub fn check_expand_blocks<B: Backend>(
    index: &PooledIndex,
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
            return Err(Error::Shape(format!("rows {} + {}", span.start, span.rows)));
        }
        rows = rows.saturating_add(span.rows);
        ranked += (span.start..span.start + span.rows)
            .filter(|p| keep > 0 && (p + 1) / index.block > keep)
            .count();
    }
    match ids {
        Some(ids) => TensorDesc::new(DType::U32, [ranked, keep]).check_bytes(ids.byte_len())?,
        None if ranked > 0 => {
            return Err(Error::Shape(format!("no ids for {ranked} rows that rank")));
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
    let width = width.ok_or_else(|| Error::Shape(format!("{params:?}")))?;
    let rows = check_rows(params.dtype, slice::from_ref(queries), width)?;
    TensorDesc::new(DType::F32, [rows, params.places]).check_bytes(out.byte_len())?;
    let keys = check_sequences(params.dtype, params.dim, sequences, rows)?;
    if counts.len() != rows {
        return Err(Error::Shape(format!(
            "{} counts for {rows} rows",
            counts.len()
        )));
    }
    // Each row's scores fit its row of the output.
    let mut counts = counts.iter();
    for (s, keys) in sequences.iter().zip(keys) {
        for &count in counts.by_ref().take(s.rows) {
            if count.min(keys) > params.places {
                return Err(Error::Shape(format!(
                    "{} scores for {} places",
                    count.min(keys),
                    params.places
                )));
            }
        }
    }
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
        return Err(Error::Shape(format!(
            "{total} rows of sequences for {rows} rows"
        )));
    }
    Ok(keys)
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
    /// Encodes `out`, `[rows, places]` `f32`: of each row of `queries` (`[rows, heads · dim]`, `T`) and `weights` (`[rows, heads]`,
    /// `T`), the row of a sequence of `sequences` in their order, the score of each of that sequence's keys `k`: `Σ_h w_h · max(q_h ·
    /// k, 0)`, `w = weights · scale`, `max` keeping NaN. [`Profile::Replay`] rounds each `q_h · k`, `w_h` and term to `T`, adds the
    /// terms in `f32` from the first head and rounds the sum to `T`; [`Profile::Native`] keeps all in `f32`. Places past a sequence's
    /// keys score -∞.
    fn index_scores(
        &self,
        batch: &mut Self::Batch,
        params: &ScoreParams,
        queries: &Self::Buffer,
        weights: &Self::Buffer,
        sequences: &[ScoredRows<'_, Self>],
        out: &mut Self::Buffer,
    ) -> Result<()>;
}

/// Checks the sizes of an [`IndexScores::index_scores`] call, before anything is encoded. Returns the number of rows.
pub fn check_index_scores<B: Backend>(
    params: &ScoreParams,
    queries: &B::Buffer,
    weights: &B::Buffer,
    sequences: &[ScoredRows<'_, B>],
    out: &B::Buffer,
) -> Result<usize> {
    let width = params.heads.checked_mul(params.dim).filter(|&w| w > 0);
    let width = width.ok_or_else(|| Error::Shape(format!("{params:?}")))?;
    let rows = TensorDesc::count_rows(params.dtype, width, queries.byte_len())?;
    TensorDesc::new(params.dtype, [rows, params.heads]).check_bytes(weights.byte_len())?;
    TensorDesc::new(DType::F32, [rows, params.places]).check_bytes(out.byte_len())?;
    let keys = check_sequences(params.dtype, params.dim, sequences, rows)?;
    if let Some(&most) = keys.iter().max().filter(|&&most| most > params.places) {
        return Err(Error::Shape(format!(
            "{most} keys for {} places",
            params.places
        )));
    }
    Ok(rows)
}
