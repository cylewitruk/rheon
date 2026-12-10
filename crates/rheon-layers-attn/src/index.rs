//! An index that scores blocks of keys by their mean key, apart from the attention that reads what it picks.

use rheon_core::{Backend, DType, DeviceBuffer as _, Error, Profile, Result, TensorDesc, rank};

use crate::{CacheRows, PooledIndex, UNPICKED, check_rows};

/// Rows of a step of one sequence, and the pooled keys of its blocks, oldest first.
#[derive(Debug)]
pub struct PooledRows<'a, B: Backend> {
    /// Place of the first row of the step.
    pub start: usize,
    /// Rows of the step.
    pub rows: usize,
    /// A key for each block, from the first, through the last that the step completes, or more.
    pub pooled: Vec<CacheRows<'a, B>>,
}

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

/// Picking the rows that each row reads.
pub trait PickBlocks: Backend {
    /// Encodes `out`, `[rows, `[`picks`](PooledIndex::picks)`]` little-endian `u32`: for each row of `queries` (`[rows, heads · dim]`,
    /// `T`), at place `p` of its sequence, the places it reads, ascending, then [`UNPICKED`]. It reads the best `topk / block` of the
    /// `(p + 1) / block` complete blocks it sees, or all of them if there are no more, and, if `tail` says so, the places of its
    /// unfinished block through `p`. A block's score is `(Σ_heads max(q · k, 0)) / f32(√dim)`, all in `f32`, the root taken in `f64`,
    /// of its key `k` in `pooled`; `max` keeps NaN. The best are [`best_blocks`]' in [`BlockOrder::ByPlace`].
    fn pick_blocks(
        &self,
        batch: &mut Self::Batch,
        dtype: DType,
        index: &PooledIndex,
        queries: &Self::Buffer,
        sequences: &[PooledRows<'_, Self>],
        out: &mut Self::Buffer,
    ) -> Result<()>;
}

/// Checks the sizes of a [`PickBlocks::pick_blocks`] call.
pub fn check_pick_blocks<B: Backend>(
    dtype: DType,
    index: &PooledIndex,
    queries: &B::Buffer,
    sequences: &[PooledRows<'_, B>],
    out: &B::Buffer,
) -> Result<()> {
    index.check()?;
    let width = index.heads.checked_mul(index.dim);
    let width = width.ok_or_else(|| Error::Shape(format!("{index:?}")))?;
    let rows = TensorDesc::count_rows(dtype, width, queries.byte_len())?;
    TensorDesc::new(DType::U32, [rows, index.picks()]).check_bytes(out.byte_len())?;
    let mut total: usize = 0;
    for s in sequences {
        let end = s.start.checked_add(s.rows);
        // The last place must fit a pick.
        let end = end.filter(|&end| end <= UNPICKED as usize);
        let end = end.ok_or_else(|| Error::Shape(format!("rows {} + {}", s.start, s.rows)))?;
        let held = check_rows(dtype, &s.pooled, index.dim)?;
        if held < end / index.block {
            return Err(Error::Shape(format!(
                "{held} pooled keys for rows through {end}"
            )));
        }
        total = total.saturating_add(s.rows);
    }
    if total != rows {
        return Err(Error::Shape(format!(
            "{total} rows of sequences for {rows} rows"
        )));
    }
    Ok(())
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
    let mut total: usize = 0;
    for s in sequences {
        let keys = check_rows(params.dtype, &s.keys, params.dim)?;
        if keys > params.places {
            return Err(Error::Shape(format!(
                "{keys} keys for {} places",
                params.places
            )));
        }
        total = total.saturating_add(s.rows);
    }
    if total != rows {
        return Err(Error::Shape(format!(
            "{total} rows of sequences for {rows} rows"
        )));
    }
    Ok(rows)
}
