//! The blocks each row of an index reads: rows scored against pooled keys by a [`BlockScorer`], the blocks they keep chosen by a
//! [`BlockSelector`], in groups of rows, by [`best_blocks`].

use std::ops::Range;

use rheon_core::{
    Backend, Batch as _, CacheRows, DType, DeviceBuffer as _, Error, Result, TensorDesc,
};
use rheon_layers::{
    attn::{
        BlockOrder, ExpandBlocks, IndexScores, PickBest, PickParams, PooledIndex, RectifiedParams,
        RectifiedScores, ScoreParams, ScoredRows, Span, UNPICKED, check_rows, first_rows,
    },
    base::{CopyRows, load},
};

/// Pooled score and query extents.
#[derive(Debug, thiserror::Error)]
pub enum PickError {
    /// The block count does not fit the index type.
    #[error("{count} blocks exceed the index space")]
    Blocks {
        /// Number of entries.
        count: usize,
    },
    /// The scorer expects one kind of pooled key.
    #[error("{count} kinds of pooled keys for a scorer of one")]
    Kinds {
        /// Number of entries.
        count: usize,
    },
    /// The row range overflows.
    #[error("rows {start} + {count}")]
    Span {
        /// Starting offset.
        start: usize,
        /// Number of entries.
        count: usize,
    },
    /// The pooled keys do not cover the requested rows.
    #[error("{held} pooled keys for rows through {end}")]
    Keys {
        /// Available rows.
        held: usize,
        /// Exclusive end.
        end: usize,
    },
    /// The query count differs from the row count.
    #[error("queries of other than {rows} rows")]
    Queries {
        /// Number of rows.
        rows: usize,
    },
}

/// One sequence's rows of a step, and the pooled keys of its blocks, oldest first, through the last that the step completes, or more.
#[derive(Debug)]
pub struct IndexedRows<'a, B: Backend> {
    /// The step's rows.
    pub span: Span,
    /// The rows of each kind of key a block has, a key a block each.
    pub pooled: Vec<Vec<CacheRows<'a, B>>>,
}

/// Scores of a step's rows against pooled keys of blocks, as [`best_blocks`] asks for them. It holds its settings and the rows' own
/// inputs, such as their queries.
pub trait BlockScorer<B: Backend> {
    /// Checks a sequence's pooled keys, the rows of each kind a block has, and returns how many blocks they hold.
    fn held(&self, pooled: &[Vec<CacheRows<'_, B>>]) -> Result<usize>;

    /// Encodes `out`, `[rows.len(), places]` `f32`: of each of the step's `rows`, in order, its score of each of its first
    /// `counts[r]` blocks of `pooled`, which hold as many. Its other places are unspecified.
    #[expect(clippy::too_many_arguments, reason = "the operands of a score")]
    fn score_blocks(
        &self,
        b: &B,
        batch: &mut B::Batch,
        rows: Range<usize>,
        pooled: &[Vec<CacheRows<'_, B>>],
        counts: &[usize],
        places: usize,
        out: &mut B::Buffer,
    ) -> Result<()>;
}

/// The blocks each row keeps of its scores, as [`best_blocks`] asks for them.
pub trait BlockSelector<B: Backend> {
    /// The order in which it lists a row's blocks, which also says which rows [rank](PooledIndex::ranks).
    fn order(&self) -> BlockOrder;

    /// Encodes `out`, `[counts.len(), keep]` `u32`: of each row `r`, whose scores are a row of `scores` (`[counts.len(), places]`
    /// `f32`), the blocks it keeps of its first `counts[r]`, in [`order`](Self::order), then [`UNPICKED`]. What a row's scores hold
    /// past its count, which a scorer may leave unwritten, changes nothing.
    #[expect(clippy::too_many_arguments, reason = "the operands of a choice")]
    fn select_blocks(
        &self,
        b: &B,
        batch: &mut B::Batch,
        places: usize,
        keep: usize,
        scores: &B::Buffer,
        counts: &[usize],
        out: &mut B::Buffer,
    ) -> Result<()>;
}

/// Each row's best blocks, as [`PickBest`] keeps them, in the order given.
#[derive(Clone, Copy, Debug)]
pub struct Best(pub BlockOrder);

impl<B: PickBest> BlockSelector<B> for Best {
    fn order(&self) -> BlockOrder {
        self.0
    }

    fn select_blocks(
        &self,
        b: &B,
        batch: &mut B::Batch,
        places: usize,
        keep: usize,
        scores: &B::Buffer,
        counts: &[usize],
        out: &mut B::Buffer,
    ) -> Result<()> {
        let words: Vec<u32> = (counts.iter())
            .map(|&c| u32::try_from(c).map_err(|_| Error::mismatch(PickError::Blocks { count: c })))
            .collect::<Result<_>>()?;
        let held = load::u32s(b, &words)?;
        let params = PickParams {
            places,
            keep,
            order: self.0,
        };
        b.pick_best(batch, &params, scores, &held, None, out)
    }
}

/// Scores by a row's rectified heads, as [`RectifiedScores`] makes them, of the step's `queries`, against one kind of pooled key.
/// Qwen4's.
#[derive(Debug)]
pub struct Rectified<'a, B: Backend> {
    /// Its settings; its places are each group's.
    pub params: RectifiedParams,
    /// The step's queries.
    pub queries: &'a B::Buffer,
}

impl<B: RectifiedScores> BlockScorer<B> for Rectified<'_, B> {
    fn held(&self, pooled: &[Vec<CacheRows<'_, B>>]) -> Result<usize> {
        check_rows(self.params.dtype, one_kind(pooled)?, self.params.dim)
    }

    fn score_blocks(
        &self,
        b: &B,
        batch: &mut B::Batch,
        rows: Range<usize>,
        pooled: &[Vec<CacheRows<'_, B>>],
        counts: &[usize],
        places: usize,
        out: &mut B::Buffer,
    ) -> Result<()> {
        let params = RectifiedParams {
            places,
            ..self.params
        };
        let queries = step_rows(self.queries, &rows);
        let keyed = [scored(rows.len(), pooled)?];
        b.rectified_scores(batch, &params, &queries, &keyed, counts, out)
    }
}

/// Scores by a row's weighted heads, as [`IndexScores`] makes them, of the step's `queries` and head `weights`, against one kind of
/// pooled key. GLM-5's.
#[derive(Debug)]
pub struct Weighted<'a, B: Backend> {
    /// Its settings; its places are each group's.
    pub params: ScoreParams,
    /// The step's queries.
    pub queries: &'a B::Buffer,
    /// The step's head weights.
    pub weights: &'a B::Buffer,
}

impl<B: IndexScores> BlockScorer<B> for Weighted<'_, B> {
    fn held(&self, pooled: &[Vec<CacheRows<'_, B>>]) -> Result<usize> {
        check_rows(self.params.dtype, one_kind(pooled)?, self.params.dim)
    }

    fn score_blocks(
        &self,
        b: &B,
        batch: &mut B::Batch,
        rows: Range<usize>,
        pooled: &[Vec<CacheRows<'_, B>>],
        counts: &[usize],
        places: usize,
        out: &mut B::Buffer,
    ) -> Result<()> {
        let params = ScoreParams {
            places,
            ..self.params
        };
        let [queries, weights] = [self.queries, self.weights].map(|of| step_rows(of, &rows));
        let keyed = [scored(rows.len(), pooled)?];
        b.index_scores(batch, &params, &queries, &weights, &keyed, counts, out)
    }
}

/// The pooled keys of a scorer that reads one kind of them.
fn one_kind<'p, 'a, B: Backend>(
    pooled: &'p [Vec<CacheRows<'a, B>>],
) -> Result<&'p [CacheRows<'a, B>]> {
    match pooled {
        [keys] => Ok(keys),
        _ => Err(Error::mismatch(PickError::Kinds {
            count: pooled.len(),
        })),
    }
}

/// The step's `rows` of `buffer`.
fn step_rows<'a, B: Backend>(buffer: &'a B::Buffer, rows: &Range<usize>) -> CacheRows<'a, B> {
    CacheRows {
        buffer,
        start: rows.start,
        rows: rows.len(),
    }
}

/// `rows` rows of one sequence that score the one kind of key in `pooled`.
fn scored<'a, B: Backend>(
    rows: usize,
    pooled: &[Vec<CacheRows<'a, B>>],
) -> Result<ScoredRows<'a, B>> {
    let keys = one_kind(pooled)?.iter().map(|part| CacheRows { ..*part });
    Ok(ScoredRows {
        rows,
        keys: keys.collect(),
    })
}

/// Rows of a sequence that rank, scored and picked together, at most.
const GROUP: usize = 64;

/// Checks `sequences` against `index` and `scorer`: each row's place fits a pick, and its pooled keys hold the blocks its last row
/// sees. Returns their rows.
fn check_sequences<B: Backend>(
    index: &PooledIndex,
    scorer: &impl BlockScorer<B>,
    sequences: &[IndexedRows<'_, B>],
) -> Result<usize> {
    index.check()?;
    let mut rows: usize = 0;
    for s in sequences {
        let Span { start, rows: count } = s.span;
        // The last place must fit a pick.
        let end = start
            .checked_add(count)
            .filter(|&end| end <= UNPICKED as usize);
        let end = end.ok_or_else(|| Error::mismatch(PickError::Span { start, count }))?;
        let held = scorer.held(&s.pooled)?;
        if held < end / index.block {
            return Err(Error::mismatch(PickError::Keys { held, end }));
        }
        rows = rows.saturating_add(count);
    }
    Ok(rows)
}

/// The ids of the blocks that each row of `sequences` which [ranks](PooledIndex::ranks) in the selector's order keeps, `keep = topk /
/// block` a row, in order; none if no row ranks. A row at place `p` scores its `(p + 1) / block` complete blocks by `scorer`, and
/// `selector` keeps its best. The scorer's rows are the step's, each sequence's after the last's. A sequence's rows that rank are
/// scored and picked in groups of at most 64, each of the blocks that its last row sees.
pub fn best_blocks<B: CopyRows>(
    b: &B,
    batch: &mut B::Batch,
    index: &PooledIndex,
    (scorer, selector): (&impl BlockScorer<B>, &impl BlockSelector<B>),
    sequences: &[IndexedRows<'_, B>],
) -> Result<Option<B::Buffer>> {
    check_sequences(index, scorer, sequences)?;
    let keep = index.topk / index.block;
    if keep == 0 {
        return Ok(None);
    }
    let order = selector.order();
    let mut picked = Vec::new();
    let mut at = 0;
    for s in sequences {
        let Span { start, rows } = s.span;
        let end = start + rows;
        // Those from the first that ranks on.
        let first = (start..end).find(|&p| index.ranks(p, order)).unwrap_or(end);
        let from = at + (first - start);
        at += rows;
        for group in (first..end).step_by(GROUP) {
            let counts: Vec<usize> = (group..end.min(group + GROUP))
                .map(|p| (p + 1) / index.block)
                .collect();
            let widest = counts.last().copied().unwrap_or(0);
            let pooled: Vec<_> = (s.pooled.iter())
                .map(|keys| first_rows(keys, widest))
                .collect();

            // The group's rows among the step's.
            let row = from + (group - first);
            let rows = row..row + counts.len();
            let desc = TensorDesc::new(DType::F32, [counts.len(), widest]);
            let mut block_scores = b.alloc_unset(&desc)?;
            scorer.score_blocks(b, batch, rows, &pooled, &counts, widest, &mut block_scores)?;
            let mut ids = b.alloc_unset(&TensorDesc::new(DType::U32, [counts.len(), keep]))?;
            selector.select_blocks(b, batch, widest, keep, &block_scores, &counts, &mut ids)?;
            picked.push((ids, counts.len()));
        }
    }

    // Each group's ids, one after another.
    if picked.len() < 2 {
        return Ok(picked.pop().map(|(ids, _)| ids));
    }
    let ranked = picked.iter().map(|(_, rows)| rows).sum();
    let parts: Vec<_> = (picked.iter())
        .map(|(ids, rows)| CacheRows {
            buffer: ids,
            start: 0,
            rows: *rows,
        })
        .collect();
    let mut ids = b.alloc_unset(&TensorDesc::new(DType::U32, [ranked, keep]))?;
    b.copy_rows(batch, keep * DType::U32.size_bytes(), &parts, &mut ids)?;
    Ok(Some(ids))
}

/// The places each row of `sequences` reads, `[rows, index.picks()]` `u32`: its best `topk / block` of the `(p + 1) / block` complete
/// blocks it sees at place `p`, or all of them if there are no more, ascending, then its unfinished block's places through `p` if
/// `index.tail` says so, then [`UNPICKED`]. A block's score is [`RectifiedScores`]' of its pooled key, one kind of them, by
/// `f32(√dim)` taken in `f64`; the best are [`PickBest`]'s. Only rows that see more blocks than they keep are scored, as
/// [`best_blocks`] groups them. The queries are `T`, `dtype`.
pub fn pick_places<B: RectifiedScores + PickBest + ExpandBlocks + CopyRows>(
    b: &B,
    batch: &mut B::Batch,
    dtype: DType,
    index: &PooledIndex,
    queries: &B::Buffer,
    sequences: &[IndexedRows<'_, B>],
) -> Result<B::Buffer> {
    // The authors' `f32` division, by a root taken in `f64`.
    #[expect(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        reason = "rounded"
    )]
    let divisor = (index.dim as f64).sqrt() as f32;
    let scorer = Rectified {
        params: RectifiedParams {
            dtype,
            heads: index.heads,
            dim: index.dim,
            divisor,
            places: 0,
        },
        queries,
    };
    let rows = check_sequences(index, &scorer, sequences)?;
    let width = index.heads * index.dim;
    if TensorDesc::count_rows(dtype, width, queries.byte_len())? != rows {
        return Err(Error::mismatch(PickError::Queries { rows }));
    }

    let selector = Best(BlockOrder::ByPlace);
    let spans: Vec<Span> = sequences.iter().map(|s| s.span).collect();
    let mut out = b.alloc_unset(&TensorDesc::new(DType::U32, [rows, index.picks()]))?;
    batch.atomically(|batch| {
        let ids = best_blocks(b, batch, index, (&scorer, &selector), sequences)?;
        b.expand_blocks(batch, index, selector.0, &spans, ids.as_ref(), &mut out)
    })?;
    Ok(out)
}
