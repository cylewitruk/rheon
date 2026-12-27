//! Scores of an index, picks of the best, the places of picked blocks, maxima of blocks and masks of picked blocks.

use rheon_core::{
    CacheRows, DType, Profile, Result, TensorDesc,
    backend::{Backend as _, Batch as _},
};
use rheon_layers::{
    attn::{
        BlockOrder, ExpandBlocks, HeadSum, IndexScores, MaskBlocks, PickBest, PickParams, PoolKeys,
        PooledIndex, RectifiedParams, RectifiedScores, ScoreParams, ScoredRows, Span,
        check_expand_blocks, check_index_scores, check_mask_blocks, check_pick_best,
        check_pool_keys, check_rectified_scores,
    },
    base::{RowBlockMax, check_row_block_max},
};

use crate::{
    Backend, Batch, Buffer,
    attn::{Scratch, spans},
    dispatch::{Kernel, activation, dispatch, indirect, owns, read, table, word, write},
};

/// Logical query rows map to spans of keys, whatever the cache cuts.
fn scores(
    backend: &Backend,
    batch: &mut Batch,
    (queries, weights): (&CacheRows<'_, Backend>, Option<&CacheRows<'_, Backend>>),
    sequences: &[ScoredRows<'_, Backend>],
    counts: &[usize],
    out: &Buffer,
    args: &[u32],
) -> Result<()> {
    let stride = args[2] as usize * if args[0] == 0 { 4 } else { 2 };
    let mut held = Vec::new();
    // Two words per query followed by variable-length cache spans.
    let mut meta = vec![0; counts.len() * 2];
    let mut row = 0;
    for sequence in sequences {
        let first = spans(&sequence.keys, stride, &mut held, &mut meta);
        // Counts may use usize::MAX for every held key, including empty caches.
        let held_keys = sequence.keys.iter().map(|k| k.rows).sum::<usize>();
        for _ in 0..sequence.rows {
            meta[2 * row] = first as u64;
            meta[2 * row + 1] = counts[row].min(held_keys) as u64;
            row += 1;
        }
    }
    let rows = table(backend, &meta)?;
    indirect(
        backend,
        batch,
        Kernel::Index,
        counts.len() * args[3] as usize,
        0,
        &[
            write(out),
            read(queries.buffer),
            weights.and_then(|w| read(w.buffer)),
            read(&rows),
        ],
        args,
        &held,
    )
}
impl IndexScores for Backend {
    fn index_scores(
        &self,
        batch: &mut Batch,
        params: &ScoreParams,
        queries: &CacheRows<'_, Self>,
        weights: &CacheRows<'_, Self>,
        sequences: &[ScoredRows<'_, Self>],
        counts: &[usize],
        out: &mut Buffer,
    ) -> Result<()> {
        check_index_scores::<Self>(params, queries, weights, sequences, counts, out)?;
        scores(
            self,
            batch,
            (queries, Some(weights)),
            sequences,
            counts,
            out,
            &[
                activation(params.dtype)?,
                word(params.heads)?,
                word(params.dim)?,
                word(params.places)?,
                word(queries.start)?,
                word(weights.start)?,
                params.scale.to_bits(),
                params.inner.unwrap_or(1.0).to_bits(),
                u32::from(params.head_sum == HeadSum::Interleaved),
                u32::from(params.profile == Profile::Replay),
            ],
        )
    }
}
impl RectifiedScores for Backend {
    fn rectified_scores(
        &self,
        batch: &mut Batch,
        p: &RectifiedParams,
        queries: &CacheRows<'_, Self>,
        sequences: &[ScoredRows<'_, Self>],
        counts: &[usize],
        out: &mut Buffer,
    ) -> Result<()> {
        check_rectified_scores::<Self>(p, queries, sequences, counts, out)?;
        scores(
            self,
            batch,
            (queries, None),
            sequences,
            counts,
            out,
            &[
                activation(p.dtype)?,
                word(p.heads)?,
                word(p.dim)?,
                word(p.places)?,
                word(queries.start)?,
                0,
                p.divisor.to_bits(),
                1f32.to_bits(),
                0,
            ],
        )
    }
}
impl PickBest for Backend {
    fn pick_best(
        &self,
        batch: &mut Batch,
        params: &PickParams,
        scores: &Buffer,
        counts: &Buffer,
        mask: Option<&Buffer>,
        out: &mut Buffer,
    ) -> Result<()> {
        let rows = check_pick_best::<Self>(params, scores, counts, mask, out)?;
        let places = word(params.places)?;
        let keep = word(params.keep)?;
        let by_place = u32::from(params.order == BlockOrder::ByPlace);
        let rank = |batch: &mut Batch, dst: &Buffer, n, args: &[u32]| {
            dispatch(
                self,
                batch,
                Kernel::Index,
                n,
                1,
                &[write(dst), read(scores), read(counts), mask.and_then(read)],
                args,
            )
        };
        if places <= 256 || rows == 0 {
            return rank(batch, out, rows, &[places, keep, by_place, 1, places, 0]);
        }

        // Each invocation sorts a small run. At subsequent levels two runs
        // become one, dropping candidates that cannot be in the final list.
        let tile = 64;
        let runs = places.div_ceil(tile);
        let width = tile.min(keep);
        let mut levels = vec![(runs, width)];
        let mut capacity = [0usize; 2];
        while let Some(&(count, k)) = levels.last() {
            if count == 1 {
                break;
            }
            let slot = (levels.len() - 1) % 2;
            capacity[slot] = capacity[slot].max(count as usize * k as usize);
            let pairs = count.div_ceil(2);
            let limit = if pairs == 1 {
                keep
            } else {
                k.saturating_mul(2).min(keep)
            };
            levels.push((pairs, limit));
        }

        // Only the final list and original scores use global row offsets.
        let bytes = (capacity[0] + capacity[1]) * size_of::<u32>();
        let step = Scratch::rows(self.device.limits.buffer, bytes).min(rows);
        let alloc = |n| self.alloc_unset(&TensorDesc::new(DType::U32, [step, n]));
        let buffers = [alloc(capacity[0])?, alloc(capacity[1])?];
        batch.atomically(|batch| {
            for first in (0..rows).step_by(step) {
                let count = step.min(rows - first);
                let offset = word(first)?;
                rank(
                    batch,
                    &buffers[0],
                    count * runs as usize,
                    &[places, width, 0, runs, tile, offset],
                )?;
                for (level, &[(sources, k), (pairs, limit)]) in levels.array_windows().enumerate() {
                    let current = &buffers[level % 2];
                    let next: &Buffer = if pairs == 1 {
                        out
                    } else {
                        &buffers[(level + 1) % 2]
                    };
                    dispatch(
                        self,
                        batch,
                        Kernel::Index,
                        count * pairs as usize,
                        7,
                        &[write(next), read(scores), read(current)],
                        &[
                            places,
                            limit,
                            if pairs == 1 { by_place } else { 0 },
                            sources,
                            k,
                            offset,
                        ],
                    )?;
                }
            }
            Ok(())
        })
    }
}
impl ExpandBlocks for Backend {
    fn expand_blocks(
        &self,
        batch: &mut Batch,
        index: &PooledIndex,
        order: BlockOrder,
        spans: &[Span],
        ids: Option<&Buffer>,
        out: &mut Buffer,
    ) -> Result<()> {
        let rows = check_expand_blocks::<Self>(index, order, spans, ids, out)?;
        let mut metadata = Vec::with_capacity(rows * 2);
        let mut ranked = 0;
        for place in spans.iter().flat_map(|s| s.start..s.start + s.rows) {
            let slot = if index.ranks(place, order) {
                ranked += 1;
                ranked - 1
            } else {
                u64::MAX
            };
            metadata.extend([place as u64, slot]);
        }
        let positions = table(self, &metadata)?;
        dispatch(
            self,
            batch,
            Kernel::Index,
            rows,
            2,
            &[write(out), ids.and_then(read), read(&positions)],
            &[
                word(index.topk / index.block)?,
                word(index.block)?,
                word(index.picks())?,
                u32::from(index.tail),
            ],
        )
    }
}
impl MaskBlocks for Backend {
    fn mask_blocks(
        &self,
        batch: &mut Batch,
        params: &PickParams,
        block: usize,
        picks: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        let rows = check_mask_blocks::<Self>(params, block, picks, out)?;
        let blocks = params.places.div_ceil(block);
        if blocks == 0 || rows == 0 {
            return dispatch(
                self,
                batch,
                Kernel::Index,
                0,
                3,
                &[write(out), read(picks)],
                &[],
            );
        }
        let marks = self.alloc(&TensorDesc::new(DType::U32, [rows, blocks]))?;
        let args = [
            word(params.places)?,
            word(params.keep)?,
            word(blocks)?,
            word(block)?,
        ];
        batch.atomically(|batch| {
            dispatch(
                self,
                batch,
                Kernel::Index,
                rows * params.keep,
                3,
                &[write(&marks), read(picks)],
                &args,
            )?;
            dispatch(
                self,
                batch,
                Kernel::Index,
                rows * params.places,
                4,
                &[write(out), read(&marks)],
                &args,
            )
        })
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
        let rows = check_row_block_max::<Self>(width, block, x, out)?;
        let blocks = width.div_ceil(block);
        dispatch(
            self,
            batch,
            Kernel::Index,
            rows * blocks,
            5,
            &[write(out), read(x)],
            &[word(width)?, word(block)?, word(blocks)?],
        )
    }
}
impl PoolKeys for Backend {
    fn pool_keys(
        &self,
        batch: &mut Batch,
        dtype: DType,
        index: &PooledIndex,
        sequences: &[&[CacheRows<'_, Self>]],
        out: &mut Buffer,
    ) -> Result<()> {
        let blocks = check_pool_keys::<Self>(dtype, index, sequences, out)?;
        self.device.forward(Kernel::Index)?;
        owns(self, &out.0)?;
        for (keys, n) in sequences.iter().zip(&blocks) {
            if *n == 0 {
                for k in *keys {
                    owns(self, &k.buffer.0)?;
                }
            }
        }
        let mut offset = 0;
        batch.atomically(|batch| {
            for (keys, count) in sequences.iter().zip(blocks).filter(|(_, n)| *n > 0) {
                let mut held = Vec::new();
                let mut parts = Vec::new();
                spans(keys, index.dim * dtype.size_bytes(), &mut held, &mut parts);
                let cache = table(self, &parts)?;
                let n = count * index.dim;
                indirect(
                    self,
                    batch,
                    Kernel::Index,
                    n,
                    6,
                    &[write(out), read(&cache)],
                    &[
                        activation(dtype)?,
                        word(index.dim)?,
                        word(index.block)?,
                        word(offset)?,
                    ],
                    &held,
                )?;
                offset += n;
            }
            Ok(())
        })
    }
}
