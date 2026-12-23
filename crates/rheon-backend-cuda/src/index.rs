//! Scores of an index, picks of the best, the places of picked blocks, maxima of blocks and masks of picked blocks.

use std::sync::Arc;

use rheon_core::{CacheRows, DType, Profile, Result, TensorDesc, backend::Backend as _};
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
    Backend, Batch, Buffer, Candidate,
    attn::{Part, adjacent, parts},
    base::{Element, Family, kernel, launch_over, launch_warps, record, u64_of},
    kernels::{Arg, Launch},
    tables::table,
};

const INDEX_SCORES: Family = Family::new("index_scores_f32", "index_scores_bf16");

/// Threads of a block of `pick_best`, which picks a row's best.
const PICKERS: u32 = 1024;

/// A row of `expand_blocks` that doesn't rank.
const ALL_ROWS: u64 = u64::MAX;

/// Keys' rows of one sequence, each run of adjacent ones as the address of its first row, what else it reads there, and its rows.
fn runs(keys: &[CacheRows<'_, Backend>], width: usize) -> Vec<(Arg, Vec<Arg>, usize)> {
    let mut runs: Vec<Vec<Part<'_>>> = Vec::new();
    for part in parts(keys).into_iter().filter(|p| p.rows > 0) {
        match runs.last_mut() {
            Some(run) if run.last().is_some_and(|&last| adjacent(last, part, width)) => {
                run.push(part);
            }
            _ => runs.push(vec![part]),
        }
    }
    (runs.iter())
        .map(|run| {
            let first = &run[0];
            let held = run[1..]
                .iter()
                .map(|p| Arg::Held(Arc::clone(&p.buffer.0)))
                .collect();
            let at = Arg::At(Arc::clone(&first.buffer.0), first.start * width);
            (at, held, run.iter().map(|p| p.rows).sum())
        })
        .collect()
}

/// Its sums in the CPU's order, one thread or warp per row and key, with contraction off: the CPU's bytes, in both profiles. Every
/// [`DotOrder`](rheon_layers::attn::DotOrder) adds as `Sequential`; interleaved heads use a warp.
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
        let lanes = params.head_sum == HeadSum::Interleaved;
        let t = Element::new(params.dtype)?;
        let replay = u32::from(params.profile == Profile::Replay);
        let size = params.dtype.size_bytes();
        let width = params.dim * size;
        let [queries, weights] = [
            (queries, params.heads * width),
            (weights, params.heads * size),
        ]
        .map(|(rows, bytes)| Arg::At(Arc::clone(&rows.buffer.0), rows.start * bytes));
        let counts = table(self, &counts.iter().map(|&n| u64_of(n)).collect::<Vec<_>>())?;
        let mut launches = Vec::new();
        let mut row = 0;
        for s in sequences.iter().filter(|s| s.rows > 0) {
            let mut first = 0;
            for (keys, held, count) in runs(&s.keys, width) {
                // No row scores keys past its places, which may be fewer than the keys.
                let count = count.min(params.places - first);
                if count == 0 {
                    break;
                }
                let mut args = vec![
                    queries.clone(),
                    weights.clone(),
                    keys,
                    Arg::Out(Arc::clone(&out.0)),
                    Arg::In(Arc::clone(&counts.0)),
                ];
                let sizes = [row, s.rows, count, params.heads, params.dim];
                args.extend(sizes.map(|n| Arg::U64(u64_of(n))));
                args.extend([params.places, first].map(|n| Arg::U64(u64_of(n))));
                let inner = params.inner.unwrap_or(1.0);
                args.extend([Arg::F32(params.scale), Arg::F32(inner), Arg::U32(replay)]);
                args.extend(held);
                let n = s.rows * count;
                launches.push(if lanes || self.candidate == Candidate::Index {
                    args.push(Arg::U32(u32::from(lanes)));
                    let family = Family::new("warp_index_f32", "warp_index_bf16");
                    // A grid-stride loop covers long prompts beyond one grid.
                    let blocks = n.min(self.device.max_grid() as usize);
                    launch_warps(self, t, family, blocks, args)?
                } else {
                    launch_over(self, t, INDEX_SCORES, n, args)?
                });
                first += count;
            }
            if first < params.places {
                let past = params.places - first;
                let mut args = vec![Arg::Out(Arc::clone(&out.0))];
                let sizes = [row, s.rows, past, params.places, first];
                args.extend(sizes.map(|n| Arg::U64(u64_of(n))));
                let function = kernel(self, "scores_past")?;
                launches.push(Launch::over(
                    &self.device,
                    function,
                    u64_of(s.rows * past),
                    args,
                )?);
            }
            row += s.rows;
        }
        for launch in launches {
            record(batch, launch);
        }
        Ok(())
    }
}

/// By place, a block a row: a radix select of the `keep`-th best key, then the places it keeps in order. By score, a thread a row, which
/// inserts each place into its list. The CPU's picks.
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
        let mut args = vec![
            Arg::In(Arc::clone(&scores.0)),
            Arg::In(Arc::clone(&counts.0)),
            mask.map_or(Arg::Null, |mask| Arg::In(Arc::clone(&mask.0))),
            Arg::Out(Arc::clone(&out.0)),
        ];
        let launch = match params.order {
            BlockOrder::ByPlace => {
                args.extend([params.places, params.keep].map(|n| Arg::U64(u64_of(n))));
                let function = kernel(self, "pick_best")?;
                Launch::blocks(&self.device, function, u64_of(rows), PICKERS, args)?
            }
            BlockOrder::ByScore => {
                args.extend([rows, params.places, params.keep].map(|n| Arg::U64(u64_of(n))));
                let function = kernel(self, "pick_ranked")?;
                Launch::over(&self.device, function, u64_of(rows), args)?
            }
        };
        record(batch, launch);
        Ok(())
    }
}

/// A thread a row, which writes its places in order.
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
        if rows == 0 {
            return Ok(());
        }
        // Each row's place, and its row of ids if it ranks.
        let (mut places, mut slots) = (Vec::with_capacity(rows), Vec::with_capacity(rows));
        let mut ranked = 0;
        for place in spans.iter().flat_map(|s| s.start..s.start + s.rows) {
            places.push(u64_of(place));
            if index.ranks(place, order) {
                slots.push(u64_of(ranked));
                ranked += 1;
            } else {
                slots.push(ALL_ROWS);
            }
        }
        let args = vec![
            ids.map_or(Arg::Null, |ids| Arg::In(Arc::clone(&ids.0))),
            Arg::In(table(self, &places)?.0),
            Arg::In(table(self, &slots)?.0),
            Arg::Out(Arc::clone(&out.0)),
            Arg::U64(u64_of(rows)),
            Arg::U64(u64_of(index.topk / index.block)),
            Arg::U64(u64_of(index.block)),
            Arg::U64(u64_of(index.picks())),
            Arg::U32(u32::from(index.tail)),
        ];
        let function = kernel(self, "expand_blocks")?;
        record(
            batch,
            Launch::over(&self.device, function, u64_of(rows), args)?,
        );
        Ok(())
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
        if rows == 0 || blocks == 0 {
            return Ok(());
        }
        // Zeros, as allocated.
        let marks = self.alloc(&TensorDesc::new(DType::U32, [rows, blocks]))?;
        let mut args = vec![
            Arg::In(Arc::clone(&picks.0)),
            Arg::Out(Arc::clone(&marks.0)),
        ];
        args.extend([rows, params.keep, blocks].map(|n| Arg::U64(u64_of(n))));
        let mark = Launch::over(
            &self.device,
            kernel(self, "mask_mark")?,
            u64_of(rows * params.keep),
            args,
        )?;
        let mut args = vec![Arg::In(marks.0), Arg::Out(Arc::clone(&out.0))];
        args.extend([rows, params.places, blocks, block].map(|n| Arg::U64(u64_of(n))));
        let places = Launch::over(
            &self.device,
            kernel(self, "mask_places")?,
            u64_of(rows * params.places),
            args,
        )?;
        record(batch, mark);
        record(batch, places);
        Ok(())
    }
}

/// A thread a block, by the values' bits: the CPU's bytes.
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
        let mut args = vec![Arg::In(Arc::clone(&x.0)), Arg::Out(Arc::clone(&out.0))];
        args.extend([rows, width, block, blocks].map(|n| Arg::U64(u64_of(n))));
        let launch = Launch::over(
            &self.device,
            kernel(self, "row_block_max")?,
            u64_of(rows * blocks),
            args,
        )?;
        record(batch, launch);
        Ok(())
    }
}

/// Addresses of the requested prefix of segmented key rows, with queue dependencies for indirect reads.
fn key_rows(
    backend: &Backend,
    keys: &[CacheRows<'_, Backend>],
    width: usize,
    count: usize,
) -> Result<Vec<Arg>> {
    let mut addresses = Vec::with_capacity(count);
    let mut args = Vec::new();
    for k in keys {
        if addresses.len() == count {
            break;
        }
        let take = k.rows.min(count - addresses.len());
        args.push(Arg::Held(Arc::clone(&k.buffer.0)));
        addresses.extend((0..take).map(|i| k.buffer.0.address() + u64_of((k.start + i) * width)));
    }
    args.push(Arg::input(&table(backend, &addresses)?));
    Ok(args)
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
        let t = Element::new(dtype)?;
        let family = Family::new("pool_keys_f32", "pool_keys_bf16");
        let mut launches = Vec::new();
        let mut offset = 0;
        for (keys, count) in sequences.iter().zip(blocks).filter(|(_, count)| *count > 0) {
            let n = count * index.dim;
            let mut args = key_rows(
                self,
                keys,
                index.dim * dtype.size_bytes(),
                count * index.block,
            )?;
            args.push(Arg::output(out).shifted(offset));
            args.extend([n, index.dim, index.block].map(|v| Arg::U64(u64_of(v))));
            launches.push(launch_over(self, t, family, n, args)?);
            offset += n * dtype.size_bytes();
        }
        for launch in launches {
            record(batch, launch);
        }
        Ok(())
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
        let t = Element::new(p.dtype)?;
        let family = Family::new("rectified_f32", "rectified_bf16");
        let width = p.dim * p.dtype.size_bytes();
        let sizes = table(
            self,
            &counts.iter().copied().map(u64_of).collect::<Vec<_>>(),
        )?;
        let mut launches = Vec::new();
        let mut row = 0;
        for s in sequences {
            let count = counts[row..row + s.rows].iter().copied().max().unwrap_or(0);
            let mut args = key_rows(self, &s.keys, width, count)?;
            args.extend([
                Arg::input(queries.buffer).shifted(queries.start * p.heads * width),
                Arg::input(&sizes),
                Arg::output(out),
            ]);
            args.extend([row, s.rows, p.places, p.heads, p.dim].map(|v| Arg::U64(u64_of(v))));
            args.push(Arg::F32(p.divisor));
            launches.push(launch_over(self, t, family, s.rows * p.places, args)?);
            row += s.rows;
        }
        for launch in launches {
            record(batch, launch);
        }
        Ok(())
    }
}
