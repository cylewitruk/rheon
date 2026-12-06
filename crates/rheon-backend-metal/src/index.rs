//! An index of pooled keys: the rows each row reads.

use rheon_core::{
    Batch as _, CacheRows, DType, Error, Result, TensorDesc, TensorView, backend::Backend as _,
};
use rheon_layers_attn::{
    PickBlocks, PoolKeys, PooledIndex, PooledRows, check_pick_blocks, check_pool_keys,
};

use crate::{
    Backend, Batch, Buffer,
    access::Use,
    attn::{Lane, best},
    base::{self, Launch, Scalar, constant, view},
    dispatch::{Arguments, Grid},
    kernels::{Family, Kernel},
    memory::View,
};

/// Rows whose scores are made with one read of the pooled keys.
const ROWS: usize = 8;

/// Values of queries that a threadgroup of `pooled_scores` holds.
const ASKED: usize = 4096;

/// Blocks that a threadgroup of `pooled_scores` scores.
const SCORED: usize = 32;

/// Threads that write a row's picks, and that keep a row's best blocks.
const WRITERS: usize = 1024;

/// Scores that a threadgroup of `radix_count` counts.
const CHUNK: usize = 4096;

/// Blocks that a tile's rows see at most past which they're ranked by a threshold; below, counting is faster. Both pick the same.
const BY_THRESHOLD: usize = 768;

/// Records the picks of one sequence's rows.
struct Sequence<'a> {
    backend: &'a Backend,
    index: &'a PooledIndex,
    dtype: DType,
    scalar: Scalar,
}

impl Sequence<'_> {
    /// The pooled keys of blocks `..blocks`, each run of adjacent segments as one view, with the block it starts at.
    fn runs(&self, pooled: &[CacheRows<'_, Backend>], blocks: usize) -> Vec<(View, usize, usize)> {
        let (dim, dtype) = (self.index.dim, self.dtype);
        let mut runs: Vec<(View, usize, usize)> = Vec::new();
        let mut first = 0;
        for part in pooled.iter().filter(|part| part.rows > 0) {
            let count = part.rows.min(blocks.saturating_sub(first));
            if count == 0 {
                break;
            }
            let rows = view(part.buffer).part(dtype, part.start * dim, count * dim);
            let joined = runs.last().and_then(|(last, start, held)| {
                let bytes = held * dim * dtype.size_bytes();
                last.joined(bytes, &rows, count * dim * dtype.size_bytes())
                    .map(|both| (both, *start, held + count))
            });
            match (joined, runs.last_mut()) {
                (Some(both), Some(last)) => *last = both,
                _ => runs.push((rows, first, count)),
            }
            first += count;
        }
        runs
    }

    /// Records the scores of `rows` rows of `queries`, from those at `from`, for blocks `..blocks`, into `scores`, `blocks` apart.
    ///
    /// # Safety
    ///
    /// The views must hold them.
    unsafe fn score(
        &self,
        batch: &mut Batch,
        queries: &View,
        runs: &[(View, usize, usize)],
        rows: usize,
        blocks: usize,
        scores: &View,
    ) -> Result<()> {
        let index = self.index;
        // The authors' `f32` division, by a root taken in `f64`.
        #[expect(
            clippy::cast_precision_loss,
            clippy::cast_possible_truncation,
            reason = "rounded"
        )]
        let root = (index.dim as f64).sqrt() as f32;
        for (pooled, first, count) in runs {
            // Only the blocks that the rows see.
            let count = (*count).min(blocks.saturating_sub(*first));
            if count == 0 {
                continue;
            }
            let launch = Launch {
                kernel: Kernel::new(Family::Attn, "pooled_scores", &[self.scalar.to_string()]),
                grid: Grid::Groups([count.div_ceil(SCORED), 1, 1]),
                group: [8 * SCORED, 1, 1],
            };
            let buffers = [
                (queries.clone(), Use::Read),
                (pooled.clone(), Use::Read),
                (scores.clone(), Use::Write),
            ];
            let sizes = [index.heads, index.dim, rows, blocks, *first, count].map(constant);
            let [heads, dim, rows, stride, first, count] = sizes;
            let arguments =
                Arguments::in_order(buffers, [heads?, dim?, rows?, stride?, first?, count?])
                    .constant(9, root.to_ne_bytes());
            // SAFETY: as for this function.
            unsafe { base::launch(self.backend, batch, &launch, arguments) }?;
        }
        Ok(())
    }

    /// Records the picks of the row at `place` into `out`: `kept` blocks, from `ids` if given (by place if they say so, else best
    /// first), else the first. Without ids, `other` is bound in their place, and not read.
    ///
    /// # Safety
    ///
    /// `ids` must hold `kept` ids, and `out` a row of picks.
    unsafe fn place(
        &self,
        batch: &mut Batch,
        [ids, other]: [Option<(View, bool)>; 2],
        out: View,
        place: usize,
        kept: usize,
    ) -> Result<()> {
        let index = self.index;
        let listed = ids
            .as_ref()
            .map_or(0, |(_, by_place)| 1 + usize::from(*by_place));
        let (ids, other) = (ids.map(|(ids, _)| ids), other.map(|(other, _)| other));
        let launch = Launch {
            kernel: Kernel::new(Family::Attn, "place_picks", &["uint".into()]),
            grid: Grid::Groups([1, 1, 1]),
            group: [WRITERS, 1, 1],
        };
        let bound = ids
            .or(other)
            .ok_or_else(|| Error::Shape("picks without ids".into()))?;
        let buffers = [(bound, Use::Read), (out, Use::Write)];
        // Kernels count through the place after it.
        constant(place + 1)?;
        let sizes = [
            place,
            kept,
            index.block,
            index.picks(),
            usize::from(index.tail),
            // 1 for ids best first, 2 for ids by place.
            listed,
        ];
        let [place, kept, block, picks, tail, listed] = sizes.map(constant);
        let arguments =
            Arguments::in_order(buffers, [place?, kept?, block?, picks?, tail?, listed?]);
        // SAFETY: as for this function.
        unsafe { base::launch(self.backend, batch, &launch, arguments) }
    }
}

impl Sequence<'_> {
    /// Records, for each of `ranking`'s rows of `scores` (row and blocks it sees), the ids of its best `keep` blocks, by place, into its
    /// row of `ids`, by a radix select over the scores' keys. Rows of scores and of ids are `strides` apart.
    ///
    /// # Safety
    ///
    /// Each row of `scores` must hold a score per block it sees, and of `ids` room for `keep`.
    unsafe fn select(
        &self,
        batch: &mut Batch,
        [scores, ids]: [&Buffer; 2],
        ranking: &[(usize, usize)],
        keep: usize,
        [stride, kept]: [usize; 2],
    ) -> Result<()> {
        let rows = ranking.len();
        let words =
            |values: Vec<u32>| -> Vec<u8> { values.iter().flat_map(|w| w.to_ne_bytes()).collect() };
        let mut start = Vec::with_capacity(4 * rows);
        let word = |v: usize| {
            u32::try_from(v).map_err(|_| Error::Unsupported("more than 2^32 blocks, on Metal"))
        };
        for &(row, seen) in ranking {
            start.extend([0, word(keep)?, word(seen)?, word(row)?]);
        }
        let state = self.backend.upload(&TensorView::new(
            TensorDesc::new(DType::U32, [rows, 4]),
            &words(start),
        )?)?;
        let counts = self
            .backend
            .alloc(&TensorDesc::new(DType::U32, [rows, 256]))?;
        let most = ranking.iter().map(|&(_, seen)| seen).max().unwrap_or(0);
        let chunks = most.div_ceil(CHUNK);
        let kernel = |name| Kernel::new(Family::Attn, name, &["float".into()]);
        for shift in [24, 16, 8, 0] {
            let count = Launch {
                kernel: kernel("radix_count"),
                grid: Grid::Groups([chunks, rows, 1]),
                group: [256, 1, 1],
            };
            let buffers = [
                (view(scores), Use::Read),
                (view(&state), Use::Read),
                (view(&counts), Use::Write),
            ];
            let arguments =
                Arguments::in_order(buffers, [constant(stride)?, shift, constant(CHUNK)?]);
            // SAFETY: as for this function; each row's counts are its own 256 words.
            unsafe { base::launch(self.backend, batch, &count, arguments) }?;
            let pick = Launch {
                kernel: kernel("radix_pick"),
                grid: Grid::Groups([rows, 1, 1]),
                group: [1, 1, 1],
            };
            let arguments = Arguments::default()
                .buffer(1, view(&state), Use::Write)
                .buffer(2, view(&counts), Use::Write)
                .constant(4, shift.to_ne_bytes());
            // SAFETY: as above.
            unsafe { base::launch(self.backend, batch, &pick, arguments) }?;
        }
        let keep = Launch {
            kernel: kernel("radix_keep"),
            grid: Grid::Groups([rows, 1, 1]),
            group: [WRITERS, 1, 1],
        };
        let buffers = [
            (view(scores), Use::Read),
            (view(&state), Use::Read),
            (view(ids), Use::Write),
        ];
        let arguments = Arguments::in_order(buffers, [constant(stride)?, constant(kept)?]);
        // SAFETY: as for this function; each row writes `keep` ids into its own row.
        unsafe { base::launch(self.backend, batch, &keep, arguments) }
    }

    /// Records the picks of `rows` rows of a sequence from place `first` on: queries from row `at` of `queries`, picks to row `at` of
    /// `out`. Rows that see more blocks than they keep score them, from `runs`, as far as the tile's last row sees.
    ///
    /// # Safety
    ///
    /// The buffers must hold the rows, and the runs the blocks they see.
    unsafe fn tile(
        &self,
        batch: &mut Batch,
        queries: &Buffer,
        runs: &[(View, usize, usize)],
        out: &Buffer,
        [at, first, rows]: [usize; 3],
    ) -> Result<()> {
        let index = self.index;
        let most = (first + rows) / index.block;
        let (width, picks) = (index.heads * index.dim, index.picks());
        let keep = index.topk / index.block;
        let seen = |r: usize| (first + r + 1) / index.block;
        let ranks = |r: &usize| keep > 0 && seen(*r) > keep;
        let mut lists = vec![None; rows];
        if (0..rows).any(|r| ranks(&r)) {
            let values = |dtype, width| self.backend.alloc(&TensorDesc::new(dtype, [rows, width]));
            let scores = values(DType::F32, most)?;
            let asked = view(queries).part(self.dtype, at * width, rows * width);
            // SAFETY: as for this function, and the scores hold a row of `most` each.
            unsafe { self.score(batch, &asked, runs, rows, most, &view(&scores)) }?;
            let ranking: Vec<_> = (0..rows).filter(ranks).map(|r| (r, seen(r))).collect();
            let part = |buffer: &Buffer, r: usize, dtype, width| {
                view(buffer).part(dtype, r * width, width)
            };
            if most > BY_THRESHOLD {
                let ids = values(DType::U32, keep)?;
                // SAFETY: each row's scores hold a score per block it sees, and its ids room for `keep`.
                unsafe { self.select(batch, [&scores, &ids], &ranking, keep, [most, keep]) }?;
                for &(r, _) in &ranking {
                    lists[r] = Some((part(&ids, r, DType::U32, keep), true));
                }
            } else {
                let (ids, more) = (values(DType::U32, most)?, values(DType::U32, most)?);
                let lanes: Vec<_> = ranking
                    .iter()
                    .map(|&(r, seen)| {
                        let ids = [
                            part(&ids, r, DType::U32, most),
                            part(&more, r, DType::U32, most),
                        ];
                        let scores = part(&scores, r, DType::F32, most);
                        ([seen, keep], Lane { scores, ids })
                    })
                    .collect();
                let ranked: Vec<_> = lanes.iter().map(|(sizes, lane)| (*sizes, lane)).collect();
                // SAFETY: each lane holds a score per block it sees, and room for as many ids.
                let best = unsafe { best(self.backend, batch, Scalar::F32, &ranked) }?;
                for (&(r, _), list) in ranking.iter().zip(best) {
                    lists[r] = Some((list, false));
                }
            }
        }
        for (r, ids) in lists.into_iter().enumerate() {
            let kept = if ids.is_some() {
                keep
            } else {
                seen(r).min(keep)
            };
            let row = view(out).part(DType::U32, (at + r) * picks, picks);
            // SAFETY: the ids hold the row's best, and the row its picks.
            unsafe {
                self.place(
                    batch,
                    [ids, Some((view(queries), false))],
                    row,
                    first + r,
                    kept,
                )
            }?;
        }
        Ok(())
    }
}

impl PickBlocks for Backend {
    fn pick_blocks(
        &self,
        batch: &mut Batch,
        dtype: DType,
        index: &PooledIndex,
        queries: &Buffer,
        sequences: &[PooledRows<'_, Self>],
        out: &mut Buffer,
    ) -> Result<()> {
        check_pick_blocks::<Self>(dtype, index, queries, sequences, out)?;
        let sequence = Sequence {
            backend: self,
            index,
            dtype,
            scalar: Scalar::new(dtype)?,
        };
        let per = (ASKED / (index.heads * index.dim)).min(ROWS);
        if per == 0 {
            return Err(Error::Unsupported(
                "index queries of more than 4,096 values, on Metal",
            ));
        }
        batch.atomically(|batch| {
            let mut at = 0;
            for s in sequences {
                let most = (s.start + s.rows) / index.block;
                let runs = sequence.runs(&s.pooled, most);
                for tile in (0..s.rows).step_by(per) {
                    let sizes = [at + tile, s.start + tile, per.min(s.rows - tile)];
                    // SAFETY: the checked sizes say that the buffers hold the rows, and the runs the blocks.
                    unsafe { sequence.tile(batch, queries, &runs, out, sizes) }?;
                }
                at += s.rows;
            }
            Ok(())
        })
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
        let scalar = Scalar::new(dtype)?;
        let blocks = check_pool_keys::<Self>(dtype, index, sequences, out)?;
        let (dim, block) = (index.dim, index.block);
        let mut first = 0;
        for (rows, blocks) in sequences
            .iter()
            .zip(blocks)
            .filter(|(_, blocks)| *blocks > 0)
        {
            // The rows of its complete blocks.
            let mut left = blocks * block;
            let parts: Vec<(View, usize)> = rows
                .iter()
                .map(|part| {
                    let taken = part.rows.min(left);
                    left -= taken;
                    (view(part.buffer).skip(dtype, part.start * dim), taken)
                })
                .collect();
            // SAFETY: the rows are checked.
            let keys = unsafe { base::together(self, batch, dtype, dim, &parts) }?;
            let launch = Launch {
                kernel: Kernel::new(Family::Attn, "mean_blocks", &[scalar.to_string()]),
                grid: Grid::Threads([dim, blocks, 1]),
                group: [dim.min(32), 1, 1],
            };
            let buffers = [
                (keys, Use::Read),
                (view(out).part(dtype, first * dim, blocks * dim), Use::Write),
            ];
            let arguments = Arguments::in_order(buffers, [constant(dim)?, constant(block)?]);
            // SAFETY: the keys hold the blocks' rows, `out` their means, and the kernel writes `out` alone.
            unsafe { base::launch(self, batch, &launch, arguments) }?;
            first += blocks;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use rheon_core::{Backend as _, Completion as _, DType, Queue as _, TensorDesc, TensorView};
    use rheon_layers_attn::{BlockOrder, PooledIndex, best_blocks};

    use super::{Backend, Scalar, Sequence};

    /// Each row's best `keep` blocks by place, as `select` picks them from `rows` of scores.
    fn selected(backend: &Backend, rows: &[Vec<f32>], keep: usize) -> Vec<Vec<u32>> {
        let most = rows.iter().map(Vec::len).max().unwrap();
        let mut all = vec![0.0_f32; rows.len() * most];
        for (r, row) in rows.iter().enumerate() {
            all[r * most..r * most + row.len()].copy_from_slice(row);
        }
        let bytes: Vec<u8> = all.iter().flat_map(|v| v.to_le_bytes()).collect();
        let desc = TensorDesc::new(DType::F32, [rows.len(), most]);
        let scores = backend
            .upload(&TensorView::new(desc, &bytes).unwrap())
            .unwrap();
        let ids = backend
            .alloc(&TensorDesc::new(DType::U32, [rows.len(), keep]))
            .unwrap();
        let index = PooledIndex {
            heads: 1,
            dim: 1,
            topk: keep,
            block: 1,
            tail: false,
        };
        let sequence = Sequence {
            backend,
            index: &index,
            dtype: DType::F32,
            scalar: Scalar::F32,
        };
        let ranking: Vec<_> = rows
            .iter()
            .enumerate()
            .map(|(r, row)| (r, row.len()))
            .collect();
        let queue = backend.new_queue().unwrap();
        let mut batch = queue.batch();
        // SAFETY: each row of scores holds a score per block it sees, and of ids room for `keep`.
        unsafe { sequence.select(&mut batch, [&scores, &ids], &ranking, keep, [most, keep]) }
            .unwrap();
        queue.commit(batch).wait_host().unwrap();
        let words: Vec<u32> = ids
            .to_bytes()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| u32::from_le_bytes(*w))
            .collect();
        words.chunks_exact(keep).map(<[u32]>::to_vec).collect()
    }

    /// The same, as `best_blocks` picks them.
    fn best(rows: &[Vec<f32>], keep: usize) -> Vec<Vec<u32>> {
        rows.iter()
            .map(|row| {
                let (mut scratch, mut out) = (Vec::new(), Vec::new());
                best_blocks(
                    row.len(),
                    keep,
                    BlockOrder::ByPlace,
                    |b| row[b],
                    &mut scratch,
                    &mut out,
                );
                out.iter().map(|&b| u32::try_from(b).unwrap()).collect()
            })
            .collect()
    }

    #[test]
    #[expect(clippy::cast_precision_loss, reason = "small values")]
    fn a_threshold_picks_what_best_blocks_picks_from_the_same_scores() {
        let keep = 64;
        // Fewer positives than kept, then both zeros straddling the cut, negatives and NaN.
        let zeros: Vec<f32> = (0..10_000)
            .map(|b| match b % 9 {
                _ if b % 250 == 0 => 1.0 + (b / 250) as f32,
                0 | 4 => 0.0,
                1 | 7 => -0.0,
                2 => -3.0,
                3 => f32::NAN,
                _ => -1.0 - (b % 5) as f32,
            })
            .collect();
        // Fewer numbers than kept: some NaN are kept, lowest first.
        let nan: Vec<f32> = (0..5_000)
            .map(|b| if b % 160 == 3 { b as f32 } else { f32::NAN })
            .collect();
        // Ties at the best across the first chunk's end, and at the cut everywhere.
        let ties: Vec<f32> = (0..9_000)
            .map(|b| {
                if (4090..4100).contains(&b) {
                    9.0
                } else {
                    [2.0, 5.0, 2.0, -1.0][b % 4]
                }
            })
            .collect();
        let rows = [zeros, nan, ties];
        let backend = Backend::new().unwrap();
        assert_eq!(selected(&backend, &rows, keep), best(&rows, keep));
    }
}
