//! An index of pooled keys: their scores, each row's best, and the places each row reads.

use rheon_core::{
    Batch as _, CacheRows, DType, Error, Profile, Result, TensorDesc, backend::Backend as _,
};
use rheon_layers::attn::{
    ExpandBlocks, IndexScores, MaskBlocks, PickBest, PickParams, PoolKeys, PooledIndex,
    RectifiedParams, RectifiedScores, ScoreParams, ScoredRows, Span, check_expand_blocks,
    check_index_scores, check_mask_blocks, check_pick_best, check_pool_keys,
    check_rectified_scores,
};

use crate::{
    Backend, Batch, Buffer,
    access::Use,
    base::{self, Launch, Scalar, constant, view},
    dispatch::{Arguments, Grid},
    kernels::{Family, Kernel},
    memory::View,
};

/// Rows whose scores are made with one read of the keys.
const ROWS: usize = 8;

/// Values of queries that a threadgroup of `pooled_scores` holds.
const ASKED: usize = 4096;

/// Keys that a threadgroup of `pooled_scores` scores.
const SCORED: usize = 32;

/// Threads that write a row's places, and that keep a row's best.
const WRITERS: usize = 1024;

/// Scores that a threadgroup of `radix_count` counts.
const CHUNK: usize = 4096;

/// Places of a row past which a call of many rows finds its best by a threshold; up to it, by counting. Both pick the same.
const BY_THRESHOLD: usize = 768;

/// Rows of a call up to which its rows count up to a threadgroup's places, [`WRITERS`].
const FEW_ROWS: usize = 16;

/// The keys `..count` of `keys`, each run of adjacent segments as one view, with the key it starts at.
fn runs(
    keys: &[CacheRows<'_, Backend>],
    dtype: DType,
    dim: usize,
    count: usize,
) -> Vec<(View, usize, usize)> {
    let mut runs: Vec<(View, usize, usize)> = Vec::new();
    let mut first = 0;
    for part in keys.iter().filter(|part| part.rows > 0) {
        let taken = part.rows.min(count.saturating_sub(first));
        if taken == 0 {
            break;
        }
        let rows = view(part.buffer).part(dtype, part.start * dim, taken * dim);
        let joined = runs.last().and_then(|(last, start, held)| {
            let bytes = held * dim * dtype.size_bytes();
            last.joined(bytes, &rows, taken * dim * dtype.size_bytes())
                .map(|both| (both, *start, held + taken))
        });
        match (joined, runs.last_mut()) {
            (Some(both), Some(last)) => *last = both,
            _ => runs.push((rows, first, taken)),
        }
        first += taken;
    }
    runs
}

/// Records the scores of `rows` rows of `queries` for keys `..keys` of `runs`, into `scores`, rows `stride` apart.
///
/// # Safety
///
/// The views must hold them.
unsafe fn score(
    backend: &Backend,
    batch: &mut Batch,
    (params, scalar): (&RectifiedParams, Scalar),
    (queries, runs): (&View, &[(View, usize, usize)]),
    [rows, keys, stride]: [usize; 3],
    scores: &View,
) -> Result<()> {
    for (pooled, first, count) in runs {
        let count = (*count).min(keys.saturating_sub(*first));
        if count == 0 {
            continue;
        }
        let launch = Launch {
            kernel: Kernel::new(Family::Attn, "pooled_scores", &[scalar.to_string()]),
            grid: Grid::Groups([count.div_ceil(SCORED), 1, 1]),
            group: [8 * SCORED, 1, 1],
        };
        let buffers = [
            (queries.clone(), Use::Read),
            (pooled.clone(), Use::Read),
            (scores.clone(), Use::Write),
        ];
        let sizes = [params.heads, params.dim, rows, stride, *first, count].map(constant);
        let [heads, dim, rows, stride, first, count] = sizes;
        let arguments =
            Arguments::in_order(buffers, [heads?, dim?, rows?, stride?, first?, count?])
                .constant(9, params.divisor.to_ne_bytes());
        // SAFETY: as for this function.
        unsafe { base::launch(backend, batch, &launch, arguments) }?;
    }
    Ok(())
}

impl RectifiedScores for Backend {
    fn rectified_scores(
        &self,
        batch: &mut Batch,
        params: &RectifiedParams,
        queries: &CacheRows<'_, Self>,
        sequences: &[ScoredRows<'_, Self>],
        counts: &[usize],
        out: &mut Buffer,
    ) -> Result<()> {
        check_rectified_scores::<Self>(params, queries, sequences, counts, out)?;
        let scalar = Scalar::new(params.dtype)?;
        let width = params.heads * params.dim;
        let per = (ASKED / width).min(ROWS);
        if per == 0 {
            return Err(Error::Unsupported(
                "index queries of more than 4,096 values, on Metal",
            ));
        }
        batch.atomically(|batch| {
            let mut at = 0;
            for s in sequences {
                let held: usize = s.keys.iter().map(|k| k.rows).sum();
                let most = counts[at..at + s.rows].iter().copied().max().unwrap_or(0);
                let runs = runs(&s.keys, params.dtype, params.dim, most.min(held));
                for tile in (0..s.rows).step_by(per) {
                    let rows = per.min(s.rows - tile);
                    let first = at + tile;
                    // Each tile through the most keys any of its rows scores.
                    let keys = counts[first..first + rows]
                        .iter()
                        .copied()
                        .max()
                        .unwrap_or(0);
                    let keys = keys.min(held);
                    if keys == 0 {
                        continue;
                    }
                    let asked = view(queries.buffer).part(
                        params.dtype,
                        (queries.start + first) * width,
                        rows * width,
                    );
                    let scores =
                        view(out).part(DType::F32, first * params.places, rows * params.places);
                    let sizes = [rows, keys, params.places];
                    // SAFETY: the checked sizes say that the buffers hold the rows, and the runs the keys.
                    unsafe {
                        score(
                            self,
                            batch,
                            (params, scalar),
                            (&asked, &runs),
                            sizes,
                            &scores,
                        )
                    }?;
                }
                at += s.rows;
            }
            Ok(())
        })
    }
}

/// Keys that a threadgroup of `index_scores` scores.
const KEYED: usize = 32;

/// The widest heads whose keys `index_scores` holds in its lanes.
const HELD: usize = 256;

/// Records [`IndexScores::index_scores`]: a threadgroup scores 32 keys of a row, a launch a run of a sequence's keys for all its rows.
fn scores_of(
    backend: &Backend,
    batch: &mut Batch,
    params: &ScoreParams,
    [queries, weights]: [&Buffer; 2],
    sequences: &[ScoredRows<'_, Backend>],
    out: &mut Buffer,
) -> Result<()> {
    check_index_scores::<Backend>(params, queries, weights, sequences, out)?;
    let scalar = Scalar::new(params.dtype)?;
    let (heads, dim, places) = (params.heads, params.dim, params.places);
    let replay = (params.profile == Profile::Replay).to_string();
    // Products of `f32` values aren't exact, so only the lanes add them as the CPU does.
    let tiled = params.dtype != DType::F32
        && heads.is_multiple_of(8)
        && dim.is_multiple_of(8)
        && dim <= HELD
        && base::tiles(backend)?;
    let scale = params.scale.to_ne_bytes();
    let width = heads * dim;
    batch.atomically(|batch| {
        let mut at = 0;
        for s in sequences {
            let runs = runs(&s.keys, params.dtype, dim, usize::MAX);
            let held: usize = runs.iter().map(|(_, _, n)| n).sum();
            // A launch a run, of all the sequence's rows.
            let (rows, row) = (s.rows, at);
            let asked = view(queries).part(params.dtype, row * width, rows * width);
            let weighed = view(weights).part(params.dtype, row * heads, rows * heads);
            let scores = view(out).part(DType::F32, row * places, rows * places);
            for (keys, first, count) in runs.iter().filter(|_| rows > 0) {
                let buffers = [
                    (asked.clone(), Use::Read),
                    (weighed.clone(), Use::Read),
                    (keys.clone(), Use::Read),
                    (scores.clone(), Use::Write),
                ];
                let (launch, arguments) = if tiled {
                    let kernel = Kernel::new(
                        Family::Attn,
                        "index_scores",
                        &[scalar.to_string(), dim.to_string(), replay.clone()],
                    );
                    let launch = Launch {
                        kernel,
                        grid: Grid::Groups([count.div_ceil(KEYED), rows, 1]),
                        group: [4 * 32, 1, 1],
                    };
                    let sizes = [heads, places, *first, *count].map(constant);
                    let [heads, stride, first, count] = sizes;
                    let arguments = Arguments::in_order(buffers, [heads?, stride?, first?, count?])
                        .constant(8, scale);
                    (launch, arguments)
                } else {
                    let kernel = Kernel::new(
                        Family::Attn,
                        "index_scores_lanes",
                        &[scalar.to_string(), replay.clone()],
                    );
                    let launch = Launch {
                        kernel,
                        grid: Grid::Threads([*count, rows, 1]),
                        group: [(*count).min(256), 1, 1],
                    };
                    let sizes = [heads, dim, places, *first].map(constant);
                    let [heads, dim, stride, first] = sizes;
                    let arguments = Arguments::in_order(buffers, [heads?, dim?, stride?, first?])
                        .constant(8, scale);
                    (launch, arguments)
                };
                // SAFETY: the checked sizes say that the views hold the rows, their scores and the run's keys.
                unsafe { base::launch(backend, batch, &launch, arguments) }?;
            }
            if held < places && s.rows > 0 {
                let launch = Launch {
                    kernel: Kernel::new(Family::Attn, "scores_past", &["float".into()]),
                    grid: Grid::Threads([places - held, s.rows, 1]),
                    group: [(places - held).min(256), 1, 1],
                };
                let scores = view(out).part(DType::F32, at * places, s.rows * places);
                let arguments = Arguments::in_order(
                    [(scores, Use::Write)],
                    [constant(places)?, constant(held)?],
                );
                // SAFETY: as above; the places past the sequence's keys of its rows.
                unsafe { base::launch(backend, batch, &launch, arguments) }?;
            }
            at += s.rows;
        }
        Ok(())
    })
}

impl IndexScores for Backend {
    fn index_scores(
        &self,
        batch: &mut Batch,
        params: &ScoreParams,
        queries: &Buffer,
        weights: &Buffer,
        sequences: &[ScoredRows<'_, Self>],
        out: &mut Buffer,
    ) -> Result<()> {
        scores_of(self, batch, params, [queries, weights], sequences, out)
    }
}

/// Records each row's best `keep` of its first `counts` of `places` scores, ascending, then unpicked, by a radix select over the
/// scores' keys.
///
/// # Safety
///
/// The buffers must hold `rows` rows of scores, counts and picks.
unsafe fn select(
    backend: &Backend,
    batch: &mut Batch,
    [scores, counts, out]: [&Buffer; 3],
    mask: Option<&Buffer>,
    rows: usize,
    PickParams { places, keep }: PickParams,
) -> Result<()> {
    let masked = mask.is_some().to_string();
    let kernel = |name, kind: &str| Kernel::new(Family::Attn, name, &[kind.into(), masked.clone()]);
    // Without a mask, the kernels read none: the scores stand in for it.
    let mask = view(mask.unwrap_or(scores));
    let state = backend.alloc(&TensorDesc::new(DType::U32, [rows, 4]))?;
    // Zeros, as each pass leaves them.
    let bins = backend.alloc(&TensorDesc::new(DType::U32, [rows, 256]))?;
    let start = Launch {
        kernel: kernel("radix_start", "uint"),
        grid: Grid::Groups([rows, 1, 1]),
        group: [keep.min(WRITERS), 1, 1],
    };
    let buffers = [
        (view(counts), Use::Read),
        (view(&state), Use::Write),
        (view(out), Use::Write),
    ];
    let arguments = Arguments::in_order(buffers, [constant(places)?, constant(keep)?]);
    // SAFETY: as for this function.
    unsafe { base::launch(backend, batch, &start, arguments) }?;
    for shift in [24, 16, 8, 0] {
        let count = Launch {
            kernel: kernel("radix_count", "float"),
            grid: Grid::Groups([places.div_ceil(CHUNK), rows, 1]),
            group: [256, 1, 1],
        };
        let buffers = [
            (view(scores), Use::Read),
            (view(&state), Use::Read),
            (view(&bins), Use::Write),
        ];
        let arguments = Arguments::in_order(buffers, [constant(places)?, shift, constant(CHUNK)?])
            .buffer(6, mask.clone(), Use::Read);
        // SAFETY: as for this function; each row's bins are its own 256 words.
        unsafe { base::launch(backend, batch, &count, arguments) }?;
        let pick = Launch {
            kernel: kernel("radix_pick", "float"),
            grid: Grid::Groups([rows, 1, 1]),
            group: [1, 1, 1],
        };
        let arguments = Arguments::default()
            .buffer(1, view(&state), Use::Write)
            .buffer(2, view(&bins), Use::Write)
            .constant(4, shift.to_ne_bytes());
        // SAFETY: as above.
        unsafe { base::launch(backend, batch, &pick, arguments) }?;
    }
    let kept = Launch {
        kernel: kernel("radix_keep", "float"),
        grid: Grid::Groups([rows, 1, 1]),
        group: [WRITERS, 1, 1],
    };
    let buffers = [
        (view(scores), Use::Read),
        (view(&state), Use::Read),
        (view(out), Use::Write),
    ];
    let arguments = Arguments::in_order(buffers, [constant(places)?, constant(keep)?]).buffer(
        5,
        mask,
        Use::Read,
    );
    // SAFETY: as for this function; each row writes its ids into its own row.
    unsafe { base::launch(backend, batch, &kept, arguments) }
}

/// How [`PickBest`] finds a row's best: by counting, a thread a place, up to [`WRITERS`] places; or by a threshold found in four passes
/// of the scores' keys. Both pick the same.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PickForm {
    /// Each place ranked against the others.
    Counting,
    /// A radix select of the threshold.
    Threshold,
}

impl PickForm {
    /// The form of `rows` rows of `params`: counting up to [`BY_THRESHOLD`] places, or up to [`WRITERS`] for at most [`FEW_ROWS`] rows;
    /// past those, a threshold.
    pub const fn chosen(params: PickParams, rows: usize) -> Self {
        let most = if rows <= FEW_ROWS {
            WRITERS
        } else {
            BY_THRESHOLD
        };
        if params.places > most {
            Self::Threshold
        } else {
            Self::Counting
        }
    }
}

/// Records [`PickBest::pick_best`] in `form`, or in the chosen one if none is given.
///
/// # Errors
///
/// As [`PickBest::pick_best`], and [`Error::Unsupported`] for counting more places than a threadgroup holds.
pub fn pick_best_in(
    backend: &Backend,
    batch: &mut Batch,
    form: Option<PickForm>,
    params: &PickParams,
    [scores, counts]: [&Buffer; 2],
    mask: Option<&Buffer>,
    out: &mut Buffer,
) -> Result<()> {
    let rows = check_pick_best::<Backend>(params, scores, counts, mask, out)?;
    let form = form.unwrap_or(PickForm::chosen(*params, rows));
    if form == PickForm::Counting && params.places > WRITERS {
        return Err(Error::Unsupported(
            "counting more places than a threadgroup holds",
        ));
    }
    if rows == 0 {
        return Ok(());
    }
    if form == PickForm::Threshold {
        // SAFETY: the checked sizes say that the buffers hold the rows.
        return batch.atomically(|batch| unsafe {
            select(backend, batch, [scores, counts, out], mask, rows, *params)
        });
    }
    let masked = mask.is_some().to_string();
    let launch = Launch {
        kernel: Kernel::new(Family::Attn, "pick_counted", &["float".into(), masked]),
        grid: Grid::Groups([rows, 1, 1]),
        group: [params.places, 1, 1],
    };
    let buffers = [
        (view(scores), Use::Read),
        (view(counts), Use::Read),
        (view(out), Use::Write),
    ];
    let arguments = Arguments::in_order(
        buffers,
        [constant(params.places)?, constant(params.keep)?],
    )
    .buffer(5, view(mask.unwrap_or(scores)), Use::Read);
    // SAFETY: the checked sizes say that the buffers hold the rows, and a row's places fit a threadgroup.
    unsafe { base::launch(backend, batch, &launch, arguments) }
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
        pick_best_in(self, batch, None, params, [scores, counts], mask, out)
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
        let sizes = [blocks, params.keep, params.places, block].map(constant);
        let [blocks_constant, keep, places, block] = sizes;
        let (blocks_constant, keep, places, block) = (blocks_constant?, keep?, places?, block?);
        // Zeros, as allocated.
        let marks = self.alloc(&TensorDesc::new(DType::U32, [rows, blocks]))?;
        batch.atomically(|batch| {
            let mark = Launch {
                kernel: Kernel::new(Family::Attn, "mask_mark", &["uint".into()]),
                grid: Grid::Threads([params.keep, rows, 1]),
                group: [params.keep.min(WRITERS), 1, 1],
            };
            let buffers = [(view(picks), Use::Read), (view(&marks), Use::Write)];
            let arguments = Arguments::in_order(buffers, [blocks_constant, keep]);
            // SAFETY: the checked sizes say that `picks` holds the rows' picks; a thread marks a block of its own row.
            unsafe { base::launch(self, batch, &mark, arguments) }?;
            let expand = Launch {
                kernel: Kernel::new(Family::Attn, "mask_places", &["uchar".into()]),
                grid: Grid::Threads([params.places, rows, 1]),
                group: [params.places.min(WRITERS), 1, 1],
            };
            let buffers = [(view(&marks), Use::Read), (view(out), Use::Write)];
            let arguments = Arguments::in_order(buffers, [places, blocks_constant, block]);
            // SAFETY: as above, and `out` holds the rows' places, a thread each.
            unsafe { base::launch(self, batch, &expand, arguments) }
        })
    }
}

impl ExpandBlocks for Backend {
    fn expand_blocks(
        &self,
        batch: &mut Batch,
        index: &PooledIndex,
        spans: &[Span],
        ids: Option<&Buffer>,
        out: &mut Buffer,
    ) -> Result<()> {
        check_expand_blocks::<Self>(index, spans, ids, out)?;
        let (keep, picks) = (index.topk / index.block, index.picks());
        // Kernels count through the place after each row's.
        let end = (spans.iter().filter(|s| s.rows > 0))
            .map(|s| s.start + s.rows)
            .max()
            .unwrap_or(0);
        for n in [end, picks, keep, index.block] {
            constant(n)?;
        }
        batch.atomically(|batch| {
            let places = spans.iter().flat_map(|s| s.start..s.start + s.rows);
            let mut ranked = 0;
            for (r, place) in places.enumerate() {
                let seen = (place + 1) / index.block;
                let kept = seen.min(keep);
                let ranks = keep > 0 && seen > keep;
                let listed = (ids.filter(|_| ranks))
                    .map(|ids| view(ids).part(DType::U32, ranked * keep, keep));
                ranked += usize::from(ranks);
                let launch = Launch {
                    kernel: Kernel::new(Family::Attn, "place_picks", &["uint".into()]),
                    grid: Grid::Groups([1, 1, 1]),
                    group: [WRITERS, 1, 1],
                };
                let row = view(out).part(DType::U32, r * picks, picks);
                // Without ids, the output is bound in their place, and not read.
                let bound = listed.clone().unwrap_or_else(|| row.clone());
                let buffers = [(bound, Use::Read), (row, Use::Write)];
                let sizes = [
                    place,
                    kept,
                    index.block,
                    picks,
                    usize::from(index.tail),
                    usize::from(listed.is_some()),
                ];
                let [place, kept, block, picks, tail, listed] = sizes.map(constant);
                let arguments =
                    Arguments::in_order(buffers, [place?, kept?, block?, picks?, tail?, listed?]);
                // SAFETY: the checked sizes say that the ids hold the row's, and the output its places.
                unsafe { base::launch(self, batch, &launch, arguments) }?;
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
            let parts: Vec<_> = rows
                .iter()
                .map(|part| {
                    let taken = part.rows.min(left);
                    left -= taken;
                    CacheRows {
                        rows: taken,
                        ..*part
                    }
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
    use rheon_layers::attn::{BlockOrder, PickParams, UNPICKED, best_blocks};

    use super::{Backend, select};

    /// Each row's best `keep` blocks by place, as `select` picks them from `rows` of scores, then unpicked.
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
        let counts: Vec<u8> = (rows.iter())
            .flat_map(|row| u32::try_from(row.len()).unwrap().to_le_bytes())
            .collect();
        let desc = TensorDesc::new(DType::U32, [rows.len()]);
        let counts = backend
            .upload(&TensorView::new(desc, &counts).unwrap())
            .unwrap();
        let ids = backend
            .alloc(&TensorDesc::new(DType::U32, [rows.len(), keep]))
            .unwrap();
        let params = PickParams { places: most, keep };
        let queue = backend.new_queue().unwrap();
        let mut batch = queue.batch();
        // SAFETY: the buffers hold the rows' scores, counts and picks.
        unsafe {
            select(
                backend,
                &mut batch,
                [&scores, &counts, &ids],
                None,
                rows.len(),
                params,
            )
        }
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
                let mut ids: Vec<u32> = out.iter().map(|&b| u32::try_from(b).unwrap()).collect();
                ids.resize(keep, UNPICKED);
                ids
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
        // Fewer than kept, all of them kept whatever their scores.
        let few: Vec<f32> = (0..40)
            .map(|b| if b % 3 == 0 { f32::NAN } else { -(b as f32) })
            .collect();
        let rows = [zeros, nan, ties, few];
        let backend = Backend::new().unwrap();
        assert_eq!(selected(&backend, &rows, keep), best(&rows, keep));
    }
}
