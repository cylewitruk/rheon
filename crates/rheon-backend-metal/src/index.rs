//! An index of pooled keys: their scores, each row's best, and the places each row reads.

use rheon_core::{
    Batch as _, CacheRows, DType, Error, Profile, Result, TensorDesc, backend::Backend as _,
};
use rheon_layers::attn::{
    BlockOrder, DotOrder, ExpandBlocks, HeadSum, IndexScores, MaskBlocks, PickBest, PickParams,
    PoolKeys, PooledIndex, RectifiedParams, RectifiedScores, ScoreParams, ScoredRows, Span,
    check_expand_blocks, check_index_scores, check_mask_blocks, check_pick_best, check_pool_keys,
    check_rectified_scores, first_rows,
};

use crate::{
    Backend, Batch, Buffer,
    access::Use,
    base::{self, Launch, Scalar, constant, view},
    dispatch::{Arguments, Grid},
    gemm::Gemm,
    kernels::{Family, Kernel},
    memory::View,
};

/// A key lookup exceeds the supported layout or launch width.
#[derive(Debug, thiserror::Error)]
pub enum IndexError {
    /// The query exceeds the threadgroup capacity.
    #[error("index query of {width} values exceeds 4096")]
    Query {
        /// Number of channels.
        width: usize,
    },
    /// A product requires one contiguous run.
    #[error("key product spans {runs} runs")]
    Runs {
        /// Number of key runs.
        runs: usize,
    },
    /// Each position needs a writer.
    #[error("cannot count {places} places in one threadgroup")]
    Places {
        /// Number of positions.
        places: usize,
    },
}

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

/// Places of a row that are ranked together, best first, before lists of them are merged.
const RANKED: usize = 1024;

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
            return Err(Error::capability(IndexError::Query { width }));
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

/// How a call adds each head's product with a key.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Form {
    /// A thread a key and row, the channels in order.
    Lanes,
    /// A threadgroup 32 keys of a row, products of 8 keys by 8 heads.
    Tiles,
    /// A SIMD group a key and row, the channels in 32 lanes.
    Split,
    /// A matrix product of a row's heads by its keys, then a SIMD group a key.
    Product,
}

impl Form {
    /// The form of [`DotOrder`] `dots` for the sizes of `params`.
    fn of(backend: &Backend, params: &ScoreParams) -> Result<Self> {
        // Products of `f32` values aren't exact, so only the lanes add them as the CPU does.
        let tiled = || -> Result<bool> {
            Ok(params.dtype != DType::F32
                && params.heads.is_multiple_of(8)
                && params.dim.is_multiple_of(8)
                && params.dim <= HELD
                && base::tiles(backend)?)
        };
        // A product writes `T`, which only a replay rounds to.
        let product = params.profile == Profile::Replay || params.dtype == DType::F32;
        Ok(match params.dots {
            DotOrder::Blocked if tiled()? => Self::Tiles,
            DotOrder::Split => Self::Split,
            DotOrder::Product if product => Self::Product,
            DotOrder::Sequential | DotOrder::Blocked | DotOrder::Product => Self::Lanes,
        })
    }
}

/// The product of a row's heads by `keys` keys, of [`DotOrder::Product`].
pub fn product(params: &ScoreParams, keys: usize) -> Result<Gemm> {
    Ok(Gemm {
        scalar: Scalar::new(params.dtype)?,
        rows: params.heads,
        inputs: params.dim,
        outputs: keys,
        by_outputs: true,
    })
}

/// What [`DotOrder::Product`] keeps between its launches: a row's products of each head with its keys, `[heads, keys]` of `T`, and
/// the [partial sums](Gemm::partial_values) of the product.
pub struct Products {
    pub heads: View,
    pub sums: View,
}

impl Products {
    /// Room for rows that score `counts` keys each; those of none have no product.
    fn new(
        backend: &Backend,
        params: &ScoreParams,
        counts: impl Iterator<Item = usize>,
    ) -> Result<Self> {
        let (mut keys, mut sums) = (0, 0);
        for count in counts.filter(|&count| count > 0) {
            keys = keys.max(count);
            // A product of fewer keys may be split where one of more isn't.
            sums = sums.max(product(params, count)?.partial_values());
        }
        let room = |dtype, values| -> Result<View> {
            Ok(view(&backend.alloc(&TensorDesc::new(dtype, [values]))?))
        };
        Ok(Self {
            heads: room(params.dtype, params.heads * keys)?,
            sums: room(DType::F32, sums)?,
        })
    }
}

/// Records [`IndexScores::index_scores`] of one sequence's rows, one for each of `counts`, from the first of `queries` and `weights`
/// into `out`, `places` apart, of the keys of `runs` (each a view of keys, the first key it holds, and how many). Rows of the same
/// count go together: a launch a run, or a product a row. A [`DotOrder::Product`] takes one run from the first key.
///
/// # Safety
///
/// The views must hold the rows, their scores and the runs' keys.
pub unsafe fn record_scores(
    backend: &Backend,
    batch: &mut Batch,
    params: &ScoreParams,
    [queries, weights, out]: [View; 3],
    runs: &[(View, usize, usize)],
    counts: &[usize],
) -> Result<()> {
    let form = Form::of(backend, params)?;
    let (dtype, heads, places) = (params.dtype, params.heads, params.places);
    let held: usize = runs.iter().map(|(_, _, count)| count).sum();
    let products = match form {
        Form::Product => {
            let counts = counts.iter().map(|&count| count.min(held));
            Some(Products::new(backend, params, counts)?)
        }
        _ => None,
    };

    let mut first = 0;
    for group in counts.chunk_by(|a, b| a.min(&held) == b.min(&held)) {
        let (rows, count) = (group.len(), group[0].min(held));
        let part =
            |view: &View, dtype, values| view.clone().part(dtype, first * values, rows * values);
        let views = [
            part(&queries, dtype, heads * params.dim),
            part(&weights, dtype, heads),
            part(&out, DType::F32, places),
        ];
        first += rows;

        // SAFETY: as for this function, for the group's rows.
        unsafe {
            match (form, &products) {
                (Form::Product, Some(products)) if count > 0 => {
                    let [(keys, 0, _)] = runs else {
                        return Err(Error::mismatch(IndexError::Runs { runs: runs.len() }));
                    };
                    let keys = keys.clone().part(dtype, 0, count * params.dim);
                    multiply(
                        backend,
                        batch,
                        params,
                        (rows, count),
                        &views,
                        &keys,
                        products,
                    )?;
                }
                (Form::Product, _) => {}
                _ => score_runs(backend, batch, params, form, (rows, count), &views, runs)?,
            }
            if count < places {
                let launch = Launch {
                    kernel: Kernel::new(Family::Attn, "scores_past", &["float".into()]),
                    grid: Grid::Threads([places - count, rows, 1]),
                    group: [(places - count).min(256), 1, 1],
                };
                let buffers = [(views[2].clone(), Use::Write)];
                let arguments = Arguments::in_order(buffers, [constant(places)?, constant(count)?]);
                base::launch(backend, batch, &launch, arguments)?;
            }
        }
    }
    Ok(())
}

/// Records the scores of `rows` rows, `[queries, weights, out]`, of each of their first `count` keys of `runs`, a launch a run, in
/// `form`.
///
/// # Safety
///
/// As for [`record_scores`].
unsafe fn score_runs(
    backend: &Backend,
    batch: &mut Batch,
    params: &ScoreParams,
    form: Form,
    (rows, count): (usize, usize),
    [queries, weights, out]: &[View; 3],
    runs: &[(View, usize, usize)],
) -> Result<()> {
    let (heads, dim, places) = (params.heads, params.dim, params.places);
    let mut kinds = vec![Scalar::new(params.dtype)?.to_string()];
    if form == Form::Tiles {
        kinds.push(dim.to_string());
    }
    kinds.extend(flags(params));
    let [scale, inner] = scales(params);
    // Each run's keys that the rows score.
    let taken = runs.iter().filter(|(_, start, _)| *start < count);
    for (keys, start, n) in taken.map(|(keys, start, n)| (keys, *start, (*n).min(count - start))) {
        let (template, grid, group, sizes) = match form {
            Form::Tiles => (
                "index_scores",
                Grid::Groups([n.div_ceil(KEYED), rows, 1]),
                [4 * 32, 1, 1],
                [heads, places, start, n],
            ),
            Form::Split => (
                "split_scores",
                Grid::Groups([n, rows, 1]),
                [32, 1, 1],
                [heads, dim, places, start],
            ),
            Form::Lanes | Form::Product => (
                "index_scores_lanes",
                Grid::Threads([n, rows, 1]),
                [n.min(256), 1, 1],
                [heads, dim, places, start],
            ),
        };
        let launch = Launch {
            kernel: Kernel::new(Family::Attn, template, &kinds),
            grid,
            group,
        };
        let buffers = [
            (queries.clone(), Use::Read),
            (weights.clone(), Use::Read),
            (keys.clone(), Use::Read),
            (out.clone(), Use::Write),
        ];
        let [a, b, c, d] = sizes.map(constant);
        let arguments = Arguments::in_order(buffers, [a?, b?, c?, d?])
            .constant(8, scale)
            .constant(9, inner);
        // SAFETY: as for this function.
        unsafe { base::launch(backend, batch, &launch, arguments) }?;
    }
    Ok(())
}

/// Records the scores of `rows` rows, `[queries, weights, out]`, of their first `count` `keys`: a product and its heads' sum a row.
///
/// # Safety
///
/// As for [`record_scores`].
unsafe fn multiply(
    backend: &Backend,
    batch: &mut Batch,
    params: &ScoreParams,
    (rows, count): (usize, usize),
    [queries, weights, out]: &[View; 3],
    keys: &View,
    products: &Products,
) -> Result<()> {
    let (dtype, heads) = (params.dtype, params.heads);
    let width = heads * params.dim;
    let gemm = product(params, count)?;
    for row in 0..rows {
        let query = queries.clone().part(dtype, row * width, width);
        let weight = weights.clone().part(dtype, row * heads, heads);
        let row_out = out.clone().part(DType::F32, row * params.places, count);
        // SAFETY: as for this function: the products hold a row's.
        unsafe {
            let views = [query, keys.clone(), products.heads.clone()];
            gemm.record(backend, batch, views, &products.sums)?;
            let views = [products.heads.clone(), weight, row_out];
            sum_heads(backend, batch, params, count, views)?;
        }
    }
    Ok(())
}

/// Whether `params` replays and adds heads in lanes, as kernels take them.
fn flags(params: &ScoreParams) -> [String; 2] {
    let flags = [
        params.profile == Profile::Replay,
        params.head_sum == HeadSum::Interleaved,
    ];
    flags.map(|flag| flag.to_string())
}

/// The scale of head weights and the one inside, as kernels take them: 1 for none.
fn scales(params: &ScoreParams) -> [[u8; 4]; 2] {
    [params.scale, params.inner.unwrap_or(1.0)].map(f32::to_ne_bytes)
}

/// Records a row's scores of `count` keys from its heads' `products` with them, `[heads, count]` of `T`, and its `weights`, into `out`,
/// as [`DotOrder::Product`] adds them.
///
/// # Safety
///
/// The views must hold them.
pub unsafe fn sum_heads(
    backend: &Backend,
    batch: &mut Batch,
    params: &ScoreParams,
    count: usize,
    [products, weights, out]: [View; 3],
) -> Result<()> {
    let mut kinds = vec![Scalar::new(params.dtype)?.to_string()];
    kinds.extend(flags(params));
    let launch = Launch {
        kernel: Kernel::new(Family::Attn, "head_scores", &kinds),
        grid: Grid::Groups([count, 1, 1]),
        group: [32, 1, 1],
    };
    let buffers = [
        (products, Use::Read),
        (weights, Use::Read),
        (out, Use::Write),
    ];
    let [scale, inner] = scales(params);
    let arguments = Arguments::in_order(buffers, [constant(params.heads)?, constant(count)?])
        .constant(5, scale)
        .constant(6, inner);
    // SAFETY: as for this function.
    unsafe { base::launch(backend, batch, &launch, arguments) }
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
        let (dtype, heads, dim, places) = (params.dtype, params.heads, params.dim, params.places);
        let product = Form::of(self, params)? == Form::Product;
        batch.atomically(|batch| {
            let mut at = 0;
            for s in sequences.iter().filter(|s| s.rows > 0) {
                let rows = |of: &CacheRows<'_, Self>, width| {
                    view(of.buffer).part(dtype, (of.start + at) * width, s.rows * width)
                };
                let views = [
                    rows(queries, heads * dim),
                    rows(weights, heads),
                    view(out).part(DType::F32, at * places, s.rows * places),
                ];
                let counts = &counts[at..at + s.rows];
                let held: usize = s.keys.iter().map(|k| k.rows).sum();
                let most = counts.iter().map(|&count| count.min(held)).max();
                // A product reads the keys its rows score next to each other.
                let runs = match most {
                    Some(most) if product && most > 0 => {
                        let scored = first_rows(&s.keys, most);
                        // SAFETY: the checked sizes say that the buffers hold the keys.
                        let keys = unsafe { base::together(self, batch, dtype, dim, &scored) }?;
                        vec![(keys, 0, most)]
                    }
                    _ => runs(&s.keys, dtype, dim, usize::MAX),
                };
                // SAFETY: as above, for the sequence's rows.
                unsafe { record_scores(self, batch, params, views, &runs, counts) }?;
                at += s.rows;
            }
            Ok(())
        })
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
    PickParams { places, keep, .. }: PickParams,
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

/// Records [`PickBest::pick_best`] in `form`, or in the chosen one if none is given. The form is of a choice [`BlockOrder::ByPlace`]; one
/// [`BlockOrder::ByScore`] is [ranked](rank_picks), whatever the form.
///
/// # Errors
///
/// As [`PickBest::pick_best`], and [`Error::Capability`] for counting more places than a threadgroup holds.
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
    if params.order == BlockOrder::ByScore {
        if rows == 0 {
            return Ok(());
        }
        // Lists of every place of each row, if it has more than are ranked together.
        let lists = if params.places > RANKED {
            let list = || backend.alloc_unset(&TensorDesc::new(DType::U32, [rows, params.places]));
            [list()?, list()?].map(|list| view(&list))
        } else {
            [view(out), view(out)]
        };
        let views = [scores, counts, &*out].map(view);
        let sizes = [rows, params.places, params.keep];
        // SAFETY: the checked sizes say that the buffers hold the rows, and the lists, if a row has more than are ranked together.
        return batch.atomically(|batch| unsafe {
            rank_picks(backend, batch, views, mask.map(view), lists, sizes)
        });
    }
    let form = form.unwrap_or(PickForm::chosen(*params, rows));
    if form == PickForm::Counting && params.places > WRITERS {
        return Err(Error::capability(IndexError::Places {
            places: params.places,
        }));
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

/// Records each row's best `keep` of its eligible places, best first, as [`PickBest`] writes them in [`BlockOrder::ByScore`]: the places
/// of each chunk of [`RANKED`] ranked against each other, then lists of them merged in pairs. `rows` rows of `places` scores, `counts`
/// and an optional `mask` are as [`PickBest::pick_best`] takes them; `lists` hold `[rows, places]` `u32` each, if a row has more than
/// [`RANKED`] places, and are scratch.
///
/// # Safety
///
/// The views must hold them.
pub unsafe fn rank_picks(
    backend: &Backend,
    batch: &mut Batch,
    [scores, counts, out]: [View; 3],
    mask: Option<View>,
    mut lists: [View; 2],
    [rows, places, keep]: [usize; 3],
) -> Result<()> {
    let masked = mask.is_some();
    let kernel =
        |name, last: bool| Kernel::new(Family::Attn, name, &[masked.to_string(), last.to_string()]);
    // Without a mask, the kernels read none: the scores stand in for it.
    let mask = mask.unwrap_or_else(|| scores.clone());
    let [places_, keep_] = [places, keep].map(constant);
    let (places_, keep_) = (places_?, keep_?);

    // Each chunk's best, into the first list, or the row's best if it is one chunk.
    let last = places <= RANKED;
    let rank = Launch {
        kernel: kernel("rank_places", last),
        grid: Grid::Threads([places, rows, 1]),
        group: [places.min(RANKED), 1, 1],
    };
    let buffers = [
        (scores.clone(), Use::Read),
        (counts.clone(), Use::Read),
        (mask.clone(), Use::Read),
        (
            if last { out.clone() } else { lists[0].clone() },
            Use::Write,
        ),
    ];
    let arguments = Arguments::in_order(buffers, [places_, keep_, constant(RANKED)?]);
    // SAFETY: as for this function.
    unsafe { base::launch(backend, batch, &rank, arguments) }?;

    // Pairs of lists merged, until one is the row's.
    let mut span = RANKED;
    while span < places {
        let last = 2 * span >= places;
        let merge = Launch {
            kernel: kernel("merge_places", last),
            grid: Grid::Threads([places, rows, 1]),
            group: [places.min(32), 1, 1],
        };
        let buffers = [
            (scores.clone(), Use::Read),
            (counts.clone(), Use::Read),
            (mask.clone(), Use::Read),
            (lists[0].clone(), Use::Read),
            (
                if last { out.clone() } else { lists[1].clone() },
                Use::Write,
            ),
        ];
        let arguments = Arguments::in_order(buffers, [places_, keep_, constant(span)?]);
        // SAFETY: as above; a thread reads ids only from lists that the launch before it filled.
        unsafe { base::launch(backend, batch, &merge, arguments) }?;
        lists.swap(0, 1);
        span *= 2;
    }
    Ok(())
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
        order: BlockOrder,
        spans: &[Span],
        ids: Option<&Buffer>,
        out: &mut Buffer,
    ) -> Result<()> {
        check_expand_blocks::<Self>(index, order, spans, ids, out)?;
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
                let kept = ((place + 1) / index.block).min(keep);
                let ranks = index.ranks(place, order);
                let listed = (ids.filter(|_| ranks))
                    .map(|ids| view(ids).part(DType::U32, ranked * keep, keep));
                ranked += usize::from(ranks);
                let row = view(out).part(DType::U32, r * picks, picks);
                let sizes = [place, kept, index.block, picks];
                // SAFETY: the checked sizes say that the ids hold the row's, and the output its places.
                unsafe { place_picks(self, batch, sizes, index.tail, listed, row) }?;
            }
            Ok(())
        })
    }
}

/// Records the row of picks of a row at `place`, as [`ExpandBlocks`] writes it: its `kept` blocks of `block` places, from `ids` up to
/// the first it doesn't see if listed, else the first ones; the rest of its unfinished block if `tail`; then [`UNPICKED`](
/// rheon_layers::attn::UNPICKED) to `picks` of them.
///
/// # Safety
///
/// `ids` must hold `kept` ids if listed, and `out` the row's picks.
pub unsafe fn place_picks(
    backend: &Backend,
    batch: &mut Batch,
    [place, kept, block, picks]: [usize; 4],
    tail: bool,
    ids: Option<View>,
    out: View,
) -> Result<()> {
    let launch = Launch {
        kernel: Kernel::new(Family::Attn, "place_picks", &["uint".into()]),
        grid: Grid::Groups([1, 1, 1]),
        group: [WRITERS, 1, 1],
    };
    // Without ids, the output is bound in their place, and not read.
    let listed = ids.is_some();
    let bound = ids.unwrap_or_else(|| out.clone());
    let buffers = [(bound, Use::Read), (out, Use::Write)];
    let sizes = [
        place,
        kept,
        block,
        picks,
        usize::from(tail),
        usize::from(listed),
    ];
    let [place, kept, block, picks, tail, listed] = sizes.map(constant);
    let arguments = Arguments::in_order(buffers, [place?, kept?, block?, picks?, tail?, listed?]);
    // SAFETY: as for this function.
    unsafe { base::launch(backend, batch, &launch, arguments) }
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
    use rheon_core::{
        Backend as _, Completion as _, DType, Profile, Queue as _, TensorDesc, TensorView,
    };
    use rheon_layers::attn::{BlockOrder, PickParams, PooledIndex, UNPICKED, best_blocks};

    use super::{Backend, product, select};

    /// A row of 128 blocks of 32 heads of 128 has its product split, and one of 129 doesn't.
    #[test]
    fn products_of_128_and_129_keys_add_otherwise() {
        let index = PooledIndex {
            heads: 32,
            dim: 128,
            topk: 16,
            block: 16,
            tail: true,
        };
        let params = index.score_params(DType::BF16, Profile::Replay, 129);
        let sums = |keys| product(&params, keys).unwrap().partial_values();
        assert!(sums(128) > 0);
        assert_eq!(sums(129), 0);
    }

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
        let params = PickParams {
            places: most,
            keep,
            order: BlockOrder::ByPlace,
        };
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
