//! Latent reads: one source of one key head whose keys are its values, read once in `f32`, or in stages that round, a row's products
//! as wide as its reads. A row reads by its picks, which are checked once a row first, or, for latent attention's rows that read all
//! their keys, its sequence's first keys.

use rheon_core::{
    DType, Error, Result, TensorDesc,
    backend::{Backend as _, Batch as _},
};
use rheon_layers::{
    attn::{AttendParams, CacheRows, PickedSource, Weighting},
    base::load,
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

use super::{SOURCE, check_picks, source as entry};

/// Threads of a threadgroup of a read once, and of MLX's softmax in passes.
pub const CHUNK: usize = 1024;

/// Keys that MLX's softmax takes in one pass.
const ONE_PASS: usize = 4096;

/// Keys that a threadgroup gathers, as `attend.metal` has it, and its threads.
const GATHERED: usize = 32;
const GATHERING: usize = 256;

/// The function constant that says a read is by picks.
const LISTED: usize = 357;

/// A row's picks, `width` of them, if it reads by them; else it reads its sequence's first keys.
pub type Listed = Option<(View, usize)>;

/// What a staged read's launches leave to the ones after them, for rows of up to so many reads.
pub struct Staging {
    /// Scaled queries, `[heads, key]`.
    pub scaled: View,
    /// Scores and weights, `[heads, reads]`.
    pub scores: View,
    pub weights: View,
    /// The keys read, `[reads, key]`.
    pub gathered: View,
    /// Partial sums of products, in `f32`.
    pub sums: View,
}

impl Staging {
    /// Scratch of rows of `params` that read `lengths` keys each: the most keys, and the most partial sums of either product of any
    /// row that reads some.
    pub fn reserve(backend: &Backend, params: &AttendParams, lengths: &[usize]) -> Result<Self> {
        let scalar = Scalar::new(params.dtype)?;
        let most = lengths.iter().copied().max().unwrap_or(0);
        let sums = (lengths.iter().filter(|&&length| length > 0))
            .flat_map(|&length| products(scalar, params, length))
            .map(|product| product.partial_values())
            .max()
            .unwrap_or(0);
        let staged = if most > 0 { params.heads } else { 0 };
        let made = |dtype, shape: [usize; 2]| {
            let buffer = backend.alloc(&TensorDesc::new(dtype, shape))?;
            Ok::<_, Error>(view(&buffer))
        };
        Ok(Self {
            scaled: made(params.dtype, [staged, params.key])?,
            scores: made(params.dtype, [staged, most])?,
            weights: made(params.dtype, [staged, most])?,
            gathered: made(params.dtype, [most, params.key])?,
            sums: made(DType::F32, [sums, 1])?,
        })
    }
}

/// The products of a row's queries, and then of its weights, with `keys` keys.
pub const fn products(scalar: Scalar, params: &AttendParams, keys: usize) -> [Gemm; 2] {
    let product = Gemm {
        scalar,
        rows: params.heads,
        inputs: params.key,
        outputs: keys,
        by_outputs: true,
    };
    let sum = Gemm {
        inputs: keys,
        outputs: params.key,
        by_outputs: false,
        ..product
    };
    [product, sum]
}

/// MLX's softmax of `rows` rows of `width` values of `scalar`.
pub fn softmax(scalar: Scalar, rows: usize, width: usize) -> Launch {
    let (template, group) = if width <= ONE_PASS {
        let threads = width.div_ceil(4).next_multiple_of(32);
        ("softmax_single_row", threads)
    } else {
        ("softmax_looped", CHUNK)
    };
    let kinds = [scalar, Scalar::F32].map(|scalar| scalar.to_string());
    Launch {
        kernel: Kernel::new(Family::Softmax, template, &kinds),
        grid: Grid::Groups([rows, 1, 1]),
        group: [group, 1, 1],
    }
}

/// Records [`Weighting::Once`] of `rows` rows of one sequence: `queries`, `out`, `listed` picks and `counts` are the rows', a `u32`
/// count each of the keys it reads, and `keys` the sequence's. A row whose count says its picks are wrong reads nothing.
///
/// # Safety
///
/// The views must hold them, and the keys every one that a row's count and picks name.
pub unsafe fn once(
    backend: &Backend,
    batch: &mut Batch,
    params: &AttendParams,
    [queries, keys, out]: [View; 3],
    listed: Listed,
    counts: View,
    rows: usize,
) -> Result<()> {
    let scalar = Scalar::new(params.dtype)?;
    let launch = Launch {
        kernel: Kernel::new(
            Family::Attend,
            "attend_once",
            &[scalar.to_string(), params.key.to_string()],
        )
        .with_constants(&[(LISTED, listed.is_some())]),
        grid: Grid::Groups([params.heads, rows, 1]),
        group: [CHUNK, 1, 1],
    };
    let width = listed.as_ref().map_or(0, |&(_, width)| width);
    let mut arguments = Arguments::default()
        .buffer(0, queries, Use::Read)
        .buffer(1, keys, Use::Read)
        .buffer(3, out, Use::Write)
        .buffer(4, counts, Use::Read)
        .constant(5, params.scale.to_ne_bytes())
        .constant(6, constant(width)?.to_ne_bytes());
    if let Some((picks, _)) = listed {
        arguments = arguments.buffer(2, picks, Use::Read);
    }
    // SAFETY: as for this function.
    unsafe { base::launch(backend, batch, &launch, arguments) }
}

/// Records [`Weighting::Staged`] of a row that reads `length` keys: `queries`, `out`, `listed` picks and `count` are the row's, and
/// `keys` its sequence's. A row whose count says its picks are wrong gathers nothing.
///
/// # Safety
///
/// The views must hold them, the keys every one that the row's picks name, and `staging` be [reserved](Staging::reserve) for it.
pub unsafe fn staged(
    backend: &Backend,
    batch: &mut Batch,
    (params, staging): (&AttendParams, &Staging),
    [queries, keys, out]: [View; 3],
    listed: Listed,
    (count, length): (View, usize),
) -> Result<()> {
    let scalar = Scalar::new(params.dtype)?;
    let (heads, width) = (params.heads, params.key);
    if length == 0 {
        // Nothing to weigh: the read once gives the zeros.
        // SAFETY: as for this function.
        return unsafe {
            once(
                backend,
                batch,
                params,
                [queries, keys, out],
                listed,
                count,
                1,
            )
        };
    }
    let keys = match listed {
        Some((picks, _)) => {
            let gathered = staging.gathered.clone();
            let gather = Launch {
                kernel: Kernel::new(Family::Attend, "gather_picked", &[scalar.to_string()]),
                grid: Grid::Groups([length.div_ceil(GATHERED), 1, 1]),
                group: [GATHERING, 1, 1],
            };
            let arguments = Arguments::default()
                .buffer(0, keys, Use::Read)
                .buffer(1, picks, Use::Read)
                .buffer(2, gathered.clone(), Use::Write)
                .buffer(3, count, Use::Read)
                .constant(4, constant(length)?.to_ne_bytes())
                .constant(5, constant(width)?.to_ne_bytes());
            // SAFETY: as for this function: `gathered` holds the keys.
            unsafe { base::launch(backend, batch, &gather, arguments) }?;
            gathered
        }
        None => keys,
    };

    let [scaled, scores, weights] =
        [&staging.scaled, &staging.scores, &staging.weights].map(View::clone);
    let [product, sum] = products(scalar, params, length);
    let softmax = softmax(scalar, heads, length);
    let arguments = Arguments::in_order(
        [(scores.clone(), Use::Read), (weights.clone(), Use::Write)],
        [constant(length)?],
    );
    let kinds = [scalar, scalar].map(|kind| kind.to_string());
    let scale = Launch {
        kernel: Kernel::new(Family::Attend, "scaled", &kinds),
        grid: Grid::Threads([heads * width, 1, 1]),
        group: [(heads * width).min(32), 1, 1],
    };
    let scaling = Arguments::default()
        .buffer(0, queries, Use::Read)
        .buffer(1, scaled.clone(), Use::Write)
        .constant(2, params.scale.to_ne_bytes());
    let sums = &staging.sums;
    // SAFETY: as for this function: the scratch holds a key's width per head, or a value per head and read.
    unsafe {
        base::launch(backend, batch, &scale, scaling)?;
        product.record(backend, batch, [scaled, keys.clone(), scores], sums)?;
        base::launch(backend, batch, &softmax, arguments)?;
        sum.record(backend, batch, [weights, keys, out], sums)
    }
}

/// Records [`AttendPicked`](rheon_layers::attn::AttendPicked)'s read of `source` by [`Weighting::Once`] or [`Weighting::Staged`], once
/// the call is checked: each sequence's picks checked once a row, its keys joined as one view, then its rows once together, or staged a
/// row at a time.
pub fn read(
    backend: &Backend,
    batch: &mut Batch,
    params: &AttendParams,
    weighting: Weighting,
    queries: &CacheRows<'_, Backend>,
    source: &PickedSource<'_, Backend>,
    out: &Buffer,
) -> Result<()> {
    let (dtype, w) = (params.dtype, params.widths()?);
    let (picks, width) = source.picks;
    let row_lengths = source.lengths.unwrap_or_default();
    let staging = match weighting {
        Weighting::Staged => Some(Staging::reserve(backend, params, row_lengths)?),
        _ => None,
    };
    let lengths = if row_lengths.is_empty() {
        None
    } else {
        let words = row_lengths.iter().map(|&length| {
            u32::try_from(length).map_err(|_| Error::Shape(format!("{length} reads")))
        });
        Some(view(&load::u32s(
            backend,
            &words.collect::<Result<Vec<_>>>()?,
        )?))
    };
    // Each row's count of picks, or a word that says they are wrong.
    let counts = view(&backend.alloc(&TensorDesc::new(DType::U32, [queries.rows.max(1)]))?);
    batch.atomically(|batch| {
        let mut at = queries.start;
        for s in source.sequences.iter().filter(|s| s.rows > 0) {
            let from = at - queries.start;
            let rows = |buffer, width: usize, from: usize, rows: usize| {
                view(buffer).part(dtype, from * width, rows * width)
            };
            let picked =
                |at: usize, rows: usize| view(picks).part(DType::U32, at * width, rows * width);
            let counted = |from: usize, rows: usize| counts.clone().part(DType::U32, from, rows);
            let held = s.keys.iter().map(|part| part.rows).sum();
            let mut table = Vec::with_capacity(SOURCE);
            entry(&mut table, 0, held, (width, source.order))?;
            let lengths = lengths
                .clone()
                .map(|view| view.part(DType::U32, from, s.rows));
            // SAFETY: the call is checked: the picks, lengths and counts hold the rows', and the keys their rows, which are the
            // values; every key read is one that a checked row's picks name.
            unsafe {
                let checked = (picked(at, s.rows), table);
                check_picks(
                    backend,
                    batch,
                    checked,
                    [s.start, s.rows],
                    lengths,
                    counted(from, s.rows),
                )?;
                let keys = base::together(backend, batch, dtype, params.key, &s.keys)?;
                match &staging {
                    None => {
                        let views = [
                            rows(queries.buffer, w.queries, at, s.rows),
                            keys,
                            rows(out, w.read, at, s.rows),
                        ];
                        let listed = Some((picked(at, s.rows), width));
                        once(
                            backend,
                            batch,
                            params,
                            views,
                            listed,
                            counted(from, s.rows),
                            s.rows,
                        )?;
                    }
                    Some(staging) => {
                        for row in 0..s.rows {
                            let r = at + row;
                            let views = [
                                rows(queries.buffer, w.queries, r, 1),
                                keys.clone(),
                                rows(out, w.read, r, 1),
                            ];
                            let listed = Some((picked(r, 1), width));
                            let count = (counted(from + row, 1), row_lengths[from + row]);
                            staged(backend, batch, (params, staging), views, listed, count)?;
                        }
                    }
                }
            }
            at += s.rows;
        }
        Ok(())
    })
}
