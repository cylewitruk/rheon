//! Attention's steps: rotation by position, and reading keys and values, by ranges of each sequence's keys or by picks of several
//! sources. A sequence's keys and values are read where they are if they are next to each other in one memory, else from a copy.

use std::{ops::Range, sync::Arc};

use rheon_core::{
    CacheRows, DType, Error, Result, TensorDesc,
    backend::{Backend as _, DeviceBuffer as _},
};
use rheon_gpu_backward::attention;
use rheon_layers::{
    attn::{
        Attend, AttendParams, AttendPicked, Channels, Combining, KeyedRows, Pairs, PickOrder,
        PickedReads, PickedSource, Rotate, RotateParams, ScoreStep, Sources, Span, Unrotate,
        Weighting, check_attend, check_attend_picked, check_rotate, range_picks,
    },
    base::load,
};

use crate::{
    Backend, Batch, Buffer, Candidate,
    base::{
        Check, Element, Family, OperandError, launch_over, launch_warps, native, record, u64_of,
        unary_args,
    },
    kernels::{Arg, Launch},
    latent,
    matrix::Kind,
    memory::Allocation,
    queue::{Step, copy},
    tables::{Word, table},
};

const ROTATE: Family = Family::new("rotate_f32", "rotate_bf16");
const ATTEND_WEIGHTS: Family = Family::new("attend_weights_f32", "attend_weights_bf16");
const ATTEND_VALUES: Family = Family::new("attend_values_f32", "attend_values_bf16");

/// The CUDA attention kernel cannot use these keys or picks.
#[derive(Debug, thiserror::Error)]
pub enum AttentionError {
    /// Too many keys for the kernel.
    #[error("too many keys to read")]
    Keys,
    /// The step count exceeds the kernel index type.
    #[error("{count} attention steps exceed the index range")]
    Steps {
        /// Number of entries.
        count: usize,
    },
    /// Staged latent attention requires replay arithmetic.
    #[error("a staged latent read, which replays another engine's rounding, on CUDA")]
    Staged,
}

/// How a step changes a score, as the kernels name it.
const EACH: u32 = 0;
const OFFSET: u32 = 1;
const DISTANCE: u32 = 2;

/// A call that needs more than memory can number.
pub fn too_many() -> Error {
    Error::mismatch(AttentionError::Keys)
}

fn u32_of(n: usize) -> Result<u32> {
    u32::try_from(n).map_err(|_| too_many())
}

/// Rows `start..start + rows` of a buffer.
#[derive(Clone, Copy)]
pub struct Part<'a> {
    pub buffer: &'a Buffer,
    pub start: usize,
    pub rows: usize,
}

impl<'a> From<&'a CacheRows<'_, Backend>> for Part<'a> {
    fn from(rows: &'a CacheRows<'_, Backend>) -> Self {
        Self {
            buffer: rows.buffer,
            start: rows.start,
            rows: rows.rows,
        }
    }
}

/// Parts of cached rows.
pub fn parts<'a>(rows: &'a [CacheRows<'_, Backend>]) -> Vec<Part<'a>> {
    rows.iter().map(Part::from).collect()
}

impl Rotate for Backend {
    fn rotate(
        &self,
        batch: &mut Batch,
        params: &RotateParams,
        frequencies: &Buffer,
        spans: &[Span],
        x: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        turn(self, batch, params, frequencies, spans, [x, out], 1.0)
    }
}

impl Unrotate for Backend {
    fn unrotate(
        &self,
        batch: &mut Batch,
        params: &RotateParams,
        frequencies: &Buffer,
        spans: &[Span],
        x: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        turn(self, batch, params, frequencies, spans, [x, out], -1.0)
    }
}

/// Records `x`'s rows turned into `out`, by each angle, its sine times `sign`.
fn turn(
    backend: &Backend,
    batch: &mut Batch,
    params: &RotateParams,
    frequencies: &Buffer,
    spans: &[Span],
    [x, out]: [&Buffer; 2],
    sign: f32,
) -> Result<()> {
    let t = Element::new(params.dtype)?;
    check_rotate::<Backend>(params, frequencies, spans, x, out)?;
    let p = params;
    let places: Vec<u64> = spans
        .iter()
        .flat_map(|s| (0..s.rows).map(move |j| u64_of(s.start + p.stride * j)))
        .collect();
    let rows = places.len();
    let places = table(backend, &places)?;
    let first = match p.channels {
        Channels::First => 0,
        Channels::Last => p.dim - p.rotated,
    };
    let mut args = vec![
        Arg::In(Arc::clone(&x.0)),
        Arg::In(Arc::clone(&frequencies.0)),
        Arg::In(places.0),
        Arg::Out(Arc::clone(&out.0)),
    ];
    args.extend([rows, p.heads, p.dim, p.rotated, first].map(|n| Arg::U64(u64_of(n))));
    args.extend([
        Arg::U32(u32::from(p.pairs == Pairs::Adjacent)),
        Arg::F32(sign),
    ]);
    let launch = launch_over(backend, t, ROTATE, rows * p.heads * p.dim, args)?;
    record(batch, launch);
    Ok(())
}

/// What each row reads, as tables of the kernels.
#[derive(Default)]
struct Reads {
    /// Where each row's ranges start, and after the last row where they end.
    starts: Vec<u32>,
    /// `[begin, end)` of each range, as rows of its keys.
    ranges: Vec<u32>,
    /// Where the device has each range's keys, and its values.
    spans: [Vec<u64>; 2],
    /// The place of each range's first key.
    firsts: Vec<u64>,
    /// Each row's place in its sequence.
    places: Vec<u64>,
    /// Where each row's weights start.
    at: Vec<u64>,
    /// Weights of every row.
    weights: usize,
}

impl Reads {
    fn new(
        params: &AttendParams,
        sequences: &[KeyedRows<'_, Backend>],
        spans: &[[u64; 2]],
        reads: &[Vec<Range<usize>>],
    ) -> Result<Self> {
        let mut all = Self {
            starts: vec![0],
            ..Self::default()
        };
        let mut rows = reads.iter();
        for (s, &[keys, values]) in sequences.iter().zip(spans) {
            for (place, reads) in (s.start..).zip(rows.by_ref().take(s.rows)) {
                let mut count: usize = 0;
                for range in reads {
                    all.ranges
                        .extend([u32_of(range.start)?, u32_of(range.end)?]);
                    all.spans[0].push(keys);
                    all.spans[1].push(values);
                    all.firsts.push(u64_of(s.first));
                    count = count.checked_add(range.len()).ok_or_else(too_many)?;
                }
                all.starts.push(u32_of(all.ranges.len() / 2)?);
                all.places.push(u64_of(place));
                all.at.push(u64_of(all.weights));
                let weights = count.checked_mul(params.heads).ok_or_else(too_many)?;
                all.weights = all.weights.checked_add(weights).ok_or_else(too_many)?;
            }
        }
        Ok(all)
    }
}

/// The tables that the read's kernels take, as [`Reads`] has them, and the `f64`s of weights they need.
struct Tables {
    /// Logical block per valid pick, starting at each row's weight offset divided by heads.
    blocks: Option<Buffer>,
    starts: Buffer,
    ranges: Buffer,
    /// Of keys, then values.
    spans: [Buffer; 2],
    firsts: Buffer,
    places: Buffer,
    at: Buffer,
    weights: usize,
}

/// How scores become weights, as the kernels take it: the number of steps, then their kinds, codes, limits, settings and per-head
/// values, and the sink or nothing. Copies of the per-head values are added to `steps`.
fn score_steps(
    backend: &Backend,
    combining: &Combining<'_, Backend>,
    heads: usize,
    steps: &mut Vec<Step>,
) -> Result<Vec<Arg>> {
    let count = combining.steps.len();
    let steps_arg =
        u32::try_from(count).map_err(|_| Error::mismatch(AttentionError::Steps { count }))?;
    let (mut kinds, mut codes, mut limits, mut settings) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let per_head = backend.alloc(&TensorDesc::new(DType::F32, [count.max(1), heads]))?;
    for (s, step) in combining.steps.iter().enumerate() {
        let (kind, (code, by, low, high, limit)) = match step {
            ScoreStep::Each(op) => (EACH, unary_args(Element::F32, *op)),
            ScoreStep::Offset(_) => (OFFSET, (0, 0.0, 0.0, 0.0, 0)),
            ScoreStep::Distance(_) => (DISTANCE, (0, 0.0, 0.0, 0.0, 0)),
        };
        if let ScoreStep::Offset(values) | ScoreStep::Distance(values) = step {
            copy(
                steps,
                values,
                0,
                &per_head,
                s * heads * size_of::<f32>(),
                values.byte_len(),
            );
        }
        kinds.push(kind);
        codes.push(code);
        limits.push(limit);
        settings.extend([by, low, high]);
    }
    Ok(vec![
        Arg::U32(steps_arg),
        Arg::In(table(backend, &kinds)?.0),
        Arg::In(table(backend, &codes)?.0),
        Arg::In(table(backend, &limits)?.0),
        Arg::In(table(backend, &settings)?.0),
        Arg::In(per_head.0),
        combining
            .sink
            .map_or(Arg::Null, |sink| Arg::In(Arc::clone(&sink.0))),
    ])
}

/// The launches of a read of `rows` rows of `queries` into `out` by `tables`: the weights, then the values. Copies they need are added
/// to `steps`; `held` is what they read through the tables.
#[expect(clippy::too_many_arguments, reason = "the operands of a read")]
fn read_launches(
    backend: &Backend,
    params: &AttendParams,
    combining: &Combining<'_, Backend>,
    tables: Tables,
    rows: usize,
    [queries, out]: [Arg; 2],
    norms: Option<&Buffer>,
    held: &[Arg],
    steps: &mut Vec<Step>,
) -> Result<[Launch; 2]> {
    let t = Element::new(params.dtype)?;
    let scratch = tables
        .weights
        .checked_mul(size_of::<f64>())
        .ok_or_else(too_many)?;
    let scratch = backend.alloc_unset(&TensorDesc::new(DType::U8, [scratch]))?;
    let shared =
        |widths: usize| [rows, params.heads, params.key_heads, widths].map(|n| Arg::U64(u64_of(n)));
    let [keys, values] = tables.spans;

    let mut args = vec![
        queries,
        Arg::In(keys.0),
        Arg::In(Arc::clone(&tables.starts.0)),
        Arg::In(Arc::clone(&tables.ranges.0)),
        Arg::In(tables.places.0),
        Arg::In(tables.firsts.0),
    ];
    args.extend(score_steps(backend, combining, params.heads, steps)?);
    args.extend([
        Arg::Out(Arc::clone(&scratch.0)),
        Arg::In(Arc::clone(&tables.at.0)),
    ]);
    args.extend(shared(params.key));
    args.push(Arg::F32(params.scale));
    args.extend(held.iter().cloned());
    let heads = rows * params.heads;
    let mut denominator = None;
    let weighed = if let (Some(blocks), Weighting::Blocks { rounded, .. }) =
        (&tables.blocks, combining.weighting)
    {
        let totals = backend.alloc_unset(&TensorDesc::new(DType::F32, [heads]))?;
        args.extend([
            Arg::input(blocks),
            Kind::of(rounded)?.arg(),
            Arg::output(&totals),
        ]);
        denominator = Some(totals);
        let family = Family::new("block_weights_f32", "block_weights_bf16");
        launch_warps(backend, t, family, heads, args)?
    } else if backend.candidate == Candidate::Attention {
        args.push(norms.map_or(Arg::Null, Arg::output));
        let family = Family::new("warp_weights_f32", "warp_weights_bf16");
        launch_warps(backend, t, family, heads, args)?
    } else {
        args.push(norms.map_or(Arg::Null, Arg::output));
        launch_over(backend, t, ATTEND_WEIGHTS, heads, args)?
    };

    let mut args = vec![
        Arg::In(values.0),
        Arg::In(tables.starts.0),
        Arg::In(tables.ranges.0),
        Arg::In(scratch.0),
        Arg::In(tables.at.0),
        out,
    ];
    args.extend(shared(params.value));
    let family = if let Some(totals) = denominator {
        args.push(Arg::input(&totals));
        Family::new("block_values_f32", "block_values_bf16")
    } else {
        ATTEND_VALUES
    };
    args.extend(held.iter().cloned());
    let read = launch_over(backend, t, family, rows * params.heads * params.value, args)?;
    Ok([weighed, read])
}

impl<S: Sources> Attend<S> for Backend {
    fn attend(
        &self,
        batch: &mut Batch,
        params: &AttendParams,
        sources: &S::Params,
        combining: &Combining<'_, Self>,
        queries: &Buffer,
        sequences: &[KeyedRows<'_, Self>],
        out: &mut Buffer,
    ) -> Result<()> {
        normalized::<S>(
            self, batch, params, sources, combining, queries, sequences, out, None,
        )
    }
}

/// Run the same forward with optional per-head normalizations.
#[expect(
    clippy::too_many_arguments,
    reason = "attention operands and optional saved norms"
)]
pub fn normalized<S: Sources>(
    backend: &Backend,
    batch: &mut Batch,
    params: &AttendParams,
    sources: &S::Params,
    combining: &Combining<'_, Backend>,
    queries: &Buffer,
    sequences: &[KeyedRows<'_, Backend>],
    out: &mut Buffer,
    norms: Option<&Buffer>,
) -> Result<()> {
    let reads = check_attend::<S, Backend>(params, sources, combining, queries, sequences, out)?;
    if let Some(saved) = &norms {
        attention::norms::<Backend>(params, reads.len()).check_bytes(saved.byte_len())?;
    }
    let widths = params.widths()?;
    let size = params.dtype.size_bytes();
    // Recorded once the launches are ready, so a failure leaves the batch as it was.
    let mut steps = Vec::new();
    let mut held = Vec::new();
    let keys = sequences.iter().map(|s| parts(&s.keys)).collect::<Vec<_>>();
    let keys = spans(backend, &keys, widths.keys * size, &mut steps, &mut held)?;
    let values = sequences
        .iter()
        .map(|s| parts(&s.values))
        .collect::<Vec<_>>();
    let values = spans(
        backend,
        &values,
        widths.values * size,
        &mut steps,
        &mut held,
    )?;
    let spans: Vec<[u64; 2]> = keys.into_iter().zip(values).map(|(k, v)| [k, v]).collect();
    let reads = Reads::new(params, sequences, &spans, &reads)?;
    let rows = reads.places.len();
    let tables = Tables {
        blocks: None,
        starts: table(backend, &reads.starts)?,
        ranges: table(backend, &reads.ranges)?,
        spans: [
            table(backend, &reads.spans[0])?,
            table(backend, &reads.spans[1])?,
        ],
        firsts: table(backend, &reads.firsts)?,
        places: table(backend, &reads.places)?,
        at: table(backend, &reads.at)?,
        weights: reads.weights,
    };
    let launches = read_launches(
        backend,
        params,
        combining,
        tables,
        rows,
        [
            Arg::In(Arc::clone(&queries.0)),
            Arg::Out(Arc::clone(&out.0)),
        ],
        norms,
        &held,
        &mut steps,
    )?;
    batch.steps.extend(steps);
    for launch in launches {
        record(batch, launch);
    }
    Ok(())
}

/// What a read by picks takes of its sources: each one's picks and where its sequences' keys and values are, each sequence's first
/// place and rows; each row's place and where its weights start, the reads that rows have at most in all, and their weights; what the
/// launches read through tables, and the copies before them.
struct Gathered {
    picked: Vec<PickedRows>,
    sequences: Vec<(usize, usize)>,
    places: Vec<u64>,
    at: Vec<u64>,
    most: usize,
    weights: usize,
    held: Vec<Arg>,
    steps: Vec<Step>,
}

impl Backend {
    /// What a read of `rows` rows by picks of `sources` takes, the first the step's row `first`; a `latent` one's values are its keys.
    fn gathered(
        &self,
        params: &AttendParams,
        sources: &[PickedSource<'_, Self>],
        (first, rows): (usize, usize),
        latent: bool,
    ) -> Result<Gathered> {
        let widths = params.widths()?;
        let size = params.dtype.size_bytes();
        let mut steps = Vec::new();
        let mut held = Vec::new();
        let mut picked = Vec::with_capacity(sources.len());
        for source in sources {
            let keys: Vec<_> = source.sequences.iter().map(|s| parts(&s.keys)).collect();
            let keys = spans(self, &keys, widths.keys * size, &mut steps, &mut held)?;
            let values = if latent {
                keys.clone()
            } else {
                let values: Vec<_> = source.sequences.iter().map(|s| parts(&s.values)).collect();
                spans(self, &values, widths.values * size, &mut steps, &mut held)?
            };
            let sequences = (source.sequences.iter().zip(keys).zip(values))
                .map(|((s, keys), values)| Held {
                    spans: [keys, values],
                    first: s.first,
                    keys: s.keys.iter().map(|rows| rows.rows).sum(),
                })
                .collect();
            // Ranges are read as ascending picks that the host writes, rows of the call's.
            let (picks, origin, width, order) = match source.reads {
                PickedReads::Listed {
                    picks: (picks, width),
                    order,
                    ..
                } => (Arc::clone(&picks.0), 0, width, order),
                PickedReads::Ranges { rows, width } => {
                    let written = load::u32s(self, &range_picks(rows, width)?)?;
                    (written.0, first, width, PickOrder::Ascending)
                }
            };
            picked.push(PickedRows {
                picks,
                origin,
                width,
                order,
                sequences,
            });
        }
        let sequences: Vec<(usize, usize)> = (sources[0].sequences.iter())
            .map(|s| (s.start, s.rows))
            .collect();
        // Each row reads, of each source, at most its width of picks, the keys it holds and those up to the row's place: a range and a
        // weight a head each.
        let (mut places, mut at, mut most) = (Vec::with_capacity(rows), Vec::new(), 0_usize);
        for (index, &(start, count)) in sequences.iter().enumerate() {
            for place in start..start + count {
                let reads = (picked.iter())
                    .map(|source| {
                        let s = &source.sequences[index];
                        let seen = (place + 1).saturating_sub(s.first);
                        source.width.min(s.keys).min(seen)
                    })
                    .try_fold(0_usize, usize::checked_add);
                places.push(u64_of(place));
                at.push(u64_of(most.checked_mul(params.heads).ok_or_else(too_many)?));
                most = reads
                    .and_then(|reads| most.checked_add(reads))
                    .ok_or_else(too_many)?;
            }
        }
        let weights = most.checked_mul(params.heads).ok_or_else(too_many)?;
        Ok(Gathered {
            picked,
            sequences,
            places,
            at,
            most,
            weights,
            held,
            steps,
        })
    }

    /// Records a latent read [`Weighting::Once`] of `rows` rows of `source`, the first the call's `first` of the step's, as `gathered`
    /// says, into `rows_of` queries and output: a host check of the picks that writes each row's count, then latent attention's
    /// kernels.
    fn read_latent(
        &self,
        batch: &mut Batch,
        params: &AttendParams,
        gathered: Gathered,
        rows_of: [Arg; 2],
        (source, first): (&PickedSource<'_, Self>, usize),
        rows: usize,
    ) -> Result<()> {
        let Gathered {
            picked,
            sequences,
            at,
            weights,
            held,
            steps,
            ..
        } = gathered;
        // Each row's count of picks, two words a `u64`, which the check writes; and its sequence's latents.
        let counts = self.alloc_unset(&TensorDesc::new(
            DType::U32,
            [rows.checked_mul(2).ok_or_else(too_many)?.max(1)],
        ))?;
        let row_spans: Vec<u64> = (picked[0].sequences.iter().zip(&sequences))
            .flat_map(|(s, &(_, rows))| std::iter::repeat_n(s.spans[0], rows))
            .collect();
        let tables = [table(self, &row_spans)?, counts];
        let (own, width) = (&picked[0], source.reads.width());
        let picks = Arc::clone(&own.picks);
        let picks = Arg::At(picks, (first - own.origin) * width * size_of::<u32>());
        let check = Picked {
            sources: picked,
            sequences,
            at: first,
            blocks: None,
            tables: None,
            counts: Some(Arc::clone(&tables[1].0)),
        };
        let launches = latent::launches(
            self,
            Element::new(params.dtype)?,
            (params.heads, params.key, params.scale),
            rows_of,
            (tables, picks, width),
            (&at, weights),
            &held,
            rows,
        )?;
        // The check first: a wrong pick fails the batch before anything is read by it.
        batch.steps.push(Step::Check(Check::Picked(check)));
        batch.steps.extend(steps);
        record(batch, launches.0);
        if let Some(launch) = launches.1 {
            record(batch, launch);
        }
        Ok(())
    }
}

/// Reads by picks weigh `Wide`, in blocks, or `Once` in Native arithmetic: the softmax over all of a row's picks, in one launch of weights and one
/// of values, whose tables a host check makes from the picks once the work before it is done.
impl AttendPicked for Backend {
    fn attend_picked(
        &self,
        batch: &mut Batch,
        params: &AttendParams,
        combining: &Combining<'_, Self>,
        queries: &CacheRows<'_, Self>,
        sources: &[PickedSource<'_, Self>],
        out: &mut Buffer,
    ) -> Result<()> {
        let rows = check_attend_picked(params, combining, queries, sources, out)?;
        let latent = match combining.weighting {
            Weighting::Wide | Weighting::Blocks { .. } => false,
            Weighting::Once { profile } => {
                native(profile, OperandError::ReplayAttention)?;
                true
            }
            Weighting::Staged => {
                return Err(Error::capability(AttentionError::Staged));
            }
        };
        let widths = params.widths()?;
        let size = params.dtype.size_bytes();
        // The call's rows of the step's.
        let first = queries.start;
        let rows_of = [
            Arg::At(Arc::clone(&queries.buffer.0), first * widths.queries * size),
            Arg::OutAt(Arc::clone(&out.0), first * widths.read * size),
        ];
        let gathered = self.gathered(params, sources, (first, rows), latent)?;
        if latent {
            return self.read_latent(batch, params, gathered, rows_of, (&sources[0], first), rows);
        }
        let Gathered {
            picked,
            sequences,
            places,
            at,
            most,
            weights,
            held,
            mut steps,
        } = gathered;
        // Tables of `n` words, two a `u64`.
        let made = |n: usize| self.alloc_unset(&TensorDesc::new(DType::U32, [n.max(1)]));
        let words = most.checked_mul(2).ok_or_else(too_many)?;
        let blocks = if let Weighting::Blocks { slots, .. } = combining.weighting {
            let ids = made(words)?;
            let offsets = at.iter().map(|&v| v / u64_of(params.heads)).collect();
            Some((ids, slots, offsets))
        } else {
            None
        };
        let tables = Tables {
            blocks: blocks.as_ref().map(|(b, _, _)| Buffer(Arc::clone(&b.0))),
            starts: made(rows + 1)?,
            ranges: made(words)?,
            spans: [made(words)?, made(words)?],
            firsts: made(words)?,
            places: table(self, &places)?,
            at: table(self, &at)?,
            weights,
        };
        let check = Picked {
            sources: picked,
            sequences,
            at: first,
            blocks: blocks.map(|(b, slots, offsets)| (b.0, slots, offsets)),
            tables: Some(
                [
                    &tables.starts,
                    &tables.ranges,
                    &tables.spans[0],
                    &tables.spans[1],
                    &tables.firsts,
                ]
                .map(|table| Arc::clone(&table.0)),
            ),
            counts: None,
        };
        let launches = read_launches(
            self, params, combining, tables, rows, rows_of, None, &held, &mut steps,
        )?;
        // The check first: a wrong pick fails the batch before anything is read by it.
        batch.steps.push(Step::Check(Check::Picked(check)));
        batch.steps.extend(steps);
        for launch in launches {
            record(batch, launch);
        }
        Ok(())
    }
}

/// Checks each row's picks of each source on the host, as the CPU does, and writes the tables of the read's kernels from them: each
/// row's ranges, a run of adjacent picks of one source each, with their keys' and values' addresses and their first key's place; or
/// each row's count of picks.
#[derive(Debug)]
pub struct Picked {
    sources: Vec<PickedRows>,
    /// Block ids, slots per block, and where each row starts in the table.
    blocks: Option<(Arc<Allocation>, usize, Vec<u64>)>,
    /// Each sequence's first row's place, and rows.
    sequences: Vec<(usize, usize)>,
    /// The first row of the call, of the picks' rows.
    at: usize,
    /// Starts, ranges, keys' and values' addresses, and first places, as [`Reads`] has them, if they are read.
    tables: Option<[Arc<Allocation>; 5]>,
    /// Each row's count of picks, a `u64`, if they are read.
    counts: Option<Arc<Allocation>>,
}

/// A source's picks, `width` a row in `order`, the first the step's row `origin`, and of each sequence, its keys.
#[derive(Debug)]
struct PickedRows {
    picks: Arc<Allocation>,
    origin: usize,
    width: usize,
    order: PickOrder,
    sequences: Vec<Held>,
}

/// Where the device has a sequence's keys and values, the place of its first and how many there are.
#[derive(Debug)]
struct Held {
    spans: [u64; 2],
    first: usize,
    keys: usize,
}

/// A row of compact block ids. Source padding still consumes logical slots.
struct BlockRow<'a> {
    ids: &'a mut Vec<u64>,
    slots: usize,
    before: usize,
}

impl<'a> BlockRow<'a> {
    /// Skip unused capacity between rows.
    fn start(ids: &'a mut Vec<u64>, offset: u64, slots: usize) -> Result<Self> {
        ids.resize(usize::try_from(offset).map_err(|_| too_many())?, 0);
        Ok(Self {
            ids,
            slots,
            before: 0,
        })
    }

    /// Write one id for each valid pick in this source's prefix.
    fn append(&mut self, width: usize, valid: usize) -> Result<()> {
        let after = self.before.checked_add(width).ok_or_else(too_many)?;
        self.ids
            .extend((0..valid).map(|rank| u64_of((self.before + rank) / self.slots)));
        self.before = after;
        Ok(())
    }
}

impl Picked {
    /// Fails the batch if a row of picks names a place that isn't held or is after the row, isn't in its source's order or names a
    /// place twice, or names one after [`UNPICKED`](rheon_layers::attn::UNPICKED).
    pub fn run(&self) -> Result<()> {
        let words = (self.sources.iter())
            .map(|source| {
                let bytes = source.picks.read()?;
                Ok(bytes
                    .as_chunks()
                    .0
                    .iter()
                    .map(|w| u32::from_le_bytes(*w))
                    .collect::<Vec<u32>>())
            })
            .collect::<Result<Vec<_>>>()?;
        let mut reads = Reads {
            starts: vec![0],
            ..Reads::default()
        };
        let mut block_ids = Vec::new();
        let mut row = self.at;
        let mut counts = Vec::new();
        for (index, &(start, rows)) in self.sequences.iter().enumerate() {
            for place in start..start + rows {
                let mut count: u64 = 0;
                let mut blocks = self
                    .blocks
                    .as_ref()
                    .map(|(_, slots, offsets)| {
                        BlockRow::start(&mut block_ids, offsets[row - self.at], *slots)
                    })
                    .transpose()?;
                for (source, words) in self.sources.iter().zip(&words) {
                    let s = &source.sequences[index];
                    let picks = &words[(row - source.origin) * source.width..][..source.width];
                    let valid = reads.add_picks(picks, place, s, source.order)?;
                    if let Some(blocks) = &mut blocks {
                        blocks.append(source.width, valid)?;
                    }
                    count += u64_of(valid);
                }
                reads.starts.push(u32_of(reads.ranges.len() / 2)?);
                counts.push(count);
                row += 1;
            }
        }
        if let Some((ids, _, _)) = &self.blocks {
            ids.write(0, &le_bytes(&block_ids))?;
        }
        if let Some(out) = &self.counts {
            out.write(0, &le_bytes(&counts))?;
        }
        let Some([starts, ranges, keys, values, firsts]) = &self.tables else {
            return Ok(());
        };
        starts.write(0, &le_bytes(&reads.starts))?;
        ranges.write(0, &le_bytes(&reads.ranges))?;
        keys.write(0, &le_bytes(&reads.spans[0]))?;
        values.write(0, &le_bytes(&reads.spans[1]))?;
        firsts.write(0, &le_bytes(&reads.firsts))
    }
}

/// `values`' little-endian bytes.
fn le_bytes<V: Word>(values: &[V]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(size_of_val(values));
    for v in values {
        v.put(&mut bytes);
    }
    bytes
}

impl Reads {
    /// Adds a row's `picks` of sequence `s` to its ranges, a run of adjacent ones a range, the row at `place`: places of the sequence's
    /// held keys in `order`, none after the row, then [`UNPICKED`](rheon_layers::attn::UNPICKED). Returns how many there are.
    fn add_picks(
        &mut self,
        picks: &[u32],
        place: usize,
        s: &Held,
        order: PickOrder,
    ) -> Result<usize> {
        let places = order.validate_row(picks.iter().copied(), place, s.first, s.keys)?;
        let mut last: Option<usize> = None;
        for &at in &places {
            let index = at - s.first;
            let begin = u32_of(index)?;
            // A run of adjacent picks is one range.
            if last.is_some_and(|l| l + 1 == index) {
                let end = self.ranges.len() - 1;
                self.ranges[end] = begin + 1;
            } else {
                self.ranges.extend([begin, begin + 1]);
                self.spans[0].push(s.spans[0]);
                self.spans[1].push(s.spans[1]);
                self.firsts.push(u64_of(s.first));
            }
            last = Some(index);
        }
        Ok(places.len())
    }
}

/// The rows of each sequence's parts, `width` bytes each, one after another in one buffer; the copies are added to `steps`.
/// Also where each sequence's first row is.
pub fn gather(
    backend: &Backend,
    sequences: &[Vec<Part<'_>>],
    width: usize,
    steps: &mut Vec<Step>,
) -> Result<(Buffer, Vec<usize>)> {
    let rows = sequences
        .iter()
        .flatten()
        .try_fold(0_usize, |all, p| all.checked_add(p.rows));
    let len = rows
        .and_then(|rows| rows.checked_mul(width))
        .ok_or_else(too_many)?;
    let all = backend.alloc_unset(&TensorDesc::new(DType::U8, [len]))?;
    let (mut firsts, mut at) = (Vec::with_capacity(sequences.len()), 0);
    for parts in sequences {
        firsts.push(at);
        for p in parts.iter().filter(|p| p.rows > 0) {
            copy(
                steps,
                p.buffer,
                p.start * width,
                &all,
                at * width,
                p.rows * width,
            );
            at += p.rows;
        }
    }
    Ok((all, firsts))
}

/// Whether `a`'s rows, `width` bytes each, end where `b`'s begin, in one memory.
pub fn adjacent(a: Part<'_>, b: Part<'_>, width: usize) -> bool {
    let (one, two) = (a.buffer.0.as_ref(), b.buffer.0.as_ref());
    let end = one.address() + u64_of((a.start + a.rows) * width);
    one.shares_memory(two) && end == two.address() + u64_of(b.start * width)
}

/// Where the device reads each sequence's rows, `width` bytes each, one after another: in place if its parts are next to each other
/// in one memory, else from a copy of them; the copies are added to `steps`, and what is read to `held`. Nothing is read of a
/// sequence without rows.
pub fn spans(
    backend: &Backend,
    sequences: &[Vec<Part<'_>>],
    width: usize,
    steps: &mut Vec<Step>,
    held: &mut Vec<Arg>,
) -> Result<Vec<u64>> {
    sequences
        .iter()
        .map(|parts| {
            let parts: Vec<Part<'_>> = parts.iter().filter(|p| p.rows > 0).copied().collect();
            let Some(first) = parts.first() else {
                return Ok(0);
            };
            let together = parts
                .windows(2)
                .all(|pair| adjacent(pair[0], pair[1], width));
            if together {
                held.extend(parts.iter().map(|p| Arg::Held(Arc::clone(&p.buffer.0))));
                return Ok(first.buffer.0.address() + u64_of(first.start * width));
            }
            let (all, _) = gather(backend, &[parts], width, steps)?;
            let address = all.0.address();
            held.push(Arg::Held(all.0));
            Ok(address)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use rheon_core::{
        Backend as _, CacheRows, DType, DeviceBuffer as _, Frozen, Queue as _, TensorDesc,
    };
    use rheon_layers::attn::{Attend, AttendParams, Combining, KeyedRows, Weighting, sources::All};

    use crate::{
        Backend, Batch, Buffer,
        queue::{Command, Step},
    };

    use super::BlockRow;

    /// Empty sources and unused slots affect block numbers but leave no entries.
    #[test]
    fn blocks_follow_slots_across_sources() {
        let mut ids = Vec::new();
        let mut first = BlockRow::start(&mut ids, 0, 4).unwrap();
        first.append(2, 1).unwrap();
        first.append(1, 0).unwrap();
        first.append(3, 3).unwrap();
        assert_eq!(ids, [0, 0, 1, 1]);

        let mut next = BlockRow::start(&mut ids, 6, 4).unwrap();
        next.append(2, 0).unwrap();
        next.append(3, 0).unwrap();
        next.append(2, 1).unwrap();
        assert_eq!(ids, [0, 0, 1, 1, 0, 0, 1]);
    }

    const PARAMS: AttendParams = AttendParams {
        dtype: DType::F32,
        heads: 2,
        key_heads: 1,
        key: 4,
        value: 4,
        scale: 0.5,
    };

    /// Bytes that the batch copies.
    fn copied(batch: &Batch) -> usize {
        let copies = batch.steps.iter().filter_map(|step| match step {
            Step::Run(Command::Copy { len, .. }) => Some(*len),
            _ => None,
        });
        copies.sum()
    }

    /// Where a step's row is, after the held rows.
    #[derive(Clone, Copy, Debug)]
    enum Placed {
        /// In a buffer right behind theirs.
        Behind,
        /// In a buffer of its own.
        Apart,
        /// In the same buffer, right after them.
        Sliced,
    }

    /// The `held` rows of `all`, then a step's row: in `next` if it has a buffer of its own, else right after them.
    fn parts<'a>(
        all: &'a Frozen<Buffer>,
        next: Option<&'a Buffer>,
        held: usize,
    ) -> Vec<CacheRows<'a, Backend>> {
        let second = match next {
            Some(next) => CacheRows {
                buffer: next,
                start: 0,
                rows: 1,
            },
            None => CacheRows {
                buffer: &**all,
                start: held,
                rows: 1,
            },
        };
        vec![
            CacheRows {
                buffer: &**all,
                start: 0,
                rows: held,
            },
            second,
        ]
    }

    /// Bytes copied to read a step's row after `held` rows, placed as `placed`.
    fn step_after(backend: &Backend, held: usize, placed: Placed) -> usize {
        let row = TensorDesc::new(DType::F32, [4]);
        let rows = |n: usize| TensorDesc::new(DType::F32, [n, 4]);
        // The held rows' buffer, and the step's if it has one of its own.
        let cache = || -> (Frozen<Buffer>, Option<Buffer>) {
            let room = if matches!(placed, Placed::Behind) {
                row.byte_len()
            } else {
                0
            };
            let all = match placed {
                Placed::Sliced => backend.alloc(&rows(held + 1)).unwrap(),
                Placed::Behind | Placed::Apart => {
                    backend.alloc_with_room(&rows(held), room).unwrap()
                }
            };
            let bytes = all.byte_len();
            let all: Frozen<Buffer> = backend.freeze(None, all, bytes).unwrap();
            let next = match placed {
                Placed::Behind => Some(backend.alloc_after(&all, &row).unwrap().unwrap()),
                Placed::Apart => Some(backend.alloc(&row).unwrap()),
                Placed::Sliced => None,
            };
            (all, next)
        };
        let ((keys, next_keys), (values, next_values)) = (cache(), cache());
        let sequences = [KeyedRows {
            start: held,
            rows: 1,
            first: 0,
            keys: parts(&keys, next_keys.as_ref(), held),
            values: parts(&values, next_values.as_ref(), held),
        }];
        let queries = backend
            .alloc(&TensorDesc::new(DType::F32, [2 * 4]))
            .unwrap();
        let mut out = backend
            .alloc(&TensorDesc::new(DType::F32, [2 * 4]))
            .unwrap();
        let queue = backend.new_queue().unwrap();
        let mut batch = queue.batch();
        let combining = Combining {
            steps: Vec::new(),
            sink: None,
            weighting: Weighting::Wide,
        };
        Attend::<All>::attend(
            backend,
            &mut batch,
            &PARAMS,
            &(),
            &combining,
            &queries,
            &sequences,
            &mut out,
        )
        .unwrap();
        copied(&batch)
    }

    /// Keys and values right behind the cached ones, in a buffer of their own or the same, are read where they are; others are
    /// copied, all of them.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn rows_behind_the_cache_are_read_in_place() {
        let backend = Backend::new().unwrap();
        for held in [1, 100, 10_000] {
            assert_eq!(step_after(&backend, held, Placed::Behind), 0, "{held}");
            assert_eq!(step_after(&backend, held, Placed::Sliced), 0, "{held}");
            assert_eq!(
                step_after(&backend, held, Placed::Apart),
                2 * (held + 1) * 16,
                "{held}"
            );
        }
    }
}
