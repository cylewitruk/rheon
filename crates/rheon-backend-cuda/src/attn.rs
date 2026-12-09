//! Attention's steps: rotation by position, and reading keys and values. Each sequence's keys and values are first copied, one
//! after another, into one buffer of each.

use std::sync::Arc;

use rheon_core::{
    CacheRows, DType, Error, Result, TensorDesc,
    backend::{Backend as _, DeviceBuffer as _},
};
use rheon_layers_attn::{
    Attend, AttendParams, Combining, KeyedRows, Rotate, RotateParams, ScoreStep, Sources, Span,
    check_attend, check_rotate,
};

use crate::{
    Backend, Batch, Buffer,
    base::{Element, Family, launch_over, record, u64_of, unary_args},
    kernels::Arg,
    queue::{Step, copy},
    tables::table,
};

const ROTATE: Family = Family::new("rotate_f32", "rotate_bf16");
const ATTEND_WEIGHTS: Family = Family::new("attend_weights_f32", "attend_weights_bf16");
const ATTEND_VALUES: Family = Family::new("attend_values_f32", "attend_values_bf16");

/// How a step changes a score, as the kernels name it.
const EACH: u32 = 0;
const OFFSET: u32 = 1;
const DISTANCE: u32 = 2;

/// A call that needs more than memory can number.
pub fn too_many() -> Error {
    Error::Shape("too many keys to read".into())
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

/// The last `n` rows of `parts`, which hold at least as many.
pub fn last<'a>(parts: &[Part<'a>], mut n: usize) -> Vec<Part<'a>> {
    let mut last = Vec::new();
    for part in parts.iter().rev() {
        let rows = part.rows.min(n);
        if rows > 0 {
            last.push(Part {
                start: part.start + part.rows - rows,
                rows,
                ..*part
            });
        }
        n -= rows;
    }
    last.reverse();
    last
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
        let t = Element::new(params.dtype)?;
        check_rotate::<Self>(params, frequencies, spans, x, out)?;
        if !params.plain() {
            return Err(Error::Unsupported(
                "rotations other than of a head's first channels, paired by halves",
            ));
        }
        let places: Vec<u64> = spans
            .iter()
            .flat_map(|s| (s.start..s.start + s.rows).map(u64_of))
            .collect();
        let rows = places.len();
        let places = table(self, &places)?;
        let shape =
            [rows, params.heads, params.dim, params.rotated / 2].map(|n| Arg::U64(u64_of(n)));
        let mut args = vec![
            Arg::In(Arc::clone(&x.0)),
            Arg::In(Arc::clone(&frequencies.0)),
            Arg::In(places.0),
            Arg::Out(Arc::clone(&out.0)),
        ];
        args.extend(shape);
        let launch = launch_over(self, t, ROTATE, rows * params.heads * params.dim, args)?;
        record(batch, launch);
        Ok(())
    }
}

/// What each row reads, as tables of the kernels.
#[derive(Default)]
struct Reads {
    /// Where each row's ranges start, and after the last row where they end.
    starts: Vec<u32>,
    /// `[begin, end)` of each range, as rows of the gathered keys.
    ranges: Vec<u32>,
    /// Each row's place in its sequence.
    places: Vec<u64>,
    /// The place of each row's sequence's first key.
    firsts: Vec<u64>,
    /// Where the device has each row's sequence's keys, and its values.
    spans: [Vec<u64>; 2],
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
        reads: &[Vec<std::ops::Range<usize>>],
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
                    count = count.checked_add(range.len()).ok_or_else(too_many)?;
                }
                all.starts.push(u32_of(all.ranges.len() / 2)?);
                all.places.push(u64_of(place));
                all.firsts.push(u64_of(s.first));
                all.spans[0].push(keys);
                all.spans[1].push(values);
                all.at.push(u64_of(all.weights));
                let weights = count.checked_mul(params.heads).ok_or_else(too_many)?;
                all.weights = all.weights.checked_add(weights).ok_or_else(too_many)?;
            }
        }
        Ok(all)
    }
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
    let steps_arg = u32::try_from(count).map_err(|_| Error::Shape("too many steps".into()))?;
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
        let t = Element::new(params.dtype)?;
        let reads = check_attend::<S, Self>(params, sources, combining, queries, sequences, out)?;
        let widths = params.widths()?;
        let size = params.dtype.size_bytes();
        // Recorded once the launches are ready, so a failure leaves the batch as it was.
        let mut steps = Vec::new();
        let mut held = Vec::new();
        let keys = sequences.iter().map(|s| parts(&s.keys)).collect::<Vec<_>>();
        let keys = spans(self, &keys, widths.keys * size, &mut steps, &mut held)?;
        let values = sequences
            .iter()
            .map(|s| parts(&s.values))
            .collect::<Vec<_>>();
        let values = spans(self, &values, widths.values * size, &mut steps, &mut held)?;
        let spans: Vec<[u64; 2]> = keys.into_iter().zip(values).map(|(k, v)| [k, v]).collect();
        let reads = Reads::new(params, sequences, &spans, &reads)?;
        let rows = reads.places.len();

        let scratch = reads
            .weights
            .checked_mul(size_of::<f64>())
            .ok_or_else(too_many)?;
        let scratch = self.alloc_unset(&TensorDesc::new(DType::U8, [scratch]))?;
        let (starts, ranges, at) = (
            table(self, &reads.starts)?,
            table(self, &reads.ranges)?,
            table(self, &reads.at)?,
        );
        let shared = |widths: usize| {
            [rows, params.heads, params.key_heads, widths].map(|n| Arg::U64(u64_of(n)))
        };

        let mut args = vec![
            Arg::In(Arc::clone(&queries.0)),
            Arg::In(table(self, &reads.spans[0])?.0),
            Arg::In(Arc::clone(&starts.0)),
            Arg::In(Arc::clone(&ranges.0)),
            Arg::In(table(self, &reads.places)?.0),
            Arg::In(table(self, &reads.firsts)?.0),
        ];
        args.extend(score_steps(self, combining, params.heads, &mut steps)?);
        args.extend([Arg::Out(Arc::clone(&scratch.0)), Arg::In(Arc::clone(&at.0))]);
        args.extend(shared(params.key));
        args.push(Arg::F32(params.scale));
        args.extend(held.iter().cloned());
        let weighed = launch_over(self, t, ATTEND_WEIGHTS, rows * params.heads, args)?;

        let mut args = vec![
            Arg::In(table(self, &reads.spans[1])?.0),
            Arg::In(starts.0),
            Arg::In(ranges.0),
            Arg::In(scratch.0),
            Arg::In(at.0),
            Arg::Out(Arc::clone(&out.0)),
        ];
        args.extend(shared(params.value));
        args.extend(held.iter().cloned());
        let read = launch_over(
            self,
            t,
            ATTEND_VALUES,
            rows * params.heads * params.value,
            args,
        )?;

        batch.steps.extend(steps);
        record(batch, weighed);
        record(batch, read);
        Ok(())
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
            // Each part's rows end where the next one's begin, in one memory.
            let together = parts.windows(2).all(|pair| {
                let (a, b) = (pair[0].buffer.0.as_ref(), pair[1].buffer.0.as_ref());
                let end = a.address() + u64_of((pair[0].start + pair[0].rows) * width);
                a.shares_memory(b) && end == b.address() + u64_of(pair[1].start * width)
            });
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
    use rheon_layers_attn::{Attend, AttendParams, Combining, KeyedRows, Weighting, sources::All};

    use crate::{
        Backend, Batch, Buffer,
        queue::{Command, Step},
    };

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
