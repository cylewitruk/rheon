//! Attention's steps.

use std::ops::Range;

use rheon_core::{DType, Error, Result, TensorDesc, backend::DeviceBuffer as _};
use rheon_layers::{
    attn::{
        Attend, AttendBack, AttendGradients, AttendParams, AttendPicked, CacheRows, Combining,
        KeyedRows, MaskBlocks, PickBest, PickOrder, PickParams, PickedReads, PickedSource,
        PoolGated, PoolParams, Rotate, RotateBack, RotateParams, Rounding, ScoreStep, Sources,
        Span, UNPICKED, Unrotate, Weighting, best_blocks, check_attend, check_attend_back,
        check_attend_picked, check_mask_blocks, check_pick_best, check_pool_gated, check_rotate,
    },
    base::{Contribution, Unary},
};

use crate::{
    Backend, Batch, Buffer, Command, Uses,
    attn::{self, Segment},
    back::{Out, slope},
    cores,
    element::{Element, decode},
    math::{self, dot, maximum, unary},
};

/// A sparse attention row has invalid picks.
#[derive(Debug, thiserror::Error)]
pub enum AttentionError {
    /// The row length disagrees with its picks.
    #[error("row {place} reads {length} of {actual} picks")]
    Length {
        /// Query row.
        place: usize,
        /// Length in elements.
        length: usize,
        /// Observed value.
        actual: usize,
    },
    /// The key is absent or in the future.
    #[error("row {place} picks {pick} with {held} keys starting at {first}")]
    Pick {
        /// Query row.
        place: usize,
        /// Selected key.
        pick: u32,
        /// First retained key.
        first: usize,
        /// Number of retained keys.
        held: usize,
    },
    /// A pick follows the end marker.
    #[error("row {place} picks after its last")]
    Trailing {
        /// Query row.
        place: usize,
    },
    /// Picks violate the required order or contain duplicates.
    #[error("row {place} picks {places:?}, not each once in {order:?}")]
    Order {
        /// Query row.
        place: usize,
        /// Keys in pick order.
        places: Vec<usize>,
        /// Required pick order.
        order: PickOrder,
    },
}

pub enum Op {
    /// Turned by each angle, or by its opposite for a `sign` of `-1`.
    Rotate {
        t: Element,
        params: RotateParams,
        frequencies: Buffer,
        spans: Vec<Span>,
        x: Buffer,
        out: Buffer,
        sign: f32,
    },
    RotateBack {
        params: RotateParams,
        frequencies: Buffer,
        spans: Vec<Span>,
        dy: Buffer,
        dx: Out,
    },
    PoolGated {
        t: Element,
        inputs: Element,
        params: PoolParams,
        values: Buffer,
        gates: Buffer,
        offset: Option<Buffer>,
        out: Buffer,
    },
    PickBest {
        params: PickParams,
        scores: Buffer,
        counts: Buffer,
        mask: Option<Buffer>,
        out: Buffer,
    },
    MaskBlocks {
        params: PickParams,
        block: usize,
        picks: Buffer,
        out: Buffer,
    },
    Attend {
        t: Element,
        params: AttendParams,
        steps: Vec<Step>,
        sink: Option<Buffer>,
        queries: Buffer,
        sequences: Vec<Keyed>,
        /// What each row reads, if another op wrote it: of each source, its sequences, and `u32` places of them, so many a row; else
        /// each of `sequences`' `reads`.
        picks: Vec<Picked>,
        /// The first row of the call, of `queries`, `out` and each source's picks.
        at: usize,
        out: Buffer,
        /// Where each row's and head's normalization goes, if anywhere.
        norms: Option<Buffer>,
        /// How weights meet values: in blocks of picks only by a read of picks.
        weighting: Weighting,
    },
    AttendBack(Box<Back>),
}

pub enum Step {
    Each(Unary),
    Offset(Buffer),
    Distance(Buffer),
}

/// How a read by picks weighs: [`Weighting`] with what it needs.
#[derive(Clone, Copy)]
enum Read {
    Wide,
    /// Slots of a block, and what weights are rounded to.
    Blocks(usize, Element),
    Latent(Rounding),
}

/// One source that rows read by picks: its sequences, and what each row reads in them.
pub struct Picked {
    sequences: Vec<Keyed>,
    given: Given,
}

/// What each row of a source reads.
enum Given {
    /// Each of the step's rows' picks, `width` a row, in `order`; and each of the call's rows' count of them, if given.
    Listed {
        picks: Buffer,
        width: usize,
        order: PickOrder,
        lengths: Option<Vec<usize>>,
    },
    /// Each of the call's rows' range of places, `width` at most.
    Ranges {
        rows: Vec<Range<usize>>,
        width: usize,
    },
}

impl Given {
    const fn width(&self) -> usize {
        match self {
            Self::Listed { width, .. } | Self::Ranges { width, .. } => *width,
        }
    }
}

/// What a row reads of a source: indices among its sequence's keys.
enum RowReads {
    /// In the order of its picks.
    Listed(Vec<usize>),
    /// One after another.
    Range(Range<usize>),
}

impl RowReads {
    fn len(&self) -> usize {
        match self {
            Self::Listed(at) => at.len(),
            Self::Range(range) => range.len(),
        }
    }

    /// The rows of `rows` that it reads, in its order, each `width` values.
    fn read(&self, t: Element, rows: &[Segment], width: usize) -> Vec<f32> {
        match self {
            Self::Listed(at) => attn::read_picked(t, rows, width, at),
            Self::Range(range) => attn::read_range(t, rows, width, range.clone()),
        }
    }

    /// Its indices, in its order.
    fn indices(&self) -> impl Iterator<Item = usize> + '_ {
        let (listed, range) = match self {
            Self::Listed(at) => (Some(at.iter().copied()), None),
            Self::Range(range) => (None, Some(range.clone())),
        };
        listed
            .into_iter()
            .flatten()
            .chain(range.into_iter().flatten())
    }
}

/// One sequence's keys and values, and what each of its rows reads of them.
pub struct Keyed {
    start: usize,
    rows: usize,
    first: usize,
    /// Keys there are.
    held: usize,
    keys: Vec<Segment>,
    values: Vec<Segment>,
    /// Of each row, unless it reads what picks name.
    reads: Vec<Vec<Range<usize>>>,
}

impl Op {
    #[expect(clippy::too_many_lines, reason = "one arm per command")]
    pub fn run(self) -> Result<()> {
        match self {
            Self::Rotate {
                t,
                params,
                frequencies,
                spans,
                x,
                out,
                sign,
            } => {
                let values = turned(&params, &frequencies, &spans, &t.read(&x), sign);
                t.write(&out, &values)
            }
            Self::RotateBack {
                params,
                frequencies,
                spans,
                dy,
                dx,
            } => dx.put(turned(
                &params,
                &frequencies,
                &spans,
                &Element::F32.read(&dy),
                -1.0,
            )),
            Self::Attend {
                t,
                params,
                steps,
                sink,
                queries,
                sequences,
                picks,
                at,
                out,
                norms,
                weighting,
            } => {
                let combining = loaded(&steps, sink.as_ref());
                // The call's rows of the step's.
                let query = params.heads * params.key;
                let count = sequences.iter().map(|s| s.rows).sum::<usize>();
                let queries = t.read_part(&queries, at * query..(at + count) * query);
                let mut rows = queries.chunks_exact(query);
                let widths = (
                    params.key_heads * params.key,
                    params.key_heads * params.value,
                );
                // Owned, so that no lock is held while others are taken. Of each source, what each sequence's rows read.
                let picked = (picks.iter())
                    .map(|source| match &source.given {
                        Given::Listed {
                            picks,
                            width,
                            order,
                            lengths,
                        } => {
                            let words = picks.lock();
                            let mut rows = words.chunks_exact(width * 4).skip(at);
                            let mut lengths = lengths.iter().flatten();
                            (source.sequences.iter())
                                .map(|s| {
                                    let places = s.start..s.start + s.rows;
                                    // Places first: `zip` takes a row of picks before it finds the places ended.
                                    let rows = places.zip(rows.by_ref());
                                    rows.map(|(place, words)| {
                                        let at = row_picks(words, place, s, *order)?;
                                        match lengths.next() {
                                            Some(&length) if length != at.len() => {
                                                Err(Error::mismatch(AttentionError::Length {
                                                    place,
                                                    length,
                                                    actual: at.len(),
                                                }))
                                            }
                                            _ => Ok(RowReads::Listed(at)),
                                        }
                                    })
                                    .collect::<Result<Vec<_>>>()
                                })
                                .collect::<Result<Vec<_>>>()
                        }
                        // Checked when the call was made: places that each sequence holds.
                        Given::Ranges { rows, .. } => {
                            let mut rows = rows.iter();
                            let sequences = source.sequences.iter().map(|s| {
                                let own = rows.by_ref().take(s.rows);
                                own.map(|range| {
                                    RowReads::Range(range.start - s.first..range.end - s.first)
                                })
                                .collect()
                            });
                            Ok(sequences.collect())
                        }
                    })
                    .collect::<Result<Vec<_>>>()?;
                let read = match weighting {
                    Weighting::Wide => Read::Wide,
                    Weighting::Blocks { slots, rounded } => {
                        Read::Blocks(slots, Element::new(rounded)?)
                    }
                    Weighting::Once { .. } => Read::Latent(Rounding::Once),
                    Weighting::Staged => Read::Latent(Rounding::Staged),
                };
                // Multiplications of a row that reads so many keys.
                let width = params.heads.saturating_mul(params.key + params.value);
                let work = |keys: usize| width.saturating_mul(keys);
                let (mut values, mut normalized) = (Vec::new(), Vec::new());
                let mut extend = |read: Vec<(Vec<f32>, Option<Vec<f64>>)>| {
                    for (row, own) in read {
                        values.extend(row);
                        normalized.extend(own.into_iter().flatten());
                    }
                };
                for (i, s) in sequences.iter().enumerate() {
                    if picked.is_empty() {
                        // Every key and value, once for all rows.
                        let keys = attn::read(t, &s.keys, widths.0);
                        let held = attn::read(t, &s.values, widths.1);
                        let rows: Vec<_> =
                            s.reads.iter().zip(rows.by_ref()).zip(s.start..).collect();
                        let most = keys.len() / widths.0;
                        extend(cores::flat_map(
                            &rows,
                            work(most),
                            |((reads, row), place)| {
                                let at = reads.iter().cloned().flatten();
                                let places = at.map(|at| (at, s.first + at));
                                let read = (&keys[..], &held[..], place);
                                let mut own = norms.is_some().then(Vec::new);
                                let row = attended(
                                    t,
                                    &params,
                                    &combining,
                                    row,
                                    read,
                                    &places,
                                    own.as_mut(),
                                );
                                [(row, own)]
                            },
                        ));
                        continue;
                    }
                    // Only the keys and values that a row picks, of each source in order.
                    let rows = rows.by_ref().take(s.rows).zip(s.start..).enumerate();
                    let rows: Vec<_> = rows.collect();
                    let most = (picks.iter()).fold(0, |sum: usize, source| {
                        sum.saturating_add(source.given.width())
                    });
                    extend(cores::flat_map(&rows, work(most), |(r, (row, place))| {
                        let (mut keys, mut held, mut places) = (Vec::new(), Vec::new(), Vec::new());
                        // Each pick's slot: the widths of the sources before its own, and its rank there.
                        let (mut slots, mut before) = (Vec::new(), 0);
                        // A latent read's values are its keys, and it needs neither places nor slots; only blocks need slots.
                        let latent = matches!(read, Read::Latent(_));
                        let in_blocks = matches!(read, Read::Blocks(..));
                        for (source, picked) in picks.iter().zip(&picked) {
                            let (s, at) = (&source.sequences[i], &picked[i][r]);
                            keys.extend(at.read(t, &s.keys, widths.0));
                            if !latent {
                                held.extend(at.read(t, &s.values, widths.1));
                                places.extend(at.indices().map(|at| s.first + at));
                            }
                            if in_blocks {
                                slots.extend((0..at.len()).map(|rank| before + rank));
                            }
                            before += source.given.width();
                        }
                        let reading = (&keys[..], &held[..], place);
                        let mut own = norms.is_some().then(Vec::new);
                        let row = match read {
                            Read::Blocks(block, rounded) => {
                                let at = (&places[..], &slots[..]);
                                blocked(t, &params, &combining, row, reading, at, (block, rounded))
                            }
                            Read::Latent(rounding) => {
                                let keys: Vec<&[f32]> = keys.chunks_exact(params.key).collect();
                                let heads = row.chunks_exact(params.key);
                                let heads = heads.flat_map(|query| {
                                    latent_head(t, params.scale, rounding, query, &keys)
                                });
                                heads.collect()
                            }
                            Read::Wide => {
                                let places = places.iter().copied().enumerate();
                                attended(
                                    t,
                                    &params,
                                    &combining,
                                    row,
                                    reading,
                                    &places,
                                    own.as_mut(),
                                )
                            }
                        };
                        [(row, own)]
                    }));
                }
                if let Some(norms) = norms {
                    let bytes: Vec<u8> = normalized.iter().flat_map(|v| v.to_le_bytes()).collect();
                    norms.overwrite(&bytes)?;
                }
                let row = params.heads * params.value;
                t.write_part(&out, at * row, &values)
            }
            Self::AttendBack(back) => back.run(),
            Self::PoolGated {
                t,
                inputs,
                params,
                values,
                gates,
                offset,
                out,
            } => {
                let (values, gates) = (inputs.read(&values), inputs.read(&gates));
                let offset =
                    offset.map_or_else(|| vec![0.0; params.block * params.width], |o| o.f32s());
                let block = params.block * params.width;
                let pooled: Vec<f32> = (values.chunks_exact(block).zip(gates.chunks_exact(block)))
                    .flat_map(|(v, g)| pooled(&params, v, g, &offset))
                    .collect();
                t.write(&out, &pooled)
            }
            Self::PickBest {
                params,
                scores,
                counts,
                mask,
                out,
            } => {
                let (scores, counts) = (scores.f32s(), decode(&counts.lock(), u32::from_le_bytes));
                let mask = mask.map(|mask| mask.bytes());
                let (mut ranked, mut kept, mut words) = (Vec::new(), Vec::new(), Vec::new());
                for (r, (row, &count)) in
                    scores.chunks_exact(params.places).zip(&counts).enumerate()
                {
                    let count = (count as usize).min(params.places);
                    let allowed = |place: &usize| {
                        mask.as_ref()
                            .is_none_or(|m| m[r * params.places + place] != 0)
                    };
                    let eligible: Vec<usize> = (0..count).filter(allowed).collect();
                    best_blocks(
                        eligible.len(),
                        params.keep,
                        params.order,
                        |i| row[eligible[i]],
                        &mut ranked,
                        &mut kept,
                    );
                    let picks = kept
                        .iter()
                        .map(|&i| u32::try_from(eligible[i]).unwrap_or(UNPICKED));
                    let row: Vec<u32> = picks
                        .chain(std::iter::repeat(UNPICKED))
                        .take(params.keep)
                        .collect();
                    words.extend(row.iter().flat_map(|w| w.to_le_bytes()));
                }
                out.overwrite(&words)
            }
            Self::MaskBlocks {
                params,
                block,
                picks,
                out,
            } => {
                let picks = decode(&picks.lock(), u32::from_le_bytes);
                let mut mask = vec![0u8; out.byte_len()];
                if params.places == 0 {
                    return out.overwrite(&mask);
                }
                for (row, picks) in mask
                    .chunks_exact_mut(params.places)
                    .zip(picks.chunks_exact(params.keep))
                {
                    for &pick in picks.iter().filter(|&&p| p != UNPICKED) {
                        let first = (pick as usize).saturating_mul(block).min(params.places);
                        let last = first.saturating_add(block).min(params.places);
                        row[first..last].fill(1);
                    }
                }
                out.overwrite(&mask)
            }
        }
    }
}

/// A read's backward.
pub struct Back {
    t: Element,
    params: AttendParams,
    steps: Vec<Step>,
    sink: Option<Buffer>,
    queries: Buffer,
    norms: Buffer,
    sequences: Vec<Keyed>,
    dy: Buffer,
    dqueries: Option<Out>,
    /// Of each sequence's keys and values.
    keyed: Vec<[Option<Out>; 2]>,
}

impl Back {
    fn run(self) -> Result<()> {
        let Self {
            t,
            params,
            steps,
            sink,
            queries,
            norms,
            sequences,
            dy,
            dqueries,
            keyed,
        } = self;
        let combining = loaded(&steps, sink.as_ref());
        let (queries, dy) = (t.read(&queries), Element::F32.read(&dy));
        let norms = decode(&norms.lock(), f64::from_le_bytes);
        let mut rows = queries
            .chunks_exact(params.heads * params.key)
            .zip(dy.chunks_exact(params.heads * params.value))
            .zip(norms.chunks_exact(2 * params.heads));
        let widths = (
            params.key_heads * params.key,
            params.key_heads * params.value,
        );
        let mut dq = dqueries.as_ref().map(|_| Vec::with_capacity(queries.len()));
        for (s, [dkeys, dvalues]) in sequences.iter().zip(keyed) {
            let keys = attn::read(t, &s.keys, widths.0);
            // Values are read only for the scores' gradients.
            let scored = dqueries.is_some() || dkeys.is_some();
            let held = if scored {
                attn::read(t, &s.values, widths.1)
            } else {
                Vec::new()
            };
            let mut sums = (
                dkeys.as_ref().map(|_| vec![0.0_f64; keys.len()]),
                dvalues.as_ref().map(|_| vec![0.0_f64; s.held * widths.1]),
            );
            for ((reads, ((row, dy), norms)), place) in
                s.reads.iter().zip(rows.by_ref()).zip(s.start..)
            {
                let places = reads.iter().cloned().flatten().map(|at| (at, s.first + at));
                attended_back(
                    &params,
                    &combining,
                    ([row, dy], norms),
                    (&keys, &held, place),
                    &places,
                    [dq.as_mut(), sums.0.as_mut(), sums.1.as_mut()],
                );
            }
            #[expect(clippy::cast_possible_truncation, reason = "rounded once")]
            let narrow = |sums: Vec<f64>| sums.into_iter().map(|v| v as f32).collect();
            for (out, sums) in [(dkeys, sums.0), (dvalues, sums.1)] {
                if let (Some(out), Some(sums)) = (out, sums) {
                    out.put(narrow(sums))?;
                }
            }
        }
        match (dqueries, dq) {
            #[expect(clippy::cast_possible_truncation, reason = "rounded once")]
            (Some(out), Some(dq)) => out.put(dq.into_iter().map(|v| v as f32).collect()),
            _ => Ok(()),
        }
    }
}

/// The rows of `values` of a rotation's `spans`, each turned by `frequencies` (a buffer of them) at its place, the opposite way for a
/// `sign` of `-1`.
fn turned(
    params: &RotateParams,
    frequencies: &Buffer,
    spans: &[Span],
    values: &[f32],
    sign: f32,
) -> Vec<f32> {
    let frequencies = frequencies.f32s();
    let places = (spans.iter()).flat_map(|s| (0..s.rows).map(move |j| s.start + params.stride * j));
    values
        .chunks_exact(params.heads * params.dim)
        .zip(places)
        .flat_map(|(row, place)| rotated(row, (params, &frequencies), place, sign))
        .collect()
}

/// Each head of `row` with the channels `params` turns turned by `frequencies`, one per pair, at `place`; the opposite way for a `sign` of
/// `-1`.
fn rotated(
    row: &[f32],
    (params, frequencies): (&RotateParams, &[f32]),
    place: usize,
    sign: f32,
) -> Vec<f32> {
    let turns: Vec<(f32, f32)> = frequencies
        .iter()
        .map(|f| {
            #[expect(clippy::cast_precision_loss, reason = "a place is rounded to f32")]
            let angle = f64::from(place as f32 * f);
            // Closer than `f32`'s own.
            #[expect(clippy::cast_possible_truncation, reason = "rounded")]
            let turn = (sign * angle.sin() as f32, angle.cos() as f32);
            turn
        })
        .collect();
    let mut out = row.to_vec();
    for (head, turned) in row
        .chunks_exact(params.dim)
        .zip(out.chunks_exact_mut(params.dim))
    {
        for (i, (sin, cos)) in turns.iter().enumerate() {
            let (a, b) = params.pair(i);
            let (x, y) = (head[a], head[b]);
            turned[a] = x * cos - y * sin;
            turned[b] = y * cos + x * sin;
        }
    }
    out
}

/// A block's rows, `values` and `gates`, pooled: each channel weighted by a softmax over the block of its gates plus `offset`, as
/// [`PoolGated`] says.
fn pooled(params: &PoolParams, values: &[f32], gates: &[f32], offset: &[f32]) -> Vec<f32> {
    let w = params.width;
    (0..w)
        .map(|c| {
            let logits: Vec<f32> = (0..params.block)
                .map(|j| gates[j * w + c] + offset[j * w + c])
                .collect();
            let top = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = logits.iter().map(|g| (g - top).exp()).collect();
            let total: f32 = exps.iter().sum();
            (exps.iter().enumerate()).fold(params.from.zero(), |sum, (j, e)| {
                sum + e / total * values[j * w + c]
            })
        })
        .collect()
}

/// `steps` and `sink`, with their values.
fn loaded(steps: &[Step], sink: Option<&Buffer>) -> (Vec<Loaded>, Option<Vec<f32>>) {
    let steps = steps.iter().map(|step| match step {
        Step::Each(op) => Loaded::Each(*op),
        Step::Offset(buffer) => Loaded::Offset(buffer.f32s()),
        Step::Distance(buffer) => Loaded::Distance(buffer.f32s()),
    });
    (steps.collect(), sink.map(Buffer::f32s))
}

/// A step with its values, one per head.
enum Loaded {
    Each(Unary),
    Offset(Vec<f32>),
    Distance(Vec<f32>),
}

impl Loaded {
    /// The step of a score, for a key that is `distance` places before the row.
    fn of(&self, score: f32, head: usize, distance: f32) -> f32 {
        match self {
            Self::Each(op) => unary(Element::F32, *op, score),
            Self::Offset(values) => score + values[head],
            Self::Distance(values) => score + values[head] * distance,
        }
    }
}

/// What the heads of the row at `place` read: the keys and values that `places` gives, each one's index in `keys` and `values`, and its
/// place. Adds each head's normalization to `norms`, if given: its largest score and its sum.
fn attended(
    t: Element,
    p: &AttendParams,
    (steps, sinks): &(Vec<Loaded>, Option<Vec<f32>>),
    row: &[f32],
    (keys, values, place): (&[f32], &[f32], usize),
    places: &(impl Iterator<Item = (usize, usize)> + Clone),
    mut norms: Option<&mut Vec<f64>>,
) -> Vec<f32> {
    let shared = p.heads / p.key_heads;
    let of = |width: usize, at: usize, head: usize| {
        let at = (at * p.key_heads + head / shared) * width;
        at..at + width
    };
    let mut out = Vec::with_capacity(p.heads * p.value);
    for (head, query) in row.chunks_exact(p.key).enumerate() {
        let scores: Vec<f32> = places
            .clone()
            .map(|(at, key)| {
                let distance = distance(place, key);
                let score = p.scale * dot(query, &keys[of(p.key, at, head)]);
                steps
                    .iter()
                    .fold(score, |score, step| step.of(score, head, distance))
            })
            .collect();
        let (weights, top, total) = softmax(&scores, sinks.as_ref().map(|sinks| sinks[head]));
        if let Some(norms) = norms.as_mut() {
            norms.extend([f64::from(top), total]);
        }
        let mut sums = vec![0.0_f64; p.value];
        for ((at, _), weight) in places.clone().zip(&weights) {
            for (sum, v) in sums.iter_mut().zip(&values[of(p.value, at, head)]) {
                *sum += weight * f64::from(*v);
            }
        }
        out.extend(sums.into_iter().map(|sum| t.round_wide(sum)));
    }
    out
}

/// What the heads of the row at `place` read, as [`Weighting::Blocks`] weighs it: the keys and values at each index of `places`, each
/// pick's place, in the slots `slots`, in blocks of `block` slots, each weight rounded to `rounded`.
fn blocked(
    t: Element,
    p: &AttendParams,
    (steps, sinks): &(Vec<Loaded>, Option<Vec<f32>>),
    row: &[f32],
    (keys, values, place): (&[f32], &[f32], usize),
    (places, slots): (&[usize], &[usize]),
    (block, rounded): (usize, Element),
) -> Vec<f32> {
    if places.is_empty() {
        return vec![0.0; p.heads * p.value];
    }
    let shared = p.heads / p.key_heads;
    let of = |width: usize, at: usize, head: usize| {
        let at = (at * p.key_heads + head / shared) * width;
        at..at + width
    };
    let picks: Vec<(usize, usize, usize)> = (places.iter().zip(slots).enumerate())
        .map(|(at, (&key, &slot))| (at, key, slot))
        .collect();
    let mut out = Vec::with_capacity(p.heads * p.value);
    for (head, query) in row.chunks_exact(p.key).enumerate() {
        let (mut largest, mut denominator) = (-1e30_f32, 0.0_f32);
        let mut sums = vec![0.0_f32; p.value];
        for picked in picks.chunk_by(|a, b| a.2 / block == b.2 / block) {
            let scores: Vec<f32> = (picked.iter())
                .map(|&(at, key, _)| {
                    let score = p.scale * dot(query, &keys[of(p.key, at, head)]);
                    let distance = distance(place, key);
                    steps
                        .iter()
                        .fold(score, |score, step| step.of(score, head, distance))
                })
                .collect();
            let top = scores.iter().copied().fold(largest, maximum);
            let rescale = (largest - top).exp();
            let weights: Vec<f32> = scores.iter().map(|score| (score - top).exp()).collect();
            let sum: f32 = weights.iter().sum();
            denominator = rescale * denominator + sum;
            let mut products = vec![0.0_f32; p.value];
            for (&(at, _, _), weight) in picked.iter().zip(&weights) {
                let weight = rounded.round(*weight);
                for (product, value) in products.iter_mut().zip(&values[of(p.value, at, head)]) {
                    *product += weight * value;
                }
            }
            for (total, product) in sums.iter_mut().zip(products) {
                *total = rescale * *total + product;
            }
            largest = top;
        }
        if let Some(sinks) = sinks {
            denominator += (sinks[head] - largest).exp();
        }
        out.extend(sums.into_iter().map(|total| t.round(total / denominator)));
    }
    out
}

/// What one head of a latent read reads of `keys`, which are its values, with `query`, as [`Weighting::Once`] or, if `rounding` is
/// staged, [`Weighting::Staged`] says.
fn latent_head(
    t: Element,
    scale: f32,
    rounding: Rounding,
    query: &[f32],
    keys: &[&[f32]],
) -> Vec<f32> {
    let inner = |v: f32| match rounding {
        Rounding::Once => v,
        Rounding::Staged => t.round(v),
    };
    let scale = inner(scale);
    let q: Vec<f32> = query.iter().map(|q| inner(scale * q)).collect();
    let scores: Vec<f32> = keys.iter().map(|key| inner(dot(&q, key))).collect();
    let weights: Vec<f32> = math::softmax(&scores).into_iter().map(inner).collect();
    let mut out = vec![0.0_f32; query.len()];
    for (weight, key) in weights.iter().zip(keys) {
        for (o, k) in out.iter_mut().zip(*key) {
            *o += weight * k;
        }
    }
    out.iter().map(|&v| t.round(v)).collect()
}

/// How many places `key` is before `row`, or less than zero after it.
#[expect(clippy::cast_precision_loss, reason = "rounded once")]
fn distance(row: usize, key: usize) -> f32 {
    let far = row.abs_diff(key) as f32;
    if key > row { -far } else { far }
}

/// The softmax of `scores` and `sink`, without the sink's, and its largest score and sum. Its sum is `f64`, as one large term would
/// swallow small ones.
fn softmax(scores: &[f32], sink: Option<f32>) -> (Vec<f64>, f32, f64) {
    let all = || scores.iter().copied().chain(sink);
    let top = all().fold(f32::NEG_INFINITY, f32::max);
    let terms: Vec<f64> = all().map(|v| f64::from((v - top).exp())).collect();
    let total: f64 = terms.iter().sum();
    let own = terms.iter().take(scores.len());
    (own.map(|term| term / total).collect(), top, total)
}

/// The gradients of what the row at `place` read, `[row, dy]`: its queries and its output's gradient, from its heads'
/// normalizations, `norms`, as [`attended`] adds them. Adds its query's gradient to `dquery`, and those of the keys and values it reads
/// (`places`, as for [`attended`]) to `dkeys` and `dvalues`, laid out as `keys` and `values` are, each where asked for. Each weight is
/// made again from its score and the row's normalization, and isn't kept: the scores' gradients take a scan for the weights' gradients'
/// mean and one for themselves; the values' alone take one. In `f64`, in the order of the reads.
fn attended_back(
    p: &AttendParams,
    (steps, _): &(Vec<Loaded>, Option<Vec<f32>>),
    ([row, dy], norms): ([&[f32]; 2], &[f64]),
    (keys, values, place): (&[f32], &[f32], usize),
    places: &(impl Iterator<Item = (usize, usize)> + Clone),
    [mut dquery, mut dkeys, mut dvalues]: [Option<&mut Vec<f64>>; 3],
) {
    let shared = p.heads / p.key_heads;
    let of = |width: usize, at: usize, head: usize| {
        let at = (at * p.key_heads + head / shared) * width;
        at..at + width
    };
    let scored = dquery.is_some() || dkeys.is_some();
    // The steps' slopes at a score, reused.
    let mut slopes = Vec::with_capacity(if scored { steps.len() } else { 0 });
    for (head, query) in row.chunks_exact(p.key).enumerate() {
        #[expect(clippy::cast_possible_truncation, reason = "an f32, kept wider")]
        let (top, total) = (norms[2 * head] as f32, norms[2 * head + 1]);
        let dy = &dy[head * p.value..][..p.value];
        // A read's weight, and each step's slope at the score it was given (none where it stops the gradient).
        let made = |(at, key): (usize, usize), mut slopes: Option<&mut Vec<Option<f32>>>| {
            let distance = distance(place, key);
            let mut score = p.scale * dot(query, &keys[of(p.key, at, head)]);
            if let Some(slopes) = slopes.as_deref_mut() {
                slopes.clear();
            }
            for step in steps {
                if let (Loaded::Each(op), Some(slopes)) = (step, slopes.as_deref_mut()) {
                    slopes.push(slope(Element::F32, *op, score));
                }
                score = step.of(score, head, distance);
            }
            f64::from((score - top).exp()) / total
        };
        let dweight = |at: usize| -> f64 {
            let value = values[of(p.value, at, head)].iter();
            value
                .zip(dy)
                .map(|(v, d)| f64::from(*v) * f64::from(*d))
                .sum()
        };
        let mean: f64 = if scored {
            let weighed = places
                .clone()
                .map(|(at, key)| made((at, key), None) * dweight(at));
            weighed.sum()
        } else {
            0.0
        };
        let mut dhead = dquery.is_some().then(|| vec![0.0_f64; p.key]);
        for (at, key) in places.clone() {
            let weight = made((at, key), scored.then_some(&mut slopes));
            if let Some(dvalues) = dvalues.as_deref_mut() {
                for (v, d) in dvalues[of(p.value, at, head)].iter_mut().zip(dy) {
                    *v += weight * f64::from(*d);
                }
            }
            if !scored {
                continue;
            }
            // The score's gradient, back through the steps in reverse; none where one stops it.
            let mut back = slopes.iter().rev();
            let start = weight * (dweight(at) - mean);
            let Some(dscore) = back.try_fold(start, |g, slope| slope.map(|s| g * f64::from(s)))
            else {
                continue;
            };
            let dscore = dscore * f64::from(p.scale);
            if let Some(dhead) = dhead.as_mut() {
                for (q, k) in dhead.iter_mut().zip(&keys[of(p.key, at, head)]) {
                    *q += dscore * f64::from(*k);
                }
            }
            if let Some(dkeys) = dkeys.as_deref_mut() {
                for (k, q) in dkeys[of(p.key, at, head)].iter_mut().zip(query) {
                    *k += dscore * f64::from(*q);
                }
            }
        }
        if let (Some(dquery), Some(dhead)) = (dquery.as_deref_mut(), dhead) {
            dquery.extend(dhead);
        }
    }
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
        turn(batch, params, frequencies, spans, (x, out), 1.0)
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
        turn(batch, params, frequencies, spans, (x, out), -1.0)
    }
}

/// Encodes `x`'s rows turned into `out`, by each angle, or its opposite for a `sign` of `-1`.
fn turn(
    batch: &mut Batch,
    params: &RotateParams,
    frequencies: &Buffer,
    spans: &[Span],
    (x, out): (&Buffer, &mut Buffer),
    sign: f32,
) -> Result<()> {
    let mut uses = Uses::default();
    let t = Element::new(params.dtype)?;
    check_rotate::<Backend>(params, frequencies, spans, x, out)?;
    batch.run(
        Command::Attend(Op::Rotate {
            t,
            params: *params,
            frequencies: frequencies.read_by(&mut uses),
            spans: spans.to_vec(),
            x: x.read_by(&mut uses),
            out: out.written_by(&mut uses),
            sign,
        }),
        uses,
    );
    Ok(())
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
        let mut uses = Uses::default();
        let t = Element::new(params.dtype)?;
        let reads = check_attend::<S, Self>(params, sources, combining, queries, sequences, out)?;
        let mut reads = reads.into_iter();
        batch.run(
            Command::Attend(Op::Attend {
                t,
                params: *params,
                steps: steps(combining, &mut uses),
                sink: combining.sink.map(|b| b.read_by(&mut uses)),
                queries: queries.read_by(&mut uses),
                sequences: keyed(
                    sequences,
                    |rows| reads.by_ref().take(rows).collect(),
                    &mut uses,
                ),
                picks: Vec::new(),
                at: 0,
                out: out.written_by(&mut uses),
                norms: None,
                weighting: Weighting::Wide,
            }),
            uses,
        );
        Ok(())
    }
}

impl<S: Sources> AttendBack<S> for Backend {
    /// Each head's largest score and sum, two `f64`s: the sum is kept as the forward summed.
    fn norms(&self, params: &AttendParams, rows: usize) -> TensorDesc {
        TensorDesc::new(DType::U8, [rows, params.heads, 16])
    }

    fn attend_normalized(
        &self,
        batch: &mut Batch,
        params: &AttendParams,
        sources: &S::Params,
        combining: &Combining<'_, Self>,
        queries: &Buffer,
        sequences: &[KeyedRows<'_, Self>],
        out: &mut Buffer,
        norms: &mut Buffer,
    ) -> Result<()> {
        let mut uses = Uses::default();
        let t = Element::new(params.dtype)?;
        let reads = check_attend::<S, Self>(params, sources, combining, queries, sequences, out)?;
        let rows = t.rows(queries, params.heads * params.key)?;
        AttendBack::<S>::norms(self, params, rows).check_bytes(norms.byte_len())?;
        let mut reads = reads.into_iter();
        batch.run(
            Command::Attend(Op::Attend {
                t,
                params: *params,
                steps: steps(combining, &mut uses),
                sink: combining.sink.map(|b| b.read_by(&mut uses)),
                queries: queries.read_by(&mut uses),
                sequences: keyed(
                    sequences,
                    |rows| reads.by_ref().take(rows).collect(),
                    &mut uses,
                ),
                picks: Vec::new(),
                at: 0,
                out: out.written_by(&mut uses),
                norms: Some(norms.written_by(&mut uses)),
                weighting: Weighting::Wide,
            }),
            uses,
        );
        Ok(())
    }

    fn attend_back(
        &self,
        batch: &mut Batch,
        params: &AttendParams,
        sources: &S::Params,
        combining: &Combining<'_, Self>,
        [queries, norms]: [&Buffer; 2],
        sequences: &[KeyedRows<'_, Self>],
        dy: &Buffer,
        mut gradients: AttendGradients<'_, Self>,
    ) -> Result<()> {
        let mut uses = Uses::default();
        let t = Element::new(params.dtype)?;
        let saved = [queries, norms];
        let layout = |rows| AttendBack::<S>::norms(self, params, rows);
        let reads = check_attend_back::<S, Self>(
            params, sources, combining, saved, sequences, dy, &gradients, layout,
        )?;
        let mut reads = reads.into_iter();
        let keyed_gradients = gradients.sequences.iter_mut();
        batch.run(
            Command::Attend(Op::AttendBack(Box::new(Back {
                t,
                params: *params,
                steps: steps(combining, &mut uses),
                sink: combining.sink.map(|b| b.read_by(&mut uses)),
                queries: queries.read_by(&mut uses),
                norms: norms.read_by(&mut uses),
                sequences: keyed(
                    sequences,
                    |rows| reads.by_ref().take(rows).collect(),
                    &mut uses,
                ),
                dy: dy.read_by(&mut uses),
                dqueries: gradients.queries.as_mut().map(|c| Out::new(c, &mut uses)),
                keyed: keyed_gradients
                    .map(|g| {
                        [
                            g.keys.as_mut().map(|c| Out::new(c, &mut uses)),
                            g.values.as_mut().map(|c| Out::new(c, &mut uses)),
                        ]
                    })
                    .collect(),
            }))),
            uses,
        );
        Ok(())
    }
}

impl RotateBack for Backend {
    fn rotate_back(
        &self,
        batch: &mut Batch,
        params: &RotateParams,
        frequencies: &Buffer,
        spans: &[Span],
        dy: &Buffer,
        mut dx: Contribution<'_, Self>,
    ) -> Result<()> {
        let mut uses = Uses::default();
        // Gradients are `f32`, whatever the rows were.
        let gradients = RotateParams {
            dtype: DType::F32,
            ..*params
        };
        check_rotate::<Self>(&gradients, frequencies, spans, dy, dx.out)?;
        batch.run(
            Command::Attend(Op::RotateBack {
                params: *params,
                frequencies: frequencies.read_by(&mut uses),
                spans: spans.to_vec(),
                dy: dy.read_by(&mut uses),
                dx: Out::new(&mut dx, &mut uses),
            }),
            uses,
        );
        Ok(())
    }
}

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
        let mut uses = Uses::default();
        let t = Element::new(params.dtype)?;
        check_attend_picked(params, combining, queries, sources, out)?;
        let picks: Vec<Picked> = (sources.iter())
            .map(|source| Picked {
                sequences: keyed(source.sequences, |_| Vec::new(), &mut uses),
                given: match source.reads {
                    PickedReads::Listed {
                        picks: (picks, width),
                        order,
                        lengths,
                    } => Given::Listed {
                        picks: picks.read_by(&mut uses),
                        width,
                        order,
                        lengths: lengths.map(<[usize]>::to_vec),
                    },
                    PickedReads::Ranges { rows, width } => Given::Ranges {
                        rows: rows.to_vec(),
                        width,
                    },
                },
            })
            .collect();
        let first = sources.first().map_or(&[][..], |source| source.sequences);
        batch.run(
            Command::Attend(Op::Attend {
                t,
                params: *params,
                steps: steps(combining, &mut uses),
                sink: combining.sink.map(|b| b.read_by(&mut uses)),
                queries: queries.buffer.read_by(&mut uses),
                sequences: keyed(first, |_| Vec::new(), &mut uses),
                picks,
                at: queries.start,
                out: out.written_by(&mut uses),
                norms: None,
                weighting: combining.weighting,
            }),
            uses,
        );
        Ok(())
    }
}

/// Each sequence's keys and values, and what its rows read, as `reads` gives them for so many rows.
fn keyed(
    sequences: &[KeyedRows<'_, Backend>],
    mut reads: impl FnMut(usize) -> Vec<Vec<Range<usize>>>,
    uses: &mut Uses,
) -> Vec<Keyed> {
    (sequences.iter())
        .map(|s| Keyed {
            keys: attn::alias(&s.keys, uses),
            values: attn::alias(&s.values, uses),
            start: s.start,
            rows: s.rows,
            first: s.first,
            held: s.keys.iter().map(|rows| rows.rows).sum(),
            reads: reads(s.rows),
        })
        .collect()
}

/// The steps of `combining`.
fn steps(combining: &Combining<'_, Backend>, uses: &mut Uses) -> Vec<Step> {
    (combining.steps.iter())
        .map(|step| match step {
            ScoreStep::Each(op) => Step::Each(*op),
            ScoreStep::Offset(buffer) => Step::Offset(buffer.read_by(uses)),
            ScoreStep::Distance(buffer) => Step::Distance(buffer.read_by(uses)),
        })
        .collect()
}

/// The keys that a row at `place` of `s` reads, from its row of picks, `u32` places: their indices among the sequence's keys, from its first
/// key through the row's own place, in `order`, then [`UNPICKED`]. Fails if it names another place, or isn't in `order`.
fn row_picks(words: &[u8], place: usize, s: &Keyed, order: PickOrder) -> Result<Vec<usize>> {
    let mut words = words.as_chunks().0.iter().map(|&w| u32::from_le_bytes(w));
    let mut places: Vec<usize> = Vec::new();
    for pick in words.by_ref().take_while(|&p| p != UNPICKED) {
        let at = usize::try_from(pick).ok();
        let fits = |p: &usize| p.checked_sub(s.first).is_some_and(|i| i < s.held) && *p <= place;
        let Some(at) = at.filter(fits) else {
            return Err(Error::mismatch(AttentionError::Pick {
                place,
                pick,
                first: s.first,
                held: s.held,
            }));
        };
        places.push(at);
    }
    if words.any(|p| p != UNPICKED) {
        return Err(Error::mismatch(AttentionError::Trailing { place }));
    }
    if !order.holds(&places, place) {
        return Err(Error::mismatch(AttentionError::Order {
            place,
            places,
            order,
        }));
    }
    Ok(places.into_iter().map(|p| p - s.first).collect())
}

impl PoolGated for Backend {
    fn pool_gated(
        &self,
        batch: &mut Batch,
        params: &PoolParams,
        values: &Buffer,
        gates: &Buffer,
        offset: Option<&Buffer>,
        out: &mut Buffer,
    ) -> Result<()> {
        let mut uses = Uses::default();
        let (t, inputs) = (Element::new(params.dtype)?, Element::new(params.inputs)?);
        check_pool_gated::<Self>(params, values, gates, offset, out)?;
        batch.run(
            Command::Attend(Op::PoolGated {
                t,
                inputs,
                params: *params,
                values: values.read_by(&mut uses),
                gates: gates.read_by(&mut uses),
                offset: offset.map(|b| b.read_by(&mut uses)),
                out: out.written_by(&mut uses),
            }),
            uses,
        );
        Ok(())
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
        let mut uses = Uses::default();
        check_pick_best::<Self>(params, scores, counts, mask, out)?;
        batch.run(
            Command::Attend(Op::PickBest {
                params: *params,
                scores: scores.read_by(&mut uses),
                counts: counts.read_by(&mut uses),
                mask: mask.map(|b| b.read_by(&mut uses)),
                out: out.written_by(&mut uses),
            }),
            uses,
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
        let mut uses = Uses::default();
        check_mask_blocks::<Self>(params, block, picks, out)?;
        batch.run(
            Command::Attend(Op::MaskBlocks {
                params: *params,
                block,
                picks: picks.read_by(&mut uses),
                out: out.written_by(&mut uses),
            }),
            uses,
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_key_after_the_row_has_a_distance_below_zero() {
        let far = 1 << 24;
        let distances = [(5, 2), (2, 5), (3, 3), (far + 1, far), (far, far + 1)];
        let distances = distances.map(|(row, key)| distance(row, key).to_bits());
        assert_eq!(distances, [3.0_f32, -3.0, 0.0, 1.0, -1.0].map(f32::to_bits));
    }
}
