//! Attention's steps.

use std::ops::Range;

use rheon_core::Result;
use rheon_layers_attn::{
    Attend, AttendParams, Combining, KeyedRows, Rotate, RotateParams, ScoreStep, Sources, Span,
    check_attend, check_rotate,
};
use rheon_layers_base::Unary;

use crate::{
    Backend, Batch, Buffer, Command,
    attn::{self, Segment},
    element::Element,
    math::{dot, unary},
};

pub enum Op {
    Rotate {
        t: Element,
        params: RotateParams,
        frequencies: Buffer,
        spans: Vec<Span>,
        x: Buffer,
        out: Buffer,
    },
    Attend {
        t: Element,
        params: AttendParams,
        steps: Vec<Step>,
        sink: Option<Buffer>,
        queries: Buffer,
        sequences: Vec<Keyed>,
        out: Buffer,
    },
}

pub enum Step {
    Each(Unary),
    Offset(Buffer),
    Distance(Buffer),
}

/// One sequence's keys and values, and what each of its rows reads of them.
pub struct Keyed {
    start: usize,
    first: usize,
    keys: Vec<Segment>,
    values: Vec<Segment>,
    reads: Vec<Vec<Range<usize>>>,
}

impl Op {
    pub fn run(self) -> Result<()> {
        match self {
            Self::Rotate {
                t,
                params,
                frequencies,
                spans,
                x,
                out,
            } => {
                let frequencies = frequencies.to_f32s();
                let places = spans.iter().flat_map(|s| s.start..s.start + s.rows);
                let values = t.read(&x);
                let values: Vec<f32> = values
                    .chunks_exact(params.heads * params.dim)
                    .zip(places)
                    .flat_map(|(row, place)| rotated(row, (params.dim, &frequencies), place))
                    .collect();
                t.write(&out, &values)
            }
            Self::Attend {
                t,
                params,
                steps,
                sink,
                queries,
                sequences,
                out,
            } => {
                let steps: Vec<_> = steps
                    .iter()
                    .map(|step| match step {
                        Step::Each(op) => Loaded::Each(*op),
                        Step::Offset(buffer) => Loaded::Offset(buffer.to_f32s()),
                        Step::Distance(buffer) => Loaded::Distance(buffer.to_f32s()),
                    })
                    .collect();
                let combining = (steps, sink.map(|sink| sink.to_f32s()));
                let queries = t.read(&queries);
                let mut rows = queries.chunks_exact(params.heads * params.key);
                let mut values = Vec::new();
                for s in &sequences {
                    let keys = attn::read(t, &s.keys, params.key_heads * params.key);
                    let held = attn::read(t, &s.values, params.key_heads * params.value);
                    for ((reads, row), place) in s.reads.iter().zip(rows.by_ref()).zip(s.start..) {
                        let keyed = (&keys[..], &held[..], place, s.first);
                        values.extend(attended(t, &params, &combining, row, keyed, reads));
                    }
                }
                t.write(&out, &values)
            }
        }
    }
}

/// The heads of a row at `place`, rotated.
/// Each head of `row`, `dim` wide, with its first channels turned by `frequencies`, one per pair.
fn rotated(row: &[f32], (dim, frequencies): (usize, &[f32]), place: usize) -> Vec<f32> {
    let half = frequencies.len();
    let turns: Vec<(f32, f32)> = frequencies
        .iter()
        .map(|f| {
            #[expect(clippy::cast_precision_loss, reason = "a place is rounded to f32")]
            let angle = f64::from(place as f32 * f);
            // Closer than `f32`'s own.
            #[expect(clippy::cast_possible_truncation, reason = "rounded")]
            let turn = (angle.sin() as f32, angle.cos() as f32);
            turn
        })
        .collect();
    let mut out = Vec::with_capacity(row.len());
    for head in row.chunks_exact(dim) {
        let (turned, rest) = head.split_at(2 * half);
        let (first, second) = turned.split_at(half);
        let pairs = || first.iter().zip(second).zip(&turns);
        out.extend(pairs().map(|((x, y), (sin, cos))| x * cos - y * sin));
        out.extend(pairs().map(|((x, y), (sin, cos))| y * cos + x * sin));
        out.extend_from_slice(rest);
    }
    out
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

/// What the heads of the row at `place` read. The first key is at `first`.
fn attended(
    t: Element,
    p: &AttendParams,
    (steps, sinks): &(Vec<Loaded>, Option<Vec<f32>>),
    row: &[f32],
    (keys, values, place, first): (&[f32], &[f32], usize, usize),
    reads: &[Range<usize>],
) -> Vec<f32> {
    let shared = p.heads / p.key_heads;
    let of = |width: usize, place: usize, head: usize| {
        let at = (place * p.key_heads + head / shared) * width;
        at..at + width
    };
    let places = || reads.iter().cloned().flatten();
    let mut out = Vec::with_capacity(p.heads * p.value);
    for (head, query) in row.chunks_exact(p.key).enumerate() {
        let scores: Vec<f32> = places()
            .map(|at| {
                let distance = distance(place, first + at);
                let score = p.scale * dot(query, &keys[of(p.key, at, head)]);
                steps
                    .iter()
                    .fold(score, |score, step| step.of(score, head, distance))
            })
            .collect();
        let weights = softmax(&scores, sinks.as_ref().map(|sinks| sinks[head]));
        let mut sums = vec![0.0_f64; p.value];
        for (at, weight) in places().zip(&weights) {
            for (sum, v) in sums.iter_mut().zip(&values[of(p.value, at, head)]) {
                *sum += weight * f64::from(*v);
            }
        }
        out.extend(sums.into_iter().map(|sum| t.round_wide(sum)));
    }
    out
}

/// How many places `key` is before `row`, or less than zero after it.
#[expect(clippy::cast_precision_loss, reason = "rounded once")]
fn distance(row: usize, key: usize) -> f32 {
    let far = row.abs_diff(key) as f32;
    if key > row { -far } else { far }
}

/// The softmax of `scores` and `sink`, without the sink's. Its sum is `f64`, as one large term would swallow small ones.
fn softmax(scores: &[f32], sink: Option<f32>) -> Vec<f64> {
    let all = || scores.iter().copied().chain(sink);
    let top = all().fold(f32::NEG_INFINITY, f32::max);
    let terms: Vec<f64> = all().map(|v| f64::from((v - top).exp())).collect();
    let total: f64 = terms.iter().sum();
    let own = terms.iter().take(scores.len());
    own.map(|term| term / total).collect()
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
        batch.run(Command::Attend(Op::Rotate {
            t,
            params: *params,
            frequencies: frequencies.alias(),
            spans: spans.to_vec(),
            x: x.alias(),
            out: out.alias(),
        }));
        Ok(())
    }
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
        let mut reads = reads.into_iter();
        batch.run(Command::Attend(Op::Attend {
            t,
            params: *params,
            steps: combining
                .steps
                .iter()
                .map(|step| match step {
                    ScoreStep::Each(op) => Step::Each(*op),
                    ScoreStep::Offset(buffer) => Step::Offset(buffer.alias()),
                    ScoreStep::Distance(buffer) => Step::Distance(buffer.alias()),
                })
                .collect(),
            sink: combining.sink.map(Buffer::alias),
            queries: queries.alias(),
            sequences: sequences
                .iter()
                .map(|s| Keyed {
                    keys: attn::alias(&s.keys),
                    values: attn::alias(&s.values),
                    start: s.start,
                    first: s.first,
                    reads: reads.by_ref().take(s.rows).collect(),
                })
                .collect(),
            out: out.alias(),
        }));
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
