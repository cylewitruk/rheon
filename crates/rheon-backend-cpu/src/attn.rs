//! Latent attention.

use std::ops::Range;
#[cfg(feature = "testing")]
use std::sync::{Arc, Mutex};

#[cfg(feature = "testing")]
use rheon_core::Error;
use rheon_core::{Profile, QuantFormat, Result};
#[cfg(feature = "testing")]
use rheon_layers::attn::{CaptureLatent, LatentCapture};
use rheon_layers::{
    attn::{
        BlockOrder, CacheRows, Chunk, ExactLatentAttention, LatentArithmetic, LatentAttention,
        LatentParams, LatentState, LatentWeights, PoolParams, PooledIndex, Rounding, SumFrom,
        best_blocks, check_latent, check_rounding,
    },
    base::Linear,
};

use crate::{
    Backend, Batch, Buffer, Command, attend,
    base::Matrix,
    element::Element,
    math::{self, dot, rms_norm, softmax},
};

pub struct Op {
    t: Element,
    params: LatentParams,
    weights: Weights,
    arithmetic: LatentArithmetic,
    x: Buffer,
    sequences: Vec<State>,
    out: Buffer,
    /// Where a test keeps what each row computes.
    #[cfg(feature = "testing")]
    capture: Option<Arc<Mutex<LatentCapture>>>,
}

struct Weights {
    q_a: Matrix,
    q_norm: Buffer,
    q_b: Matrix,
    kv_a: Matrix,
    kv_norm: Buffer,
    keys: Vec<Matrix>,
    values: Vec<Matrix>,
    o: Matrix,
    index: Option<IndexWeights>,
}

struct IndexWeights {
    query: Matrix,
    key: Matrix,
    key_norm: Buffer,
    key_bias: Buffer,
    weight: Matrix,
    gate: Matrix,
    offsets: Buffer,
}

/// Rows of a cache buffer.
pub struct Segment {
    buffer: Buffer,
    start: usize,
    rows: usize,
}

struct State {
    chunks: Vec<Chunk>,
    latents: Vec<Segment>,
    next_latents: Buffer,
    index: Option<Index>,
}

struct Index {
    keys: Vec<Segment>,
    gates: Vec<Segment>,
    pooled: Vec<Segment>,
    next_keys: Buffer,
    next_gates: Buffer,
    next_pooled: Option<Buffer>,
}

/// One row's queries: latent ones per head, and the index's with its head weights before they are scaled.
struct Query {
    latent: Vec<Vec<f32>>,
    index: Vec<f32>,
    projected: Vec<f32>,
}

impl Op {
    pub fn run(self) -> Result<()> {
        let x = self.t.read(&self.x);
        let mut rows = x.chunks_exact(self.params.hidden);
        let mut out = Vec::with_capacity(x.len());
        for state in &self.sequences {
            let count = state.chunks.iter().map(|c| c.rows).sum();
            let rows: Vec<_> = rows.by_ref().take(count).collect();
            out.extend(self.sequence(state, &rows)?);
        }
        self.t.write(&self.out, &out)
    }

    fn sequence(&self, state: &State, rows: &[&[f32]]) -> Result<Vec<f32>> {
        let (t, w) = (self.t, &self.weights);
        // The step's latents join the cache first.
        let kv_norm = w.kv_norm.to_f32s();
        let next: Vec<f32> = rows
            .iter()
            .flat_map(|x| {
                rms_norm(
                    t,
                    &w.kv_a.product(t, self.arithmetic.kv_a, x),
                    &kv_norm,
                    self.params.norm_eps,
                )
            })
            .collect();
        t.write(&state.next_latents, &next)?;
        let mut latents = read(t, &state.latents, self.params.latent);
        let start = latents.len() / self.params.latent;
        latents.extend(&next);
        let pooled = match (&self.params.index, &w.index, &state.index) {
            (Some(params), Some(weights), Some(index)) => {
                self.extend_index(params, weights, index, start, rows)?
            }
            _ => Vec::new(),
        };

        let q_norm = w.q_norm.to_f32s();
        let roundings = state
            .chunks
            .iter()
            .flat_map(|c| std::iter::repeat_n(c.rounding, c.rows));
        Ok(rows
            .iter()
            .zip(roundings)
            .enumerate()
            .flat_map(|(r, (x, rounding))| {
                let query = self.query(x, &q_norm);
                let n = start + r + 1;
                let blocks = self.rank(&query, &pooled, n);
                let chosen = self.keys(n, blocks.as_deref());
                #[cfg(feature = "testing")]
                self.capture(
                    &query,
                    (&pooled, n, blocks.as_deref()),
                    (&latents, &chosen, rounding),
                );
                let out = self.attend(&query, &latents, &chosen, rounding);
                w.o.product(t, self.arithmetic.o, &out)
            })
            .collect())
    }

    /// Keeps what a row with `n` positions computes, if a test asks for it: its scores of the `pooled` keys, its `blocks`, and what
    /// each head reads of keys `chosen` among `latents`.
    #[cfg(feature = "testing")]
    fn capture(
        &self,
        query: &Query,
        (pooled, n, blocks): (&[f32], usize, Option<&[usize]>),
        (latents, chosen, rounding): (&[f32], &[usize], Rounding),
    ) {
        let Some(capture) = &self.capture else {
            return;
        };
        let scores = self.scorer(query, pooled, n).map(|(index, score)| {
            let blocks = 0..n / index.block;
            blocks.map(score).collect()
        });
        let blocks = blocks.unwrap_or_default().iter();
        let blocks = blocks.map(|&block| u32::try_from(block).expect("a block id"));

        let mut capture = capture.lock().expect("a test's capture");
        capture.queries.extend(query.latent.iter().flatten());
        capture.index_queries.extend(&query.index);
        capture.weights.extend(&query.projected);
        capture.scores.push(scores.unwrap_or_default());
        capture.blocks.push(blocks.collect());
        let reads = self.reads(query, latents, chosen, rounding);
        capture.read.extend(reads.flatten());
    }

    /// Writes the step's index keys, gates and pooled keys, and returns the pooled key of every complete block.
    fn extend_index(
        &self,
        params: &PooledIndex,
        weights: &IndexWeights,
        index: &Index,
        start: usize,
        rows: &[&[f32]],
    ) -> Result<Vec<f32>> {
        let t = self.t;
        let (norm, bias) = (weights.key_norm.to_f32s(), weights.key_bias.to_f32s());
        let mut next_keys = Vec::new();
        let mut next_gates = Vec::new();
        for x in rows {
            let key = layer_norm(
                &weights.key.product(t, self.arithmetic.key, x),
                &norm,
                &bias,
            );
            next_keys.extend(key.into_iter().map(|v| t.round(v)));
            next_gates.extend(weights.gate.product(t, self.arithmetic.gate, x));
        }
        t.write(&index.next_keys, &next_keys)?;
        t.write(&index.next_gates, &next_gates)?;

        let mut pooled = read(t, &index.pooled, params.dim);
        let Some(out) = &index.next_pooled else {
            return Ok(pooled);
        };
        // The committed rows of the unfinished block, then the step's.
        let begun = start % params.block;
        let unfinished = |rows: &[Segment], next: &[f32]| {
            let committed = read(t, rows, params.dim);
            [&committed[committed.len() - begun * params.dim..], next].concat()
        };
        let keys = unfinished(&index.keys, &next_keys);
        let gates = unfinished(&index.gates, &next_gates);
        let offsets = weights.offsets.to_f32s();
        let pool = PoolParams {
            dtype: t.dtype(),
            inputs: t.dtype(),
            width: params.dim,
            block: params.block,
            from: SumFrom::Negative,
        };
        let block = params.block * params.dim;
        let mut completed = Vec::new();
        for (keys, gates) in keys.chunks_exact(block).zip(gates.chunks_exact(block)) {
            let pooled = attend::pooled(&pool, keys, gates, &offsets);
            completed.extend(pooled.into_iter().map(|v| t.round(v)));
        }
        t.write(out, &completed)?;
        pooled.extend(completed);
        Ok(pooled)
    }

    fn query(&self, x: &[f32], q_norm: &[f32]) -> Query {
        let (t, p, w) = (self.t, &self.params, &self.weights);
        let choices = &self.arithmetic;
        let low = rms_norm(t, &w.q_a.product(t, choices.q_a, x), q_norm, p.norm_eps);
        let latent = w
            .q_b
            .product(t, choices.q_b, &low)
            .chunks_exact(p.query)
            .zip(&w.keys)
            .map(|(q, key)| key.transposed_product(t, choices.keys, q))
            .collect();
        let (index, projected) = match &w.index {
            Some(index) => (
                index.query.product(t, choices.query, &low),
                index.weight.product(t, choices.weight, x),
            ),
            None => (Vec::new(), Vec::new()),
        };
        Query {
            latent,
            index,
            projected,
        }
    }

    /// The index, and the score of a complete block, for a row with `n` positions; none if it reads all its keys.
    fn scorer<'a>(
        &'a self,
        query: &'a Query,
        pooled: &'a [f32],
        n: usize,
    ) -> Option<(PooledIndex, impl Fn(usize) -> f32 + 'a)> {
        let t = self.t;
        let index = self.params.index.filter(|i| n > i.topk)?;
        let weights = head_weights(t, self.arithmetic.profile, &index, &query.projected);
        let score = move |block: usize| {
            let key = &pooled[block * index.dim..(block + 1) * index.dim];
            let heads = query.index.chunks_exact(index.dim).zip(&weights);
            match self.arithmetic.profile {
                Profile::Native => native_score(&index, heads, key),
                Profile::Replay => {
                    let terms: Vec<f32> = heads
                        .map(|(q, w)| {
                            let score = t.round(dot(q, key));
                            t.round(w * math::maximum(score, 0.0))
                        })
                        .collect();
                    head_sum(t, &terms)
                }
            }
        };
        Some((index, score))
    }

    /// The blocks that a row with `n` positions reads, best first; none if it reads all its keys.
    fn rank(&self, query: &Query, pooled: &[f32], n: usize) -> Option<Vec<usize>> {
        let (index, score) = self.scorer(query, pooled, n)?;
        let (mut scored, mut blocks) = (Vec::new(), Vec::new());
        let (seen, keep) = (n / index.block, index.topk / index.block);
        best_blocks(
            seen,
            keep,
            BlockOrder::ByScore,
            score,
            &mut scored,
            &mut blocks,
        );
        Some(blocks)
    }

    /// The keys that a row with `n` positions reads, in order: those of its `blocks` if it has them, else all.
    fn keys(&self, n: usize, blocks: Option<&[usize]>) -> Vec<usize> {
        let (Some(index), Some(blocks)) = (self.params.index, blocks) else {
            return (0..n).collect();
        };
        let mut keys: Vec<usize> = blocks
            .iter()
            .flat_map(|block| block * index.block..(block + 1) * index.block)
            .collect();
        if index.tail {
            keys.extend(n - n % index.block..n);
        }
        keys
    }

    /// A row's attention over keys `chosen`: the values of every head.
    fn attend(
        &self,
        query: &Query,
        latents: &[f32],
        chosen: &[usize],
        rounding: Rounding,
    ) -> Vec<f32> {
        let reads = self.reads(query, latents, chosen, rounding);
        reads
            .zip(&self.weights.values)
            .flat_map(|(read, value)| value.product(self.t, self.arithmetic.values, &read))
            .collect()
    }

    /// What each head of a row reads of keys `chosen`, a head at a time.
    fn reads<'a>(
        &'a self,
        query: &'a Query,
        latents: &'a [f32],
        chosen: &[usize],
        rounding: Rounding,
    ) -> impl Iterator<Item = Vec<f32>> + 'a {
        let (t, p) = (self.t, &self.params);
        let scale = p.scale();
        let scale = match rounding {
            Rounding::Once => scale,
            Rounding::Staged => t.round(scale),
        };
        let keys: Vec<&[f32]> = chosen
            .iter()
            .map(|key| &latents[key * p.latent..][..p.latent])
            .collect();
        query.latent.iter().map(move |q| {
            let inner = |v: f32| match rounding {
                Rounding::Once => v,
                Rounding::Staged => t.round(v),
            };
            let q: Vec<f32> = q.iter().map(|q| inner(scale * q)).collect();
            let scores: Vec<f32> = keys.iter().map(|key| inner(dot(&q, key))).collect();
            let weights: Vec<f32> = softmax(&scores).into_iter().map(inner).collect();
            let mut out = vec![0.0_f32; p.latent];
            for (weight, key) in weights.iter().zip(&keys) {
                for (o, k) in out.iter_mut().zip(*key) {
                    *o += weight * k;
                }
            }
            out.iter().map(|&v| t.round(v)).collect()
        })
    }
}

/// A block's score from its heads' terms: lanes of heads, each sum rounded, then over the lanes.
fn head_sum(t: Element, terms: &[f32]) -> f32 {
    let lanes = if terms.len() < 32 { 8 } else { 32 };
    let sum = |terms: &mut dyn Iterator<Item = f32>| terms.fold(0.0, |all, v| t.round(v + all));
    let lanes: Vec<f32> = (0..lanes.min(terms.len()))
        .map(|lane| sum(&mut terms.iter().skip(lane).step_by(lanes).copied()))
        .collect();
    if lanes.len() < 32 {
        return sum(&mut lanes.into_iter());
    }
    // As a SIMD group adds its lanes: neighbours first.
    let mut lanes = lanes;
    while lanes.len() > 1 {
        lanes = lanes.chunks(2).map(|pair| pair[0] + pair[1]).collect();
    }
    t.round(lanes[0])
}

/// A block's score from its heads' queries and weights, and its pooled key, in `f32`: their terms added in order, from `+0`.
fn native_score<'a>(
    index: &PooledIndex,
    heads: impl Iterator<Item = (&'a [f32], &'a f32)>,
    key: &[f32],
) -> f32 {
    let [_, scale] = index.scales();
    heads
        .map(|(q, w)| w * math::maximum(dot(q, key) * scale, 0.0))
        .fold(0.0, |sum, term| sum + term)
}

/// An index's head weights, from their projection.
fn head_weights(t: Element, profile: Profile, index: &PooledIndex, projected: &[f32]) -> Vec<f32> {
    let (scale, round): (f32, fn(Element, f32) -> f32) = match profile {
        Profile::Native => (index.scales()[0], |_, v| v),
        Profile::Replay => (t.round(index.scale()), Element::round),
    };
    projected.iter().map(|w| round(t, w * scale)).collect()
}

/// Layer normalization, in `f32`, with epsilon `1e-6`.
fn layer_norm(x: &[f32], weight: &[f32], bias: &[f32]) -> Vec<f32> {
    #[expect(clippy::cast_precision_loss, reason = "head sizes are far below 2^24")]
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let variance = x.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / n;
    let inverse = (variance + 1e-6).sqrt().recip();
    x.iter()
        .zip(weight)
        .zip(bias)
        .map(|((x, w), b)| w * ((x - mean) * inverse) + b)
        .collect()
}

/// The values of cached rows, in order.
pub fn read(t: Element, rows: &[Segment], width: usize) -> Vec<f32> {
    read_first(t, rows, width, usize::MAX)
}

/// The first `count` of `rows`, or all if there are fewer, each `width` values.
pub fn read_first(t: Element, rows: &[Segment], width: usize, mut count: usize) -> Vec<f32> {
    let mut out = Vec::new();
    for r in rows {
        if count == 0 {
            break;
        }
        let n = r.rows.min(count);
        let size = t.dtype().size_bytes() * width;
        t.extend(
            &r.buffer.lock()[r.start * size..(r.start + n) * size],
            &mut out,
        );
        count -= n;
    }
    out
}

/// Rows `at` of `rows`, ascending indices among all of them, each `width` values. Each segment is locked once, if it has one of them.
pub fn read_rows(t: Element, rows: &[Segment], width: usize, mut at: &[usize]) -> Vec<f32> {
    let size = t.dtype().size_bytes() * width;
    let mut out = Vec::with_capacity(at.len() * width);
    let mut before = 0;
    for segment in rows {
        let end = before + segment.rows;
        let (here, rest) = at.split_at(at.partition_point(|&a| a < end));
        if let Some(&first) = here.first() {
            let bytes = segment.buffer.lock();
            let mut decode = |run: Range<usize>| {
                let rows = segment.start + run.start - before..segment.start + run.end - before;
                t.extend(&bytes[rows.start * size..rows.end * size], &mut out);
            };
            // Runs of rows one after another, each decoded at once.
            let mut run = first..first;
            for &a in here {
                if a != run.end {
                    decode(run);
                    run = a..a;
                }
                run.end += 1;
            }
            decode(run);
        }
        if rest.is_empty() {
            break;
        }
        (at, before) = (rest, end);
    }
    out
}

pub fn alias(rows: &[CacheRows<'_, Backend>]) -> Vec<Segment> {
    rows.iter()
        .filter(|r| r.rows > 0)
        .map(|r| Segment {
            buffer: r.buffer.alias(),
            start: r.start,
            rows: r.rows,
        })
        .collect()
}

fn check_matrices(p: &LatentParams, w: &LatentWeights<Matrix, Backend>) -> Result<()> {
    let rank = w.q_a.rows();
    w.q_a.check(rank, p.hidden)?;
    w.q_b.check(p.heads * p.query, rank)?;
    w.kv_a.check(p.latent, p.hidden)?;
    w.keys.iter().try_for_each(|m| m.check(p.query, p.latent))?;
    w.values
        .iter()
        .try_for_each(|m| m.check(p.value, p.latent))?;
    w.o.check(p.hidden, p.heads * p.value)?;
    if let (Some(i), Some(w)) = (&p.index, &w.index) {
        w.query.check(i.heads * i.dim, rank)?;
        w.key.check(i.dim, p.hidden)?;
        w.weight.check(i.heads, p.hidden)?;
        w.gate.check(i.dim, p.hidden)?;
    }
    Ok(())
}

/// Checks that every matrix can use the weights chosen for it.
fn check_arithmetic(
    t: Element,
    w: &LatentWeights<Matrix, Backend>,
    a: &LatentArithmetic,
) -> Result<()> {
    let heads = [(&w.keys, a.keys), (&w.values, a.values)];
    let heads = heads
        .into_iter()
        .flat_map(|(matrices, choice)| matrices.iter().map(move |m| (m, choice)));
    let index = w.index.iter().flat_map(|w| {
        [
            (&w.query, a.query),
            (&w.key, a.key),
            (&w.weight, a.weight),
            (&w.gate, a.gate),
        ]
    });
    [
        (&w.q_a, a.q_a),
        (&w.q_b, a.q_b),
        (&w.kv_a, a.kv_a),
        (&w.o, a.o),
    ]
    .into_iter()
    .chain(heads)
    .chain(index)
    .try_for_each(|(matrix, choice)| matrix.check_arithmetic(t, choice))
}

impl Op {
    /// The layer of a [`LatentAttention::latent_attention`] call, once its operands are checked.
    fn new(
        params: &LatentParams,
        weights: &LatentWeights<Matrix, Backend>,
        arithmetic: &LatentArithmetic,
        x: &Buffer,
        sequences: &[LatentState<'_, Backend>],
        out: &Buffer,
    ) -> Result<Self> {
        let t = Element::new(params.dtype)?;
        check_latent(params, weights, weights.q_a.rows(), x, sequences, out)?;
        check_rounding(arithmetic.profile, sequences)?;
        check_matrices(params, weights)?;
        check_arithmetic(t, weights, arithmetic)?;
        let w = weights;
        Ok(Self {
            t,
            params: *params,
            weights: Weights {
                q_a: w.q_a.clone(),
                q_norm: w.q_norm.alias(),
                q_b: w.q_b.clone(),
                kv_a: w.kv_a.clone(),
                kv_norm: w.kv_norm.alias(),
                keys: w.keys.clone(),
                values: w.values.clone(),
                o: w.o.clone(),
                index: w.index.as_ref().map(|w| IndexWeights {
                    query: w.query.clone(),
                    key: w.key.clone(),
                    key_norm: w.key_norm.alias(),
                    key_bias: w.key_bias.alias(),
                    weight: w.weight.clone(),
                    gate: w.gate.clone(),
                    offsets: w.offsets.alias(),
                }),
            },
            arithmetic: *arithmetic,
            x: x.alias(),
            sequences: sequences
                .iter()
                .map(|s| State {
                    chunks: s.chunks.clone(),
                    latents: alias(&s.latents),
                    next_latents: s.next_latents.alias(),
                    index: s.index.as_ref().map(|i| Index {
                        keys: alias(&i.keys),
                        gates: alias(&i.gates),
                        pooled: alias(&i.pooled),
                        next_keys: i.next_keys.alias(),
                        next_gates: i.next_gates.alias(),
                        next_pooled: i.next_pooled.as_ref().map(|b| b.alias()),
                    }),
                })
                .collect(),
            out: out.alias(),
            #[cfg(feature = "testing")]
            capture: None,
        })
    }
}

impl<Q: QuantFormat> LatentAttention<Q> for Backend
where
    Self: Linear<Q, Matrix = Matrix>,
{
    fn latent_attention(
        &self,
        batch: &mut Batch,
        params: &LatentParams,
        weights: &LatentWeights<Matrix, Self>,
        arithmetic: &LatentArithmetic,
        x: &Buffer,
        sequences: &mut [LatentState<'_, Self>],
        out: &mut Buffer,
    ) -> Result<()> {
        let op = Op::new(params, weights, arithmetic, x, sequences, out)?;
        batch.run(Command::Attn(Box::new(op)));
        Ok(())
    }
}

#[cfg(feature = "testing")]
impl<Q: QuantFormat> CaptureLatent<Q> for Backend
where
    Self: Linear<Q, Matrix = Matrix>,
{
    type Capturing = Arc<Mutex<LatentCapture>>;

    fn capture_latent_attention(
        &self,
        batch: &mut Batch,
        params: &LatentParams,
        weights: &LatentWeights<Matrix, Self>,
        arithmetic: &LatentArithmetic,
        x: &Buffer,
        sequences: &mut [LatentState<'_, Self>],
        out: &mut Buffer,
    ) -> Result<Self::Capturing> {
        let mut op = Op::new(params, weights, arithmetic, x, sequences, out)?;
        let capture = Arc::default();
        op.capture = Some(Arc::clone(&capture));
        batch.run(Command::Attn(Box::new(op)));
        Ok(capture)
    }

    fn captured(&self, capturing: Self::Capturing) -> Result<LatentCapture> {
        let capture = capturing.lock();
        let capture = capture.map_err(|_| Error::Backend("the layer panicked".into()))?;
        Ok(capture.clone())
    }
}

/// Rows are computed one at a time, in order.
impl<Q: QuantFormat> ExactLatentAttention<Q> for Backend where Self: Linear<Q, Matrix = Matrix> {}

#[cfg(test)]
mod tests {
    use super::*;

    /// What the GPU gives for the same lanes.
    #[test]
    fn lanes_are_added_neighbours_first() {
        let mut terms = vec![0.0; 32];
        terms[..4].copy_from_slice(&[1e8, 1.0, -1e8, 1.0]);
        assert_eq!(head_sum(Element::F32, &terms).to_bits(), 0.0_f32.to_bits());
        // Further apart, they don't cancel.
        terms[..4].copy_from_slice(&[1e8, -1e8, 1.0, 1.0]);
        assert_eq!(head_sum(Element::F32, &terms).to_bits(), 2.0_f32.to_bits());
        // Under 32 heads, every eighth first, one after another.
        let mut terms = vec![0.0; 9];
        (terms[0], terms[1], terms[8]) = (256.0, 1.0, -256.0);
        assert_eq!(head_sum(Element::Bf16, &terms).to_bits(), 1.0_f32.to_bits());
    }

    /// Without roundings, and with each of the two scales where the public code has it.
    #[test]
    fn native_scores_and_weights_are_not_rounded() {
        let index = PooledIndex {
            heads: 3,
            dim: 5,
            topk: 4,
            block: 2,
            tail: true,
        };
        let weights = head_weights(
            Element::Bf16,
            Profile::Native,
            &index,
            &[143.0 / 128.0, -0.5, 2.0],
        );
        let scale = 3.0_f32.sqrt().recip();
        assert_eq!(weights, [143.0 / 128.0 * scale, -0.5 * scale, 2.0 * scale]);

        let key = [1.0, 0.25, -0.5, 0.125, 3.0];
        let queries = [
            [1.25, 0.5, 1.0, 0.0, 0.001_953_125],
            [0.0, 1.0, 0.0, 0.0, 1.0],
            // Below zero, so it counts for nothing.
            [-1.0, 0.0, 0.0, 0.0, 0.0],
        ];
        let heads = queries.iter().map(|q| &q[..]).zip(&weights);
        let scale = 5.0_f32.sqrt().recip();
        let want = weights[0] * (0.880_859_4 * scale) + weights[1] * (3.25 * scale);
        assert_eq!(native_score(&index, heads, &key).to_bits(), want.to_bits());
    }

    #[test]
    fn head_weights_use_a_rounded_scale() {
        let index = PooledIndex {
            heads: 2,
            dim: 3,
            topk: 4,
            block: 2,
            tail: true,
        };
        // Rounding only the product would give 117/256.
        let want = 233.0 / 512.0;
        assert_eq!(
            head_weights(Element::Bf16, Profile::Replay, &index, &[143.0 / 128.0]),
            [want]
        );
    }
}
