//! Latent attention.

use std::ops::Range;
#[cfg(feature = "testing")]
use std::sync::{Arc, Mutex};

#[cfg(feature = "testing")]
use rheon_core::Error;
use rheon_core::{QuantFormat, Result};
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
    base::{Matrix, grouped_row},
    element::Element,
    index::{RowScores, row_places},
    math::{layer_norm, rms_norm},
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

/// One row's queries: latent ones, `[heads, latent]`, and the index's with its head weights before they are scaled.
struct Query {
    latent: Vec<f32>,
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
        capture.queries.extend(&query.latent);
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
        let eps = params.key_norm(t.dtype()).eps;
        let mut next_keys = Vec::new();
        let mut next_gates = Vec::new();
        for x in rows {
            let key = weights.key.product(t, self.arithmetic.key, x);
            next_keys.extend(layer_norm(t, &key, &norm, Some(&bias), eps));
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
        let queries = w.q_b.product(t, choices.q_b, &low);
        let latent = grouped_row(t, choices.keys, true, &w.keys, &queries);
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
        let index = (self.params.index).filter(|i| i.ranks(n - 1, BlockOrder::ByScore))?;
        let params = index.score_params(t.dtype(), self.arithmetic.profile, n / index.block);
        let row = RowScores::new(t, params, &query.index, &query.projected);
        let score =
            move |block: usize| row.score(&pooled[block * index.dim..(block + 1) * index.dim]);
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

    /// The keys that a row with `n` positions reads, in order: those of its `blocks` if it has them, as [`ExpandBlocks`](rheon_layers::attn::ExpandBlocks) reads them,
    /// else all.
    fn keys(&self, n: usize, blocks: Option<&[usize]>) -> Vec<usize> {
        let (Some(index), Some(blocks)) = (self.params.index, blocks) else {
            return (0..n).collect();
        };
        row_places(&index, n - 1, Some(blocks.iter().copied()))
    }

    /// A row's attention over keys `chosen`: the values of every head.
    fn attend(
        &self,
        query: &Query,
        latents: &[f32],
        chosen: &[usize],
        rounding: Rounding,
    ) -> Vec<f32> {
        let reads: Vec<f32> = self
            .reads(query, latents, chosen, rounding)
            .flatten()
            .collect();
        let (t, values) = (self.t, &self.weights.values);
        grouped_row(t, self.arithmetic.values, false, values, &reads)
    }

    /// What each head of a row reads of keys `chosen`, a head at a time, as [`AttendPicked`](rheon_layers::attn::AttendPicked)
    /// reads them.
    fn reads<'a>(
        &'a self,
        query: &'a Query,
        latents: &'a [f32],
        chosen: &[usize],
        rounding: Rounding,
    ) -> impl Iterator<Item = Vec<f32>> + 'a {
        let (t, p) = (self.t, &self.params);
        let keys: Vec<&[f32]> = chosen
            .iter()
            .map(|key| &latents[key * p.latent..][..p.latent])
            .collect();
        let scale = p.scale();
        (query.latent.chunks_exact(p.latent))
            .map(move |q| attend::latent_head(t, scale, rounding, q, &keys))
    }
}

/// The values of cached rows, in order.
pub fn read(t: Element, rows: &[Segment], width: usize) -> Vec<f32> {
    read_first(t, rows, width, usize::MAX)
}

/// The first `count` of `rows`, or all if there are fewer, each `width` values.
pub fn read_first(t: Element, rows: &[Segment], width: usize, count: usize) -> Vec<f32> {
    read_range(t, rows, width, 0..count)
}

/// Rows `range` of `rows`, indices among all of them, or those of them there are, each `width` values.
pub fn read_range(t: Element, rows: &[Segment], width: usize, range: Range<usize>) -> Vec<f32> {
    let size = t.dtype().size_bytes() * width;
    let mut out = Vec::new();
    let mut before = 0;
    for r in rows {
        if before >= range.end {
            break;
        }
        let end = before + r.rows;
        let (from, to) = (range.start.max(before), range.end.min(end));
        if from < to {
            let bytes = r.buffer.lock();
            let (from, to) = (r.start + from - before, r.start + to - before);
            t.extend(&bytes[from * size..to * size], &mut out);
        }
        before = end;
    }
    out
}

/// Rows `at` of `rows`, indices among all of them, in their order, each `width` values: ascending ones as [`read_rows`] reads them.
pub fn read_picked(t: Element, rows: &[Segment], width: usize, at: &[usize]) -> Vec<f32> {
    if at.is_sorted() {
        return read_rows(t, rows, width, at);
    }
    let mut order: Vec<usize> = (0..at.len()).collect();
    order.sort_unstable_by_key(|&i| at[i]);
    let sorted: Vec<usize> = order.iter().map(|&i| at[i]).collect();
    let read = read_rows(t, rows, width, &sorted);
    let mut out = vec![0.0; read.len()];
    for (row, &i) in read.chunks_exact(width).zip(&order) {
        out[i * width..(i + 1) * width].copy_from_slice(row);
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
