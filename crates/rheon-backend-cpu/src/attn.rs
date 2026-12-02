//! Latent attention.

use rheon_core::{DType, Error, QuantFormat, Result, TensorDesc, backend::DeviceBuffer as _};
use rheon_layers_attn::{
    CacheRows, Chunk, ExactLatentAttention, IndexState, LatentArithmetic, LatentAttention,
    LatentParams, LatentState, LatentWeights, PooledIndex, Rounding,
};
use rheon_layers_base::Linear;

use crate::{
    Backend, Batch, Buffer, Command,
    base::Matrix,
    element::Element,
    math::{dot, rms_norm, softmax},
};

pub struct Op {
    t: Element,
    params: LatentParams,
    weights: Weights,
    arithmetic: LatentArithmetic,
    x: Buffer,
    sequences: Vec<State>,
    out: Buffer,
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
struct Segment {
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

/// One row's queries: latent ones per head, and the index's.
struct Query {
    latent: Vec<Vec<f32>>,
    index: Vec<f32>,
    weights: Vec<f32>,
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
                let chosen = self.choose(&query, &pooled, n);
                let out = self.attend(&query, &latents, &chosen, rounding);
                w.o.product(t, self.arithmetic.o, &out)
            })
            .collect())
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
        let block = params.block * params.dim;
        let mut completed = Vec::new();
        for (keys, gates) in keys.chunks_exact(block).zip(gates.chunks_exact(block)) {
            completed.extend((0..params.dim).map(|c| {
                let channel = |values: &[f32]| -> Vec<f32> {
                    values.iter().skip(c).step_by(params.dim).copied().collect()
                };
                let logits: Vec<f32> = channel(gates)
                    .iter()
                    .zip(channel(&offsets))
                    .map(|(gate, offset)| gate + offset)
                    .collect();
                t.round(dot(&softmax(&logits), &channel(keys)))
            }));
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
        let (index, weights) = match (&p.index, &w.index) {
            (Some(params), Some(index)) => {
                let weights = head_weights(t, params, &index.weight.product(t, choices.weight, x));
                (index.query.product(t, choices.query, &low), weights)
            }
            _ => (Vec::new(), Vec::new()),
        };
        Query {
            latent,
            index,
            weights,
        }
    }

    /// The keys that a row with `n` positions reads, in order.
    fn choose(&self, query: &Query, pooled: &[f32], n: usize) -> Vec<usize> {
        let t = self.t;
        let Some(index) = self.params.index.filter(|i| n > i.topk) else {
            return (0..n).collect();
        };
        let blocks = n / index.block;
        let mut scored: Vec<(f32, usize)> = pooled
            .chunks_exact(index.dim)
            .take(blocks)
            .map(|key| {
                let heads = query.index.chunks_exact(index.dim).zip(&query.weights);
                let sum: f32 = heads
                    .map(|(q, w)| t.round(w * t.round(dot(q, key)).max(0.0)))
                    .sum();
                t.round(sum)
            })
            .zip(0..)
            .collect();
        scored.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        scored.truncate(index.topk / index.block);
        let mut blocks: Vec<usize> = scored.into_iter().map(|(_, block)| block).collect();
        blocks.sort_unstable();
        let mut keys: Vec<usize> = blocks
            .into_iter()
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
        let (t, p) = (self.t, &self.params);
        let scale = reciprocal_root(&[p.query]);
        let scale = match rounding {
            Rounding::Once => scale,
            Rounding::Staged => t.round(scale),
        };
        let keys: Vec<&[f32]> = chosen
            .iter()
            .map(|key| &latents[key * p.latent..][..p.latent])
            .collect();
        query
            .latent
            .iter()
            .zip(&self.weights.values)
            .flat_map(|(q, value)| {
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
                let out: Vec<f32> = out.iter().map(|&v| t.round(v)).collect();
                value.product(t, self.arithmetic.values, &out)
            })
            .collect()
    }
}

/// An index's head weights, from their projection.
fn head_weights(t: Element, index: &PooledIndex, projected: &[f32]) -> Vec<f32> {
    let scale = t.round(reciprocal_root(&[index.heads, index.dim]));
    projected.iter().map(|w| t.round(w * scale)).collect()
}

/// The product of `n^-1/2` for each size, computed in `f64`.
fn reciprocal_root(sizes: &[usize]) -> f32 {
    #[expect(clippy::cast_precision_loss, reason = "head sizes are far below 2^53")]
    let product: f64 = sizes.iter().map(|&n| (n as f64).sqrt().recip()).product();
    #[expect(clippy::cast_possible_truncation, reason = "rounded to f32")]
    let product = product as f32;
    product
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
fn read(t: Element, rows: &[Segment], width: usize) -> Vec<f32> {
    rows.iter()
        .flat_map(|r| t.read(&r.buffer)[r.start * width..][..r.rows * width].to_vec())
        .collect()
}

/// Checks cached rows of `width` against their buffers, and returns how many there are.
fn check_rows(t: Element, rows: &[CacheRows<'_, Backend>], width: usize) -> Result<usize> {
    let mut total = 0;
    for r in rows.iter().filter(|r| r.rows > 0) {
        let held = t.rows(r.buffer, width)?;
        if r.start.checked_add(r.rows).is_none_or(|end| end > held) {
            return Err(Error::Shape(format!(
                "rows {} + {} of {held}",
                r.start, r.rows
            )));
        }
        total += r.rows;
    }
    Ok(total)
}

fn alias(rows: &[CacheRows<'_, Backend>]) -> Vec<Segment> {
    rows.iter()
        .filter(|r| r.rows > 0)
        .map(|r| Segment {
            buffer: r.buffer.alias(),
            start: r.start,
            rows: r.rows,
        })
        .collect()
}

fn check_weights(p: &LatentParams, w: &LatentWeights<Matrix, Backend>) -> Result<()> {
    let rank = w.q_a.rows();
    let f32s = |buffer: &Buffer, len: usize| {
        TensorDesc::new(DType::F32, [len]).check_bytes(buffer.byte_len())
    };
    w.q_a.check(rank, p.hidden)?;
    f32s(&w.q_norm, rank)?;
    w.q_b.check(p.heads * p.query, rank)?;
    w.kv_a.check(p.latent, p.hidden)?;
    f32s(&w.kv_norm, p.latent)?;
    if [w.keys.len(), w.values.len()] != [p.heads; 2] {
        return Err(Error::Shape(format!(
            "a key and a value matrix for each of {} heads",
            p.heads
        )));
    }
    w.keys.iter().try_for_each(|m| m.check(p.query, p.latent))?;
    w.values
        .iter()
        .try_for_each(|m| m.check(p.value, p.latent))?;
    w.o.check(p.hidden, p.heads * p.value)?;
    match (&p.index, &w.index) {
        (None, None) => Ok(()),
        (Some(i), Some(w)) => {
            if i.block == 0 || i.topk == 0 || !i.topk.is_multiple_of(i.block) {
                return Err(Error::Shape(format!("an index of {i:?}")));
            }
            w.query.check(i.heads * i.dim, rank)?;
            w.key.check(i.dim, p.hidden)?;
            w.weight.check(i.heads, p.hidden)?;
            w.gate.check(i.dim, p.hidden)?;
            f32s(&w.key_norm, i.dim)?;
            f32s(&w.key_bias, i.dim)?;
            f32s(&w.offsets, i.block * i.dim)
        }
        _ => Err(Error::Shape(
            "an index needs weights, and weights an index".into(),
        )),
    }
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

/// Checks one sequence's index against its position and rows.
fn check_index(
    t: Element,
    p: &LatentParams,
    index: &PooledIndex,
    state: &IndexState<'_, Backend>,
    start: usize,
    rows: usize,
) -> Result<()> {
    let begun = start % index.block;
    for rows in [&state.keys, &state.gates] {
        if check_rows(t, rows, index.dim)? < begun {
            return Err(Error::Shape("the unfinished block isn't cached".into()));
        }
    }
    let blocks = check_rows(t, &state.pooled, index.dim)?;
    if blocks != start / index.block {
        return Err(Error::Shape(format!(
            "{blocks} pooled blocks for {start} positions"
        )));
    }
    for buffer in [&*state.next_keys, &*state.next_gates] {
        index.keys(p.dtype, rows).check_bytes(buffer.byte_len())?;
    }
    let completed = index.completed(start, rows);
    match &state.next_pooled {
        Some(buffer) => index
            .keys(p.dtype, completed)
            .check_bytes(buffer.byte_len()),
        None if completed == 0 => Ok(()),
        None => Err(Error::Shape(format!(
            "nowhere to write {completed} pooled blocks"
        ))),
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
        let t = Element::new(params.dtype)?;
        check_weights(params, weights)?;
        check_arithmetic(t, weights, arithmetic)?;
        let rows = t.rows(x, params.hidden)?;
        params.rows(rows).check_bytes(out.byte_len())?;
        let mut total = 0;
        for s in &*sequences {
            let rows = s.chunks.iter().map(|c| c.rows).sum();
            let start = check_rows(t, &s.latents, params.latent)?;
            params
                .latents(rows)
                .check_bytes(s.next_latents.byte_len())?;
            match (&params.index, &s.index) {
                (None, None) => {}
                (Some(index), Some(state)) => check_index(t, params, index, state, start, rows)?,
                _ => {
                    return Err(Error::Shape(
                        "an index needs its cache, and a cache its index".into(),
                    ));
                }
            }
            total += rows;
        }
        if total != rows {
            return Err(Error::Shape(format!(
                "{total} rows of sequences for {rows} rows"
            )));
        }
        let w = weights;
        batch.run(Command::Attn(Box::new(Op {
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
        })));
        Ok(())
    }
}

/// Rows are computed one at a time, in order.
impl<Q: QuantFormat> ExactLatentAttention<Q> for Backend where Self: Linear<Q, Matrix = Matrix> {}

#[cfg(test)]
mod tests {
    use super::*;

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
            head_weights(Element::Bf16, &index, &[143.0 / 128.0]),
            [want]
        );
    }
}
