//! Latent attention, in Native arithmetic: products over every row; the index's keys, gates and pooled keys; each row's choice of
//! blocks; attention over the latents that each head of each row reads, laid out head by head; then the value and output products.

use std::sync::Arc;

use rheon_core::{
    DType, Error, QuantFormat, Result, TensorDesc, WeightArithmetic,
    backend::{Backend as _, Batch as _},
};
use rheon_layers_attn::{
    ExactLatentAttention, IndexWeights, LatentArithmetic, LatentAttention, LatentParams,
    LatentState, LatentWeights, PoolGated, PoolParams, PooledIndex, SumFrom, check_latent,
    check_pool_gated, check_rounding,
};
use rheon_layers_base::{Linear, NormParams};

use crate::{
    Backend, Batch, Buffer,
    attn::{Part, gather, last, parts, spans, too_many},
    base::{
        Element, Family, kernel, launch_over, native, product_launch, project, record, record_norm,
        u64_of,
    },
    kernels::{Arg, Launch},
    matrix::Matrix,
    queue::copy,
    tables::table,
};

const PERMUTE: Family = Family::new("permute_f32", "permute_bf16");
const LAYER_NORM: Family = Family::new("layer_norm_f32", "layer_norm_bf16");
const POOL: Family = Family::new("pool_f32", "pool_bf16");
const BLOCK_SCORES: Family = Family::new("block_scores_f32", "block_scores_bf16");
const LATENT_WEIGHTS: Family = Family::new("latent_weights_f32", "latent_weights_bf16");
const LATENT_VALUES: Family = Family::new("latent_values_f32", "latent_values_bf16");

/// A row that reads every key up to its own.
const ALL: u32 = u32::MAX;

/// How many blocks a row that chooses reads, besides its unfinished one.
fn chosen_blocks(index: &PooledIndex) -> Result<u32> {
    u32::try_from(index.topk / index.block)
        .ok()
        .filter(|&n| n != ALL)
        .ok_or_else(|| Error::Shape("too many blocks to choose".into()))
}

impl Backend {
    /// Records `x`, as `[a, b, width]`, into a new buffer as `[b, a, width]`.
    fn permuted(
        &self,
        batch: &mut Batch,
        t: Element,
        x: &Buffer,
        [a, b, width]: [usize; 3],
    ) -> Result<Buffer> {
        let out = self.alloc_unset(&TensorDesc::new(t.dtype(), [b, a, width]))?;
        let mut args = vec![Arg::In(Arc::clone(&x.0)), Arg::Out(Arc::clone(&out.0))];
        args.extend([a, b, width].map(|n| Arg::U64(u64_of(n))));
        record(batch, launch_over(self, t, PERMUTE, a * b * width, args)?);
        Ok(out)
    }

    /// Records each head's product, `T(x · matrix)` if `transposed`, else `T(x · matrixᵀ)`, into a new buffer: `x` is
    /// `[heads, rows, from]`, and so is the result, with `to` for `from`.
    fn per_head(
        &self,
        batch: &mut Batch,
        t: Element,
        (arithmetic, transposed): (WeightArithmetic, bool),
        matrices: &[Matrix],
        x: &Buffer,
        rows: usize,
    ) -> Result<Buffer> {
        let [from, to] = match (&matrices[0], transposed) {
            (m, true) => [m.rows(), m.cols()],
            (m, false) => [m.cols(), m.rows()],
        };
        let size = t.dtype().size_bytes();
        let out = self.alloc_unset(&TensorDesc::new(t.dtype(), [matrices.len() * rows, to]))?;
        for (head, matrix) in matrices.iter().enumerate() {
            let args = [
                Arg::At(Arc::clone(&x.0), head * rows * from * size),
                Arg::OutAt(Arc::clone(&out.0), head * rows * to * size),
            ];
            let launch = product_launch(
                self, batch, t, arithmetic, transposed, matrix, None, args, rows,
            )?;
            record(batch, launch);
        }
        Ok(out)
    }
}

/// Checks every matrix's shape.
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

/// One sequence's rows of the step, and the latents and pooled keys it had before.
struct Sequence {
    /// Rows of the step before the sequence's.
    at: usize,
    rows: usize,
    /// Latents before the step.
    start: usize,
}

impl Sequence {
    fn of(sequences: &[LatentState<'_, Backend>]) -> Vec<Self> {
        let mut at = 0;
        sequences
            .iter()
            .map(|s| {
                let rows = s.chunks.iter().map(|c| c.rows).sum();
                at += rows;
                Self {
                    at: at - rows,
                    rows,
                    start: s.latents.iter().map(|r| r.rows).sum(),
                }
            })
            .collect()
    }
}

/// What each row reads, as tables of the kernels.
#[derive(Default)]
struct Reads {
    places: Vec<u64>,
    /// Where the device has each row's sequence's latents.
    spans: Vec<u64>,
    /// Where the device has each row's sequence's pooled keys.
    pooled: Vec<u64>,
    /// How many blocks each row chooses, or [`ALL`].
    picks: Vec<u32>,
    /// The rows that choose.
    choosers: Vec<u64>,
    /// Each row's place among them, if it is one.
    slots: Vec<u64>,
    /// How many keys each row reads.
    counts: Vec<u64>,
    /// Where each row's weights start.
    at: Vec<u64>,
    /// Weights of every row.
    weights: usize,
    /// The most complete blocks of any row that chooses.
    most_blocks: usize,
}

impl Reads {
    fn new(
        p: &LatentParams,
        sequences: &[Sequence],
        spans: &[u64],
        pooled: &[u64],
    ) -> Result<Self> {
        let mut all = Self::default();
        for ((s, &span), &pooled) in sequences.iter().zip(spans).zip(pooled) {
            for place in s.start..s.start + s.rows {
                let n = place + 1;
                all.slots.push(u64_of(all.choosers.len()));
                let (picks, count) = match p.index.filter(|i| n > i.topk) {
                    Some(i) => {
                        all.choosers.push(u64_of(all.places.len()));
                        all.most_blocks = all.most_blocks.max(n / i.block);
                        (
                            chosen_blocks(&i)?,
                            i.topk + if i.tail { n % i.block } else { 0 },
                        )
                    }
                    None => (ALL, n),
                };
                all.places.push(u64_of(place));
                all.spans.push(span);
                all.pooled.push(pooled);
                all.picks.push(picks);
                all.counts.push(u64_of(count));
                all.at.push(u64_of(all.weights));
                let weights = count.checked_mul(p.heads).ok_or_else(too_many)?;
                all.weights = all.weights.checked_add(weights).ok_or_else(too_many)?;
            }
        }
        // Blocks are numbered in `u32`s.
        u32::try_from(all.most_blocks).map_err(|_| too_many())?;
        Ok(all)
    }
}

impl Backend {
    /// Records the pooled rows of `blocks` whole blocks of `block` rows, `width` wide, as [`PoolGated`] pools them: values and gates
    /// of `t`, offsets of a block, the weighted sum from `-0`.
    fn pool(
        &self,
        batch: &mut Batch,
        t: Element,
        [width, block, blocks]: [usize; 3],
        [values, gates, offsets, out]: [&Buffer; 4],
    ) -> Result<()> {
        let mut args = vec![
            Arg::In(Arc::clone(&values.0)),
            Arg::In(Arc::clone(&gates.0)),
            Arg::In(Arc::clone(&offsets.0)),
            Arg::Out(Arc::clone(&out.0)),
        ];
        args.extend([blocks, block, width].map(|n| Arg::U64(u64_of(n))));
        record(batch, launch_over(self, t, POOL, blocks * width, args)?);
        Ok(())
    }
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
        let blocks = check_pool_gated::<Self>(params, values, gates, offset, out)?;
        let glm = params.inputs == params.dtype && params.from == SumFrom::Negative;
        let Some(offset) = offset.filter(|_| glm) else {
            return Err(Error::Unsupported(
                "pooling other than of values and gates of the output's type, with offsets, from -0, on CUDA",
            ));
        };
        if blocks == 0 {
            return Ok(());
        }
        let t = Element::new(params.dtype)?;
        let sizes = [params.width, params.block, blocks];
        self.pool(batch, t, sizes, [values, gates, offset, out])
    }
}

impl Backend {
    /// Records the step's index keys and gates, and the pooled keys of the blocks it completes, into each sequence's buffers.
    /// Returns where the device has each sequence's pooled keys, and what is read there.
    #[expect(clippy::too_many_arguments, reason = "the operands of an index")]
    fn extend_index(
        &self,
        batch: &mut Batch,
        t: Element,
        (index, weights, arithmetic): (
            &PooledIndex,
            &IndexWeights<Matrix, Self>,
            &LatentArithmetic,
        ),
        x: &Buffer,
        rows: usize,
        sequences: &[Sequence],
        states: &[LatentState<'_, Self>],
    ) -> Result<(Vec<u64>, Vec<Arg>)> {
        let (dim, width) = (index.dim, index.dim * t.dtype().size_bytes());
        let projected = project(self, batch, t, arithmetic.key, &weights.key, x, rows)?;
        let keys = self.alloc_unset(&index.keys(t.dtype(), rows))?;
        let mut args = vec![
            Arg::In(projected.0),
            Arg::In(Arc::clone(&weights.key_norm.0)),
            Arg::In(Arc::clone(&weights.key_bias.0)),
            Arg::Out(Arc::clone(&keys.0)),
        ];
        args.extend([rows, dim].map(|n| Arg::U64(u64_of(n))));
        record(batch, launch_over(self, t, LAYER_NORM, rows, args)?);
        let gates = project(self, batch, t, arithmetic.gate, &weights.gate, x, rows)?;

        let mut pooled = Vec::with_capacity(states.len());
        for (s, state) in sequences.iter().zip(states) {
            let Some(own) = &state.index else {
                pooled.push(Vec::new());
                continue;
            };
            copy(
                &mut batch.steps,
                &keys,
                s.at * width,
                &*own.next_keys,
                0,
                s.rows * width,
            );
            copy(
                &mut batch.steps,
                &gates,
                s.at * width,
                &*own.next_gates,
                0,
                s.rows * width,
            );
            let mut held = parts(&own.pooled);
            if let Some(out) = own.next_pooled.as_deref() {
                // The committed rows of the unfinished block, then the step's.
                let begun = s.start % index.block;
                let mut unfinished = |committed: &[Part<'_>], step: &Buffer| -> Result<Buffer> {
                    let mut all = last(committed, begun);
                    all.push(Part {
                        buffer: step,
                        start: s.at,
                        rows: s.rows,
                    });
                    let (joined, _) = gather(self, &[all], width, &mut batch.steps)?;
                    Ok(joined)
                };
                let block_keys = unfinished(&parts(&own.keys), &keys)?;
                let block_gates = unfinished(&parts(&own.gates), &gates)?;
                let completed = index.completed(s.start, s.rows);
                let views = [&block_keys, &block_gates, &weights.offsets, out];
                self.pool(batch, t, [dim, index.block, completed], views)?;
                held.push(Part {
                    buffer: out,
                    start: 0,
                    rows: completed,
                });
            }
            pooled.push(held);
        }
        let mut held = Vec::new();
        let spans = spans(self, &pooled, width, &mut batch.steps, &mut held)?;
        Ok((spans, held))
    }

    /// Records each choosing row's best blocks into a new buffer of `picks` per row.
    fn choose(
        &self,
        batch: &mut Batch,
        t: Element,
        (index, weights, arithmetic): (
            &PooledIndex,
            &IndexWeights<Matrix, Self>,
            &LatentArithmetic,
        ),
        [x, low]: [&Buffer; 2],
        (reads, pooled): (&Reads, &[Arg]),
        places: &Buffer,
    ) -> Result<Buffer> {
        let (rows, count) = (reads.places.len(), reads.choosers.len());
        let queries = project(self, batch, t, arithmetic.query, &weights.query, low, rows)?;
        let head_weights = project(self, batch, t, arithmetic.weight, &weights.weight, x, rows)?;
        let choosers = table(self, &reads.choosers)?;
        let scores_len = count.checked_mul(reads.most_blocks).ok_or_else(too_many)?;
        let scores = self.alloc_unset(&TensorDesc::new(DType::F32, [scores_len]))?;
        let [head_scale, scale] = index.scales();
        let mut args = vec![
            Arg::In(queries.0),
            Arg::In(head_weights.0),
            Arg::In(table(self, &reads.pooled)?.0),
            Arg::In(Arc::clone(&places.0)),
            Arg::In(Arc::clone(&choosers.0)),
            Arg::Out(Arc::clone(&scores.0)),
        ];
        args.extend(
            [
                count,
                reads.most_blocks,
                index.heads,
                index.dim,
                index.block,
            ]
            .map(|n| Arg::U64(u64_of(n))),
        );
        args.extend([Arg::F32(head_scale), Arg::F32(scale)]);
        args.extend(pooled.iter().cloned());
        record(batch, launch_over(self, t, BLOCK_SCORES, scores_len, args)?);

        let most = chosen_blocks(index)?;
        let picked = count.checked_mul(most as usize).ok_or_else(too_many)?;
        let chosen = self.alloc_unset(&TensorDesc::new(DType::U32, [picked]))?;
        let args = vec![
            Arg::In(scores.0),
            Arg::In(Arc::clone(&places.0)),
            Arg::In(choosers.0),
            Arg::Out(Arc::clone(&chosen.0)),
            Arg::U64(u64_of(count)),
            Arg::U64(u64_of(reads.most_blocks)),
            Arg::U32(most),
            Arg::U64(u64_of(index.block)),
        ];
        record(
            batch,
            Launch::over(
                &self.device,
                kernel(self, "block_choice")?,
                u64_of(count),
                args,
            )?,
        );
        Ok(chosen)
    }
}

impl Backend {
    /// Records the step's latents into each sequence's buffer. Returns where the device has each sequence's latents, and what is
    /// read there.
    #[expect(clippy::many_single_char_names, reason = "the names in the definition")]
    fn latents(
        &self,
        batch: &mut Batch,
        t: Element,
        (p, w, a): (
            &LatentParams,
            &LatentWeights<Matrix, Self>,
            &LatentArithmetic,
        ),
        x: &Buffer,
        steps: &[Sequence],
        sequences: &[LatentState<'_, Self>],
    ) -> Result<(Vec<u64>, Vec<Arg>)> {
        let rows = steps.iter().map(|s| s.rows).sum();
        let kv = project(self, batch, t, a.kv_a, &w.kv_a, x, rows)?;
        let next = self.alloc_unset(&p.latents(rows))?;
        let norm = NormParams {
            dtype: p.dtype,
            width: p.latent,
            eps: p.norm_eps,
        };
        record_norm(self, batch, &norm, Some(&w.kv_norm), [&kv, &next], true)?;
        let width = p.latent * t.dtype().size_bytes();
        let mut latents = Vec::with_capacity(steps.len());
        for (s, state) in steps.iter().zip(sequences) {
            copy(
                &mut batch.steps,
                &next,
                s.at * width,
                &*state.next_latents,
                0,
                s.rows * width,
            );
            // Read where they are, behind the committed ones if they are right behind them.
            let mut all = parts(&state.latents);
            all.push(Part {
                buffer: &*state.next_latents,
                start: 0,
                rows: s.rows,
            });
            latents.push(all);
        }
        let mut held = Vec::new();
        let spans = spans(self, &latents, width, &mut batch.steps, &mut held)?;
        Ok((spans, held))
    }

    /// Records what each head of each row reads, into a new buffer as `[heads, rows, latent]`: `queries` are as that, `latents` what
    /// the rows' spans read, and `chosen` each choosing row's blocks, how many, and their size.
    #[expect(clippy::too_many_arguments, reason = "the operands of attention")]
    fn attended(
        &self,
        batch: &mut Batch,
        t: Element,
        p: &LatentParams,
        (queries, latents): (&Buffer, &[Arg]),
        reads: &Reads,
        [places, picks]: [Buffer; 2],
        chosen: Option<(Buffer, u32, usize)>,
    ) -> Result<Buffer> {
        let rows = reads.places.len();
        let (chosen, most, block) = chosen.map_or((Arg::Null, 0, 1), |(chosen, most, block)| {
            (Arg::In(chosen.0), most, block)
        });
        let reading = vec![
            Arg::In(places.0),
            Arg::In(picks.0),
            Arg::In(table(self, &reads.slots)?.0),
            chosen,
            Arg::U32(most),
            Arg::U64(u64_of(block)),
            Arg::In(table(self, &reads.counts)?.0),
            Arg::In(table(self, &reads.at)?.0),
        ];
        let shape = [rows, p.heads, p.latent].map(|n| Arg::U64(u64_of(n)));
        let scratch = self.alloc_unset(&TensorDesc::new(DType::F32, [reads.weights]))?;
        let spans = table(self, &reads.spans)?;
        let mut args = vec![
            Arg::In(Arc::clone(&queries.0)),
            Arg::In(Arc::clone(&spans.0)),
        ];
        args.extend(reading.iter().cloned());
        args.push(Arg::Out(Arc::clone(&scratch.0)));
        args.extend(shape.iter().cloned());
        args.push(Arg::F32(p.scale()));
        args.extend(latents.iter().cloned());
        record(
            batch,
            launch_over(self, t, LATENT_WEIGHTS, rows * p.heads, args)?,
        );

        let attended = self.alloc_unset(&TensorDesc::new(t.dtype(), [p.heads * rows, p.latent]))?;
        let mut args = vec![Arg::In(spans.0)];
        args.extend(reading);
        args.extend([Arg::In(scratch.0), Arg::Out(Arc::clone(&attended.0))]);
        args.extend(shape);
        args.extend(latents.iter().cloned());
        record(
            batch,
            launch_over(self, t, LATENT_VALUES, rows * p.heads * p.latent, args)?,
        );
        Ok(attended)
    }
}

impl<Q: QuantFormat> LatentAttention<Q> for Backend
where
    Self: Linear<Q, Matrix = Matrix>,
{
    #[expect(clippy::many_single_char_names, reason = "the names in the definition")]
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
        let (p, w, a) = (params, weights, arithmetic);
        let rows = check_latent(p, w, w.q_a.rows(), x, sequences, out)?;
        check_rounding(a.profile, sequences)?;
        native(
            a.profile,
            "latent attention that replays another engine's rounding",
        )?;
        check_matrices(p, w)?;
        let steps = Sequence::of(sequences);
        let norm = |width| NormParams {
            dtype: p.dtype,
            width,
            eps: p.norm_eps,
        };

        batch.atomically(|batch| {
            let (spans, latents) = self.latents(batch, t, (p, w, a), x, &steps, sequences)?;

            // Queries: the low-rank one, and each head's in the latents' space.
            let low = project(self, batch, t, a.q_a, &w.q_a, x, rows)?;
            let normed = self.alloc_unset(&TensorDesc::new(t.dtype(), [rows, w.q_a.rows()]))?;
            record_norm(
                self,
                batch,
                &norm(w.q_a.rows()),
                Some(&w.q_norm),
                [&low, &normed],
                true,
            )?;
            let queries = project(self, batch, t, a.q_b, &w.q_b, &normed, rows)?;
            let queries = self.permuted(batch, t, &queries, [rows, p.heads, p.query])?;
            let queries = self.per_head(batch, t, (a.keys, true), &w.keys, &queries, rows)?;

            let indexed = p.index.zip(w.index.as_ref());
            let pooled = match indexed {
                Some((index, iw)) => Some(self.extend_index(
                    batch,
                    t,
                    (&index, iw, a),
                    x,
                    rows,
                    &steps,
                    sequences,
                )?),
                None => None,
            };
            let pooled_spans = pooled
                .as_ref()
                .map_or_else(|| vec![0; steps.len()], |(spans, _)| spans.clone());
            let reads = Reads::new(p, &steps, &spans, &pooled_spans)?;
            let places = table(self, &reads.places)?;
            let picks = table(self, &reads.picks)?;
            let chosen = match (indexed, &pooled) {
                (Some((index, iw)), Some((_, pooled))) if !reads.choosers.is_empty() => {
                    let read = (&reads, &pooled[..]);
                    let chosen =
                        self.choose(batch, t, (&index, iw, a), [x, &normed], read, &places)?;
                    Some((chosen, chosen_blocks(&index)?, index.block))
                }
                _ => None,
            };
            let attended = self.attended(
                batch,
                t,
                p,
                (&queries, &latents),
                &reads,
                [places, picks],
                chosen,
            )?;
            let values = self.per_head(batch, t, (a.values, false), &w.values, &attended, rows)?;
            let values = self.permuted(batch, t, &values, [p.heads, rows, p.value])?;
            let args = [Arg::In(values.0), Arg::Out(Arc::clone(&out.0))];
            let launch = product_launch(self, batch, t, a.o, false, &w.o, None, args, rows)?;
            record(batch, launch);
            Ok(())
        })
    }
}

/// Each row is computed on its own, from its sequence's latents and pooled keys alone.
impl<Q: QuantFormat> ExactLatentAttention<Q> for Backend where Self: Linear<Q, Matrix = Matrix> {}
