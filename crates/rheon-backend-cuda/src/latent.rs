//! Latent attention, in Native arithmetic: products over every row; the index's keys, gates and pooled keys; each row's choice of
//! blocks; attention over the latents that each head of each row reads, laid out head by head; then the value and output products.

use std::sync::Arc;

use rheon_core::{
    CacheRows, DType, Error, Profile, QuantFormat, Result, TensorDesc,
    backend::{Backend as _, Batch as _},
};
use rheon_layers::{
    attn::{
        BlockOrder, ExactLatentAttention, IndexScores as _, IndexWeights, LatentArithmetic,
        LatentAttention, LatentParams, LatentState, LatentWeights, PickBest as _, PickParams,
        PoolGated, PoolParams, PooledIndex, ScoredRows, SumFrom, check_latent, check_pool_gated,
        check_rounding,
    },
    base::{LayerNorm as _, Linear, NormParams},
};

use crate::{
    Backend, Batch, Buffer,
    attn::{Part, gather, last, parts, spans, too_many},
    base::{
        self, Element, Family, kernel, launch_over, native, product_launch, project, record,
        record_norm, u64_of,
    },
    kernels::{Arg, Launch},
    matrix::Matrix,
    queue::copy,
    tables::table,
};

const POOL: Family = Family::new("pool_f32", "pool_bf16");
const LATENT_WEIGHTS: Family = Family::new("latent_weights_f32", "latent_weights_bf16");
const LATENT_VALUES: Family = Family::new("latent_values_f32", "latent_values_bf16");

/// The launches of a latent read of `rows` rows in Native arithmetic, as [`Weighting::Once`](rheon_layers::attn::Weighting::Once)
/// says, its weights then its values: `queries` and `out` are rows of `heads` heads `width` wide, and of `tables`, each row's sequence's
/// latents' address, its count of picks, and where its weights start, of `weights` in all; `picks` are rows of `picked`, the places
/// it reads. `held` is what is read through the tables.
#[expect(clippy::too_many_arguments, reason = "the operands of a read")]
pub fn launches(
    backend: &Backend,
    t: Element,
    (heads, width, scale): (usize, usize, f32),
    [queries, out]: [Arg; 2],
    ([spans, counts, at], picks, picked): ([Buffer; 3], Arg, usize),
    weights: usize,
    held: &[Arg],
    rows: usize,
) -> Result<[Launch; 2]> {
    let scratch = backend.alloc_unset(&TensorDesc::new(DType::F32, [weights.max(1)]))?;
    let reading = [
        Arg::In(spans.0),
        picks,
        Arg::U64(u64_of(picked)),
        Arg::In(counts.0),
        Arg::In(at.0),
    ];
    let shape = [rows, heads, width].map(|n| Arg::U64(u64_of(n)));
    let mut args = vec![queries];
    args.extend(reading.iter().cloned());
    args.push(Arg::Out(Arc::clone(&scratch.0)));
    args.extend(shape.iter().cloned());
    args.push(Arg::F32(scale));
    args.extend(held.iter().cloned());
    let weighed = launch_over(backend, t, LATENT_WEIGHTS, rows * heads, args)?;

    let mut args = Vec::from(reading);
    args.extend([Arg::In(scratch.0), out]);
    args.extend(shape);
    args.extend(held.iter().cloned());
    let read = launch_over(backend, t, LATENT_VALUES, rows * heads * width, args)?;
    Ok([weighed, read])
}

/// A row that reads every key up to its own.
const ALL: u32 = u32::MAX;

/// How many blocks a row that chooses reads, besides its unfinished one.
fn chosen_blocks(index: &PooledIndex) -> Result<u32> {
    u32::try_from(index.topk / index.block)
        .ok()
        .filter(|&n| n != ALL)
        .ok_or_else(|| Error::Shape("too many blocks to choose".into()))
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
    /// How many blocks each row chooses, or [`ALL`].
    picks: Vec<u32>,
    /// How many rows choose.
    choosers: usize,
    /// How many complete blocks each row scores: none unless it chooses.
    scored: Vec<usize>,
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
    fn new(p: &LatentParams, sequences: &[Sequence], spans: &[u64]) -> Result<Self> {
        let mut all = Self::default();
        for (s, &span) in sequences.iter().zip(spans) {
            for place in s.start..s.start + s.rows {
                let n = place + 1;
                let ranked = p.index.filter(|i| i.ranks(place, BlockOrder::ByScore));
                all.scored.push(ranked.map_or(0, |i| n / i.block));
                let (picks, count) = match ranked {
                    Some(i) => {
                        all.choosers += 1;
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
    /// Records the pooled rows of `blocks` whole blocks of `values` and `gates`, as [`PoolGated`] pools them.
    fn pool(
        &self,
        batch: &mut Batch,
        params: &PoolParams,
        blocks: usize,
        [values, gates, out]: [&Buffer; 3],
        offset: Option<&Buffer>,
    ) -> Result<()> {
        let (t, inputs) = (Element::new(params.dtype)?, Element::new(params.inputs)?);
        let mut args = vec![
            Arg::In(Arc::clone(&values.0)),
            Arg::In(Arc::clone(&gates.0)),
            Arg::U32(u32::from(inputs == Element::Bf16)),
            offset.map_or(Arg::Null, |offset| Arg::In(Arc::clone(&offset.0))),
            Arg::F32(params.from.zero()),
            Arg::Out(Arc::clone(&out.0)),
        ];
        args.extend([blocks, params.block, params.width].map(|n| Arg::U64(u64_of(n))));
        record(
            batch,
            launch_over(self, t, POOL, blocks * params.width, args)?,
        );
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
        self.pool(batch, params, blocks, [values, gates, out], offset)
    }
}

impl Backend {
    /// Records the step's index keys and gates, and the pooled keys of the blocks it completes, into each sequence's buffers.
    /// Returns each sequence's pooled keys.
    #[expect(clippy::too_many_arguments, reason = "the operands of an index")]
    fn extend_index<'s>(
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
        states: &'s [LatentState<'_, Self>],
    ) -> Result<Vec<Vec<Part<'s>>>> {
        let (dim, width) = (index.dim, index.dim * t.dtype().size_bytes());
        let projected = project(self, batch, t, arithmetic.key, &weights.key, x, rows)?;
        let mut keys = self.alloc_unset(&index.keys(t.dtype(), rows))?;
        let norm = index.key_norm(t.dtype());
        let bias = Some(&weights.key_bias);
        self.layer_norm(batch, &norm, &weights.key_norm, bias, &projected, &mut keys)?;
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
                let params = PoolParams {
                    dtype: t.dtype(),
                    inputs: t.dtype(),
                    width: dim,
                    block: index.block,
                    from: SumFrom::Negative,
                };
                let views = [&block_keys, &block_gates, out];
                self.pool(batch, &params, completed, views, Some(&weights.offsets))?;
                held.push(Part {
                    buffer: out,
                    start: 0,
                    rows: completed,
                });
            }
            pooled.push(held);
        }
        Ok(pooled)
    }

    /// Records each choosing row's best blocks, of the `pooled` keys of its sequence among `sequences`, into a new buffer of `topk /
    /// block` a row, as [`PickBest`] keeps them best first.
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
        (sequences, reads, pooled): (&[Sequence], &Reads, &[Vec<Part<'_>>]),
    ) -> Result<Buffer> {
        let rows = reads.places.len();
        let queries = project(self, batch, t, arithmetic.query, &weights.query, low, rows)?;
        let head_weights = project(self, batch, t, arithmetic.weight, &weights.weight, x, rows)?;

        // Every row's scores of its complete blocks, if it chooses.
        let params = index.score_params(t.dtype(), Profile::Native, reads.most_blocks);
        let keyed: Vec<ScoredRows<'_, Self>> = (sequences.iter().zip(pooled))
            .map(|(s, parts)| ScoredRows {
                rows: s.rows,
                keys: (parts.iter())
                    .map(|part| CacheRows {
                        buffer: part.buffer,
                        start: part.start,
                        rows: part.rows,
                    })
                    .collect(),
            })
            .collect();
        let [queries, head_weights] = [&queries, &head_weights].map(|buffer| CacheRows {
            buffer,
            start: 0,
            rows,
        });
        let mut scores =
            self.alloc_unset(&TensorDesc::new(DType::F32, [rows, reads.most_blocks]))?;
        self.index_scores(
            batch,
            &params,
            &queries,
            &head_weights,
            &keyed,
            &reads.scored,
            &mut scores,
        )?;

        // Each row's best, best first, of the blocks it scores: none if it doesn't choose.
        chosen_blocks(index)?;
        let keep = index.topk / index.block;
        let mut chosen = self.alloc_unset(&TensorDesc::new(DType::U32, [rows, keep]))?;
        if keep > 0 {
            let counts: Vec<u32> = (reads.scored.iter())
                .map(|&n| u32::try_from(n).map_err(|_| too_many()))
                .collect::<Result<_>>()?;
            let pick = PickParams {
                places: reads.most_blocks,
                keep,
                order: BlockOrder::ByScore,
            };
            let counts = table(self, &counts)?;
            self.pick_best(batch, &pick, &scores, &counts, None, &mut chosen)?;
        }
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

    /// Records what each head of each row reads, into a new buffer of rows of heads: `queries` are as that, `latents` what the rows'
    /// spans read, and `chosen` each choosing row's blocks, how many, and their size. Each row's places are written first, as a read by
    /// picks takes them.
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
        let counts = table(self, &reads.counts)?;
        let width = reads.counts.iter().copied().max().unwrap_or(0);
        let width = usize::try_from(width).map_err(|_| too_many())?.max(1);
        let listed = self.alloc_unset(&TensorDesc::new(DType::U32, [rows, width]))?;
        let args = vec![
            Arg::In(places.0),
            Arg::In(picks.0),
            chosen,
            Arg::U32(most),
            Arg::U64(u64_of(block)),
            Arg::In(Arc::clone(&counts.0)),
            Arg::Out(Arc::clone(&listed.0)),
            Arg::U64(u64_of(rows)),
            Arg::U64(u64_of(width)),
        ];
        let function = kernel(self, "latent_picks")?;
        record(
            batch,
            Launch::over(&self.device, function, u64_of(rows * width), args)?,
        );

        let attended = self.alloc_unset(&TensorDesc::new(t.dtype(), [rows, p.heads * p.latent]))?;
        let tables = [table(self, &reads.spans)?, counts, table(self, &reads.at)?];
        let launches = launches(
            self,
            t,
            (p.heads, p.latent, p.scale()),
            [
                Arg::In(Arc::clone(&queries.0)),
                Arg::Out(Arc::clone(&attended.0)),
            ],
            (tables, Arg::In(listed.0), width),
            reads.weights,
            latents,
            rows,
        )?;
        for launch in launches {
            record(batch, launch);
        }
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
            let mut latent =
                self.alloc_unset(&TensorDesc::new(p.dtype, [rows, p.heads * p.latent]))?;
            base::grouped(
                self,
                batch,
                (p.dtype, a.keys),
                true,
                &w.keys,
                &queries,
                &mut latent,
            )?;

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
            let reads = Reads::new(p, &steps, &spans)?;
            let places = table(self, &reads.places)?;
            let picks = table(self, &reads.picks)?;
            let chosen = match (indexed, &pooled) {
                (Some((index, iw)), Some(pooled)) if reads.choosers > 0 => {
                    let read = (&steps[..], &reads, &pooled[..]);
                    let chosen = self.choose(batch, t, (&index, iw, a), [x, &normed], read)?;
                    Some((chosen, chosen_blocks(&index)?, index.block))
                }
                _ => None,
            };
            let attended = self.attended(
                batch,
                t,
                p,
                (&latent, &latents),
                &reads,
                [places, picks],
                chosen,
            )?;
            let mut values =
                self.alloc_unset(&TensorDesc::new(p.dtype, [rows, p.heads * p.value]))?;
            base::grouped(
                self,
                batch,
                (p.dtype, a.values),
                false,
                &w.values,
                &attended,
                &mut values,
            )?;
            let args = [Arg::In(values.0), Arg::Out(Arc::clone(&out.0))];
            let launch = product_launch(self, batch, t, a.o, false, &w.o, None, args, rows)?;
            record(batch, launch);
            Ok(())
        })
    }
}

/// Each row is computed on its own, from its sequence's latents and pooled keys alone.
impl<Q: QuantFormat> ExactLatentAttention<Q> for Backend where Self: Linear<Q, Matrix = Matrix> {}
