//! GLM-5's latent attention made of shared parts, in the whole op's order and with the choices that give its bytes.

use std::ops::Range;

use rheon_core::{
    Backend, Batch as _, DType, Error, Profile, QuantFormat, Result, TensorDesc,
    ir::{Effect, Passing, StepShape},
};
use rheon_layers::{
    attn::{
        AttendParams, AttendPicked, BlockOrder, CacheRows, Combining, ExpandBlocks, IndexScores,
        IndexState, IndexWeights, KeyedRows, LatentArithmetic, LatentParams, LatentState,
        LatentWeights, PickBest, PickOrder, PickedReads, PickedSource, PoolGated, PoolParams,
        PooledIndex, Rounding, Span, SumFrom, Weighting, check_latent, check_rounding, last_rows,
    },
    base::{
        CopyRows, GroupedLinearTransposed, LayerNorm, Linear, NormParams, RmsNorm, SlotVisit, Term,
        load::check_matrix,
    },
};
use rheon_mixers::{
    Best, IndexedRows, Mixer, MixerLayer, MixerSlots, Passed, UsedStates, Weighted, best_blocks,
};
use rheon_states::{Both, Pooled, PooledParams, Rows, RowsParams};

use super::{LatentLayer, latent_params, latent_step, writes_own};
use crate::config::NO_TAIL;

/// What a backend runs GLM-5's latent attention by parts with.
pub trait LatentParts<Q: QuantFormat>:
    GroupedLinearTransposed<Q>
    + RmsNorm
    + LayerNorm
    + CopyRows
    + PoolGated
    + IndexScores
    + PickBest
    + ExpandBlocks
    + AttendPicked
{
}

impl<B, Q: QuantFormat> LatentParts<Q> for B where
    B: GroupedLinearTransposed<Q>
        + RmsNorm
        + LayerNorm
        + CopyRows
        + PoolGated
        + IndexScores
        + PickBest
        + ExpandBlocks
        + AttendPicked
{
}

/// GLM-5's latent attention as [`Latent`](super::Latent) is, each layer run by [`latent_by_parts`].
#[derive(Clone, Copy, Debug)]
pub struct ByParts;

impl<B, Q> Mixer<B, Q> for ByParts
where
    B: LatentParts<Q>,
    Q: QuantFormat,
{
    type Params = LatentLayer;
    type State = Both<Rows, Pooled>;
    type Weights = LatentWeights<B::Matrix, B>;
    /// None: its products take no terms yet.
    type Terms<R: Send + Sync> = ();

    fn borrow<R: Send + Sync>((): &()) {}

    fn check_terms<T: Term<B>>(
        _: &B,
        _: (&LatentLayer, &Self::Weights),
        (): &(),
        _: &[Effect],
    ) -> Result<()> {
        Ok(())
    }

    fn check(
        params: &LatentLayer,
        _: &Self::Weights,
        states: &[(&(RowsParams, PooledParams), Effect)],
        passing: Passing,
    ) -> Result<()> {
        writes_own(states, passing, &latent_params(&params.config)?)
    }

    fn encode<T: Term<B>>(
        backend: &B,
        batch: &mut B::Batch,
        params: &LatentLayer,
        (weights, (), _): MixerLayer<'_, '_, '_, B, Q, Self, T>,
        shape: StepShape,
        x: &B::Buffer,
        states: UsedStates<'_, '_, B, Both<Rows, Pooled>>,
        _: &mut Passed<'_, B>,
        out: &mut B::Buffer,
    ) -> Result<()> {
        let step = (backend, batch, params, shape);
        latent_step(step, states, |batch, arithmetic, sequences| {
            let latent = &params.config.latent;
            latent_by_parts(
                backend, batch, latent, weights, arithmetic, x, sequences, out,
            )
        })
    }
}

/// None.
impl<B, Q> MixerSlots<B, Q> for ByParts
where
    B: LatentParts<Q>,
    Q: QuantFormat,
{
    fn slots<R: Send + Sync>(
        _: (&LatentLayer, &Self::Weights),
        (): &mut (),
        _: &[Effect],
        _: &mut impl SlotVisit<R>,
    ) -> Result<()> {
        Ok(())
    }
}

/// Encodes GLM-5's latent attention, with its index, on the rows of `x`, those of `sequences[0]` first, as
/// [`LatentAttention::latent_attention`](rheon_layers::attn::LatentAttention::latent_attention) does, by shared parts:
///
/// 1. the query down, its RMS norm and up, the step's latents, and the query into latent space by each head's key matrix, transposed;
/// 2. the index's queries, head weights, keys and gates, whose terms are added as by a matrix stored by inputs, and the keys' layer norm;
/// 3. each sequence's latents, keys and gates written to its state, and the blocks it completes pooled;
/// 4. the blocks that rows past `topk` places keep, by [`best_blocks`] with [`PooledIndex::score_params`] and best first, and the
///    places of each row's blocks and of its unfinished block, as [`ExpandBlocks`] lists them; if no row of the step ranks its blocks,
///    each reads every place through its own, a range;
/// 5. what each head reads, a call for each run of rows that round alike: [`Weighting::Once`] in the step's profile, or
///    [`Weighting::Staged`] at each row's count of places;
/// 6. each head's value matrix, and the output projection.
///
/// A layer without an index, or whose index leaves out each row's unfinished block, is refused, as is a matrix of another shape than
/// its sizes give.
#[expect(clippy::too_many_arguments, reason = "the operands of a layer")]
pub fn latent_by_parts<B: LatentParts<Q>, Q: QuantFormat>(
    backend: &B,
    batch: &mut B::Batch,
    params: &LatentParams,
    weights: &LatentWeights<B::Matrix, B>,
    arithmetic: &LatentArithmetic,
    x: &B::Buffer,
    sequences: &mut [LatentState<'_, B>],
    out: &mut B::Buffer,
) -> Result<()> {
    let rank = backend.shape(&weights.q_a)[0];
    let total = check_latent(params, weights, rank, x, sequences, out)?;
    check_rounding(arithmetic.profile, sequences)?;
    let (Some(index), Some(index_weights)) = (params.index, &weights.index) else {
        return Err(Error::Unsupported(
            "latent attention by parts without an index",
        ));
    };
    if !index.tail {
        return Err(Error::Unsupported(NO_TAIL));
    }
    check_matrices(backend, params, weights, rank)?;
    let (dtype, profile) = (params.dtype, arithmetic.profile);
    let layer = (params, weights, arithmetic);
    let rows = |width: usize| backend.alloc_unset(&TensorDesc::new(dtype, [total, width]));

    batch.atomically(|batch| {
        // The step's rows, written to each sequence's state, with the blocks it completes.
        let step = project(backend, batch, (&index, index_weights), layer, x, rows)?;
        let spans = spans(sequences);
        let pooled = (&index, &index_weights.offsets);
        keep(backend, batch, params, pooled, &step, sequences, &spans)?;
        // Each sequence's latents and pooled keys, joined now if it kept them in parts, so that the copies needn't wait for its picks.
        let joined = joined(
            backend,
            batch,
            (params, &index),
            &step.latents,
            sequences,
            &spans,
        )?;
        let latents = (sequences.iter().zip(&spans).zip(&joined))
            .map(|((state, &span), joined)| {
                let next = CacheRows {
                    buffer: &*state.next_latents,
                    start: 0,
                    rows: span.rows,
                };
                as_joined(joined.latents.as_ref(), then(&state.latents, Some(next)))
            })
            .collect::<Vec<_>>();

        // The blocks that each row keeps, best first, and the places it reads: none if no row ranks its blocks, so that each reads
        // every place through its own.
        let indexed = indexed(&index, sequences, &spans, &joined)?;
        let scorer = Weighted {
            params: index.score_params(dtype, profile, 0),
            queries: &step.index_queries,
            weights: &step.head_weights,
        };
        let selector = Best(BlockOrder::ByScore);
        let ids = best_blocks(backend, batch, &index, (&scorer, &selector), &indexed)?;
        let places = match ids {
            Some(ids) => {
                let picks = TensorDesc::new(DType::U32, [total, index.picks()]);
                let mut places = backend.alloc_unset(&picks)?;
                let order = BlockOrder::ByScore;
                backend.expand_blocks(batch, &index, order, &spans, Some(&ids), &mut places)?;
                Some(places)
            }
            None => None,
        };

        // What each head reads, then its value, and the output.
        let mut read = rows(params.heads * params.latent)?;
        let picked = (places.as_ref(), &index, profile);
        let keyed = (&spans[..], &latents[..]);
        let queries = &step.queries;
        attend(
            backend, batch, params, picked, sequences, keyed, queries, &mut read,
        )?;
        let mut values = rows(params.heads * params.value)?;
        let (value, o) = (arithmetic.values, arithmetic.o);
        backend.matmul_grouped(batch, dtype, value, &weights.values, &read, &mut values)?;
        backend.matmul(batch, dtype, o, &weights.o, &values, out)
    })
}

/// Checks each matrix of a layer of `params` and its index against the shape its sizes give, `rank` its query's: `[outputs, inputs]`.
fn check_matrices<B: Linear<Q>, Q: QuantFormat>(
    backend: &B,
    params: &LatentParams,
    weights: &LatentWeights<B::Matrix, B>,
    rank: usize,
) -> Result<()> {
    let (p, w) = (params, weights);
    let (Some(PooledIndex { heads, dim, .. }), Some(index)) = (p.index, &w.index) else {
        return Err(Error::Shape("an index without its weights".into()));
    };
    let check = |name, matrix, want| check_matrix(name, backend.shape(matrix), want);
    check("q_a", &w.q_a, [rank, p.hidden])?;
    check("q_b", &w.q_b, [p.heads * p.query, rank])?;
    check("kv_a", &w.kv_a, [p.latent, p.hidden])?;
    check("o", &w.o, [p.hidden, p.heads * p.value])?;
    for (name, matrices, want) in [
        ("a key matrix", &w.keys, [p.query, p.latent]),
        ("a value matrix", &w.values, [p.value, p.latent]),
    ] {
        matrices.iter().try_for_each(|m| check(name, m, want))?;
    }
    check("the index query", &index.query, [heads * dim, rank])?;
    check("the index key", &index.key, [dim, p.hidden])?;
    check("the index's head weights", &index.weight, [heads, p.hidden])?;
    check("the index's gate", &index.gate, [dim, p.hidden])
}

/// A step's rows, as its reads and its index take them.
struct Projected<B: Backend> {
    /// Its latent queries, `[rows, heads · latent]`.
    queries: B::Buffer,
    /// Its latents, `[rows, latent]`.
    latents: B::Buffer,
    /// Its index queries, `[rows, index heads · dim]`.
    index_queries: B::Buffer,
    /// Its index's head weights, before they are scaled, `[rows, index heads]`.
    head_weights: B::Buffer,
    /// Its index keys, normed, `[rows, dim]`.
    keys: B::Buffer,
    /// Its gates, `[rows, dim]`.
    gates: B::Buffer,
}

/// Encodes the rows of a step of `x` that a layer reads and indexes by, by `index` of weights `iw`, each into a buffer that `rows` makes
/// of a width.
fn project<B: LatentParts<Q>, Q: QuantFormat>(
    backend: &B,
    batch: &mut B::Batch,
    (index, iw): (&PooledIndex, &IndexWeights<B::Matrix, B>),
    (params, weights, arithmetic): (
        &LatentParams,
        &LatentWeights<B::Matrix, B>,
        &LatentArithmetic,
    ),
    x: &B::Buffer,
    rows: impl Fn(usize) -> Result<B::Buffer>,
) -> Result<Projected<B>> {
    let (p, w, a) = (params, weights, arithmetic);
    let dtype = p.dtype;
    let norm = |width| NormParams {
        dtype,
        width,
        eps: p.norm_eps,
    };

    // The query, down, normed and up; the latents; then the query into latent space by each head's key matrix.
    let rank = backend.shape(&w.q_a)[0];
    let (mut low, mut normed) = (rows(rank)?, rows(rank)?);
    backend.matmul(batch, dtype, a.q_a, &w.q_a, x, &mut low)?;
    backend.rms_norm(batch, &norm(rank), &w.q_norm, &low, &mut normed)?;
    let mut query = rows(p.heads * p.query)?;
    backend.matmul(batch, dtype, a.q_b, &w.q_b, &normed, &mut query)?;
    let (mut raw, mut latents) = (rows(p.latent)?, rows(p.latent)?);
    backend.matmul(batch, dtype, a.kv_a, &w.kv_a, x, &mut raw)?;
    backend.rms_norm(batch, &norm(p.latent), &w.kv_norm, &raw, &mut latents)?;
    let mut queries = rows(p.heads * p.latent)?;
    backend.matmul_grouped_transposed(batch, dtype, a.keys, &w.keys, &query, &mut queries)?;

    // The index's: queries from the normed query, head weights, keys, gates added as by a matrix stored by inputs, and the keys' norm.
    let mut index_queries = rows(index.heads * index.dim)?;
    backend.matmul(
        batch,
        dtype,
        a.query,
        &iw.query,
        &normed,
        &mut index_queries,
    )?;
    let mut head_weights = rows(index.heads)?;
    backend.matmul(batch, dtype, a.weight, &iw.weight, x, &mut head_weights)?;
    let (mut raw, mut keys, mut gates) = (rows(index.dim)?, rows(index.dim)?, rows(index.dim)?);
    backend.matmul(batch, dtype, a.key, &iw.key, x, &mut raw)?;
    backend.matmul_by_inputs(batch, dtype, a.gate, &iw.gate, x, &mut gates)?;
    let (key_norm, bias) = (index.key_norm(dtype), Some(&iw.key_bias));
    backend.layer_norm(batch, &key_norm, &iw.key_norm, bias, &raw, &mut keys)?;

    Ok(Projected {
        queries,
        latents,
        index_queries,
        head_weights,
        keys,
        gates,
    })
}

/// Writes each sequence's rows of `step` to its state, its latents, index keys and gates, and pools the blocks it completes by `index`
/// with its `offsets`.
fn keep<B: CopyRows + PoolGated>(
    backend: &B,
    batch: &mut B::Batch,
    params: &LatentParams,
    (index, offsets): (&PooledIndex, &B::Buffer),
    step: &Projected<B>,
    sequences: &mut [LatentState<'_, B>],
    spans: &[Span],
) -> Result<()> {
    let dtype = params.dtype;
    let size = dtype.size_bytes();
    let mut next = 0;
    for (state, span) in sequences.iter_mut().zip(spans) {
        let first = next;
        next += span.rows;
        if span.rows == 0 {
            continue;
        }
        let rows = |buffer| CacheRows {
            buffer,
            start: first,
            rows: span.rows,
        };
        let (latent, key) = (params.latent * size, index.dim * size);
        backend.copy_rows(batch, latent, &[rows(&step.latents)], state.next_latents)?;
        let held = (state.index.as_mut())
            .ok_or_else(|| Error::Shape("an index without its cache".into()))?;
        backend.copy_rows(batch, key, &[rows(&step.keys)], held.next_keys)?;
        backend.copy_rows(batch, key, &[rows(&step.gates)], held.next_gates)?;
        let written = [rows(&step.keys), rows(&step.gates)];
        pool(
            backend,
            batch,
            (dtype, index, offsets),
            held,
            *span,
            written,
        )?;
    }
    Ok(())
}

/// A sequence's latents and pooled keys, each as one buffer if it kept them in more than one part.
struct Joined<B: Backend> {
    latents: Option<B::Buffer>,
    pooled: Option<B::Buffer>,
}

/// Each sequence's [`Joined`] caches of a layer of `params` and `index`: its kept latents, then its rows of the step's `latents`,
/// those of `sequences[0]` first; and its kept pooled keys, then those its step completed.
fn joined<B: CopyRows>(
    b: &B,
    batch: &mut B::Batch,
    (params, index): (&LatentParams, &PooledIndex),
    latents: &B::Buffer,
    sequences: &[LatentState<'_, B>],
    spans: &[Span],
) -> Result<Vec<Joined<B>>> {
    let dtype = params.dtype;
    let mut next = 0;
    let mut each = |state: &LatentState<'_, B>, span: Span| {
        let first = next;
        next += span.rows;
        if span.rows == 0 {
            return Ok(Joined {
                latents: None,
                pooled: None,
            });
        }
        let step = CacheRows {
            buffer: latents,
            start: first,
            rows: span.rows,
        };
        let latents = join(b, batch, (dtype, params.latent), &state.latents, Some(step))?;
        let held = (state.index.as_ref())
            .ok_or_else(|| Error::Shape("an index without its cache".into()))?;
        let completed = completed(index, held, span);
        let pooled = join(b, batch, (dtype, index.dim), &held.pooled, completed)?;
        Ok(Joined { latents, pooled })
    };
    (sequences.iter().zip(spans))
        .map(|(state, &span)| each(state, span))
        .collect()
}

/// Rows `kept` in parts, then those of `step` if any, as one buffer of rows of `width` values of `dtype`, if `kept` has rows in more
/// than one part; else `None`.
fn join<B: CopyRows>(
    b: &B,
    batch: &mut B::Batch,
    (dtype, width): (DType, usize),
    kept: &[CacheRows<'_, B>],
    step: Option<CacheRows<'_, B>>,
) -> Result<Option<B::Buffer>> {
    if kept.iter().filter(|part| part.rows > 0).count() < 2 {
        return Ok(None);
    }
    let parts = then(kept, step);
    let rows = parts.iter().map(|part| part.rows).sum();
    let mut joined = b.alloc_unset(&TensorDesc::new(dtype, [rows, width]))?;
    b.copy_rows(batch, width * dtype.size_bytes(), &parts, &mut joined)?;
    Ok(Some(joined))
}

/// The rows of `parts`, as one part of `joined` if it holds them.
fn as_joined<'a, B: Backend>(
    joined: Option<&'a B::Buffer>,
    parts: Vec<CacheRows<'a, B>>,
) -> Vec<CacheRows<'a, B>> {
    match joined {
        Some(buffer) => vec![CacheRows {
            buffer,
            start: 0,
            rows: parts.iter().map(|part| part.rows).sum(),
        }],
        None => parts,
    }
}

/// The same rows as `kept`, then those of `last` if any.
fn then<'a, B: Backend>(
    kept: &[CacheRows<'a, B>],
    last: Option<CacheRows<'a, B>>,
) -> Vec<CacheRows<'a, B>> {
    let mut all = copied(kept);
    all.extend(last);
    all
}

/// Each sequence's rows of the step: its place, after its latents, and its rows.
fn spans<B: Backend>(sequences: &[LatentState<'_, B>]) -> Vec<Span> {
    let span = |s: &LatentState<'_, B>| Span {
        start: s.latents.iter().map(|part| part.rows).sum(),
        rows: s.chunks.iter().map(|chunk| chunk.rows).sum(),
    };
    sequences.iter().map(span).collect()
}

/// Pools the blocks that a sequence's step of `span` completes into its state, if any: of the kept rows of its unfinished block, then
/// the step's of `keys` and `gates`, as the whole op pools them.
fn pool<B: CopyRows + PoolGated>(
    b: &B,
    batch: &mut B::Batch,
    (dtype, index, offsets): (DType, &PooledIndex, &B::Buffer),
    state: &mut IndexState<'_, B>,
    span: Span,
    [keys, gates]: [CacheRows<'_, B>; 2],
) -> Result<()> {
    let completed = index.completed(span.start, span.rows);
    let Some(out) = state.next_pooled.as_deref_mut().filter(|_| completed > 0) else {
        return Ok(());
    };
    let params = PoolParams {
        dtype,
        inputs: dtype,
        width: index.dim,
        block: index.block,
        from: SumFrom::Negative,
    };
    let offsets = Some(offsets);
    let begun = span.start % index.block;
    let pooled = completed * index.block;

    // A step of whole blocks from a block's start has written them already.
    if begun == 0 && span.rows == pooled {
        return b.pool_gated(
            batch,
            &params,
            state.next_keys,
            state.next_gates,
            offsets,
            out,
        );
    }
    // Else the kept rows of the unfinished block, then the step's through the last block it completes, joined.
    let mut join = |kept: &[CacheRows<'_, B>], step: CacheRows<'_, B>| -> Result<B::Buffer> {
        let mut parts = last_rows(kept, begun);
        parts.push(CacheRows {
            rows: pooled - begun,
            ..step
        });
        let mut joined = b.alloc_unset(&index.keys(dtype, pooled))?;
        b.copy_rows(batch, index.dim * dtype.size_bytes(), &parts, &mut joined)?;
        Ok(joined)
    };
    let (keys, gates) = (join(&state.keys, keys)?, join(&state.gates, gates)?);
    b.pool_gated(batch, &params, &keys, &gates, offsets, out)
}

/// The pooled keys of the blocks that a sequence's step of `span` completes by `index`, if any, in its `held` state.
fn completed<'a, B: Backend>(
    index: &PooledIndex,
    held: &'a IndexState<'_, B>,
    span: Span,
) -> Option<CacheRows<'a, B>> {
    held.next_pooled.as_deref().map(|buffer| CacheRows {
        buffer,
        start: 0,
        rows: index.completed(span.start, span.rows),
    })
}

/// Each sequence's step and pooled keys, those it kept and those its step completed, or those `joined` holds, as [`best_blocks`] takes
/// them.
fn indexed<'a, B: Backend>(
    index: &PooledIndex,
    sequences: &'a [LatentState<'_, B>],
    spans: &[Span],
    joined: &'a [Joined<B>],
) -> Result<Vec<IndexedRows<'a, B>>> {
    let each = (sequences.iter().zip(spans).zip(joined)).map(|((state, &span), joined)| {
        let held = (state.index.as_ref())
            .ok_or_else(|| Error::Shape("an index without its cache".into()))?;
        let pooled = then(&held.pooled, completed(index, held, span));
        Ok(IndexedRows {
            span,
            pooled: vec![as_joined(joined.pooled.as_ref(), pooled)],
        })
    });
    each.collect()
}

/// Consecutive rows of a step that round alike: from row `first` of the step's, each sequence's part of them, as the sequence, its first
/// row of the step's and its rows.
struct Run {
    rounding: Rounding,
    first: usize,
    parts: Vec<[usize; 3]>,
}

/// The step's runs of rows that round alike, as each sequence's chunks say, in order.
fn runs<B: Backend>(sequences: &[LatentState<'_, B>]) -> Vec<Run> {
    let mut runs: Vec<Run> = Vec::new();
    let mut at = 0;
    for (sequence, state) in sequences.iter().enumerate() {
        let mut row = 0;
        for chunk in state.chunks.iter().filter(|chunk| chunk.rows > 0) {
            let part = [sequence, row, chunk.rows];
            match runs.last_mut() {
                Some(run) if run.rounding == chunk.rounding => match run.parts.last_mut() {
                    Some(last) if last[0] == sequence => last[2] += chunk.rows,
                    _ => run.parts.push(part),
                },
                _ => runs.push(Run {
                    rounding: chunk.rounding,
                    first: at,
                    parts: vec![part],
                }),
            }
            row += chunk.rows;
            at += chunk.rows;
        }
    }
    runs
}

/// Encodes into `out` what each head of each of the step's rows reads of its sequence's `latents`, at the places that `places` lists for
/// it in `index`'s order, or, without them, every place through its own, from its latent `queries`: a call for each run of rows that
/// round alike.
#[expect(clippy::too_many_arguments, reason = "the operands of a read")]
fn attend<B: AttendPicked>(
    b: &B,
    batch: &mut B::Batch,
    params: &LatentParams,
    (places, index, profile): (Option<&B::Buffer>, &PooledIndex, Profile),
    sequences: &[LatentState<'_, B>],
    (spans, latents): (&[Span], &[Vec<CacheRows<'_, B>>]),
    queries: &B::Buffer,
    out: &mut B::Buffer,
) -> Result<()> {
    let p = params;
    let attend = AttendParams {
        dtype: p.dtype,
        heads: p.heads,
        key_heads: 1,
        key: p.latent,
        value: p.latent,
        scale: p.scale(),
    };
    // Each row's count of places, as wide as a staged read is; or, without picks, its places, whose lengths those are.
    let places_of = spans
        .iter()
        .flat_map(|span| span.start..span.start + span.rows);
    let (lengths, ranges): (Vec<usize>, Vec<Range<usize>>) = match places {
        Some(_) => (
            places_of.map(|place| index.reads(place)).collect(),
            Vec::new(),
        ),
        None => (Vec::new(), places_of.map(|place| 0..place + 1).collect()),
    };
    for run in runs(sequences) {
        let keyed: Vec<KeyedRows<'_, B>> = (run.parts.iter())
            .map(|&[sequence, row, rows]| KeyedRows {
                start: spans[sequence].start + row,
                rows,
                first: 0,
                keys: copied(&latents[sequence]),
                values: copied(&latents[sequence]),
            })
            .collect();
        let rows: usize = run.parts.iter().map(|part| part[2]).sum();
        let own = run.first..run.first + rows;
        let weighting = match run.rounding {
            Rounding::Once => Weighting::Once { profile },
            Rounding::Staged => Weighting::Staged,
        };
        let combining = Combining {
            steps: Vec::new(),
            sink: None,
            weighting,
        };
        let reads = match places {
            Some(places) => PickedReads::Listed {
                picks: (places, index.picks()),
                order: PickOrder::Blocks { block: index.block },
                lengths: (weighting == Weighting::Staged).then(|| &lengths[own]),
            },
            None => PickedReads::Ranges {
                rows: &ranges[own],
                width: index.picks(),
            },
        };
        let sources = [PickedSource {
            sequences: &keyed,
            reads,
        }];
        let queries = CacheRows {
            buffer: queries,
            start: run.first,
            rows,
        };
        b.attend_picked(batch, &attend, &combining, &queries, &sources, out)?;
    }
    Ok(())
}

/// The same rows as `parts`.
fn copied<'a, B: Backend>(parts: &[CacheRows<'a, B>]) -> Vec<CacheRows<'a, B>> {
    parts.iter().map(|part| CacheRows { ..*part }).collect()
}
