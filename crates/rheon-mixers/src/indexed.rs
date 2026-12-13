//! Attention that reads the rows an index picks.

use std::{marker::PhantomData, num::NonZeroUsize, sync::Arc};

use rheon_core::{
    Backend, Batch as _, CacheRows, DType, DeviceBuffer as _, Error, QuantFormat, Result,
    TensorDesc, WeightArithmetic, ir::Effect,
};
use rheon_layers::{
    attn::{
        AttendParams, AttendPicked, Channels, Combining, ExpandBlocks, Pairs, PickBest, PickParams,
        PickedSource, PoolKeys, PooledIndex, RectifiedParams, RectifiedScores, Rotate,
        RotateParams, ScoredRows, Span, UNPICKED, check_rows,
    },
    base::{
        BiasedLinear, CopyRows, NormParams, Product, RmsNormOnce, SlotVisit, Term, TermSlot,
        borrow_slot, load,
    },
};
use rheon_states::{Access, Both, Held, Pooled, PooledParams, RowTensor, State, starts};

use crate::{Keys, KeysCx, Reading, ReadingSlots};

/// Each row reads the best blocks of the rows it sees, by an index of their mean keys, and its unfinished block. The index has query
/// heads and a key of its own, normed and turned as the attention's are, by as many channels; a block's key is the mean of its rows'
/// keys, normed, and turned at its first place. Qwen4's.
#[derive(Clone, Copy, Debug)]
pub struct Indexed;

/// Settings of [`Indexed`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IndexedParams {
    /// Sizes and budget.
    pub index: PooledIndex,
    /// Channels of a head that turn.
    pub rotated: usize,
    /// Epsilon of the norms.
    pub eps: f32,
}

/// Something for each of [`Indexed`]'s products, such as its term.
#[derive(Clone, Copy, Debug, Default)]
pub struct IndexedTerms<S> {
    /// Of the index queries.
    pub queries: S,
    /// Of the index key.
    pub key: S,
}

/// Weights of [`Indexed`].
#[derive(Debug)]
pub struct IndexedWeights<M, B: Backend> {
    /// Index queries, `[heads · dim, hidden]`.
    pub queries: Product<M, B>,
    /// Index key, `[dim, hidden]`.
    pub key: Product<M, B>,
    /// Weight of the queries' norm, as applied, `f32`.
    pub q_norm: B::Buffer,
    /// Weight of the key's norm, as applied, `f32`.
    pub k_norm: B::Buffer,
    /// Frequencies of the turn, `f32`, one for each pair of turned channels: the attention's table.
    pub frequencies: Arc<B::Buffer>,
}

impl Indexed {
    /// What the index keeps, beside the keys' state, in activations of type `dtype`.
    pub fn state(dtype: DType, params: &IndexedParams) -> Result<PooledParams> {
        let index = &params.index;
        index.check()?;
        if index.picks() == 0 {
            return Err(Error::InvalidConfig(format!(
                "an index of {index:?} whose rows read nothing"
            )));
        }
        let block = NonZeroUsize::new(index.block)
            .ok_or_else(|| Error::InvalidConfig(format!("an index of {index:?}")))?;
        let keys = RowTensor {
            dtype,
            width: index.dim,
        };
        Ok(PooledParams::new(keys, keys, block))
    }
}

impl<B, Q> Reading<B, Q> for Indexed
where
    B: AttendPicked
        + PoolKeys
        + RectifiedScores
        + PickBest
        + ExpandBlocks
        + Rotate
        + RmsNormOnce
        + BiasedLinear<Q>
        + CopyRows,
    Q: QuantFormat,
{
    type Params = IndexedParams;
    type Weights = IndexedWeights<B::Matrix, B>;
    type State<K: State<B>> = Both<K, Pooled>;
    type Terms<R: Send + Sync> = IndexedTerms<TermSlot<R>>;

    fn borrow<R: Send + Sync>(terms: &Self::Terms<R>) -> Self::Terms<&R> {
        IndexedTerms {
            queries: borrow_slot(&terms.queries),
            key: borrow_slot(&terms.key),
        }
    }

    fn check_terms<T: Term<B>>(
        backend: &B,
        weights: &Self::Weights,
        terms: &Self::Terms<T::Record>,
    ) -> Result<()> {
        weights
            .queries
            .check_slot::<Q, T>(backend, &terms.queries)?;
        weights.key.check_slot::<Q, T>(backend, &terms.key)
    }

    fn window(_: &IndexedParams) -> Option<NonZeroUsize> {
        None
    }

    fn read_the_step(_: &IndexedParams) -> bool {
        true
    }

    fn keys_state<K: State<B>>((keys, _): &(K::Params, PooledParams)) -> &K::Params {
        keys
    }

    fn check<K: State<B>>(
        attend: &AttendParams,
        params: &IndexedParams,
        _: &Self::Weights,
        (_, pooled): &(K::Params, PooledParams),
        effect: Effect,
    ) -> Result<()> {
        if effect != Effect::Writes {
            return Err(Error::InvalidConfig(
                "an index that doesn't write its state".into(),
            ));
        }
        let own = Self::state(attend.dtype, params)?;
        if *pooled != own {
            return Err(Error::InvalidConfig(format!(
                "an index of {own:?} and a state of {pooled:?}"
            )));
        }
        Ok(())
    }

    fn read<K: Keys<B, Q>, T: Term<B>>(
        cx: &KeysCx<'_, B>,
        batch: &mut B::Batch,
        params: &IndexedParams,
        (weights, terms): (&Self::Weights, &Self::Terms<&T::Record>),
        combining: &Combining<'_, B>,
        x: &B::Buffer,
        states: &mut [Held<'_, B, Both<K::State, Pooled>>],
        make: impl FnOnce(
            &mut B::Batch,
            &mut [Held<'_, B, K::State>],
        ) -> Result<(B::Buffer, K::Carried)>,
        out: &mut B::Buffer,
    ) -> Result<K::Carried> {
        let (mut keyed, mut pooled): (Vec<_>, Vec<_>) = states
            .iter_mut()
            .map(|held| held.reborrow().split())
            .unzip();
        if pooled
            .iter()
            .any(|held| !matches!(held.step, Access::Write(_)))
        {
            return Err(Error::InvalidConfig(
                "an index that doesn't write its state".into(),
            ));
        }
        let (queries, carried) = make(batch, &mut keyed)?;
        let index = Index::<B, Q> {
            cx,
            params,
            weights,
            format: PhantomData,
        };
        let i = &params.index;
        let asked = index.product::<T>(batch, (&weights.queries, terms.queries), x, i.heads)?;
        let asked = index.turned(
            batch,
            &asked,
            &weights.q_norm,
            (cx.rows, i.heads),
            (cx.spans, 1),
        )?;
        let raw = index.product::<T>(batch, (&weights.key, terms.key), x, 1)?;
        let blocks = index.pool(batch, &pooled, &raw)?;
        index.keep(batch, &mut pooled, &raw, blocks.as_ref())?;
        let picks = index.pick(batch, &asked, &pooled)?;
        let keyed = K::keyed(&keyed)?;
        let sources = [PickedSource {
            sequences: &keyed,
            picks: (&picks, i.picks()),
        }];
        cx.backend
            .attend_picked(batch, cx.params, combining, &queries, &sources, out)?;
        Ok(carried)
    }
}

/// What a call of [`Indexed`] works with.
struct Index<'a, B: BiasedLinear<Q>, Q: QuantFormat> {
    cx: &'a KeysCx<'a, B>,
    params: &'a IndexedParams,
    weights: &'a IndexedWeights<B::Matrix, B>,
    format: PhantomData<Q>,
}

impl<B, Q> Index<'_, B, Q>
where
    B: PoolKeys
        + RectifiedScores
        + PickBest
        + ExpandBlocks
        + Rotate
        + RmsNormOnce
        + CopyRows
        + BiasedLinear<Q>,
    Q: QuantFormat,
{
    /// `product · x`, with its term, if it has one, `heads` of the index's width a row.
    fn product<T: Term<B>>(
        &self,
        batch: &mut B::Batch,
        (product, slot): (&Product<B::Matrix, B>, TermSlot<&T::Record>),
        x: &B::Buffer,
        heads: usize,
    ) -> Result<B::Buffer> {
        let (b, t) = (self.cx.backend, self.cx.params.dtype);
        let desc = TensorDesc::new(t, [self.cx.rows, heads * self.params.index.dim]);
        let mut out = b.alloc_unset(&desc)?;
        let stored = (t, WeightArithmetic::Stored);
        product.encode_slot::<Q, T>(b, batch, stored, slot, x, &mut out)?;
        Ok(out)
    }

    /// `rows` of `heads`, normed by `weight`, then turned at the places that `spans` gives, `stride` apart.
    fn turned(
        &self,
        batch: &mut B::Batch,
        x: &B::Buffer,
        weight: &B::Buffer,
        (rows, heads): (usize, usize),
        (spans, stride): (&[Span], usize),
    ) -> Result<B::Buffer> {
        let (b, t, p) = (self.cx.backend, self.cx.params.dtype, self.params);
        let desc = TensorDesc::new(t, [rows, heads * p.index.dim]);
        let norm = NormParams {
            dtype: t,
            width: p.index.dim,
            eps: p.eps,
        };
        let mut normed = b.alloc_unset(&desc)?;
        b.rms_norm_once(batch, &norm, Some(weight), x, &mut normed)?;
        let sizes = RotateParams {
            dtype: t,
            heads,
            dim: p.index.dim,
            rotated: p.rotated,
            stride,
            channels: Channels::First,
            pairs: Pairs::Halves,
        };
        let mut out = b.alloc_unset(&desc)?;
        let frequencies = &self.weights.frequencies;
        b.rotate(batch, &sizes, frequencies, spans, &normed, &mut out)?;
        Ok(out)
    }

    /// The keys of the blocks that the sequences' steps complete, of each one's kept rows of its unfinished block and `raw`'s, normed
    /// and turned; none if no step completes one.
    fn pool(
        &self,
        batch: &mut B::Batch,
        pooled: &[Held<'_, B, Pooled>],
        raw: &B::Buffer,
    ) -> Result<Option<B::Buffer>> {
        let (b, t, i) = (self.cx.backend, self.cx.params.dtype, &self.params.index);
        let blocks: usize = pooled.iter().map(Held::completed).sum();
        if blocks == 0 {
            return Ok(None);
        }
        let mut unfinished = Vec::new();
        let mut spans = Vec::new();
        for (held, start) in pooled.iter().zip(starts(pooled)) {
            if held.completed() == 0 {
                continue;
            }
            let mut rows = held.unfinished()?;
            rows.push(CacheRows {
                buffer: raw,
                start,
                rows: held.at.rows,
            });
            unfinished.push(rows);
            spans.push(Span {
                start: held.first_completed() + self.cx.shift,
                rows: held.completed(),
            });
        }
        let unfinished: Vec<&[CacheRows<'_, B>]> = unfinished.iter().map(Vec::as_slice).collect();
        let mut means = b.alloc_unset(&i.keys(t, blocks))?;
        b.pool_keys(batch, t, i, &unfinished, &mut means)?;
        let weight = &self.weights.k_norm;
        self.turned(batch, &means, weight, (blocks, 1), (&spans, i.block))
            .map(Some)
    }

    /// Writes each sequence's rows of `raw`, and its rows of `made`, into its state.
    fn keep(
        &self,
        batch: &mut B::Batch,
        pooled: &mut [Held<'_, B, Pooled>],
        raw: &B::Buffer,
        made: Option<&B::Buffer>,
    ) -> Result<()> {
        let b = self.cx.backend;
        let width = self.params.index.dim * self.cx.params.dtype.size_bytes();
        let starts = starts(pooled);
        let mut done = 0;
        for (held, start) in pooled.iter_mut().zip(starts) {
            let (rows, completed) = (held.at.rows, held.completed());
            let (raw_to, pooled_to) = held.write(b, batch)?;
            let own = CacheRows {
                buffer: raw,
                start,
                rows,
            };
            b.copy_rows(batch, width, &[own], raw_to)?;
            if let (Some(made), Some(to)) = (made, pooled_to) {
                let own = CacheRows {
                    buffer: made,
                    start: done,
                    rows: completed,
                };
                b.copy_rows(batch, width, &[own], to)?;
                done += completed;
            }
        }
        Ok(())
    }

    /// Each row's picks, of `asked`'s queries.
    fn pick(
        &self,
        batch: &mut B::Batch,
        asked: &B::Buffer,
        pooled: &[Held<'_, B, Pooled>],
    ) -> Result<B::Buffer> {
        let (b, t, i) = (self.cx.backend, self.cx.params.dtype, &self.params.index);
        let sequences = pooled
            .iter()
            .map(|held| {
                Ok(IndexedRows {
                    span: Span {
                        start: held.at.start,
                        rows: held.at.rows,
                    },
                    pooled: held.pooled()?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        pick_places(b, batch, t, i, asked, &sequences)
    }
}

/// One sequence's rows of a step, and the pooled keys of its blocks, oldest first, through the last that the step completes, or more.
#[derive(Debug)]
pub struct IndexedRows<'a, B: Backend> {
    /// The step's rows.
    pub span: Span,
    /// A key for each block.
    pub pooled: Vec<CacheRows<'a, B>>,
}

/// The places each row of `sequences` reads, `[rows, index.picks()]` `u32`: its best `topk / block` of the `(p + 1) / block` complete
/// blocks it sees at place `p`, or all of them if there are no more, ascending, then its unfinished block's places through `p` if
/// `index.tail` says so, then [`UNPICKED`]. A block's score is [`RectifiedScores`]' of its pooled key, by `f32(√dim)` taken in `f64`;
/// the best are [`PickBest`]'s. Only rows that see more blocks than they keep are scored, in groups of at most 64. The
/// queries are `T`, `dtype`.
pub fn pick_places<B: RectifiedScores + PickBest + ExpandBlocks + CopyRows>(
    b: &B,
    batch: &mut B::Batch,
    dtype: DType,
    index: &PooledIndex,
    queries: &B::Buffer,
    sequences: &[IndexedRows<'_, B>],
) -> Result<B::Buffer> {
    index.check()?;
    let mut rows: usize = 0;
    for s in sequences {
        let Span { start, rows: count } = s.span;
        // The last place must fit a pick.
        let end = start
            .checked_add(count)
            .filter(|&end| end <= UNPICKED as usize);
        let end = end.ok_or_else(|| Error::Shape(format!("rows {start} + {count}")))?;
        let held = check_rows(dtype, &s.pooled, index.dim)?;
        if held < end / index.block {
            return Err(Error::Shape(format!(
                "{held} pooled keys for rows through {end}"
            )));
        }
        rows = rows.saturating_add(count);
    }
    let width = index.heads * index.dim;
    if TensorDesc::count_rows(dtype, width, queries.byte_len())? != rows {
        return Err(Error::Shape(format!("queries of other than {rows} rows")));
    }
    let spans: Vec<Span> = sequences.iter().map(|s| s.span).collect();
    let mut out = b.alloc_unset(&TensorDesc::new(DType::U32, [rows, index.picks()]))?;
    batch.atomically(|batch| {
        let ids = best_blocks(b, batch, (dtype, index), queries, sequences)?;
        b.expand_blocks(batch, index, &spans, ids.as_ref(), &mut out)
    })?;
    Ok(out)
}

/// Ranking rows scored and picked together, at most.
const GROUP: usize = 64;

/// The ids of the best `keep = topk / block` blocks of each row that sees more, ascending, in order; none if no row does. Each
/// sequence's rows that rank are scored and picked in groups of at most [`GROUP`], each as wide as its last row sees.
fn best_blocks<B: RectifiedScores + PickBest + CopyRows>(
    b: &B,
    batch: &mut B::Batch,
    (dtype, index): (DType, &PooledIndex),
    queries: &B::Buffer,
    sequences: &[IndexedRows<'_, B>],
) -> Result<Option<B::Buffer>> {
    let keep = index.topk / index.block;
    if keep == 0 {
        return Ok(None);
    }
    // The authors' `f32` division, by a root taken in `f64`.
    #[expect(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        reason = "rounded"
    )]
    let divisor = (index.dim as f64).sqrt() as f32;
    let mut picked = Vec::new();
    let mut at = 0;
    for s in sequences {
        let Span { start, rows } = s.span;
        let end = start + rows;
        // Those from the first place that sees `keep + 1` blocks on.
        let first = ((keep + 1) * index.block - 1).clamp(start, end);
        let from = at + (first - start);
        at += rows;
        for group in (first..end).step_by(GROUP) {
            let places: Vec<usize> = (group..group + (end - group).min(GROUP)).collect();
            let counts: Vec<usize> = places.iter().map(|p| (p + 1) / index.block).collect();
            let widest = counts.last().copied().unwrap_or(0);
            let params = RectifiedParams {
                dtype,
                heads: index.heads,
                dim: index.dim,
                divisor,
                places: widest,
            };
            let asked = CacheRows {
                buffer: queries,
                start: from + (group - first),
                rows: counts.len(),
            };
            let keyed = [ScoredRows {
                rows: counts.len(),
                keys: (s.pooled.iter())
                    .map(|p| CacheRows {
                        buffer: p.buffer,
                        start: p.start,
                        rows: p.rows,
                    })
                    .collect(),
            }];
            let desc = TensorDesc::new(DType::F32, [counts.len(), widest]);
            let mut scores = b.alloc_unset(&desc)?;
            b.rectified_scores(batch, &params, &asked, &keyed, &counts, &mut scores)?;
            let words: Vec<u32> = (counts.iter())
                .map(|&c| u32::try_from(c).map_err(|_| Error::Shape(format!("{c} blocks"))))
                .collect::<Result<_>>()?;
            let held = load::u32s(b, &words)?;
            let mut ids = b.alloc_unset(&TensorDesc::new(DType::U32, [counts.len(), keep]))?;
            let pick = PickParams {
                places: widest,
                keep,
            };
            b.pick_best(batch, &pick, &scores, &held, None, &mut ids)?;
            picked.push((ids, counts.len()));
        }
    }
    // Each group's ids, one after another.
    if picked.len() < 2 {
        return Ok(picked.pop().map(|(ids, _)| ids));
    }
    let ranked = picked.iter().map(|(_, rows)| rows).sum();
    let parts: Vec<_> = (picked.iter())
        .map(|(ids, rows)| CacheRows {
            buffer: ids,
            start: 0,
            rows: *rows,
        })
        .collect();
    let mut ids = b.alloc_unset(&TensorDesc::new(DType::U32, [ranked, keep]))?;
    b.copy_rows(batch, keep * DType::U32.size_bytes(), &parts, &mut ids)?;
    Ok(Some(ids))
}

impl<B, Q> ReadingSlots<B, Q> for Indexed
where
    B: AttendPicked
        + PoolKeys
        + RectifiedScores
        + PickBest
        + ExpandBlocks
        + Rotate
        + RmsNormOnce
        + BiasedLinear<Q>
        + CopyRows,
    Q: QuantFormat,
{
    /// `queries` and `key`.
    fn slots<R: Send + Sync>(
        _: &Self::Weights,
        terms: &mut Self::Terms<R>,
        visit: &mut impl SlotVisit<R>,
    ) -> Result<()> {
        visit.slot(&["queries"], &mut terms.queries)?;
        visit.slot(&["key"], &mut terms.key)
    }
}
