//! Attention that reads the rows an index picks.

use std::{marker::PhantomData, num::NonZeroUsize, ops::Range, sync::Arc};

use rheon_core::{
    Backend, CacheRows, DType, Error, QuantFormat, Result, TensorDesc, WeightArithmetic, ir::Effect,
};
use rheon_layers::{
    attn::{
        AttendParams, AttendPicked, BlockOrder, Channels, Combining, ExpandBlocks, Pairs, PickBest,
        PickedSource, PoolKeys, PooledIndex, RectifiedScores, Rotate, RotateParams, Span,
    },
    base::{
        BiasedLinear, CopyRows, NormParams, Product, RmsNormOnce, SlotVisit, Term, TermSlot,
        borrow_slot,
    },
};
use rheon_states::{Access, Both, Held, Place, Pooled, PooledParams, RowTensor, State, starts};

use crate::{
    Keys, KeysCx, Reading, ReadingSlots,
    picks::{IndexedRows, pick_places},
};

/// Index layout and pooled state requirements.
#[derive(Debug, thiserror::Error)]
pub enum IndexedError {
    /// The index cannot select any rows.
    #[error("an index of {index:?} whose rows read nothing")]
    NoPicks {
        /// Requested index.
        index: PooledIndex,
    },
    /// The index block is empty.
    #[error("an index of {index:?}")]
    ZeroBlock {
        /// Requested index.
        index: PooledIndex,
    },
    /// The index must write its own state.
    #[error("an index that doesn't write its state")]
    Effect,
    /// The pooled state differs from the settings.
    #[error("an index of {own:?} and a state of {pooled:?}")]
    State {
        /// Local settings.
        own: PooledParams,
        /// Pooled state settings.
        pooled: PooledParams,
    },
    /// The step has no writable index.
    #[error("an index that doesn't write its state")]
    MissingState,
}

/// Each row reads the best blocks of the rows it sees, by an index of their mean keys, and its unfinished block. The index has query
/// heads and a key of its own, normed and turned as the attention's are, by as many channels; a block's key is the mean of its rows'
/// keys, normed, and turned at its first place. A call none of whose rows sees more complete blocks than it keeps reads, for each row,
/// the places it would pick, as ranges, and makes no index queries. Qwen4's.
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
            return Err(Error::request(IndexedError::NoPicks { index: *index }));
        }
        let block = NonZeroUsize::new(index.block)
            .ok_or_else(|| Error::request(IndexedError::ZeroBlock { index: *index }))?;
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
            return Err(Error::request(IndexedError::Effect));
        }
        let own = Self::state(attend.dtype, params)?;
        if *pooled != own {
            return Err(Error::request(IndexedError::State {
                own,
                pooled: pooled.clone(),
            }));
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
            return Err(Error::contract(IndexedError::MissingState));
        }
        let (queries, carried) = make(batch, &mut keyed)?;
        let index = Index::<B, Q> {
            cx,
            params,
            weights,
            format: PhantomData,
        };
        let i = &params.index;

        // The raw and pooled keys are kept whether or not any row ranks, for the steps after.
        let raw = index.product::<T>(batch, (&weights.key, terms.key), x, 1)?;
        let blocks = index.pool(batch, &pooled, &raw)?;
        index.keep(batch, &mut pooled, &raw, blocks.as_ref())?;

        let keyed = K::keyed(&keyed)?;
        let queries = CacheRows {
            buffer: &queries,
            start: 0,
            rows: cx.rows,
        };
        // A call of rows that each see no more blocks than they keep reads the places their picks would list, from the first: nothing
        // is asked of the index.
        let ranks = pooled.iter().any(|held| {
            let Place { start, rows } = held.at;
            rows > 0 && i.ranks(start + rows - 1, BlockOrder::ByPlace)
        });
        if !ranks {
            let ranges: Vec<Range<usize>> = (pooled.iter())
                .flat_map(|held| held.at.start..held.at.start + held.at.rows)
                .map(|place| i.unranked(place))
                .collect();
            let sources = [PickedSource::ranges(&keyed, &ranges, i.picks())];
            cx.backend
                .attend_picked(batch, cx.params, combining, &queries, &sources, out)?;
            return Ok(carried);
        }

        let asked = index.product::<T>(batch, (&weights.queries, terms.queries), x, i.heads)?;
        let asked = index.turned(
            batch,
            &asked,
            &weights.q_norm,
            (cx.rows, i.heads),
            (cx.spans, 1),
        )?;
        let picks = index.pick(batch, &asked, &pooled)?;
        let sources = [PickedSource::ascending(&keyed, (&picks, i.picks()))];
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
                    pooled: vec![held.pooled()?],
                })
            })
            .collect::<Result<Vec<_>>>()?;
        pick_places(b, batch, t, i, asked, &sequences)
    }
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
