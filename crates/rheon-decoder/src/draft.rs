use std::fmt;

use rheon_core::{
    Backend, CacheRows, DType, DeviceBuffer as _, Error, QuantFormat, RecordArithmetic, Result,
    TensorDesc,
};
use rheon_layers::{
    base::{
        Binary, CopyRows, Elementwise, Linear, NormParams, RmsNormOnce, SlotVisit, Term, TermSlot,
        borrow_slot, check_slot, product_with,
    },
    residual::Streams,
};

use crate::Layout;

/// The layer that guesses, as a model's settings ask for it: its parts, after the trunk's, and the state of the trunk's row that waits
/// for the token after it.
///
/// Its first part reads the past over pairs of a row and the token after it, its state [`Pairs`](rheon_states::Pairing::Pairs); the
/// rest don't read the past. In a check or a decode, each sequence's last kept pair goes on past the first part, to the head.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DraftLayout {
    /// Its parts, in order.
    pub parts: Layout,
    /// The state of the row that waits. It comes after every other state.
    pub waiting: u16,
}

/// How a layer that guesses joins the trunk's streams of a row and the embedding of the token after it into its own streams, with
/// weights in format `Q`.
#[diagnostic::on_unimplemented(
    message = "`{Self}` can't join a guess on `{B}` with weights in format `{Q}`",
    label = "this doesn't implement `DraftJoin<{B}, {Q}>`"
)]
pub trait DraftJoin<B: Backend, Q: QuantFormat>: 'static {
    /// Sizes and settings.
    type Params: Clone + fmt::Debug + PartialEq + Send + Sync;
    /// What a model keeps.
    type Weights: Send + Sync;
    /// Each of its products' term, if it has one, of records `R`; none by default.
    type Terms<R: Send + Sync>: Default + Send + Sync;

    /// `terms`, their records borrowed.
    fn borrow<R: Send + Sync>(terms: &Self::Terms<R>) -> Self::Terms<&R>;

    /// Fails unless each of `terms` fits its product in a join of `params` and `weights`.
    fn check_terms<T: Term<B>>(
        backend: &B,
        params: &Self::Params,
        weights: &Self::Weights,
        terms: &Self::Terms<T::Record>,
    ) -> Result<()>;

    /// Whether a join fits streams `streams`. Asked when a model is made.
    fn check(params: &Self::Params, weights: &Self::Weights, streams: &impl Streams) -> Result<()>;

    /// Encodes the rows of `from`, each `width` bytes wide, one after another into `out`, which they fill: the copies that the layer
    /// that guesses' input and its last kept pairs need.
    fn copy_rows(
        backend: &B,
        batch: &mut B::Batch,
        width: usize,
        from: &[CacheRows<'_, B>],
        out: &mut B::Buffer,
    ) -> Result<()>;

    /// Encodes the join, of weights and terms `join`, of each row of `rows`, the trunk's streams, and of `embedded`, the embedding of
    /// the token after it, into `out`, streams of the same size. Its products use the weights that `arithmetic` names, a choice for
    /// each in their record's order.
    #[expect(clippy::too_many_arguments, reason = "the operands of a join")]
    fn encode<T: Term<B>>(
        backend: &B,
        batch: &mut B::Batch,
        params: &Self::Params,
        join: (&Self::Weights, &Self::Terms<&T::Record>),
        arithmetic: &RecordArithmetic,
        rows: &B::Buffer,
        embedded: &B::Buffer,
        out: &mut B::Buffer,
    ) -> Result<()>;
}

/// No layer that guesses.
#[derive(Clone, Copy, Debug)]
pub struct NoDraft;

impl<B: Backend, Q: QuantFormat> DraftJoin<B, Q> for NoDraft {
    type Params = ();
    type Weights = ();
    type Terms<R: Send + Sync> = ();

    fn borrow<R: Send + Sync>((): &()) {}

    fn check_terms<T: Term<B>>(_: &B, (): &(), (): &(), (): &()) -> Result<()> {
        Ok(())
    }

    fn check((): &(), (): &(), _: &impl Streams) -> Result<()> {
        Err(Error::Unsupported("a layer that guesses"))
    }

    fn copy_rows(
        _: &B,
        _: &mut B::Batch,
        _: usize,
        _: &[CacheRows<'_, B>],
        _: &mut B::Buffer,
    ) -> Result<()> {
        Err(Error::Unsupported("a layer that guesses"))
    }

    fn encode<T: Term<B>>(
        _: &B,
        _: &mut B::Batch,
        (): &(),
        _: (&(), &()),
        _: &RecordArithmetic,
        _: &B::Buffer,
        _: &B::Buffer,
        _: &mut B::Buffer,
    ) -> Result<()> {
        Err(Error::Unsupported("a layer that guesses"))
    }
}

/// Each stream `s` of a row normed on its own, and the embedding normed: `T(T(h · h_sᵀ) + T(e · enorm(x)ᵀ))`, as Qwen4's layer that
/// guesses joins them. Norms round once ([`RmsNormOnce`]). Its products, in their record's order: the embedding's, then the streams'.
#[derive(Clone, Copy, Debug)]
pub struct StreamJoin;

/// Sizes of a [`StreamJoin`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StreamJoinParams {
    /// Activation type, `T`.
    pub dtype: DType,
    /// Width of a stream, and of an embedding.
    pub hidden: usize,
    /// Streams of a row.
    pub streams: usize,
    /// Added to the mean square of the norms.
    pub eps: f32,
}

/// Something for each of [`StreamJoin`]'s products, such as its term.
#[derive(Clone, Copy, Debug, Default)]
pub struct StreamJoinTerms<S> {
    /// Of the embedding.
    pub embed: S,
    /// Of the streams.
    pub stream: S,
}

/// Weights of a [`StreamJoin`].
#[derive(Debug)]
pub struct StreamJoinWeights<M, B: Backend> {
    /// The embedding's norm, `f32`, `[hidden]`.
    pub embed_norm: B::Buffer,
    /// The streams' norms, `f32`, `[streams, hidden]`: a row for each stream.
    pub stream_norm: B::Buffer,
    /// Of the embedding, `[hidden, hidden]`.
    pub embed: M,
    /// Of each stream, `[hidden, hidden]`.
    pub stream: M,
}

impl<B, Q> DraftJoin<B, Q> for StreamJoin
where
    B: Linear<Q> + RmsNormOnce + CopyRows + Elementwise,
    Q: QuantFormat,
{
    type Params = StreamJoinParams;
    type Weights = StreamJoinWeights<B::Matrix, B>;
    type Terms<R: Send + Sync> = StreamJoinTerms<TermSlot<R>>;

    fn borrow<R: Send + Sync>(terms: &Self::Terms<R>) -> Self::Terms<&R> {
        StreamJoinTerms {
            embed: borrow_slot(&terms.embed),
            stream: borrow_slot(&terms.stream),
        }
    }

    fn check_terms<T: Term<B>>(
        backend: &B,
        _: &Self::Params,
        weights: &Self::Weights,
        terms: &Self::Terms<T::Record>,
    ) -> Result<()> {
        check_slot::<B, Q, T>(backend, &weights.embed, &terms.embed)?;
        check_slot::<B, Q, T>(backend, &weights.stream, &terms.stream)
    }

    fn check(params: &Self::Params, weights: &Self::Weights, streams: &impl Streams) -> Result<()> {
        let fits = params.dtype == streams.dtype()
            && params.hidden == streams.hidden()
            && params.streams == streams.count();
        if !fits {
            return Err(Error::InvalidConfig(format!(
                "a join of {params:?} of streams of {} × {} {:?}",
                streams.count(),
                streams.hidden(),
                streams.dtype()
            )));
        }
        TensorDesc::new(DType::F32, [params.hidden]).check_bytes(weights.embed_norm.byte_len())?;
        let norms = TensorDesc::new(DType::F32, [params.streams, params.hidden]);
        norms.check_bytes(weights.stream_norm.byte_len())
    }

    fn copy_rows(
        backend: &B,
        batch: &mut B::Batch,
        width: usize,
        from: &[CacheRows<'_, B>],
        out: &mut B::Buffer,
    ) -> Result<()> {
        backend.copy_rows(batch, width, from, out)
    }

    fn encode<T: Term<B>>(
        backend: &B,
        batch: &mut B::Batch,
        params: &Self::Params,
        (weights, terms): (&Self::Weights, &Self::Terms<&T::Record>),
        arithmetic: &RecordArithmetic,
        rows: &B::Buffer,
        embedded: &B::Buffer,
        out: &mut B::Buffer,
    ) -> Result<()> {
        let (b, t, hidden) = (backend, params.dtype, params.hidden);
        let count = TensorDesc::count_rows(t, hidden, embedded.byte_len())?;
        let wide = count
            .checked_mul(params.streams)
            .ok_or_else(|| Error::Shape(format!("{count} rows of {params:?}")))?;
        let desc = |n| TensorDesc::new(t, [n, hidden]);
        desc(wide).check_bytes(rows.byte_len())?;
        desc(wide).check_bytes(out.byte_len())?;
        let norm = NormParams {
            dtype: t,
            width: hidden,
            eps: params.eps,
        };
        let mut normed = b.alloc_unset(&desc(count))?;
        b.rms_norm_once(
            batch,
            &norm,
            Some(&weights.embed_norm),
            embedded,
            &mut normed,
        )?;
        let mut joined = b.alloc_unset(&desc(count))?;
        let embed = &weights.embed;
        let exact = (t, arithmetic.at(0));
        product_with::<B, Q, T>(b, batch, exact, embed, terms.embed, &normed, &mut joined)?;
        let mut normed = b.alloc_unset(&desc(wide))?;
        b.rms_norm_once(batch, &norm, Some(&weights.stream_norm), rows, &mut normed)?;
        let mut turned = b.alloc_unset(&desc(wide))?;
        let stream = &weights.stream;
        let exact = (t, arithmetic.at(1));
        product_with::<B, Q, T>(b, batch, exact, stream, terms.stream, &normed, &mut turned)?;
        // The embedding beside each stream.
        let beside: Vec<_> = (0..wide)
            .map(|at| CacheRows {
                buffer: &joined,
                start: at / params.streams,
                rows: 1,
            })
            .collect();
        let mut spread = b.alloc_unset(&desc(wide))?;
        b.copy_rows(batch, hidden * t.size_bytes(), &beside, &mut spread)?;
        b.binary(batch, t, Binary::Add, &turned, &spread, out)
    }
}

/// A [`DraftJoin`] that names its terms' slots, for term files.
pub trait JoinSlots<B: Backend, Q: QuantFormat>: DraftJoin<B, Q> {
    /// Visits each of `terms`' slots that a join of `weights` has, by name.
    fn slots<R: Send + Sync>(
        weights: &Self::Weights,
        terms: &mut Self::Terms<R>,
        visit: &mut impl SlotVisit<R>,
    ) -> Result<()>;
}

impl<B: Backend, Q: QuantFormat> JoinSlots<B, Q> for NoDraft {
    fn slots<R: Send + Sync>((): &(), (): &mut (), _: &mut impl SlotVisit<R>) -> Result<()> {
        Ok(())
    }
}

impl<B, Q> JoinSlots<B, Q> for StreamJoin
where
    B: Linear<Q> + RmsNormOnce + CopyRows + Elementwise,
    Q: QuantFormat,
{
    /// `embed` and `stream`.
    fn slots<R: Send + Sync>(
        _: &Self::Weights,
        terms: &mut Self::Terms<R>,
        visit: &mut impl SlotVisit<R>,
    ) -> Result<()> {
        visit.slot(&["embed"], &mut terms.embed)?;
        visit.slot(&["stream"], &mut terms.stream)
    }
}
