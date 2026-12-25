use std::fmt;

use rheon_core::{
    Backend, CacheRows, DType, DeviceBuffer as _, Error, QuantFormat, RecordArithmetic, Result,
    TensorDesc,
    ir::{Effect, Passing, StateUse},
};
use rheon_layers::{
    base::{
        Binary, CopyRows, Elementwise, Linear, NormParams, RmsNorm, RmsNormOnce, SlotVisit, Term,
        TermSlot, borrow_slot, check_slot, product_with,
    },
    residual::{Plain, ResidualKind, Streams},
};

use crate::{Layout, Uses, Work};

/// Draft layers, joined streams and projection weights.
#[derive(Debug, thiserror::Error)]
pub enum JoinError {
    /// Only the first draft part may read the past.
    #[error(
        "a layer that guesses, from part {first}, that reads the past other than in its first part over pairs"
    )]
    Past {
        /// First draft part.
        first: u16,
    },
    /// This decoder cannot run a draft layer.
    #[error("a layer that guesses")]
    Unavailable,
    /// The join does not fit both streams.
    #[error("a join of {params:?} of streams of {trunk:?}, into {own:?}")]
    Streams {
        /// Supplied settings.
        params: StreamJoinParams,
        /// Trunk streams.
        trunk: TensorDesc,
        /// Draft streams.
        own: TensorDesc,
    },
    /// The joined stream size overflows.
    #[error("{count} rows of {params:?}")]
    Rows {
        /// Number of entries.
        count: usize,
        /// Supplied settings.
        params: StreamJoinParams,
    },
    /// The concatenation cannot produce the requested stream.
    #[error("a join of {params:?} of rows of {trunk:?}, into {own:?}")]
    Concat {
        /// Supplied settings.
        params: ConcatJoinParams,
        /// Trunk streams.
        trunk: TensorDesc,
        /// Draft streams.
        own: TensorDesc,
    },
    /// The join projection has the wrong shape.
    #[error("a join's matrix of {own:?}, not {shape:?}")]
    Projection {
        /// Local settings.
        own: [usize; 2],
        /// Requested shape.
        shape: [usize; 2],
    },
}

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

impl DraftLayout {
    /// Fails unless it reads the past only in its first part, which writes one state of pairs and passes no values, as `pairs` says of
    /// a state, and its other parts are feeds or experts. `first` is its first part's number.
    pub fn check(&self, first: u16, pairs: impl Fn(u16) -> bool) -> Result<()> {
        let writes_pairs = |uses: &Uses| {
            uses.passing() == Passing::NONE
                && matches!(&uses.states[..], [used] if pairs(used.state) && used.effect == Effect::Writes)
        };
        let rest_follow = |rest: &[Work<Uses, (), StateUse>]| {
            (rest.iter()).all(|work| matches!(work, Work::Feed(()) | Work::Experts(..)))
        };
        match &self.parts[..] {
            [Work::TokenMixer(uses), rest @ ..] if writes_pairs(uses) && rest_follow(rest) => {
                Ok(())
            }
            _ => Err(Error::request(JoinError::Past { first })),
        }
    }
}

/// What a layer that guesses is fed of each row of the trunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fed {
    /// Its streams.
    Streams,
    /// Its streams merged, as the head reads them.
    Merged,
}

/// What a layer that guesses is fed, and how its parts join its streams, as its join has them: apart from any backend, as a join may run
/// on another than those parts do.
pub trait JoinKind: 'static {
    /// How the layer that guesses' parts join its streams, over a trunk whose parts join theirs as `Trunk` does.
    type Shortcut<Trunk: ResidualKind>: ResidualKind;
    /// What it's fed of each row of the trunk.
    const FED: Fed;
}

/// How a layer that guesses joins what it's fed of a row of the trunk and the embedding of the token after it into its own streams,
/// with weights in format `Q`.
#[diagnostic::on_unimplemented(
    message = "`{Self}` can't join a guess on `{B}` with weights in format `{Q}`",
    label = "this doesn't implement `DraftJoin<{B}, {Q}>`"
)]
pub trait DraftJoin<B: Backend, Q: QuantFormat>: JoinKind {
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

    /// Whether a join fits a trunk of streams `trunk` and the layer that guesses' own, `own`, its matrices as `backend` holds them.
    /// Asked when a model is made.
    fn check(
        backend: &B,
        params: &Self::Params,
        weights: &Self::Weights,
        trunk: &impl Streams,
        own: &impl Streams,
    ) -> Result<()>;

    /// Encodes the rows of `from`, each `width` bytes wide, one after another into `out`, which they fill: the copies that the layer
    /// that guesses' input and its last kept pairs need.
    fn copy_rows(
        backend: &B,
        batch: &mut B::Batch,
        width: usize,
        from: &[CacheRows<'_, B>],
        out: &mut B::Buffer,
    ) -> Result<()>;

    /// Encodes the join, of weights and terms `join`, of each row of `rows`, what it's fed of the trunk's, and of `embedded`, the
    /// embedding of the token after it, into `out`, which it fills, the layer that guesses' streams of as many rows. Its products use the weights that
    /// `arithmetic` names, a choice for each in their record's order.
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

impl JoinKind for NoDraft {
    type Shortcut<Trunk: ResidualKind> = Trunk;
    const FED: Fed = Fed::Streams;
}

impl<B: Backend, Q: QuantFormat> DraftJoin<B, Q> for NoDraft {
    type Params = ();
    type Weights = ();
    type Terms<R: Send + Sync> = ();

    fn borrow<R: Send + Sync>((): &()) {}

    fn check_terms<T: Term<B>>(_: &B, (): &(), (): &(), (): &()) -> Result<()> {
        Ok(())
    }

    fn check(_: &B, (): &(), (): &(), _: &impl Streams, _: &impl Streams) -> Result<()> {
        Err(Error::capability(JoinError::Unavailable))
    }

    fn copy_rows(
        _: &B,
        _: &mut B::Batch,
        _: usize,
        _: &[CacheRows<'_, B>],
        _: &mut B::Buffer,
    ) -> Result<()> {
        Err(Error::capability(JoinError::Unavailable))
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
        Err(Error::capability(JoinError::Unavailable))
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

impl JoinKind for StreamJoin {
    type Shortcut<Trunk: ResidualKind> = Trunk;
    const FED: Fed = Fed::Streams;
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

    /// Its own streams are the trunk's.
    fn check(
        backend: &B,
        params: &Self::Params,
        weights: &Self::Weights,
        trunk: &impl Streams,
        own: &impl Streams,
    ) -> Result<()> {
        if !(fits(params, trunk) && fits(params, own)) {
            return Err(Error::mismatch(JoinError::Streams {
                params: *params,
                trunk: trunk.streams(1),
                own: own.streams(1),
            }));
        }
        let square = [params.hidden; 2];
        check_matrix(backend, &weights.embed, square)?;
        check_matrix(backend, &weights.stream, square)?;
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
        let wide = count.checked_mul(params.streams).ok_or_else(|| {
            Error::mismatch(JoinError::Rows {
                count,
                params: *params,
            })
        })?;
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

/// The embedding and the row, each normed, side by side, times one matrix: `T(W · [norm_e(e), norm_h(h)])`, as GLM-5's layer that
/// guesses joins them, fed each row of the trunk merged, its own parts [`Plain`]. Norms round as [`RmsNorm`] does. Its one product is
/// at the join's address.
#[derive(Clone, Copy, Debug)]
pub struct ConcatJoin;

/// Sizes of a [`ConcatJoin`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConcatJoinParams {
    /// Activation type, `T`.
    pub dtype: DType,
    /// Width of a row, and of an embedding.
    pub hidden: usize,
    /// Added to the mean square of the norms.
    pub eps: f32,
}

/// Weights of a [`ConcatJoin`].
#[derive(Debug)]
pub struct ConcatJoinWeights<M, B: Backend> {
    /// The embedding's norm, `f32`, `[hidden]`.
    pub embed_norm: B::Buffer,
    /// The row's norm, `f32`, `[hidden]`.
    pub row_norm: B::Buffer,
    /// `W`, `[hidden, 2 · hidden]`.
    pub join: M,
}

impl JoinKind for ConcatJoin {
    type Shortcut<Trunk: ResidualKind> = Plain;
    const FED: Fed = Fed::Merged;
}

impl<B, Q> DraftJoin<B, Q> for ConcatJoin
where
    B: Linear<Q> + RmsNorm + CopyRows,
    Q: QuantFormat,
{
    type Params = ConcatJoinParams;
    type Weights = ConcatJoinWeights<B::Matrix, B>;
    type Terms<R: Send + Sync> = TermSlot<R>;

    fn borrow<R: Send + Sync>(terms: &Self::Terms<R>) -> Self::Terms<&R> {
        borrow_slot(terms)
    }

    fn check_terms<T: Term<B>>(
        backend: &B,
        _: &Self::Params,
        weights: &Self::Weights,
        terms: &Self::Terms<T::Record>,
    ) -> Result<()> {
        check_slot::<B, Q, T>(backend, &weights.join, terms)
    }

    /// The trunk's rows, merged, and its own are as wide as the embedding.
    fn check(
        backend: &B,
        params: &Self::Params,
        weights: &Self::Weights,
        trunk: &impl Streams,
        own: &impl Streams,
    ) -> Result<()> {
        let rows = (params.dtype, params.hidden);
        if !(of_rows(rows, trunk) && of_rows(rows, own) && own.count() == 1) {
            return Err(Error::mismatch(JoinError::Concat {
                params: *params,
                trunk: trunk.streams(1),
                own: own.streams(1),
            }));
        }
        let norm = TensorDesc::new(DType::F32, [params.hidden]);
        norm.check_bytes(weights.embed_norm.byte_len())?;
        norm.check_bytes(weights.row_norm.byte_len())?;
        check_matrix(backend, &weights.join, [params.hidden, 2 * params.hidden])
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
        (weights, term): (&Self::Weights, &Self::Terms<&T::Record>),
        arithmetic: &RecordArithmetic,
        rows: &B::Buffer,
        embedded: &B::Buffer,
        out: &mut B::Buffer,
    ) -> Result<()> {
        let (b, t, hidden) = (backend, params.dtype, params.hidden);
        let count = TensorDesc::count_rows(t, hidden, embedded.byte_len())?;
        let desc = |n, width| TensorDesc::new(t, [n, width]);
        desc(count, hidden).check_bytes(rows.byte_len())?;
        desc(count, hidden).check_bytes(out.byte_len())?;
        let norm = NormParams {
            dtype: t,
            width: hidden,
            eps: params.eps,
        };
        let mut normed = [
            b.alloc_unset(&desc(count, hidden))?,
            b.alloc_unset(&desc(count, hidden))?,
        ];
        let [embeddings, own] = &mut normed;
        b.rms_norm(batch, &norm, &weights.embed_norm, embedded, embeddings)?;
        b.rms_norm(batch, &norm, &weights.row_norm, rows, own)?;
        // Each row's embedding, then the row.
        let beside: Vec<_> = (0..count)
            .flat_map(|row| {
                normed.each_ref().map(|buffer| CacheRows {
                    buffer,
                    start: row,
                    rows: 1,
                })
            })
            .collect();
        let mut sides = b.alloc_unset(&desc(count, 2 * hidden))?;
        b.copy_rows(batch, hidden * t.size_bytes(), &beside, &mut sides)?;
        let exact = (t, arithmetic.at(0));
        product_with::<B, Q, T>(b, batch, exact, &weights.join, *term, &sides, out)
    }
}

/// Whether a [`StreamJoin`] of `params` fits `streams`.
fn fits(params: &StreamJoinParams, streams: &impl Streams) -> bool {
    of_rows((params.dtype, params.hidden), streams) && params.streams == streams.count()
}

/// Fails unless `matrix`, as `backend` holds it, is of `shape`.
fn check_matrix<B: Linear<Q>, Q: QuantFormat>(
    backend: &B,
    matrix: &B::Matrix,
    shape: [usize; 2],
) -> Result<()> {
    let own = backend.shape(matrix);
    if own != shape {
        return Err(Error::mismatch(JoinError::Projection { own, shape }));
    }
    Ok(())
}

/// Whether `streams` are of rows of `dtype` and `hidden`.
fn of_rows((dtype, hidden): (DType, usize), streams: &impl Streams) -> bool {
    dtype == streams.dtype() && hidden == streams.hidden()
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

impl<B, Q> JoinSlots<B, Q> for ConcatJoin
where
    B: Linear<Q> + RmsNorm + CopyRows,
    Q: QuantFormat,
{
    /// Its one product, at the join's own address.
    fn slots<R: Send + Sync>(
        _: &Self::Weights,
        terms: &mut Self::Terms<R>,
        visit: &mut impl SlotVisit<R>,
    ) -> Result<()> {
        visit.slot(&[], terms)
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
