use std::{fmt, marker::PhantomData};

use rheon_core::{
    Backend, DType, DeviceBuffer as _, QuantFormat, RecordArithmetic, Result, TensorDesc,
    WeightArithmetic,
};
use rheon_layers_base::{
    BiasedLinear, Elementwise, Linear, Product, SlotVisit, Term, TermSlot, Unary, borrow_slot,
    check_slot, product_with, within,
};
use rheon_layers_ffn::{FeedForward, SwigluParams, SwigluWeights, swiglu_slots};

/// What a layer does beside reading the past, with weights in format `Q`. Rows don't depend on each other.
#[diagnostic::on_unimplemented(
    message = "`{Self}` can't run on `{B}` with weights in format `{Q}`",
    label = "this doesn't implement `Feed<{B}, {Q}>`"
)]
pub trait Feed<B: Backend, Q: QuantFormat>: 'static {
    /// Sizes and settings.
    type Params: Clone + fmt::Debug + PartialEq + Send + Sync;
    /// What a layer keeps.
    type Weights: Send + Sync;
    /// Each of its products' term, if it has one, of records `R`; none by default.
    type Terms<R: Send + Sync>: Default + Send + Sync;

    /// `terms`, their records borrowed.
    fn borrow<R: Send + Sync>(terms: &Self::Terms<R>) -> Self::Terms<&R>;

    /// Fails unless each of `terms` fits its product in a layer of `params` and `weights`.
    fn check_terms<T: Term<B>>(
        backend: &B,
        params: &Self::Params,
        weights: &Self::Weights,
        terms: &Self::Terms<T::Record>,
    ) -> Result<()>;

    /// Encodes a layer on the rows of `x`, whose products use the weights that `arithmetic` names and add their terms from `terms`.
    #[expect(clippy::too_many_arguments, reason = "the operands of a layer")]
    fn encode<T: Term<B>>(
        backend: &B,
        batch: &mut B::Batch,
        params: &Self::Params,
        weights: &Self::Weights,
        terms: &Self::Terms<&T::Record>,
        arithmetic: &RecordArithmetic,
        x: &B::Buffer,
        out: &mut B::Buffer,
    ) -> Result<()>;
}

/// A SwiGLU, whose products may have biases.
#[derive(Clone, Copy, Debug)]
pub struct Gated;

/// Weights of a [`Gated`] layer.
#[derive(Debug)]
pub enum GatedWeights<M, B: Backend> {
    /// Without biases, in one operation.
    Plain(SwigluWeights<M>),
    /// With biases.
    Biased(SwigluWeights<Product<M, B>>),
}

impl<B, Q> Feed<B, Q> for Gated
where
    B: FeedForward<Q> + BiasedLinear<Q>,
    Q: QuantFormat,
{
    type Params = SwigluParams;
    type Weights = GatedWeights<B::Matrix, B>;
    type Terms<R: Send + Sync> = SwigluWeights<TermSlot<R>>;

    fn borrow<R: Send + Sync>(terms: &Self::Terms<R>) -> Self::Terms<&R> {
        SwigluWeights {
            gate: borrow_slot(&terms.gate),
            up: borrow_slot(&terms.up),
            down: borrow_slot(&terms.down),
        }
    }

    fn check_terms<T: Term<B>>(
        backend: &B,
        _: &SwigluParams,
        weights: &Self::Weights,
        terms: &Self::Terms<T::Record>,
    ) -> Result<()> {
        let check = |matrix, slot| check_slot::<B, Q, T>(backend, matrix, slot);
        let [gate, up, down] = match weights {
            GatedWeights::Plain(w) => [&w.gate, &w.up, &w.down],
            GatedWeights::Biased(w) => [&w.gate.matrix, &w.up.matrix, &w.down.matrix],
        };
        check(gate, &terms.gate)?;
        check(up, &terms.up)?;
        check(down, &terms.down)
    }

    fn encode<T: Term<B>>(
        backend: &B,
        batch: &mut B::Batch,
        params: &SwigluParams,
        weights: &Self::Weights,
        terms: &Self::Terms<&T::Record>,
        arithmetic: &RecordArithmetic,
        x: &B::Buffer,
        out: &mut B::Buffer,
    ) -> Result<()> {
        let choices = SwigluWeights::<WeightArithmetic>::from(arithmetic);
        let w = match weights {
            GatedWeights::Plain(weights) => {
                return backend
                    .feed_forward_with::<T>(batch, params, weights, &choices, terms, x, out);
            }
            GatedWeights::Biased(weights) => weights,
        };
        let rows = TensorDesc::count_rows(params.dtype, params.hidden, x.byte_len())?;
        let inner = params.inner(rows);
        let (mut gate, mut up) = (backend.alloc(&inner)?, backend.alloc(&inner)?);
        let t = params.dtype;
        w.gate
            .encode_slot::<Q, T>(backend, batch, (t, choices.gate), terms.gate, x, &mut gate)?;
        w.up.encode_slot::<Q, T>(backend, batch, (t, choices.up), terms.up, x, &mut up)?;
        let mut act = backend.alloc(&inner)?;
        backend.swiglu(batch, params, &gate, &up, &mut act)?;
        w.down
            .encode_slot::<Q, T>(backend, batch, (t, choices.down), terms.down, &act, out)
    }
}

/// A feed `F` whose output is scaled per row by `T(sigmoid(T(gate · x)))`, as a shared expert is in Qwen's blocks of experts.
#[derive(Clone, Copy, Debug)]
pub struct Scaled<F>(PhantomData<fn() -> F>);

/// Settings of a [`Scaled`] feed.
#[derive(Clone, Debug, PartialEq)]
pub struct ScaledParams<P> {
    /// Of the feed.
    pub feed: P,
    /// Activation type, `T`.
    pub dtype: DType,
    /// Width of a row of activations.
    pub hidden: usize,
}

/// Weights of a [`Scaled`] feed, or something for each of them, such as its terms.
#[derive(Debug, Default)]
pub struct ScaledWeights<W, M> {
    /// Of the feed.
    pub feed: W,
    /// The gate, `[1, hidden]`. Its product uses the weights as stored.
    pub gate: M,
}

impl<B, Q, F> Feed<B, Q> for Scaled<F>
where
    B: Linear<Q> + Elementwise,
    Q: QuantFormat,
    F: Feed<B, Q>,
{
    type Params = ScaledParams<F::Params>;
    type Weights = ScaledWeights<F::Weights, B::Matrix>;
    type Terms<R: Send + Sync> = ScaledWeights<F::Terms<R>, TermSlot<R>>;

    fn borrow<R: Send + Sync>(terms: &Self::Terms<R>) -> Self::Terms<&R> {
        ScaledWeights {
            feed: F::borrow(&terms.feed),
            gate: borrow_slot(&terms.gate),
        }
    }

    fn check_terms<T: Term<B>>(
        backend: &B,
        params: &Self::Params,
        weights: &Self::Weights,
        terms: &Self::Terms<T::Record>,
    ) -> Result<()> {
        F::check_terms::<T>(backend, &params.feed, &weights.feed, &terms.feed)?;
        check_slot::<B, Q, T>(backend, &weights.gate, &terms.gate)
    }

    fn encode<T: Term<B>>(
        backend: &B,
        batch: &mut B::Batch,
        params: &Self::Params,
        weights: &Self::Weights,
        terms: &Self::Terms<&T::Record>,
        arithmetic: &RecordArithmetic,
        x: &B::Buffer,
        out: &mut B::Buffer,
    ) -> Result<()> {
        let (t, hidden) = (params.dtype, params.hidden);
        let rows = TensorDesc::count_rows(t, hidden, x.byte_len())?;
        let column = TensorDesc::new(t, [rows, 1]);
        let (mut gate, mut scales) = (backend.alloc_unset(&column)?, backend.alloc_unset(&column)?);
        let mut feed = backend.alloc_unset(&TensorDesc::new(t, [rows, hidden]))?;
        F::encode::<T>(
            backend,
            batch,
            &params.feed,
            &weights.feed,
            &terms.feed,
            arithmetic,
            x,
            &mut feed,
        )?;
        let stored = (t, WeightArithmetic::Stored);
        product_with::<B, Q, T>(
            backend,
            batch,
            stored,
            &weights.gate,
            terms.gate,
            x,
            &mut gate,
        )?;
        backend.unary(batch, t, Unary::Sigmoid, &gate, &mut scales)?;
        backend.scale_rows(batch, t, hidden, &scales, &feed, out)
    }
}

/// A [`Feed`] that names its terms' slots, for term files.
pub trait FeedSlots<B: Backend, Q: QuantFormat>: Feed<B, Q> {
    /// Visits each of `terms`' slots that a layer of `params` and `weights` has, by name.
    fn slots<R: Send + Sync>(
        layer: (&Self::Params, &Self::Weights),
        terms: &mut Self::Terms<R>,
        visit: &mut impl SlotVisit<R>,
    ) -> Result<()>;
}

impl<B, Q> FeedSlots<B, Q> for Gated
where
    B: FeedForward<Q> + BiasedLinear<Q>,
    Q: QuantFormat,
{
    /// `gate`, `up` and `down`.
    fn slots<R: Send + Sync>(
        _: (&SwigluParams, &Self::Weights),
        terms: &mut Self::Terms<R>,
        visit: &mut impl SlotVisit<R>,
    ) -> Result<()> {
        swiglu_slots(terms, visit)
    }
}

impl<B, Q, F> FeedSlots<B, Q> for Scaled<F>
where
    B: Linear<Q> + Elementwise,
    Q: QuantFormat,
    F: FeedSlots<B, Q>,
{
    /// The feed's under `feed`, and `gate`.
    fn slots<R: Send + Sync>(
        (params, weights): (&Self::Params, &Self::Weights),
        terms: &mut Self::Terms<R>,
        visit: &mut impl SlotVisit<R>,
    ) -> Result<()> {
        let feed = (&params.feed, &weights.feed);
        F::slots(feed, &mut terms.feed, &mut within("feed", visit))?;
        visit.slot(&["gate"], &mut terms.gate)
    }
}
