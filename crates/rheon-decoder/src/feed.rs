use std::{fmt, marker::PhantomData};

use rheon_core::{
    Backend, Batch as _, DType, DeviceBuffer as _, QuantFormat, RecordArithmetic, Result,
    TensorDesc, WeightArithmetic,
};
use rheon_layers::{
    base::{
        AddGradient, BiasedLinear, Contribution, CopyRows, Elementwise, Keep, Linear, LinearBack,
        LinearGrad, Product, ProductGrads, SlotVisit, Term, TermBack, TermRows, TermSlot,
        TrainedSlot, Unary, borrow_slot, check_slot, product_with, within,
    },
    ffn::{
        FeedForward, FeedForwardBack, Projection, SwigluParams, SwigluProducts, SwigluWeights,
        swiglu_back_with, swiglu_slots, trained,
    },
};

use crate::Never;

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

    /// Encodes a layer on the rows of `x` into `out`, which it fills, whose products use the weights that `arithmetic` names and add their terms
    /// from `terms`, which keep what their backward reads in `out`'s keep, where it wants it.
    #[expect(clippy::too_many_arguments, reason = "the operands of a layer")]
    fn encode<T: Term<B>>(
        backend: &B,
        batch: &mut B::Batch,
        params: &Self::Params,
        weights: &Self::Weights,
        terms: &Self::Terms<&T::Record>,
        arithmetic: &RecordArithmetic,
        x: &B::Buffer,
        out: (&mut B::Buffer, Option<&mut Keep<B>>),
    ) -> Result<()>;
}

/// No such parts: a model whose layout has no feed, as one of mixers alone. Nothing of it can be made, so no layer runs one.
#[derive(Clone, Copy, Debug)]
pub struct NoFeed;

impl<B: Backend, Q: QuantFormat> Feed<B, Q> for NoFeed {
    type Params = Never;
    type Weights = Never;
    type Terms<R: Send + Sync> = ();

    fn borrow<R: Send + Sync>((): &()) {}

    fn check_terms<T: Term<B>>(_: &B, params: &Never, _: &Never, (): &()) -> Result<()> {
        match *params {}
    }

    fn encode<T: Term<B>>(
        _: &B,
        _: &mut B::Batch,
        params: &Never,
        _: &Never,
        (): &(),
        _: &RecordArithmetic,
        _: &B::Buffer,
        _: (&mut B::Buffer, Option<&mut Keep<B>>),
    ) -> Result<()> {
        match *params {}
    }
}

impl<B: LinearGrad, Q: QuantFormat> FeedBack<B, Q> for NoFeed {
    fn encode_back<T: TermBack<B>>(
        _: &B,
        _: &mut B::Batch,
        params: &Never,
        _: &Never,
        _: FeedTerms<'_, '_, '_, B, Q, Self, T>,
        _: &RecordArithmetic,
        _: [&B::Buffer; 2],
        _: Option<Contribution<'_, B>>,
    ) -> Result<()> {
        match *params {}
    }
}

impl<B: Backend, Q: QuantFormat> FeedSlots<B, Q> for NoFeed {
    fn slots<R: Send + Sync>(
        (params, _): (&Never, &Never),
        (): &mut (),
        _: &mut impl SlotVisit<R>,
    ) -> Result<()> {
        match *params {}
    }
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
        (out, keep): (&mut B::Buffer, Option<&mut Keep<B>>),
    ) -> Result<()> {
        let choices = SwigluWeights::<WeightArithmetic>::from(arithmetic);
        let w = match (weights, keep) {
            (GatedWeights::Plain(weights), Some(keep)) => {
                let out = (out, keep);
                return backend
                    .feed_forward_kept::<T>(batch, params, weights, &choices, terms, x, out);
            }
            (GatedWeights::Plain(weights), None) => {
                return backend
                    .feed_forward_with::<T>(batch, params, weights, &choices, terms, x, out);
            }
            (GatedWeights::Biased(weights), _) => weights,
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

/// The backward of a [`Feed`].
#[diagnostic::on_unimplemented(
    message = "`{Self}` has no backward on `{B}` with weights in format `{Q}`",
    label = "this doesn't implement `FeedBack<{B}, {Q}>`"
)]
pub trait FeedBack<B: LinearGrad, Q: QuantFormat>: Feed<B, Q> {
    /// Encodes a layer's backward from `dy`, `f32`, the gradient of its output (`operands`: the forward's rows `x`, then `dy`): the
    /// gradient of `x`, if `dx` is given, and the gradients in progress `grads` of the terms that train, each beside its term in
    /// `terms`. Its products use the weights that `arithmetic` names. Fails, before anything is encoded, for a gradient whose
    /// term's slot is empty or says another place.
    #[expect(
        clippy::too_many_arguments,
        reason = "the operands of a layer's backward"
    )]
    fn encode_back<T: TermBack<B>>(
        backend: &B,
        batch: &mut B::Batch,
        params: &Self::Params,
        weights: &Self::Weights,
        terms: FeedTerms<'_, '_, '_, B, Q, Self, T>,
        arithmetic: &RecordArithmetic,
        operands: [&B::Buffer; 2],
        dx: Option<Contribution<'_, B>>,
    ) -> Result<()>;
}

/// A feed's terms, the gradients in progress of those that train, and what their forward kept, if anything.
pub type FeedTerms<'a, 'r, 'g, B, Q, F, T> = (
    &'a <F as Feed<B, Q>>::Terms<&'r <T as Term<B>>::Record>,
    &'g mut <F as Feed<B, Q>>::Terms<<T as TermBack<B>>::Grads>,
    Option<&'a Keep<B>>,
);

/// Plain weights through [`FeedForwardBack::feed_forward_back_with`]; biased ones through the same composed steps over their
/// products.
impl<B, Q> FeedBack<B, Q> for Gated
where
    B: FeedForwardBack<Q> + BiasedLinear<Q> + LinearGrad + CopyRows,
    Q: QuantFormat,
{
    fn encode_back<T: TermBack<B>>(
        backend: &B,
        batch: &mut B::Batch,
        params: &SwigluParams,
        weights: &Self::Weights,
        (terms, grads, kept): FeedTerms<'_, '_, '_, B, Q, Self, T>,
        arithmetic: &RecordArithmetic,
        operands: [&B::Buffer; 2],
        dx: Option<Contribution<'_, B>>,
    ) -> Result<()> {
        let arithmetic = SwigluWeights::<WeightArithmetic>::from(arithmetic);
        let weights = match weights {
            GatedWeights::Plain(weights) => {
                let terms = (terms, grads, kept);
                return backend.feed_forward_back_with::<T>(
                    batch,
                    params,
                    weights,
                    &arithmetic,
                    terms,
                    operands,
                    dx,
                );
            }
            GatedWeights::Biased(weights) => weights,
        };
        let slots = trained::<T::Record, T::Grads>(terms, grads)?;
        let products = Biased::<B, Q> {
            weights,
            arithmetic,
            dtype: params.dtype,
            format: PhantomData,
        };
        let slots = (slots, None);
        swiglu_back_with::<B, T, _>(backend, batch, params, &products, slots, operands, dx)
    }
}

/// A layer's biased products, of matrices in format `Q`.
struct Biased<'a, B: Linear<Q>, Q: QuantFormat> {
    weights: &'a SwigluWeights<Product<B::Matrix, B>>,
    arithmetic: SwigluWeights<WeightArithmetic>,
    dtype: DType,
    format: PhantomData<Q>,
}

impl<B, Q, T> SwigluProducts<B, T> for Biased<'_, B, Q>
where
    B: BiasedLinear<Q> + LinearBack<Q> + LinearGrad + AddGradient,
    Q: QuantFormat,
    T: TermBack<B>,
{
    fn again(
        &self,
        backend: &B,
        batch: &mut B::Batch,
        which: Projection,
        slot: TermSlot<&T::Record>,
        x: (&B::Buffer, Option<&B::Buffer>),
        out: &mut B::Buffer,
    ) -> Result<Option<B::Buffer>> {
        let types = (self.dtype, *self.arithmetic.of(which));
        let product = self.weights.of(which);
        product.again_slot::<Q, T>(backend, batch, types, slot, x, out)
    }

    fn back(
        &self,
        backend: &B,
        batch: &mut B::Batch,
        which: Projection,
        slot: TrainedSlot<'_, T::Record, T::Grads>,
        rows: TermRows<'_, B>,
        asked: ProductGrads<'_, B>,
    ) -> Result<()> {
        let types = (self.dtype, *self.arithmetic.of(which));
        let product = self.weights.of(which);
        product.back_slot::<Q, T>(backend, batch, types, slot, rows, asked)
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
        (out, keep): (&mut B::Buffer, Option<&mut Keep<B>>),
    ) -> Result<()> {
        let (t, hidden) = (params.dtype, params.hidden);
        let rows = TensorDesc::count_rows(t, hidden, x.byte_len())?;
        let column = TensorDesc::new(t, [rows, 1]);
        let (mut gate, mut scales) = (backend.alloc_unset(&column)?, backend.alloc_unset(&column)?);
        let mut feed = backend.alloc_unset(&TensorDesc::new(t, [rows, hidden]))?;
        let layer = (&params.feed, &weights.feed, &terms.feed);
        // All of it, its keeping included, or none.
        batch.atomically(|batch| {
            // What the inner feed's terms keep, staged until all of the layer is encoded.
            let mut staged = keep.as_deref().map(Keep::staged);
            if let Some(staged) = staged.as_mut() {
                staged.within("feed", |staged| {
                    let out = (&mut feed, Some(staged));
                    F::encode::<T>(
                        backend, batch, layer.0, layer.1, layer.2, arithmetic, x, out,
                    )
                })?;
            } else {
                let out = (&mut feed, None);
                F::encode::<T>(
                    backend, batch, layer.0, layer.1, layer.2, arithmetic, x, out,
                )?;
            }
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
            backend.scale_rows(batch, t, hidden, &scales, &feed, out)?;
            match (keep, staged) {
                (Some(keep), Some(staged)) => keep.merge(staged),
                _ => Ok(()),
            }
        })
    }
}

/// A [`Feed`] that names its terms' slots, for term files, in one order for a layer ([`SlotVisit`]).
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
