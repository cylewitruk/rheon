use std::{fmt, marker::PhantomData};

use rheon_core::{
    Backend, DType, DeviceBuffer as _, QuantFormat, RecordArithmetic, Result, TensorDesc,
    WeightArithmetic,
};
use rheon_layers_base::{BiasedLinear, Elementwise, Linear, Product, Unary};
use rheon_layers_ffn::{FeedForward, SwigluParams, SwigluWeights};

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

    /// Encodes a layer on the rows of `x`, whose products use the weights that `arithmetic` names.
    fn encode(
        backend: &B,
        batch: &mut B::Batch,
        params: &Self::Params,
        weights: &Self::Weights,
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

    fn encode(
        backend: &B,
        batch: &mut B::Batch,
        params: &SwigluParams,
        weights: &Self::Weights,
        arithmetic: &RecordArithmetic,
        x: &B::Buffer,
        out: &mut B::Buffer,
    ) -> Result<()> {
        let choices = SwigluWeights::<WeightArithmetic>::from(arithmetic);
        let w = match weights {
            GatedWeights::Plain(weights) => {
                return backend.feed_forward(batch, params, weights, &choices, x, out);
            }
            GatedWeights::Biased(weights) => weights,
        };
        let rows = TensorDesc::count_rows(params.dtype, params.hidden, x.byte_len())?;
        let inner = params.inner(rows);
        let (mut gate, mut up) = (backend.alloc(&inner)?, backend.alloc(&inner)?);
        w.gate
            .encode::<Q>(backend, batch, params.dtype, choices.gate, x, &mut gate)?;
        w.up.encode::<Q>(backend, batch, params.dtype, choices.up, x, &mut up)?;
        let mut act = backend.alloc(&inner)?;
        backend.swiglu(batch, params, &gate, &up, &mut act)?;
        w.down
            .encode::<Q>(backend, batch, params.dtype, choices.down, &act, out)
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

/// Weights of a [`Scaled`] feed.
#[derive(Debug)]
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

    fn encode(
        backend: &B,
        batch: &mut B::Batch,
        params: &Self::Params,
        weights: &Self::Weights,
        arithmetic: &RecordArithmetic,
        x: &B::Buffer,
        out: &mut B::Buffer,
    ) -> Result<()> {
        let (t, hidden) = (params.dtype, params.hidden);
        let rows = TensorDesc::count_rows(t, hidden, x.byte_len())?;
        let column = TensorDesc::new(t, [rows, 1]);
        let (mut gate, mut scales) = (backend.alloc_unset(&column)?, backend.alloc_unset(&column)?);
        let mut feed = backend.alloc_unset(&TensorDesc::new(t, [rows, hidden]))?;
        F::encode(
            backend,
            batch,
            &params.feed,
            &weights.feed,
            arithmetic,
            x,
            &mut feed,
        )?;
        let stored = WeightArithmetic::Stored;
        backend.matmul(batch, t, stored, &weights.gate, x, &mut gate)?;
        backend.unary(batch, t, Unary::Sigmoid, &gate, &mut scales)?;
        backend.scale_rows(batch, t, hidden, &scales, &feed, out)
    }
}
