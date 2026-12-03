use std::fmt;

use rheon_core::{
    Backend, DeviceBuffer as _, QuantFormat, RecordArithmetic, Result, TensorDesc, WeightArithmetic,
};
use rheon_layers_base::{BiasedLinear, Product};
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
