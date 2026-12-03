//! Recurrent layers: delta attention (KDA).
//!
//! `T` is the activation type; `T(…)` rounds to it and everything else is `f32`. A sequence starts with a zero
//! window and state. For each of its rows, in order:
//!
//! - The projections give `q`, `k` and `v`, two low-rank inputs and one `beta` input per head.
//! - A causal depthwise convolution over the window and the row, summed in tap order, then `T(silu)`.
//! - `q` and `k` are divided by their length per head: `k · r` and `(q · r) · D^-1/2`, for `r = (Σ x² + 1e-6)^-1/2`.
//!   [`Profile::Replay`] rounds both to `T`.
//! - `g = exp(bound · sigmoid(A · (T(f_b · f_a) + bias)))`, one value per head and key position; `beta = T(sigmoid)`.
//! - Per head: `state ·= g` along the key axis, `error = (v - state · k) · beta`, `state += error ⊗ k`, and
//!   `y = T(state · q)`.
//! - The output is `T(weight · (y · inverse RMS) · sigmoid(T(g_b · g_a)))`, then the output projection.

#![forbid(unsafe_code)]

use rheon_core::{
    Backend, DType, DeviceBuffer as _, Error, Profile, QuantFormat, Result, TensorDesc,
    WeightArithmetic,
};
use rheon_layers_base::Linear;

/// Sizes and settings of a delta-attention layer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeltaParams {
    /// Activation type, `T`.
    pub dtype: DType,
    /// Width of a row of activations.
    pub hidden: usize,
    /// Heads, `H`.
    pub heads: usize,
    /// Width of a head, `D`.
    pub dim: usize,
    /// Taps of the convolution.
    pub taps: usize,
    /// Lower bound of the decay's exponent, negative.
    pub bound: f32,
    /// Epsilon of the output norm.
    pub norm_eps: f32,
}

impl DeltaParams {
    /// Width of all heads.
    pub const fn width(&self) -> usize {
        self.heads * self.dim
    }

    /// Descriptor of `n` rows of activations.
    pub fn rows(&self, n: usize) -> TensorDesc {
        TensorDesc::new(self.dtype, [n, self.hidden])
    }

    /// Descriptor of a sequence's window: the last `taps - 1` rows of `q | k | v` projections.
    pub fn window(&self) -> TensorDesc {
        TensorDesc::new(self.dtype, [self.taps.saturating_sub(1), 3 * self.width()])
    }

    /// Descriptor of a sequence's state, `[heads, value, key]`.
    pub fn state(&self) -> TensorDesc {
        TensorDesc::new(DType::F32, [self.heads, self.dim, self.dim])
    }
}

/// Weights of a delta-attention layer. Matrices are `M`, the rest `f32` buffers.
#[derive(Debug)]
pub struct DeltaWeights<M, B: Backend> {
    /// `q` projection, `[width, hidden]`.
    pub q: M,
    /// `k` projection, `[width, hidden]`.
    pub k: M,
    /// `v` projection, `[width, hidden]`.
    pub v: M,
    /// Low-rank decay input, `[rank, hidden]`.
    pub f_a: M,
    /// Decay, `[width, rank]`.
    pub f_b: M,
    /// Low-rank output gate input, `[rank, hidden]`.
    pub g_a: M,
    /// Output gate, `[width, rank]`.
    pub g_b: M,
    /// Write strength of each head, `[heads, hidden]`.
    pub b: M,
    /// Output projection, `[hidden, width]`.
    pub o: M,
    /// Convolution, `[taps, 3 · width]`.
    pub conv: B::Buffer,
    /// Decay scale `A` of each head, `[heads]`.
    pub decay: B::Buffer,
    /// Decay offset, `[heads, dim]`.
    pub bias: B::Buffer,
    /// Weight of the output norm, `[dim]`.
    pub norm: B::Buffer,
}

/// Where a delta-attention layer rounds, and which weights each product uses, named as in [`DeltaWeights`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DeltaArithmetic {
    /// Where the layer rounds.
    pub profile: Profile,
    /// `q` projection.
    pub q: WeightArithmetic,
    /// `k` projection.
    pub k: WeightArithmetic,
    /// `v` projection.
    pub v: WeightArithmetic,
    /// Low-rank decay input.
    pub f_a: WeightArithmetic,
    /// Decay.
    pub f_b: WeightArithmetic,
    /// Low-rank output gate input.
    pub g_a: WeightArithmetic,
    /// Output gate.
    pub g_b: WeightArithmetic,
    /// Write strengths.
    pub b: WeightArithmetic,
    /// Output projection.
    pub o: WeightArithmetic,
}

/// One sequence's part of a step: its rows, its committed window and state, and where the step's go.
#[derive(Debug)]
pub struct DeltaState<'a, B: Backend> {
    /// Rows of the step that belong to the sequence.
    pub rows: usize,
    /// Committed window, as [`DeltaParams::window`].
    pub window: &'a B::Buffer,
    /// Committed state, as [`DeltaParams::state`].
    pub state: &'a B::Buffer,
    /// Window after the step.
    pub next_window: &'a mut B::Buffer,
    /// State after the step.
    pub next_state: &'a mut B::Buffer,
}

/// Checks the sizes of a [`DeltaAttention::delta_attention`] call, except its matrices', before anything is encoded. Returns
/// the number of rows.
pub fn check_delta<M, B: Backend>(
    params: &DeltaParams,
    weights: &DeltaWeights<M, B>,
    x: &B::Buffer,
    sequences: &[DeltaState<'_, B>],
    out: &B::Buffer,
) -> Result<usize> {
    let width = params.heads.checked_mul(params.dim).unwrap_or(0);
    if width == 0 || params.taps == 0 {
        return Err(Error::Shape(format!("delta attention of {params:?}")));
    }
    let rows = TensorDesc::count_rows(params.dtype, params.hidden, x.byte_len())?;
    params.rows(rows).check_bytes(out.byte_len())?;
    let held = sequences
        .iter()
        .try_fold(0_usize, |all, s| all.checked_add(s.rows));
    if held != Some(rows) {
        return Err(Error::Shape(format!(
            "sequences don't have {rows} rows in all"
        )));
    }
    for (buffer, shape) in [
        (&weights.conv, &[params.taps, 3, width][..]),
        (&weights.decay, &[params.heads]),
        (&weights.bias, &[width]),
        (&weights.norm, &[params.dim]),
    ] {
        TensorDesc::new(DType::F32, shape).check_bytes(buffer.byte_len())?;
    }
    for s in sequences {
        for buffer in [s.window, &*s.next_window] {
            params.window().check_bytes(buffer.byte_len())?;
        }
        for buffer in [s.state, &*s.next_state] {
            params.state().check_bytes(buffer.byte_len())?;
        }
    }
    Ok(rows)
}

/// Delta attention with weights in format `Q`.
pub trait DeltaAttention<Q: QuantFormat>: Linear<Q> {
    /// Encodes the layer on the rows of `x`: those of `sequences[0]` first, each sequence's in order.
    #[expect(clippy::too_many_arguments, reason = "the operands of a layer")]
    fn delta_attention(
        &self,
        batch: &mut Self::Batch,
        params: &DeltaParams,
        weights: &DeltaWeights<Self::Matrix, Self>,
        arithmetic: &DeltaArithmetic,
        x: &Self::Buffer,
        sequences: &mut [DeltaState<'_, Self>],
        out: &mut Self::Buffer,
    ) -> Result<()>;
}

/// [`DeltaAttention`] whose sequences don't depend on each other, nor on how a sequence's rows are split into steps,
/// as exact mode requires.
pub trait ExactDeltaAttention<Q: QuantFormat>: DeltaAttention<Q> {}
