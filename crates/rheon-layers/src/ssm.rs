//! Recurrent layers: delta attention (KDA), gated delta attention ([`GatedDelta`]), and a short convolution
//! ([`ShortConv`]).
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

mod conv;

pub use conv::{ConvError, ShortConv, ShortConvParams, check_short_conv};

use rheon_core::{
    Backend, DType, DeviceBuffer as _, Error, Profile, QuantFormat, Result, TensorDesc,
    WeightArithmetic,
};

use crate::base::Linear;

/// Delta attention, sequence state and slot extents.
#[derive(Debug, thiserror::Error)]
pub enum DeltaError {
    /// Attention dimensions are invalid.
    #[error("delta attention of {params:?}")]
    Dimensions {
        /// Supplied settings.
        params: DeltaParams,
    },
    /// The state buffer cannot hold the required slots.
    #[error("{len} bytes for {slots:?} of {desc:?}")]
    Slots {
        /// Requested length.
        len: usize,
        /// Number of slots.
        slots: Option<usize>,
        /// Tensor descriptor.
        desc: TensorDesc,
    },
    /// The row descriptor is not a matrix.
    #[error("rows of {rows:?}")]
    Rows {
        /// Input row descriptor.
        rows: TensorDesc,
    },
    /// Sequence spans do not cover the input.
    #[error("sequences have {held:?} rows, expected {count}")]
    Sequences {
        /// Number of entries.
        count: usize,
        /// Rows in the step across all sequences, if the sum fits.
        held: Option<usize>,
    },
    /// Gated delta dimensions are invalid.
    #[error("gated delta attention of {params:?}")]
    Gated {
        /// Supplied settings.
        params: GatedDeltaParams,
    },
}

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
    /// Committed window, as [`DeltaParams::window`], in slot `slot` of the buffer.
    pub window: &'a B::Buffer,
    /// Committed state, as [`DeltaParams::state`], in slot `slot`.
    pub state: &'a B::Buffer,
    /// Which slot of `window` and `state` is committed. A step that wrote [one for every row](Self::every_row) leaves several.
    pub slot: usize,
    /// Window after the step: in slot `r`, the window after row `r`, if `every_row`; else in slot 0, after the last.
    pub next_window: &'a mut B::Buffer,
    /// The same of the state.
    pub next_state: &'a mut B::Buffer,
    /// Whether the step writes the window and state after every row, so that any first part of its rows can be kept.
    pub every_row: bool,
}

impl<B: Backend> DeltaState<'_, B> {
    /// Slots that the step writes.
    pub fn slots(&self) -> usize {
        if self.every_row { self.rows } else { 1 }
    }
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
        return Err(Error::mismatch(DeltaError::Dimensions { params: *params }));
    }
    let rows = check_rows(&params.rows(1), x, sequences, out)?;
    for (buffer, shape) in [
        (&weights.conv, &[params.taps, 3, width][..]),
        (&weights.decay, &[params.heads]),
        (&weights.bias, &[width]),
        (&weights.norm, &[params.dim]),
    ] {
        TensorDesc::new(DType::F32, shape).check_bytes(buffer.byte_len())?;
    }
    check_sequences(&params.window(), &params.state(), sequences)?;
    Ok(rows)
}

/// Checks that each sequence's committed and next windows and states fit `window` and `state`.
fn check_sequences<B: Backend>(
    window: &TensorDesc,
    state: &TensorDesc,
    sequences: &[DeltaState<'_, B>],
) -> Result<()> {
    for s in sequences {
        // A committed slot among others that a step left; and the step's own, exactly. A window of nothing has no bytes.
        let fits = |desc: &TensorDesc, slots: Option<usize>, len: usize, exact: bool| {
            let size = desc.checked_byte_len();
            let bytes = size
                .zip(slots)
                .and_then(|(size, slots)| size.checked_mul(slots));
            let fits = match (size, bytes) {
                (Some(0), _) => len == 0,
                (Some(_), Some(bytes)) if exact => bytes == len,
                (Some(size), Some(bytes)) => bytes <= len && len.is_multiple_of(size),
                _ => false,
            };
            if fits {
                Ok(())
            } else {
                Err(Error::mismatch(DeltaError::Slots {
                    len,
                    slots,
                    desc: desc.clone(),
                }))
            }
        };
        let kept = s.slot.checked_add(1);
        fits(window, kept, s.window.byte_len(), false)?;
        fits(state, kept, s.state.byte_len(), false)?;
        fits(window, Some(s.slots()), s.next_window.byte_len(), true)?;
        fits(state, Some(s.slots()), s.next_state.byte_len(), true)?;
    }
    Ok(())
}

/// Checks that `sequences` hold all the rows of `x`, and that `out` has as many; returns them.
fn check_rows<B: Backend>(
    rows: &TensorDesc,
    x: &B::Buffer,
    sequences: &[DeltaState<'_, B>],
    out: &B::Buffer,
) -> Result<usize> {
    let [_, hidden] = rows.shape[..] else {
        return Err(Error::mismatch(DeltaError::Rows { rows: rows.clone() }));
    };
    let count = TensorDesc::count_rows(rows.dtype, hidden, x.byte_len())?;
    TensorDesc::new(rows.dtype, [count, hidden]).check_bytes(out.byte_len())?;
    let held = sequences
        .iter()
        .try_fold(0_usize, |all, s| all.checked_add(s.rows));
    if held != Some(count) {
        return Err(Error::mismatch(DeltaError::Sequences { count, held }));
    }
    Ok(count)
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

/// Sizes and settings of a gated delta-attention layer. `T` is the activation type; `T(…)` rounds to it, everything else is
/// `f32`. A sequence starts with a zero window and state. For each of its rows, in order:
///
/// - One projection gives `q | k | v`; three more give the gate `z`, the strength `b` and the decay input `a`, `b` and `a` one per value
///   head.
/// - A causal depthwise convolution of `q | k | v` over the window and the row, summed in tap order, then `T(silu(T(sum)))`.
/// - `q` and `k` are divided by their length per key head: `k · r` and `(q · r) · D^-1/2`, for `r = (Σ x² + 1e-6)^-1/2`.
///   [`Profile::Replay`] rounds as MLX does: `T(T(x · r · √D) · s)`, with `s = 1 / D` for `q` and `D^-1/2` for `k`.
/// - Value head `h` reads key head `h / (value heads / key heads)`. Per value head: `g = exp(-exp(A_log) · softplus(a + bias))`,
///   `beta = T(sigmoid(b))`; `state ·= g`, `error = (v - state · k) · beta`, `state += error ⊗ k`, and `y = T(state · q)`.
///   [`Profile::Replay`] also rounds `a + bias` and the softplus.
/// - The output is `T(gate(z) · n)`, the [`OutputGate`] and the product in `f32`, then the output projection. `n = T(weight · T(y · inverse
///   RMS))`, as the authors' code does, or `T(weight · (y · inverse RMS))` in [`Profile::Replay`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GatedDeltaParams {
    /// Activation type, `T`.
    pub dtype: DType,
    /// Width of a row of activations.
    pub hidden: usize,
    /// Heads of `q` and `k`.
    pub key_heads: usize,
    /// Heads of `v`, a whole multiple of the key heads.
    pub value_heads: usize,
    /// Width of a key head, `D`.
    pub key_dim: usize,
    /// Width of a value head.
    pub value_dim: usize,
    /// Taps of the convolution.
    pub taps: usize,
    /// Epsilon of the output norm.
    pub norm_eps: f32,
    /// The activation of the output's gate.
    pub gate: OutputGate,
}

/// The activation of a gated delta layer's output gate.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OutputGate {
    /// `silu`.
    #[default]
    Silu,
    /// `sigmoid`.
    Sigmoid,
}

impl GatedDeltaParams {
    /// Width of all key heads.
    pub const fn keys(&self) -> usize {
        self.key_heads * self.key_dim
    }

    /// Width of all value heads.
    pub const fn values(&self) -> usize {
        self.value_heads * self.value_dim
    }

    /// Channels of `q | k | v`.
    pub const fn channels(&self) -> usize {
        2 * self.keys() + self.values()
    }

    /// Checks that no size is zero, value heads are a whole multiple of key heads, and the channels, window and state have sizes that
    /// don't overflow; returns the descriptors of the window and the state. Until then, the other methods may overflow.
    pub fn checked(&self) -> Result<(TensorDesc, TensorDesc)> {
        let p = self;
        let refused = || Error::mismatch(DeltaError::Gated { params: *p });
        let sizes = [
            p.hidden,
            p.key_heads,
            p.value_heads,
            p.key_dim,
            p.value_dim,
            p.taps,
        ];
        if sizes.contains(&0) || !p.value_heads.is_multiple_of(p.key_heads) {
            return Err(refused());
        }
        let channels = (p.key_heads.checked_mul(p.key_dim))
            .and_then(|keys| keys.checked_mul(2))
            .zip(p.value_heads.checked_mul(p.value_dim))
            .and_then(|(keys, values)| keys.checked_add(values))
            .ok_or_else(refused)?;
        let window = TensorDesc::new(p.dtype, [p.taps - 1, channels]);
        let state = TensorDesc::new(DType::F32, [p.value_heads, p.value_dim, p.key_dim]);
        if window.checked_byte_len().is_none() || state.checked_byte_len().is_none() {
            return Err(refused());
        }
        Ok((window, state))
    }

    /// Descriptor of `n` rows of activations.
    pub fn rows(&self, n: usize) -> TensorDesc {
        TensorDesc::new(self.dtype, [n, self.hidden])
    }

    /// Descriptor of a sequence's window: the last `taps - 1` rows of `q | k | v`, before the convolution.
    pub fn window(&self) -> TensorDesc {
        TensorDesc::new(self.dtype, [self.taps.saturating_sub(1), self.channels()])
    }

    /// Descriptor of a sequence's state, `[value heads, value, key]`.
    pub fn state(&self) -> TensorDesc {
        TensorDesc::new(DType::F32, [self.value_heads, self.value_dim, self.key_dim])
    }
}

/// Weights of a gated delta-attention layer. Matrices are `M`, the rest `f32` buffers.
#[derive(Debug)]
pub struct GatedDeltaWeights<M, B: Backend> {
    /// `q | k | v` projection, `[channels, hidden]`.
    pub qkv: M,
    /// Output gate, `[values, hidden]`.
    pub z: M,
    /// Write strength of each value head, `[value heads, hidden]`.
    pub b: M,
    /// Decay input of each value head, `[value heads, hidden]`.
    pub a: M,
    /// Output projection, `[hidden, values]`.
    pub o: M,
    /// Convolution, `[taps, channels]`.
    pub conv: B::Buffer,
    /// Decay scale `A_log` of each value head, `[value heads]`.
    pub decay: B::Buffer,
    /// Decay offset of each value head, `[value heads]`.
    pub bias: B::Buffer,
    /// Weight of the output norm, `[value dim]`.
    pub norm: B::Buffer,
}

/// Where a gated delta-attention layer rounds, and which weights each product uses, named as in [`GatedDeltaWeights`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GatedDeltaArithmetic {
    /// Where the layer rounds.
    pub profile: Profile,
    /// `q | k | v` projection.
    pub qkv: WeightArithmetic,
    /// Output gate.
    pub z: WeightArithmetic,
    /// Write strengths.
    pub b: WeightArithmetic,
    /// Decay inputs.
    pub a: WeightArithmetic,
    /// Output projection.
    pub o: WeightArithmetic,
}

/// Checks the sizes of a [`GatedDelta::gated_delta`] call, except its matrices', before anything is encoded. Returns the number of
/// rows.
pub fn check_gated_delta<M, B: Backend>(
    params: &GatedDeltaParams,
    weights: &GatedDeltaWeights<M, B>,
    x: &B::Buffer,
    sequences: &[DeltaState<'_, B>],
    out: &B::Buffer,
) -> Result<usize> {
    let p = params;
    let (window, state) = p.checked()?;
    let rows = check_rows(&p.rows(1), x, sequences, out)?;
    for (buffer, shape) in [
        (&weights.conv, &[p.taps, p.channels()][..]),
        (&weights.decay, &[p.value_heads]),
        (&weights.bias, &[p.value_heads]),
        (&weights.norm, &[p.value_dim]),
    ] {
        TensorDesc::new(DType::F32, shape).check_bytes(buffer.byte_len())?;
    }
    check_sequences(&window, &state, sequences)?;
    Ok(rows)
}

/// Gated delta attention with weights in format `Q`.
pub trait GatedDelta<Q: QuantFormat>: Linear<Q> {
    /// Encodes the layer on the rows of `x`: those of `sequences[0]` first, each sequence's in order.
    #[expect(clippy::too_many_arguments, reason = "the operands of a layer")]
    fn gated_delta(
        &self,
        batch: &mut Self::Batch,
        params: &GatedDeltaParams,
        weights: &GatedDeltaWeights<Self::Matrix, Self>,
        arithmetic: &GatedDeltaArithmetic,
        x: &Self::Buffer,
        sequences: &mut [DeltaState<'_, Self>],
        out: &mut Self::Buffer,
    ) -> Result<()>;
}

/// [`GatedDelta`] whose sequences don't depend on each other, nor on how a sequence's rows are split into steps, as exact mode
/// requires.
pub trait ExactGatedDelta<Q: QuantFormat>: GatedDelta<Q> {}

/// A convolution's weights stored channel by channel, `[channels, taps]`, read tap by tap: `[taps, channels]`, as its layers read them.
pub fn tap_major(channels: &[f32], taps: usize) -> Vec<f32> {
    (0..taps)
        .flat_map(|tap| channels.iter().skip(tap).step_by(taps).copied())
        .collect()
}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use super::*;

    const PARAMS: GatedDeltaParams = GatedDeltaParams {
        dtype: DType::BF16,
        hidden: 64,
        key_heads: 2,
        value_heads: 4,
        key_dim: 16,
        value_dim: 16,
        taps: 4,
        gate: OutputGate::Silu,
        norm_eps: 1e-6,
    };

    #[test]
    fn convolutions_are_read_tap_by_tap() {
        // Two channels of three taps.
        let channels = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        assert_eq!(tap_major(&channels, 3), [1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
    }

    #[test]
    fn sizes_that_are_zero_uneven_or_too_large_are_refused() {
        assert_matches!(PARAMS.checked(), Ok(_));
        for p in [
            GatedDeltaParams { taps: 0, ..PARAMS },
            GatedDeltaParams {
                value_heads: 3,
                ..PARAMS
            },
            GatedDeltaParams {
                key_dim: usize::MAX / 2,
                ..PARAMS
            },
            GatedDeltaParams {
                value_heads: usize::MAX / 8,
                key_heads: 1,
                ..PARAMS
            },
            // A window, and a state, too large though the channels fit.
            GatedDeltaParams {
                taps: usize::MAX,
                ..PARAMS
            },
            GatedDeltaParams {
                key_heads: 1,
                value_heads: 1,
                key_dim: 1 << 21,
                value_dim: 1 << 42,
                taps: 1,
                ..PARAMS
            },
        ] {
            assert_matches!(p.checked(), Err(Error::Mismatch(_)), "{p:?}");
        }
    }
}
