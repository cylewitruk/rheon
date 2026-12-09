//! Scalar math shared by the kernels, in `f32`.
#![allow(dead_code, reason = "each set of features uses a part of it")]

#[cfg(feature = "base")]
use rheon_layers_base::Unary;

#[cfg(feature = "ffn")]
use rheon_layers_ffn::SwigluRounding;

use crate::element::Element;

pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

pub fn sigmoid(v: f32) -> f32 {
    1.0 / (1.0 + (-v).exp())
}

/// `ln(1 + e^v)`, as `v` itself once that is all `f32` can hold.
pub fn softplus(v: f32) -> f32 {
    if v > 20.0 { v } else { v.exp().ln_1p() }
}

pub fn silu(v: f32) -> f32 {
    v * sigmoid(v)
}

/// `1 / sqrt(mean(x²) + eps)`.
pub fn inverse_rms(x: &[f32], eps: f32) -> f32 {
    #[expect(clippy::cast_precision_loss, reason = "row widths are far below 2^24")]
    let mean = dot(x, x) / x.len() as f32;
    (mean + eps).sqrt().recip()
}

/// `T(weight · T(x · inverse RMS))`.
pub fn rms_norm(t: Element, x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let inverse = inverse_rms(x, eps);
    x.iter()
        .zip(weight)
        .map(|(x, w)| t.round(w * t.round(x * inverse)))
        .collect()
}

/// `T(x · inverse RMS · weight)`, rounded once.
pub fn rms_norm_once(t: Element, x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let inverse = inverse_rms(x, eps);
    x.iter()
        .zip(weight)
        .map(|(x, w)| t.round(x * inverse * w))
        .collect()
}

/// [`rheon_layers_base::softmax`] of a copy.
#[cfg(feature = "base")]
pub fn softmax(x: &[f32]) -> Vec<f32> {
    let mut x = x.to_vec();
    rheon_layers_base::softmax(&mut x);
    x
}

/// The lower of two values, or NaN if either is.
pub fn minimum(x: f32, y: f32) -> f32 {
    if x.is_nan() || x < y { x } else { y }
}

/// The higher of two values, or NaN if either is.
pub fn maximum(x: f32, y: f32) -> f32 {
    if x.is_nan() || x > y { x } else { y }
}

/// SwiGLU's activation with the inputs clamped to a limit in `T`, rounded as `rounding` says, times a pick's `weight` in `f32` before
/// its last rounding.
#[cfg(feature = "ffn")]
pub fn swiglu(
    t: Element,
    gate: f32,
    up: f32,
    clamp: Option<f32>,
    rounding: SwigluRounding,
    weight: f32,
) -> f32 {
    let (gate, up) = match clamp.map(|limit| t.round(limit)) {
        Some(limit) => (minimum(gate, limit), minimum(maximum(up, -limit), limit)),
        None => (gate, up),
    };
    match rounding {
        SwigluRounding::Twice => t.round(weight * (t.round(silu(gate)) * up)),
        SwigluRounding::Once => t.round(weight * (silu(gate) * up)),
    }
}

/// `op` of `v`, not rounded. Its limits are rounded to `t`.
#[cfg(feature = "base")]
pub fn unary(t: Element, op: Unary, v: f32) -> f32 {
    match op {
        Unary::Copy => v,
        Unary::Silu => silu(v),
        Unary::Sigmoid => sigmoid(v),
        Unary::Relu => maximum(v, 0.0),
        Unary::Tanh => v.tanh(),
        Unary::Square => v * v,
        Unary::Scale(by) => v * by,
        Unary::Offset(by) => v + by,
        Unary::Clamp { low, high } => {
            let v = low.map_or(v, |low| maximum(v, t.round(low)));
            high.map_or(v, |high| minimum(v, t.round(high)))
        }
    }
}
