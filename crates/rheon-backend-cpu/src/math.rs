//! Scalar math shared by the kernels, in `f32`.

use rheon_layers::{base::Unary, ffn::SwigluRounding};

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

/// `T(weight · (x − mean) · inverse deviation + bias)`, rounded once; without a bias nothing is added. The mean and variance are
/// sums in order.
pub fn layer_norm(
    t: Element,
    x: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    eps: f32,
) -> Vec<f32> {
    #[expect(clippy::cast_precision_loss, reason = "row widths are far below 2^24")]
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let variance = x.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / n;
    let inverse = (variance + eps).sqrt().recip();

    let weighted = x
        .iter()
        .zip(weight)
        .map(|(x, w)| w * ((x - mean) * inverse));
    match bias {
        Some(bias) => weighted.zip(bias).map(|(v, b)| t.round(v + b)).collect(),
        None => weighted.map(|v| t.round(v)).collect(),
    }
}

/// [`rheon_layers::base::softmax`] of a copy.
pub fn softmax(x: &[f32]) -> Vec<f32> {
    let mut x = x.to_vec();
    rheon_layers::base::softmax(&mut x);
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
