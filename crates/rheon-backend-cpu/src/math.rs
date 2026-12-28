//! Scalar math shared by the kernels, in `f32`.

pub use rheon_core::arithmetic::{dot, dots, dots_into};
pub use rheon_layers::ffn::scalar::{maximum, minimum, sigmoid, silu};
use rheon_layers::{
    base::Unary,
    ffn::{SwigluRounding, scalar},
};

use crate::element::Element;

/// Applies one step of the delta rule to a recurrent head's `state`, which has a row for each value of `v`, and returns
/// `state · q`. The update is `state += (v − state · k) · beta · kᵀ`. Products add their terms in order, starting from `+0.0`.
pub fn delta_step(state: &mut [f32], [q, k, v]: [&[f32]; 3], beta: f32) -> Vec<f32> {
    // `dots` starts from `-0.0`. Adding `+0.0` gives the same result as starting from `+0.0`.
    let products = |state: &[f32], by: &[f32]| {
        let sums = dots(state.chunks_exact(by.len()), by);
        sums.into_iter().map(|sum| 0.0 + sum)
    };

    let stored = products(state, k);
    for ((row, v), stored) in state.chunks_exact_mut(k.len()).zip(v).zip(stored) {
        let error = (v - stored) * beta;
        for (s, k) in row.iter_mut().zip(k) {
            *s += k * error;
        }
    }

    products(state, q).collect()
}

/// `ln(1 + e^v)`, as `v` itself once that is all `f32` can hold.
pub fn softplus(v: f32) -> f32 {
    if v > 20.0 { v } else { v.exp().ln_1p() }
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

/// [`scalar::swiglu`] in `T`.
pub fn swiglu(
    t: Element,
    gate: f32,
    up: f32,
    clamp: Option<f32>,
    rounding: SwigluRounding,
    weight: f32,
) -> f32 {
    scalar::swiglu(|v| t.round(v), gate, up, clamp, rounding, weight)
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
