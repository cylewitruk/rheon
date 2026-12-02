//! Scalar math shared by the kernels, in `f32`.
#![allow(dead_code, reason = "each set of features uses a part of it")]

use crate::element::Element;

pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

pub fn sigmoid(v: f32) -> f32 {
    1.0 / (1.0 + (-v).exp())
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

/// Softmax, scaled by its largest value.
pub fn softmax(x: &[f32]) -> Vec<f32> {
    let top = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let e: Vec<f32> = x.iter().map(|v| (v - top).exp()).collect();
    let total: f32 = e.iter().sum();
    e.iter().map(|v| v / total).collect()
}

/// SwiGLU's activation, `T(T(silu(gate)) × up)`, with the inputs clamped to a limit in `T`.
pub fn swiglu(t: Element, gate: f32, up: f32, clamp: Option<f32>) -> f32 {
    let (gate, up) = match clamp.map(|limit| t.round(limit)) {
        Some(limit) => (gate.min(limit), up.min(limit).max(-limit)),
        None => (gate, up),
    };
    t.round(t.round(silu(gate)) * up)
}
