//! SwiGLU's activation in `f32`, value by value, as every backend computes it: the CPU's arithmetic, and the table a GPU looks SiLU
//! up in.

use super::SwigluRounding;

/// `1 / (1 + e^-v)`.
pub fn sigmoid(v: f32) -> f32 {
    1.0 / (1.0 + (-v).exp())
}

/// `v · sigmoid(v)`.
pub fn silu(v: f32) -> f32 {
    v * sigmoid(v)
}

/// The lower of two values, or NaN if either is.
pub fn minimum(x: f32, y: f32) -> f32 {
    if x.is_nan() || x < y { x } else { y }
}

/// The higher of two values, or NaN if either is.
pub fn maximum(x: f32, y: f32) -> f32 {
    if x.is_nan() || x > y { x } else { y }
}

/// SwiGLU's activation of `gate` and `up`, clamped to a limit `clamp`, as `round` rounds to the activations' type, rounded as
/// `rounding` says, times a pick's `weight` in `f32` before its last rounding.
pub fn swiglu(
    round: impl Fn(f32) -> f32,
    gate: f32,
    up: f32,
    clamp: Option<f32>,
    rounding: SwigluRounding,
    weight: f32,
) -> f32 {
    round(weight * before_weight(&round, gate, up, clamp, rounding))
}

/// The value multiplied by a pick's weight, before the final rounding.
pub fn before_weight(
    round: impl Fn(f32) -> f32,
    gate: f32,
    up: f32,
    clamp: Option<f32>,
    rounding: SwigluRounding,
) -> f32 {
    let (gate, up) = match clamp.map(&round) {
        Some(limit) => (minimum(gate, limit), minimum(maximum(up, -limit), limit)),
        None => (gate, up),
    };
    match rounding {
        SwigluRounding::Twice => round(silu(gate)) * up,
        SwigluRounding::Once => silu(gate) * up,
    }
}
