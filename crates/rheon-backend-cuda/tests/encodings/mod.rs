//! Encodings of rows rounded in blocks: the model's and others the constructor allows.

#![allow(dead_code, reason = "each test uses some of these")]

use rheon_core::{BlockEncoding, Minifloat, ScaleRule};

pub fn encoding(
    element: Minifloat,
    block: usize,
    scale: Minifloat,
    floor: f32,
    rule: ScaleRule,
) -> BlockEncoding {
    BlockEncoding::new(element, block, scale, floor, rule).unwrap()
}

/// The model's encodings: products' inputs and window rows, index keys, compressed entries.
pub fn model_encodings() -> [BlockEncoding; 3] {
    [
        encoding(
            Minifloat::E4M3,
            32,
            Minifloat::E8M0,
            1e-4,
            ScaleRule::PowerUp,
        ),
        encoding(
            Minifloat::E2M1,
            32,
            Minifloat::E8M0,
            6.0 * 2_f32.powi(-126),
            ScaleRule::PowerUp,
        ),
        encoding(
            Minifloat::E2M1,
            16,
            Minifloat::E4M3,
            6.0 * 2_f32.powi(-9),
            ScaleRule::Nearest,
        ),
    ]
}

/// Others the constructor allows: E4M3 scales by either rule, so that a scale past 448 is clamped; blocks of 8 and of 48.
pub fn other_encodings() -> [BlockEncoding; 3] {
    [
        encoding(
            Minifloat::E2M1,
            16,
            Minifloat::E4M3,
            1e-4,
            ScaleRule::PowerUp,
        ),
        encoding(
            Minifloat::E4M3,
            48,
            Minifloat::E4M3,
            1e-3,
            ScaleRule::Nearest,
        ),
        encoding(
            Minifloat::E2M1,
            8,
            Minifloat::E8M0,
            1e-6,
            ScaleRule::PowerUp,
        ),
    ]
}

/// The largest `bf16`.
pub const BF16_MAX: f32 = 3.389_531_4e38;
