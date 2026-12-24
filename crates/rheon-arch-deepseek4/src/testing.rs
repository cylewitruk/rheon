//! A made-up DeepSeek-V4.1 and the authors' code run on it: its fixtures, sizes and format, its layers and the whole model on any
//! backend, and how their outputs are compared with the authors'.

#![allow(
    clippy::missing_panics_doc,
    reason = "a helper panics where its test would"
)]

use std::iter;

use half::bf16;
use rheon_core::{BlockEncoding, DType, Minifloat, ScaleRule, TensorSource as _};
use rheon_decoder::{Layout, Uses, Work};
use rheon_quant_fp::{BlockFloat, INPUT_FLOOR};
use rheon_testing::{fixtures::Fixtures, values};
use rheon_weights_safetensors::Safetensors;

pub mod compare;
pub mod layers;
pub mod whole;

/// Width of a row of the streams' sum.
pub const HIDDEN: usize = 64;
/// Width of the key-value head.
pub const HEAD: usize = 64;
/// Width of an index key.
pub const KEY: usize = 32;
/// The turning channels of a head.
pub const ROPE: usize = 16;
/// Rows of the window.
pub const WINDOW: usize = 4;
/// Activation type.
pub const T: DType = DType::BF16;
/// The compression ratio of each layer.
pub const RATIOS: [usize; 10] = [0, 0, 2, 2, 2, 2, 1, 1, 1, 1];

/// The model's fixtures: its settings, tokenizer, weights and the authors' runs.
pub fn fixtures() -> Fixtures {
    rheon_testing::fixtures!()
}

/// The checkpoint's format: FP8 with blocks of 32, inputs rounded.
pub fn format() -> BlockFloat {
    let inputs = BlockEncoding::new(
        Minifloat::E4M3,
        32,
        Minifloat::E8M0,
        INPUT_FLOOR,
        ScaleRule::PowerUp,
    )
    .unwrap();
    BlockFloat {
        block: [32, 32],
        inputs: Some(inputs),
        experts: None,
    }
}

/// The values of integer tensor `name`, `i32`.
pub fn ints(f: &Safetensors<Vec<u8>>, name: &str) -> Vec<i32> {
    (f.require_any(name)
        .unwrap()
        .bytes()
        .as_chunks::<4>()
        .0
        .iter())
    .map(|&b| i32::from_le_bytes(b))
    .collect()
}

/// The fixture's inputs of `layer`'s attention, each row's.
pub fn inputs(layer: usize) -> Vec<f32> {
    let run = fixtures().file("model_run");
    let input = run.require(&format!("layers.{layer}.input")).unwrap();
    values::floats(T, input.bytes())
}

/// The steps the authors ran, by where each ends: the prompt, then a token at a time.
pub fn authors_cuts() -> Vec<usize> {
    let r = fixtures().file("model_run");
    let prompt = usize::try_from(ints(&r, "prompt")[0]).unwrap();
    let tokens = ints(&r, "tokens").len();
    iter::once(prompt).chain(prompt + 1..=tokens).collect()
}

/// What each layer's attention of `layout` uses, in order.
pub fn attention_uses(layout: &Layout) -> impl Iterator<Item = &Uses> {
    layout.iter().filter_map(|work| match work {
        Work::TokenMixer(uses) => Some(uses),
        _ => None,
    })
}

/// How many `bf16` values lie between `a` and `b`, both `bf16`, counting from one to the next.
pub fn steps_apart(a: f32, b: f32) -> u32 {
    // The bits of each, ordered as the values are.
    let ordered = |v: f32| {
        let bits = i32::from(bf16::from_f32(v).to_bits().cast_signed());
        if bits < 0 {
            i32::from(i16::MIN) - bits
        } else {
            bits
        }
    };
    ordered(a).abs_diff(ordered(b))
}
