//! Each layer's attention of the made-up DeepSeek-V4.1 (`fixtures/generate.py`) from its own inputs, over the authors' steps, its
//! states and the values passed between layers kept as the decoder keeps them: against the authors' outputs.

mod common;

use std::fs;

use rheon_testing::values;

use common::{RATIOS, T, fixtures, layers, steps_apart};
use rheon_arch_deepseek4::Config;
use rheon_backend_cpu::Backend;
use rheon_core::TensorSource as _;
use rheon_layers::attn::Weighting;

fn config() -> Config {
    serde_json::from_str(&fs::read_to_string(fixtures().path("model.json")).unwrap()).unwrap()
}

/// Each layer's heads' values before the grouped output, and its outputs, on the CPU.
fn outputs(run: &str, weighting: Weighting) -> Vec<(Vec<f32>, Vec<f32>)> {
    layers::outputs(&Backend::new(), &config(), run, weighting)
}

/// The authors' read: weights in blocks of 64 picks, rounded to `bf16`.
const BLOCKS: Weighting = Weighting::Blocks {
    slots: 64,
    rounded: rheon_core::DType::BF16,
};

/// How many values of `got` aren't `want`'s, of fixture `run`'s outputs of `layer`.
fn differ(run: &str, layer: usize, got: &[f32]) -> usize {
    let want = values::floats(
        T,
        fixtures()
            .file(run)
            .require(&format!("layers.{layer}.output"))
            .unwrap()
            .bytes(),
    );
    assert_eq!(got.len(), want.len());
    got.iter()
        .zip(&want)
        .filter(|(g, w)| g.to_bits() != w.to_bits())
        .count()
}

#[test]
fn each_layers_attention_is_the_authors_heads_within_a_step_and_output_to_the_bit() {
    let r = fixtures().file("model_run");
    for (layer, (heads, out)) in outputs("model_run", BLOCKS).iter().enumerate() {
        // The heads' values before the grouped output rounds them, which could hide an error: each within a step of `bf16`.
        let want = values::floats(
            T,
            r.require(&format!("layers.{layer}.heads")).unwrap().bytes(),
        );
        assert_eq!(heads.len(), want.len());
        let far = (heads.iter().zip(&want))
            .filter(|&(g, w)| !g.is_finite() || !w.is_finite() || steps_apart(*g, *w) > 1)
            .count();
        assert_eq!(far, 0, "layer {layer}'s heads");
        assert_eq!(
            differ("model_run", layer, out),
            0,
            "layer {layer} (ratio {})",
            RATIOS[layer]
        );
    }
}

#[test]
fn read_wide_each_layers_attention_is_the_authors_whose_kernel_keeps_its_weights_in_f32() {
    // The one rounding between the two reads: wide, rheon's read is the reference's whose kernel keeps its weights in `f32`, to the
    // bit; in blocks, it isn't.
    let (wide, blocked) = (
        outputs("model_run_f32", Weighting::Wide),
        outputs("model_run_f32", BLOCKS),
    );
    let mut apart = 0;
    for (layer, ((_, wide), (_, blocked))) in wide.iter().zip(&blocked).enumerate() {
        assert_eq!(
            differ("model_run_f32", layer, wide),
            0,
            "layer {layer}"
        );
        apart += differ("model_run_f32", layer, blocked);
    }
    assert!(apart > 0);
}
