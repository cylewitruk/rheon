//! The made-up DeepSeek-V4.1 on CUDA, under `Native`, its only profile: each layer, and the whole, near the CPU's, with the CPU's
//! choices; and the same bytes whatever its steps' cuts, checks and sequences beside.

use std::collections::BTreeMap;

use rheon_core::{DType, Profile::Native};
use rheon_layers::attn::Weighting;
use rheon_testing::values::{floats, near_largest as near};

use common::{HEAD, WINDOW, layers, whole};

#[path = "../../rheon-arch-deepseek4/tests/common/mod.rs"]
mod common;

type Cpu = rheon_backend_cpu::Backend;
/// The device's backend, made only by [`device`].
type Device = rheon_backend_cuda::Backend;

fn device() -> Device {
    Device::new().unwrap()
}

/// Each layer from the same inputs: its writes, its heads' values before the grouped output, and its output, near the CPU's; and
/// the candidates and picks it passes on the CPU's.
#[test]
#[ignore = "needs a CUDA device"]
fn each_layers_attention_from_the_same_inputs_is_near_the_cpus() {
    let c = whole::profiled(Native);
    let run = "model_run.safetensors";
    // The authors' steps, and a row a step: the window keeps a sequence's last `WINDOW - 1` rows, so with a row a step each is
    // compared right after it is written.
    let rows = whole::tokens().0.len();
    let one_by_one: Vec<usize> = (1..=rows).collect();
    let b = device();
    for cuts in [common::authors_cuts(), one_by_one] {
        let name = format!("{} steps", cuts.len());
        let got = layers::run_layers(&b, &c, (run, &cuts), Weighting::Wide);
        let want = layers::run_layers(&Cpu::new(), &c, (run, &cuts), Weighting::Wide);
        if cuts.len() == rows {
            let (window, row) = (&want.kept[&0], HEAD * c.dtype.size_bytes());
            assert_eq!(window.len(), rows);
            for (at, kept) in window.iter().enumerate() {
                let held = (at + 1).min(WINDOW - 1) * row;
                assert_eq!(kept.len(), held, "the window after {at} steps");
            }
        }
        compare(&name, c.dtype, &got, &want);
    }
}

/// What the layers made on the device, `got`, against the CPU's, `want`, their kept rows of `dtype`.
fn compare(name: &str, dtype: DType, got: &layers::Ran, want: &layers::Ran) {
    assert!(!want.passed.is_empty() && !want.kept.is_empty());
    assert_eq!(got.passed, want.passed, "{name}: passed values");
    // Window rows and index keys are turned by the device's `sin` and `cos`, entries pooled by its `exp`.
    near_states(
        &format!("{name}: kept"),
        dtype,
        &got.kept,
        &want.kept,
        1.0 / 64.0,
    );
    // A pooled state's raw rows are `f32` products of the same inputs, summed in the CPU's order from its zero: its bytes.
    assert!(!want.raw.is_empty());
    assert_eq!(got.raw, want.raw, "{name}: raw");
    for (layer, ((heads, out), (want_heads, want_out))) in
        got.outputs.iter().zip(&want.outputs).enumerate()
    {
        let name = |part: &str| format!("{name}, layer {layer}'s {part}");
        near(&name("heads"), heads, want_heads, 1.0 / 64.0);
        near(&name("output"), out, want_out, 1.0 / 64.0);
    }
}

/// Each state's rows of `dtype`, a tensor's of a step at a time, within `part` of the CPU's largest.
fn near_states(
    name: &str,
    dtype: DType,
    got: &BTreeMap<u16, Vec<Vec<u8>>>,
    want: &BTreeMap<u16, Vec<Vec<u8>>>,
    part: f32,
) {
    let states = |rows: &BTreeMap<u16, Vec<Vec<u8>>>| rows.keys().copied().collect::<Vec<_>>();
    assert_eq!(states(got), states(want), "{name}: states");
    for ((state, got), want) in got.iter().zip(want.values()) {
        assert_eq!(got.len(), want.len(), "{name}: state {state}'s tensors");
        for (tensor, (got, want)) in got.iter().zip(want).enumerate() {
            let [got, want] = [got, want].map(|bytes| floats(dtype, bytes));
            near(
                &format!("{name}: state {state}'s {tensor}"),
                &got,
                &want,
                part,
            );
        }
    }
}

/// The whole model over the fixture's tokens: every route's experts, their weights near, and every value passed between layers the
/// CPU's, and every row's logits finite and within a sixteenth of the CPU row's largest, the best token the same where the CPU's
/// leads the next by more than twice that.
#[test]
#[ignore = "needs a CUDA device"]
fn the_whole_model_chooses_as_the_cpu_and_its_logits_are_near() {
    let c = whole::profiled(Native);
    let (got, got_seen) = whole::logits_seen(&device(), &c);
    let (want, want_seen) = whole::logits_seen(&Cpu::new(), &c);
    assert_eq!(got_seen.len(), want_seen.len());
    for (step, (got, want)) in got_seen.iter().zip(&want_seen).enumerate() {
        // The fixture's ten routes and five values passed between layers.
        assert_eq!(want.planned, [10, 5], "step {step}");
        got.chose_as(want, 1e-3, &format!("step {step}"));
    }
    assert_eq!(got.len(), want.len());
    for (row, (got, want)) in got.chunks(c.vocab).zip(want.chunks(c.vocab)).enumerate() {
        let finite = got.iter().chain(want).all(|v| v.is_finite());
        assert!(finite, "row {row}");
        let largest = want.iter().fold(0_f32, |m, v| m.max(v.abs()));
        let bound = largest / 16.0;
        let worst = (got.iter().zip(want))
            .map(|(g, w)| (g - w).abs())
            .fold(0_f32, f32::max);
        assert!(worst <= bound, "row {row}: {worst} past {bound}");
        let mut sorted = want.to_vec();
        sorted.sort_by(|a, b| b.total_cmp(a));
        if sorted[0] - sorted[1] > 2.0 * bound {
            let best = |row: &[f32]| rheon_core::best_token(row.iter().copied());
            assert_eq!(best(got), best(want), "row {row}");
        }
    }
}

#[test]
#[ignore = "needs a CUDA device"]
fn a_prompt_in_pieces_then_decoding_is_the_whole() {
    whole::a_prompt_in_pieces_then_decoding_is_the_whole(&device(), Native);
}

#[test]
#[ignore = "needs a CUDA device"]
fn a_check_kept_in_none_part_or_whole_goes_on_as_a_replay_of_what_it_kept() {
    whole::a_check_kept_in_none_part_or_whole_goes_on_as_a_replay_of_what_it_kept(
        &device(),
        Native,
    );
}

#[test]
#[ignore = "needs a CUDA device"]
fn a_check_kept_in_part_keeps_the_n_grams_history_of_a_replay() {
    whole::a_check_kept_in_part_keeps_the_n_grams_history_of_a_replay(&device(), Native);
}

#[test]
#[ignore = "needs a CUDA device"]
fn branches_from_inside_a_group_go_on_each_as_a_replay_of_its_own() {
    whole::branches_from_inside_a_group_go_on_each_as_a_replay_of_its_own(&device(), Native);
}

#[test]
#[ignore = "needs a CUDA device"]
fn a_later_token_changes_no_earlier_row() {
    whole::a_later_token_changes_no_earlier_row(&device(), Native);
}

#[test]
#[ignore = "needs a CUDA device"]
fn rows_beside_rows_of_other_lengths_decode_as_each_alone() {
    whole::rows_beside_rows_of_other_lengths_decode_as_each_alone(&device(), Native);
}
