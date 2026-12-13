//! The made-up DeepSeek-V4.1 on Metal: each layer, and the whole, near the CPU's, with the CPU's choices; and the same bytes whatever
//! its steps' cuts, checks and sequences beside.

#![cfg(target_os = "macos")]

use rheon_backend_cpu::Backend as Cpu;
use rheon_backend_metal::Backend;
use rheon_core::{DType, Profile};
use rheon_layers::attn::Weighting;
use rheon_testing::values::{floats, near_largest as near};
use std::collections::BTreeMap;

use both::metal;
use common::{HEAD, WINDOW, disk, layers, whole};

mod both;
#[path = "../../rheon-arch-deepseek4/tests/common/mod.rs"]
mod common;

const PROFILES: [Profile; 2] = [Profile::Replay, Profile::Native];

/// How a profile's read weighs its picks.
fn weighting(profile: Profile) -> Weighting {
    match profile {
        Profile::Replay => Weighting::Blocks {
            slots: 64,
            rounded: DType::BF16,
        },
        Profile::Native => Weighting::Wide,
    }
}

/// Each layer from the same inputs: its heads' values before the grouped output, and its output, near the CPU's; and the picks and
/// candidates it passes on the CPU's.
#[test]
fn each_layers_attention_from_the_same_inputs_is_near_the_cpus() {
    for profile in PROFILES {
        let c = whole::profiled(profile);
        let run = "model_run.safetensors";
        // The authors' steps, and a row a step: the window keeps a sequence's last `WINDOW - 1` rows, so with a row a step each is
        // compared right after it is written.
        let rows = whole::tokens().0.len();
        let one_by_one: Vec<usize> = (1..=rows).collect();
        for cuts in [common::authors_cuts(), one_by_one] {
            let name = format!("{profile:?}, {} steps", cuts.len());
            let got = layers::run_layers(&metal(), &c, (run, &cuts), weighting(profile));
            let want = layers::run_layers(&Cpu::new(), &c, (run, &cuts), weighting(profile));
            if cuts.len() == rows {
                let (window, row) = (&want.kept[&0], HEAD * c.dtype.size_bytes());
                assert_eq!(window.len(), rows);
                for (at, kept) in window.iter().enumerate() {
                    let held = (at + 1).min(WINDOW - 1) * row;
                    assert_eq!(kept.len(), held, "the window after {at} steps");
                }
            }
            compare(&name, &got, &want);
        }
    }
}

/// What the layers made on Metal, `got`, against the CPU's, `want`.
fn compare(name: &str, got: &layers::Ran, want: &layers::Ran) {
    assert!(!want.passed.is_empty() && !want.kept.is_empty());
    assert_eq!(got.passed, want.passed, "{name}: passed values");
    assert_eq!(got.kept, want.kept, "{name}: kept rows");
    // A pooled state's raw rows are `f32` products, summed in another order.
    let states = |raw: &BTreeMap<u16, Vec<Vec<u8>>>| raw.keys().copied().collect::<Vec<_>>();
    assert_eq!(states(&got.raw), states(&want.raw));
    for ((state, got), want) in got.raw.iter().zip(want.raw.values()) {
        for (tensor, (got, want)) in got.iter().zip(want).enumerate() {
            let [got, want] = [got, want].map(|bytes| floats(DType::F32, bytes));
            near(
                &format!("{name}: state {state}'s raw {tensor}"),
                &got,
                &want,
                1e-5,
            );
        }
    }
    for (layer, ((heads, out), (want_heads, want_out))) in
        got.outputs.iter().zip(&want.outputs).enumerate()
    {
        let name = |part: &str| format!("{name}, layer {layer}'s {part}");
        near(&name("heads"), heads, want_heads, 1.0 / 64.0);
        near(&name("output"), out, want_out, 1.0 / 64.0);
    }
}

/// The whole model over the fixture's tokens: every route's experts, their weights near, and every value passed between layers the
/// CPU's, and every row's logits finite and within a sixteenth of the CPU row's largest, the best token the same where the CPU's
/// leads the next by more than twice that.
#[test]
fn the_whole_model_chooses_as_the_cpu_and_its_logits_are_near() {
    for profile in PROFILES {
        let c = whole::profiled(profile);
        let (got, got_seen) = whole::logits_seen(&metal(), &c);
        let (want, want_seen) = whole::logits_seen(&Cpu::new(), &c);
        for (step, (got, want)) in got_seen.iter().zip(&want_seen).enumerate() {
            // The fixture's ten routes and five values passed between layers.
            assert_eq!(want.planned, [10, 5], "{profile:?}, step {step}");
            got.chose_as(want, 1e-3, &format!("{profile:?}, step {step}"));
        }
        assert_eq!(got.len(), want.len());
        for (row, (got, want)) in got.chunks(c.vocab).zip(want.chunks(c.vocab)).enumerate() {
            let finite = got.iter().chain(want).all(|v| v.is_finite());
            assert!(finite, "{profile:?}, row {row}");
            let largest = want.iter().fold(0_f32, |m, v| m.max(v.abs()));
            let bound = largest / 16.0;
            let worst = (got.iter().zip(want))
                .map(|(g, w)| (g - w).abs())
                .fold(0_f32, f32::max);
            assert!(
                worst <= bound,
                "{profile:?}, row {row}: {worst} past {bound}"
            );
            let mut sorted = want.to_vec();
            sorted.sort_by(|a, b| b.total_cmp(a));
            if sorted[0] - sorted[1] > 2.0 * bound {
                let best = |row: &[f32]| rheon_core::best_token(row.iter().copied());
                assert_eq!(best(got), best(want), "{profile:?}, row {row}");
            }
        }
    }
}

#[test]
fn a_prompt_in_pieces_then_decoding_is_the_whole() {
    for profile in PROFILES {
        whole::a_prompt_in_pieces_then_decoding_is_the_whole(&metal(), profile);
    }
}

#[test]
fn a_check_kept_in_none_part_or_whole_goes_on_as_a_replay_of_what_it_kept() {
    for profile in PROFILES {
        whole::a_check_kept_in_none_part_or_whole_goes_on_as_a_replay_of_what_it_kept(
            &metal(),
            profile,
        );
    }
}

#[test]
fn a_check_kept_in_part_keeps_the_n_grams_history_of_a_replay() {
    for profile in PROFILES {
        whole::a_check_kept_in_part_keeps_the_n_grams_history_of_a_replay(&metal(), profile);
    }
}

#[test]
fn branches_from_inside_a_group_go_on_each_as_a_replay_of_its_own() {
    for profile in PROFILES {
        whole::branches_from_inside_a_group_go_on_each_as_a_replay_of_its_own(&metal(), profile);
    }
}

#[test]
fn a_later_token_changes_no_earlier_row() {
    for profile in PROFILES {
        whole::a_later_token_changes_no_earlier_row(&metal(), profile);
    }
}

#[test]
fn rows_beside_rows_of_other_lengths_decode_as_each_alone() {
    for profile in PROFILES {
        whole::rows_beside_rows_of_other_lengths_decode_as_each_alone(&metal(), profile);
    }
}

#[test]
fn experts_and_tables_from_disk_are_the_resident_ones() {
    for profile in PROFILES {
        disk::from_disk_is_resident(&metal(), profile);
    }
}

/// The backend the tests above run on.
#[test]
fn runs_on_metal() {
    let _: Backend = metal();
}
