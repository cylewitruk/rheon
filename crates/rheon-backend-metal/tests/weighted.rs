//! An index of weighted heads and its picks against the CPU's; and where this backend's scores and forms of picking are its own.

#![cfg(target_os = "macos")]

use both::{metal, pair};
use rheon_backend_cpu::Backend as Cpu;
use rheon_backend_metal::{PickForm, pick_best_in, tiles};
use rheon_core::DType;
use rheon_layers::attn::{BlockOrder, PickBest as _};
use rheon_testing::{
    index_lanes_ops, index_ops,
    ops::index::{one_score, pick_cases, picked},
};

mod both;

index_ops!(pair());
index_lanes_ops!(pair());

/// A product past `f32`'s range rounds to ∞ on the CPU, and not in the tiles' fused adds; the lanes add as the CPU does. A subnormal term
/// is the CPU's or flushed to zero.
#[test]
fn sums_past_the_range_are_where_scores_differ() {
    let (metal, cpu) = (metal(), Cpu::new());
    let scores = |dtype, q: &[f32], k: &[f32], w| {
        [
            one_score(&metal, dtype, q, k, w),
            one_score(&cpu, dtype, q, k, w),
        ]
    };

    let big = 2.0_f32.powi(127);
    let [got, want] = scores(DType::BF16, &[-big, big], &[1.0, 2.0], 1.0);
    assert_eq!(want, f32::INFINITY);
    let tiled = tiles(&metal).unwrap();
    assert_eq!(got, if tiled { big } else { f32::INFINITY });
    let [got, want] = scores(DType::F32, &[-big, big], &[1.0, 2.0], 1.0);
    assert_eq!([got, want], [f32::INFINITY; 2], "lanes");

    let small = 2.0_f32.powi(-62);
    let [got, want] = scores(DType::BF16, &[small], &[small], 2.0_f32.powi(-8));
    // 2^-132, subnormal: `powi` would overflow on its way there.
    assert_eq!(want, f32::from_bits(1 << 17));
    assert!([want.to_bits(), 0].contains(&got.to_bits()), "{got:e}");
}

/// Picks by place in each form, by counting (up to 1,024 places) and by a threshold at the same places, are the CPU's.
#[test]
fn picks_in_each_form_are_the_cpus() {
    let (metal, cpu) = (metal(), Cpu::new());
    let by_place = pick_cases().into_iter();
    for case in by_place.filter(|case| case.params.order == BlockOrder::ByPlace) {
        let params = case.params;
        let want = picked(&cpu, &case, |batch, [scores, counts], mask, out| {
            cpu.pick_best(batch, &params, scores, counts, mask, out)
        });
        for form in [PickForm::Counting, PickForm::Threshold] {
            if form == PickForm::Counting && params.places > 1024 {
                continue;
            }
            let got = picked(&metal, &case, |batch, scores_counts, mask, out| {
                pick_best_in(&metal, batch, Some(form), &params, scores_counts, mask, out)
            });
            assert_eq!(got, want, "{params:?} {} {form:?}", case.name);
        }
    }
}
