//! Picks chosen on the GPU are the CPU's, which is the host chooser's; and what this backend leaves to the host.

#![cfg(target_os = "macos")]

use both::{metal, pair};
use rheon_core::DType;
use rheon_layers::base::{ChooseTokens as _, Outcome};
use rheon_sample::{Chooser, Mode, Sampling};
use rheon_testing::{
    choose_ops,
    ops::choose::{BASES, choice, penalized, sampled},
};

mod both;

choose_ops!(pair());

fn sampled_settings() -> Sampling {
    match sampled(1.0, 20, 1.0, 0.0, 1).mode {
        Mode::Sampled(sampling) => sampling,
        Mode::Greedy => unreachable!(),
    }
}

#[test]
fn rows_that_could_round_otherwise_here_are_left_to_the_host() {
    let backend = metal();
    let tiny = f32::from_bits(1);
    let any = sampled(1.0, 2, 1.0, 0.0, 1);
    for (row, chooser, counts) in [
        // A subnormal score: flushed, it would tie with 0 and lose.
        (vec![0.0, tiny], sampled(1.0, 1, 1.0, 0.0, 1), vec![]),
        // An operand of a subtraction below 2^-100.
        (vec![1e-35, 0.5], any.clone(), vec![]),
        (vec![0.25, 0.5], penalized(&any, 1e-33, 0.0), vec![(0, 1)]),
        // A tempered quotient below 2^-125.
        (vec![0.0, -1e-30], sampled(1e10, 2, 1.0, 0.0, 2), vec![]),
        // A min-p floor below 2^-125.
        (vec![0.0, -1.0], sampled(1.0, 2, 1.0, 2e-38, 3), vec![]),
    ] {
        let got = choice(
            &backend,
            &row,
            row.len(),
            DType::F32,
            (&chooser, &counts, BASES[0]),
        );
        assert_eq!(got, Outcome::OnHost, "{row:?}, {chooser:?}");
    }
}

#[test]
fn a_penalty_the_host_must_take_hands_back_every_time() {
    let backend = metal();
    // Counted ids spread over every SIMD group, each penalty's product below 2^-100.
    let width = 100_000;
    let row: Vec<f32> = (0..width)
        .map(|i| f32::from(u16::try_from(i % 997).unwrap()) * 0.01)
        .collect();
    let counts: Vec<(u32, u32)> = (0..u32::try_from(width).unwrap())
        .step_by(7)
        .map(|id| (id, 1))
        .collect();
    let chooser = penalized(&sampled(1.0, 20, 1.0, 0.0, 1), 1e-33, 0.0);
    for _ in 0..50 {
        let got = choice(
            &backend,
            &row,
            width,
            DType::F32,
            (&chooser, &counts, BASES[0]),
        );
        assert_eq!(got, Outcome::OnHost);
    }
}

#[test]
fn choices_the_kernel_does_not_make_are_the_host_s() {
    let backend = metal();
    let width = 1000;
    let unbounded = Chooser {
        mode: Mode::Sampled(Sampling {
            top_k: None,
            ..sampled_settings()
        }),
        ..Chooser::greedy()
    };
    for chooser in [
        Chooser::greedy(),
        unbounded,
        sampled(1.0, 1025, 1.0, 0.0, 1),
        sampled(1.0, 0, 1.0, 0.0, 1),
        sampled(f32::from_bits(1), 20, 1.0, 0.0, 1),
        penalized(&sampled(1.0, 20, 1.0, 0.0, 1), f32::from_bits(1), 0.0),
        Chooser {
            logprobs: Some(1),
            ..sampled(1.0, 20, 1.0, 0.0, 1)
        },
    ] {
        assert!(!backend.chooses(&chooser, DType::F32, width), "{chooser:?}");
    }
    assert!(!backend.chooses(&sampled(1.0, 20, 1.0, 0.0, 1), DType::F16, width));
    assert!(backend.chooses(&sampled(1.0, 1024, 1.0, 0.0, 1), DType::BF16, width));
}
