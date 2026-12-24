//! The chooser's arithmetic on fixed scores and draws, through every step and edge.

use std::assert_matches;

use rheon_sample::{
    ChooseError, Chooser, Limit, Mode, Penalties, Sampling, choose, draw, forced_logprobs,
};

/// Random123's published known-answer vectors for Philox 4×32 with 10 rounds.
#[test]
fn philox_gives_its_published_vectors() {
    let cases = [
        (
            [0, 0, 0, 0],
            [0, 0],
            [0x6627_e8d5, 0xe169_c58d, 0xbc57_ac4c, 0x9b00_dbd8],
        ),
        (
            [u32::MAX; 4],
            [u32::MAX; 2],
            [0x408f_276d, 0x41c8_3b0e, 0xa20b_c7c6, 0x6d54_51fd],
        ),
        (
            [0x243f_6a88, 0x85a3_08d3, 0x1319_8a2e, 0x0370_7344],
            [0xa409_3822, 0x299f_31d0],
            [0xd16c_fe09, 0x94fd_cceb, 0x5001_e420, 0x2412_6ea1],
        ),
    ];
    for (counter, key, want) in cases {
        assert_eq!(rand_philox::philox4x32_10(counter, key), want);
    }
}

#[test]
fn draws_are_keyed_by_seed_position_and_choice() {
    // Lane 0 of the counter [position low, position high, choice, 0] under [seed low, seed high], its top 24 bits.
    let word = rand_philox::philox4x32_10([5, 1, 2, 0], [7, 9])[0];
    #[expect(clippy::cast_precision_loss, reason = "24 bits")]
    let want = (word >> 8) as f32 / 16_777_216.0;
    assert_eq!(
        draw((9 << 32) | 7, (1 << 32) | 5, 2).to_bits(),
        want.to_bits()
    );
    let all: Vec<f32> = (0..64).map(|n| draw(42, n, 0)).collect();
    assert!(all.iter().all(|u| (0.0..1.0).contains(u)));
    assert_ne!(draw(42, 3, 0), draw(42, 4, 0));
    assert_ne!(draw(42, 3, 0), draw(42, 3, 1));
    assert_ne!(draw(42, 3, 0), draw(43, 3, 0));
}

fn greedy() -> Chooser {
    Chooser::greedy()
}

fn sampled(temperature: f32, top_k: Option<u32>, top_p: f32, min_p: f32, seed: u64) -> Chooser {
    Chooser {
        mode: Mode::Sampled(Sampling {
            temperature,
            top_k,
            top_p,
            min_p,
            seed,
        }),
        ..Chooser::greedy()
    }
}

fn token(row: &[f32], chooser: &Chooser, limit: &Limit) -> u32 {
    choose(row, chooser, limit, &[], 10).unwrap().token
}

#[test]
fn greedy_takes_the_highest_the_lower_id_of_a_tie() {
    assert_eq!(token(&[1.0, 3.0, 3.0, 2.0], &greedy(), &Limit::None), 1);
    // A row of only negative infinity gives id 0, as today.
    assert_eq!(token(&[f32::NEG_INFINITY; 3], &greedy(), &Limit::None), 0);
    // A NaN fails the choice; a positive infinity wins, the lowest of several.
    assert_matches!(
        choose(&[1.0, f32::NAN], &greedy(), &Limit::None, &[], 0),
        Err(ChooseError::NotNumbers)
    );
    assert_eq!(
        token(
            &[1.0, f32::INFINITY, f32::INFINITY],
            &greedy(),
            &Limit::None
        ),
        1
    );
}

#[test]
fn limits_narrow_a_pick() {
    let row = [1.0, 3.0, 2.0, 0.5];
    assert_eq!(token(&row, &greedy(), &Limit::Banned(vec![1])), 2);
    assert_eq!(token(&row, &greedy(), &Limit::Allowed(vec![0, 3])), 0);
    assert_eq!(token(&row, &greedy(), &Limit::Forced(3)), 3);
    // A banned positive infinity doesn't win; a NaN anywhere still fails; nothing admitted fails.
    assert_eq!(
        token(
            &[1.0, f32::INFINITY, 2.0],
            &greedy(),
            &Limit::Banned(vec![1])
        ),
        2
    );
    assert_matches!(
        choose(&[f32::NAN, 1.0], &greedy(), &Limit::Banned(vec![0]), &[], 0),
        Err(ChooseError::NotNumbers)
    );
    assert_matches!(
        choose(&row, &greedy(), &Limit::Allowed(vec![]), &[], 0),
        Err(ChooseError::NothingLeft)
    );
    assert_matches!(
        choose(&row, &greedy(), &Limit::Forced(9), &[], 0),
        Err(ChooseError::Forced { token: 9, .. })
    );
    // A forced pick uses no draw and reads no score: even a row with a NaN gives it, with no log probabilities.
    let forced = choose(
        &[f32::NAN, 1.0],
        &Chooser {
            logprobs: Some(2),
            ..greedy()
        },
        &Limit::Forced(1),
        &[],
        0,
    )
    .unwrap();
    assert_eq!((forced.token, forced.logprobs), (1, None));
    let sampled = sampled(1.0, None, 1.0, 0.0, 3);
    assert_eq!(token(&row, &sampled, &Limit::Allowed(vec![2])), 2);
}

#[test]
fn penalties_count_the_reply_s_own_ids() {
    let row = [3.0, 2.9, 1.0];
    let penalized = Chooser {
        penalties: Penalties {
            presence: 0.5,
            frequency: 0.0,
        },
        ..greedy()
    };
    assert_eq!(
        choose(&row, &penalized, &Limit::None, &[], 0)
            .unwrap()
            .token,
        0
    );
    assert_eq!(
        choose(&row, &penalized, &Limit::None, &[0], 0)
            .unwrap()
            .token,
        1
    );
    let frequent = Chooser {
        penalties: Penalties {
            presence: 0.0,
            frequency: 0.06,
        },
        ..greedy()
    };
    assert_eq!(
        choose(&row, &frequent, &Limit::None, &[0], 0)
            .unwrap()
            .token,
        0,
        "3 - 0.06 = 2.94 > 2.9"
    );
    assert_eq!(
        choose(&row, &frequent, &Limit::None, &[0, 0], 0)
            .unwrap()
            .token,
        1,
        "3 - 0.12 = 2.88 < 2.9"
    );
    assert_eq!(
        choose(&[3.0, 2.95, 1.0], &frequent, &Limit::None, &[0], 0)
            .unwrap()
            .token,
        1
    );
}

#[test]
fn top_k_top_p_and_min_p_cut_in_sorted_order() {
    let row = [0.0, 2.0, 1.0, 2.0, -1.0];
    // Top-k of 1 is greedy, ties to the lower id.
    for seed in 0..20 {
        assert_eq!(
            token(&row, &sampled(1.0, Some(1), 1.0, 0.0, seed), &Limit::None),
            1
        );
    }
    // Top-p crossed by the first two (each about 0.4): only they remain.
    for seed in 0..50 {
        let t = token(&row, &sampled(1.0, None, 0.5, 0.0, seed), &Limit::None);
        assert!(t == 1 || t == 3, "{t}");
    }
    // Min-p of 0.5 drops what is below half the largest: ids 0 and 4.
    for seed in 0..50 {
        let t = token(&row, &sampled(1.0, None, 1.0, 0.5, seed), &Limit::None);
        assert!([1, 2, 3].contains(&t), "{t}");
    }
    // A tiny temperature is greedy, and nothing overflows.
    assert_eq!(
        token(&row, &sampled(1e-30, None, 1.0, 0.0, 9), &Limit::None),
        1
    );
    assert_eq!(
        token(
            &[f32::MAX, -f32::MAX],
            &sampled(0.5, None, 1.0, 0.0, 9),
            &Limit::None
        ),
        0
    );
    // A sampled row with nothing left fails.
    assert_matches!(
        choose(
            &[f32::NEG_INFINITY; 2],
            &sampled(1.0, None, 1.0, 0.0, 1),
            &Limit::None,
            &[],
            0
        ),
        Err(ChooseError::NothingLeft)
    );
}

#[test]
fn the_same_seed_and_position_give_the_same_pick() {
    let row: Vec<f32> = (0..50_u16).map(|i| (f32::from(i) * 0.37).sin()).collect();
    let chooser = sampled(0.8, Some(30), 0.95, 0.0, 1234);
    for position in 0..20 {
        let a = choose(&row, &chooser, &Limit::None, &[], position).unwrap();
        let b = choose(&row, &chooser, &Limit::None, &[], position).unwrap();
        assert_eq!(a, b);
    }
}

#[test]
fn draws_follow_the_computed_distribution() {
    let row = [0.0_f32, 1.0, 2.0];
    let weights: Vec<f64> = row.iter().map(|&s| f64::from(s - 2.0).exp()).collect();
    let sum: f64 = weights.iter().sum();
    let mut counts = [0_u32; 3];
    let n = 20_000;
    for seed in 0..n {
        counts[token(&row, &sampled(1.0, None, 1.0, 0.0, seed), &Limit::None) as usize] += 1;
    }
    for (count, weight) in counts.iter().zip(&weights) {
        let observed = f64::from(*count) / f64::from(u32::try_from(n).unwrap());
        assert!((observed - weight / sum).abs() < 0.015, "{counts:?}");
    }
}

#[test]
fn log_probabilities_are_the_model_s_before_everything() {
    let row = [0.0_f32, 2.0_f32.ln(), 0.0];
    let chooser = Chooser {
        logprobs: Some(2),
        ..greedy()
    };
    let pick = choose(&row, &chooser, &Limit::None, &[], 0).unwrap();
    let logprobs = pick.logprobs.unwrap();
    assert!((logprobs.chosen - 0.5_f32.ln()).abs() < 1e-6);
    assert_eq!(
        logprobs.top.iter().map(|l| l.token).collect::<Vec<_>>(),
        [1, 0],
        "the lower id of a tie first"
    );
    // Before limits and penalties: a banned pick's alternatives still show the model's distribution.
    let banned = choose(&row, &chooser, &Limit::Banned(vec![1]), &[], 0).unwrap();
    assert_eq!(banned.token, 0);
    assert_eq!(banned.logprobs.unwrap().top[0].token, 1);
    // A positive infinity takes all; a NaN or only negative infinity gives none.
    let infinite = choose(&[1.0, f32::INFINITY], &chooser, &Limit::None, &[], 0)
        .unwrap()
        .logprobs
        .unwrap();
    assert_eq!(
        (infinite.chosen, infinite.top[1].logprob),
        (0.0, f32::NEG_INFINITY)
    );
    assert_eq!(
        choose(&[f32::NEG_INFINITY; 2], &chooser, &Limit::None, &[], 0)
            .unwrap()
            .logprobs,
        None
    );
    assert_eq!(forced_logprobs(&[f32::NAN, 1.0], 1, 1), None);
    assert!(forced_logprobs(&row, 2, 1).is_some());
}
