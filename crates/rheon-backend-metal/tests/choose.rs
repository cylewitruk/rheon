//! Picks chosen on the GPU are the host chooser's.

#![cfg(target_os = "macos")]

use half::bf16;
use rheon_backend_metal::Backend;
use rheon_core::{Backend as _, Completion as _, DType, Queue as _, TensorDesc, TensorView};
use rheon_layers::base::{ChooseTokens as _, Choosing, Outcome};
use rheon_sample::{Chooser, Limit, Mode, Penalties, Sampling, choose_counted};

/// The position a test chooses at: the choice index in its low word and the seed's in its high word, so that each word of a draw's
/// counter varies on its own.
fn position(chooser: &Chooser) -> u64 {
    let seed = match chooser.mode {
        Mode::Sampled(sampling) => sampling.seed,
        Mode::Greedy => 0,
    };
    1234 + (u64::from(chooser.choice) << 7) + ((seed % 5) << 33)
}

/// The host's choice of the last row of `rows`.
fn host(rows: &[f32], width: usize, chooser: &Chooser, counts: &[(u32, u32)]) -> Outcome {
    let row = &rows[rows.len() - width..];
    if row.iter().any(|score| score.is_nan()) {
        return Outcome::NotNumbers;
    }
    match choose_counted(row, chooser, &Limit::None, counts, position(chooser)) {
        Ok(pick) => Outcome::Pick(pick.token),
        Err(_) => Outcome::NothingLeft,
    }
}

/// The GPU's choice of the last row of `rows`, as `dtype`.
fn gpu(
    backend: &Backend,
    rows: &[f32],
    width: usize,
    dtype: DType,
    chooser: &Chooser,
    counts: &[(u32, u32)],
) -> Outcome {
    assert!(backend.chooses(chooser, dtype, width), "{chooser:?}");
    let bytes: Vec<u8> = match dtype {
        DType::F32 => rows.iter().flat_map(|v| v.to_le_bytes()).collect(),
        _ => rows
            .iter()
            .flat_map(|v| bf16::from_f32(*v).to_le_bytes())
            .collect(),
    };
    let scores = backend
        .upload(&TensorView::new(TensorDesc::new(dtype, [rows.len()]), &bytes).unwrap())
        .unwrap();
    let mut out = backend
        .upload(&TensorView::new(TensorDesc::new(DType::U32, [2]), &[0xee; 8]).unwrap())
        .unwrap();
    let queue = backend.new_queue().unwrap();
    let mut batch = queue.batch();
    let choosing = Choosing {
        chooser,
        position: position(chooser),
        counts,
    };
    backend
        .choose_tokens(&mut batch, dtype, width, &scores, choosing, &mut out)
        .unwrap();
    queue.commit(batch).wait_host().unwrap();
    let bytes = out.to_bytes();
    let words = bytes.as_chunks::<4>().0;
    Outcome::from_words([0, 1].map(|i| u32::from_le_bytes(words[i]))).unwrap()
}

/// `rows` as `dtype` stores them.
fn rounded(rows: &[f32], dtype: DType) -> Vec<f32> {
    match dtype {
        DType::F32 => rows.to_vec(),
        _ => rows.iter().map(|v| bf16::from_f32(*v).to_f32()).collect(),
    }
}

fn sampled(temperature: f32, top_k: u32, top_p: f32, min_p: f32, seed: u64) -> Chooser {
    Chooser {
        mode: Mode::Sampled(Sampling {
            temperature,
            top_k: Some(top_k),
            top_p,
            min_p,
            seed,
        }),
        ..Chooser::greedy()
    }
}

fn sampled_settings() -> Sampling {
    match sampled(1.0, 20, 1.0, 0.0, 1).mode {
        Mode::Sampled(sampling) => sampling,
        Mode::Greedy => unreachable!(),
    }
}

fn penalized(chooser: &Chooser, frequency: f32, presence: f32) -> Chooser {
    Chooser {
        penalties: Penalties {
            frequency,
            presence,
        },
        ..chooser.clone()
    }
}

/// A row, how it is chosen from, and the counted ids.
type Case = (Vec<f32>, Chooser, Vec<(u32, u32)>);

/// Numbers from a xorshift, the same on every run.
struct Numbers(u64);

impl Numbers {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// A score like a model's: roughly normal around 0, spread by `spread`, some rounded to ties.
    fn score(&mut self, spread: f32) -> f32 {
        #[expect(clippy::cast_precision_loss, reason = "a unit draw")]
        let unit = |n: u64| (n >> 40) as f32 / (1_u64 << 24) as f32;
        let (a, b) = (unit(self.next()), unit(self.next()));
        let normal = (-2.0 * (a.max(1e-7)).ln()).sqrt() * (6.283_185_5 * b).cos();
        let score = normal * spread;
        if self.next().is_multiple_of(4) {
            (score * 4.0).round() / 4.0
        } else {
            score
        }
    }
}

#[test]
fn choices_of_rows_like_a_model_s_are_the_host_s() {
    let backend = Backend::new().unwrap();
    let mut numbers = Numbers(0x2545_F491_4F6C_DD1D);
    let choosers = [
        sampled(1.0, 20, 0.95, 0.0, 1),
        sampled(0.7, 50, 0.8, 0.05, 2),
        sampled(1.5, 1024, 1.0, 0.0, 3),
        sampled(0.3, 1, 1.0, 0.0, 4),
        sampled(0.1, 7, 0.5, 0.2, 5),
        penalized(&sampled(1.0, 20, 0.95, 0.0, 6), 0.5, 0.25),
        penalized(&sampled(0.6, 40, 0.9, 0.0, 7), -0.5, -1.0),
        penalized(&Chooser::greedy(), 1.0, 0.5),
        penalized(&Chooser::greedy(), -2.0, 0.0),
    ];
    let mut checked = 0;
    for width in [1, 7, 33, 1000, 154_880, 248_320] {
        for spread in [3.0, 12.0] {
            // Three rows, so that only the last is chosen from.
            let mut rows: Vec<f32> = (0..3 * width).map(|_| numbers.score(spread)).collect();
            // A NaN in a row before the last, which isn't chosen from.
            rows[width / 2] = f32::NAN;
            let counts: Vec<(u32, u32)> = (0..width.min(40))
                .step_by(3)
                .map(|id| {
                    (
                        u32::try_from(id).unwrap(),
                        1 + u32::try_from(id % 4).unwrap(),
                    )
                })
                .collect();
            for dtype in [DType::F32, DType::BF16] {
                let stored = rounded(&rows, dtype);
                for chooser in &choosers {
                    for (n, seed) in [0, 99, u64::MAX].into_iter().enumerate() {
                        let chooser = match chooser.mode {
                            Mode::Sampled(sampling) => Chooser {
                                mode: Mode::Sampled(Sampling {
                                    seed: sampling.seed ^ seed,
                                    ..sampling
                                }),
                                choice: u32::try_from(n).unwrap(),
                                ..chooser.clone()
                            },
                            Mode::Greedy => chooser.clone(),
                        };
                        let want = host(&stored, width, &chooser, &counts);
                        let got = gpu(&backend, &rows, width, dtype, &chooser, &counts);
                        assert_eq!(got, want, "width {width}, {dtype:?}, {chooser:?}");
                        checked += 1;
                    }
                }
            }
        }
    }
    assert!(checked > 600);
}

#[test]
fn edges_of_the_host_s_arithmetic_are_the_host_s() {
    let backend = Backend::new().unwrap();
    let (inf, nan) = (f32::INFINITY, f32::NAN);
    let any = sampled(1.0, 20, 1.0, 0.0, 9);
    let cases: Vec<Case> = vec![
        // Ties go to the lower id; a single token; equal scores everywhere.
        (
            vec![1.0, 3.0, 3.0, 2.0],
            sampled(1.0, 1, 1.0, 0.0, 1),
            vec![],
        ),
        (vec![2.0; 64], sampled(1.0, 64, 1.0, 0.0, 77), vec![]),
        // A raw NaN fails the row; a raw +inf is the pick, the lowest first.
        (vec![0.0, nan, 1.0], any.clone(), vec![]),
        (vec![0.0, inf, 1.0, inf], any.clone(), vec![]),
        (vec![0.0, inf, nan], any.clone(), vec![]),
        // Nothing left: every score -inf.
        (vec![-inf; 5], any.clone(), vec![]),
        (
            vec![-inf; 5],
            penalized(&Chooser::greedy(), 1.0, 0.0),
            vec![(1, 1)],
        ),
        // A +inf made by a penalty wins penalized greedy, and leaves nothing for a sampled pick.
        (
            vec![0.0, f32::MAX, 1.0],
            penalized(&Chooser::greedy(), -f32::MAX, 0.0),
            vec![(1, 2)],
        ),
        (
            vec![0.0, f32::MAX, 1.0],
            penalized(&any, -f32::MAX, 0.0),
            vec![(1, 2)],
        ),
        // A NaN made by a penalty drops that token: -inf less a product that overflows to -inf.
        (
            vec![-inf, 0.5, 1.0],
            penalized(&Chooser::greedy(), -f32::MAX, 0.0),
            vec![(0, 2)],
        ),
        // Scores near ±f32::MAX: differences that overflow are excluded.
        (
            vec![f32::MAX, -f32::MAX, 0.0],
            sampled(1.0, 3, 1.0, 0.0, 3),
            vec![],
        ),
        // Tempered scores that round to a tie: ids 2 and 0 are kept.
        (
            vec![0.0, 1.0, 33_554_432.0],
            sampled(33_554_432.0, 2, 1.0, 0.0, 5),
            vec![],
        ),
        // A tiny temperature; top-p crossing; min-p above the rest.
        (
            vec![0.0, 0.1, 0.2, 0.3],
            sampled(1e-3, 4, 1.0, 0.0, 6),
            vec![],
        ),
        (
            vec![1.0, 1.0, 1.0, 1.0],
            sampled(1.0, 4, 0.5, 0.0, 8),
            vec![],
        ),
        (
            vec![3.0, 2.0, 1.0, 0.0],
            sampled(1.0, 4, 1.0, 0.9, 10),
            vec![],
        ),
        // The choice index and the position's high word, each on its own.
        (
            vec![0.5, 0.25, 0.75, 0.0],
            Chooser {
                choice: 2,
                ..sampled(1.0, 4, 1.0, 0.0, 5)
            },
            vec![],
        ),
        (
            vec![0.5, 0.25, 0.75, 0.0],
            sampled(1.0, 4, 1.0, 0.0, 9),
            vec![],
        ),
        // A count of 0 penalizes nothing.
        (
            vec![1.0, 0.0],
            penalized(&Chooser::greedy(), 0.0, 2.0),
            vec![(0, 0)],
        ),
        // min-p above 1 leaves nothing.
        (vec![3.0, 2.0, 1.0], sampled(1.0, 3, 1.0, 1.5, 11), vec![]),
    ];
    for (row, chooser, counts) in &cases {
        let width = row.len();
        let want = host(row, width, chooser, counts);
        let got = gpu(&backend, row, width, DType::F32, chooser, counts);
        assert_eq!(got, want, "{row:?}, {chooser:?}, {counts:?}");
    }
    // Many seeds over one row, against the host.
    let row: Vec<f32> = (0..300_u16)
        .map(|i| f32::from(i % 17) * 0.37 - 2.0)
        .collect();
    for seed in 0..200 {
        let chooser = sampled(0.8, 30, 0.9, 0.01, seed);
        let want = host(&row, row.len(), &chooser, &[]);
        assert_eq!(
            gpu(&backend, &row, row.len(), DType::F32, &chooser, &[]),
            want,
            "seed {seed}"
        );
    }
}

#[test]
fn rows_that_could_round_otherwise_here_are_left_to_the_host() {
    let backend = Backend::new().unwrap();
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
        let got = gpu(&backend, &row, row.len(), DType::F32, &chooser, &counts);
        assert_eq!(got, Outcome::OnHost, "{row:?}, {chooser:?}");
    }
}

#[test]
fn a_penalty_the_host_must_take_hands_back_every_time() {
    let backend = Backend::new().unwrap();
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
        let got = gpu(&backend, &row, width, DType::F32, &chooser, &counts);
        assert_eq!(got, Outcome::OnHost);
    }
}

#[test]
fn choices_the_kernel_does_not_make_are_the_host_s() {
    let backend = Backend::new().unwrap();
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
