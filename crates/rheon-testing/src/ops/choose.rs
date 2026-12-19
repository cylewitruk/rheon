//! Picks chosen on the device, against the CPU's, which is the host chooser: the same picks.

use rheon_core::{DType, ReadBack};
use rheon_layers::base::{ChooseTokens, Choosing, Outcome};
use rheon_sample::{Chooser, Limit, Mode, Penalties, Sampling, choose_counted};

use super::Pair;
use crate::{
    device::{noise, read_bytes as read, run, upload_bytes},
    values::{TYPES, bytes, pattern, rounded, words},
};

/// Declares the tests of [`ops::choose`]($crate::ops::choose) on the [`Pair`]($crate::ops::Pair) an expression gives, each with the
/// attributes after it.
#[macro_export]
macro_rules! choose_ops {
    ($pair:expr $(, #[$attr:meta])* $(,)?) => {
        $crate::tests_on! {
            [$(#[$attr])*] $pair, [$crate::ops::choose]:
            choices_of_rows_like_a_models_are_the_cpus,
            choices_of_patterned_rows_are_the_cpus,
            edges_of_the_host_s_arithmetic_are_the_cpus,
        }
    };
}

/// What the tests need of a backend.
pub trait Chooses: ChooseTokens + ReadBack {}

impl<B: ChooseTokens + ReadBack> Chooses for B {}

/// The positions tests choose at start from one of these.
pub const BASES: [u64; 2] = [1234, 77];

/// How a row is chosen from: the chooser, the counted ids, and the base of the position.
pub type How<'a> = (&'a Chooser, &'a [(u32, u32)], u64);

/// `backend`'s choice of the last row of `rows`, stored as `dtype`, which it must make.
pub fn choice<B: Chooses>(
    backend: &B,
    rows: &[f32],
    width: usize,
    dtype: DType,
    (chooser, counts, base): How<'_>,
) -> Outcome {
    assert!(backend.chooses(chooser, dtype, width), "{chooser:?}");
    let scores = upload_bytes(backend, &bytes(dtype, rows));
    let mut out = noise(backend, 8);
    let choosing = Choosing {
        chooser,
        position: position(chooser, base),
        counts,
    };
    run(backend, |batch| {
        backend.choose_tokens(batch, dtype, width, &scores, choosing, &mut out)
    })
    .unwrap();
    let words = words(&read(backend, &out));
    Outcome::from_words([words[0], words[1]]).unwrap()
}

/// The position a test chooses at, from `base`: the choice index in its low word and the seed's in its high word, so that each word
/// of a draw's counter varies on its own.
fn position(chooser: &Chooser, base: u64) -> u64 {
    let seed = match chooser.mode {
        Mode::Sampled(sampling) => sampling.seed,
        Mode::Greedy => 0,
    };
    base + (u64::from(chooser.choice) << 7) + ((seed % 5) << 33)
}

/// A chooser that samples.
pub fn sampled(temperature: f32, top_k: u32, top_p: f32, min_p: f32, seed: u64) -> Chooser {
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

/// `chooser`, with penalties.
pub fn penalized(chooser: &Chooser, frequency: f32, presence: f32) -> Chooser {
    Chooser {
        penalties: Penalties {
            frequency,
            presence,
        },
        ..chooser.clone()
    }
}

/// The host chooser's choice of the last row of `rows`, stored as `dtype`.
fn host(rows: &[f32], width: usize, dtype: DType, (chooser, counts, base): How<'_>) -> Outcome {
    let row = rounded(dtype, &rows[rows.len() - width..]);
    if row.iter().any(|score| score.is_nan()) {
        return Outcome::NotNumbers;
    }
    match choose_counted(&row, chooser, &Limit::None, counts, position(chooser, base)) {
        Ok(pick) => Outcome::Pick(pick.token),
        Err(_) => Outcome::NothingLeft,
    }
}

/// Checks that the device chooses from the last row of `rows` as the CPU and the host chooser do.
#[track_caller]
fn same_choice<D: Chooses, C: Chooses>(
    pair: &Pair<D, C>,
    (rows, width, dtype): (&[f32], usize, DType),
    how: How<'_>,
) {
    let want = host(rows, width, dtype, how);
    let name = format!("width {width}, {dtype:?}, {:?}, from {}", how.0, how.2);
    assert_eq!(
        choice(&pair.cpu, rows, width, dtype, how),
        want,
        "the CPU's, {name}"
    );
    assert_eq!(
        choice(&pair.device, rows, width, dtype, how),
        want,
        "{name}"
    );
}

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

/// Rows of a model's spread, some tied, of widths up to a vocabulary's, both score types, choosers that sample, penalize or take the
/// best, three seeds and choice indices each: the CPU's picks.
pub fn choices_of_rows_like_a_models_are_the_cpus<D: Chooses, C: Chooses>(pair: &Pair<D, C>) {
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
            let counts: Vec<(u32, u32)> = (0..u32::try_from(width.min(40)).unwrap())
                .step_by(3)
                .map(|id| (id, 1 + id % 4))
                .collect();
            for dtype in TYPES {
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
                        let how = (&chooser, &counts[..], BASES[0]);
                        same_choice(pair, (&rows, width, dtype), how);
                        checked += 1;
                    }
                }
            }
        }
    }
    assert!(checked > 600);
}

/// Rows of every sign and size, some rounded to ties, of widths up to a vocabulary's, both score types: the CPU's picks.
pub fn choices_of_patterned_rows_are_the_cpus<D: Chooses, C: Chooses>(pair: &Pair<D, C>) {
    let choosers = [
        sampled(1.0, 20, 0.95, 0.0, 1),
        sampled(0.7, 50, 0.8, 0.05, 2),
        sampled(1.5, 1024, 1.0, 0.0, 3),
        sampled(0.3, 1, 1.0, 0.0, 4),
        penalized(&sampled(1.0, 20, 0.95, 0.0, 6), 0.5, 0.25),
        penalized(&Chooser::greedy(), 1.0, 0.5),
    ];
    for (n, width) in [1, 7, 1000, 154_880].into_iter().enumerate() {
        // Three rows: only the last is chosen from.
        let mut rows: Vec<f32> = pattern(3 * width, u32::try_from(n).unwrap())
            .iter()
            .enumerate()
            .map(|(i, v)| {
                if i % 4 == 0 {
                    (v * 8.0).round()
                } else {
                    v * 8.0
                }
            })
            .collect();
        // A NaN in a row before the last, which isn't chosen from.
        rows[width / 2] = f32::NAN;
        let counts: Vec<(u32, u32)> = (0..u32::try_from(width.min(30)).unwrap())
            .step_by(3)
            .map(|id| (id, 1 + id % 3))
            .collect();
        for dtype in TYPES {
            for chooser in &choosers {
                same_choice(pair, (&rows, width, dtype), (chooser, &counts, BASES[1]));
            }
        }
    }
}

/// A row, how it is chosen from, and the counted ids.
type Case = (Vec<f32>, Chooser, Vec<(u32, u32)>);

/// Ties, NaN and infinities, raw and made by penalties, scores near `f32::MAX`, tempered scores that tie, tiny temperatures, top-p and
/// min-p at their edges, each word of the position, and counts of none; then many seeds over one row: the CPU's picks.
pub fn edges_of_the_host_s_arithmetic_are_the_cpus<D: Chooses, C: Chooses>(pair: &Pair<D, C>) {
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
        for base in BASES {
            same_choice(pair, (row, row.len(), DType::F32), (chooser, counts, base));
        }
    }

    // Many seeds over one row.
    let row: Vec<f32> = (0..300_u16)
        .map(|i| f32::from(i % 17) * 0.37 - 2.0)
        .collect();
    for seed in 0..200 {
        let chooser = sampled(0.8, 30, 0.9, 0.01, seed);
        same_choice(
            pair,
            (&row, row.len(), DType::F32),
            (&chooser, &[], BASES[0]),
        );
    }
}
