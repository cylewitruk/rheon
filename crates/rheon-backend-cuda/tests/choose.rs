//! Picks chosen on the GPU, against the CPU backend's, which is the host chooser: the same picks.

use rheon_core::{Completion as _, DType, Queue as _, ReadBack};
use rheon_layers::base::{ChooseTokens, Choosing, Outcome};
use rheon_sample::{Chooser, Mode, Penalties, Sampling};
use rheon_testing::{
    device::{noise, read_bytes as read, upload_bytes},
    values::{bytes, pattern},
};

type Cpu = rheon_backend_cpu::Backend;
type Cuda = rheon_backend_cuda::Backend;

trait Chooses: ChooseTokens + ReadBack {}

impl<B: ChooseTokens + ReadBack> Chooses for B {}

/// `backend`'s choice of the last row of `rows`, stored as `dtype`.
fn choice<B: Chooses>(
    backend: &B,
    rows: &[f32],
    width: usize,
    dtype: DType,
    chooser: &Chooser,
    counts: &[(u32, u32)],
) -> Outcome {
    assert!(backend.chooses(chooser, dtype, width), "{chooser:?}");
    let scores = upload_bytes(backend, &bytes(dtype, rows));
    let mut out = noise(backend, 8);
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
    let words = read(backend, &out);
    let word = |i: usize| u32::from_le_bytes(words[4 * i..4 * i + 4].try_into().unwrap());
    Outcome::from_words([word(0), word(1)]).unwrap()
}

/// The position a test chooses at: the choice index in its low word and the seed's in its high word, so that each word of a draw's
/// counter varies on its own.
fn position(chooser: &Chooser) -> u64 {
    let seed = match chooser.mode {
        Mode::Sampled(sampling) => sampling.seed,
        Mode::Greedy => 0,
    };
    77 + (u64::from(chooser.choice) << 7) + ((seed % 5) << 33)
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

fn penalized(chooser: &Chooser, frequency: f32, presence: f32) -> Chooser {
    Chooser {
        penalties: Penalties {
            frequency,
            presence,
        },
        ..chooser.clone()
    }
}

/// `device`'s choices against the CPU's, over rows of several widths, both score types, choosers and seeds, and the edges of the
/// host's arithmetic.
fn compare<D: Chooses>(device: &D) {
    let cpu = Cpu::new();
    let choosers = [
        sampled(1.0, 20, 0.95, 0.0, 1),
        sampled(0.7, 50, 0.8, 0.05, 2),
        sampled(1.5, 1024, 1.0, 0.0, 3),
        sampled(0.3, 1, 1.0, 0.0, 4),
        penalized(&sampled(1.0, 20, 0.95, 0.0, 6), 0.5, 0.25),
        penalized(&Chooser::greedy(), 1.0, 0.5),
    ];
    for (n, width) in [1, 7, 1000, 154_880].into_iter().enumerate() {
        // Scores of a model's spread, some tied, in three rows: only the last is chosen from.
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
        for dtype in [DType::F32, DType::BF16] {
            for chooser in &choosers {
                assert_eq!(
                    choice(device, &rows, width, dtype, chooser, &counts),
                    choice(&cpu, &rows, width, dtype, chooser, &counts),
                    "width {width}, {dtype:?}, {chooser:?}"
                );
            }
        }
    }
    compare_edges(device);
}

/// `device`'s choices against the CPU's at the edges of the host's arithmetic.
fn compare_edges<D: Chooses>(device: &D) {
    let cpu = Cpu::new();
    let (inf, nan) = (f32::INFINITY, f32::NAN);
    let any = sampled(1.0, 20, 1.0, 0.0, 9);
    for (row, chooser, counts) in [
        // A count of 0 penalizes nothing; the choice index and the position's high word, each on its own.
        (
            vec![1.0, 0.0],
            penalized(&Chooser::greedy(), 0.0, 2.0),
            vec![(0, 0)],
        ),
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
        (
            vec![1.0, 3.0, 3.0, 2.0],
            sampled(1.0, 1, 1.0, 0.0, 1),
            vec![],
        ),
        (vec![0.0, nan, 1.0], any.clone(), vec![]),
        (vec![0.0, inf, 1.0, inf], any.clone(), vec![]),
        (vec![-inf; 5], any.clone(), vec![]),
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
        (
            vec![f32::MAX, -f32::MAX, 0.0],
            sampled(1.0, 3, 1.0, 0.0, 3),
            vec![],
        ),
        (
            vec![0.0, 1.0, 33_554_432.0],
            sampled(33_554_432.0, 2, 1.0, 0.0, 5),
            vec![],
        ),
        // Subnormals, which this device keeps.
        (
            vec![0.0, f32::from_bits(1)],
            sampled(1.0, 1, 1.0, 0.0, 1),
            vec![],
        ),
        (vec![0.0, -1e-30], sampled(1e10, 2, 1.0, 0.0, 2), vec![]),
        (
            vec![3.0, 2.0, 1.0, 0.0],
            sampled(1.0, 4, 1.0, 0.9, 10),
            vec![],
        ),
    ] {
        let width = row.len();
        assert_eq!(
            choice(device, &row, width, DType::F32, &chooser, &counts),
            choice(&cpu, &row, width, DType::F32, &chooser, &counts),
            "{row:?}, {chooser:?}"
        );
    }
}

#[test]
#[ignore = "needs a CUDA device"]
fn choices_equal_the_cpus() {
    compare(&Cuda::new().unwrap());
}
