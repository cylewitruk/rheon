//! Best tokens, a check's decision and the rows it picks, against the CPU backend: the same bytes.

use rheon_core::{Backend as _, Completion as _, DType, NOT_A_NUMBER, Queue as _, ReadBack};
use rheon_layers::base::{BestTokens, DecideTokens};
use rheon_testing::{
    device::{noise, read_bytes as read, upload, upload_bytes},
    values::{bytes, pattern},
};

type Cpu = rheon_backend_cpu::Backend;
type Cuda = rheon_backend_cuda::Backend;

trait Picks: BestTokens + DecideTokens + ReadBack {}

impl<B: BestTokens + DecideTokens + ReadBack> Picks for B {}

fn words(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn best<B: Picks>(backend: &B, dtype: DType, scores: &[f32], width: usize) -> Vec<u8> {
    let rows = scores.len() / width;
    let scores = upload_bytes(backend, &bytes(dtype, scores));
    let mut out = noise(backend, rows * 4);
    let queue = backend.new_queue().unwrap();
    let mut batch = queue.batch();
    backend
        .best_tokens(&mut batch, dtype, width, &scores, &mut out)
        .unwrap();
    queue.commit(batch).wait_host().unwrap();
    read(backend, &out)
}

#[test]
#[ignore = "needs a CUDA device"]
fn best_tokens_equal_the_cpus() {
    let (cuda, cpu) = (Cuda::new().unwrap(), Cpu::new());
    let width = 7;
    let mut scores = pattern(6 * width, 3);
    // A tie, a NaN, minus infinity everywhere, and infinity twice.
    scores[3] = scores[1].max(scores[3]);
    scores[1] = scores[3];
    scores[width + 4] = f32::NAN;
    scores[2 * width..3 * width].fill(f32::NEG_INFINITY);
    scores[3 * width + 2] = f32::INFINITY;
    scores[3 * width + 5] = f32::INFINITY;
    for dtype in [DType::F32, DType::BF16] {
        let got = best(&cuda, dtype, &scores, width);
        assert_eq!(got, best(&cpu, dtype, &scores, width), "{dtype:?}");
        assert_eq!(got[4..8], NOT_A_NUMBER.to_le_bytes());
    }
}

fn decided<B: Picks>(
    backend: &B,
    picks: &[u32],
    tokens: &[u32],
    waited: bool,
    room: usize,
) -> [Vec<u8>; 3] {
    let (picks, tokens) = (
        upload_bytes(backend, &words(picks)),
        upload_bytes(backend, &words(tokens)),
    );
    let [mut first, mut second] = [(); 2].map(|()| noise(backend, rheon_core::Decision::WORDS * 4));
    let mut after = noise(backend, room * 4);
    let queue = backend.new_queue().unwrap();
    let mut batch = queue.batch();
    backend
        .decide(
            &mut batch,
            &picks,
            &tokens,
            waited,
            [&mut first, &mut second],
            &mut after,
        )
        .unwrap();
    queue.commit(batch).wait_host().unwrap();
    [&first, &second, &after].map(|b| read(backend, b))
}

#[test]
#[ignore = "needs a CUDA device"]
fn decisions_equal_the_cpus() {
    let (cuda, cpu) = (Cuda::new().unwrap(), Cpu::new());
    let tokens = [5, 8, 2, 9];
    let cases: [&[u32]; 5] = [
        &[8, 2, 9, 4],            // every guess right
        &[8, 3, 9, 4],            // the second wrong
        &[1, 2, 9, 4],            // the first wrong
        &[8, NOT_A_NUMBER, 9, 4], // a pick that isn't a number, read
        &[8, 2, 9, NOT_A_NUMBER], // every guess right, and the next token isn't a number
    ];
    for picks in cases {
        for waited in [false, true] {
            let room = tokens.len() + 2;
            let got = decided(&cuda, picks, &tokens, waited, room);
            assert_eq!(
                got,
                decided(&cpu, picks, &tokens, waited, room),
                "{picks:?}, {waited}"
            );
            let decision = cuda
                .read_decision(&upload_bytes(&cuda, &got[0]), tokens.len(), waited)
                .unwrap();
            assert_eq!(decision, rheon_core::decide(picks, &tokens));
        }
    }
}

fn row_at<B: Picks>(backend: &B, dtype: DType, at_row: u32) -> Vec<u8> {
    let (rows, width) = (3, 5);
    let a = upload(backend, dtype, &pattern(rows * width, 3));
    let b = upload(backend, dtype, &pattern(rows * width, 5));
    let index = upload_bytes(backend, &words(&[7, at_row]));
    let mut out = noise(backend, width * dtype.size_bytes());
    let queue = backend.new_queue().unwrap();
    let mut batch = queue.batch();
    backend
        .add_row_at(&mut batch, dtype, width, [&a, &b], (&index, 1), &mut out)
        .unwrap();
    queue.commit(batch).wait_host().unwrap();
    read(backend, &out)
}

#[test]
#[ignore = "needs a CUDA device"]
fn rows_by_index_equal_the_cpus() {
    let (cuda, cpu) = (Cuda::new().unwrap(), Cpu::new());
    for dtype in [DType::F32, DType::BF16] {
        // A row, the last, and one past them, which adds the first.
        for at in [1, 2, 3] {
            assert_eq!(
                row_at(&cuda, dtype, at),
                row_at(&cpu, dtype, at),
                "{dtype:?}, {at}"
            );
        }
    }
}

/// Rows wider than tokens can name are refused, before their scores are looked at; the widest that they can name isn't.
#[test]
#[ignore = "needs a CUDA device"]
fn rows_wider_than_tokens_can_name_are_refused() {
    let cuda = Cuda::new().unwrap();
    let scores = upload_bytes(&cuda, &bytes(DType::F32, &[1.0; 4]));
    let mut out = noise(&cuda, 4);
    let queue = cuda.new_queue().unwrap();
    let mut batch = queue.batch();
    let mut refusal =
        |width: usize| match cuda.best_tokens(&mut batch, DType::F32, width, &scores, &mut out) {
            Err(rheon_core::Error::Shape(message)) => message,
            other => panic!("{width}: {other:?}"),
        };
    // Four scores are no row of either width: only the widest is refused for its width.
    assert!(refusal(u32::MAX as usize + 1).contains("tokens"));
    assert!(!refusal(u32::MAX as usize).contains("tokens"));
}
