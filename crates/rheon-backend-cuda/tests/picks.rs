//! Best tokens against the CPU backend: the same bytes.

use rheon_backend_cuda::OperandError;
use rheon_core::{
    Backend as _, Completion as _, DType, Error, NOT_A_NUMBER, Queue as _, ReadBack,
    tensor::TensorError,
};
use rheon_layers::base::BestTokens;
use rheon_testing::{
    cause,
    device::{noise, read_bytes as read, upload_bytes},
    values::{bytes, pattern},
};
use std::assert_matches;

type Cpu = rheon_backend_cpu::Backend;
type Cuda = rheon_backend_cuda::Backend;

trait Picks: BestTokens + ReadBack {}

impl<B: BestTokens + ReadBack> Picks for B {}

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

/// Rows wider than tokens can name are refused, before their scores are looked at; the widest that they can name isn't.
#[test]
#[ignore = "needs a CUDA device"]
fn rows_wider_than_tokens_can_name_are_refused() {
    let cuda = Cuda::new().unwrap();
    let scores = upload_bytes(&cuda, &bytes(DType::F32, &[1.0; 4]));
    let mut out = noise(&cuda, 4);
    let queue = cuda.new_queue().unwrap();
    let mut batch = queue.batch();
    let mut refusal = |width| {
        let error = cuda
            .best_tokens(&mut batch, DType::F32, width, &scores, &mut out)
            .unwrap_err();
        assert_matches!(&error, Error::Mismatch(_));
        error
    };

    let limit = u32::MAX as usize;
    assert_matches!(
        cause::<OperandError>(&refusal(limit + 1)),
        OperandError::Tokens { width } if *width == limit + 1
    );
    assert_matches!(cause::<TensorError>(&refusal(limit)), TensorError::IncompleteRows{width,..} if *width == limit);
}
