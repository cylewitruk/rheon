//! What a batch's hold on the memory its commands use costs: batches of small commands, a layer of a token's step, and queues that
//! read one buffer at once. Measurements, in release, printed with a hash of what the last run wrote, read after the timing:
//!
//! ```text
//! cargo nextest run -p rheon-backend-cpu --release --run-ignored only --test grants --no-capture
//! ```

use std::{
    hash::{DefaultHasher, Hash as _, Hasher as _},
    thread,
    time::{Duration, Instant},
};

use rheon_backend_cpu::{Backend, Buffer, Matrix};
use rheon_core::{
    Backend as _, Completion as _, DType, Dense, Queue as _, ReadBack as _, WeightArithmetic,
};
use rheon_layers::base::{Add as _, Linear, NormParams, RmsNorm as _};
use rheon_testing::device::{f32s, seeded_matrix, upload, weights};

/// Times of `runs` runs of `run` (a batch, or all of a case's queues' batches), after `warm` that aren't counted: their p50 and p95.
fn timed(warm: usize, runs: usize, mut run: impl FnMut()) -> (Duration, Duration) {
    for _ in 0..warm {
        run();
    }
    let mut took: Vec<Duration> = (0..runs)
        .map(|_| {
            let start = Instant::now();
            run();
            start.elapsed()
        })
        .collect();
    took.sort_unstable();
    (took[runs / 2], took[runs * 95 / 100])
}

fn hashed(backend: Backend, buffers: &[&Buffer]) -> u64 {
    let mut hasher = DefaultHasher::new();
    for buffer in buffers {
        backend.read_back(buffer).unwrap().hash(&mut hasher);
    }
    hasher.finish()
}

fn report(case: &str, (p50, p95): (Duration, Duration), hash: u64) {
    println!("{case}: p50 {p50:?}, p95 {p95:?}; hash of the outputs {hash:016x}");
}

/// Batches of 32 additions of 64 `f32` values each, into 32 outputs: what a batch costs beside its commands.
#[test]
#[ignore = "a measurement, in release"]
fn batches_of_small_commands() {
    let backend = Backend::new();
    let queue = backend.new_queue().unwrap();
    let (a, b) = (weights(&backend, 64, 1), weights(&backend, 64, 2));
    let mut outs: Vec<Buffer> = (0..32).map(|_| f32s(&backend, 64)).collect();
    let run = || {
        let mut batch = queue.batch();
        for out in &mut outs {
            backend.add(&mut batch, DType::F32, &a, &b, out).unwrap();
        }
        queue.commit(batch).wait_host().unwrap();
    };
    let times = timed(200, 2000, run);
    let hash = hashed(backend, &outs.iter().collect::<Vec<_>>());
    report("32 additions of 64 values", times, hash);
}

/// A layer of one token's step, in `f32`: a norm, a product of 2,048 by 2,048, the residual added, another product and addition.
#[test]
#[ignore = "a measurement, in release"]
fn a_layer_of_a_tokens_step() {
    let backend = Backend::new();
    let queue = backend.new_queue().unwrap();
    let width = 2048;
    let [up, down]: [Matrix; 2] =
        [1, 2].map(|seed| seeded_matrix(&backend, DType::F32, [width, width], seed));
    let norm = upload(&backend, DType::F32, &vec![1.0; width]);
    let x = weights(&backend, width, 3);
    let [mut normed, mut h, mut sum, mut g, mut out] = [(); 5].map(|()| f32s(&backend, width));
    let params = NormParams {
        dtype: DType::F32,
        width,
        eps: 1e-6,
    };
    let stored = WeightArithmetic::Stored;
    let run = || {
        let mut batch = queue.batch();
        backend
            .rms_norm(&mut batch, &params, &norm, &x, &mut normed)
            .unwrap();
        Linear::<Dense>::matmul(
            &backend,
            &mut batch,
            DType::F32,
            stored,
            &up,
            &normed,
            &mut h,
        )
        .unwrap();
        backend
            .add(&mut batch, DType::F32, &x, &h, &mut sum)
            .unwrap();
        Linear::<Dense>::matmul(
            &backend,
            &mut batch,
            DType::F32,
            stored,
            &down,
            &sum,
            &mut g,
        )
        .unwrap();
        backend
            .add(&mut batch, DType::F32, &sum, &g, &mut out)
            .unwrap();
        queue.commit(batch).wait_host().unwrap();
    };
    let times = timed(20, 300, run);
    report("a layer of 2048", times, hashed(backend, &[&out]));
}

/// Four queues, each fed by a thread started for the run, run batches that read the same two buffers and write their own: readers don't
/// wait for each other.
#[test]
#[ignore = "a measurement, in release"]
fn queues_that_read_one_buffer() {
    let backend = Backend::new();
    let width = 1024;
    let shared = weights(&backend, width * 64, 1);
    let bias = weights(&backend, width * 64, 2);
    let queues: Vec<_> = (0..4).map(|_| backend.new_queue().unwrap()).collect();
    let mut outs: Vec<Buffer> = (0..4).map(|_| f32s(&backend, width * 64)).collect();
    let run = || {
        thread::scope(|scope| {
            for (queue, out) in queues.iter().zip(&mut outs) {
                scope.spawn(|| {
                    for _ in 0..50 {
                        let mut batch = queue.batch();
                        for _ in 0..8 {
                            backend
                                .add(&mut batch, DType::F32, &shared, &bias, out)
                                .unwrap();
                        }
                        queue.commit(batch).wait_host().unwrap();
                    }
                });
            }
        });
    };
    let times = timed(3, 30, run);
    let hashes: Vec<u64> = outs.iter().map(|out| hashed(backend, &[out])).collect();
    assert!(hashes.iter().all(|&hash| hash == hashes[0]));
    report(
        "4 queues of 50 batches of 8 additions reading one buffer",
        times,
        hashes[0],
    );
}
