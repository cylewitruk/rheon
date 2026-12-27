//! Dense forward operations against the host backend.
#![cfg(target_os = "linux")]

use rheon_backend_cpu::Backend as Cpu;
use rheon_backend_vulkan::{Backend, Projection};
use rheon_core::{
    Backend as _, CacheRows, Completion as _, DType, Dense, DenseMatrix, Error, Queue as _,
    ReadBack, TensorDesc, TensorView, WeightArithmetic, best_token,
};
use rheon_layers::attn::{Attend, AttendParams, Combining, KeyedRows, Weighting, sources::All};
use rheon_layers::base::{BestTokens as _, BiasedLinear, CopyRows, Embedding};
use rheon_testing::{
    contract::feeds,
    device::upload,
    grouped_norms_contract, norms_contract,
    ops::{Pair, attn},
    values::{bytes, pattern},
};
use std::assert_matches;

#[test]
#[ignore = "needs a Vulkan device"]
fn feed_cuts() {
    feeds::check_feeds(&Backend::new().unwrap());
}
norms_contract!(Backend::new().unwrap(), #[ignore="needs a Vulkan device"]);
grouped_norms_contract!(Backend::new().unwrap(), #[ignore="needs a Vulkan device"]);

/// A bad token must fail only its own batch. The next batch consumes validated IDs,
/// then uses the same weight as an output head, without an intervening submission.
fn tied<B: Embedding<Dense> + BiasedLinear<Dense> + ReadBack>(
    device: &B,
    dtype: DType,
    count: usize,
) -> Vec<u8> {
    let weights = bytes(DType::F32, &pattern(5 * 33, 2));
    let view = TensorView::new(TensorDesc::new(DType::F32, [5, 33]), &weights).unwrap();
    let matrix = device
        .matrix(&DenseMatrix::new(view).unwrap().into())
        .unwrap();
    let queue = device.new_queue().unwrap();
    let mut hidden = device.alloc(&TensorDesc::new(dtype, [count, 33])).unwrap();
    let mut logits = device.alloc(&TensorDesc::new(dtype, [count, 5])).unwrap();
    let bias = upload(device, DType::F32, &pattern(5, 7));
    for id in [5u32, 4] {
        let tokens = [id, 2, 0, 1].map(u32::to_le_bytes);
        let ids = device
            .upload(
                &TensorView::new(
                    TensorDesc::new(DType::U32, [count]),
                    &tokens.as_flattened()[..count * 4],
                )
                .unwrap(),
            )
            .unwrap();
        let mut batch = queue.batch();
        device
            .embed(&mut batch, dtype, &matrix, &ids, &mut hidden)
            .unwrap();
        device
            .matmul_biased(
                &mut batch,
                dtype,
                WeightArithmetic::Stored,
                &matrix,
                &bias,
                &hidden,
                &mut logits,
            )
            .unwrap();
        // The same non-square matrix exercises paired transposed products on odd tails.
        device
            .matmul_transposed(
                &mut batch,
                dtype,
                WeightArithmetic::Stored,
                &matrix,
                &logits,
                &mut hidden,
            )
            .unwrap();
        let result = queue.commit(batch).wait_host();
        if id == 5 {
            assert_matches!(result,Err(Error::Upstream(e)) if matches!(*e,Error::Mismatch(_)));
            assert!(device.read_back(&logits).unwrap().iter().all(|&x| x == 0));
        } else {
            result.unwrap();
        }
    }
    [
        device.read_back(&logits).unwrap(),
        device.read_back(&hidden).unwrap(),
    ]
    .concat()
}

#[test]
#[ignore = "needs a Vulkan device"]
fn tied_weights_and_failed_gather() {
    let mut gpu = Backend::inference(0).unwrap();
    let cpu = Cpu::new();
    for dtype in [DType::F32, DType::BF16] {
        for rows in [1, 3, 4] {
            let reference = tied(&cpu, dtype, rows);
            for form in [
                Projection::default(),
                Projection::PairRows,
                Projection::PairColumns,
            ] {
                gpu = gpu.with_projection(form);
                assert_eq!(tied(&gpu, dtype, rows), reference, "{form:?}, {rows} rows");
            }
        }
    }
}

/// A rejected copy must not leave its first range in the batch.
fn copies<B: CopyRows + ReadBack>(device: &B) {
    let x = upload(device, DType::F32, &pattern(9, 4));
    let mut y = device.alloc(&TensorDesc::new(DType::F32, [6])).unwrap();
    let rows = |start| CacheRows {
        buffer: &x,
        start,
        rows: 1,
    };
    let queue = device.new_queue().unwrap();
    let mut batch = queue.batch();
    assert!(
        device
            .copy_rows(&mut batch, 3, &[rows(1), rows(usize::MAX)], &mut y)
            .is_err()
    );
    queue.commit(batch).wait_host().unwrap();
    assert_eq!(device.read_back(&y).unwrap(), vec![0; 24]);
    let mut batch = queue.batch();
    let ranges = [7, 1, 2, 11, 0, 5, 6, 3].map(rows);
    device.copy_rows(&mut batch, 3, &ranges, &mut y).unwrap();
    queue.commit(batch).wait_host().unwrap();
    let bytes = device.read_back(&x).unwrap();
    let expected = ranges
        .iter()
        .flat_map(|r| &bytes[3 * r.start..3 * r.start + 3])
        .copied()
        .collect::<Vec<_>>();
    assert_eq!(device.read_back(&y).unwrap(), expected);
}

#[test]
#[ignore = "needs a Vulkan device"]
fn unaligned_copies() {
    copies(&Cpu::new());
    copies(&Backend::new().unwrap());
}

/// The same activations exercise windows, cache segments, score transforms and sinks.
#[test]
#[ignore = "needs a Vulkan device"]
fn attention_and_rotations() {
    let pair = Pair {
        device: Backend::new().unwrap(),
        cpu: Cpu::new(),
    };
    attn::rotations_of_every_kind_are_the_cpus(&pair);
    attn::rotations_equal_the_cpus(&pair);
    attn::a_rows_rotation_does_not_depend_on_the_others(&pair);
    attn::reads_equal_the_cpus(&pair);
}

#[test]
#[ignore = "needs a Vulkan device"]
fn greedy_ties_and_nan() {
    let device = Backend::new().unwrap();
    let scores = [
        -2.,
        3.,
        3.,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
        4.,
        f32::NAN,
        5.,
    ];
    let expected = scores
        .as_chunks::<3>()
        .0
        .iter()
        .flat_map(|row| best_token(row.iter().copied()).to_le_bytes())
        .collect::<Vec<_>>();
    for dtype in [DType::BF16, DType::F32] {
        let x = upload(&device, dtype, &scores);
        let mut out = device.alloc(&TensorDesc::new(DType::U32, [3])).unwrap();
        let queue = device.new_queue().unwrap();
        let mut batch = queue.batch();
        device
            .best_tokens(&mut batch, dtype, 3, &x, &mut out)
            .unwrap();
        queue.commit(batch).wait_host().unwrap();
        assert_eq!(device.read_back(&out).unwrap(), expected);
    }
}

/// Finite weighted means cannot exceed the largest finite value. Actual infinities survive.
fn extremes<B: Attend<All> + ReadBack>(device: &B) {
    let dtype = DType::F32;
    let params = AttendParams {
        dtype,
        heads: 1,
        key_heads: 1,
        key: 1,
        value: 4,
        scale: 1.,
    };
    let query = upload(device, dtype, &[1.]);
    let keys = upload(device, dtype, &[0.; 3]);
    let row = [f32::MAX, -f32::MAX, f32::INFINITY, f32::NEG_INFINITY];
    let values = upload(device, dtype, &row.repeat(3));
    let span = |buffer| CacheRows {
        buffer,
        start: 0,
        rows: 3,
    };
    let sources = [KeyedRows {
        start: 2,
        rows: 1,
        first: 0,
        keys: vec![span(&keys)],
        values: vec![span(&values)],
    }];
    let combining = Combining {
        steps: vec![],
        sink: None,
        weighting: Weighting::Wide,
    };
    let mut out = device.alloc(&TensorDesc::new(dtype, [4])).unwrap();
    let queue = device.new_queue().unwrap();
    let mut batch = queue.batch();
    Attend::<All>::attend(
        device,
        &mut batch,
        &params,
        &(),
        &combining,
        &query,
        &sources,
        &mut out,
    )
    .unwrap();
    queue.commit(batch).wait_host().unwrap();
    assert_eq!(device.read_back(&out).unwrap(), bytes(dtype, &row));
}

#[test]
#[ignore = "needs a Vulkan device"]
fn extreme_attention_values() {
    extremes(&Cpu::new());
    extremes(&Backend::new().unwrap());
}

/// An empty copy still checks its destination's device.
#[test]
#[ignore = "needs a Vulkan device"]
fn empty_copy_checks_the_device() {
    let device = Backend::new().unwrap();
    let foreign = Backend::new().unwrap();
    let desc = TensorDesc::new(DType::F32, [0]);
    let mut out = device.alloc(&desc).unwrap();
    let mut foreign_out = foreign.alloc(&desc).unwrap();
    let queue = device.new_queue().unwrap();
    let mut batch = queue.batch();

    assert_matches!(
        device.copy_rows(&mut batch, 4, &[], &mut foreign_out),
        Err(Error::Contract(_))
    );
    device.copy_rows(&mut batch, 4, &[], &mut out).unwrap();
    queue.commit(batch).wait_host().unwrap();
}
