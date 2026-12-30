//! The same layer contracts used by the reference and other device backends.
#![cfg(target_os = "linux")]

use half::bf16;
use rheon_backend_cpu::Backend as Cpu;
use rheon_backend_vulkan::{Backend, Projection};
use rheon_core::{Completion as _, DType, Dense, Queue as _, ReadBack, TensorDesc};
use rheon_layers::{
    attn::{BlockOrder, PickBest, PickParams},
    base::{
        AddAt, AddTerm, Contribution, Keep, LowRank, Stacked, TokenStats as _, TokenStatsBack as _,
        load,
    },
    ffn::{
        FeedForward, SwigluArithmetic, SwigluBack as _, SwigluParams, SwigluRounding,
        SwigluWeights, scalar,
    },
};
use rheon_testing::{
    contract::picked,
    device::{self, upload, upload_bytes},
    ops::{Pair, backward},
    values,
};

/// Compare the device with the CPU using identical inputs.
fn pair() -> Pair<Backend, Cpu> {
    Pair {
        device: Backend::new().unwrap(),
        cpu: Cpu::new(),
    }
}

rheon_testing::backward_ops!(pair(), #[ignore = "needs a Vulkan device"]);

#[test]
#[ignore = "needs a Vulkan device"]
fn affine_and_paletted_gradients() {
    rheon_quant_mlx::testing::affine::gradients(&pair());
}

/// Add FP32 terms to rounded base values.
fn added<B: AddTerm + ReadBack>(
    backend: &B,
    dtype: DType,
    before: &[f32],
    terms: &[f32],
) -> Vec<u8> {
    let mut out = upload(backend, dtype, before);
    let terms = upload(backend, DType::F32, terms);
    device::run(backend, |batch| {
        backend.add_term(batch, dtype, &terms, &mut out)
    })
    .unwrap();
    device::read_bytes(backend, &out)
}

#[test]
#[ignore = "needs a Vulkan device"]
fn adapter_addition_preserves_zero_and_rounds_once() {
    let pair = pair();
    let before = [
        0.,
        -0.,
        -0.,
        1.,
        -1.,
        1.,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::MIN_POSITIVE / 2.,
        -f32::MIN_POSITIVE / 2.,
    ];
    let terms = [-0., 0., -0., 0.00391, 0.00391, -0.999, 0., -0., 0., -0., 0.];

    for dtype in values::TYPES {
        values::within_steps(
            dtype,
            &added(&pair.device, dtype, &before, &terms),
            &added(&pair.cpu, dtype, &before, &terms),
            0,
            "adapter addition",
        );
    }
}

/// Nonzero terms must preserve subnormal inputs and results on a strict device.
#[test]
#[ignore = "needs a Vulkan device with f32 denormal preservation"]
fn subnormal_adapter_addition() {
    let pair = pair();
    let tiny = f32::MIN_POSITIVE / 4.;
    let before = [tiny, -tiny, 4. * tiny];
    let terms = [tiny, -tiny, -tiny];

    for dtype in values::TYPES {
        assert_eq!(
            added(&pair.device, dtype, &before, &terms),
            added(&pair.cpu, dtype, &before, &terms)
        );
    }
}

/// Stacked adapters can reuse their two input projections during backward.
#[test]
#[ignore = "needs a Vulkan device"]
fn stacked_feed_keeps_requested_projections() {
    let b = Backend::new().unwrap();
    for dtype in values::TYPES {
        let params = SwigluParams {
            dtype,
            hidden: 2,
            intermediate: 3,
            clamp: None,
            stacked: false,
            arithmetic: SwigluArithmetic::DEFAULT,
        };
        let weights = SwigluWeights {
            gate: device::seeded_matrix(&b, dtype, [3, 2], 1),
            up: device::seeded_matrix(&b, dtype, [3, 2], 2),
            down: device::seeded_matrix(&b, dtype, [2, 3], 3),
        };
        let gate = device::low_rank(&b, &[1., 0.], &[1.; 3], 1, 1.);
        let up = device::low_rank(&b, &[0., 1.], &[1.; 3], 1, 1.);
        let terms = SwigluWeights {
            gate: Some((&gate, AddAt::Rounded)),
            up: Some((&up, AddAt::Rounded)),
            down: None,
        };
        let x = upload(&b, dtype, &[1., 2., 3., 4.]);
        let mut keep = Keep::wanting(["gate".to_owned(), "up".to_owned()]);
        let arithmetic = SwigluWeights::default();
        let got = device::output(&b, &params.rows(2), |batch, out| {
            FeedForward::<Dense>::feed_forward_kept::<Stacked<LowRank>>(
                &b,
                batch,
                &params,
                &weights,
                &arithmetic,
                &terms,
                &x,
                (out, &mut keep),
            )
        })
        .unwrap();
        let plain = device::output(&b, &params.rows(2), |batch, out| {
            FeedForward::<Dense>::feed_forward_with::<Stacked<LowRank>>(
                &b,
                batch,
                &params,
                &weights,
                &arithmetic,
                &terms,
                &x,
                out,
            )
        })
        .unwrap();

        assert_eq!(got, plain);
        for (name, expected) in [("gate", [1., 3.]), ("up", [2., 4.])] {
            let h = keep.get(name).unwrap();
            assert_eq!(
                device::read_bytes(&b, h),
                values::bytes(DType::F32, &expected)
            );
        }
    }
}

/// Check transposed reads across the odd row and column tails of both pair schedules.
#[test]
#[ignore = "needs a Vulkan device"]
fn paired_projections_fold_in_order() {
    for projection in [Projection::PairRows, Projection::PairColumns] {
        let mut pair = pair();
        pair.device = pair.device.with_projection(projection);
        backward::products_fold_in_order(&pair);
    }
}

/// Unit incoming gradients expose the forward SiLU factor for ordinary BF16 cases.
#[test]
#[ignore = "needs a Vulkan device"]
fn swiglu_up_gradient_uses_forward_table() {
    check_up_gradient(false);
}

/// Check the remaining BF16 gates, including normal gates whose SiLU is subnormal.
#[test]
#[ignore = "needs a Vulkan device with f32 denormal preservation"]
fn subnormal_swiglu_up_gradient() {
    check_up_gradient(true);
}

/// Partition all BF16 patterns before comparing both rounding modes exactly.
fn check_up_gradient(subnormal: bool) {
    let backend = Backend::new().unwrap();
    let (bits, factors): (Vec<_>, Vec<_>) = (0..=u16::MAX)
        .filter_map(|bits| {
            let gate = bf16::from_bits(bits).to_f32();
            let factor = scalar::silu(gate);
            let needs_preservation = gate.is_subnormal() || factor.is_subnormal();
            (needs_preservation == subnormal).then_some((bits.to_le_bytes(), factor))
        })
        .unzip();
    assert_ne!(bits.len(), 0, "empty BF16 gate partition");

    let gates = upload_bytes(&backend, bits.as_flattened());
    let up = upload(&backend, DType::BF16, &vec![1.; bits.len()]);
    let dy = upload(&backend, DType::F32, &vec![1.; bits.len()]);
    let mut dg = device::f32s(&backend, bits.len());
    let mut du = device::f32s(&backend, bits.len());

    for rounding in [SwigluRounding::Once, SwigluRounding::Twice] {
        let params = SwigluParams {
            dtype: DType::BF16,
            hidden: 1,
            intermediate: bits.len(),
            clamp: None,
            stacked: false,
            arithmetic: SwigluArithmetic {
                rounding,
                ..SwigluArithmetic::DEFAULT
            },
        };
        device::run(&backend, |batch| {
            backend.swiglu_back(
                batch,
                &params,
                [&gates, &up],
                &dy,
                [
                    Contribution::written(&mut dg),
                    Contribution::written(&mut du),
                ],
            )
        })
        .unwrap();

        let expected: Vec<_> = factors
            .iter()
            .map(|&s| match rounding {
                SwigluRounding::Once => s,
                SwigluRounding::Twice => bf16::from_f32(s).to_f32(),
            })
            .collect();
        values::within_steps(
            DType::F32,
            &device::read_bytes(&backend, &du),
            &values::bytes(DType::F32, &expected),
            0,
            &format!("BF16 dUp, {rounding:?}"),
        );
    }
}

/// Zero seeds suppress nonfinite logits. A zero contribution still adds to negative zero.
#[test]
#[ignore = "needs a Vulkan device"]
fn masked_logits_contribute_positive_zero() {
    let backend = Backend::new().unwrap();
    let ids = load::u32s(&backend, &[1]).unwrap();
    let seeds = upload(&backend, DType::F32, &[0., -0.]);
    for dtype in values::TYPES {
        let scores = upload(
            &backend,
            dtype,
            &[f32::NAN, f32::INFINITY, f32::NEG_INFINITY],
        );
        let mut sum = upload(&backend, DType::F32, &[-0., -2., 3.]);
        let mut first = upload(&backend, DType::F32, &[1.; 3]);
        device::run(&backend, |batch| {
            for dst in [
                Contribution::written(&mut first),
                Contribution::added(&mut sum),
            ] {
                backend.token_stats_back(batch, dtype, 3, [&scores, &ids], &seeds, dst)?;
            }
            Ok(())
        })
        .unwrap();

        assert_eq!(
            device::read_bytes(&backend, &first),
            values::bytes(DType::F32, &[0.; 3])
        );
        assert_eq!(
            device::read_bytes(&backend, &sum),
            values::bytes(DType::F32, &[0., -2., 3.])
        );
    }
}

/// Exercise logarithms near one and across powers of two without any exp approximation error.
#[test]
#[ignore = "needs a Vulkan device"]
fn token_stats_at_normalizer_boundaries() {
    let backend = Backend::new().unwrap();
    let target = load::u32s(&backend, &[0]).unwrap();
    for width in [1, 2, 3, 31, 32, 33, 65535, 65536, 65537] {
        let scores = device::f32s(&backend, width);
        let mut stats = device::f32s(&backend, 2);
        device::run(&backend, |batch| {
            backend.token_stats(batch, DType::F32, width, [&scores, &target], &mut stats)
        })
        .unwrap();

        #[expect(
            clippy::cast_precision_loss,
            reason = "fixture widths fit exactly in f32"
        )]
        let expected = (width as f32).ln();
        values::within_steps(
            DType::F32,
            &device::read_bytes(&backend, &stats),
            &values::bytes(DType::F32, &[0.0 - expected, expected]),
            2,
            &format!("normalizer {width}"),
        );
    }
}

rheon_testing::blocks_ops!(pair(), #[ignore = "needs a Vulkan device"]);
rheon_testing::other_blocks_ops!(pair(), #[ignore = "needs a Vulkan device"]);
rheon_testing::ngram_ids_ops!(pair(), #[ignore = "needs a Vulkan device"]);
rheon_testing::keyed_gate_ops!(pair(), #[ignore = "needs a Vulkan device"]);
rheon_testing::short_conv_ops!(pair(), #[ignore = "needs a Vulkan device"]);
rheon_testing::stream_gate_ops!(pair(), #[ignore = "needs a Vulkan device"]);
rheon_testing::index_ops!(pair(), #[ignore = "needs a Vulkan device"]);
rheon_testing::index_lanes_ops!(pair(), #[ignore = "needs a Vulkan device"]);
rheon_testing::tests_on! {
    [#[ignore = "needs a Vulkan device"]] pair(), [rheon_testing::ops::residual]:
    check_group_rows,
}
rheon_testing::residual_checks!(pair(), #[ignore = "needs a Vulkan device"]);
rheon_testing::residual_close_ops!(pair(), #[ignore = "needs a Vulkan device"]);

rheon_testing::tests_on! {
    [#[ignore = "needs a Vulkan device"]] Backend::new().unwrap(), [picked]:
    wrong_picks_fail_their_batch,
    a_call_reads_its_rows_of_buffers_of_all,
    latent_rows_that_pick_nothing_read_zeros,
    latent_reads_refuse_what_they_cant_read,
    calls_past_their_buffers_are_refused,
    wide_ranges_read_as_their_places_listed,
    latent_ranges_read_as_their_places_listed,
    mixed_sources_read_ranges_as_listed,
    mixed_sources_in_blocks_read_ranges_as_listed,
    wrong_ranges_are_refused,
    an_oversized_row_is_read_or_refused,
}

/// Three long rows exceed the combined scratch target. The partial final
/// tile must still read global score, mask and count rows and write global IDs.
fn long_rows<B: PickBest + ReadBack>(backend: &B) -> Vec<u8> {
    let places = (1 << 20) + 1;
    let params = PickParams {
        places,
        keep: 64,
        order: BlockOrder::ByPlace,
    };
    let mut scores = vec![0.; 3 * places];
    let mut mask = vec![1u8; 3 * places];
    for row in 0..3 {
        scores[row * places + 90 + row] = 1.;
        mask[row * places + row] = 0;
    }
    let values = upload(backend, DType::F32, &scores);
    let counts = upload_bytes(
        backend,
        [91u32, 92, 93].map(u32::to_le_bytes).as_flattened(),
    );
    let allowed = upload_bytes(backend, &mask);
    let mut out = backend
        .alloc(&TensorDesc::new(DType::U32, [3, 64]))
        .unwrap();
    let queue = backend.new_queue().unwrap();
    let mut batch = queue.batch();
    backend
        .pick_best(
            &mut batch,
            &params,
            &values,
            &counts,
            Some(&allowed),
            &mut out,
        )
        .unwrap();
    queue.commit(batch).wait_host().unwrap();
    backend.read_back(&out).unwrap()
}

#[test]
#[ignore = "needs a Vulkan device"]
fn selection_reuses_scratch_across_rows() {
    assert_eq!(long_rows(&Backend::new().unwrap()), long_rows(&Cpu::new()));
}
