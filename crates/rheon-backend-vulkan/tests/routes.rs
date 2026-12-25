//! Cross-queue reads of changing, mixed-format records and failed loads.

#![cfg(target_os = "linux")]

use std::{assert_matches, sync::Arc};

use rheon_backend_cpu::Backend as Cpu;
use rheon_backend_vulkan::Backend as Gpu;
use rheon_core::{
    Backend as _, BufferWriter as _, CombineOrder, Completion as _, DType, Error, ExpertKey,
    PickId, Picks, Priority, Queue as _, ReadBack, RecordArithmetic, RouteRow, Routing, Slot,
    TensorDesc, WeightArithmetic, prepare::Prepare as _,
};
use rheon_layers::{
    ffn::{PickWeight, SwigluArithmetic, SwigluParams, SwigluRounding},
    moe::{
        ExpertRows, MoeBlock, MoeExperts, MoeRouted, MoeRouter, Normalize, RouterParams,
        RouterWeights, Swiglu, request,
    },
};
use rheon_quant_mlx::{
    Affine,
    testing::experts::{Experts, record, store},
};
use rheon_settings::Layers;
use rheon_testing::{
    device::{upload, upload_bytes},
    values::pattern,
};

/// Two queues read one leased slot. Change its contents and route between pairs of submissions.
fn changing<B: Experts>(backend: &B) -> Vec<Vec<u8>> {
    let params = SwigluParams {
        dtype: DType::BF16,
        hidden: 512,
        intermediate: 256,
        clamp: Some(0.75),
        stacked: false,
        arithmetic: SwigluArithmetic::DEFAULT,
    };
    let arithmetic = RecordArithmetic::from([WeightArithmetic::Fused; 3]);
    let x = upload(backend, DType::BF16, &pattern(4 * params.hidden, 17));
    let queues = [backend.new_queue().unwrap(), backend.new_queue().unwrap()];
    let records = [
        [(32, true, 1), (64, true, 300), (128, false, 300)],
        [(32, true, 1500), (64, false, 300), (128, true, 20)],
    ]
    .into_iter()
    .zip(0..)
    .map(|(formats, id)| record(&params, id, formats))
    .collect::<Vec<_>>();
    let size = records.iter().map(|(_, data)| data.len()).max().unwrap();
    let mut slot = Slot::new(backend, 0, &TensorDesc::new(DType::U8, [size])).unwrap();
    let mut results = Vec::new();
    for count in 0..=17u16 {
        let key = ExpertKey {
            layer: 0,
            expert: count,
        };
        let (layout, data) = &records[usize::from(count % 2)];
        let fill = Slot::assign(&mut slot, key, backend).unwrap();
        let mut pending = Vec::new();
        for (index, queue) in queues.iter().enumerate() {
            let picks: Vec<_> = (0..usize::from(count.max(1)))
                .map(|position| PickId {
                    row: (position * 3 + index) % 4,
                    position,
                })
                .collect();
            let mut out = backend.alloc(&params.rows(picks.len())).unwrap();
            let expert = ExpertRows {
                lease: fill.lease().unwrap(),
                picks,
                weights: vec![],
            };
            let mut batch = queue.batch();
            MoeExperts::<Swiglu, Affine>::moe_experts(
                backend,
                &mut batch,
                &params,
                layout,
                &arithmetic,
                &x,
                vec![expert],
                &mut out,
            )
            .unwrap();
            pending.push((queue.commit(batch), out));
        }

        // Neither the record nor its output may be recycled before the fill resolves.
        assert!(fill.is_leased());
        assert_matches!(
            Slot::assign(&mut slot, key, backend).err(),
            Some(Error::Pinned(_))
        );
        if count == 0 {
            fill.finish(Err(Error::Abandoned));
        } else {
            fill.writer().write(0, data).unwrap();
            fill.finish(Ok(()));
        }
        for (done, out) in pending {
            let outcome = done.wait_host();
            if count == 0 {
                assert!(outcome.is_err());
                assert!(backend.read_back(&out).unwrap().iter().all(|&b| b == 0));
            } else {
                outcome.unwrap();
                results.push(backend.read_back(&out).unwrap());
            }
        }
    }
    results
}

/// Compare every pick with the CPU after reassigning the slot.
#[test]
#[ignore = "needs a Vulkan device"]
fn mixed_records_on_two_queues() {
    let expected = changing(&Cpu::new());
    let gpu = Gpu::new().unwrap();
    assert_eq!(changing(&gpu), expected);

    let mut settings = Layers::new()
        .change("vulkan.min_picks_per_tile=1")
        .unwrap()
        .settings()
        .unwrap();
    let tuning = Gpu::settings(&mut settings, true).unwrap();
    assert_eq!(settings.unread(), [] as [String; 0]);
    let (grouped, ()) = gpu.prepare(&tuning).unwrap();
    assert_eq!(changing(&*grouped), expected);
}

/// Compare resident picks with the tiled path, including repeated experts,
/// both combine orders and an absent but otherwise valid expert ID.
#[test]
#[ignore = "needs a Vulkan device"]
fn resident_and_tiled_agree() {
    let backend = Arc::new(Gpu::new().unwrap());
    for (rounding, weight, palette) in [
        (SwigluRounding::Once, PickWeight::Activation, true),
        (SwigluRounding::Twice, PickWeight::Output, false),
    ] {
        let p = SwigluParams {
            dtype: DType::BF16,
            hidden: 256,
            intermediate: 256,
            clamp: Some(0.75),
            stacked: false,
            arithmetic: SwigluArithmetic { rounding, weight },
        };
        let (store, records) = store(&backend, &p, 2, (32, palette, 17));
        let arithmetic = RecordArithmetic::from([WeightArithmetic::Fused; 3]);
        let x = upload(&*backend, p.dtype, &pattern(2 * p.hidden, 17));
        let queue = backend.new_queue().unwrap();
        for order in [CombineOrder::ExpertId, CombineOrder::Pick] {
            let router = RouterParams {
                dtype: p.dtype,
                hidden: p.hidden,
                experts: 3,
                top: 3,
                normalize: Normalize::Never,
                scale: 1.,
                order,
            };
            let mut route = Routing {
                rows: vec![
                    RouteRow {
                        ids: vec![1, 0, 1],
                        weights: vec![0.75, 0.25, -0.125],
                    },
                    RouteRow {
                        ids: vec![0, 1, 0],
                        weights: vec![0.125, 0.25, 0.625],
                    },
                ],
                order,
            };
            let load = || request(&store, 0, &Picks::all(&route), Priority::Demand).unwrap();
            let mut expected = backend.alloc(&p.rows(2)).unwrap();
            let mut batch = queue.batch();
            MoeBlock::<Swiglu, Affine>::moe_block(
                &*backend,
                &mut batch,
                &p,
                &records,
                &arithmetic,
                &x,
                &route,
                load(),
                &mut expected,
            )
            .unwrap();
            queue.commit(batch).wait_host().unwrap();
            let expected = backend.read_back(&expected).unwrap();
            let leases = load().into_iter().map(|e| e.lease).collect();
            let list = Arc::new(
                MoeRouted::<Swiglu, Affine>::list(&*backend, &p, &records, 3, leases, None)
                    .unwrap(),
            );
            for id in [1, 2, 1] {
                route.rows[0].ids[0] = id;
                let picks = upload_bytes(&*backend, &router.encode(&route.rows).unwrap());
                let mut got = backend.alloc(&p.rows(2)).unwrap();
                let mut batch = queue.batch();
                MoeRouted::<Swiglu, Affine>::moe_routed(
                    &*backend,
                    &mut batch,
                    &p,
                    &list,
                    &arithmetic,
                    &router,
                    &picks,
                    &x,
                    &mut got,
                )
                .unwrap();
                let done = queue.commit(batch).wait_host();
                let actual = backend.read_back(&got).unwrap();
                if id == 2 {
                    assert!(done.is_err());
                    assert!(actual.iter().all(|&b| b == 0));
                } else {
                    done.unwrap();
                    assert!(actual == expected, "{order:?} {weight:?}");
                }
            }
        }
    }
}

/// Sigmoid underflow on every expert leaves a zero numerator and a nonzero divisor.
fn vanishing_scores<B: MoeRouter + ReadBack>(backend: &B) -> Vec<u8> {
    let params = RouterParams {
        dtype: DType::F32,
        hidden: 1,
        experts: 3,
        top: 2,
        normalize: Normalize::Always,
        scale: 1.,
        order: CombineOrder::Pick,
    };
    let weights = RouterWeights {
        matrix: upload(backend, DType::F32, &[-200.; 3]),
        bias: upload(backend, DType::F32, &[0., 1., 1.]),
    };
    let input = upload(backend, DType::F32, &[1.]);
    let mut out = backend.alloc(&params.route(1)).unwrap();
    let queue = backend.new_queue().unwrap();
    let mut batch = queue.batch();
    backend
        .route(&mut batch, &params, &weights, &input, &mut out)
        .unwrap();
    queue.commit(batch).wait_host().unwrap();
    let bytes = backend.read_back(&out).unwrap();
    let route = params.decode(&bytes).unwrap();
    assert_eq!(route.rows[0].ids, [1, 2]);
    assert_eq!(route.rows[0].weights, [0., 0.]);
    bytes
}

#[test]
#[ignore = "needs a Vulkan device"]
fn normalized_zero_scores() {
    assert_eq!(
        vanishing_scores(&Gpu::new().unwrap()),
        vanishing_scores(&Cpu::new())
    );
}
