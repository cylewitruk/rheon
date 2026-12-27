//! Cross-queue reads of changing, mixed-format records and failed loads, in slots of their own and in parts of a block.

#![cfg(target_os = "linux")]

use std::{
    assert_matches,
    sync::{Arc, mpsc},
    thread,
    time::Duration,
};

use rheon_backend_cpu::Backend as Cpu;
use rheon_backend_vulkan::{Backend as Gpu, TilePicks};
use rheon_core::{
    Backend as _, Batch as _, Blocks, BufferWriter as _, CombineOrder, Completion as _, DType,
    DeviceBuffer as _, Error, ExpertKey, PickId, Picks, Priority, Queue as _, ReadBack,
    RecordArithmetic, RouteRow, Routing, Signal as _, Slot, TensorDesc, WeightArithmetic,
    records::COPY_BLOCK,
};
use rheon_devices::Purpose;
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
use rheon_testing::{
    device::{upload, upload_bytes},
    values::pattern,
};

const fn params() -> SwigluParams {
    SwigluParams {
        dtype: DType::BF16,
        hidden: 512,
        intermediate: 256,
        clamp: Some(0.75),
        stacked: false,
        arithmetic: SwigluArithmetic::DEFAULT,
    }
}

/// Two queues read one leased slot, which `slot_of` makes of so many bytes. Change its contents and route between pairs of submissions.
fn changing<B: Experts>(
    backend: &B,
    slot_of: impl FnOnce(&B, usize) -> Arc<Slot<B>>,
) -> Vec<Vec<u8>> {
    let params = params();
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
    let mut slot = slot_of(backend, size);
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

/// A slot by itself.
fn alone<B: Experts>(backend: &B, size: usize) -> Arc<Slot<B>> {
    Slot::new(backend, 0, &TensorDesc::new(DType::U8, [size])).unwrap()
}

/// Reads records at byte `start` of a block, a page of it, between parts that hold other bytes and keep them.
fn within_a_block<B: Experts + Blocks>(backend: &B, start: usize) -> Vec<Vec<u8>> {
    let mut around = Vec::new();
    let got = changing(backend, |backend, size| {
        let end = start + size;
        let next = end.next_multiple_of(COPY_BLOCK);
        let block = backend.block(next + COPY_BLOCK).unwrap();
        for range in [start - COPY_BLOCK..start, next..next + COPY_BLOCK] {
            let mut part = B::take(&block, range).unwrap();
            part.writer().write(0, &[0xa5; COPY_BLOCK]).unwrap();
            around.push(part);
        }
        Slot::over(0, B::take(&block, start..end).unwrap()).unwrap()
    });
    for part in &around {
        assert_eq!(backend.read_back(part).unwrap(), [0xa5; COPY_BLOCK]);
    }
    got
}

/// Compare every pick with the CPU after reassigning the slot.
#[test]
#[ignore = "needs a Vulkan device"]
fn mixed_records_on_two_queues() {
    let expected = changing(&Cpu::new(), alone);
    assert_eq!(within_a_block(&Cpu::new(), COPY_BLOCK), expected);
    let gpu = Gpu::new().unwrap();
    assert_eq!(changing(&gpu, alone), expected);
    assert_eq!(within_a_block(&gpu, COPY_BLOCK), expected);

    gpu.keep_freed(Purpose::Experts.freed_kept());
    let grouped = gpu.with_min_picks_per_tile(TilePicks::new(1).unwrap());
    assert_eq!(changing(&grouped, alone), expected);
    assert_eq!(within_a_block(&grouped, COPY_BLOCK), expected);
}

/// Past 4 GiB of a block, where the device has one so large.
#[test]
#[ignore = "needs a Vulkan device"]
fn records_far_into_a_block() {
    const FAR: usize = 4 << 30;
    let gpu = Gpu::new().unwrap();
    if gpu.largest_block() < FAR + (64 << 20) {
        eprintln!("not checked: no block of more than {}", gpu.largest_block());
        return;
    }
    assert_eq!(within_a_block(&gpu, FAR), changing(&Cpu::new(), alone));
}

/// Reads two experts of a block in one call while the host writes a third, and again once a gate opens; until that has ended nobody is given
/// their bytes. What both calls gave.
fn beside_a_load<B: Experts + Blocks>(backend: &B) -> [Vec<u8>; 2] {
    let params = params();
    let arithmetic = RecordArithmetic::from([WeightArithmetic::Fused; 3]);
    let formats = [(32, true, 1), (64, true, 300), (128, false, 300)];
    let [(layout, one), (_, two)] = [0, 1].map(|id| record(&params, id, formats));
    let x = upload(backend, DType::BF16, &pattern(4 * params.hidden, 17));
    let queue = backend.new_queue().unwrap();

    // Two experts of one layout and other weights, and room for a third.
    assert!(one.len() == two.len() && one != two);
    let each = one.len().next_multiple_of(COPY_BLOCK);
    let block = backend.block(3 * each).unwrap();
    let slots = [(0, &one), (1, &two)].map(|(expert, data)| {
        let start = usize::from(expert) * each;
        let part = B::take(&block, start..start + data.len()).unwrap();
        let mut slot = Slot::over(expert.into(), part).unwrap();
        let fill = Slot::assign(&mut slot, ExpertKey { layer: 0, expert }, backend).unwrap();
        fill.writer().write(0, data).unwrap();
        fill.finish(Ok(()));
        slot
    });
    let call = |batch: &mut B::Batch, out: &mut B::Buffer| {
        let experts = (0..).zip(&slots).map(|(position, slot)| ExpertRows {
            lease: Slot::lease(slot).unwrap(),
            picks: vec![PickId { row: 1, position }],
            weights: vec![],
        });
        let experts = experts.collect();
        MoeExperts::<Swiglu, Affine>::moe_experts(
            backend,
            batch,
            &params,
            &layout,
            &arithmetic,
            &x,
            experts,
            out,
        )
        .unwrap();
    };
    let out = || backend.alloc(&params.rows(2)).unwrap();
    let (mut first, mut second) = (out(), out());

    // The load goes on until the call has ended, or for too long.
    let mut loaded = B::take(&block, 2 * each..3 * each).unwrap();
    let writer = loaded.writer();
    let (begun, begins) = mpsc::channel();
    let (end, ends) = mpsc::channel();
    let waited = thread::scope(|scope| {
        let loading = scope.spawn(move || {
            let mut told = false;
            let fill = |to: &mut [u8]| {
                begun.send(()).unwrap();
                told = ends.recv_timeout(Duration::from_secs(10)).is_ok();
                to.fill(0xa5);
                Ok(())
            };
            writer.write_with(0, each, fill).unwrap();
            told
        });
        begins.recv().unwrap();
        let mut batch = queue.batch();
        call(&mut batch, &mut first);
        queue.commit(batch).wait_host().unwrap();
        // Nobody listens once it has taken too long.
        let _ = end.send(());
        !loading.join().unwrap()
    });
    assert!(!waited, "a call waited for a load beside what it reads");
    assert!(
        backend
            .read_back(&loaded)
            .unwrap()
            .iter()
            .all(|&byte| byte == 0xa5)
    );

    // Their slots go while a call that waits still reads them.
    let (signal, gate) = backend.host_completion().unwrap();
    let mut batch = queue.batch();
    batch.wait(&gate);
    call(&mut batch, &mut second);
    let done = queue.commit(batch);
    drop(slots);
    for start in [0, each] {
        assert_matches!(B::take(&block, start..start + each), Err(Error::Pinned(_)));
    }
    signal.complete(Ok(()));
    done.wait_host().unwrap();
    B::take(&block, 0..2 * each).unwrap();

    [first, second].map(|out| backend.read_back(&out).unwrap())
}

/// Calls read parts of a block beside a load into another, and keep them until they have ended.
#[test]
#[ignore = "needs a Vulkan device"]
fn parts_are_read_beside_a_load_and_kept() {
    let expected = beside_a_load(&Cpu::new());
    assert_eq!(expected[0], expected[1]);
    // Each pick is another expert's.
    let (one, two) = expected[0].split_at(expected[0].len() / 2);
    assert_ne!(one, two);
    assert_eq!(beside_a_load(&Gpu::new().unwrap()), expected);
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

/// A general projection with no picks still checks the destination's device.
#[test]
#[ignore = "needs a Vulkan device"]
fn empty_general_experts_check_the_device() {
    let device = Gpu::new().unwrap();
    let foreign = Gpu::new().unwrap();
    let p = params();
    let (layout, _) = record(&p, 0, [(32, false, 17); 3]);
    let input = upload(&device, p.dtype, &pattern(p.hidden, 17));
    let arithmetic = RecordArithmetic::from([WeightArithmetic::Stored; 3]);
    let mut out = device.alloc(&p.rows(0)).unwrap();
    let mut foreign_out = foreign.alloc(&p.rows(0)).unwrap();
    let queue = device.new_queue().unwrap();
    let mut batch = queue.batch();

    let mut run = |out: &mut _| {
        MoeExperts::<Swiglu, Affine>::moe_experts(
            &device,
            &mut batch,
            &p,
            &layout,
            &arithmetic,
            &input,
            vec![],
            out,
        )
    };
    assert_matches!(run(&mut foreign_out), Err(Error::Contract(_)));
    run(&mut out).unwrap();
    queue.commit(batch).wait_host().unwrap();
}
