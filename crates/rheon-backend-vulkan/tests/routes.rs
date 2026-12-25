//! Cross-queue reads of changing, mixed-format records and failed loads.

#![cfg(target_os = "linux")]

use std::assert_matches;

use rheon_backend_cpu::Backend as Cpu;
use rheon_backend_vulkan::Backend as Gpu;
use rheon_core::{
    BufferWriter as _, Completion as _, DType, Error, ExpertKey, PickId, Queue as _,
    RecordArithmetic, Slot, TensorDesc, WeightArithmetic, prepare::Prepare as _,
};
use rheon_layers::{
    ffn::{SwigluArithmetic, SwigluParams},
    moe::{ExpertRows, MoeExperts, Swiglu},
};
use rheon_quant_mlx::{
    Affine,
    testing::experts::{Experts, record},
};
use rheon_settings::Layers;
use rheon_testing::{device::upload, values::pattern};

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
