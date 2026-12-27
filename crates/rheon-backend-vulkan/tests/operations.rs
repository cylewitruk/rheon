//! The same layer contracts used by the reference and other device backends.
#![cfg(target_os = "linux")]

use rheon_backend_cpu::Backend as Cpu;
use rheon_backend_vulkan::Backend;
use rheon_core::{Completion as _, DType, Queue as _, ReadBack, TensorDesc};
use rheon_layers::attn::{BlockOrder, PickBest, PickParams};
use rheon_testing::{
    contract::picked,
    device::{upload, upload_bytes},
    ops::Pair,
};

/// Compare the device with the CPU using identical inputs.
fn pair() -> Pair<Backend, Cpu> {
    Pair {
        device: Backend::new().unwrap(),
        cpu: Cpu::new(),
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
