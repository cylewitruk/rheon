//! N-gram ids and keyed gates, against the CPU's.

use common::pair;
use rheon_testing::{keyed_gate_ops, ngram_ids_ops};

mod common;

ngram_ids_ops!(pair(), #[ignore = "needs a CUDA device"]);
keyed_gate_ops!(pair(), #[ignore = "needs a CUDA device"]);

rheon_testing::short_conv_ops!(pair(), #[ignore = "needs a CUDA device"]);
rheon_testing::stream_gate_ops!(pair(), #[ignore = "needs a CUDA device"]);

mod reference {
    use rheon_backend_cpu::Backend;
    use rheon_testing::ops::Pair;
    rheon_testing::short_conv_ops!(Pair {
        device: Backend::new(),
        cpu: Backend::new()
    });
    rheon_testing::stream_gate_ops!(Pair {
        device: Backend::new(),
        cpu: Backend::new()
    });
}
