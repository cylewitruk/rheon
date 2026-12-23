//! An index of weighted heads and its picks against the CPU's bytes.

use common::pair;
use rheon_testing::index_ops;

mod common;

index_ops!(pair(), #[ignore = "needs a CUDA device"]);

rheon_testing::index_lanes_ops!(pair(), #[ignore = "needs a CUDA device"]);

mod reference {
    use rheon_backend_cpu::Backend;
    use rheon_testing::ops::Pair;
    rheon_testing::index_lanes_ops!(Pair {
        device: Backend::new(),
        cpu: Backend::new()
    });
}
