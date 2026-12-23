//! Rotation, gated pools, and reading keys and values, against the CPU's; and rows that don't depend on the others, on the device.

use common::pair;
use rheon_testing::{attn_close_ops, attn_ops};

mod common;

attn_ops!(pair(), #[ignore = "needs a CUDA device"]);
attn_close_ops!(pair(), #[ignore = "needs a CUDA device"]);

// The ordinary candidate shares the picked read's weight kernel. Exercise both
// ordinary masks, all score steps and sinks through the public contract.
mod ordinary {
    use rheon_backend_cpu::Backend as Cpu;
    use rheon_backend_cuda::Candidate;
    use rheon_testing::ops::Pair;

    use super::pair;

    rheon_testing::tests_on! {
        [#[ignore="needs a CUDA device"]] {
            let mut pair=pair();
            pair.device=pair.device.with_candidate(Candidate::Attention);
            pair
        }, [rheon_testing::ops::attn]:
        reads_equal_the_cpus,
    }

    #[test]
    fn reference() {
        rheon_testing::ops::attn::reads_equal_the_cpus(&Pair {
            device: Cpu::new(),
            cpu: Cpu::new(),
        });
    }
}
