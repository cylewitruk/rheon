//! Picks chosen on the GPU, against the CPU's, which is the host chooser: the same picks.

use common::pair;
use rheon_core::DType;
use rheon_testing::{
    choose_ops,
    ops::choose::{BASES, choice, sampled},
};

mod common;

choose_ops!(pair(), #[ignore = "needs a CUDA device"]);

/// Subnormals, which this device keeps: the CPU's picks.
#[test]
#[ignore = "needs a CUDA device"]
fn subnormals_are_chosen_as_the_cpu_chooses() {
    let pair = pair();
    for (row, chooser) in [
        (vec![0.0, f32::from_bits(1)], sampled(1.0, 1, 1.0, 0.0, 1)),
        (vec![0.0, -1e-30], sampled(1e10, 2, 1.0, 0.0, 2)),
    ] {
        let (width, how) = (row.len(), (&chooser, &[][..], BASES[1]));
        assert_eq!(
            choice(&pair.device, &row, width, DType::F32, how),
            choice(&pair.cpu, &row, width, DType::F32, how),
            "{row:?}, {chooser:?}"
        );
    }
}
