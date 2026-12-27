//! CUDA training against the CPU.
mod common;
use rheon_testing::backward_ops;
backward_ops!(common::pair(), #[ignore = "needs a CUDA device"]);

#[cfg(feature = "quant-mlx")]
#[test]
#[ignore = "needs a CUDA device"]
fn affine_and_paletted_gradients() {
    rheon_quant_mlx::testing::affine::gradients(&common::pair());
}

#[test]
#[ignore = "needs a CUDA device"]
fn warp_rms_gradient_uses_forward_inverse() {
    let mut pair = common::pair();
    pair.device = pair
        .device
        .with_candidate(rheon_backend_cuda::Candidate::Reductions);
    rheon_testing::ops::backward::rms_gradient_uses_forward_inverse(&pair);
}
