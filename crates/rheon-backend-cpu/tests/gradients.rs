//! Exercise the shared fixtures even on hosts without a GPU.
use rheon_backend_cpu::Backend;
use rheon_testing::{backward_ops, ops::Pair};
backward_ops!(Pair {
    device: Backend::new(),
    cpu: Backend::new()
});

#[cfg(feature = "quant-mlx")]
#[test]
fn affine_and_paletted_gradients() {
    rheon_quant_mlx::testing::affine::gradients(&Pair {
        device: Backend::new(),
        cpu: Backend::new(),
    });
}
