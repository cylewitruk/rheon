//! Metal training against the CPU.
#![cfg(target_os = "macos")]
mod both;
use rheon_testing::backward_ops;
backward_ops!(both::pair());

#[cfg(feature = "quant-mlx")]
#[test]
fn affine_and_paletted_gradients() {
    rheon_quant_mlx::testing::affine::gradients(&both::pair());
}

#[cfg(feature = "quant-mlx")]
#[test]
fn dense_backward_rejects_affine_weights() {
    use std::assert_matches;

    use rheon_core::{DType, Dense, Error, WeightArithmetic};
    use rheon_layers::base::{Contribution, Linear, LinearBack};
    use rheon_quant_mlx::{Affine, testing::affine::Host};
    use rheon_testing::device::{f32s, run};

    let device = both::pair().device;
    let host = Host::new([4, 64], (4, 32), DType::BF16, (11, 2));
    let matrix = Linear::<Affine>::matrix(&device, &host.tensors(false)).unwrap();
    let dy = f32s(&device, 4);
    let mut dx = f32s(&device, 64);
    let rejected = run(&device, |batch| {
        LinearBack::<Dense>::linear_back(
            &device,
            batch,
            DType::F32,
            WeightArithmetic::Stored,
            &matrix,
            &dy,
            Contribution::written(&mut dx),
        )
    })
    .unwrap_err();
    assert_matches!(rejected.primary(), Error::Capability(_));
}
