//! Dense products with a bias, as `ExactLinear<Dense>` claims them: a row's bytes the same alone as among others.

#![cfg(target_os = "macos")]

use rheon_backend_metal::Backend;
use rheon_core::{DType, Dense, TensorDesc, WeightArithmetic};
use rheon_layers::base::BiasedLinear;
use rheon_testing::{
    device::{matrix, output, shaped, upload},
    values::around,
};

/// The bytes of rows `x` times a made-up matrix of `[outputs, inputs]`, a bias added.
fn biased(backend: &Backend, dtype: DType, [outputs, inputs]: [usize; 2], x: &[f32]) -> Vec<u8> {
    let most = 2.0 / f32::from(u16::try_from(inputs).unwrap()).sqrt();
    let weights = matrix(
        backend,
        dtype,
        [outputs, inputs],
        &around(outputs * inputs, 3, most),
    );
    let bias = upload(backend, DType::F32, &around(outputs, 7, 0.5));
    let rows = x.len() / inputs;
    let x = shaped(backend, dtype, &[rows, inputs], x);
    output(
        backend,
        &TensorDesc::new(dtype, [rows, outputs]),
        |batch, out| {
            let stored = WeightArithmetic::Stored;
            BiasedLinear::<Dense>::matmul_biased(
                backend, batch, dtype, stored, &weights, &bias, &x, out,
            )
        },
    )
    .unwrap()
}

#[test]
fn a_rows_biased_product_is_the_same_alone_and_among_others() {
    let backend = Backend::new().unwrap();
    for dtype in [DType::F32, DType::BF16] {
        // Widths of 8s, and one past a step of the products.
        for shape in [[5, 64], [33, 2112]] {
            let inputs = shape[1];
            let x = around(9 * inputs, 9, 1.0);
            let together = biased(&backend, dtype, shape, &x);
            let alone: Vec<u8> = (x.chunks_exact(inputs))
                .flat_map(|row| biased(&backend, dtype, shape, row))
                .collect();
            assert_eq!(together, alone, "{dtype:?}, {shape:?}");
        }
    }
}
