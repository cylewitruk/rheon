//! MLX affine layout: agreement with MLX, packing order and validation.

use std::assert_matches;

use rheon_core::{DType, Error, TensorDesc, TensorView};
use rheon_quant_mlx::{AffineParams, AffineWeight};
use rheon_weights_safetensors::Safetensors;

fn params(bits: u8, group_size: usize) -> AffineParams {
    AffineParams::new(bits, group_size).unwrap()
}

/// An owned tensor.
struct Tensor(TensorDesc, Vec<u8>);

impl Tensor {
    fn u32(shape: &[usize], words: &[u32]) -> Self {
        let bytes = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        Self(TensorDesc::new(DType::U32, shape), bytes)
    }

    fn f32(shape: &[usize], values: &[f32]) -> Self {
        let bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        Self(TensorDesc::new(DType::F32, shape), bytes)
    }

    fn view(&self) -> TensorView<'_> {
        TensorView::new(self.0.clone(), &self.1).unwrap()
    }
}

/// One row of one group whose quantized values are packed in `words`, with scale 1 and bias 0.
fn unpacked(bits: u8, words: &[u32]) -> Vec<f32> {
    let weight = Tensor::u32(&[1, words.len()], words);
    let (scales, biases) = (Tensor::f32(&[1, 1], &[1.0]), Tensor::f32(&[1, 1], &[0.0]));
    AffineWeight::new(
        &weight.view(),
        &scales.view(),
        &biases.view(),
        params(bits, 32),
    )
    .unwrap()
    .dequantize()
}

/// The error from building a matrix of these shapes with 4 bits and group size 64.
fn rejected(weight: &Tensor, scales: &Tensor, biases: &Tensor) -> Error {
    AffineWeight::new(
        &weight.view(),
        &scales.view(),
        &biases.view(),
        params(4, 64),
    )
    .unwrap_err()
}

#[track_caller]
fn assert_close(got: &[f32], want: &[f32], tolerance: f32) {
    assert_eq!(got.len(), want.len());
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= tolerance * w.abs().max(1.0),
            "element {i}: {g} instead of {w}"
        );
    }
}

/// Values MLX computed; see `fixtures/generate.py`.
#[test]
fn stacked_experts_agree_with_mlx() {
    let file =
        Safetensors::parse(include_bytes!("fixtures/mlx_affine.safetensors").as_slice()).unwrap();
    let get = |name| file.get(name).unwrap();
    let x = get("x").to_f32s().unwrap();
    let products: Vec<_> = (0..2)
        .map(|expert| {
            let weight = AffineWeight::expert(
                &get("weight"),
                &get("scales"),
                &get("biases"),
                params(4, 64),
                expert,
            )
            .unwrap();
            assert_eq!((weight.rows(), weight.cols()), (4, 128));
            let dense = get("dense").index(expert).unwrap().to_f32s().unwrap();
            assert_close(&weight.dequantize(), &dense, 1e-6);
            let product = get("products").index(expert).unwrap().to_f32s().unwrap();
            assert_close(&weight.matvec(&x).unwrap(), &product, 1e-5);
            product
        })
        .collect();
    assert_ne!(products[0], products[1]);

    let third = AffineWeight::expert(
        &get("weight"),
        &get("scales"),
        &get("biases"),
        params(4, 64),
        2,
    );
    assert_matches!(third, Err(Error::Shape(_)));
}

#[test]
fn stacks_of_different_sizes_are_rejected_for_every_expert() {
    let weight = Tensor::u32(&[2, 1, 8], &[0; 16]);
    let one = Tensor::f32(&[1, 1, 1], &[1.0]);
    let two = Tensor::f32(&[2, 1, 1], &[1.0; 2]);
    let expert = |scales: &Tensor, biases: &Tensor| {
        AffineWeight::expert(
            &weight.view(),
            &scales.view(),
            &biases.view(),
            params(4, 64),
            0,
        )
    };
    expert(&two, &two).unwrap();
    assert_matches!(expert(&one, &two), Err(Error::Shape(_)));
    assert_matches!(expert(&two, &one), Err(Error::Shape(_)));
}

#[test]
fn values_pack_low_bits_first() {
    let mut words = [0; 8];
    words[0] = 0x0403_0201;
    assert_eq!(unpacked(8, &words)[..5], [1.0, 2.0, 3.0, 4.0, 0.0]);
    assert_eq!(
        unpacked(4, &[0x8765_4321, 9, 0, 0])[..9],
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]
    );
    assert_eq!(
        unpacked(2, &[0b11_10_01_00, 0])[..5],
        [0.0, 1.0, 2.0, 3.0, 0.0]
    );
    assert_eq!(unpacked(1, &[0b0110])[..4], [0.0, 1.0, 1.0, 0.0]);
}

#[test]
fn each_group_has_its_own_scale_and_bias() {
    // Two rows of two groups, every quantized value 2.
    let weight = Tensor::u32(&[2, 8], &[0x2222_2222; 16]);
    let scales = Tensor::f32(&[2, 2], &[0.5, 1.0, 2.0, 0.25]);
    let biases = Tensor::f32(&[2, 2], &[-1.0, 0.0, 1.0, 3.0]);
    let weight = AffineWeight::new(
        &weight.view(),
        &scales.view(),
        &biases.view(),
        params(4, 32),
    )
    .unwrap();
    let want: Vec<f32> = [0.0, 2.0, 5.0, 3.5].iter().flat_map(|&v| [v; 32]).collect();
    assert_eq!(weight.dequantize(), want);
    assert_eq!(weight.matvec(&[1.0; 64]).unwrap(), [32.0 * 2.0, 32.0 * 8.5]);
    assert_matches!(weight.matvec(&[1.0; 63]), Err(Error::Shape(_)));
}

#[test]
fn floats_decode_exactly() {
    let one = |dtype, bytes: &[u8]| {
        TensorView::new(TensorDesc::new(dtype, [1]), bytes)
            .unwrap()
            .to_f32s()
    };
    assert_eq!(one(DType::F32, &0.1f32.to_le_bytes()).unwrap(), [0.1]);
    assert_eq!(one(DType::BF16, &0x3F00u16.to_le_bytes()).unwrap(), [0.5]);
    assert_eq!(one(DType::F16, &0x3800u16.to_le_bytes()).unwrap(), [0.5]);
    assert_matches!(one(DType::U8, &[1]), Err(Error::Shape(_)));
}

#[test]
fn only_layouts_this_crate_reads_have_params() {
    for bits in [0, 3, 5, 6, 7, 16] {
        assert_matches!(AffineParams::new(bits, 64), Err(Error::Unsupported(_)));
    }
    for group_size in [0, 8, 16, 48, 256] {
        assert_matches!(AffineParams::new(4, group_size), Err(Error::Unsupported(_)));
    }
}

#[test]
fn tensors_that_do_not_fit_together_are_rejected() {
    let weight = Tensor::u32(&[1, 8], &[0; 8]);
    let one = Tensor::f32(&[1, 1], &[1.0]);
    AffineWeight::new(&weight.view(), &one.view(), &one.view(), params(4, 64)).unwrap();

    let two = Tensor::f32(&[1, 2], &[1.0; 2]);
    assert_matches!(rejected(&weight, &two, &one), Error::Shape(_));
    assert_matches!(rejected(&weight, &one, &two), Error::Shape(_));

    // Scales and biases always share a type in MLX.
    let half = Tensor(TensorDesc::new(DType::BF16, [1, 1]), vec![0, 0]);
    assert_matches!(rejected(&weight, &one, &half), Error::Shape(_));

    // Half a group, the wrong element type, and a stack where one matrix is expected.
    let short = Tensor::u32(&[1, 4], &[0; 4]);
    assert_matches!(rejected(&short, &one, &one), Error::Shape(_));
    let float = Tensor::f32(&[1, 8], &[0.0; 8]);
    assert_matches!(rejected(&float, &one, &one), Error::Shape(_));
    let stack = Tensor::u32(&[1, 1, 8], &[0; 8]);
    assert_matches!(rejected(&stack, &one, &one), Error::Shape(_));

    // Empty matrices, however many rows or columns they claim.
    let no_columns = Tensor::u32(&[usize::MAX, 0], &[]);
    let no_groups = Tensor::f32(&[usize::MAX, 0], &[]);
    assert_matches!(
        rejected(&no_columns, &no_groups, &no_groups),
        Error::Shape(_)
    );
    let no_rows = Tensor::u32(&[0, 8], &[]);
    let no_scales = Tensor::f32(&[0, 1], &[]);
    assert_matches!(rejected(&no_rows, &no_scales, &no_scales), Error::Shape(_));

    // A row too long to count its columns, which only an empty matrix can have.
    let huge = Tensor::u32(&[0, usize::MAX / 4], &[]);
    let none = Tensor::f32(&[0, 1], &[]);
    assert_matches!(rejected(&huge, &none, &none), Error::Shape(_));
}
