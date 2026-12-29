//! MLX affine layout: agreement with MLX, packing order and validation.

use std::assert_matches;

use rheon_core::{DType, Error, TensorDesc, TensorView};
use rheon_quant_mlx::{AffineParams, AffineWeight, ParamsError};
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
    assert_matches!(third, Err(Error::Mismatch(_)));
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
        .map(AffineWeight::into_owned)
    };
    expert(&two, &two).unwrap();
    assert_matches!(expert(&one, &two), Err(Error::Mismatch(_)));
    assert_matches!(expert(&two, &one), Err(Error::Mismatch(_)));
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

/// Packs `values` of `bits` each as a stream, a bit at a time: value `i` at bit `i · bits`, low bits first.
fn stream(bits: u8, values: &[u8]) -> Vec<u32> {
    let bits = usize::from(bits);
    let mut words = vec![0_u32; values.len() * bits / 32];
    for (i, &value) in values.iter().enumerate() {
        for b in 0..bits {
            let at = i * bits + b;
            words[at / 32] |= u32::from(value >> b & 1) << (at % 32);
        }
    }
    words
}

#[test]
fn values_of_every_width_are_one_stream_of_bits() {
    for bits in [1, 2, 3, 4, 5, 6, 8] {
        let top = u8::try_from((1_u32 << bits) - 1).unwrap();
        // Two rows of 64, every value different from its neighbours and the last the largest.
        let values: Vec<u8> = (0..128_u8)
            .map(|i| {
                if i % 64 == 63 {
                    top
                } else {
                    i.wrapping_mul(37).wrapping_add(11) & top
                }
            })
            .collect();
        let words = stream(bits, &values);
        assert_eq!(
            params(bits, 32).pack(&values).unwrap(),
            words,
            "{bits} bits"
        );

        let weight = Tensor::u32(&[2, words.len() / 2], &words);
        let (scales, biases) = (
            Tensor::f32(&[2, 2], &[1.0; 4]),
            Tensor::f32(&[2, 2], &[0.0; 4]),
        );
        let read = AffineWeight::new(
            &weight.view(),
            &scales.view(),
            &biases.view(),
            params(bits, 32),
        );
        let want: Vec<f32> = values.iter().map(|&v| f32::from(v)).collect();
        assert_eq!(read.unwrap().dequantize(), want, "{bits} bits");
    }
}

#[test]
fn values_cross_bytes_and_words_at_three_five_and_six_bits() {
    // A value that ends a pack, one that crosses a byte, one that crosses a word, and a row's last, alone among zeros.
    for (bits, at, crosses) in [
        (3, 7, "ends a pack"),
        (3, 2, "a byte"),
        (3, 10, "a word"),
        (5, 7, "ends a pack"),
        (5, 1, "a byte"),
        (5, 6, "a word"),
        (6, 3, "ends a pack"),
        (6, 1, "a byte"),
        (6, 5, "a word"),
        (3, 31, "the row's last"),
        (5, 31, "the row's last"),
        (6, 31, "the row's last"),
    ] {
        let top = u8::try_from((1_u32 << bits) - 1).unwrap();
        let mut values = [0_u8; 32];
        values[at] = top;
        let got = unpacked(bits, &stream(bits, &values));
        let want: Vec<f32> = values.iter().map(|&v| f32::from(v)).collect();
        assert_eq!(got, want, "{bits} bits, {crosses}");
    }
}

#[test]
fn packing_takes_whole_words_of_levels_that_fit() {
    assert_matches!(params(3, 32).pack(&[0; 31]), Err(Error::Mismatch(_)));
    assert_matches!(params(3, 32).pack(&[8; 32]), Err(Error::Mismatch(_)));
    assert_eq!(params(3, 32).pack(&[7; 32]).unwrap(), [u32::MAX; 3]);
}

#[test]
fn rows_of_three_bits_must_be_whole() {
    // 64 values of 3 bits are 6 words; 5 or 7 are refused.
    let scales = Tensor::f32(&[1, 2], &[1.0; 2]);
    let check = |words: usize| {
        let weight = Tensor::u32(&[1, words], &vec![0; words]);
        AffineWeight::new(
            &weight.view(),
            &scales.view(),
            &scales.view(),
            params(3, 32),
        )
        .map(|weight| weight.cols())
    };
    assert_eq!(check(6).unwrap(), 64);
    assert_matches!(check(5), Err(Error::Mismatch(_)));
    assert_matches!(check(7), Err(Error::Mismatch(_)));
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
    assert_matches!(weight.matvec(&[1.0; 63]), Err(Error::Mismatch(_)));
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
    assert_matches!(one(DType::U8, &[1]), Err(Error::Mismatch(_)));
}

#[test]
fn only_layouts_this_crate_reads_have_params() {
    for bits in [0, 7, 9, 16] {
        assert_matches!(AffineParams::new(bits, 64), Err(ParamsError::Bits { bits: actual }) if actual == bits);
    }
    for group_size in [0, 8, 16, 48, 256] {
        assert_matches!(AffineParams::new(4, group_size), Err(ParamsError::Group { group_size: actual }) if actual == group_size);
    }
}

#[test]
fn tensors_that_do_not_fit_together_are_rejected() {
    let weight = Tensor::u32(&[1, 8], &[0; 8]);
    let one = Tensor::f32(&[1, 1], &[1.0]);
    AffineWeight::new(&weight.view(), &one.view(), &one.view(), params(4, 64)).unwrap();

    let two = Tensor::f32(&[1, 2], &[1.0; 2]);
    assert_matches!(rejected(&weight, &two, &one), Error::Mismatch(_));
    assert_matches!(rejected(&weight, &one, &two), Error::Mismatch(_));

    // Scales and biases always share a type in MLX.
    let half = Tensor(TensorDesc::new(DType::BF16, [1, 1]), vec![0, 0]);
    assert_matches!(rejected(&weight, &one, &half), Error::Mismatch(_));

    // Half a group, the wrong element type, and a stack where one matrix is expected.
    let short = Tensor::u32(&[1, 4], &[0; 4]);
    assert_matches!(rejected(&short, &one, &one), Error::Mismatch(_));
    let float = Tensor::f32(&[1, 8], &[0.0; 8]);
    assert_matches!(rejected(&float, &one, &one), Error::Mismatch(_));
    let stack = Tensor::u32(&[1, 1, 8], &[0; 8]);
    assert_matches!(rejected(&stack, &one, &one), Error::Mismatch(_));

    // Empty matrices, however many rows or columns they claim.
    let no_columns = Tensor::u32(&[usize::MAX, 0], &[]);
    let no_groups = Tensor::f32(&[usize::MAX, 0], &[]);
    assert_matches!(
        rejected(&no_columns, &no_groups, &no_groups),
        Error::Mismatch(_)
    );
    let no_rows = Tensor::u32(&[0, 8], &[]);
    let no_scales = Tensor::f32(&[0, 1], &[]);
    assert_matches!(
        rejected(&no_rows, &no_scales, &no_scales),
        Error::Mismatch(_)
    );

    // A row too long to count its columns, which only an empty matrix can have.
    let huge = Tensor::u32(&[0, usize::MAX / 4], &[]);
    let none = Tensor::f32(&[0, 1], &[]);
    assert_matches!(rejected(&huge, &none, &none), Error::Mismatch(_));
}
