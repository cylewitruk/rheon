//! Products in both directions and embeddings, against what MLX computes; see `fixtures/generate_rows.py`.

use half::bf16;
use rheon_core::{DType, TensorDesc, TensorView};
use rheon_quant_mlx::{AffineParams, AffineWeight};
use rheon_weights_safetensors::Safetensors;

const CASES: [(u8, usize, &str, DType); 14] = [
    (4, 64, "bfloat16", DType::BF16),
    (4, 64, "float16", DType::F16),
    (4, 64, "float32", DType::F32),
    (8, 32, "bfloat16", DType::BF16),
    (2, 128, "bfloat16", DType::BF16),
    (3, 32, "bfloat16", DType::BF16),
    (3, 64, "float16", DType::F16),
    (3, 128, "float32", DType::F32),
    (5, 32, "float32", DType::F32),
    (5, 64, "bfloat16", DType::BF16),
    (5, 128, "bfloat16", DType::BF16),
    (6, 32, "bfloat16", DType::BF16),
    (6, 64, "float32", DType::F32),
    (6, 128, "float16", DType::F16),
];

/// Calls `check` with each case's name, matrix and a way to get its other tensors.
fn each(check: impl Fn(&str, &AffineWeight<'_>, &dyn Fn(&str) -> Vec<f32>)) {
    let bytes = include_bytes!("fixtures/mlx_affine_rows.safetensors");
    let file = Safetensors::parse(bytes.as_slice()).unwrap();
    for (bits, group, kind, dtype) in CASES {
        let name = format!("{bits}.{group}.{kind}");
        let get = |part: &str| file.get(&format!("{name}.{part}")).unwrap();
        assert_eq!(get("scales").desc().dtype, dtype);
        let params = AffineParams::new(bits, group).unwrap();
        let weight =
            AffineWeight::new(&get("weight"), &get("scales"), &get("biases"), params).unwrap();
        assert_eq!((weight.rows(), weight.cols()), (5, 128));
        check(&name, &weight, &|part| get(part).to_f32s().unwrap());
    }
}

/// Checks `got` against `want`, relative to the largest value.
#[track_caller]
fn close(name: &str, got: &[f32], want: &[f32], tolerance: f32) {
    assert_eq!(got.len(), want.len());
    let scale = want.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= tolerance * scale,
            "{name}, element {i}: {g} instead of {w}"
        );
    }
}

#[test]
fn values_are_the_codes_mlx_packed() {
    let bytes = include_bytes!("fixtures/mlx_affine_rows.safetensors");
    let file = Safetensors::parse(bytes.as_slice()).unwrap();
    for (bits, group, kind, _) in CASES {
        let name = format!("{bits}.{group}.{kind}");
        let get = |part: &str| file.get(&format!("{name}.{part}")).unwrap();
        let ones = TensorDesc::new(DType::F32, get("scales").desc().shape.clone());
        let (one, zero) = (
            1.0_f32.to_le_bytes().repeat(ones.numel()),
            vec![0; ones.byte_len()],
        );
        let (scales, biases) = (
            TensorView::new(ones.clone(), &one).unwrap(),
            TensorView::new(ones, &zero).unwrap(),
        );
        let params = AffineParams::new(bits, group).unwrap();
        let weight = AffineWeight::new(&get("weight"), &scales, &biases, params).unwrap();
        assert_eq!(
            weight.dequantize(),
            get("codes").to_f32s().unwrap(),
            "{name}"
        );
    }
}

#[test]
fn products_agree_with_mlx_in_both_directions() {
    each(|name, weight, get| {
        let product = weight.matvec(&get("x")).unwrap();
        close(name, &product, &get("product"), 5e-6);
        let transposed = weight.vecmat(&get("y")).unwrap();
        close(name, &transposed, &get("transposed"), 5e-6);
    });
}

#[test]
fn embeddings_equal_mlx() {
    each(|name, weight, get| {
        let got: Vec<f32> = (0..weight.rows())
            .flat_map(|row| weight.embedding(row))
            .collect();
        let (want, rounded) = (get("embedding"), get("embedding_bf16"));
        let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        let (g, w) = (bits(&got), bits(&want));
        let differ = g.iter().zip(&w).filter(|(g, w)| g != w).count();
        assert_eq!(differ, 0, "{name}: {differ} of {} differ", want.len());
        let got: Vec<f32> = got.iter().map(|&v| bf16::from_f32(v).to_f32()).collect();
        assert_eq!(bits(&got), bits(&rounded), "{name}");
    });
}

#[test]
#[should_panic(expected = "inputs prepared for another matrix")]
fn inputs_prepared_for_a_narrower_matrix_are_refused() {
    let params = AffineParams::new(4, 32).unwrap();
    let matrix = |cols: usize| {
        let (words, groups) = (vec![0; cols / 2], vec![0; cols / 32 * 2]);
        let view = |dtype, width, bytes| {
            TensorView::new(TensorDesc::new(dtype, [1, width]), bytes).unwrap()
        };
        let weight = view(DType::U32, cols / 8, &words);
        let pairs = view(DType::BF16, cols / 32, &groups);
        AffineWeight::new(&weight, &pairs, &pairs, params)
            .unwrap()
            .into_owned()
    };

    let x = [0.0; 32];
    let inputs = matrix(32).inputs(&x).unwrap();
    matrix(64).outputs(&[&inputs], 0..1);
}
