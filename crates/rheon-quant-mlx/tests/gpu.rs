//! Against what MLX computes on a GPU, in `bf16`; see `fixtures/generate_gpu.py`.

use std::assert_matches;

use half::bf16;
use rheon_core::Error;
use rheon_quant_mlx::{AffineParams, AffineWeight};
use rheon_weights_safetensors::Safetensors;

/// Bits, rows and columns of each matrix: 4 bits first, then those whose values may cross a byte.
const CASES: [(u8, usize, usize); 10] = [
    (4, 8, 64),
    (4, 8, 128),
    (4, 24, 512),
    (4, 64, 512),
    (3, 8, 128),
    (3, 24, 512),
    (5, 8, 128),
    (5, 24, 512),
    (6, 8, 128),
    (6, 24, 512),
];

fn file() -> Safetensors<&'static [u8]> {
    Safetensors::parse(include_bytes!("fixtures/mlx_affine_gpu.safetensors").as_slice()).unwrap()
}

fn weight<'a>(
    file: &'a Safetensors<&'static [u8]>,
    name: &str,
    bits: u8,
    group_size: usize,
) -> AffineWeight<'a> {
    let get = |part: &str| file.get(&format!("{name}.{part}")).unwrap();
    let params = AffineParams::new(bits, group_size).unwrap();
    AffineWeight::new(&get("weight"), &get("scales"), &get("biases"), params).unwrap()
}

/// Calls `check` with each matrix, its name and size, and a way to get its other tensors.
fn each(check: impl Fn(&str, [usize; 2], &AffineWeight<'_>, &dyn Fn(&str) -> Vec<f32>)) {
    let file = file();
    for (bits, rows, cols) in CASES {
        let name = if bits == 4 {
            format!("{rows}x{cols}")
        } else {
            format!("{bits}.{rows}x{cols}")
        };
        let get = |part: &str| {
            let tensor = file.get(&format!("{name}.{part}")).unwrap();
            tensor.to_f32s().unwrap()
        };
        check(&name, [rows, cols], &weight(&file, &name, bits, 64), &get);
    }
}

/// The bits of `values`, rounded to `bf16`.
fn rounded(values: &[f32]) -> Vec<u16> {
    values
        .iter()
        .map(|&v| bf16::from_f32(v).to_bits())
        .collect()
}

/// Checks `got` against `want`, relative to the largest value.
#[track_caller]
fn close(name: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len());
    let scale = want.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
    for (g, w) in got.iter().zip(want) {
        assert!((g - w).abs() <= 1e-6 * scale, "{name}: {g} instead of {w}");
    }
}

#[test]
fn embeddings_equal_the_gpu_at_halfway_points() {
    let file = file();
    let weight = weight(&file, "tie", 4, 32);
    let want = file.get("tie.embedding").unwrap().to_f32s().unwrap();
    let got: Vec<f32> = (0..weight.rows())
        .flat_map(|row| weight.embedding(row))
        .collect();
    let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&got), bits(&want));

    // The cases tell rounding by way of `f32` from rounding straight to `bf16`: here the bias is too small for `f32`,
    // so the sum is halfway, though the exact value is below it.
    let (scales, biases) = (
        file.get("tie.scales").unwrap(),
        file.get("tie.biases").unwrap(),
    );
    let (scales, biases) = (scales.to_f32s().unwrap(), biases.to_f32s().unwrap());
    let tiny = -(2.0_f32.powi(-25));
    let row = (0..scales.len())
        .find(|&i| {
            scales[i].to_bits() == 1.007_812_5_f32.to_bits()
                && biases[i].to_bits() == tiny.to_bits()
        })
        .expect("the midpoint case");
    assert_eq!(weight.embedding(row)[0].to_bits(), 3.031_25_f32.to_bits());
}

#[test]
fn products_of_one_row_equal_the_gpu_once_rounded() {
    each(|name, [rows, cols], weight, get| {
        let x = &get("x")[..cols];
        let product = weight.matvec(x).unwrap();
        close(name, &product, &get("one_f32"));
        assert_eq!(rounded(&product), rounded(&get("one")), "{name}");
        let back = weight.vecmat(&get("y")[..rows]).unwrap();
        close(name, &back, &get("back_f32"));
        assert_eq!(rounded(&back), rounded(&get("back")), "{name}, transposed");
    });
}

/// With many rows at once, MLX's GPU rounds the weights to `bf16` before it adds, as it does for embeddings, so its
/// products differ from those of one row. The sums here are in `f64`, as an order of adding in `f32` can tip a value
/// that is almost halfway.
#[test]
fn products_of_many_rows_use_rounded_weights() {
    each(|name, [rows, cols], weight, get| {
        let many = get("many");
        let matrix: Vec<Vec<f32>> = (0..rows).map(|row| weight.embedding(row)).collect();
        let (x, mut got) = (get("x"), Vec::new());
        for x in x.chunks_exact(cols) {
            let dot = |w: &Vec<f32>| {
                let terms = w.iter().zip(x);
                terms
                    .map(|(w, x)| f64::from(*w) * f64::from(*x))
                    .sum::<f64>()
            };
            #[expect(clippy::cast_possible_truncation, reason = "rounded to f32")]
            got.extend(matrix.iter().map(dot).map(|v| v as f32));
        }
        assert_eq!(rounded(&got), rounded(&many), "{name}");
        // The GPU's own answer for the first row alone isn't the one it gives among many.
        assert_ne!(rounded(&get("one")), rounded(&many[..rows]), "{name}");
    });
}

/// The output next to a tie, which the order of adding may tip the other way: its matrix and place.
const NEAR_TIE: (&str, usize) = ("64x512", 1924);

#[test]
fn the_rounded_product_equals_the_gpu_but_for_one_tie() {
    each(|name, [rows, cols], weight, get| {
        let x: Vec<bf16> = get("x").into_iter().map(bf16::from_f32).collect();
        let got: Vec<f32> = x
            .chunks_exact(cols)
            .flat_map(|x| weight.matvec_rounded(x).unwrap())
            .collect();
        assert_eq!(got.len(), 32 * rows);
        for (at, (g, w)) in rounded(&got)
            .into_iter()
            .zip(rounded(&get("many")))
            .enumerate()
        {
            let allowed = u16::from((name, at) == NEAR_TIE);
            assert!(
                g.abs_diff(w) <= allowed,
                "{name}, value {at}: {g:#x} instead of {w:#x}"
            );
        }
    });
}

#[test]
fn rounded_products_need_bf16_scales_and_a_value_per_column() {
    each(|_, [_, cols], weight, _| {
        let short = weight.matvec_rounded(&vec![bf16::ZERO; cols - 1]);
        assert_matches!(short, Err(Error::Mismatch(_)));
    });
    let bytes = include_bytes!("fixtures/mlx_affine_rows.safetensors");
    let file = Safetensors::parse(bytes.as_slice()).unwrap();
    for kind in ["float16", "float32"] {
        let weight = weight(&file, &format!("4.64.{kind}"), 4, 64);
        let got = weight.matvec_rounded(&vec![bf16::ZERO; weight.cols()]);
        assert_matches!(got, Err(Error::Capability(_)), "{kind}");
    }
}
