//! Against what MLX computes on a GPU for many rows, in `bf16`; see `fixtures/generate_gpu_many.py`.
//!
//! Adding in `f32`, in another order than MLX, may tip a value that is almost halfway, so an output may be the
//! neighbouring `bf16` value. Each fixture has outputs where the other kind of weight is further away.

use std::assert_matches;

use half::bf16;
use rheon_core::Error;
use rheon_quant_mlx::{AffineParams, AffineWeight};
use rheon_weights_safetensors::Safetensors;

fn file() -> Safetensors<&'static [u8]> {
    let bytes = include_bytes!("fixtures/mlx_affine_gpu_many.safetensors");
    Safetensors::parse(bytes.as_slice()).unwrap()
}

/// The rows of tensor `name`.
fn rows(name: &str, width: usize) -> Vec<Vec<f32>> {
    let values = file().get(name).unwrap().to_f32s().unwrap();
    values.chunks_exact(width).map(<[_]>::to_vec).collect()
}

/// Calls `check` with matrix `name`, or with the one at `index` of the stack called so.
fn with<R>(
    name: &str,
    bits: u8,
    index: Option<usize>,
    check: impl FnOnce(&AffineWeight<'_>) -> R,
) -> R {
    let file = file();
    let [weight, scales, biases] =
        ["weight", "scales", "biases"].map(|part| file.get(&format!("{name}.{part}")).unwrap());
    let params = AffineParams::new(bits, 64).unwrap();
    check(
        &match index {
            None => AffineWeight::new(&weight, &scales, &biases, params),
            Some(at) => AffineWeight::expert(&weight, &scales, &biases, params, at),
        }
        .unwrap(),
    )
}

fn narrow(x: &[f32]) -> Vec<bf16> {
    x.iter().map(|&v| bf16::from_f32(v)).collect()
}

/// The largest distance between `got`, rounded, and `want`, in steps of `bf16` between values of one sign.
fn distance(got: &[f32], want: &[f32]) -> u16 {
    assert_eq!(got.len(), want.len());
    let bits = |v: &f32| bf16::from_f32(*v).to_bits();
    let steps = got.iter().zip(want).map(|(g, w)| bits(g).abs_diff(bits(w)));
    steps.max().unwrap()
}

/// Checks that `right` is MLX's answer and `wrong` isn't.
#[track_caller]
fn tell(name: &str, right: &[f32], wrong: &[f32], want: &[f32]) {
    assert!(distance(right, want) <= 1, "{name}: not MLX's answer");
    assert!(
        distance(wrong, want) > 1,
        "{name}: can't tell the weights apart"
    );
}

#[test]
fn transposed_products_round_their_weights_from_four_rows() {
    for bits in [4, 8] {
        let name = format!("back.{bits}");
        let x = rows(&format!("{name}.x"), 32);
        with(&name, bits, None, |weight| {
            let (stored, rounded): (Vec<_>, Vec<_>) = x
                .iter()
                .map(|x| {
                    let narrow = weight.vecmat_rounded(&narrow(x)).unwrap();
                    (weight.vecmat(x).unwrap(), narrow)
                })
                .unzip();
            let (stored, rounded) = (stored.concat(), rounded.concat());
            let get = |part: &str| file().get(&format!("{name}.{part}")).unwrap().to_f32s();
            let (three, four) = (get("three").unwrap(), get("four").unwrap());
            let three_rows = 3 * weight.cols();
            tell(
                &format!("{name}, three rows"),
                &stored[..three_rows],
                &rounded[..three_rows],
                &three,
            );
            tell(&format!("{name}, four rows"), &rounded, &stored, &four);
        });
    }
}

#[test]
fn per_head_products_round_their_weights_in_both_directions() {
    let (x, y) = (rows("heads.x", 24), rows("heads.y", 128));
    let (back, forward) = (rows("heads.back", 128), rows("heads.forward", 24));
    for head in 0..3 {
        with("heads", 4, Some(head), |weight| {
            let of = |all: &[Vec<f32>], n: usize| all[head * n..][..n].to_vec();
            let (x, want) = (of(&x, 4), of(&back, 4).concat());
            let all = |f: &dyn Fn(&Vec<f32>) -> Vec<f32>, rows: &[Vec<f32>]| {
                rows.iter().flat_map(f).collect::<Vec<_>>()
            };
            let rounded = all(&|x| weight.vecmat_rounded(&narrow(x)).unwrap(), &x);
            let stored = all(&|x| weight.vecmat(x).unwrap(), &x);
            tell("transposed", &rounded, &stored, &want);
            let (y, want) = (of(&y, 13), of(&forward, 13).concat());
            let rounded = all(&|y| weight.matvec_rounded(&narrow(y)).unwrap(), &y);
            let stored = all(&|y| weight.matvec(y).unwrap(), &y);
            tell("forward", &rounded, &stored, &want);
        });
    }
}

#[test]
fn sorted_gathers_round_their_weights_and_others_do_not() {
    let x = rows("gather.x", 128);
    let (mut stored, mut rounded) = (Vec::new(), Vec::new());
    for expert in 0..4 {
        with("gather", 4, Some(expert), |weight| {
            for x in &x[expert * 8..][..8] {
                stored.extend(weight.matvec(x).unwrap());
                rounded.extend(weight.matvec_rounded(&narrow(x)).unwrap());
            }
        });
    }
    tell(
        "sorted",
        &rounded,
        &stored,
        &rows("gather.sorted", 16).concat(),
    );
    tell(
        "unsorted",
        &stored,
        &rounded,
        &rows("gather.unsorted", 16).concat(),
    );
}

#[test]
fn transposed_rounded_products_need_a_value_per_row_and_bf16_scales() {
    with("back.4", 4, None, |weight| {
        let short = weight.vecmat_rounded(&vec![bf16::ZERO; weight.rows() - 1]);
        assert_matches!(short, Err(Error::Mismatch(_)));
    });
    let bytes = include_bytes!("fixtures/mlx_affine_rows.safetensors");
    let file = Safetensors::parse(bytes.as_slice()).unwrap();
    for kind in ["float16", "float32"] {
        let [weight, scales, biases] = ["weight", "scales", "biases"]
            .map(|part| file.get(&format!("4.64.{kind}.{part}")).unwrap());
        let params = AffineParams::new(4, 64).unwrap();
        let weight = AffineWeight::new(&weight, &scales, &biases, params).unwrap();
        assert!(!weight.rounds());
        let got = weight.vecmat_rounded(&vec![bf16::ZERO; weight.rows()]);
        assert_matches!(got, Err(Error::Capability(_)), "{kind}");
    }
}
