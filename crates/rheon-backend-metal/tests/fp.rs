//! Products with matrices of small floats on Metal, in each form: each output within the interval of adding the same exact products in
//! any order (`rheon-quant-fp`'s fixture, from DeepSeek-V4.1's public code), and the fixture's edges as stored.

#![cfg(target_os = "macos")]

use std::{assert_matches, path::Path};

use half::bf16;
use rheon_backend_metal::{Backend, Form, Matrix, product_in, tiles};
use rheon_core::{
    Backend as _, BlockEncoding, DType, Error, HostMatrix as _, Minifloat, QuantFormat as _,
    TensorDesc, TensorSource as _, TensorView, WeightArithmetic,
};
use rheon_layers_base::{GroupedLinear, Linear};
use rheon_quant_fp::{BlockFloat, BlockLayout, BlockTensors};
use rheon_weights_safetensors::Safetensors;

use both::{Read as _, metal, run, upload, values};
use rows::floats;

mod both;
mod recorded;
mod rows;

const FORMS: [Form; 1] = [Form::Packed];

fn fixture() -> Safetensors<Vec<u8>> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    Safetensors::read(&dir.join("../rheon-quant-fp/tests/fixtures/block_floats.safetensors"))
        .unwrap()
}

fn format(file: &Safetensors<Vec<u8>>) -> BlockFloat {
    serde_json::from_str(&file.metadata()["quantization_config"]).unwrap()
}

/// `T(x · Wᵀ)` of `x`'s `bf16` rows, in `form`.
fn product(backend: &Backend, form: Form, matrix: &Matrix, x: &[f32]) -> Vec<f32> {
    product_as(backend, DType::BF16, form, matrix, x)
}

/// The product with the input and the output in `dtype`.
fn product_as(backend: &Backend, dtype: DType, form: Form, matrix: &Matrix, x: &[f32]) -> Vec<f32> {
    let [rows, cols] = matrix.shape();
    let count = x.len() / cols;
    let input = upload(backend, dtype, &[count, cols], x);
    let mut out = backend
        .alloc(&TensorDesc::new(dtype, [count, rows]))
        .unwrap();
    run(backend, |batch| {
        product_in(backend, batch, form, dtype, matrix, &input, &mut out)
    })
    .unwrap();
    floats(dtype, &Backend::read(&out))
}

/// The `bf16` values that an `f32` sum of `terms`, added in any order and rounded once, may give.
fn interval(terms: &[f64]) -> (f32, f32) {
    let exact: f64 = terms.iter().sum();
    let size: f64 = terms.iter().map(|t| t.abs()).sum();
    #[expect(clippy::cast_precision_loss, reason = "a small count")]
    let error = (terms.len() + 1) as f64 * 2_f64.powi(-24) * size;
    let end = |v: f64| bf16::from_f64(v).to_f32();
    (end(exact - error), end(exact + error))
}

/// The exact products of `x` as `encoding` stores it with a row of weights `w`, in `f64`.
fn terms(encoding: &BlockEncoding, x: &[f32], w: &[f32]) -> Vec<f64> {
    let block = encoding.block();
    let (mut elements, mut scales) = (vec![0.0; x.len()], vec![0.0; x.len() / block]);
    encoding.split(x, &mut elements, &mut scales).unwrap();
    let scales = scales.iter().flat_map(|&s| std::iter::repeat_n(s, block));
    (elements.iter().zip(w).zip(scales))
        .map(|((e, w), s)| f64::from(*e) * f64::from(*w) * f64::from(s))
        .collect()
}

#[test]
fn products_are_within_their_sums_bounds() {
    within_bounds(&FORMS);
}

/// MLX's products, a diagnostic, add otherwise than the format, which the edges tell apart; on ordinary inputs they are within the
/// same bounds, so that their times are of comparable work.
#[test]
fn mlx_products_of_ordinary_inputs_are_within_the_same_bounds() {
    within_bounds(&[Form::Mlx]);
}

fn within_bounds(forms: &[Form]) {
    let (file, metal) = (fixture(), metal());
    let format = format(&file);
    let inputs = format.inputs.unwrap();
    for name in [
        "layers.0.attn.wq_a",
        "layers.0.ffn.experts.0.w1",
        "layers.0.ffn.experts.0.w2",
    ] {
        let tensors = format.matrix(&file, name).unwrap();
        let [outputs, cols] = tensors.shape();
        let weights = tensors.values().unwrap();
        let matrix = Linear::<BlockFloat>::matrix(&metal, &tensors).unwrap();
        // Rows of every tile: alone, a few, and more than a SIMD group computes.
        for rows in [1, 3, 4, 9, 33] {
            let x: Vec<f32> = values(rows * cols, rows, 3.0)
                .iter()
                .map(|v| bf16::from_f32(*v).to_f32())
                .collect();
            for &form in forms {
                let got = product(&metal, form, &matrix, &x);
                for (r, row) in x.chunks_exact(cols).enumerate() {
                    for (o, w) in weights.chunks_exact(cols).enumerate() {
                        let bounds = interval(&terms(&inputs, row, w));
                        let v = got[r * outputs + o];
                        assert!(
                            bounds.0 <= v && v <= bounds.1,
                            "{name}, {form:?}, {rows} rows, [{r}, {o}]: {v} outside {bounds:?}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn inputs_past_what_their_decoded_values_hold_are_as_stored() {
    let (file, metal) = (fixture(), metal());
    let tensors = format(&file).matrix(&file, "edge").unwrap();
    let matrix = Linear::<BlockFloat>::matrix(&metal, &tensors).unwrap();
    let x = file.require("product.edge.x").unwrap().to_f32s().unwrap();
    let want = file.require("product.edge.y").unwrap().to_f32s().unwrap();
    let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    for form in FORMS {
        let got = product(&metal, form, &matrix, &x);
        assert_eq!(bits(&got), bits(&want), "{form:?}");
    }
}

/// Each form's row is the same bytes alone, among 4, 9 and 40 rows, and wherever it sits among them.
#[test]
fn a_rows_bytes_dont_depend_on_the_rows_beside_it() {
    let (file, metal) = (fixture(), metal());
    let format = format(&file);
    for name in ["layers.0.attn.wq_a", "layers.0.ffn.experts.0.w1"] {
        let tensors = format.matrix(&file, name).unwrap();
        let [outputs, cols] = tensors.shape();
        let matrix = Linear::<BlockFloat>::matrix(&metal, &tensors).unwrap();
        let all: Vec<f32> = values(40 * cols, 7, 3.0)
            .iter()
            .map(|v| bf16::from_f32(*v).to_f32())
            .collect();
        for form in FORMS {
            let whole = product(&metal, form, &matrix, &all);
            for (count, at) in [(1, 0), (4, 3), (9, 5), (40, 33)] {
                let first = at.min(40 - count);
                let some = &all[first * cols..(first + count) * cols];
                let got = product(&metal, form, &matrix, some);
                let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                assert_eq!(
                    bits(&got),
                    bits(&whole[first * outputs..(first + count) * outputs]),
                    "{name}, {form:?}, {count} rows from {first}"
                );
            }
        }
    }
}

/// The codes and scales of a matrix of `outputs` rows of `inputs` made-up E4M3 numbers, scales from `2^-10` to `2^-4`, and its values.
fn made_up(outputs: usize, inputs: usize) -> (Vec<u8>, Vec<u8>, Vec<f32>) {
    let codes: Vec<u8> = (0..outputs * inputs)
        .map(|i| u8::try_from((i * 37 + i / 7) % 256).unwrap())
        .map(|c| if c & 0x7f == 0x7f { c ^ 1 } else { c })
        .collect();
    let scales: Vec<u8> = (0..outputs * inputs / 32)
        .map(|i| u8::try_from(117 + i % 7).unwrap())
        .collect();
    let values = (0..outputs * inputs)
        .map(|i| Minifloat::E4M3.decode(codes[i]) * Minifloat::E8M0.decode(scales[i / 32]))
        .collect();
    (codes, scales, values)
}

/// Past a run a lane, with lanes that add none, and an odd number of outputs: each form within its bounds, and a row the same bytes
/// alone and among others.
#[test]
fn wide_products_are_within_bounds_and_rows_dont_depend_on_their_neighbours() {
    // Past one run a lane, and past two, so that a lane adds three.
    for runs in [33, 65] {
        wide(runs);
    }
}

fn wide(runs: usize) {
    let (file, metal) = (fixture(), metal());
    let format = format(&file);
    let inputs_encoding = format.inputs.unwrap();
    let (outputs, cols) = (37, runs * 32);
    let (codes, scales, weights) = made_up(outputs, cols);
    let layout = BlockLayout::Fp8 {
        block: [1, 32],
        offset: 0,
        inputs: format.inputs,
    };
    let parts = [
        TensorView::new(TensorDesc::new(DType::U8, [outputs, cols]), &codes).unwrap(),
        TensorView::new(TensorDesc::new(DType::U8, [outputs, cols / 32]), &scales).unwrap(),
    ];
    let tensors = BlockTensors::new(layout, [outputs, cols], &parts).unwrap();
    let matrix = Linear::<BlockFloat>::matrix(&metal, &tensors).unwrap();
    let all: Vec<f32> = values(40 * cols, 11, 3.0)
        .iter()
        .map(|v| bf16::from_f32(*v).to_f32())
        .collect();
    for form in FORMS {
        let whole = product(&metal, form, &matrix, &all);
        for (r, row) in all.chunks_exact(cols).enumerate() {
            for (o, w) in weights.chunks_exact(cols).enumerate() {
                let bounds = interval(&terms(&inputs_encoding, row, w));
                let v = whole[r * outputs + o];
                assert!(
                    bounds.0 <= v && v <= bounds.1,
                    "{form:?}, [{r}, {o}]: {v} outside {bounds:?}"
                );
            }
        }
        // In `f32` too, whose outputs show a difference of order that `bf16`'s rounding would hide.
        for dtype in [DType::BF16, DType::F32] {
            let whole = product_as(&metal, dtype, form, &matrix, &all);
            for (count, first) in [(1, 0), (4, 3), (8, 17), (9, 5), (33, 7)] {
                let got = product_as(
                    &metal,
                    dtype,
                    form,
                    &matrix,
                    &all[first * cols..(first + count) * cols],
                );
                let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                assert_eq!(
                    bits(&got),
                    bits(&whole[first * outputs..(first + count) * outputs]),
                    "{form:?}, {dtype:?}, {count} rows from {first}"
                );
            }
        }
    }
}

/// Each output a copy of one input column: output `o` has a weight of one at column `5o + 2` and zeros elsewhere, and the inputs are
/// whole numbers from 1 to 15, which round to themselves. Every output is its column's value exactly, at odd sizes, which catches a
/// wrong place of a value in the SIMD groups' matrices.
#[test]
fn each_output_lands_where_it_belongs() {
    let (file, metal) = (fixture(), metal());
    let format = format(&file);
    let (outputs, cols) = (37, 33 * 32);
    let column = |o: usize| (5 * o + 2) % cols;
    // 0x38 is E4M3's one; scales of 2^0.
    let codes: Vec<u8> = (0..outputs * cols)
        .map(|i| {
            if i % cols == column(i / cols) {
                0x38
            } else {
                0
            }
        })
        .collect();
    let scales = vec![127_u8; outputs * cols / 32];
    let layout = BlockLayout::Fp8 {
        block: [1, 32],
        offset: 0,
        inputs: format.inputs,
    };
    let parts = [
        TensorView::new(TensorDesc::new(DType::U8, [outputs, cols]), &codes).unwrap(),
        TensorView::new(TensorDesc::new(DType::U8, [outputs, cols / 32]), &scales).unwrap(),
    ];
    let tensors = BlockTensors::new(layout, [outputs, cols], &parts).unwrap();
    let matrix = Linear::<BlockFloat>::matrix(&metal, &tensors).unwrap();
    for rows in [1, 3, 9, 40] {
        let x: Vec<f32> = (0..rows * cols)
            .map(|i| f32::from(u8::try_from((i / cols * 31 + i % cols * 7) % 15 + 1).unwrap()))
            .collect();
        for form in FORMS {
            let got = product(&metal, form, &matrix, &x);
            for r in 0..rows {
                for o in 0..outputs {
                    assert_eq!(
                        got[r * outputs + o],
                        x[r * cols + column(o)],
                        "{form:?}, {rows} rows, [{r}, {o}]"
                    );
                }
            }
        }
    }
}

/// Groups that take turns, `[rows, groups, inputs]`, in one launch: each group's rows the bytes of its own matrix's product, at the
/// vector form's rows and the tiled form's.
#[test]
fn grouped_products_are_each_groups_own() {
    let (file, metal) = (fixture(), metal());
    let format = format(&file);
    let (groups, outputs, cols) = (3, 37, 33 * 32);
    let matrices: Vec<Matrix> = (0..groups)
        .map(|group| {
            let (mut codes, scales, _) = made_up(outputs, cols);
            codes.rotate_left(group * 101);
            let layout = BlockLayout::Fp8 {
                block: [1, 32],
                offset: 0,
                inputs: format.inputs,
            };
            let parts = [
                TensorView::new(TensorDesc::new(DType::U8, [outputs, cols]), &codes).unwrap(),
                TensorView::new(TensorDesc::new(DType::U8, [outputs, cols / 32]), &scales).unwrap(),
            ];
            let tensors = BlockTensors::new(layout, [outputs, cols], &parts).unwrap();
            Linear::<BlockFloat>::matrix(&metal, &tensors).unwrap()
        })
        .collect();
    // In `f32` too, whose outputs show a difference of order that `bf16`'s rounding would hide.
    for (dtype, rows) in [DType::BF16, DType::F32]
        .into_iter()
        .flat_map(|d| [1, 4, 64].map(|r| (d, r)))
    {
        let x: Vec<f32> = values(rows * groups * cols, 13, 3.0)
            .iter()
            .map(|v| bf16::from_f32(*v).to_f32())
            .collect();
        let input = upload(&metal, dtype, &[rows * groups, cols], &x);
        let mut out = metal
            .alloc(&TensorDesc::new(dtype, [rows, groups * outputs]))
            .unwrap();
        let done = run(&metal, |batch| {
            GroupedLinear::<BlockFloat>::matmul_grouped(
                &metal,
                batch,
                dtype,
                WeightArithmetic::Stored,
                &matrices,
                &input,
                &mut out,
            )
        });
        // Without reading by address, a row's groups take a launch each, and several rows are refused.
        if rows > 1 && !metal.reads_addresses() {
            assert_matches!(done, Err(Error::Unsupported(_)));
            continue;
        }
        done.unwrap();
        let got = floats(dtype, &Backend::read(&out));
        for (group, matrix) in matrices.iter().enumerate() {
            let own: Vec<f32> = (x.chunks_exact(cols).skip(group).step_by(groups))
                .flatten()
                .copied()
                .collect();
            let want = product_as(&metal, dtype, Form::Packed, matrix, &own);
            let got: Vec<f32> = (got.chunks_exact(outputs).skip(group).step_by(groups))
                .flatten()
                .copied()
                .collect();
            let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert_eq!(
                bits(&got),
                bits(&want),
                "{dtype:?}, {rows} rows, group {group}"
            );
        }
    }
}

/// Codes of no number among the weights, and a NaN among the inputs, which rounding clamps: a row's `f32` outputs the same bytes alone
/// (the vector form) as among 40 rows (tiles).
#[test]
fn codes_of_no_number_are_alike_in_both_forms() {
    let (file, metal) = (fixture(), metal());
    let format = format(&file);
    let (outputs, cols) = (11, 3 * 32);
    // Every code, 0x7f and 0xff among them, in a few outputs only.
    let codes: Vec<u8> = (0..outputs * cols)
        .map(|i| {
            let code = u8::try_from((i * 37 + i / 7) % 256).unwrap();
            if i / cols < 3 || code & 0x7f != 0x7f {
                code
            } else {
                code ^ 1
            }
        })
        .collect();
    let scales = vec![124_u8; outputs * cols / 32];
    let layout = BlockLayout::Fp8 {
        block: [1, 32],
        offset: 0,
        inputs: format.inputs,
    };
    let parts = [
        TensorView::new(TensorDesc::new(DType::U8, [outputs, cols]), &codes).unwrap(),
        TensorView::new(TensorDesc::new(DType::U8, [outputs, cols / 32]), &scales).unwrap(),
    ];
    let tensors = BlockTensors::new(layout, [outputs, cols], &parts).unwrap();
    let matrix = Linear::<BlockFloat>::matrix(&metal, &tensors).unwrap();
    // Ordinary rows, and one with a NaN, which rounding clamps.
    let mut all: Vec<f32> = values(40 * cols, 5, 3.0);
    all[7 * cols + 40] = f32::NAN;
    let same = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits());
    for form in FORMS {
        let whole = product_as(&metal, DType::F32, form, &matrix, &all);
        assert!(whole.iter().any(|v| v.is_nan()), "{form:?}: no NaN");
        for r in [0, 7, 21] {
            let alone = product_as(
                &metal,
                DType::F32,
                form,
                &matrix,
                &all[r * cols..(r + 1) * cols],
            );
            assert!(
                same(&alone, &whole[r * outputs..(r + 1) * outputs]),
                "{form:?}, row {r}: {alone:?} alone, {:?} among 40",
                &whole[r * outputs..(r + 1) * outputs]
            );
        }
    }
}

/// The GPU the recorded bytes come from computes the SIMD groups' matrices as the tiled form takes them to; another kind may or
/// may not, and products there take the vector form.
#[test]
fn the_recorded_gpu_takes_tiles() {
    let tiles = tiles(&metal()).unwrap();
    if recorded::on_recorded_gpu() {
        assert!(tiles);
    }
}
