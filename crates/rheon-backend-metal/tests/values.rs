//! Functions of values, norms that round once, and products with `f32` outputs, against the CPU's.

#![cfg(target_os = "macos")]

use std::path::Path;

use half::bf16;
use rheon_backend_cpu::Backend as Cpu;
use rheon_core::{
    DType, Dense, DenseMatrix, TensorDesc, TensorSource as _, TensorView, WeightArithmetic,
};
use rheon_layers::base::{
    Binary, Elementwise, ExactGroupedLinear, GroupedLinear, GroupedLinearTransposed, Linear,
    NormParams, RmsNormOnce, Unary,
};
use rheon_testing::{
    device::{output, shaped as upload},
    values::{around as values, bits, bytes as as_bytes, floats, near_largest as near},
};
use rheon_weights_safetensors::Safetensors;

use both::{Read, metal};

mod both;

const TYPES: [DType; 2] = [DType::F32, DType::BF16];

/// Functions whose answer Metal and the CPU round alike, and those that use `exp` or `tanh`.
const EXACT: [Unary; 8] = [
    Unary::Copy,
    Unary::Relu,
    Unary::Square,
    Unary::Scale(0.37),
    Unary::Offset(-1.25),
    Unary::Clamp {
        low: Some(-0.3),
        high: Some(0.71),
    },
    Unary::Clamp {
        low: None,
        high: Some(0.2),
    },
    Unary::Clamp {
        low: Some(0.1),
        high: None,
    },
];
const NEAR: [Unary; 3] = [Unary::Silu, Unary::Sigmoid, Unary::Tanh];

/// Values with a NaN, both zeros and both infinities among them.
fn edges(count: usize, seed: usize) -> Vec<f32> {
    let mut v = values(count, seed, 4.0);
    for (at, edge) in [f32::NAN, 0.0, -0.0, f32::INFINITY, f32::NEG_INFINITY]
        .into_iter()
        .enumerate()
    {
        if let Some(v) = v.get_mut(at * 7) {
            *v = edge;
        }
    }
    v
}

/// `got`'s values are `want`'s, byte for byte, but a NaN may be any NaN: which one an operation makes, and which one a conversion to
/// `bf16` keeps, is each device's own (IEEE leaves it open, and Apple's GPUs differ).
#[track_caller]
fn same_values(name: &str, got: &[u8], want: &[u8], dtype: DType) {
    let (got, want) = (floats(dtype, got), floats(dtype, want));
    assert_eq!(got.len(), want.len(), "{name}");
    let differ = |(g, w): &(&f32, &f32)| g.to_bits() != w.to_bits() && !(g.is_nan() && w.is_nan());
    let wrong: Vec<_> = got
        .iter()
        .zip(&want)
        .enumerate()
        .filter(|(_, pair)| differ(pair))
        .collect();
    assert!(
        wrong.is_empty(),
        "{name}: {} of {} differ, first {:?}",
        wrong.len(),
        got.len(),
        wrong[0]
    );
}

fn unary<B: Read + Elementwise>(backend: &B, dtype: DType, op: Unary, x: &[f32]) -> Vec<u8> {
    let input = upload(backend, dtype, &[x.len()], x);
    output(backend, &TensorDesc::new(dtype, [x.len()]), |batch, out| {
        backend.unary(batch, dtype, op, &input, out)
    })
    .unwrap()
}

fn binary<B: Read + Elementwise>(
    backend: &B,
    dtype: DType,
    op: Binary,
    [a, b]: [&[f32]; 2],
) -> Vec<u8> {
    let (a, b) = (
        upload(backend, dtype, &[a.len()], a),
        upload(backend, dtype, &[b.len()], b),
    );
    let len = TensorDesc::count_rows(dtype, 1, B::read(&a).len()).unwrap();
    output(backend, &TensorDesc::new(dtype, [len]), |batch, out| {
        backend.binary(batch, dtype, op, &a, &b, out)
    })
    .unwrap()
}

fn scaled<B: Read + Elementwise>(
    backend: &B,
    dtype: DType,
    width: usize,
    [scales, x]: [&[f32]; 2],
) -> Vec<u8> {
    let rows = scales.len();
    let (scales, x) = (
        upload(backend, dtype, &[rows], scales),
        upload(backend, dtype, &[rows, width], x),
    );
    output(
        backend,
        &TensorDesc::new(dtype, [rows, width]),
        |batch, out| backend.scale_rows(batch, dtype, width, &scales, &x, out),
    )
    .unwrap()
}

#[test]
fn functions_of_values_agree_with_the_cpus() {
    let (cpu, metal) = (Cpu::new(), metal());
    for dtype in TYPES {
        for count in [1, 31, 1000] {
            let x = edges(count, count);
            for op in EXACT {
                let name = format!("{dtype:?}, {count}, {op:?}");
                same_values(
                    &name,
                    &unary(&metal, dtype, op, &x),
                    &unary(&cpu, dtype, op, &x),
                    dtype,
                );
            }
            for op in NEAR {
                let name = format!("{dtype:?}, {count}, {op:?}");
                let x = values(count, count, 6.0);
                let [got, want] = [unary(&metal, dtype, op, &x), unary(&cpu, dtype, op, &x)]
                    .map(|b| floats(dtype, &b));
                near(
                    &name,
                    &got,
                    &want,
                    if dtype == DType::F32 {
                        1e-6
                    } else {
                        1.0 / 256.0
                    },
                );
            }
            let y = edges(count, count + 5);
            for op in [Binary::Add, Binary::Multiply] {
                let name = format!("{dtype:?}, {count}, {op:?}");
                same_values(
                    &name,
                    &binary(&metal, dtype, op, [&x, &y]),
                    &binary(&cpu, dtype, op, [&x, &y]),
                    dtype,
                );
            }
            for width in [1, 7, 64] {
                let (scales, x) = (values(count, 3, 2.0), edges(count * width, 4));
                let name = format!("{dtype:?}, {count} rows of {width}");
                same_values(
                    &name,
                    &scaled(&metal, dtype, width, [&scales, &x]),
                    &scaled(&cpu, dtype, width, [&scales, &x]),
                    dtype,
                );
            }
        }
    }
}

fn normed<B: Read + RmsNormOnce>(
    backend: &B,
    params: &NormParams,
    groups: Option<usize>,
    x: &[f32],
) -> Vec<u8> {
    let rows = x.len() / params.width;
    let input = upload(backend, params.dtype, &[rows, params.width], x);
    let weight = groups.map(|k| {
        let w: Vec<f32> = values(k * params.width, 9, 0.5)
            .iter()
            .map(|w| 1.0 + w)
            .collect();
        upload(backend, DType::F32, &[k, params.width], &w)
    });
    output(backend, &params.rows(rows), |batch, out| {
        backend.rms_norm_once(batch, params, weight.as_ref(), &input, out)
    })
    .unwrap()
}

#[test]
fn norms_that_round_once_agree_with_the_cpus() {
    let (cpu, metal) = (Cpu::new(), metal());
    for dtype in TYPES {
        // A head's width, an uneven one, one past the one-pass kernel's.
        for width in [128, 37, 4100] {
            for (rows, groups) in [(1, Some(1)), (8, Some(4)), (6, None), (3, Some(3))] {
                let params = NormParams {
                    dtype,
                    width,
                    eps: 1e-6,
                };
                let x = values(rows * width, width + rows, 3.0);
                let name = format!("{dtype:?}, {rows} rows of {width}, {groups:?}");
                let [got, want] = [
                    normed(&metal, &params, groups, &x),
                    normed(&cpu, &params, groups, &x),
                ]
                .map(|b| floats(dtype, &b));
                near(
                    &name,
                    &got,
                    &want,
                    if dtype == DType::F32 {
                        1e-5
                    } else {
                        1.0 / 128.0
                    },
                );
            }
        }
    }
}

#[test]
fn a_rows_norm_does_not_depend_on_the_others() {
    let metal = metal();
    let params = NormParams {
        dtype: DType::BF16,
        width: 300,
        eps: 1e-6,
    };
    let x = values(4 * 300, 2, 3.0);
    let all = normed(&metal, &params, Some(2), &x);
    let row = 300 * 2;
    let first = normed(&metal, &params, Some(2), &x[..2 * 300]);
    assert_eq!(&all[..2 * row], first.as_slice());
}

/// `x · matrixᵀ` in `f32` of `rows` rows of `t`, by a matrix of `t` of `[outputs, inputs]`.
fn wide<B: Read + Linear<Dense>>(
    backend: &B,
    t: DType,
    matrix: (&[f32], [usize; 2]),
    x: &[f32],
) -> Vec<f32> {
    wide_of(backend, [t, t], matrix, x)
}

/// The same, the matrix of `w`.
fn wide_of<B: Read + Linear<Dense>>(
    backend: &B,
    [w, t]: [DType; 2],
    matrix: (&[f32], [usize; 2]),
    x: &[f32],
) -> Vec<f32> {
    let (weights, [outputs, inputs]) = matrix;
    let bytes = as_bytes(w, weights);
    let view = TensorView::new(TensorDesc::new(w, [outputs, inputs]), &bytes).unwrap();
    let matrix = backend
        .matrix(&DenseMatrix::new(view).unwrap().into())
        .unwrap();
    let count = x.len() / inputs;
    let x = upload(backend, t, &[count, inputs], x);
    let out = output(
        backend,
        &TensorDesc::new(DType::F32, [count, outputs]),
        |batch, out| backend.matmul_wide(batch, t, WeightArithmetic::Stored, &matrix, &x, out),
    );
    floats(DType::F32, &out.unwrap())
}

/// A row's `f32` bits are the same whatever rows are beside it, across tile widths and in a partial last tile; and near the CPU's,
/// whose sums are in another order.
#[test]
fn f32_products_are_a_rows_own_and_near_the_cpus() {
    let (cpu, metal) = (Cpu::new(), metal());
    for t in TYPES {
        for [outputs, inputs] in [[37, 300], [515, 64], [3, 2050]] {
            let round = |v: Vec<f32>| -> Vec<f32> {
                v.into_iter()
                    .map(|v| {
                        if t == DType::BF16 {
                            bf16::from_f32(v).to_f32()
                        } else {
                            v
                        }
                    })
                    .collect()
            };
            let weights = round(values(outputs * inputs, 3, 0.5));
            let x = round(values(40 * inputs, 7, 2.0));
            let matrix = (&weights[..], [outputs, inputs]);
            let whole = wide(&metal, t, matrix, &x);
            let name = format!("{t:?}, [{outputs}, {inputs}]");
            near(&name, &whole, &wide(&cpu, t, matrix, &x), 1e-5);
            for (count, first) in [(1, 0), (2, 9), (3, 5), (4, 3), (8, 17), (9, 5), (33, 7)] {
                let got = wide(
                    &metal,
                    t,
                    matrix,
                    &x[first * inputs..(first + count) * inputs],
                );
                assert_eq!(
                    bits(&got),
                    bits(&whole[first * outputs..(first + count) * outputs]),
                    "{name}, {count} rows from {first}"
                );
            }
        }
    }
}

/// Weights of `f32` and rows of `bf16`, and the other way round: near the CPU's.
#[test]
fn f32_products_of_weights_and_rows_of_other_types_are_near_the_cpus() {
    let (cpu, metal) = (Cpu::new(), metal());
    let [outputs, inputs] = [37, 300];
    // Values of `t`: those of `f32` not all `bf16`'s, the first `1 + 2^-10`.
    let of = |t: DType, mut v: Vec<f32>| -> Vec<f32> {
        v[0] = 1.0 + 2_f32.powi(-10);
        if t == DType::BF16 {
            for v in &mut v {
                *v = bf16::from_f32(*v).to_f32();
            }
        }
        v
    };
    for types in [[DType::F32, DType::BF16], [DType::BF16, DType::F32]] {
        let weights = of(types[0], values(outputs * inputs, 3, 0.5));
        let x = of(types[1], values(9 * inputs, 7, 2.0));
        let matrix = (&weights[..], [outputs, inputs]);
        let got = wide_of(&metal, types, matrix, &x);
        near(
            &format!("{types:?}"),
            &got,
            &wide_of(&cpu, types, matrix, &x),
            1e-5,
        );
    }
}

/// The CPU's fixture of the head: `f32` logits of `bf16` rows, two of which tie in `bf16` and stay apart.
#[test]
fn f32_products_keep_apart_what_ties_in_bf16() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let file = Safetensors::read(
        &dir.join("../rheon-backend-cpu/tests/fixtures/deepseek_pieces.safetensors"),
    )
    .unwrap();
    let floats_of = |name: &str| file.require(name).unwrap().to_f32s().unwrap();
    let (x, weight, want) = (
        floats_of("head.x"),
        floats_of("head.weight"),
        floats_of("head.logits"),
    );
    let got = wide(&metal(), DType::BF16, (&weight, [12, 32]), &x);
    for (at, (g, w)) in got.iter().zip(&want).enumerate() {
        let (row, token) = (at / 12, at % 12);
        let terms = x[row * 32..][..32].iter().zip(&weight[token * 32..][..32]);
        let size: f64 = terms.map(|(x, w)| f64::from((x * w).abs())).sum();
        let bound = 33.0 * 2_f64.powi(-24) * size;
        assert!(
            f64::from((g - w).abs()) <= bound,
            "logit {at}: {g}, not {w} ± {bound}"
        );
    }
    for r in 0..3 {
        let (a, b) = (got[r * 12 + 4], got[r * 12 + 5]);
        assert_eq!(bf16::from_f32(a), bf16::from_f32(b), "row {r} ties in bf16");
        assert_eq!(
            a < b,
            want[r * 12 + 4] < want[r * 12 + 5],
            "row {r} keeps them apart"
        );
    }
}

/// Groups of several rows of dense matrices, which no kernel takes at once, and of widths that aren't whole words: each group's rows
/// are its own product's bytes, forward and transposed.
#[test]
fn grouped_products_of_several_rows_are_each_groups_own() {
    fn exact<B: ExactGroupedLinear<Dense>>(_: &B) {}
    let metal = metal();
    exact(&metal);
    let (groups, [outputs, inputs]) = (3, [37, 33]);
    let matrices: Vec<_> = (0..groups)
        .map(|g| {
            let weights = as_bytes(DType::BF16, &values(outputs * inputs, g, 0.5));
            let view =
                TensorView::new(TensorDesc::new(DType::BF16, [outputs, inputs]), &weights).unwrap();
            Linear::<Dense>::matrix(&metal, &DenseMatrix::new(view).unwrap().into()).unwrap()
        })
        .collect();
    let stored = WeightArithmetic::Stored;
    for (transposed, rows) in [false, true]
        .into_iter()
        .flat_map(|t| [1, 4, 9].map(|rows| (t, rows)))
    {
        let [from, to] = if transposed {
            [outputs, inputs]
        } else {
            [inputs, outputs]
        };
        let x = values(rows * groups * from, 5, 2.0);
        let input = upload(&metal, DType::BF16, &[rows * groups, from], &x);
        let desc = TensorDesc::new(DType::BF16, [rows, groups * to]);
        let got = output(&metal, &desc, |batch, out| {
            let grouped = if transposed {
                GroupedLinearTransposed::<Dense>::matmul_grouped_transposed
            } else {
                GroupedLinear::<Dense>::matmul_grouped
            };
            grouped(&metal, batch, DType::BF16, stored, &matrices, &input, out)
        })
        .unwrap();

        let width = to * 2;
        for (group, matrix) in matrices.iter().enumerate() {
            let own: Vec<f32> = (x.chunks_exact(from).skip(group).step_by(groups))
                .flatten()
                .copied()
                .collect();
            let own = upload(&metal, DType::BF16, &[rows, from], &own);
            let desc = TensorDesc::new(DType::BF16, [rows, to]);
            let want = output(&metal, &desc, |batch, out| {
                let alone = if transposed {
                    Linear::<Dense>::matmul_transposed
                } else {
                    Linear::<Dense>::matmul
                };
                alone(&metal, batch, DType::BF16, stored, matrix, &own, out)
            })
            .unwrap();
            let got: Vec<u8> = (got.chunks_exact(width).skip(group).step_by(groups))
                .flatten()
                .copied()
                .collect();
            assert_eq!(got, want, "{transposed}, {rows} rows, group {group}");
        }
    }
}
