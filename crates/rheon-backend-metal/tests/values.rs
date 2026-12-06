//! Functions of values, and norms that round once, against the CPU's.

#![cfg(target_os = "macos")]

use rheon_backend_cpu::Backend as Cpu;
use rheon_core::{DType, TensorDesc};
use rheon_layers_base::{Binary, Elementwise, NormParams, RmsNormOnce, Unary};

use both::{Read, metal, output, upload, values};
use rows::{floats, gpu::near};

mod both;
mod rows;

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
