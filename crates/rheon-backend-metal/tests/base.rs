//! The rest of `base` against MLX's answers on a GPU, byte for byte; see `fixtures/generate_base.py`.

#![cfg(target_os = "macos")]

use std::assert_matches;

use half::bf16;
use rheon_backend_metal::{Backend, Buffer};
use rheon_core::{
    Backend as _, Batch as _, Completion as _, DType, Dense, DenseMatrix, DeviceBuffer as _, Error,
    Queue as _, TensorView,
    WeightArithmetic::{self, Rounded, Stored},
};
use rheon_layers::base::{
    Add as _, BestTokens as _, DecideTokens as _, Embedding, Linear, NormParams, RmsNorm as _,
};
use rheon_quant_mlx::{Affine, AffineParams, AffineTensors, AffineWeight};
use rheon_testing::{
    device::output_over as run,
    values::{floats, repeated as pattern, rows_desc as desc, rows_view as view, same},
};
use rheon_weights_safetensors::Safetensors;

type File = Safetensors<&'static [u8]>;

fn open() -> File {
    Safetensors::parse(include_bytes!("fixtures/mlx_base.safetensors").as_slice()).unwrap()
}

/// The first parts of the names of the tensors that end in `.part`.
fn cases(file: &File, prefix: &str, part: &str) -> Vec<String> {
    let names = file.names().map(str::to_string);
    let mut cases: Vec<String> = names
        .filter_map(|name| name.strip_suffix(part).map(str::to_string))
        .filter_map(|name| name.strip_suffix('.').map(str::to_string))
        .filter(|name| name.starts_with(prefix))
        .collect();
    cases.sort();
    cases
}

fn dense_product(
    backend: &Backend,
    weight: &TensorView<'_>,
    transposed: bool,
    arithmetic: WeightArithmetic,
    x: &TensorView<'_>,
) -> Vec<u8> {
    let tensors = DenseMatrix::new(weight.clone()).unwrap();
    let matrix = Linear::<Dense>::matrix(backend, &tensors.clone().into()).unwrap();
    let [outputs, inputs] = weight.desc().shape[..] else {
        panic!("not a matrix")
    };
    let (dtype, rows) = (x.desc().dtype, x.desc().shape[0]);
    let input = backend.upload(x).unwrap();
    let width = if transposed { inputs } else { outputs };
    run(backend, &desc(dtype, rows, width), 0xee, |batch, out| {
        if transposed {
            let (m, x) = (&matrix, &input);
            Linear::<Dense>::matmul_transposed(backend, batch, dtype, arithmetic, m, x, out)
        } else {
            Linear::<Dense>::matmul(backend, batch, dtype, arithmetic, &matrix, &input, out)
        }
    })
}

fn sizes(case: &str) -> [usize; 2] {
    let sizes = case.split('.').nth(1).unwrap();
    let (outputs, inputs) = sizes.split_once('x').unwrap();
    [outputs.parse().unwrap(), inputs.parse().unwrap()]
}

#[test]
fn dense_products_equal_mlxs_for_each_row_alone() {
    let backend = Backend::new().unwrap();
    let file = open();
    let cases = cases(&file, "dense.", "weight");
    assert_eq!(cases.len(), 22);
    for case in cases {
        let get = |part: &str| file.get(&format!("{case}.{part}")).unwrap();
        let weight = get("weight");
        let dtype = weight.desc().dtype;
        // A matrix that isn't quantized has the same product with either kind of weight.
        for arithmetic in [Stored, Rounded] {
            let got = dense_product(&backend, &weight, false, arithmetic, &get("x"));
            same(
                &format!("{case}, forward"),
                &got,
                get("forward").bytes(),
                dtype,
            );
            let got = dense_product(&backend, &weight, true, arithmetic, &get("y"));
            same(&format!("{case}, back"), &got, get("back").bytes(), dtype);
        }
    }
}

#[test]
fn large_dense_products_equal_mlxs() {
    let backend = Backend::new().unwrap();
    let file = open();
    let cases = cases(&file, "large.", "table");
    assert_eq!(cases.len(), 12);
    for case in cases {
        let get = |part: &str| file.get(&format!("{case}.{part}")).unwrap();
        let [outputs, inputs] = sizes(&case);
        let bytes = pattern(get("table").bytes(), 2, outputs, inputs);
        let weight = view(DType::BF16, outputs, &bytes);
        let got = dense_product(&backend, &weight, false, Stored, &get("x"));
        same(
            &format!("{case}, forward"),
            &got,
            get("forward").bytes(),
            DType::BF16,
        );
        let got = dense_product(&backend, &weight, true, Stored, &get("y"));
        same(
            &format!("{case}, back"),
            &got,
            get("back").bytes(),
            DType::BF16,
        );
    }
}

/// Also with one output, where the answer isn't MLX's.
#[test]
fn dense_rows_are_independent() {
    let backend = Backend::new().unwrap();
    let file = open();
    let mut weights: Vec<_> = cases(&file, "dense.", "weight")
        .iter()
        .map(|case| file.get(&format!("{case}.weight")).unwrap())
        .collect();
    let one = weights[0].slice(0..1).unwrap();
    weights.push(one);
    for weight in weights {
        let [outputs, inputs] = weight.desc().shape[..] else {
            panic!("not a matrix")
        };
        let dtype = weight.desc().dtype;
        for (transposed, width) in [(false, inputs), (true, outputs)] {
            let bytes: Vec<u8> = (0..3 * width)
                .flat_map(|i| {
                    let value = f32::from(u16::try_from(i * 37 % 101).unwrap()) / 16.0 - 3.0;
                    match dtype {
                        DType::F32 => value.to_le_bytes().to_vec(),
                        _ => bf16::from_f32(value).to_le_bytes().to_vec(),
                    }
                })
                .collect();
            let x = view(dtype, 3, &bytes);
            let all = dense_product(&backend, &weight, transposed, Stored, &x);
            let rows: Vec<u8> = (0..3)
                .flat_map(|row| {
                    let x = x.slice(row..row + 1).unwrap();
                    dense_product(&backend, &weight, transposed, Stored, &x)
                })
                .collect();
            assert_eq!(all, rows, "[{outputs}, {inputs}], {transposed}");
        }
    }
}

#[track_caller]
fn close(name: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{name}");
    let largest = want.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
    for (g, w) in got.iter().zip(want) {
        assert!(
            (g - w).abs() <= largest / 64.0,
            "{name}: {g} instead of {w}"
        );
    }
}

#[test]
fn dense_products_and_norms_agree_with_their_definitions() {
    let backend = Backend::new().unwrap();
    let file = open();
    for case in cases(&file, "dense.", "weight") {
        let get = |part: &str| file.get(&format!("{case}.{part}")).unwrap();
        let (weight, x) = (get("weight"), get("x"));
        let dtype = x.desc().dtype;
        let got = dense_product(&backend, &weight, false, Stored, &x);
        let (weight, x) = (weight.to_f32s().unwrap(), x.to_f32s().unwrap());
        let [_, inputs] = sizes(&case);
        let dot = |x: &[f32], w: &[f32]| x.iter().zip(w).map(|(x, w)| x * w).sum::<f32>();
        let want: Vec<f32> = x
            .chunks(inputs)
            .flat_map(|x| weight.chunks(inputs).map(move |w| dot(x, w)))
            .collect();
        close(&case, &floats(dtype, &got), &want);
    }
    for case in cases(&file, "norm.", "norm") {
        let get = |part: &str| file.get(&format!("{case}.{part}")).unwrap();
        let (x, weight) = (get("x"), get("weight").to_f32s().unwrap());
        let width = weight.len();
        let want: Vec<f32> = x
            .to_f32s()
            .unwrap()
            .chunks(width)
            .flat_map(|x| {
                let squares: f32 = x.iter().map(|x| x * x).sum();
                #[expect(clippy::cast_precision_loss, reason = "widths are small")]
                let inverse = (squares / width as f32 + EPS).sqrt().recip();
                x.iter().zip(&weight).map(move |(x, w)| w * x * inverse)
            })
            .collect();
        close(
            &case,
            &floats(x.desc().dtype, &norm(&backend, &x, &get("weight"))),
            &want,
        );
    }
}

/// Embeds `tokens` from a quantized matrix.
fn embed(
    backend: &Backend,
    tensors: &AffineTensors<'_>,
    dtype: DType,
    tokens: &Buffer,
    cols: usize,
) -> Vec<u8> {
    let matrix = Linear::<Affine>::matrix(backend, tensors).unwrap();
    let count = tokens.byte_len() / 4;
    run(backend, &desc(dtype, count, cols), 0xee, |batch, out| {
        Embedding::<Affine>::embed(backend, batch, dtype, &matrix, tokens, out)
    })
}

fn quantized<'a>(file: &'a File, case: &str, bits: u8, group: usize) -> AffineTensors<'a> {
    let get = |part: &str| file.get(&format!("{case}.{part}")).unwrap();
    let (weight, scales, biases) = (get("weight"), get("scales"), get("biases"));
    let params = AffineParams::new(bits, group).unwrap();
    AffineTensors::Quantized {
        shape: params
            .shape(weight.desc(), scales.desc(), biases.desc())
            .unwrap(),
        weight,
        scales,
        biases,
        params,
    }
}

fn tokens(backend: &Backend, tokens: &[u32]) -> Buffer {
    let bytes: Vec<u8> = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
    backend.upload(&view(DType::U32, 1, &bytes)).unwrap()
}

#[test]
fn quantized_embeddings_equal_mlxs() {
    let backend = Backend::new().unwrap();
    let file = open();
    let cases = cases(&file, "embed.", "tokens");
    assert_eq!(cases.len(), 24);
    for case in cases {
        let get = |part: &str| file.get(&format!("{case}.{part}")).unwrap();
        let mut parts = case.split('.').skip(1);
        let bits = parts.next().unwrap().parse().unwrap();
        let group = parts.next().unwrap().parse().unwrap();
        let tensors = quantized(&file, &case, bits, group);
        let tokens = backend.upload(&get("tokens")).unwrap();
        for (dtype, part) in [(DType::BF16, "bf16"), (DType::F32, "f32")] {
            let got = embed(&backend, &tensors, dtype, &tokens, 128);
            same(&format!("{case} to {part}"), &got, get(part).bytes(), dtype);
        }
    }
}

#[test]
fn embeddings_equal_mlxs_at_halfway_points() {
    let backend = Backend::new().unwrap();
    let file = open();
    let mut differ = 0;
    for case in ["tie.bf16", "tie.f32"] {
        let get = |part: &str| file.get(&format!("{case}.{part}")).unwrap();
        let tensors = quantized(&file, case, 4, 32);
        let rows = u32::try_from(get("weight").desc().shape[0]).unwrap();
        let every = tokens(&backend, &(0..rows).collect::<Vec<_>>());
        for (dtype, part) in [(DType::BF16, "bf16"), (DType::F32, "f32")] {
            let got = embed(&backend, &tensors, dtype, &every, 32);
            same(&format!("{case} to {part}"), &got, get(part).bytes(), dtype);
        }
        // The rounding to the scales' type shows in `f32`.
        let AffineTensors::Quantized {
            weight,
            scales,
            biases,
            params,
            ..
        } = &tensors
        else {
            unreachable!()
        };
        let cpu = AffineWeight::new(weight, scales, biases, *params).unwrap();
        let unrounded = cpu.dequantize();
        let rounded = get("f32").to_f32s().unwrap();
        let pairs = unrounded.iter().zip(&rounded);
        differ += pairs.filter(|(a, b)| a.to_bits() != b.to_bits()).count();
    }
    assert!(differ > 0);
}

#[test]
fn unquantized_embeddings_are_the_stored_rows() {
    let backend = Backend::new().unwrap();
    let values: Vec<f32> = [
        1.0,
        1.0 + 1.0 / 256.0,
        1.0 + 3.0 / 256.0,
        -0.1,
        3.0e-5,
        1.0e9,
        0.0,
        7.5,
    ]
    .into();
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let matrix = DenseMatrix::new(view(DType::F32, 2, &bytes)).unwrap();
    let matrix = Linear::<Dense>::matrix(&backend, &matrix.into()).unwrap();
    let ids = tokens(&backend, &[1, 0, 1]);
    let rows = [&values[4..], &values[..4], &values[4..]].concat();
    for dtype in [DType::F32, DType::BF16] {
        let got = run(&backend, &desc(dtype, 3, 4), 0xee, |batch, out| {
            Embedding::<Dense>::embed(&backend, batch, dtype, &matrix, &ids, out)
        });
        let want: Vec<u8> = rows
            .iter()
            .flat_map(|v| match dtype {
                DType::F32 => v.to_le_bytes().to_vec(),
                _ => bf16::from_f32(*v).to_le_bytes().to_vec(),
            })
            .collect();
        same("dense embedding", &got, &want, dtype);
    }
    // Also through a checkpoint's format that leaves some matrices unquantized.
    let tensors = AffineTensors::Dense(
        DenseMatrix::new(view(DType::F32, 2, &bytes))
            .unwrap()
            .into(),
    );
    let got = embed(&backend, &tensors, DType::F32, &ids, 4);
    assert_eq!(floats(DType::F32, &got), rows);
}

#[test]
fn unknown_tokens_fail_their_batch_and_nothing_after_them_runs() {
    let backend = Backend::new().unwrap();
    let queue = backend.new_queue().unwrap();
    let file = open();
    let matrix = quantized(&file, "embed.4.64.bf16", 4, 64);
    let matrix = Linear::<Affine>::matrix(&backend, &matrix).unwrap();
    for bad in [24, u32::MAX] {
        let ids = tokens(&backend, &[3, bad]);
        let seven = backend.upload(&view(DType::U8, 1, &[7])).unwrap();
        let byte = desc(DType::U8, 1, 1);
        let mut out = backend.alloc(&desc(DType::BF16, 2, 128)).unwrap();
        let [mut before, mut after] = [0, 1].map(|_| backend.alloc(&byte).unwrap());
        let mut batch = queue.batch();
        batch.copy(&seven, &mut before).unwrap();
        Embedding::<Affine>::embed(&backend, &mut batch, DType::BF16, &matrix, &ids, &mut out)
            .unwrap();
        batch.copy(&seven, &mut after).unwrap();
        let done = queue.commit(batch);
        assert_matches!(done.wait_host(), Err(Error::Upstream(e)) if matches!(*e, Error::Shape(_)));
        assert_eq!((before.to_bytes(), after.to_bytes()), (vec![7], vec![0]));
        assert!(out.to_bytes().iter().all(|&b| b == 0));
        assert!(!ids.in_use());
    }
}

/// Tokens that the GPU wrote earlier, in the same batch or the one before it, are the ones checked and embedded.
#[test]
fn tokens_written_earlier_are_checked_after_the_write() {
    let backend = Backend::new().unwrap();
    let file = open();
    let tensors = quantized(&file, "embed.4.64.bf16", 4, 64);
    let matrix = Linear::<Affine>::matrix(&backend, &tensors).unwrap();
    let good = tokens(&backend, &[5, 2]);
    let bad = tokens(&backend, &[5, 99]);
    let want = embed(&backend, &tensors, DType::BF16, &good, 128);
    // In the same batch, in the one before it, and in that one without waiting for it: the read waits by itself.
    for (separate, waits) in [(false, false), (true, true), (true, false)] {
        for (source, fails) in [(&good, false), (&bad, true)] {
            let queue = backend.new_queue().unwrap();
            let mut ids = backend.alloc(&desc(DType::U32, 1, 2)).unwrap();
            let mut out = backend.alloc(&desc(DType::BF16, 2, 128)).unwrap();
            let mut batch = queue.batch();
            batch.copy(source, &mut ids).unwrap();
            if separate {
                let first = queue.commit(batch);
                batch = queue.batch();
                if waits {
                    batch.wait(&first);
                }
            }
            Embedding::<Affine>::embed(&backend, &mut batch, DType::BF16, &matrix, &ids, &mut out)
                .unwrap();
            let done = queue.commit(batch).wait_host();
            assert_eq!(done.is_err(), fails, "{separate}, {waits}");
            if !fails {
                assert_eq!(out.to_bytes(), want);
            }
        }
    }
}

/// Rows of a quantized product may depend on each other, so it can't pass for a dense one.
#[test]
fn quantized_matrices_are_not_dense_ones() {
    let backend = Backend::new().unwrap();
    let queue = backend.new_queue().unwrap();
    let file = open();
    let matrix = quantized(&file, "embed.4.64.bf16", 4, 64);
    let matrix = Linear::<Affine>::matrix(&backend, &matrix).unwrap();
    let buffer = |len| backend.alloc(&desc(DType::BF16, 1, len)).unwrap();
    let (mut wide, mut narrow) = (buffer(128), buffer(24));
    let ids = tokens(&backend, &[1]);
    let mut batch = queue.batch();
    let dtype = DType::BF16;
    let got = [
        Linear::<Dense>::matmul(
            &backend,
            &mut batch,
            dtype,
            Rounded,
            &matrix,
            &wide,
            &mut narrow,
        ),
        Linear::<Dense>::matmul_transposed(
            &backend, &mut batch, dtype, Stored, &matrix, &narrow, &mut wide,
        ),
        Embedding::<Dense>::embed(&backend, &mut batch, dtype, &matrix, &ids, &mut wide),
    ];
    for got in got {
        assert_matches!(got, Err(Error::Unsupported(_)));
    }
    assert!(!wide.in_use() && !narrow.in_use() && !ids.in_use());
}

#[test]
fn sums_equal_mlxs() {
    let backend = Backend::new().unwrap();
    let file = open();
    for (case, dtype) in [("sum.bf16", DType::BF16), ("sum.f32", DType::F32)] {
        let get = |part: &str| file.get(&format!("{case}.{part}")).unwrap();
        let [a, b] = ["a", "b"].map(|part| backend.upload(&get(part)).unwrap());
        let got = run(&backend, get("sum").desc(), 0xee, |batch, out| {
            backend.add(batch, dtype, &a, &b, out)
        });
        same(case, &got, get("sum").bytes(), dtype);
    }
}

const EPS: f32 = 1e-5;

fn norm(backend: &Backend, x: &TensorView<'_>, weight: &TensorView<'_>) -> Vec<u8> {
    let params = NormParams {
        dtype: x.desc().dtype,
        width: weight.desc().numel(),
        eps: EPS,
    };
    let [x_, weight] = [x, weight].map(|tensor| backend.upload(tensor).unwrap());
    run(backend, x.desc(), 0xee, |batch, out| {
        backend.rms_norm(batch, &params, &weight, &x_, out)
    })
}

#[test]
fn norms_equal_mlxs() {
    let backend = Backend::new().unwrap();
    let file = open();
    let cases = cases(&file, "norm.", "norm");
    assert_eq!(cases.len(), 30);
    for case in cases {
        let get = |part: &str| file.get(&format!("{case}.{part}")).unwrap();
        let got = norm(&backend, &get("x"), &get("weight"));
        same(&case, &got, get("norm").bytes(), get("x").desc().dtype);
    }
}

#[test]
fn norms_round_before_and_after_their_weight() {
    let backend = Backend::new().unwrap();
    let file = open();
    let cases = cases(&file, "staged.", "norm");
    assert_eq!(cases.len(), 4);
    for case in cases {
        let get = |part: &str| file.get(&format!("{case}.{part}")).unwrap();
        let got = norm(&backend, &get("x"), &get("weight"));
        same(&case, &got, get("norm").bytes(), DType::BF16);
    }
}

#[test]
fn norm_rows_are_independent() {
    let backend = Backend::new().unwrap();
    let file = open();
    for case in cases(&file, "norm.", "norm") {
        let get = |part: &str| file.get(&format!("{case}.{part}")).unwrap();
        let x = get("x");
        let all = norm(&backend, &x, &get("weight"));
        let second = norm(&backend, &x.slice(1..2).unwrap(), &get("weight"));
        assert_eq!(all[second.len()..], second, "{case}");
    }
}

#[test]
fn operations_check_their_types_and_sizes() {
    let backend = Backend::new().unwrap();
    let queue = backend.new_queue().unwrap();
    let mut batch = queue.batch();
    let buffer = |dtype, len| backend.alloc(&desc(dtype, 1, len)).unwrap();
    let (a, b, mut out) = (
        buffer(DType::BF16, 8),
        buffer(DType::BF16, 7),
        buffer(DType::BF16, 8),
    );
    let got = backend.add(&mut batch, DType::BF16, &a, &b, &mut out);
    assert_matches!(got, Err(Error::Shape(_)));
    let got = backend.add(&mut batch, DType::F16, &a, &a, &mut out);
    assert_matches!(got, Err(Error::Unsupported(_)));
    let params = NormParams {
        dtype: DType::BF16,
        width: 8,
        eps: EPS,
    };
    let (good, short) = (buffer(DType::F32, 8), buffer(DType::F32, 7));
    let got = backend.rms_norm(&mut batch, &params, &short, &a, &mut out);
    assert_matches!(got, Err(Error::Shape(_)));
    let got = backend.rms_norm(&mut batch, &params, &good, &b, &mut out);
    assert_matches!(got, Err(Error::Shape(_)));

    let bytes = [0; 16];
    let matrix = DenseMatrix::new(view(DType::BF16, 2, &bytes)).unwrap();
    let matrix = Linear::<Dense>::matrix(&backend, &matrix.into()).unwrap();
    let (x, mut y) = (buffer(DType::F32, 4), buffer(DType::F32, 2));
    let got = Linear::<Dense>::matmul(
        &backend,
        &mut batch,
        DType::F32,
        Stored,
        &matrix,
        &x,
        &mut y,
    );
    assert_matches!(got, Err(Error::Unsupported(_)));
    let (x, mut y) = (buffer(DType::BF16, 4), buffer(DType::BF16, 3));
    let got = Linear::<Dense>::matmul(
        &backend,
        &mut batch,
        DType::BF16,
        Stored,
        &matrix,
        &x,
        &mut y,
    );
    assert_matches!(got, Err(Error::Shape(_)));
    let ids = tokens(&backend, &[0]);
    let got = Embedding::<Dense>::embed(&backend, &mut batch, DType::BF16, &matrix, &ids, &mut y);
    assert_matches!(got, Err(Error::Shape(_)));

    let half = DenseMatrix::new(view(DType::F16, 2, &bytes)).unwrap();
    let got = Linear::<Dense>::matrix(&backend, &half.clone().into());
    assert_matches!(got.map(|_| ()), Err(Error::Unsupported(_)));
    // Nothing was recorded.
    assert!(!a.in_use() && !out.in_use() && !ids.in_use());
    queue.commit(batch).wait_host().unwrap();
}

/// Each row's best token on the GPU is the reference's: ties to the lowest index, a NaN anywhere marked, in rows of any width.
#[test]
fn best_tokens_equal_the_reference() {
    let backend = Backend::new().unwrap();
    for width in [1, 5, 33, 1000, 154_880] {
        let rows = 6;
        // Values that tie often, a row of one value, a row with a NaN, and one of minus infinity.
        let mut values: Vec<f32> = (0..rows * width)
            .map(|i| f32::from(u8::try_from((i * 7919) % 13).unwrap()) - 6.0)
            .collect();
        values[width..2 * width].fill(1.5);
        values[2 * width + width / 2] = f32::NAN;
        values[3 * width..4 * width].fill(f32::NEG_INFINITY);
        // A row whose best is in its last column alone, and one with a pair that only ties once rounded to bf16.
        values[4 * width..].fill(-8.0);
        values[5 * width - 1] = 9.0;
        if width > 2 {
            values[5 * width] = 10.0;
            values[5 * width + 1] = 10.0 + 1.0 / 1024.0;
        }
        for dtype in [DType::F32, DType::BF16] {
            let bytes: Vec<u8> = match dtype {
                DType::F32 => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
                _ => values
                    .iter()
                    .flat_map(|v| bf16::from_f32(*v).to_le_bytes())
                    .collect(),
            };
            let scores = backend.upload(&view(dtype, rows, &bytes)).unwrap();
            let got = run(&backend, &desc(DType::U32, rows, 1), 0xee, |batch, out| {
                backend.best_tokens(batch, dtype, width, &scores, out)
            });
            let got: Vec<u32> = got
                .as_chunks::<4>()
                .0
                .iter()
                .map(|w| u32::from_le_bytes(*w))
                .collect();
            // What is stored: rounded to bf16 where it is that.
            let stored: Vec<f32> = match dtype {
                DType::F32 => values.clone(),
                _ => values.iter().map(|v| bf16::from_f32(*v).to_f32()).collect(),
            };
            let want: Vec<u32> = stored
                .chunks(width)
                .map(|row| rheon_core::best_token(row.iter().copied()))
                .collect();
            assert_eq!(got, want, "{width} {dtype:?}");
        }
    }
}

/// A check decided on the GPU is the reference's decision, with the tokens after the pairs and the record; the pair it names is copied
/// by that index; one past the rows copies the first.
#[test]
fn decisions_equal_the_reference() {
    let backend = Backend::new().unwrap();
    let words =
        |values: &[u32]| -> Vec<u8> { values.iter().flat_map(|w| w.to_le_bytes()).collect() };
    let read = |bytes: Vec<u8>| -> Vec<u32> {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| u32::from_le_bytes(*w))
            .collect()
    };
    let nan = rheon_core::NOT_A_NUMBER;
    let cases: [(&[u32], &[u32]); 5] = [
        (&[7, 9], &[3, 7]),
        (&[8, 9], &[3, 7]),
        (&[7, 9, 4], &[3, 7, 9]),
        (&[nan, 9], &[3, 7]),
        (&[8, nan], &[3, 7]),
    ];
    for (picks, tokens) in cases {
        for waited in [false, true] {
            let room = tokens.len() + usize::from(waited);
            let up = |values: &[u32]| {
                backend
                    .upload(&view(DType::U32, values.len(), &words(values)))
                    .unwrap()
            };
            let (picks_on, tokens_on) = (up(picks), up(tokens));
            let mut record = backend.alloc(&desc(DType::U32, 4, 1)).unwrap();
            let mut copy = backend.alloc(&desc(DType::U32, 4, 1)).unwrap();
            let after = run(
                &backend,
                &desc(DType::U32, room, 1),
                0xee,
                |batch, after| {
                    let records = [&mut record, &mut copy];
                    backend.decide(batch, &picks_on, &tokens_on, waited, records, after)
                },
            );
            let decision = rheon_core::decide(picks, tokens);
            assert_eq!(
                read(after),
                rheon_core::tokens_after(tokens, &decision, waited, room),
                "{picks:?} {tokens:?} {waited}"
            );
            for record in [&record, &copy] {
                assert_eq!(
                    read(record.to_bytes()),
                    decision.record(waited),
                    "{picks:?} {tokens:?} {waited}"
                );
            }
            assert_eq!(
                backend
                    .read_decision(&record, tokens.len(), waited)
                    .unwrap(),
                decision
            );
        }
    }
}

/// The chosen row is summed as `add` sums, read where it is.
#[test]
fn rows_by_index_are_added_in_place() {
    let backend = Backend::new().unwrap();
    let words =
        |values: &[u32]| -> Vec<u8> { values.iter().flat_map(|w| w.to_le_bytes()).collect() };
    let up = |values: &[f32]| {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        backend.upload(&view(DType::F32, 3, &bytes)).unwrap()
    };
    let (a, b) = (
        up(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        up(&[10.0, 20.0, 30.0, 40.0, 50.0, 60.0]),
    );
    for (at, want) in [(1, [33.0, 44.0]), (2, [55.0, 66.0]), (3, [11.0, 22.0])] {
        let index = backend
            .upload(&view(DType::U32, 2, &words(&[9, at])))
            .unwrap();
        let got = run(&backend, &desc(DType::F32, 1, 2), 0xee, |batch, out| {
            backend.add_row_at(batch, DType::F32, 2, [&a, &b], (&index, 1), out)
        });
        assert_eq!(floats(DType::F32, &got), want);
    }
    // Nothing to add, rows unlike, or no word to say where, is refused before anything is recorded.
    let index = backend.upload(&view(DType::U32, 1, &words(&[0]))).unwrap();
    let mut out = backend.alloc(&desc(DType::F32, 1, 2)).unwrap();
    let empty = backend.alloc(&desc(DType::F32, 0, 2)).unwrap();
    let short = backend.alloc(&desc(DType::F32, 2, 2)).unwrap();
    let mut batch = backend.new_queue().unwrap().batch();
    for (rows, at) in [
        ([&empty, &empty], 0),
        ([&a, &short], 0),
        ([&a, &b], usize::MAX),
        ([&a, &b], 1),
    ] {
        assert!(
            backend
                .add_row_at(&mut batch, DType::F32, 2, rows, (&index, at), &mut out)
                .is_err()
        );
    }
    // A row too wide for its bytes to be counted.
    let one = backend.alloc(&desc(DType::F32, 1, 1)).unwrap();
    let mut out = backend.alloc(&desc(DType::F32, 1, 1)).unwrap();
    let wide = usize::MAX / 4 + 2;
    let got = backend.add_row_at(
        &mut batch,
        DType::F32,
        wide,
        [&one, &one],
        (&index, 0),
        &mut out,
    );
    assert_matches!(got, Err(Error::Shape(_)));
}

/// Tokens that the GPU wrote are embedded as checked tokens are; one out of range fails the batch.
#[test]
fn written_tokens_are_checked_on_the_gpu() {
    let backend = Backend::new().unwrap();
    let values: Vec<f32> = (0..12)
        .map(|i| f32::from(u8::try_from(i).unwrap()))
        .collect();
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let matrix = DenseMatrix::new(view(DType::F32, 3, &bytes)).unwrap();
    let matrix = Linear::<Dense>::matrix(&backend, &matrix.into()).unwrap();
    let embed = |ids: &[u32], written: bool| {
        let ids = tokens(&backend, ids);
        let queue = backend.new_queue().unwrap();
        let mut out = backend.alloc(&desc(DType::F32, 2, 4)).unwrap();
        let mut batch = queue.batch();
        if written {
            Embedding::<Dense>::embed_written(
                &backend,
                &mut batch,
                DType::F32,
                &matrix,
                &ids,
                &mut out,
            )
            .unwrap();
        } else {
            Embedding::<Dense>::embed(&backend, &mut batch, DType::F32, &matrix, &ids, &mut out)
                .unwrap();
        }
        queue.commit(batch).wait_host().map(|()| out.to_bytes())
    };
    assert_eq!(
        embed(&[2, 0], true).unwrap(),
        embed(&[2, 0], false).unwrap()
    );
    assert_matches!(embed(&[2, 3], true), Err(_));
}

#[test]
fn written_tokens_are_checked_by_quantized_embeddings() {
    let backend = Backend::new().unwrap();
    let file = open();
    let matrix = quantized(&file, "embed.4.64.bf16", 4, 64);
    let matrix = Linear::<Affine>::matrix(&backend, &matrix).unwrap();
    let embed = |ids: &[u32], written: bool| {
        let ids = tokens(&backend, ids);
        let queue = backend.new_queue().unwrap();
        let mut out = backend.alloc(&desc(DType::BF16, 2, 128)).unwrap();
        let mut batch = queue.batch();
        if written {
            Embedding::<Affine>::embed_written(
                &backend,
                &mut batch,
                DType::BF16,
                &matrix,
                &ids,
                &mut out,
            )
        } else {
            Embedding::<Affine>::embed(&backend, &mut batch, DType::BF16, &matrix, &ids, &mut out)
        }
        .unwrap();
        queue.commit(batch).wait_host().map(|()| out.to_bytes())
    };
    assert_eq!(
        embed(&[23, 0], true).unwrap(),
        embed(&[23, 0], false).unwrap()
    );
    for bad in [24, u32::MAX] {
        assert_matches!(embed(&[3, bad], true), Err(Error::Upstream(_)), "{bad}");
    }
}
