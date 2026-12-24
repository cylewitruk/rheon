//! Quantized products against MLX's answers on a GPU, byte for byte; see `fixtures/generate_affine.py`.

#![cfg(target_os = "macos")]

use std::assert_matches;

use rheon_backend_metal::{Backend, Matrix};
use rheon_core::{
    Backend as _, Completion as _, DType, Error, HostMatrix as _, Queue as _, TensorDesc,
    TensorView,
    WeightArithmetic::{self, Fused, Rounded, Stored},
};
use rheon_layers::base::Linear;
use rheon_quant_mlx::{Affine, AffineParams, AffineTensors, AffineWeight, testing};
use rheon_weights_safetensors::Safetensors;

type File = Safetensors<&'static [u8]>;

const MLX: &[u8] = include_bytes!("fixtures/mlx_affine.safetensors");

const BF16_CASES: [&str; 27] = [
    "8x64.4.64.bf16",
    "70x64.2.32.bf16",
    "64x128.8.64.bf16",
    "67x128.1.128.bf16",
    "24x512.4.64.bf16",
    "21x512.4.128.bf16",
    "10x256.8.32.bf16",
    "16x512.2.64.bf16",
    "9x2048.1.64.bf16",
    "30x192.4.64.bf16",
    "5x320.4.64.bf16",
    "33x96.8.32.bf16",
    "17x384.2.128.bf16",
    "3x64.1.32.bf16",
    "12x1024.1.64.bf16",
    "24x512.3.64.bf16",
    "21x512.5.128.bf16",
    "10x256.6.32.bf16",
    "16x1024.3.32.bf16",
    "9x512.6.64.bf16",
    "30x192.3.64.bf16",
    "5x320.5.64.bf16",
    "33x96.6.32.bf16",
    "17x384.5.128.bf16",
    "8x128.3.128.bf16",
    "70x64.6.64.bf16",
    "8x128.5.128.bf16",
];
/// Cases whose stored and rounded products are the same bytes.
const EXACT: [&str; 3] = ["70x64.2.32.bf16", "16x512.2.64.bf16", "17x384.2.128.bf16"];
const F32_CASES: [&str; 9] = [
    "24x512.4.64.f32",
    "70x128.8.64.f32",
    "30x192.2.64.f32",
    "24x512.3.64.f32",
    "70x128.6.64.f32",
    "30x192.5.64.f32",
    "20x128.3.32.f32",
    "12x512.5.64.f32",
    "9x256.6.32.f32",
];

/// The direction of a product.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Direction {
    Forward,
    Transposed,
}
use Direction::{Forward, Transposed};

fn open(bytes: &'static [u8]) -> File {
    Safetensors::parse(bytes).unwrap()
}

/// The matrix called `name`, with its bits and group size.
fn tensors<'a, S: AsRef<[u8]>>(
    file: &'a Safetensors<S>,
    name: &str,
    bits: u8,
    group: usize,
) -> AffineTensors<'a> {
    let get = |part: &str| file.get(&format!("{name}.{part}")).unwrap();
    let params = AffineParams::new(bits, group).unwrap();
    let (weight, scales, biases) = (get("weight"), get("scales"), get("biases"));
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

/// The matrix of a case, whose name says its bits and group size.
fn case<'a, S: AsRef<[u8]>>(file: &'a Safetensors<S>, name: &str) -> AffineTensors<'a> {
    let mut parts = name.split('.').skip(1);
    let bits = parts.next().unwrap().parse().unwrap();
    let group = parts.next().unwrap().parse().unwrap();
    tensors(file, name, bits, group)
}

fn matrix(backend: &Backend, tensors: &AffineTensors<'_>) -> Matrix {
    Linear::<Affine>::matrix(backend, tensors).unwrap()
}

/// A product of the rows `x`, whose type is the activations'.
fn product(
    backend: &Backend,
    tensors: &AffineTensors<'_>,
    direction: Direction,
    arithmetic: WeightArithmetic,
    x: &TensorView<'_>,
) -> Vec<u8> {
    let matrix = matrix(backend, tensors);
    let [rows, cols] = tensors.shape();
    let dtype = x.desc().dtype;
    let (from, to) = match direction {
        Forward => (cols, rows),
        Transposed => (rows, cols),
    };
    let count = x.desc().numel() / from;
    let queue = backend.new_queue().unwrap();
    let input = backend.upload(x).unwrap();
    let mut out = backend.alloc(&TensorDesc::new(dtype, [count, to])).unwrap();
    let mut batch = queue.batch();
    let (batch_, matrix_, out_) = (&mut batch, &matrix, &mut out);
    match direction {
        Forward => {
            Linear::<Affine>::matmul(backend, batch_, dtype, arithmetic, matrix_, &input, out_)
        }
        Transposed => Linear::<Affine>::matmul_transposed(
            backend, batch_, dtype, arithmetic, matrix_, &input, out_,
        ),
    }
    .unwrap();
    queue.commit(batch).wait_host().unwrap();
    out.to_bytes()
}

/// Checks that `got` is `want`, and says where they differ.
#[track_caller]
fn same(name: &str, got: &[u8], want: &TensorView<'_>) {
    let values = |bytes: &[u8]| {
        TensorView::new(
            TensorDesc::new(
                want.desc().dtype,
                [bytes.len() / want.desc().dtype.size_bytes()],
            ),
            bytes,
        )
        .unwrap()
        .to_f32s()
        .unwrap()
    };
    let (got, want) = (values(got), values(want.bytes()));
    assert_eq!(got.len(), want.len(), "{name}");
    let wrong: Vec<_> = got
        .iter()
        .zip(&want)
        .enumerate()
        .filter(|(_, (g, w))| g.to_bits() != w.to_bits())
        .collect();
    assert!(
        wrong.is_empty(),
        "{name}: {} of {} differ, first {:?}",
        wrong.len(),
        got.len(),
        wrong[0]
    );
}

#[test]
fn stored_products_equal_mlxs_for_each_row_alone() {
    let backend = Backend::new().unwrap();
    let file = open(MLX);
    for name in BF16_CASES.iter().chain(&F32_CASES) {
        let tensors = case(&file, name);
        let get = |part: &str| file.get(&format!("{name}.{part}")).unwrap();
        let got = product(&backend, &tensors, Forward, Stored, &get("x"));
        same(&format!("{name}, forward"), &got, &get("stored"));
        let got = product(&backend, &tensors, Transposed, Stored, &get("y"));
        same(&format!("{name}, transposed"), &got, &get("back_stored"));
    }
}

#[test]
fn rounded_products_equal_mlxs_for_many_rows() {
    let backend = Backend::new().unwrap();
    let file = open(MLX);
    for name in BF16_CASES {
        let tensors = case(&file, name);
        let get = |part: &str| file.get(&format!("{name}.{part}")).unwrap();
        let got = product(&backend, &tensors, Forward, Rounded, &get("x"));
        same(&format!("{name}, forward"), &got, &get("rounded"));
        let got = product(&backend, &tensors, Transposed, Rounded, &get("y"));
        same(&format!("{name}, transposed"), &got, &get("back_rounded"));
        // The choice of weights shows, but for matrices whose weights are exact in bf16.
        let same = get("rounded").bytes() == get("stored").bytes();
        assert_eq!(same, EXACT.contains(&name), "{name}");
    }
}

#[test]
fn products_equal_the_cpu_crates_gpu_fixtures() {
    let backend = Backend::new().unwrap();
    let file = testing::fixtures().file("mlx_affine_gpu");
    for name in ["8x64", "8x128", "24x512", "64x512"] {
        let tensors = tensors(&file, name, 4, 64);
        let get = |part: &str| file.get(&format!("{name}.{part}")).unwrap();
        let x = get("x");
        let first = x.slice(0..1).unwrap();
        for (what, direction, arithmetic, x, want) in [
            ("one", Forward, Stored, &first, "one"),
            ("many", Forward, Rounded, &x, "many"),
            ("back", Transposed, Stored, &get("y"), "back"),
        ] {
            let got = product(&backend, &tensors, direction, arithmetic, x);
            same(&format!("{name}, {what}"), &got, &get(want));
        }
    }
    let file = testing::fixtures().file("mlx_affine_gpu_many");
    for bits in [4, 8] {
        let name = format!("back.{bits}");
        let tensors = tensors(&file, &name, bits, 64);
        let get = |part: &str| file.get(&format!("{name}.{part}")).unwrap();
        let x = get("x");
        let three = x.slice(0..3).unwrap();
        let got = product(&backend, &tensors, Transposed, Stored, &three);
        same(&format!("{name}, three"), &got, &get("three"));
        let got = product(&backend, &tensors, Transposed, Rounded, &x);
        same(&format!("{name}, four"), &got, &get("four"));
    }
    // A matrix per head, in the direction whose kernel doesn't depend on there being several.
    let (x, want) = (
        file.get("heads.x").unwrap(),
        file.get("heads.back").unwrap(),
    );
    let params = AffineParams::new(4, 64).unwrap();
    for head in 0..3 {
        let [weight, scales, biases] = ["weight", "scales", "biases"].map(|part| {
            file.get(&format!("heads.{part}"))
                .unwrap()
                .index(head)
                .unwrap()
        });
        let tensors = AffineTensors::Quantized {
            shape: [24, 128],
            weight,
            scales,
            biases,
            params,
        };
        let got = product(
            &backend,
            &tensors,
            Transposed,
            Rounded,
            &x.index(head).unwrap(),
        );
        same(&format!("head {head}"), &got, &want.index(head).unwrap());
    }
}

/// A row's stored product doesn't depend on the rows around it, at sizes for each kernel.
#[test]
fn stored_rows_are_independent() {
    let backend = Backend::new().unwrap();
    let file = open(MLX);
    for name in BF16_CASES {
        let tensors = case(&file, name);
        for (direction, part) in [(Forward, "x"), (Transposed, "y")] {
            let x = file.get(&format!("{name}.{part}")).unwrap();
            let all = product(&backend, &tensors, direction, Stored, &x);
            let count = x.desc().shape[0];
            let width = all.len() / count;
            for row in [0, 1, count - 1] {
                let one = x.slice(row..row + 1).unwrap();
                let got = product(&backend, &tensors, direction, Stored, &one);
                assert_eq!(got, all[row * width..][..width], "{name}, row {row}");
            }
        }
    }
}

/// A row's rounded product doesn't depend on the rows around it while its sum is split alike: for up to 32 rows here.
#[test]
fn rounded_rows_are_independent_while_the_split_is_the_same() {
    let backend = Backend::new().unwrap();
    let file = open(MLX);
    for name in BF16_CASES {
        let tensors = case(&file, name);
        for (direction, part) in [(Forward, "x"), (Transposed, "y")] {
            let x = file.get(&format!("{name}.{part}")).unwrap();
            let x = x.slice(0..x.desc().shape[0].min(32)).unwrap();
            let count = x.desc().shape[0];
            let all = product(&backend, &tensors, direction, Rounded, &x);
            let width = all.len() / count;
            for row in [0, count - 1] {
                let one = x.slice(row..row + 1).unwrap();
                let got = product(&backend, &tensors, direction, Rounded, &one);
                assert_eq!(got, all[row * width..][..width], "{name}, row {row}");
            }
        }
    }
}

/// From 1024 inputs MLX sums a stored transposed product in rounded parts. This one is a single sum, as on the CPU.
#[test]
fn long_transposed_products_are_one_sum() {
    const ROWS: usize = 1024;
    const COLS: usize = 64;
    let backend = Backend::new().unwrap();
    let mut state = 1_u32;
    let mut random = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        state >> 8
    };
    let words: Vec<u8> = (0..ROWS * COLS / 8)
        .flat_map(|_| (random() << 8 | random() & 0xff).to_le_bytes())
        .collect();
    let mut values = |len: usize| -> Vec<u8> {
        (0..len)
            .flat_map(|_| {
                let value = f32::from(u16::try_from(random() & 0xff).unwrap()) / 64.0 - 2.0;
                half::bf16::from_f32(value).to_le_bytes()
            })
            .collect()
    };
    let (scales, biases, x) = (values(ROWS), values(ROWS), values(ROWS));
    let (weight, scales, biases) = (
        view(DType::U32, [ROWS, COLS / 8], &words),
        view(DType::BF16, [ROWS, 1], &scales),
        view(DType::BF16, [ROWS, 1], &biases),
    );
    let params = AffineParams::new(4, 64).unwrap();
    let cpu = AffineWeight::new(&weight, &scales, &biases, params).unwrap();
    let x = view(DType::BF16, [1, ROWS], &x);
    let want = cpu.vecmat(&x.to_f32s().unwrap()).unwrap();
    let tensors = AffineTensors::Quantized {
        shape: [ROWS, COLS],
        weight,
        scales,
        biases,
        params,
    };
    let got = product(&backend, &tensors, Transposed, Stored, &x);
    let got = view(DType::BF16, [1, COLS], &got).to_f32s().unwrap();
    let want: Vec<f32> = want
        .iter()
        .map(|&v| half::bf16::from_f32(v).to_f32())
        .collect();
    let near = got
        .iter()
        .zip(&want)
        .filter(|(g, w)| g.to_bits() == w.to_bits())
        .count();
    // Adding in another order may tip a value next to a tie; parts rounded to bf16 would change most of them.
    assert!(near * 100 >= COLS * 95, "{near} of {COLS} are equal");
}

/// The tensors say what shape a matrix has; a claim that differs is refused.
#[test]
fn matrices_must_be_as_claimed() {
    let backend = Backend::new().unwrap();
    let file = open(MLX);
    let name = "24x512.4.64.bf16";
    let upload = |tensors: &AffineTensors<'_>| Linear::<Affine>::matrix(&backend, tensors);
    let get = |part: &str| file.get(&format!("{name}.{part}")).unwrap();
    let with = |shape, weight, scales, biases| AffineTensors::Quantized {
        shape,
        weight,
        scales,
        biases,
        params: AffineParams::new(4, 64).unwrap(),
    };
    let (weight, scales, biases) = (get("weight"), get("scales"), get("biases"));
    let short = weight.slice(0..23).unwrap();
    let wide = file.get("24x512.4.64.f32.biases").unwrap();
    for bad in [
        with([240, 512], weight.clone(), scales.clone(), biases.clone()),
        with([24, 1024], weight.clone(), scales.clone(), biases.clone()),
        with([512, 24], weight.clone(), scales.clone(), biases.clone()),
        with([24, 512], short, scales.clone(), biases.clone()),
        with([24, 512], weight.clone(), scales.clone(), wide),
        case(&file, name).rows(0..0).unwrap(),
    ] {
        assert_matches!(
            upload(&bad).map(|_| ()),
            Err(Error::Shape(_) | Error::Mismatch(_)),
            "{bad:?}"
        );
    }
    upload(&with([24, 512], weight, scales, biases)).unwrap();
    upload(&case(&file, name).rows(3..7).unwrap()).unwrap();
}

#[test]
fn products_agree_with_the_cpu() {
    let backend = Backend::new().unwrap();
    let file = open(MLX);
    for name in BF16_CASES {
        let tensors = case(&file, name);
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
        let [rows, cols] = tensors.shape();
        for (direction, part, width) in [(Forward, "x", cols), (Transposed, "y", rows)] {
            let x = file.get(&format!("{name}.{part}")).unwrap();
            let narrow: Vec<Vec<half::bf16>> = x
                .to_f32s()
                .unwrap()
                .chunks_exact(width)
                .map(|row| row.iter().map(|&v| half::bf16::from_f32(v)).collect())
                .collect();
            let wide = |row: &[half::bf16]| row.iter().map(|v| v.to_f32()).collect::<Vec<_>>();
            for arithmetic in [Stored, Rounded, Fused] {
                let want: Vec<f32> = narrow
                    .iter()
                    .flat_map(|row| {
                        match (direction, arithmetic) {
                            (Forward, Stored | Fused) => cpu.matvec(&wide(row)),
                            (Forward, Rounded) => cpu.matvec_rounded(row),
                            (Transposed, Stored | Fused) => cpu.vecmat(&wide(row)),
                            (Transposed, Rounded) => cpu.vecmat_rounded(row),
                        }
                        .unwrap()
                    })
                    .collect();
                let got = product(&backend, &tensors, direction, arithmetic, &x);
                let desc = TensorDesc::new(DType::BF16, [want.len()]);
                let got = TensorView::new(desc, &got).unwrap().to_f32s().unwrap();
                let largest = want.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
                for (g, w) in got.iter().zip(&want) {
                    // One step of bf16 at the largest value.
                    assert!(
                        (g - w).abs() <= largest / 128.0,
                        "{name}, {direction:?}, {arithmetic:?}: {g} instead of {w}"
                    );
                }
            }
        }
    }
}

/// Each row as if it were alone, however many there are, for matrices with both ways of adding the terms, and all widths of values.
#[test]
fn fused_products_are_the_same_for_any_number_of_rows() {
    let backend = Backend::new().unwrap();
    let mut random = 7_u32;
    let mut next = move || {
        random = random.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        random >> 8
    };
    for (bits, group, shape, dtype) in [
        (4, 64, [24, 512], DType::BF16),
        (4, 64, [8, 256], DType::BF16),
        (4, 32, [16, 768], DType::F32),
        (4, 64, [9, 256], DType::BF16),
        (4, 64, [8, 320], DType::BF16),
        (4, 64, [8, 64], DType::F32),
        (2, 64, [8, 256], DType::BF16),
        (1, 32, [3, 64], DType::BF16),
        (1, 128, [8, 256], DType::F32),
        (8, 32, [40, 256], DType::BF16),
        (3, 64, [24, 512], DType::BF16),
        (3, 32, [9, 96], DType::F32),
        (5, 128, [8, 256], DType::BF16),
        (5, 32, [16, 64], DType::F32),
        (6, 64, [8, 256], DType::BF16),
        (6, 32, [7, 160], DType::BF16),
    ] {
        let params = AffineParams::new(bits, group).unwrap();
        let [rows, cols] = shape;
        let words = cols * usize::from(bits) / 32;
        let weight: Vec<u8> = (0..rows * words)
            .flat_map(|_| (next() << 8 | next() & 0xff).to_le_bytes())
            .collect();
        let mut values = |count: usize, scale: f32| -> Vec<u8> {
            let mut value =
                || scale * (f32::from(u16::try_from(next() & 0xfff).unwrap()) / 2048.0 - 1.0);
            let values = (0..count).map(|_| value());
            match dtype {
                DType::F32 => values.flat_map(f32::to_le_bytes).collect(),
                _ => values
                    .flat_map(|v| half::bf16::from_f32(v).to_le_bytes())
                    .collect(),
            }
        };
        let groups = rows * cols / group;
        let (scales, biases) = (values(groups, 0.02), values(groups, 0.3));
        let weight_desc = TensorDesc::new(DType::U32, [rows, words]);
        let tensors = AffineTensors::Quantized {
            shape,
            weight: TensorView::new(weight_desc, &weight).unwrap(),
            scales: view(dtype, [rows, cols / group], &scales),
            biases: view(dtype, [rows, cols / group], &biases),
            params,
        };
        let most = 9;
        let x = values(most * cols, 1.5);
        let width = cols * dtype.size_bytes();
        let run = |count: usize, from: usize| {
            let x = view(dtype, [count, cols], &x[from * width..][..count * width]);
            product(&backend, &tensors, Forward, Fused, &x)
        };
        let alone: Vec<u8> = (0..most).flat_map(|row| run(1, row)).collect();
        let out = rows * dtype.size_bytes();
        for count in 1..=most {
            for from in [0, most - count] {
                let want = &alone[from * out..][..count * out];
                assert_eq!(
                    run(count, from),
                    want,
                    "{bits} bits, {shape:?}, {count} rows"
                );
            }
        }
        // As the CPU has it, but for the order of the terms.
        let AffineTensors::Quantized {
            weight,
            scales,
            biases,
            ..
        } = &tensors
        else {
            unreachable!()
        };
        let cpu = AffineWeight::new(weight, scales, biases, params).unwrap();
        let wide: Vec<f32> = view(dtype, [most, cols], &x).to_f32s().unwrap();
        let want: Vec<f32> = wide
            .chunks_exact(cols)
            .flat_map(|row| cpu.matvec(row).unwrap())
            .collect();
        let got = view(dtype, [most, rows], &alone).to_f32s().unwrap();
        let largest = want.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
        for (g, w) in got.iter().zip(&want) {
            assert!(
                (g - w).abs() <= largest / 128.0,
                "{bits} bits, {shape:?}: {g} instead of {w}"
            );
        }
    }
}

fn view(dtype: DType, shape: [usize; 2], bytes: &[u8]) -> TensorView<'_> {
    TensorView::new(TensorDesc::new(dtype, shape), bytes).unwrap()
}

#[test]
fn unsupported_products_fail_and_record_nothing() {
    let backend = Backend::new().unwrap();
    let queue = backend.new_queue().unwrap();
    let file = open(MLX);
    let bf16 = matrix(&backend, &case(&file, "24x512.4.64.bf16"));
    let f32 = matrix(&backend, &case(&file, "24x512.4.64.f32"));
    let buffer = |dtype, width| backend.alloc(&TensorDesc::new(dtype, [2, width])).unwrap();
    let mut batch = queue.batch();
    for (matrix, dtype, arithmetic) in [
        (&bf16, DType::F32, Stored),
        (&bf16, DType::F16, Stored),
        (&f32, DType::BF16, Stored),
        (&f32, DType::F32, Rounded),
        (&bf16, DType::F32, Fused),
        (&f32, DType::BF16, Fused),
    ] {
        let (wide, mut narrow) = (buffer(dtype, 512), buffer(dtype, 24));
        let got = Linear::<Affine>::matmul(
            &backend,
            &mut batch,
            dtype,
            arithmetic,
            matrix,
            &wide,
            &mut narrow,
        );
        assert_matches!(got, Err(Error::Unsupported(_)));
        assert!(!rheon_core::DeviceBuffer::in_use(&narrow));
        let (narrow, mut wide) = (buffer(dtype, 24), buffer(dtype, 512));
        let got = Linear::<Affine>::matmul_transposed(
            &backend, &mut batch, dtype, arithmetic, matrix, &narrow, &mut wide,
        );
        assert_matches!(got, Err(Error::Unsupported(_)));
    }
    // Buffers that don't fit, in both directions.
    let (x, mut out) = (buffer(DType::BF16, 512), buffer(DType::BF16, 23));
    let got = Linear::<Affine>::matmul(
        &backend,
        &mut batch,
        DType::BF16,
        Stored,
        &bf16,
        &x,
        &mut out,
    );
    assert_matches!(got, Err(Error::Mismatch(_)));
    let (x, mut out) = (buffer(DType::BF16, 23), buffer(DType::BF16, 512));
    let got = Linear::<Affine>::matmul_transposed(
        &backend,
        &mut batch,
        DType::BF16,
        Stored,
        &bf16,
        &x,
        &mut out,
    );
    assert_matches!(got, Err(Error::Mismatch(_)));
}
