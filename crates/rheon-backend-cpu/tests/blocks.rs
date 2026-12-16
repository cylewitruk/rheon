//! Products with matrices in small floats with block scales, and rows rounded in blocks, against DeepSeek-V4.1's public code
//! (`rheon-quant-fp`'s fixture).

mod common;

use std::{assert_matches, path::Path, slice};

use common::{bits, buffer, empty, read, run};
use half::bf16;
use rheon_backend_cpu::{Backend, Buffer, Matrix, Stored as _};
use rheon_core::{
    BlockEncoding, DType, Dense, DenseMatrix, Error, HostMatrix as _, Minifloat, QuantFormat as _,
    ScaleRule, TensorDesc, TensorSource as _, TensorView, WeightArithmetic,
};
use rheon_layers::base::{
    GroupedLinear, GroupedLinearTransposed, Linear, Loader, RoundBlocks as _,
};
use rheon_quant_fp::BlockFloat;
use rheon_weights_safetensors::Safetensors;

fn fixture() -> Safetensors<Vec<u8>> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let path = dir.join("../rheon-quant-fp/tests/fixtures/block_floats.safetensors");
    Safetensors::read(&path).unwrap()
}

fn format(file: &Safetensors<Vec<u8>>) -> BlockFloat {
    serde_json::from_str(&file.metadata()["quantization_config"]).unwrap()
}

fn floats(file: &Safetensors<Vec<u8>>, name: &str) -> Vec<f32> {
    file.require(name).unwrap().to_f32s().unwrap()
}

/// `T(x · Wᵀ)`, or `T(x · W)` if `transposed`, encoded on the device for rows `x` of type `t`.
fn encode(
    matrix: &Matrix,
    t: DType,
    arithmetic: WeightArithmetic,
    transposed: bool,
    x: &[f32],
) -> rheon_core::Result<Vec<f32>> {
    let (from, to) = if transposed {
        (matrix.rows(), matrix.cols())
    } else {
        (matrix.cols(), matrix.rows())
    };
    let xs = buffer(t, x);
    let mut out = empty(&TensorDesc::new(t, [x.len() / from, to]));
    let backend = Backend::new();
    let queue = rheon_core::Backend::new_queue(&backend)?;
    let mut batch = rheon_core::Queue::batch(&queue);
    if transposed {
        Linear::<BlockFloat>::matmul_transposed(
            &backend, &mut batch, t, arithmetic, matrix, &xs, &mut out,
        )?;
    } else {
        Linear::<BlockFloat>::matmul(&backend, &mut batch, t, arithmetic, matrix, &xs, &mut out)?;
    }
    rheon_core::Completion::wait_host(&rheon_core::Queue::commit(&queue, batch))?;
    Ok(read(t, &out))
}

fn product(matrix: &Matrix, t: DType, transposed: bool, x: &[f32]) -> Vec<f32> {
    encode(matrix, t, WeightArithmetic::Stored, transposed, x).unwrap()
}

/// A matrix's values on the device: its product with the identity, in `f32`, transposed back. One-hot rows round to themselves; a
/// -0 comes back as 0.
fn values(matrix: &Matrix) -> Vec<f32> {
    let cols = matrix.cols();
    let identity: Vec<f32> = (0..cols * cols)
        .map(|i| f32::from(u8::from(i / cols == i % cols)))
        .collect();
    let by_column = product(matrix, DType::F32, false, &identity);
    let rows = matrix.rows();
    (0..rows)
        .flat_map(|r| by_column.iter().skip(r).step_by(rows).copied())
        .collect()
}

/// The `bf16` values that an `f32` sum of `terms`, added in any order and rounded once, may give: the exact sum, in `f64`, give or
/// take the error of adding them in `f32`, each end rounded to `bf16`.
fn interval(terms: &[f64]) -> (f32, f32) {
    let exact: f64 = terms.iter().sum();
    let size: f64 = terms.iter().map(|t| t.abs()).sum();
    #[expect(clippy::cast_precision_loss, reason = "a small count")]
    let error = (terms.len() + 1) as f64 * 2_f64.powi(-24) * size;
    let end = |v: f64| bf16::from_f64(v).to_f32();
    (end(exact - error), end(exact + error))
}

fn new(
    element: Minifloat,
    block: usize,
    scale: Minifloat,
    floor: f32,
    rule: ScaleRule,
) -> BlockEncoding {
    BlockEncoding::new(element, block, scale, floor, rule).unwrap()
}

/// The exact products of `x` as `encoding` stores it, element times weight times scale, in `f64`.
fn terms(encoding: &BlockEncoding, x: &[f32], w: &[f32]) -> Vec<f64> {
    let block = encoding.block();
    let (mut elements, mut scales) = (vec![0.0; x.len()], vec![0.0; x.len() / block]);
    encoding.split(x, &mut elements, &mut scales).unwrap();
    let scales = scales.iter().flat_map(|&s| std::iter::repeat_n(s, block));
    (elements.iter().zip(w).zip(scales))
        .map(|((e, w), s)| f64::from(*e) * f64::from(*w) * f64::from(s))
        .collect()
}

/// Whether `v` is a number within `bounds`.
fn inside(v: f32, (lo, hi): (f32, f32)) -> bool {
    lo <= v && v <= hi
}

#[test]
fn products_round_their_inputs_as_the_reference_does() {
    let file = fixture();
    let format = format(&file);
    let inputs = format.inputs.unwrap();
    let wide = new(
        Minifloat::E4M3,
        64,
        Minifloat::E8M0,
        1e-4,
        ScaleRule::PowerUp,
    );
    let x = floats(&file, "product.x");
    for (case, name) in [
        ("fp8", "layers.0.attn.wq_a"),
        ("fp4", "layers.0.ffn.experts.0.w1"),
    ] {
        let tensors = format.matrix(&file, name, None).unwrap();
        let [rows, cols] = tensors.shape();
        let weights = tensors.values().unwrap();
        let matrix = Linear::<BlockFloat>::matrix(&Backend::new(), &tensors).unwrap();
        let got = product(&matrix, DType::BF16, false, &x);
        // Records load the same matrix from their layout and bytes.
        let loaded = tensors
            .layout()
            .matrix([rows, cols], tensors.parts())
            .unwrap();
        assert_eq!(
            bits(&got),
            bits(&product(&loaded, DType::BF16, false, &x)),
            "{case}"
        );

        let want = floats(&file, &format!("product.{case}.y"));
        let (mut plain, mut blocks_of_64, mut moved) = (0, 0, 0);
        for (r, x) in x.chunks_exact(cols).enumerate() {
            for (o, w) in weights.chunks_exact(cols).enumerate() {
                let bounds = interval(&terms(&inputs, x, w));
                let (g, want) = (got[r * rows + o], want[r * rows + o]);
                assert!(
                    inside(g, bounds) && inside(want, bounds),
                    "{case} {r} {o}: {g} and {want} in {bounds:?}"
                );
                // Wrong variants: no rounding of the input, rounding it in blocks of 64, an answer one bf16 step away.
                let sum = |terms: Vec<f64>| bf16::from_f64(terms.iter().sum()).to_f32();
                let unrounded = x
                    .iter()
                    .zip(w)
                    .map(|(x, w)| f64::from(*x) * f64::from(*w))
                    .collect();
                plain += usize::from(!inside(sum(unrounded), bounds));
                blocks_of_64 += usize::from(!inside(sum(terms(&wide, x, w)), bounds));
                let next = bf16::from_bits(bf16::from_f32(want).to_bits() + 1).to_f32();
                moved += usize::from(!inside(next, bounds));
            }
        }
        let outputs = got.len();
        assert!(plain * 2 > outputs, "{case}: {plain} of {outputs}");
        assert!(
            blocks_of_64 * 2 > outputs,
            "{case}: {blocks_of_64} of {outputs}"
        );
        assert!(moved * 4 > outputs * 3, "{case}: {moved} of {outputs}");
    }
}

#[test]
fn a_rows_product_is_the_same_alone_and_among_rows_that_cores_share() {
    let file = fixture();
    let tensors = format(&file)
        .matrix(&file, "layers.0.attn.wq_a", None)
        .unwrap();
    let matrix = Linear::<BlockFloat>::matrix(&Backend::new(), &tensors).unwrap();
    // Work for several cores, and a count that doesn't share out evenly.
    let rows = (1 << 22) / (matrix.rows() * matrix.cols()) + 3;
    let x = common::values(DType::BF16, rows * matrix.cols(), 7);
    let alone: Vec<f32> = (x.chunks_exact(matrix.cols()))
        .flat_map(|x| product(&matrix, DType::BF16, false, x))
        .collect();
    let together = product(&matrix, DType::BF16, false, &x);
    assert_eq!(bits(&together), bits(&alone));
}

#[test]
fn inputs_past_what_their_decoded_values_hold_are_as_stored() {
    let file = fixture();
    let format = format(&file);
    let tensors = format.matrix(&file, "edge", None).unwrap();
    let matrix = Linear::<BlockFloat>::matrix(&Backend::new(), &tensors).unwrap();
    let x = floats(&file, "product.edge.x");
    let got = product(&matrix, DType::BF16, false, &x);
    let want = floats(&file, "product.edge.y");
    // bf16's largest times 0.5 is 2^127; an infinity times zeros is zero; a 1, element 256 at scale 2^-8, times 1 at a weight scale
    // of 2^120 is 2^120.
    assert_eq!(got[0], 2_f32.powi(127));
    assert_eq!((got[24], got[32 + 24]), (0.0, 0.0));
    assert_eq!(got[2 * 32 + 16], 2_f32.powi(120));
    assert_eq!(bits(&got), bits(&want));
}

#[test]
fn products_without_rounded_inputs_or_transposed_are_those_of_the_decoded_matrix() {
    let file = fixture();
    let rounding = format(&file);
    let plain = BlockFloat {
        inputs: None,
        ..rounding
    };
    let backend = Backend::new();
    for name in ["layers.0.attn.wq_a", "layers.0.ffn.experts.0.w2"] {
        let tensors = plain.matrix(&file, name, None).unwrap();
        let [rows, cols] = tensors.shape();
        let decoded: Vec<u8> = (tensors.values().unwrap().iter())
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let view = TensorView::new(TensorDesc::new(DType::F32, [rows, cols]), &decoded).unwrap();
        let dense =
            Linear::<Dense>::matrix(&backend, &DenseMatrix::new(view).unwrap().into()).unwrap();
        let unrounded = Linear::<BlockFloat>::matrix(&backend, &tensors).unwrap();
        let rounds = rounding.matrix(&file, name, None).unwrap();
        let rounds = Linear::<BlockFloat>::matrix(&backend, &rounds).unwrap();
        let x = common::values(DType::BF16, 2 * cols, 3);
        let got = product(&unrounded, DType::BF16, false, &x);
        assert_eq!(
            bits(&got),
            bits(&product(&dense, DType::BF16, false, &x)),
            "{name}"
        );
        // A transposed product doesn't round its input, which rounding would change.
        let y = common::values(DType::BF16, 2 * rows, 5);
        let mut changed = y[..32].to_vec();
        rounding.inputs.unwrap().round(&mut changed).unwrap();
        assert_ne!(changed, y[..32]);
        let got = product(&rounds, DType::BF16, true, &y);
        assert_eq!(
            bits(&got),
            bits(&product(&dense, DType::BF16, true, &y)),
            "{name}"
        );
        // Rounded weights are refused when the product is encoded.
        let refused = encode(&rounds, DType::BF16, WeightArithmetic::Rounded, false, &x);
        assert_matches!(refused, Err(Error::Unsupported(_)), "{name}");
    }
}

#[test]
fn rows_and_shards_of_block_matrices_load_as_those_rows() {
    let file = fixture();
    let format = format(&file);
    let backend = Backend::new();
    let loader = Loader {
        backend: &backend,
        format: &format,
        source: &file,
    };
    let direct = |name: &str| format.matrix(&file, name, None).unwrap().values().unwrap();
    // FP4 matrices are stored row by row: rows of several ranges, and shards joined.
    let name = "layers.0.ffn.experts.0.w2";
    let ranges = [2..4, 0..1, 60..64];
    let w2 = direct(name);
    let picked = loader.rows(name, [64, 32], &ranges).unwrap();
    let want: Vec<f32> = (ranges.iter())
        .flat_map(|r| w2[r.start * 32..r.end * 32].to_vec())
        .collect();
    assert_eq!(values(&picked), want);
    let shards = ["layers.0.ffn.experts.0.w1", "layers.0.ffn.experts.1.w1"].map(String::from);
    let joined = loader.joined(&shards, [64, 64]).unwrap();
    let want = [direct(&shards[0]), direct(&shards[1])].concat();
    assert_eq!(values(&joined), want);
    // FP8 rows share scales: one range at a time, inside blocks, and rebuilt from its layout and parts.
    let name = "layers.0.attn.wq_a";
    let wq = direct(name);
    for range in [31..33, 2..40] {
        let want = &wq[range.start * 64..range.end * 64];
        let one = loader
            .rows(name, [40, 64], slice::from_ref(&range))
            .unwrap();
        assert_eq!(values(&one), want, "{range:?}");
        let part = format
            .matrix(&file, name, None)
            .unwrap()
            .rows(range.clone())
            .unwrap();
        let rebuilt = part.layout().matrix(part.shape(), part.parts()).unwrap();
        assert_eq!(values(&rebuilt), want, "{range:?}");
    }
    assert_matches!(
        loader.rows(name, [40, 64], &[0..1, 3..4]),
        Err(Error::Unsupported(_))
    );
}

#[test]
fn rows_rounded_and_packed_on_the_device_are_the_references() {
    let file = fixture();
    let x = file.require("round.x").unwrap();
    let encodings = [
        (
            "fp8",
            new(
                Minifloat::E4M3,
                32,
                Minifloat::E8M0,
                1e-4,
                ScaleRule::PowerUp,
            ),
        ),
        (
            "fp4",
            new(
                Minifloat::E2M1,
                32,
                Minifloat::E8M0,
                6.0 * 2_f32.powi(-126),
                ScaleRule::PowerUp,
            ),
        ),
        (
            "kv",
            new(
                Minifloat::E2M1,
                16,
                Minifloat::E4M3,
                6.0 * 2_f32.powi(-9),
                ScaleRule::Nearest,
            ),
        ),
    ];
    for (case, encoding) in encodings {
        let input = Buffer::from_bytes(x.bytes().to_vec());
        let mut out = empty(x.desc());
        run(|b, batch| b.round_blocks(batch, DType::BF16, &encoding, &input, &mut out));
        let want = floats(&file, &format!("round.{case}.decoded"));
        let got = read(DType::BF16, &out);
        let same = |g: &f32, w: &f32| g.to_bits() == w.to_bits() || (g.is_nan() && w.is_nan());
        assert!(got.iter().zip(&want).all(|(g, w)| same(g, w)), "{case}");

        let (value_bytes, scale_bytes) = encoding.packed(x.desc().numel()).unwrap();
        let mut values = empty(&TensorDesc::new(DType::U8, [value_bytes]));
        let mut scales = empty(&TensorDesc::new(DType::U8, [scale_bytes]));
        run(|b, batch| {
            b.pack_blocks(
                batch,
                DType::BF16,
                &encoding,
                &input,
                &mut values,
                &mut scales,
            )
        });
        let want_values = file.require(&format!("round.{case}.values")).unwrap();
        let want_scales = file.require(&format!("round.{case}.scales")).unwrap();
        assert_eq!(values.to_bytes(), want_values.bytes(), "{case}");
        assert_eq!(scales.to_bytes(), want_scales.bytes(), "{case}");
    }
}

/// Tensors of types without a `DType`, by name: their type, shape and bytes.
struct Raw(Vec<(&'static str, &'static str, Vec<usize>, Vec<u8>)>);

impl rheon_core::TensorSource for Raw {
    fn tensor(&self, _: &str) -> Option<TensorView<'_>> {
        None
    }

    fn raw(&self, name: &str) -> Option<(&str, &[usize], &[u8])> {
        let (_, dtype, shape, bytes) = self.0.iter().find(|(n, ..)| *n == name)?;
        Some((dtype, shape, bytes))
    }
}

#[test]
fn a_product_that_doesnt_round_its_input_is_the_decoded_matrixs_however_large() {
    // Element 2 at scale 0.5 is a weight of 1: bf16's largest times it is itself.
    let mut weight = vec![0_u8; 32];
    weight[0] = 0x40;
    let source = Raw(vec![
        ("m.weight", "F8_E4M3", vec![1, 32], weight),
        ("m.scale", "F8_E8M0", vec![1, 1], vec![126]),
    ]);
    let format = BlockFloat {
        block: [32, 32],
        inputs: None,
        experts: None,
    };
    let matrix =
        Linear::<BlockFloat>::matrix(&Backend::new(), &format.matrix(&source, "m", None).unwrap())
            .unwrap();
    let mut x = vec![0.0; 32];
    x[0] = bf16::MAX.to_f32();
    assert_eq!(
        product(&matrix, DType::BF16, false, &x),
        [bf16::MAX.to_f32()]
    );
}

#[test]
fn blocks_of_inputs_and_weights_that_dont_nest_end_each_run_at_the_nearer() {
    // A row of 96 in weight blocks of 48 beside input blocks of 32: runs of 32, 16, 16 and 32.
    let rows = 4;
    let weight: Vec<u8> = (0..rows * 48)
        .map(|i| u8::try_from(i * 37 % 256).unwrap())
        .collect();
    let scales: Vec<u8> = (0..rows * 2)
        .map(|i| 120 + u8::try_from(i * 5 % 13).unwrap())
        .collect();
    let source = Raw(vec![
        ("m.weight", "I8", vec![rows, 48], weight),
        ("m.scale", "F8_E8M0", vec![rows, 2], scales),
    ]);
    let inputs = new(
        Minifloat::E4M3,
        32,
        Minifloat::E8M0,
        1e-4,
        ScaleRule::PowerUp,
    );
    let format = BlockFloat {
        block: [32, 32],
        inputs: Some(inputs),
        experts: None,
    };
    let tensors = format.matrix(&source, "m", None).unwrap();
    let weights = tensors.values().unwrap();
    let matrix = Linear::<BlockFloat>::matrix(&Backend::new(), &tensors).unwrap();
    // Each input block at a scale of its own, so that runs ending only at the weights' blocks would be wrong.
    let x: Vec<f32> = (common::values(DType::BF16, 96, 7).iter().enumerate())
        .map(|(at, v)| v * [1.0, 4.0, 0.125][at / 32])
        .collect();
    let got = product(&matrix, DType::BF16, false, &x);
    for (o, w) in weights.as_chunks::<96>().0.iter().enumerate() {
        let bounds = interval(&terms(&inputs, &x, w));
        assert!(inside(got[o], bounds), "{o}: {} in {bounds:?}", got[o]);
    }
}

/// Plain weights it can't read as floats are refused before a product reads them; FP8 blocks are read.
#[test]
fn reads_refuse_plain_weights_that_arent_floats() {
    use rheon_core::{DType, DenseLayout, WeightArithmetic};
    use rheon_layers::base::{Operation, Reads as _, Usage};
    use rheon_quant_fp::BlockLayout;

    let backend = rheon_backend_cpu::Backend::new();
    let usage = Usage::new(Operation::Forward, DType::BF16, WeightArithmetic::Stored);
    let plain = |dtype| BlockLayout::Dense(DenseLayout::Plain(dtype));
    backend.reads(usage, &plain(DType::BF16)).unwrap();
    assert!(backend.reads(usage, &plain(DType::U8)).is_err());
    let escaped = BlockLayout::Dense(DenseLayout::Escaped { escapes: 0 });
    assert!(backend.reads(usage, &escaped).is_err());
    let fp8 = BlockLayout::Fp8 {
        block: [128, 128],
        offset: 0,
        inputs: None,
    };
    backend.reads(usage, &fp8).unwrap();
}

/// Groups that take turns, `[rows, groups, inputs]`: each group's rows the bytes of its own matrix's product, forward and transposed.
#[test]
fn grouped_products_are_each_groups_own() {
    let (groups, outputs, cols, rows) = (3, 5, 64, 4);
    let inputs = new(
        Minifloat::E4M3,
        32,
        Minifloat::E8M0,
        1e-4,
        ScaleRule::PowerUp,
    );
    let format = BlockFloat {
        block: [32, 32],
        inputs: Some(inputs),
        experts: None,
    };
    let matrices: Vec<Matrix> = (0..groups)
        .map(|group| {
            let weight: Vec<u8> = (0..outputs * cols)
                .map(|i| u8::try_from((i * 37 + group * 61) % 256).unwrap())
                .map(|c| if c & 0x7f == 0x7f { c ^ 1 } else { c })
                .collect();
            let source = Raw(vec![
                ("m.weight", "F8_E4M3", vec![outputs, cols], weight),
                ("m.scale", "F8_E8M0", vec![1, 2], vec![124, 126]),
            ]);
            let tensors = format.matrix(&source, "m", None).unwrap();
            Linear::<BlockFloat>::matrix(&Backend::new(), &tensors).unwrap()
        })
        .collect();
    for transposed in [false, true] {
        let [from, to] = if transposed {
            [outputs, cols]
        } else {
            [cols, outputs]
        };
        let x = common::values(DType::BF16, rows * groups * from, 3);
        let xs = buffer(DType::BF16, &x);
        let mut out = empty(&TensorDesc::new(DType::BF16, [rows, groups * to]));
        run(|backend, batch| {
            let grouped = if transposed {
                GroupedLinearTransposed::<BlockFloat>::matmul_grouped_transposed
            } else {
                GroupedLinear::<BlockFloat>::matmul_grouped
            };
            let stored = WeightArithmetic::Stored;
            grouped(
                backend,
                batch,
                DType::BF16,
                stored,
                &matrices,
                &xs,
                &mut out,
            )
        });
        let got = read(DType::BF16, &out);
        for (group, matrix) in matrices.iter().enumerate() {
            let own: Vec<f32> = (x.chunks_exact(from).skip(group).step_by(groups))
                .flatten()
                .copied()
                .collect();
            let want = product(matrix, DType::BF16, transposed, &own);
            let got: Vec<f32> = (got.chunks_exact(to).skip(group).step_by(groups))
                .flatten()
                .copied()
                .collect();
            assert_eq!(bits(&got), bits(&want), "{transposed}, group {group}");
        }
    }
}
