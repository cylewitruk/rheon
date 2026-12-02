//! Matrices in MLX's affine format, and the layers that use them.

mod common;

use std::{assert_matches, collections::HashMap, sync::Arc};

use common::{TYPES, bits, buffer, empty, read, round, run, values};
use half::{bf16, f16};
use rheon_backend_cpu::{Backend, Buffer, Matrix};
use rheon_core::{
    DType, Dense, DenseMatrix, Error, ExpertCatalog, HostMatrix as _, Picks, Priority,
    QuantFormat as _, Result, RouteRow, Routing, TensorDesc, TensorSource, TensorView,
};
use rheon_experts::{OnDemand, SourceReader};
use rheon_layers_attn::{ExactLatentAttention, LatentAttention};
use rheon_layers_base::{Embedding, ExactLinear, Linear};
use rheon_layers_ffn::{ExactFeedForward, FeedForward, SwigluParams, SwigluWeights};
use rheon_layers_moe::{MoeBlock, request, swiglu_shapes};
use rheon_layers_ssm::{DeltaAttention, ExactDeltaAttention};
use rheon_quant_mlx::{Affine, AffineParams, AffineTensors, AffineWeight};

const GROUP: usize = 32;
const COLS: usize = 2 * GROUP;

/// Tensors in memory.
#[derive(Default)]
struct Source(HashMap<String, (TensorDesc, Vec<u8>)>);

impl TensorSource for Source {
    fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        let (desc, bytes) = self.0.get(name)?;
        TensorView::new(desc.clone(), bytes).ok()
    }
}

fn encode(t: DType, values: &[f32]) -> Vec<u8> {
    match t {
        DType::BF16 => values
            .iter()
            .flat_map(|&v| bf16::from_f32(v).to_le_bytes())
            .collect(),
        DType::F16 => values
            .iter()
            .flat_map(|&v| f16::from_f32(v).to_le_bytes())
            .collect(),
        _ => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
    }
}

impl Source {
    fn put(&mut self, name: &str, dtype: DType, shape: &[usize], bytes: Vec<u8>) {
        self.0
            .insert(name.into(), (TensorDesc::new(dtype, shape), bytes));
    }

    /// A 4-bit matrix with scales and biases of type `t`.
    fn quantized(&mut self, name: &str, rows: usize, t: DType, seed: u16) {
        let words: Vec<u8> = (0..rows * COLS / 8)
            .flat_map(|i| {
                let word = u32::try_from(i).unwrap().wrapping_mul(0x9E37_79B9) ^ u32::from(seed);
                word.to_le_bytes()
            })
            .collect();
        self.put(
            &format!("{name}.weight"),
            DType::U32,
            &[rows, COLS / 8],
            words,
        );
        for (part, seed) in [("scales", seed + 1), ("biases", seed + 2)] {
            let v: Vec<f32> = values(DType::F32, rows * 2, seed)
                .iter()
                .map(|v| v / 7.0)
                .collect();
            self.put(&format!("{name}.{part}"), t, &[rows, 2], encode(t, &v));
        }
    }
}

fn affine() -> Affine {
    Affine {
        default: Some(AffineParams::new(4, GROUP).unwrap()),
        overrides: HashMap::<String, Option<AffineParams>>::from([("plain".into(), None)])
            .into_iter()
            .collect(),
    }
}

fn weight(source: &Source, name: &str) -> AffineWeight<'static> {
    let part = |part: &str| source.require(&format!("{name}.{part}")).unwrap();
    let params = AffineParams::new(4, GROUP).unwrap();
    AffineWeight::new(&part("weight"), &part("scales"), &part("biases"), params)
        .unwrap()
        .into_owned()
}

fn matrix(source: &Source, name: &str) -> Matrix {
    let tensors = affine().matrix(source, name).unwrap();
    Linear::<Affine>::matrix(&Backend::new(), &tensors).unwrap()
}

#[test]
fn products_are_rounded_once_and_rows_stay_apart() {
    fn exact<B: ExactLinear<Affine>>(_: &B) {}
    exact(&Backend::new());
    let mut source = Source::default();
    source.quantized("m", 3, DType::BF16, 1);
    let (m, w) = (matrix(&source, "m"), weight(&source, "m"));
    for t in TYPES {
        let (x, y) = (values(t, 2 * COLS, 2), values(t, 2 * 3, 3));
        let mut out = empty(&TensorDesc::new(t, [2, 3]));
        let mut back = empty(&TensorDesc::new(t, [2, COLS]));
        run(|b, batch| {
            Linear::<Affine>::matmul(b, batch, t, &m, &buffer(t, &x), &mut out)?;
            Linear::<Affine>::matmul_transposed(b, batch, t, &m, &buffer(t, &y), &mut back)
        });
        let want: Vec<f32> = x
            .chunks(COLS)
            .flat_map(|x| w.matvec(x).unwrap())
            .map(|v| round(t, v))
            .collect();
        assert_eq!(bits(&read(t, &out)), bits(&want));
        let want: Vec<f32> = y
            .chunks(3)
            .flat_map(|y| w.vecmat(y).unwrap())
            .map(|v| round(t, v))
            .collect();
        assert_eq!(bits(&read(t, &back)), bits(&want));
    }
}

#[test]
fn both_products_agree_with_the_dequantized_matrix() {
    let mut source = Source::default();
    source.quantized("m", 3, DType::F32, 4);
    let w = weight(&source, "m");
    let full = w.dequantize();
    let close = |a: f32, b: f32| assert!((a - b).abs() < 1e-4, "{a} {b}");
    let x = values(DType::F32, COLS, 5);
    for (row, got) in full.chunks(COLS).zip(w.matvec(&x).unwrap()) {
        close(got, row.iter().zip(&x).map(|(w, x)| w * x).sum());
    }
    let y = [0.5, -1.25, 2.0];
    for (c, got) in w.vecmat(&y).unwrap().into_iter().enumerate() {
        close(got, (0..3).map(|r| full[r * COLS + c] * y[r]).sum());
    }
    assert_matches!(w.vecmat(&y[..2]), Err(Error::Shape(_)));
}

#[test]
fn an_embedding_rounds_in_the_scales_type_first() {
    for (scales, t) in [
        (DType::BF16, DType::F32),
        (DType::BF16, DType::BF16),
        (DType::F16, DType::F32),
        (DType::F32, DType::F32),
    ] {
        let mut source = Source::default();
        source.quantized("m", 3, scales, 6);
        let (m, w) = (matrix(&source, "m"), weight(&source, "m"));
        let tokens = Buffer::from_bytes([2_u32, 0].iter().flat_map(|t| t.to_le_bytes()).collect());
        let mut out = empty(&TensorDesc::new(t, [2, COLS]));
        run(|b, batch| Embedding::<Affine>::embed(b, batch, t, &m, &tokens, &mut out));
        // `f16` scales are used as `f32`, so only `bf16` rounds before the activation type does.
        let first = if scales == DType::BF16 {
            DType::BF16
        } else {
            DType::F32
        };
        let full = w.dequantize();
        let want: Vec<f32> = [2, 0]
            .iter()
            .flat_map(|r| {
                full[r * COLS..][..COLS]
                    .iter()
                    .map(|&v| round(t, round(first, v)))
            })
            .collect();
        assert_eq!(bits(&read(t, &out)), bits(&want), "{scales:?} {t:?}");
    }
}

#[test]
fn a_checkpoint_may_leave_a_matrix_unquantized() {
    let mut source = Source::default();
    let w = values(DType::F32, 2 * COLS, 7);
    source.put(
        "plain.weight",
        DType::F32,
        &[2, COLS],
        encode(DType::F32, &w),
    );
    let m = matrix(&source, "plain");
    let bytes = encode(DType::F32, &w);
    let view = TensorView::new(TensorDesc::new(DType::F32, [2, COLS]), &bytes).unwrap();
    let dense = Linear::<Dense>::matrix(&Backend::new(), &DenseMatrix::new(view).unwrap()).unwrap();
    let t = DType::BF16;
    let x = buffer(t, &values(t, COLS, 8));
    let product = |m: &Matrix| {
        let mut out = empty(&TensorDesc::new(t, [1, 2]));
        run(|b, batch| Linear::<Affine>::matmul(b, batch, t, m, &x, &mut out));
        out.to_bytes()
    };
    assert_eq!(product(&m), product(&dense));
}

#[test]
fn rows_of_a_quantized_matrix_can_be_taken() {
    let mut source = Source::default();
    source.quantized("m", 4, DType::BF16, 9);
    let tensors = affine().matrix(&source, "m").unwrap();
    assert_eq!(tensors.shape(), [4, COLS]);
    let part = tensors.rows(1..3).unwrap();
    let m = Linear::<Affine>::matrix(&Backend::new(), &part).unwrap();
    let t = DType::F32;
    let x = values(t, COLS, 10);
    let mut out = empty(&TensorDesc::new(t, [1, 2]));
    run(|b, batch| Linear::<Affine>::matmul(b, batch, t, &m, &buffer(t, &x), &mut out));
    assert_eq!(
        read(t, &out),
        weight(&source, "m").matvec(&x).unwrap()[1..3]
    );
}

#[test]
fn resolving_a_matrix_checks_its_tensors() {
    let name = |part: &str| format!("m.{part}");
    let changed = |part: &str, dtype: DType, shape: &[usize]| -> Result<AffineTensorsShape> {
        let mut source = Source::default();
        source.quantized("m", 3, DType::BF16, 11);
        let len = TensorDesc::new(dtype, shape).byte_len();
        source.put(&name(part), dtype, shape, vec![0; len]);
        affine().matrix(&source, "m").map(|t| t.shape())
    };
    assert_eq!(changed("scales", DType::BF16, &[3, 2]).unwrap(), [3, COLS]);
    for (part, dtype, shape) in [
        ("weight", DType::F32, [3, 8]),
        ("scales", DType::BF16, [2, 3]),
        ("scales", DType::F32, [3, 2]),
        ("biases", DType::BF16, [3, 4]),
        ("scales", DType::U8, [3, 2]),
    ] {
        assert_matches!(
            changed(part, dtype, &shape),
            Err(Error::Shape(_)),
            "{part} {dtype:?} {shape:?}"
        );
    }
    assert_matches!(
        affine().matrix(&Source::default(), "m"),
        Err(Error::InvalidConfig(_))
    );
}

type AffineTensorsShape = [usize; 2];

#[test]
fn layers_take_quantized_matrices() {
    fn layers<B>(_: &B)
    where
        B: ExactFeedForward<Affine>
            + ExactDeltaAttention<Affine>
            + ExactLatentAttention<Affine>
            + FeedForward<Affine>
            + DeltaAttention<Affine>
            + LatentAttention<Affine>,
    {
    }
    layers(&Backend::new());

    let mut source = Source::default();
    for (name, seed) in [("gate", 12), ("up", 15), ("down", 18)] {
        source.quantized(name, COLS, DType::BF16, seed);
    }
    let weights = SwigluWeights {
        gate: matrix(&source, "gate"),
        up: matrix(&source, "up"),
        down: matrix(&source, "down"),
    };
    for t in TYPES {
        let params = SwigluParams {
            dtype: t,
            hidden: COLS,
            intermediate: COLS,
            clamp: Some(1.5),
        };
        let x = values(t, 2 * COLS, 21);
        let mut out = empty(&params.rows(2));
        run(|b, batch| {
            FeedForward::<Affine>::feed_forward(
                b,
                batch,
                &params,
                &weights,
                &buffer(t, &x),
                &mut out,
            )
        });
        let product = |name: &str, x: &[f32]| -> Vec<f32> {
            weight(&source, name)
                .matvec(x)
                .unwrap()
                .iter()
                .map(|&v| round(t, v))
                .collect()
        };
        let want: Vec<f32> = x
            .chunks(COLS)
            .flat_map(|x| {
                let act: Vec<f32> = product("gate", x)
                    .iter()
                    .zip(product("up", x))
                    .map(|(gate, up)| {
                        let (gate, up) = (gate.min(1.5), up.clamp(-1.5, 1.5));
                        let silu = gate * (1.0 / (1.0 + (-gate).exp()));
                        round(t, round(t, silu) * up)
                    })
                    .collect();
                product("down", &act)
            })
            .collect();
        assert_eq!(bits(&read(t, &out)), bits(&want), "{t:?}");
    }
}

#[test]
fn an_unquantized_matrix_is_held_as_is() {
    let bytes = encode(DType::F32, &[1.0, 2.0]);
    let view = TensorView::new(TensorDesc::new(DType::F32, [1, 2]), &bytes).unwrap();
    let held = Affine::unquantized(DenseMatrix::new(view).unwrap());
    assert_matches!(held, AffineTensors::Dense(_));
}

#[test]
fn experts_run_from_quantized_records() {
    let mut source = Source::default();
    let names: Vec<Vec<String>> = (0..2)
        .map(|e| ["gate", "up", "down"].map(|p| format!("{e}.{p}")).into())
        .collect();
    for (seed, name) in (30..).step_by(3).zip(names.iter().flatten()) {
        source.quantized(name, COLS, DType::BF16, seed);
    }
    let t = DType::BF16;
    let params = SwigluParams {
        dtype: t,
        hidden: COLS,
        intermediate: COLS,
        clamp: Some(1.5),
    };
    let mut catalog = ExpertCatalog::default();
    let shapes = swiglu_shapes(&params);
    catalog.add(&affine(), &source, 0, &shapes, &names).unwrap();
    let catalog = Arc::new(catalog);
    let reader = SourceReader::new(Arc::clone(&catalog), Source(source.0.clone()));
    let store = OnDemand::new(Arc::new(Backend::new()), 2, reader).unwrap();
    let route = Routing {
        rows: vec![RouteRow {
            ids: vec![1, 0],
            weights: vec![0.75, 0.25],
        }],
        ..Routing::default()
    };
    let x = values(t, COLS, 22);
    let mut out = empty(&params.rows(1));
    run(|b, batch| {
        let experts = request(&store, 0, &Picks::all(&route), Priority::Demand)?;
        let record = catalog.layout(0)?;
        MoeBlock::<Affine>::moe_block(
            b,
            batch,
            &params,
            record,
            &buffer(t, &x),
            &route,
            experts,
            &mut out,
        )
    });
    let product = |name: String, x: &[f32]| -> Vec<f32> {
        weight(&source, &name)
            .matvec(x)
            .unwrap()
            .iter()
            .map(|&v| round(t, v))
            .collect()
    };
    let expert = |e: usize| {
        let act: Vec<f32> = product(format!("{e}.gate"), &x)
            .iter()
            .zip(product(format!("{e}.up"), &x))
            .map(|(gate, up)| {
                let (gate, up) = (gate.min(1.5), up.clamp(-1.5, 1.5));
                let silu = gate * (1.0 / (1.0 + (-gate).exp()));
                round(t, round(t, silu) * up)
            })
            .collect();
        product(format!("{e}.down"), &act)
    };
    let want: Vec<f32> = expert(0)
        .iter()
        .zip(expert(1))
        .map(|(a, b)| round(t, round(t, 0.25 * a) + round(t, 0.75 * b)))
        .collect();
    assert_eq!(bits(&read(t, &out)), bits(&want));
}
