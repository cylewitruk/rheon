//! Matrices in MLX's affine format, and the layers that use them.

mod common;

use std::{assert_matches, collections::HashMap, slice, sync::Arc};

use common::{TYPES, bits, buffer, empty, read, round, run, values};
use half::{bf16, f16};
use rheon_backend_cpu::{Backend, Batch, Buffer, Matrix};
use rheon_core::{
    Activations, Backend as _, Completion as _, DType, Dense, DenseMatrix, Error, Expert,
    ExpertCatalog, ExpertStore as _, HostMatrix as _, LayerExperts, Picks, Priority, QuantFormat,
    Queue as _, RecordArithmetic, Records, Result, RouteRow, Routing, Set, TensorDesc,
    TensorSource, TensorView, WeightArithmetic,
};
use rheon_experts::{OnDemand, SourceReader};
use rheon_layers::{
    base::{Contribution, Embedding, ExactLinear, Linear, LinearBack},
    ffn::{ExactFeedForward, FeedForward, SwigluArithmetic, SwigluParams, SwigluWeights},
    moe::{
        ByParts, ExpertRows, ExpertSteps, Formula, MoeBlock, MoeExperts, Own, RunsExperts, Steps,
        Swiglu, Values, request,
    },
    ssm::{DeltaAttention, ExactDeltaAttention},
};
use rheon_quant_mlx::{Affine, AffineParams, AffineTensors, AffineWeight, palette::Palette};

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
        self.packed(name, rows, t, seed, 4);
    }

    /// The same with `bits` per weight.
    fn packed(&mut self, name: &str, rows: usize, t: DType, seed: u16, bits: usize) {
        let words: Vec<u8> = (0..rows * COLS * bits / 32)
            .flat_map(|i| {
                let word = u32::try_from(i).unwrap().wrapping_mul(0x9E37_79B9) ^ u32::from(seed);
                word.to_le_bytes()
            })
            .collect();
        self.put(
            &format!("{name}.weight"),
            DType::U32,
            &[rows, COLS * bits / 32],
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
    let tensors = affine().matrix(source, name, None).unwrap();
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
            Linear::<Affine>::matmul(
                b,
                batch,
                t,
                WeightArithmetic::Stored,
                &m,
                &buffer(t, &x),
                &mut out,
            )?;
            Linear::<Affine>::matmul_transposed(
                b,
                batch,
                t,
                WeightArithmetic::Stored,
                &m,
                &buffer(t, &y),
                &mut back,
            )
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
fn an_embedding_is_the_formats_row_rounded_to_the_activation_type() {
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
        let want: Vec<f32> = [2, 0]
            .iter()
            .flat_map(|&row| w.embedding(row))
            .map(|v| round(t, v))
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
    let dense =
        Linear::<Dense>::matrix(&Backend::new(), &DenseMatrix::new(view).unwrap().into()).unwrap();
    let t = DType::BF16;
    let x = buffer(t, &values(t, COLS, 8));
    let product = |m: &Matrix| {
        let mut out = empty(&TensorDesc::new(t, [1, 2]));
        run(|b, batch| {
            Linear::<Affine>::matmul(b, batch, t, WeightArithmetic::Stored, m, &x, &mut out)
        });
        out.to_bytes()
    };
    assert_eq!(product(&m), product(&dense));
}

#[test]
fn rows_of_a_quantized_matrix_can_be_taken() {
    let mut source = Source::default();
    source.quantized("m", 4, DType::BF16, 9);
    let tensors = affine().matrix(&source, "m", None).unwrap();
    assert_eq!(tensors.shape(), [4, COLS]);
    let part = tensors.rows(1..3).unwrap();
    let m = Linear::<Affine>::matrix(&Backend::new(), &part).unwrap();
    let t = DType::F32;
    let x = values(t, COLS, 10);
    let mut out = empty(&TensorDesc::new(t, [1, 2]));
    run(|b, batch| {
        Linear::<Affine>::matmul(
            b,
            batch,
            t,
            WeightArithmetic::Stored,
            &m,
            &buffer(t, &x),
            &mut out,
        )
    });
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
        affine().matrix(&source, "m", None).map(|t| t.shape())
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
        affine().matrix(&Source::default(), "m", None),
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
            + FeedForward<Affine>
            + DeltaAttention<Affine>,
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
            stacked: false,
            arithmetic: SwigluArithmetic::DEFAULT,
        };
        let x = values(t, 2 * COLS, 21);
        let mut out = empty(&params.rows(2));
        run(|b, batch| {
            FeedForward::<Affine>::feed_forward(
                b,
                batch,
                &params,
                &weights,
                &SwigluWeights::default(),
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

/// Quantized experts, run by the backend's kernels.
type Stored4 = Set<Swiglu, Affine, Own>;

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
        stacked: false,
        arithmetic: SwigluArithmetic::DEFAULT,
    };
    let mut catalog = ExpertCatalog::<Stored4>::default();
    catalog.add(&affine(), &source, 0, params, &names).unwrap();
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
        let record = catalog.layer(0)?;
        MoeBlock::<Swiglu, Affine>::moe_block(
            b,
            batch,
            &params,
            record,
            &RecordArithmetic::default(),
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

/// What a SwiGLU with quantized matrices `names` (gate, up, down) and `choices` gives for one row of `bf16`.
fn swiglu(
    source: &Source,
    names: [&str; 3],
    choices: SwigluWeights<WeightArithmetic>,
    x: &[f32],
) -> Vec<f32> {
    let t = DType::BF16;
    let product = |name: &str, choice: WeightArithmetic, x: &[f32]| -> Vec<f32> {
        let weight = weight(source, name);
        let out = match choice {
            WeightArithmetic::Stored | WeightArithmetic::Fused => weight.matvec(x),
            WeightArithmetic::Rounded => {
                let x: Vec<bf16> = x.iter().map(|&v| bf16::from_f32(v)).collect();
                weight.matvec_rounded(&x)
            }
        };
        out.unwrap().iter().map(|&v| round(t, v)).collect()
    };
    let act: Vec<f32> = product(names[0], choices.gate, x)
        .iter()
        .zip(product(names[1], choices.up, x))
        .map(|(gate, up)| {
            let (gate, up) = (gate.min(1.5), up.clamp(-1.5, 1.5));
            let silu = gate * (1.0 / (1.0 + (-gate).exp()));
            round(t, round(t, silu) * up)
        })
        .collect();
    product(names[2], choices.down, &act)
}

/// No matrix rounded, then each alone.
fn one_at_a_time() -> [SwigluWeights<WeightArithmetic>; 4] {
    let rounded = WeightArithmetic::Rounded;
    let stored = SwigluWeights::default();
    [
        stored,
        SwigluWeights {
            gate: rounded,
            ..stored
        },
        SwigluWeights {
            up: rounded,
            ..stored
        },
        SwigluWeights {
            down: rounded,
            ..stored
        },
    ]
}

const SWIGLU: SwigluParams = SwigluParams {
    dtype: DType::BF16,
    hidden: COLS,
    intermediate: COLS,
    clamp: Some(1.5),
    stacked: false,
    arithmetic: SwigluArithmetic::DEFAULT,
};

#[test]
fn each_projection_of_a_feed_forward_layer_uses_its_own_choice() {
    let mut source = Source::default();
    let names = ["gate", "up", "down"];
    for (name, seed) in names.into_iter().zip([40, 43, 46]) {
        source.quantized(name, COLS, DType::BF16, seed);
    }
    let [gate, up, down] = names.map(|name| matrix(&source, name));
    let weights = SwigluWeights { gate, up, down };
    let x = values(DType::BF16, 2 * COLS, 23);
    let results = one_at_a_time().map(|choices| {
        let mut out = empty(&SWIGLU.rows(2));
        run(|b, batch| {
            let x = buffer(DType::BF16, &x);
            FeedForward::<Affine>::feed_forward(b, batch, &SWIGLU, &weights, &choices, &x, &mut out)
        });
        let got = read(DType::BF16, &out);
        let want: Vec<f32> = x
            .chunks(COLS)
            .flat_map(|x| swiglu(&source, names, choices, x))
            .collect();
        assert_eq!(bits(&got), bits(&want), "{choices:?}");
        bits(&got)
    });
    assert!((1..4).all(|at| results[at] != results[0]));
}

#[test]
fn experts_use_their_choices_however_their_picks_are_split() {
    let mut source = Source::default();
    let names: Vec<Vec<String>> = (0..2)
        .map(|e| ["gate", "up", "down"].map(|p| format!("{e}.{p}")).into())
        .collect();
    for (seed, name) in (50..).step_by(3).zip(names.iter().flatten()) {
        source.quantized(name, COLS, DType::BF16, seed);
    }
    let mut catalog = ExpertCatalog::<Stored4>::default();
    catalog.add(&affine(), &source, 0, SWIGLU, &names).unwrap();
    let catalog = Arc::new(catalog);
    let reader = SourceReader::new(Arc::clone(&catalog), Source(source.0.clone()));
    let store = OnDemand::new(Arc::new(Backend::new()), 2, reader).unwrap();
    let route = Routing {
        rows: vec![
            RouteRow {
                ids: vec![1, 0],
                weights: vec![0.75, 0.25],
            };
            3
        ],
        ..Routing::default()
    };
    let x = values(DType::BF16, 3 * COLS, 24);
    // The rows of `picks`, expert by expert.
    let rows = |picks: &Picks, choices: SwigluWeights<WeightArithmetic>| {
        let mut out = empty(&SWIGLU.rows(picks.picks.len()));
        run(|b, batch| {
            let experts = request(&store, 0, picks, Priority::Demand)?;
            MoeExperts::<Swiglu, Affine>::moe_experts(
                b,
                batch,
                &SWIGLU,
                catalog.layer(0)?,
                &choices.into(),
                &buffer(DType::BF16, &x),
                experts,
                &mut out,
            )
        });
        read(DType::BF16, &out)
    };
    let results = one_at_a_time().map(|choices| {
        let whole = rows(&Picks::all(&route), choices);
        let want: Vec<f32> = names
            .iter()
            .flat_map(|names| {
                let names = [&*names[0], &*names[1], &*names[2]];
                let source = &source;
                x.chunks(COLS)
                    .flat_map(move |x| swiglu(source, names, choices, x))
            })
            .collect();
        assert_eq!(bits(&whole), bits(&want), "{choices:?}");
        // Step by step, too.
        let picks = Picks::all(&route);
        let mut out = empty(&SWIGLU.rows(picks.picks.len()));
        run(|b, batch| {
            let experts = request(&store, 0, &picks, Priority::Demand)?;
            <ByParts as RunsExperts<Backend, Stored4>>::experts(
                b,
                batch,
                &SWIGLU,
                catalog.layer(0)?,
                &choices.into(),
                &buffer(DType::BF16, &x),
                experts,
                &mut out,
            )
        });
        let steps = read(DType::BF16, &out);
        assert_eq!(bits(&steps), bits(&whole), "{choices:?}");
        let parts = [0, 1].map(|rank| rows(&Picks::select(&route, |id| id == rank), choices));
        assert_eq!(bits(&parts.concat()), bits(&whole), "{choices:?}");
        bits(&whole)
    });
    assert!((1..4).all(|at| results[at] != results[0]));
}

/// Five matrices, one after another.
struct Chain;

impl Expert for Chain {
    type Params = ();

    fn shapes((): &()) -> Vec<[usize; 2]> {
        vec![[COLS, COLS]; 5]
    }

    fn activations((): &()) -> Activations {
        SWIGLU.activations()
    }
}

impl Formula for Chain {
    fn encode<B: ExpertSteps<Q>, Q: QuantFormat, R: Records<Q::Layout>>(
        steps: &mut Steps<'_, B, Q, R>,
        (): &(),
        x: &Values<B>,
    ) -> Result<Values<B>> {
        let first = steps.product(0, x)?;
        (1..5).try_fold(first, |x, matrix| steps.product(matrix, &x))
    }
}

/// Each matrix of a longer record uses the choice at its place.
#[test]
fn every_matrix_of_a_record_has_its_own_choice() {
    type Mine = Set<Chain, Affine, ByParts>;
    let t = DType::BF16;
    let mut source = Source::default();
    let names: Vec<String> = (0..5).map(|m| format!("m{m}")).collect();
    for (seed, name) in (60..).step_by(3).zip(&names) {
        source.quantized(name, COLS, t, seed);
    }
    let mut catalog = ExpertCatalog::<Mine>::default();
    catalog
        .add(&affine(), &source, 0, (), slice::from_ref(&names))
        .unwrap();
    let catalog = Arc::new(catalog);
    let reader = SourceReader::new(Arc::clone(&catalog), Source(source.0.clone()));
    let store = OnDemand::new(Arc::new(Backend::new()), 1, reader).unwrap();
    let route = Routing {
        rows: vec![RouteRow {
            ids: vec![0],
            weights: vec![1.0],
        }],
        ..Routing::default()
    };
    let x = buffer(t, &values(t, COLS, 26));
    let results = [None, Some(0), Some(1), Some(2), Some(3), Some(4)].map(|rounded| {
        let choices = [0, 1, 2, 3, 4].map(|matrix| {
            if rounded == Some(matrix) {
                WeightArithmetic::Rounded
            } else {
                WeightArithmetic::Stored
            }
        });
        let mut out = empty(&SWIGLU.rows(1));
        run(|b, batch| {
            <ByParts as RunsExperts<Backend, Mine>>::experts(
                b,
                batch,
                &(),
                catalog.layer(0)?,
                &choices.into(),
                &x,
                request(&store, 0, &Picks::all(&route), Priority::Demand)?,
                &mut out,
            )
        });
        // The same products on their own.
        let mut want = buffer(t, &values(t, COLS, 26));
        for (name, choice) in names.iter().zip(choices) {
            let mut next = empty(&SWIGLU.rows(1));
            run(|b, batch| {
                let m = matrix(&source, name);
                Linear::<Affine>::matmul(b, batch, t, choice, &m, &want, &mut next)
            });
            want = next;
        }
        assert_eq!(bits(&read(t, &out)), bits(&read(t, &want)), "{rounded:?}");
        bits(&read(t, &out))
    });
    assert!(results[1..].iter().any(|r| *r != results[0]));
    assert_ne!(results[5], results[0]);
}

/// A way to run a block of experts.
type Way = fn(
    &Backend,
    &mut Batch,
    &SwigluParams,
    &LayerExperts<Stored4>,
    &RecordArithmetic,
    &Buffer,
    &Routing,
    Vec<ExpertRows<Backend>>,
    &mut Buffer,
) -> Result<()>;

/// Experts of 4 and 8 bits, an unquantized one, one of 4 bits with `f32` scales, and ones of 3 and 6 bits, whose values cross bytes.
fn mixed() -> (Source, Affine, Vec<Vec<String>>) {
    let t = DType::BF16;
    let kinds: [(&str, Option<(u8, DType)>); 6] = [
        ("four", Some((4, DType::BF16))),
        ("eight", Some((8, DType::BF16))),
        ("plain", None),
        ("wide", Some((4, DType::F32))),
        ("three", Some((3, DType::BF16))),
        ("six", Some((6, DType::BF16))),
    ];
    let mut source = Source::default();
    let mut format = affine();
    let mut names: Vec<Vec<String>> = Vec::new();
    for (at, (kind, stored)) in (0..).zip(kinds) {
        let own = ["gate", "up", "down"].map(|part| format!("{kind}.{part}"));
        for (part, name) in (0..).zip(&own) {
            let seed = 90 + at * 11 + part * 3;
            if let Some((bits, scales)) = stored {
                source.packed(name, COLS, scales, seed, usize::from(bits));
                let params = AffineParams::new(bits, GROUP).unwrap();
                format.overrides.insert(name.clone(), Some(params));
            } else {
                let weights = values(t, COLS * COLS, seed);
                let weights: Vec<f32> = weights.iter().map(|w| w / 9.0).collect();
                let tensor = format!("{name}.weight");
                source.put(&tensor, t, &[COLS, COLS], encode(t, &weights));
                format.overrides.insert(name.clone(), None);
            }
        }
        names.push(own.into());
    }
    (source, format, names)
}

/// An expert that isn't picked, and whose weights can't be rounded, doesn't stop one whose can.
#[test]
fn only_served_experts_decide_what_a_call_may_do() {
    let t = DType::BF16;
    let (mut source, mut format, mut names) = mixed();
    // One that can't be multiplied with at all.
    let odd = ["gate", "up", "down"].map(|part| format!("odd.{part}"));
    for name in &odd {
        let bytes = vec![0; COLS * COLS * 4];
        source.put(&format!("{name}.weight"), DType::U32, &[COLS, COLS], bytes);
        format.overrides.insert(name.clone(), None);
    }
    names.push(odd.into());
    let x = values(t, 2 * COLS, 25);
    let mut catalog = ExpertCatalog::<Stored4>::default();
    catalog.add(&format, &source, 0, SWIGLU, &names).unwrap();
    let catalog = Arc::new(catalog);
    let reader = SourceReader::new(Arc::clone(&catalog), Source(source.0.clone()));
    let store = OnDemand::new(Arc::new(Backend::new()), 1, reader).unwrap();
    for (way, expert) in [0, 3].into_iter().flat_map(|e| [(0, e), (1, e)]) {
        let route = Routing {
            rows: vec![RouteRow {
                ids: vec![expert],
                weights: vec![1.0],
            }],
            ..Routing::default()
        };
        let ways: [Way; 2] = [
            <Own as RunsExperts<Backend, Stored4>>::block,
            <ByParts as RunsExperts<Backend, Stored4>>::block,
        ];
        let backend = Backend::new();
        let got = ways[way](
            &backend,
            &mut backend.new_queue().unwrap().batch(),
            &SWIGLU,
            catalog.layer(0).unwrap(),
            &RecordArithmetic::from([WeightArithmetic::Rounded; 3]),
            &buffer(t, &x[..COLS]),
            &route,
            request(&store, 0, &Picks::all(&route), Priority::Demand).unwrap(),
            &mut empty(&SWIGLU.rows(1)),
        );
        match expert {
            0 => got.unwrap(),
            _ => assert_matches!(got, Err(Error::Unsupported(_))),
        }
        // Nor does one that comes without picks, when it is run either.
        if expert == 0 {
            let reader = SourceReader::new(Arc::clone(&catalog), Source(source.0.clone()));
            let store = OnDemand::new(Arc::new(Backend::new()), 2, reader).unwrap();
            let made = [None, Some(3), Some(4)].map(|idle| {
                let mut out = empty(&SWIGLU.rows(1));
                run(|b, batch| {
                    let mut experts = request(&store, 0, &Picks::all(&route), Priority::Demand)?;
                    for lease in store.request(0, idle.as_slice(), Priority::Demand)? {
                        let picks = Vec::new();
                        experts.push(ExpertRows {
                            lease,
                            picks,
                            weights: Vec::new(),
                        });
                    }
                    ways[way](
                        b,
                        batch,
                        &SWIGLU,
                        catalog.layer(0)?,
                        &RecordArithmetic::from([WeightArithmetic::Rounded; 3]),
                        &buffer(t, &x[..COLS]),
                        &route,
                        experts,
                        &mut out,
                    )
                });
                bits(&read(t, &out))
            });
            assert!(made[1..].iter().all(|m| *m == made[0]));
        }
        // An expert of another layer isn't one of these, whatever its number.
        let mut other = ExpertCatalog::<Stored4>::default();
        other.add(&format, &source, 1, SWIGLU, &names).unwrap();
        let got = ways[way](
            &backend,
            &mut backend.new_queue().unwrap().batch(),
            &SWIGLU,
            other.layer(1).unwrap(),
            &RecordArithmetic::default(),
            &buffer(t, &x[..COLS]),
            &route,
            request(&store, 0, &Picks::all(&route), Priority::Demand).unwrap(),
            &mut empty(&SWIGLU.rows(1)),
        );
        assert_matches!(got, Err(Error::InvalidConfig(_)));
    }
}

/// Experts of 3, 4, 6 and 8 bits and unquantized ones, with scales of two types, in one layer. Each gives what it gives in a layer of its
/// own, whichever is picked with it.
#[test]
fn experts_of_one_layer_may_be_stored_differently() {
    let t = DType::BF16;
    let (source, format, names) = mixed();
    let x = values(t, 2 * COLS, 25);
    // What the layer of `names` makes of `route`.
    let outputs = |names: &[Vec<String>], route: &Routing| {
        let mut catalog = ExpertCatalog::<Stored4>::default();
        catalog.add(&format, &source, 0, SWIGLU, names).unwrap();
        let catalog = Arc::new(catalog);
        let layouts = catalog.layer(0).unwrap().layouts().len();
        let reader = SourceReader::new(Arc::clone(&catalog), Source(source.0.clone()));
        // Fewer slots than experts, so that each is also loaded over another kind.
        let store = OnDemand::new(Arc::new(Backend::new()), 2, reader).unwrap();
        let rows = route.rows.len();
        // By the backend's kernels, and step by step.
        let ways: [Way; 2] = [
            <Own as RunsExperts<Backend, Stored4>>::block,
            <ByParts as RunsExperts<Backend, Stored4>>::block,
        ];
        let [own, parts] = ways.map(|way| {
            let mut out = empty(&SWIGLU.rows(rows));
            run(|b, batch| {
                let experts = request(&store, 0, &Picks::all(route), Priority::Demand)?;
                way(
                    b,
                    batch,
                    &SWIGLU,
                    catalog.layer(0)?,
                    &RecordArithmetic::default(),
                    &buffer(t, &x[..rows * COLS]),
                    route,
                    experts,
                    &mut out,
                )
            });
            bits(&read(t, &out))
        });
        assert_eq!(own, parts);
        (layouts, own)
    };
    let alone = |expert: u16| Routing {
        rows: vec![RouteRow {
            ids: vec![expert],
            weights: vec![1.0],
        }],
        ..Routing::default()
    };
    let kinds = names.len();
    let each: Vec<Vec<u32>> = (0..kinds)
        .map(|e| outputs(&names[e..=e], &alone(0)).1)
        .collect();
    assert!((1..kinds).all(|e| each[e] != each[0]));
    for (expert, want) in (0..).zip(&each) {
        let (layouts, got) = outputs(&names, &alone(expert));
        assert_eq!((layouts, &got), (kinds, want), "{expert}");
    }
    // Two kinds in one row, in both orders of their picks, and other ones in the next row.
    for pair in [[0, 2], [2, 0], [1, 3], [3, 1], [4, 5], [5, 0]] {
        let row = |ids: [u16; 2]| RouteRow {
            ids: ids.into(),
            weights: vec![1.0, 0.0],
        };
        let route = Routing {
            rows: vec![row(pair), row(pair)],
            ..Routing::default()
        };
        let (_, got) = outputs(&names, &route);
        assert_eq!(got[..COLS], each[usize::from(pair[0])], "{pair:?}");
    }
}

#[test]
fn rounded_experts_need_bf16_scales_and_activations() {
    for (scales, t) in [(DType::F32, DType::BF16), (DType::BF16, DType::F32)] {
        let mut source = Source::default();
        let names: Vec<String> = ["gate", "up", "down"].map(String::from).into();
        for (seed, name) in (70..).step_by(3).zip(&names) {
            source.quantized(name, COLS, scales, seed);
        }
        let params = SwigluParams { dtype: t, ..SWIGLU };
        let mut catalog = ExpertCatalog::<Stored4>::default();
        catalog
            .add(&affine(), &source, 0, params, &[names])
            .unwrap();
        let catalog = Arc::new(catalog);
        let reader = SourceReader::new(Arc::clone(&catalog), source);
        let store = OnDemand::new(Arc::new(Backend::new()), 1, reader).unwrap();
        let (backend, x) = (Backend::new(), empty(&params.rows(1)));
        let route = Routing {
            rows: vec![RouteRow {
                ids: vec![0],
                weights: vec![1.0],
            }],
            ..Routing::default()
        };
        for choices in one_at_a_time() {
            let mut batch = backend.new_queue().unwrap().batch();
            let experts = request(&store, 0, &Picks::all(&route), Priority::Demand).unwrap();
            let got = MoeExperts::<Swiglu, Affine>::moe_experts(
                &backend,
                &mut batch,
                &params,
                catalog.layer(0).unwrap(),
                &choices.into(),
                &x,
                experts,
                &mut empty(&params.rows(1)),
            );
            match got {
                Ok(()) => assert_eq!(choices, SwigluWeights::default()),
                got => assert_matches!(got, Err(Error::Unsupported(_))),
            }
        }
    }
}

impl Source {
    /// Matrix `from` again as `to`, its scales and biases a palette.
    fn paletted(&mut self, from: &str, to: &str) {
        let part = |part: &str| self.require(&format!("{from}.{part}")).unwrap();
        let weight = part("weight").bytes().len();
        let p = Palette::new(&part("scales"), &part("biases"), weight).unwrap();
        let t = part("scales").desc().dtype;
        let (desc, words) = self.0[&format!("{from}.weight")].clone();
        self.0.insert(format!("{to}.weight"), (desc, words));
        let palette = Palette::palette_desc(t, p.width);
        self.0.insert(format!("{to}.palette"), (palette, p.palette));
        let indices = TensorDesc::new(DType::U8, [p.indices.len()]);
        self.0.insert(format!("{to}.indices"), (indices, p.indices));
    }
}

/// Both products of matrix `m` of `source`, with `arithmetic`, for `rows` rows of type `t`.
fn products(
    source: &Source,
    m: &str,
    t: DType,
    arithmetic: WeightArithmetic,
    rows: usize,
) -> [Vec<f32>; 2] {
    let (matrix, outputs) = (matrix(source, m), 5);
    let (x, y) = (values(t, rows * COLS, 2), values(t, rows * outputs, 3));
    let mut out = empty(&TensorDesc::new(t, [rows, outputs]));
    let mut back = empty(&TensorDesc::new(t, [rows, COLS]));
    run(|b, batch| {
        Linear::<Affine>::matmul(b, batch, t, arithmetic, &matrix, &buffer(t, &x), &mut out)?;
        Linear::<Affine>::matmul_transposed(
            b,
            batch,
            t,
            arithmetic,
            &matrix,
            &buffer(t, &y),
            &mut back,
        )
    });
    [read(t, &out), read(t, &back)]
}

#[test]
fn every_arithmetic_reads_a_paletted_matrix_as_the_quantized_one() {
    for scales in TYPES {
        let mut source = Source::default();
        source.quantized("m", 5, scales, 7);
        source.paletted("m", "p");
        for t in TYPES {
            let rounded = scales == DType::BF16 && t == DType::BF16;
            let arithmetics = [WeightArithmetic::Stored, WeightArithmetic::Fused]
                .into_iter()
                .chain(rounded.then_some(WeightArithmetic::Rounded));
            for arithmetic in arithmetics {
                for rows in [1, 3] {
                    let [a, b] = products(&source, "m", t, arithmetic, rows);
                    let [c, d] = products(&source, "p", t, arithmetic, rows);
                    let case = format!("{scales:?} scales, {t:?}, {arithmetic:?}, {rows} rows");
                    assert_eq!((bits(&c), bits(&d)), (bits(&a), bits(&b)), "{case}");
                }
            }
        }
    }
}

#[test]
fn experts_run_from_paletted_records_as_from_quantized_ones() {
    let t = DType::BF16;
    let params = SwigluParams {
        dtype: t,
        hidden: COLS,
        intermediate: COLS,
        clamp: Some(1.5),
        stacked: false,
        arithmetic: SwigluArithmetic::DEFAULT,
    };
    let mut source = Source::default();
    let names = |prefix: &str| -> Vec<Vec<String>> {
        (0..2)
            .map(|e| {
                ["gate", "up", "down"]
                    .map(|p| format!("{prefix}{e}.{p}"))
                    .into()
            })
            .collect()
    };
    for (seed, name) in (30..).step_by(3).zip(names("").iter().flatten()) {
        source.quantized(name, COLS, t, seed);
        source.paletted(name, &format!("p{name}"));
    }
    let route = Routing {
        rows: vec![RouteRow {
            ids: vec![1, 0],
            weights: vec![0.75, 0.25],
        }],
        ..Routing::default()
    };
    let x = values(t, COLS, 22);
    let through_records = |prefix: &str| {
        let mut catalog = ExpertCatalog::<Stored4>::default();
        catalog
            .add(&affine(), &source, 0, params, &names(prefix))
            .unwrap();
        let catalog = Arc::new(catalog);
        let reader = SourceReader::new(Arc::clone(&catalog), Source(source.0.clone()));
        let store = OnDemand::new(Arc::new(Backend::new()), 2, reader).unwrap();
        let mut out = empty(&params.rows(1));
        run(|b, batch| {
            let experts = request(&store, 0, &Picks::all(&route), Priority::Demand)?;
            MoeBlock::<Swiglu, Affine>::moe_block(
                b,
                batch,
                &params,
                catalog.layer(0)?,
                &RecordArithmetic::default(),
                &buffer(t, &x),
                &route,
                experts,
                &mut out,
            )
        });
        (catalog.size(), read(t, &out))
    };
    let ((plain, want), (paletted, got)) = (through_records(""), through_records("p"));
    assert_eq!(bits(&got), bits(&want));
    assert!(
        paletted < plain,
        "records of {paletted} against {plain} bytes"
    );
}

/// `dy · W` for each row of `dy`, each input's sum over `W`'s rows in order, `W` given by its rows.
fn back_by_rows(dy: &[f32], rows: &[Vec<f32>]) -> Vec<f32> {
    dy.chunks(rows.len())
        .flat_map(|dy| {
            let mut dx = vec![0.0_f32; rows[0].len()];
            for (dy, row) in dy.iter().zip(rows) {
                for (dx, w) in dx.iter_mut().zip(row) {
                    *dx += dy * w;
                }
            }
            dx
        })
        .collect()
}

#[test]
fn a_products_input_gradient_uses_the_weights_its_forward_used() {
    let (outputs, rows) = (5, 3);
    // Values `bf16` can't hold: a gradient keeps them.
    let dy: Vec<f32> = values(DType::F32, rows * outputs, 8)
        .iter()
        .map(|v| v * (1.0 + 1.0 / 1024.0))
        .collect();
    for scales in TYPES {
        let mut source = Source::default();
        source.quantized("m", outputs, scales, 7);
        source.paletted("m", "p");
        let w = weight(&source, "m");
        let stored: Vec<Vec<f32>> = w.dequantize().chunks(COLS).map(<[f32]>::to_vec).collect();
        let rounded: Vec<Vec<f32>> = (0..outputs).map(|row| w.embedding(row)).collect();
        for m in ["m", "p"] {
            let matrix = matrix(&source, m);
            let gradient = |t: DType, arithmetic: WeightArithmetic, dy: &[f32]| {
                let mut dx = empty(&TensorDesc::new(DType::F32, [rows, COLS]));
                let backend = Backend::new();
                let queue = backend.new_queue().unwrap();
                let mut batch = queue.batch();
                LinearBack::<Affine>::linear_back(
                    &backend,
                    &mut batch,
                    t,
                    arithmetic,
                    &matrix,
                    &buffer(DType::F32, dy),
                    Contribution::written(&mut dx),
                )?;
                queue.commit(batch).wait_host().unwrap();
                Ok::<_, Error>(read(DType::F32, &dx))
            };
            for t in TYPES {
                for arithmetic in [WeightArithmetic::Stored, WeightArithmetic::Fused] {
                    let case = format!("{m}, {scales:?} scales, {t:?}, {arithmetic:?}");
                    let got = gradient(t, arithmetic, &dy).unwrap();
                    assert_eq!(bits(&got), bits(&back_by_rows(&dy, &stored)), "{case}");
                }
            }
            let rounds = gradient(DType::BF16, WeightArithmetic::Rounded, &dy);
            if scales == DType::BF16 {
                let got = rounds.unwrap();
                assert_eq!(
                    bits(&got),
                    bits(&back_by_rows(&dy, &rounded)),
                    "{m}, rounded"
                );
                // `dy` isn't narrowed to the forward's type.
                let narrowed: Vec<f32> = dy.iter().map(|&v| round(DType::BF16, v)).collect();
                assert_ne!(bits(&got), bits(&back_by_rows(&narrowed, &rounded)), "{m}");
            } else {
                assert_matches!(rounds, Err(Error::Unsupported(_)), "{m}");
            }
            let refused = gradient(DType::F32, WeightArithmetic::Rounded, &dy);
            assert_matches!(refused, Err(Error::Unsupported(_)), "{m}");
        }
    }
}

/// What a product may read is what it does read: rounded weights only where scales and activations are `bf16`, and activations of
/// the types the CPU computes in.
#[test]
fn reads_say_what_products_take() {
    use rheon_core::DenseLayout;
    use rheon_layers::base::{Operation, Reads as _, Usage};
    use rheon_quant_mlx::{AffineLayout, AffineParams};

    let backend = Backend::new();
    let quantized = |scales| AffineLayout::Quantized {
        params: AffineParams::new(4, 32).unwrap(),
        scales,
    };
    let usage = |dtype, arithmetic| Usage::new(Operation::Gathered, dtype, arithmetic);
    let (rounded, stored) = (WeightArithmetic::Rounded, WeightArithmetic::Stored);
    backend
        .reads(usage(DType::BF16, rounded), &quantized(DType::BF16))
        .unwrap();
    backend
        .reads(usage(DType::F32, stored), &quantized(DType::BF16))
        .unwrap();
    assert!(
        backend
            .reads(usage(DType::F32, rounded), &quantized(DType::BF16))
            .is_err()
    );
    assert!(
        backend
            .reads(usage(DType::BF16, rounded), &quantized(DType::F32))
            .is_err()
    );
    let plain = AffineLayout::Dense(DenseLayout::Plain(DType::BF16));
    backend.reads(usage(DType::F32, rounded), &plain).unwrap();
    assert!(backend.reads(usage(DType::F16, stored), &plain).is_err());
    let bytes = AffineLayout::Dense(DenseLayout::Plain(DType::U8));
    assert!(backend.reads(usage(DType::BF16, stored), &bytes).is_err());
    assert!(
        backend
            .reads(usage(DType::BF16, stored), &quantized(DType::U8))
            .is_err()
    );
}
