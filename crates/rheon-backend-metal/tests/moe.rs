//! Feed-forward layers, routes, experts and their combination against MLX's answers on a GPU, byte for byte; see
//! `fixtures/generate_moe.py`.

#![cfg(target_os = "macos")]

use std::{assert_matches, mem, ops::Range, sync::Arc, thread, time::Duration};

use half::bf16;
use rheon_backend_cpu::Backend as Cpu;
use rheon_backend_metal::{Backend, Batch, Buffer, Matrix, Pinning};
use rheon_core::{
    Activations, Backend as _, Batch as _, BufferWriter as _, CombineOrder, Completion as _, DType,
    Dense, DenseLayout, DenseMatrix, DeviceBuffer as _, Error, ExpertKey, ExpertStore as _, Landed,
    Lease, PickId, Picks, Pins as _, Priority, Queue as _, RecordArithmetic, RecordLayout, Records,
    RouteRow, Routing, Signal as _, Slot, TensorView,
    WeightArithmetic::{self, Fused, Rounded, Stored},
    encode_record,
};
use rheon_experts::{MemoryReader, OnDemand, Resident};
use rheon_layers::{
    base::Linear,
    ffn::{
        FeedForward, PickWeight, SwigluActivation as _, SwigluArithmetic, SwigluParams,
        SwigluRounding, SwigluWeights,
    },
    moe::{
        ExpertRows, MoeBlock, MoeCombine as _, MoeCombinePlaced as _, MoeEarly, MoeExperts,
        MoeRouted, MoeRouter as _, Normalize, PickRows, RouterParams, RouterWeights, Sum, Swiglu,
        pick_order, request, swiglu_shapes,
    },
};
use rheon_quant_mlx::{
    Affine, AffineEncoding, AffineLayout, AffineParams, AffineTensors, AffineWeight,
};
use rheon_testing::{
    device::output_over as run,
    values::{bytes, floats, repeated as pattern, rows_desc as desc, rows_view as view, same},
};
use rheon_weights_safetensors::Safetensors;
use rows::gpu;

mod rows;

type File = Safetensors<&'static [u8]>;

fn open() -> File {
    Safetensors::parse(include_bytes!("fixtures/mlx_moe.safetensors").as_slice()).unwrap()
}

fn params(dtype: DType, hidden: usize, intermediate: usize, clamp: Option<f32>) -> SwigluParams {
    SwigluParams {
        dtype,
        hidden,
        intermediate,
        clamp,
        stacked: false,
        arithmetic: SwigluArithmetic::DEFAULT,
    }
}

#[test]
fn activations_equal_mlxs() {
    let backend = Backend::new().unwrap();
    let file = open();
    for (name, dtype) in [("bf16", DType::BF16), ("f32", DType::F32)] {
        for (limit, clamp) in [("None", None), ("1.003", Some(1.003)), ("10.0", Some(10.0))] {
            let key = format!("swiglu.{name}.{limit}");
            let get = |part: &str| file.get(&format!("{key}.{part}")).unwrap();
            let want = get("out");
            let [gate, up] = ["gate", "up"].map(|part| backend.upload(&get(part)).unwrap());
            // Also as several rows.
            for rows in [1, 4] {
                let params = params(dtype, 1, want.desc().numel() / rows, clamp);
                let got = run(&backend, &params.inner(rows), 0xee, |batch, out| {
                    backend.swiglu(batch, &params, &gate, &up, out)
                });
                gpu::like_mlx(&key, &got, want.bytes(), dtype);
            }
        }
    }
}

/// The CPU's answers are MLX's here too, but for rounding.
#[test]
fn activations_of_odd_values_equal_mlxs() {
    let (backend, cpu) = (Backend::new().unwrap(), Cpu::new());
    let file = open();
    for (name, dtype) in [("bf16", DType::BF16), ("f32", DType::F32)] {
        for (limit, clamp) in [
            ("None", None),
            ("3.0", Some(3.0)),
            ("-1.0", Some(-1.0)),
            ("nan", Some(f32::NAN)),
        ] {
            let get = |part: &str| file.get(&format!("odd.{name}.{limit}.{part}")).unwrap();
            let params = params(dtype, 1, get("out").desc().numel(), clamp);
            let got = run(&backend, &params.inner(1), 0xee, |batch, out| {
                let [gate, up] = ["gate", "up"].map(|part| backend.upload(&get(part)).unwrap());
                backend.swiglu(batch, &params, &gate, &up, out)
            });
            let queue = cpu.new_queue().unwrap();
            let mut batch = queue.batch();
            let [gate, up] = ["gate", "up"].map(|part| cpu.upload(&get(part)).unwrap());
            let mut out = cpu.alloc(&params.inner(1)).unwrap();
            cpu.swiglu(&mut batch, &params, &gate, &up, &mut out)
                .unwrap();
            queue.commit(batch).wait_host().unwrap();
            let want = get("out").to_f32s().unwrap();
            let off = if gpu::measured() { 0.0 } else { 1e-6 };
            for (got, off) in [(got, off), (out.to_bytes(), 1e-6)] {
                for (at, (got, want)) in floats(dtype, &got).iter().zip(&want).enumerate() {
                    let (gate, up) = (get("gate"), get("up"));
                    let x = [gate, up].map(|v| v.to_f32s().unwrap()[at]);
                    let equal = got.to_bits() == want.to_bits()
                        || (got.is_nan() && want.is_nan())
                        || (off > 0.0
                            && want.is_finite()
                            && (got - want).abs() <= off * want.abs());
                    assert!(equal, "{name}, {limit}, {x:?}: {got} instead of {want}");
                }
            }
        }
    }
}

/// A matrix of a feed-forward case, whichever kind it is.
fn upload(backend: &Backend, file: &File, name: &str, [rows, cols]: [usize; 2]) -> Matrix {
    let get = |part: &str| file.get(&format!("{name}.{part}"));
    if let Some(table) = get("table") {
        let dtype = table.desc().dtype;
        let bytes = pattern(table.bytes(), dtype.size_bytes(), rows, cols);
        let matrix = DenseMatrix::new(view(dtype, rows, &bytes)).unwrap();
        return Linear::<Affine>::matrix(backend, &AffineTensors::Dense(matrix.into())).unwrap();
    }
    let table = |part: &str| get(part).unwrap().bytes();
    let words = pattern(table("words"), 4, rows, cols / 8);
    let scales = pattern(table("scales"), 2, rows, cols / 64);
    let biases = pattern(table("biases"), 2, rows, cols / 64);
    let tensors = AffineTensors::Quantized {
        shape: [rows, cols],
        weight: view(DType::U32, rows, &words),
        scales: view(DType::BF16, rows, &scales),
        biases: view(DType::BF16, rows, &biases),
        params: AffineParams::new(4, 64).unwrap(),
    };
    Linear::<Affine>::matrix(backend, &tensors).unwrap()
}

#[test]
fn feed_forward_layers_equal_mlxs_stacked_or_not() {
    let backend = Backend::new().unwrap();
    let file = open();
    let mut changed = 0;
    for (case, hidden, inner, rows, dtype, arithmetic) in [
        ("split", 1024, 256, 100, DType::BF16, Rounded),
        ("halves", 512, 48, 14, DType::BF16, Rounded),
        ("stored", 512, 64, 3, DType::BF16, Stored),
        ("dense", 300, 10, 12, DType::F32, Stored),
        ("narrow", 40, 2, 12, DType::F32, Stored),
        ("inside", 200, 4, 12, DType::F32, Stored),
        ("tall", 4, 300, 12, DType::F32, Stored),
        ("mixed", 640, 32, 3, DType::BF16, Stored),
    ] {
        let key = format!("ffn.{case}");
        let matrix = |name: &str, shape| upload(&backend, &file, &format!("{key}.{name}"), shape);
        let weights = SwigluWeights {
            gate: matrix("gate", [inner, hidden]),
            up: matrix("up", [inner, hidden]),
            down: matrix("down", [hidden, inner]),
        };
        let table = file.get(&format!("{key}.x.table")).unwrap();
        let x = pattern(table.bytes(), dtype.size_bytes(), rows, hidden);
        let x = backend.upload(&view(dtype, rows, &x)).unwrap();
        let arithmetic = SwigluWeights {
            gate: arithmetic,
            up: arithmetic,
            down: arithmetic,
        };
        let mut answers = Vec::new();
        for (name, stacked) in [("stacked", true), ("separate", false)] {
            let Some(want) = file.get(&format!("{key}.{name}.out")) else {
                continue;
            };
            let params = SwigluParams {
                stacked,
                ..params(dtype, hidden, inner, Some(3.0))
            };
            let got = run(&backend, &params.rows(rows), 0xee, |batch, out| {
                FeedForward::<Affine>::feed_forward(
                    &backend,
                    batch,
                    &params,
                    &weights,
                    &arithmetic,
                    &x,
                    out,
                )
            });
            gpu::like_mlx(&format!("{key}, {name}"), &got, want.bytes(), dtype);
            answers.push(got);
        }
        answers.dedup();
        changed += answers.len() - 1;
    }
    // A stack's grouping shows in two of the cases.
    assert_eq!(changed, 2);
}

const ARITHMETICS: [[WeightArithmetic; 3]; 4] = [
    [Stored, Stored, Stored],
    [Rounded, Stored, Stored],
    [Stored, Rounded, Stored],
    [Stored, Stored, Rounded],
];

/// Each matrix of a layer has its own arithmetic.
#[test]
fn feed_forward_layers_are_their_products_and_activation() {
    let backend = Backend::new().unwrap();
    let file = open();
    let (hidden, inner, rows, dtype) = (512, 64, 14, DType::BF16);
    let matrix = |name: &str, shape| upload(&backend, &file, &format!("ffn.stored.{name}"), shape);
    let weights = SwigluWeights {
        gate: matrix("gate", [inner, hidden]),
        up: matrix("up", [inner, hidden]),
        down: matrix("down", [hidden, inner]),
    };
    let table = file.get("ffn.stored.x.table").unwrap();
    let x = pattern(table.bytes(), 2, rows, hidden);
    let x = backend.upload(&view(dtype, rows, &x)).unwrap();
    let params = params(dtype, hidden, inner, Some(3.0));
    let mut answers = Vec::new();
    for arithmetic in ARITHMETICS {
        let [gate, up, down] = arithmetic;
        let choices = SwigluWeights { gate, up, down };
        let got = run(&backend, &params.rows(rows), 0xee, |batch, out| {
            let (params, weights) = (&params, &weights);
            FeedForward::<Affine>::feed_forward(&backend, batch, params, weights, &choices, &x, out)
        });
        let product = |matrix: &Matrix, arithmetic, x: &Buffer, width| {
            let got = run(&backend, &desc(dtype, rows, width), 0xee, |batch, out| {
                Linear::<Affine>::matmul(&backend, batch, dtype, arithmetic, matrix, x, out)
            });
            backend.upload(&view(dtype, rows, &got)).unwrap()
        };
        let gate = product(&weights.gate, gate, &x, inner);
        let up = product(&weights.up, up, &x, inner);
        let act = run(&backend, &params.inner(rows), 0xee, |batch, out| {
            backend.swiglu(batch, &params, &gate, &up, out)
        });
        let act = backend.upload(&view(dtype, rows, &act)).unwrap();
        let want = product(&weights.down, down, &act, hidden).to_bytes();
        same(&format!("{arithmetic:?}"), &got, &want, dtype);
        answers.push(got);
    }
    answers.sort();
    answers.dedup();
    assert_eq!(answers.len(), ARITHMETICS.len());
}

#[test]
fn feed_forward_layers_that_do_not_fit_are_refused() {
    let backend = Backend::new().unwrap();
    let mut batch = backend.new_queue().unwrap().batch();
    let params = params(DType::F32, 6, 4, None);
    let buffer = |rows, width| backend.alloc(&desc(DType::F32, rows, width)).unwrap();
    let matrix = |rows, cols| {
        let bytes = vec![0; rows * cols * 4];
        let matrix = DenseMatrix::new(view(DType::F32, rows, &bytes)).unwrap();
        Linear::<Dense>::matrix(&backend, &matrix.into()).unwrap()
    };
    let stored = SwigluWeights::<WeightArithmetic>::default();
    let shapes = [[4, 6], [4, 6], [6, 4]];
    // A matrix that is another way up, then rows that are too many or too few.
    let mut calls = vec![
        (shapes, 2, 2, true),
        (shapes, 2, 3, false),
        (shapes, 3, 2, false),
    ];
    for at in 0..3 {
        let mut shapes = shapes;
        shapes[at].reverse();
        calls.push((shapes, 2, 2, false));
    }
    for (shapes, rows, out_rows, fits) in calls {
        let [gate, up, down] = shapes.map(|[rows, cols]| matrix(rows, cols));
        let weights = SwigluWeights { gate, up, down };
        let (x, mut out) = (buffer(rows, 6), buffer(out_rows, 6));
        let (batch, out) = (&mut batch, &mut out);
        let got = FeedForward::<Dense>::feed_forward(
            &backend, batch, &params, &weights, &stored, &x, out,
        );
        if fits {
            got.unwrap();
        } else {
            assert_matches!(got, Err(Error::Shape(_)), "{shapes:?}, {rows}, {out_rows}");
        }
    }
    // A quantized matrix in a layer of unquantized ones.
    let file = open();
    let gate = upload(&backend, &file, "ffn.stored.gate", [64, 512]);
    let up = upload(&backend, &file, "ffn.stored.up", [64, 512]);
    let down = upload(&backend, &file, "ffn.stored.down", [512, 64]);
    let weights = SwigluWeights { gate, up, down };
    let large = self::params(DType::BF16, 512, 64, None);
    let x = backend.alloc(&large.rows(1)).unwrap();
    let mut out = backend.alloc(&large.rows(1)).unwrap();
    let (batch_, out) = (&mut batch, &mut out);
    let got =
        FeedForward::<Dense>::feed_forward(&backend, batch_, &large, &weights, &stored, &x, out);
    assert_matches!(got, Err(Error::Unsupported(_)));
    let (full, short) = (buffer(2, 4), buffer(1, 4));
    let mut out = buffer(2, 4);
    let got = backend.swiglu(&mut batch, &params, &full, &short, &mut out);
    assert_matches!(got, Err(Error::Shape(_)));
    let mut out = buffer(1, 4);
    let got = backend.swiglu(&mut batch, &params, &full, &full, &mut out);
    assert_matches!(got, Err(Error::Shape(_)));
}

const fn key(expert: u16) -> ExpertKey {
    ExpertKey { layer: 0, expert }
}

const fn pick(row: usize, position: usize) -> PickId {
    PickId { row, position }
}

type Store = OnDemand<Backend, MemoryReader>;

/// A stack of experts in the fixtures.
struct Stack {
    params: SwigluParams,
    layout: RecordLayout<AffineLayout>,
    affine: AffineParams,
    records: Vec<Vec<u8>>,
}

const CASES: [(&str, usize, usize, usize, u8); 5] = [
    ("g64", 128, 64, 64, 4),
    ("g32", 512, 96, 32, 4),
    ("eight", 64, 128, 64, 8),
    ("wide", 128, 512, 64, 4),
    ("uneven", 128, 44, 32, 4),
];

impl Stack {
    fn open(file: &File, case: usize) -> Self {
        let (name, hidden, inner, group, bits) = CASES[case];
        let params = params(DType::BF16, hidden, inner, Some(3.0));
        let affine = AffineParams::new(bits, group).unwrap();
        let quantized = AffineLayout::Quantized {
            params: affine,
            scales: DType::BF16,
        };
        let matrices = swiglu_shapes(&params).map(|[rows, cols]| {
            let whole = cols.is_multiple_of(group);
            let dense = AffineLayout::Dense(DenseLayout::Plain(DType::BF16));
            (rows, cols, if whole { quantized } else { dense })
        });
        let layout = RecordLayout::new(matrices).unwrap();
        let records = (0..4)
            .map(|expert| {
                let parts = ["gate", "up", "down"].into_iter().flat_map(|matrix| {
                    ["weight", "scales", "biases"].map(|part| format!("{matrix}.{part}"))
                });
                let tensors: Vec<_> = parts
                    .filter_map(|part| file.get(&format!("experts.{name}.{part}")))
                    .map(|tensor| tensor.index(expert).unwrap())
                    .collect();
                layout.pack(tensors.iter().map(TensorView::bytes)).unwrap()
            })
            .collect();
        Self {
            params,
            layout,
            affine,
            records,
        }
    }

    /// Experts of made-up weights.
    fn made(bits: u8, group: usize, scales: DType) -> Self {
        let params = params(scales, 128, 256, Some(3.0));
        let affine = AffineParams::new(bits, group).unwrap();
        let quantized = AffineLayout::Quantized {
            params: affine,
            scales,
        };
        let shapes = swiglu_shapes(&params);
        let layout = RecordLayout::new(shapes.map(|[r, c]| (r, c, quantized))).unwrap();
        let mut seed = 1_u32;
        let mut next = move || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            seed >> 8
        };
        let records = (0..4).map(|_| {
            let parts = layout.matrices().iter().flat_map(|m| &m.parts);
            let parts: Vec<Vec<u8>> = parts
                .map(|part| match part.desc.dtype {
                    DType::U32 => (0..part.desc.numel())
                        .flat_map(|_| (next() ^ (next() << 16)).to_le_bytes())
                        .collect(),
                    dtype => {
                        let values = (0..part.desc.numel()).map(|_| u16::try_from(next() % 999));
                        let values = values.map(|v| (f32::from(v.unwrap()) - 500.0) / 4000.0);
                        bytes(dtype, &values.collect::<Vec<_>>())
                    }
                })
                .collect();
            layout.pack(parts.iter().map(Vec::as_slice)).unwrap()
        });
        Self {
            records: records.collect(),
            params,
            layout: layout.clone(),
            affine,
        }
    }

    /// A store of all the experts, whose slots have `extra` bytes after a record.
    fn store(&self, backend: &Backend, extra: usize) -> Store {
        let mut reader = MemoryReader::new();
        let records = (0..).zip(self.records.iter().cloned());
        reader.add(0, &self.layout, records).unwrap();
        // Another layer's larger record sets the size of the slots.
        let larger = self.layout.size() + extra;
        let larger = RecordLayout::new([(1, larger, DenseLayout::Plain(DType::U8))]).unwrap();
        let record = vec![0xff; larger.size()];
        reader.add(1, &larger, [(0, record)]).unwrap();
        OnDemand::new(Arc::new(backend.clone()), 4, reader).unwrap()
    }
}

/// A route of one pick per row.
fn one_each(ids: &[u32]) -> Routing {
    Routing {
        rows: ids
            .iter()
            .map(|&id| RouteRow {
                ids: vec![u16::try_from(id).unwrap()],
                weights: vec![1.0],
            })
            .collect(),
        ..Routing::default()
    }
}

fn u32s(tensor: &TensorView<'_>) -> Vec<u32> {
    let words = tensor.bytes().as_chunks().0;
    words.iter().map(|&w| u32::from_le_bytes(w)).collect()
}

fn choices(arithmetic: WeightArithmetic) -> RecordArithmetic {
    RecordArithmetic::from([arithmetic; 3])
}

/// The outputs of every pick of `route`, in the order of its rows.
fn outputs_with(
    backend: &Backend,
    stack: &Stack,
    store: &Store,
    arithmetic: [WeightArithmetic; 3],
    x: &Buffer,
    route: &Routing,
) -> Vec<u8> {
    let experts = request(store, 0, &Picks::all(route), Priority::Demand).unwrap();
    let order = pick_order(&experts);
    let params = &stack.params;
    let got = run(backend, &params.rows(order.len()), 0xee, |batch, out| {
        MoeExperts::<Swiglu, Affine>::moe_experts(
            backend,
            batch,
            params,
            &stack.layout,
            &RecordArithmetic::from(arithmetic),
            x,
            experts,
            out,
        )
    });
    let width = params.hidden * params.dtype.size_bytes();
    let mut rows: Vec<_> = order.iter().zip(got.chunks(width)).collect();
    rows.sort_by_key(|(pick, _)| **pick);
    rows.into_iter().flat_map(|(_, row)| row.to_vec()).collect()
}

/// The same with one kind of weights for all matrices.
fn outputs(
    backend: &Backend,
    stack: &Stack,
    store: &Store,
    arithmetic: WeightArithmetic,
    x: &Buffer,
    route: &Routing,
) -> Vec<u8> {
    outputs_with(backend, stack, store, [arithmetic; 3], x, route)
}

#[test]
fn each_matrix_of_an_expert_has_its_own_arithmetic() {
    let backend = Backend::new().unwrap();
    let file = open();
    let stack = Stack::open(&file, 0);
    let store = stack.store(&backend, 0);
    let x = backend.upload(&file.get("experts.g64.x").unwrap()).unwrap();
    let ids = u32s(&file.get("experts.g64.sorted_ids").unwrap());
    let route = one_each(&ids);
    let mut answers =
        ARITHMETICS.map(|kinds| outputs_with(&backend, &stack, &store, kinds, &x, &route));
    answers.sort();
    assert!(answers.windows(2).all(|pair| pair[0] != pair[1]));
}

#[test]
fn experts_equal_mlxs_gathers() {
    let backend = Backend::new().unwrap();
    let file = open();
    for (case, (name, ..)) in CASES.into_iter().enumerate() {
        let stack = Stack::open(&file, case);
        for extra in [0, 4096] {
            let store = stack.store(&backend, extra);
            let get = |part: &str| file.get(&format!("experts.{name}.{part}")).unwrap();
            for (kind, arithmetic) in [("any", Stored), ("sorted", Rounded)] {
                let ids = u32s(&get(&format!("{kind}_ids")));
                let x = get("x").slice(0..ids.len()).unwrap();
                let x = backend.upload(&x).unwrap();
                let route = one_each(&ids);
                let got = outputs(&backend, &stack, &store, arithmetic, &x, &route);
                same(
                    &format!("{name}, {kind}, {extra} spare bytes"),
                    &got,
                    get(kind).bytes(),
                    DType::BF16,
                );
            }
        }
        // The kinds of weights give different answers here.
        let x = file.get(&format!("experts.{name}.x")).unwrap();
        let x = backend.upload(&x).unwrap();
        let ids = u32s(&file.get(&format!("experts.{name}.sorted_ids")).unwrap());
        let store = stack.store(&backend, 0);
        let [a, b] = [Stored, Rounded]
            .map(|kind| outputs(&backend, &stack, &store, kind, &x, &one_each(&ids)));
        assert_ne!(a, b, "{name}");
    }
}

/// A pick's bytes don't depend on the rows, picks and experts around it, with either kind of weight.
#[test]
fn picks_are_independent() {
    let backend = Backend::new().unwrap();
    let file = open();
    for (case, (name, ..)) in CASES.into_iter().enumerate() {
        let stack = Stack::open(&file, case);
        let store = stack.store(&backend, 0);
        let rows = file.get(&format!("experts.{name}.x")).unwrap();
        let ids = u32s(&file.get(&format!("experts.{name}.sorted_ids")).unwrap());
        let x = backend.upload(&rows).unwrap();
        for arithmetic in [Stored, Rounded, Fused] {
            let all = outputs(&backend, &stack, &store, arithmetic, &x, &one_each(&ids));
            let width = stack.params.hidden * 2;
            for range in [0..1, 1..2, 15..16, 16..17, 5..25, 30..49, 48..49] {
                let x = backend.upload(&rows.slice(range.clone()).unwrap()).unwrap();
                let route = one_each(&ids[range.clone()]);
                let got = outputs(&backend, &stack, &store, arithmetic, &x, &route);
                let want = &all[range.start * width..range.end * width];
                same(
                    &format!("{name}, {arithmetic:?}, {range:?}"),
                    &got,
                    want,
                    DType::BF16,
                );
            }
        }
    }
}

/// The same for layouts that the fixtures don't have.
#[test]
fn picks_are_independent_in_every_layout() {
    let backend = Backend::new().unwrap();
    for (bits, group, dtype, arithmetic) in [
        (1, 64, DType::BF16, Stored),
        (1, 64, DType::BF16, Rounded),
        (2, 128, DType::BF16, Stored),
        (2, 128, DType::BF16, Rounded),
        (8, 32, DType::BF16, Rounded),
        (4, 64, DType::F32, Stored),
        (1, 32, DType::F32, Stored),
    ] {
        let stack = Stack::made(bits, group, dtype);
        let store = stack.store(&backend, 0);
        let (rows, hidden) = (40, stack.params.hidden);
        let x: Vec<f32> = (0..rows * hidden)
            .map(|i| f32::from(u8::try_from(i * 37 % 211).unwrap()) / 71.0 - 1.4)
            .collect();
        let x = bytes(dtype, &x);
        let x = view(dtype, rows, &x);
        let outputs = |range: Range<usize>| {
            let ids: Vec<_> = range.clone().map(|row| u32::from(row >= 20) * 3).collect();
            let x = backend.upload(&x.slice(range).unwrap()).unwrap();
            outputs(&backend, &stack, &store, arithmetic, &x, &one_each(&ids))
        };
        let all = outputs(0..rows);
        let width = hidden * dtype.size_bytes();
        for range in [0..1, 19..20, 20..21, 7..33, 39..40] {
            let want = &all[range.start * width..range.end * width];
            let name = format!("{bits}, {group}, {dtype:?}, {arithmetic:?}, {range:?}");
            same(&name, &outputs(range), want, dtype);
        }
    }
}

/// A layout for each of two layers.
struct Layers([RecordLayout<AffineLayout>; 2]);

impl Records<AffineLayout> for Layers {
    fn of(&self, key: ExpertKey) -> Result<&RecordLayout<AffineLayout>, Error> {
        Ok(&self.0[usize::from(key.layer)])
    }

    fn layouts(&self) -> &[RecordLayout<AffineLayout>] {
        &self.0
    }
}

/// Experts of unlike layouts, between each other, against those of one layout.
#[test]
fn experts_of_unlike_layouts_are_independent() {
    let backend = Backend::new().unwrap();
    let stacks = [(4, 64), (8, 32)].map(|(bits, group)| Stack::made(bits, group, DType::BF16));
    let records = Layers([stacks[0].layout.clone(), stacks[1].layout.clone()]);
    let mut reader = MemoryReader::new();
    for (layer, stack) in (0..).zip(&stacks) {
        let records = (0..).zip(stack.records.iter().cloned());
        reader.add(layer, &stack.layout, records).unwrap();
    }
    let store = OnDemand::new(Arc::new(backend.clone()), 4, reader).unwrap();
    let params = &stacks[0].params;
    let (rows, hidden) = (13, params.hidden);
    let x: Vec<f32> = (0..rows * hidden)
        .map(|i| f32::from(u8::try_from(i * 53 % 197).unwrap()) / 63.0 - 1.4)
        .collect();
    let x = bytes(DType::BF16, &x);
    let x = backend.upload(&view(DType::BF16, rows, &x)).unwrap();
    let ids: Vec<u32> = (0..4).cycle().take(rows).collect();
    for arithmetic in [Stored, Rounded, Fused] {
        let alone = stacks.each_ref().map(|stack| {
            let store = stack.store(&backend, 0);
            outputs(&backend, stack, &store, arithmetic, &x, &one_each(&ids))
        });
        // Every other expert is of the other layer.
        let mut experts: Vec<_> = (0..2)
            .flat_map(|layer| {
                let picks = Picks::select(&one_each(&ids), |id| id % 2 == layer);
                request(&store, layer, &picks, Priority::Demand).unwrap()
            })
            .collect();
        experts.sort_by_key(|expert| expert.lease.key().expert);
        let order = pick_order(&experts);
        let got = run(&backend, &params.rows(rows), 0xee, |batch, out| {
            MoeExperts::<Swiglu, Affine>::moe_experts(
                &backend,
                batch,
                params,
                &records,
                &choices(arithmetic),
                &x,
                experts,
                out,
            )
        });
        let width = hidden * 2;
        for (pick, got) in order.iter().zip(got.chunks(width)) {
            let id = usize::try_from(ids[pick.row]).unwrap();
            let want = &alone[id % 2][pick.row * width..][..width];
            same(&format!("{arithmetic:?}, {pick:?}"), got, want, DType::BF16);
        }
    }
}

/// Launches that run together, then a copy of what they wrote, then launches that read it, in one batch and in several.
#[test]
fn experts_see_what_a_copy_before_them_wrote() {
    let backend = Backend::new().unwrap();
    let stack = Stack::made(4, 64, DType::BF16);
    let store = stack.store(&backend, 0);
    let (rows, hidden) = (9, stack.params.hidden);
    let x: Vec<f32> = (0..rows * hidden)
        .map(|i| f32::from(u8::try_from(i * 29 % 191).unwrap()) / 61.0 - 1.5)
        .collect();
    let x = bytes(DType::BF16, &x);
    let x = backend.upload(&view(DType::BF16, rows, &x)).unwrap();
    let route = one_each(&[0, 1, 2, 3, 0, 1, 2, 3, 0]);
    for arithmetic in [Stored, Rounded, Fused] {
        let experts = |batch: &mut Batch, x: &Buffer, out: &mut Buffer| {
            let experts = request(&store, 0, &Picks::all(&route), Priority::Demand).unwrap();
            MoeExperts::<Swiglu, Affine>::moe_experts(
                &backend,
                batch,
                &stack.params,
                &stack.layout,
                &choices(arithmetic),
                x,
                experts,
                out,
            )
            .unwrap();
        };
        let run_all = |parts: usize| {
            let new = || backend.alloc(&stack.params.rows(rows)).unwrap();
            let (mut first, mut copied, mut second) = (new(), new(), new());
            let queue = backend.new_queue().unwrap();
            let mut batch = queue.batch();
            let next = |batch: &mut Batch| {
                if parts > 1 {
                    let done = mem::replace(batch, queue.batch());
                    queue.commit(done).wait_host().unwrap();
                }
            };
            experts(&mut batch, &x, &mut first);
            next(&mut batch);
            batch.copy(&first, &mut copied).unwrap();
            next(&mut batch);
            experts(&mut batch, &copied, &mut second);
            queue.commit(batch).wait_host().unwrap();
            [first, copied, second].map(|buffer| buffer.to_bytes())
        };
        let [together, apart] = [1, 3].map(run_all);
        assert_eq!(together[0], together[1]);
        assert_ne!(together[1], together[2]);
        assert_eq!(together, apart, "{arithmetic:?}");
    }
}

/// More picks than a launch takes with it.
#[test]
fn picks_beyond_what_goes_with_a_launch_are_independent() {
    let backend = Backend::new().unwrap();
    let stack = Stack::made(4, 64, DType::BF16);
    let store = stack.store(&backend, 0);
    let (rows, hidden) = (300, stack.params.hidden);
    let x: Vec<f32> = (0..rows * hidden)
        .map(|i| f32::from(u8::try_from(i * 37 % 211).unwrap()) / 71.0 - 1.4)
        .collect();
    let x = bytes(DType::BF16, &x);
    let x = view(DType::BF16, rows, &x);
    let outputs = |range: Range<usize>| {
        let ids: Vec<_> = range.clone().map(|row| [3, 0, 1][row % 3]).collect();
        let x = backend.upload(&x.slice(range).unwrap()).unwrap();
        outputs(&backend, &stack, &store, Stored, &x, &one_each(&ids))
    };
    let all = outputs(0..rows);
    let width = hidden * 2;
    for range in [0..1, 0..128, 0..129, 127..260, 299..300] {
        let want = &all[range.start * width..range.end * width];
        same(&format!("{range:?}"), &outputs(range), want, DType::BF16);
    }
}

/// The same for unquantized experts, with as many inputs as make a kernel take its terms in blocks, and more picks of one
/// expert than make a tile.
#[test]
fn unquantized_picks_are_independent() {
    let backend = Backend::new().unwrap();
    for (dtype, hidden, inner) in [
        (DType::F32, 300, 10),
        (DType::BF16, 130, 40),
        (DType::BF16, 64, 64),
        (DType::F32, 24, 100),
    ] {
        let params = params(dtype, hidden, inner, Some(3.0));
        let layout = DenseLayout::Plain(dtype);
        let shapes = swiglu_shapes(&params);
        let layout = RecordLayout::new(shapes.map(|[r, c]| (r, c, layout))).unwrap();
        let values = |count: usize, step: usize, seed: usize, scale: f32| {
            let values = (0..count).map(|i| u8::try_from((i * step + seed) % 211).unwrap());
            let values: Vec<f32> = values.map(|v| (f32::from(v) - 100.0) / scale).collect();
            bytes(dtype, &values)
        };
        let records = [0, 30].map(|expert| {
            let parts = [0, 7, 14].map(|part| values(hidden * inner, 31, expert + part, 157.0));
            layout.pack(parts.iter().map(Vec::as_slice)).unwrap()
        });
        let mut reader = MemoryReader::new();
        reader.add(0, &layout, (0..).zip(records)).unwrap();
        let store = OnDemand::new(Arc::new(backend.clone()), 2, reader).unwrap();
        let rows = 70;
        let x = values(rows * hidden, 37, 5, 71.0);
        let x = view(dtype, rows, &x);
        let outputs = |range: Range<usize>| {
            let ids: Vec<_> = range.clone().map(|row| u32::from(row >= 60)).collect();
            let route = one_each(&ids);
            let experts = request(&store, 0, &Picks::all(&route), Priority::Demand).unwrap();
            let x = backend.upload(&x.slice(range.clone()).unwrap()).unwrap();
            run(&backend, &params.rows(range.len()), 0xee, |batch, out| {
                MoeBlock::<Swiglu, Dense>::moe_block(
                    &backend,
                    batch,
                    &params,
                    &layout,
                    &RecordArithmetic::default(),
                    &x,
                    &route,
                    experts,
                    out,
                )
            })
        };
        let all = outputs(0..rows);
        let width = hidden * dtype.size_bytes();
        for range in [0..1, 59..60, 60..61, 58..63, 3..70] {
            let want = &all[range.start * width..range.end * width];
            let name = format!("{params:?}, {range:?}");
            same(&name, &outputs(range), want, dtype);
        }
    }
}

/// More picks of one expert than make a tile, and other experts between them, change none.
#[test]
fn many_picks_of_an_expert_are_independent() {
    let backend = Backend::new().unwrap();
    let file = open();
    for (case, (name, ..)) in CASES.into_iter().enumerate() {
        let stack = Stack::open(&file, case);
        let store = stack.store(&backend, 0);
        let rows = file.get(&format!("experts.{name}.x")).unwrap();
        let count = rows.desc().shape[0];
        let x = backend.upload(&rows).unwrap();
        for arithmetic in [Stored, Rounded, Fused] {
            let outputs = |ids: &[u32]| {
                let route = one_each(ids);
                outputs(&backend, &stack, &store, arithmetic, &x, &route)
            };
            let one = outputs(&vec![3; count]);
            let mixed: Vec<u32> = (0..4).cycle().take(count).collect();
            let mixed = outputs(&mixed);
            let width = stack.params.hidden * 2;
            let both = one.chunks(width).zip(mixed.chunks(width));
            for (row, (one, mixed)) in both.enumerate().filter(|(row, _)| row % 4 == 3) {
                let name = format!("{name}, {arithmetic:?}, {row}");
                same(&name, mixed, one, DType::BF16);
            }
        }
    }
}

#[test]
fn experts_agree_with_the_cpus_arithmetic() {
    let backend = Backend::new().unwrap();
    let file = open();
    let quantized = CASES
        .into_iter()
        .enumerate()
        .filter(|(_, case)| case.0 != "uneven");
    for (case, (name, hidden, inner, ..)) in quantized {
        let stack = Stack::open(&file, case);
        let store = stack.store(&backend, 0);
        let x = file.get(&format!("experts.{name}.x")).unwrap();
        let ids = u32s(&file.get(&format!("experts.{name}.sorted_ids")).unwrap());
        let got = outputs(
            &backend,
            &stack,
            &store,
            Stored,
            &backend.upload(&x).unwrap(),
            &one_each(&ids),
        );
        let got = floats(DType::BF16, &got);
        let values = x.to_f32s().unwrap();
        let round = |v: f32| bf16::from_f32(v).to_f32();
        for (row, &id) in ids.iter().enumerate().step_by(7) {
            let record = &stack.records[id as usize];
            let product = |matrix: usize, x: &[f32]| -> Vec<f32> {
                let m = &stack.layout.matrices()[matrix];
                let part = |p: usize| {
                    let part = &m.parts[p];
                    TensorView::new(part.desc.clone(), &record[part.range.clone()]).unwrap()
                };
                AffineWeight::new(&part(0), &part(1), &part(2), stack.affine)
                    .unwrap()
                    .matvec(x)
                    .unwrap()
                    .into_iter()
                    .map(round)
                    .collect()
            };
            let x = &values[row * hidden..][..hidden];
            let act: Vec<f32> = product(0, x)
                .into_iter()
                .zip(product(1, x))
                .map(|(gate, up)| {
                    let gate = gate.min(3.0);
                    let silu = gate / (1.0 + (-gate).exp());
                    round(round(silu) * up.clamp(-3.0, 3.0))
                })
                .collect();
            assert_eq!(act.len(), inner);
            let want = product(2, &act);
            let largest = want.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
            for (g, w) in got[row * hidden..].iter().zip(&want) {
                assert!(
                    (g - w).abs() <= largest / 32.0,
                    "{name}: {g} instead of {w}"
                );
            }
        }
    }
}

/// Unquantized experts, in `f32`.
#[test]
fn unquantized_experts_run_from_their_records() {
    let backend = Backend::new().unwrap();
    let params = params(DType::F32, 3, 2, None);
    let layout = DenseLayout::Plain(DType::F32);
    let layout = RecordLayout::new(swiglu_shapes(&params).map(|[r, c]| (r, c, layout))).unwrap();
    let weights =
        |seed: f32| -> Vec<f32> { (0..18_u8).map(|i| (f32::from(i) * seed).sin()).collect() };
    let record = |values: &[f32]| {
        let bytes = bytes(DType::F32, values);
        layout.pack(bytes.chunks(24)).unwrap()
    };
    let experts = [weights(1.3), weights(2.1)];
    let mut reader = MemoryReader::new();
    let records = (0..).zip(experts.iter().map(|w| record(w)));
    reader.add(0, &layout, records).unwrap();
    let store = OnDemand::new(Arc::new(backend.clone()), 2, reader).unwrap();
    let x = [0.5, -1.0, 2.0, 1.5, 0.25, -0.75];
    let buffer = backend
        .upload(&view(DType::F32, 2, &bytes(DType::F32, &x)))
        .unwrap();
    let route = Routing {
        rows: vec![
            RouteRow {
                ids: vec![1, 0],
                weights: vec![0.25, 0.5],
            },
            RouteRow {
                ids: vec![1],
                weights: vec![2.0],
            },
        ],
        ..Routing::default()
    };
    let experts_ = request(&store, 0, &Picks::all(&route), Priority::Demand).unwrap();
    let got = run(&backend, &params.rows(2), 0xee, |batch, out| {
        MoeBlock::<Swiglu, Dense>::moe_block(
            &backend,
            batch,
            &params,
            &layout,
            &RecordArithmetic::default(),
            &buffer,
            &route,
            experts_,
            out,
        )
    });
    let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f32>();
    let expert = |id: usize, x: &[f32]| -> Vec<f32> {
        let w = &experts[id];
        let act: Vec<f32> = (0..2)
            .map(|i| {
                let gate = dot(&w[i * 3..][..3], x);
                gate / (1.0 + (-gate).exp()) * dot(&w[6 + i * 3..][..3], x)
            })
            .collect();
        (0..3).map(|i| dot(&w[12 + i * 2..][..2], &act)).collect()
    };
    let (a, b) = (expert(0, &x[..3]), expert(1, &x[..3]));
    let first = a.iter().zip(&b).map(|(a, b)| 0.5 * a + 0.25 * b);
    let second = expert(1, &x[3..]).into_iter().map(|v| 2.0 * v);
    for (got, want) in floats(DType::F32, &got).iter().zip(first.chain(second)) {
        assert!((got - want).abs() < 1e-5, "{got} instead of {want}");
    }
}

/// A block's whole route: rows with several picks, experts that serve several rows, and a row without picks.
fn mixed_route() -> Routing {
    let row = |ids: &[u16], weights: &[f32]| RouteRow {
        ids: ids.to_vec(),
        weights: weights.to_vec(),
    };
    Routing {
        rows: vec![
            row(&[3, 0, 2], &[0.4, 0.3, 0.3]),
            row(&[], &[]),
            row(&[0], &[1.0]),
            row(&[1, 3], &[0.6, 0.45]),
        ],
        order: CombineOrder::ExpertId,
    }
}

/// One rank's outputs: its experts' picks and their rows.
fn part(
    backend: &Backend,
    stack: &Stack,
    store: &Store,
    arithmetic: WeightArithmetic,
    x: &Buffer,
    route: &Routing,
    keep: impl FnMut(u16) -> bool,
) -> (Vec<PickId>, Buffer) {
    let picks = Picks::select(route, keep);
    let experts = request(store, 0, &picks, Priority::Demand).unwrap();
    let order = pick_order(&experts);
    let queue = backend.new_queue().unwrap();
    let mut out = backend.alloc(&stack.params.rows(order.len())).unwrap();
    let mut batch = queue.batch();
    MoeExperts::<Swiglu, Affine>::moe_experts(
        backend,
        &mut batch,
        &stack.params,
        &stack.layout,
        &choices(arithmetic),
        x,
        experts,
        &mut out,
    )
    .unwrap();
    queue.commit(batch).wait_host().unwrap();
    (order, out)
}

/// A block on either backend.
fn block_on<B>(
    backend: &B,
    stack: &Stack,
    arithmetic: &RecordArithmetic,
    x: &TensorView<'_>,
    route: &Routing,
    read: impl Fn(&B::Buffer) -> Vec<u8>,
) -> Vec<u8>
where
    B: MoeBlock<Swiglu, Affine> + Clone,
{
    let mut reader = MemoryReader::new();
    let records = (0..).zip(stack.records.iter().cloned());
    reader.add(0, &stack.layout, records).unwrap();
    let store = OnDemand::new(Arc::new(backend.clone()), 4, reader).unwrap();
    let experts = request(&store, 0, &Picks::all(route), Priority::Demand).unwrap();
    let queue = backend.new_queue().unwrap();
    let x = backend.upload(x).unwrap();
    let out = stack.params.rows(route.rows.len());
    let mut out = backend.alloc(&out).unwrap();
    let mut batch = queue.batch();
    MoeBlock::<Swiglu, Affine>::moe_block(
        backend,
        &mut batch,
        &stack.params,
        &stack.layout,
        arithmetic,
        &x,
        route,
        experts,
        &mut out,
    )
    .unwrap();
    queue.commit(batch).wait_host().unwrap();
    read(&out)
}

#[test]
fn blocks_agree_with_the_cpus_and_with_themselves() {
    let backend = Backend::new().unwrap();
    let file = open();
    let route = mixed_route();
    for (case, (name, ..)) in CASES.into_iter().enumerate() {
        let stack = Stack::open(&file, case);
        let x = file.get(&format!("experts.{name}.x")).unwrap();
        let x = x.slice(0..4).unwrap();
        for arithmetic in [Stored, Rounded, Fused] {
            let metal = || {
                block_on(
                    &backend,
                    &stack,
                    &choices(arithmetic),
                    &x,
                    &route,
                    Buffer::to_bytes,
                )
            };
            let got = metal();
            assert_eq!(got, metal(), "{name}, {arithmetic:?}");
            let read = rheon_backend_cpu::Buffer::to_bytes;
            let want = block_on(&Cpu::new(), &stack, &choices(arithmetic), &x, &route, read);
            let [got, want] = [got, want].map(|bytes| floats(DType::BF16, &bytes));
            let width = stack.params.hidden;
            for (got, want) in got.chunks(width).zip(want.chunks(width)) {
                let largest = want.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
                for (g, w) in got.iter().zip(want) {
                    let close = (g - w).abs() <= largest / 32.0;
                    assert!(close, "{name}, {arithmetic:?}: {g} instead of {w}");
                }
            }
        }
    }
}

/// Experts that weigh their activations by their picks' weights, and a block that then adds their outputs as they are, near the
/// CPU's: weighing them again would miss, as the route's weights aren't one.
#[test]
fn blocks_that_weigh_their_activations_agree_with_the_cpus() {
    let backend = Backend::new().unwrap();
    let file = open();
    let route = mixed_route();
    let arithmetic = SwigluArithmetic {
        rounding: SwigluRounding::Once,
        weight: PickWeight::Activation,
    };
    for (case, (name, ..)) in CASES.into_iter().enumerate() {
        let mut stack = Stack::open(&file, case);
        stack.params.arithmetic = arithmetic;
        let x = file.get(&format!("experts.{name}.x")).unwrap();
        let x = x.slice(0..4).unwrap();
        let choices = choices(Stored);
        let got = block_on(&backend, &stack, &choices, &x, &route, Buffer::to_bytes);
        let read = rheon_backend_cpu::Buffer::to_bytes;
        let want = block_on(&Cpu::new(), &stack, &choices, &x, &route, read);
        let [got, want] = [got, want].map(|bytes| floats(DType::BF16, &bytes));
        let width = stack.params.hidden;
        for (got, want) in got.chunks(width).zip(want.chunks(width)) {
            let largest = want.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
            for (g, w) in got.iter().zip(want) {
                let close = (g - w).abs() <= largest / 32.0;
                assert!(close, "{name}: {g} instead of {w}");
            }
        }
    }
}

#[test]
fn blocks_are_the_same_split_or_whole_and_for_a_row_alone() {
    let backend = Backend::new().unwrap();
    let file = open();
    let stack = Stack::open(&file, 0);
    let store = stack.store(&backend, 64);
    let width = stack.params.hidden * 2;
    let rows = file.get("experts.g64.x").unwrap().slice(0..4).unwrap();
    let x = backend.upload(&rows).unwrap();
    let route = mixed_route();
    for arithmetic in [Stored, Rounded, Fused] {
        let block = |x: &Buffer, route: &Routing, fill| {
            let experts = request(&store, 0, &Picks::all(route), Priority::Demand).unwrap();
            let out = stack.params.rows(route.rows.len());
            run(&backend, &out, fill, |batch, out| {
                MoeBlock::<Swiglu, Affine>::moe_block(
                    &backend,
                    batch,
                    &stack.params,
                    &stack.layout,
                    &choices(arithmetic),
                    x,
                    route,
                    experts,
                    out,
                )
            })
        };
        let whole = block(&x, &route, 0xee);
        // A row without picks is zero.
        assert!(whole[width..2 * width].iter().all(|&b| b == 0));
        assert!(whole[..width].iter().any(|&b| b != 0));

        // Split over ranks, whose parts come in any order, one of them empty.
        let combine = |parts: &[PickRows<'_, Backend>]| {
            run(&backend, &stack.params.rows(4), 0xee, |batch, out| {
                backend.moe_combine(
                    batch,
                    &stack.params.activations(),
                    &route,
                    parts,
                    Sum::Weighted,
                    out,
                )
            })
        };
        let split = [0_u16, 1, 2].map(|rank| {
            part(
                &backend,
                &stack,
                &store,
                arithmetic,
                &x,
                &route,
                move |id| id % 2 == rank,
            )
        });
        for order in [[0, 1, 2], [2, 1, 0], [1, 2, 0]] {
            let parts = order.map(|at: usize| {
                let (picks, rows) = &split[at];
                PickRows { picks, rows }
            });
            assert_eq!(combine(&parts), whole);
        }

        for row in 0..4 {
            let x = backend.upload(&rows.slice(row..row + 1).unwrap()).unwrap();
            let alone = Routing {
                rows: vec![route.rows[row].clone()],
                order: route.order,
            };
            let got = block(&x, &alone, 0xee);
            assert_eq!(got, whole[row * width..][..width], "row {row}");
        }

        // No row has a pick.
        let nothing = Routing {
            rows: vec![RouteRow::default(); 4],
            ..Routing::default()
        };
        assert!(block(&x, &nothing, 0xee).iter().all(|&b| b == 0));
    }
}

#[test]
fn combinations_equal_the_references() {
    let backend = Backend::new().unwrap();
    let file = open();
    for (name, dtype) in [("bf16", DType::BF16), ("f32", DType::F32)] {
        let get = |part: &str| file.get(&format!("combine.{name}.{part}")).unwrap();
        let (ids, weights, y) = (u32s(&get("ids")), get("weights"), get("y"));
        let weights = weights.to_f32s().unwrap();
        let [rows, top, hidden] = y.desc().shape[..] else {
            panic!("not picks")
        };
        let route = |order| Routing {
            rows: ids
                .chunks(top)
                .zip(weights.chunks(top))
                .map(|(ids, weights)| RouteRow {
                    ids: ids.iter().map(|&id| u16::try_from(id).unwrap()).collect(),
                    weights: weights.to_vec(),
                })
                .collect(),
            order,
        };
        let picks: Vec<_> = (0..rows)
            .flat_map(|row| (0..top).map(move |position| pick(row, position)))
            .collect();
        let outputs = backend.upload(&y).unwrap();
        let params = params(dtype, hidden, 1, None);
        let combine = |order| {
            let parts = [PickRows {
                picks: &picks,
                rows: &outputs,
            }];
            run(&backend, &params.rows(rows), 0xee, |batch, out| {
                backend.moe_combine(
                    batch,
                    &params.activations(),
                    &route(order),
                    &parts,
                    Sum::Weighted,
                    out,
                )
            })
        };
        let got = combine(CombineOrder::ExpertId);
        same(name, &got, get("sum").bytes(), dtype);
        // In parts too.
        let parts = [5..picks.len(), 0..5].map(|range: Range<usize>| {
            let rows = y.bytes().chunks(hidden * dtype.size_bytes());
            let bytes = rows
                .skip(range.start)
                .take(range.len())
                .collect::<Vec<_>>()
                .concat();
            let rows = backend.upload(&view(dtype, range.len(), &bytes)).unwrap();
            (&picks[range], rows)
        });
        let parts = parts
            .each_ref()
            .map(|(picks, rows)| PickRows { picks, rows });
        let split = run(&backend, &params.rows(rows), 0xee, |batch, out| {
            let route = route(CombineOrder::ExpertId);
            backend.moe_combine(
                batch,
                &params.activations(),
                &route,
                &parts,
                Sum::Weighted,
                out,
            )
        });
        same(name, &split, &got, dtype);
        let case = Combined {
            backend: &backend,
            name,
            dtype,
            params: &params,
            route: &route(CombineOrder::ExpertId),
            picks: &picks,
            y: y.bytes(),
            rows,
            sum: Sum::Weighted,
        };
        placed_combinations(&case, parts[0].rows, &got);
        assert_ne!(combine(CombineOrder::Pick), got, "{name}");
    }
}

/// Outputs added as they are, in `f32` from `+0` in the route's order, then a shared row if there is one, rounded once: the CPU's
/// bytes, whole, in parts, and placed.
#[test]
fn added_combinations_are_the_cpus() {
    let (backend, cpu) = (Backend::new().unwrap(), Cpu::new());
    let file = open();
    for (name, dtype) in [("bf16", DType::BF16), ("f32", DType::F32)] {
        let get = |part: &str| file.get(&format!("combine.{name}.{part}")).unwrap();
        let (ids, weights, y) = (u32s(&get("ids")), get("weights"), get("y"));
        let weights = weights.to_f32s().unwrap();
        let [rows, top, hidden] = y.desc().shape[..] else {
            panic!("not picks")
        };
        let route = Routing {
            rows: (ids.chunks(top).zip(weights.chunks(top)))
                .map(|(ids, weights)| RouteRow {
                    ids: ids.iter().map(|&id| u16::try_from(id).unwrap()).collect(),
                    weights: weights.to_vec(),
                })
                .collect(),
            order: CombineOrder::ExpertId,
        };
        let picks: Vec<_> = (0..rows)
            .flat_map(|row| (0..top).map(move |position| pick(row, position)))
            .collect();
        let params = params(dtype, hidden, 1, None);
        let shared: Vec<f32> = (0..rows * hidden)
            .map(|i| f32::from(u8::try_from((i * 37) % 23).unwrap()) / 7.0 - 1.5)
            .collect();
        let shared_bytes = bytes(dtype, &shared);
        let shared = view(dtype, rows, &shared_bytes);
        for with_shared in [false, true] {
            let name = format!("{name}, shared {with_shared}");
            let want = {
                let outputs = cpu.upload(&y).unwrap();
                let shared = cpu.upload(&shared).unwrap();
                let mut out = cpu.alloc(&params.rows(rows)).unwrap();
                let parts = [PickRows {
                    picks: &picks,
                    rows: &outputs,
                }];
                let sum = Sum::Added {
                    shared: with_shared.then_some(&shared),
                };
                let queue = cpu.new_queue().unwrap();
                let mut batch = queue.batch();
                cpu.moe_combine(
                    &mut batch,
                    &params.activations(),
                    &route,
                    &parts,
                    sum,
                    &mut out,
                )
                .unwrap();
                queue.commit(batch).wait_host().unwrap();
                out.to_bytes()
            };
            let (outputs, shared) = (
                backend.upload(&y).unwrap(),
                backend.upload(&shared).unwrap(),
            );
            let case = Combined {
                backend: &backend,
                name: &name,
                dtype,
                params: &params,
                route: &route,
                picks: &picks,
                y: y.bytes(),
                rows,
                sum: Sum::Added {
                    shared: with_shared.then_some(&shared),
                },
            };
            let whole = [PickRows {
                picks: &picks,
                rows: &outputs,
            }];
            let got = case.run(&whole, None);
            same(&name, &got, &want, dtype);
            let rest = rows_from(&backend, dtype, &y, hidden, 5..picks.len());
            let first = rows_from(&backend, dtype, &y, hidden, 0..5);
            let parts = [
                PickRows {
                    picks: &picks[5..],
                    rows: &rest,
                },
                PickRows {
                    picks: &picks[..5],
                    rows: &first,
                },
            ];
            same(&name, &case.run(&parts, None), &want, dtype);
            placed_combinations(&case, &rest, &want);
        }
    }
}

/// Rows `range` of the outputs `y`, in a buffer of their own.
fn rows_from(
    backend: &Backend,
    dtype: DType,
    y: &TensorView<'_>,
    hidden: usize,
    range: Range<usize>,
) -> Buffer {
    let rows = y.bytes().chunks(hidden * dtype.size_bytes());
    let bytes = rows
        .skip(range.start)
        .take(range.len())
        .collect::<Vec<_>>()
        .concat();
    backend.upload(&view(dtype, range.len(), &bytes)).unwrap()
}

/// The least subnormal added to the least normal is a normal sum a step above it; a GPU that flushes the subnormal gives the least
/// normal.
#[test]
fn an_added_combination_of_a_subnormal_is_the_cpus_or_flushed() {
    let backend = Backend::new().unwrap();
    let params = params(DType::F32, 1, 1, None);
    let route = Routing {
        rows: vec![RouteRow {
            ids: vec![0, 1],
            weights: vec![0.5, 0.5],
        }],
        order: CombineOrder::ExpertId,
    };
    let values = [f32::from_bits(1), f32::MIN_POSITIVE];
    let rows = backend
        .upload(&view(DType::F32, 2, &bytes(DType::F32, &values)))
        .unwrap();
    let picks = [pick(0, 0), pick(0, 1)];
    let parts = [PickRows {
        picks: &picks,
        rows: &rows,
    }];
    let got = run(&backend, &params.rows(1), 0xee, |batch, out| {
        let sum = Sum::Added { shared: None };
        backend.moe_combine(batch, &params.activations(), &route, &parts, sum, out)
    });
    let got = floats(DType::F32, &got)[0];
    let cpu = f32::from_bits(f32::MIN_POSITIVE.to_bits() + 1);
    let bits = got.to_bits();
    assert!(
        bits == cpu.to_bits() || bits == f32::MIN_POSITIVE.to_bits(),
        "{got:e}"
    );
}

/// More picks than fit an inline argument.
#[test]
fn combinations_take_any_number_of_picks() {
    let backend = Backend::new().unwrap();
    let params = params(DType::F32, 1, 1, None);
    let count = 3000_u16;
    let picks: Vec<_> = (0..usize::from(count))
        .map(|position| pick(0, position))
        .collect();
    let values: Vec<f32> = (0..count).map(|i| f32::from(i % 7)).collect();
    let rows = backend
        .upload(&view(DType::F32, picks.len(), &bytes(DType::F32, &values)))
        .unwrap();
    let route = Routing {
        rows: vec![RouteRow {
            ids: (0..count).rev().collect(),
            weights: vec![0.5; picks.len()],
        }],
        ..Routing::default()
    };
    let parts = [PickRows {
        picks: &picks,
        rows: &rows,
    }];
    let got = run(&backend, &params.rows(1), 0xee, |batch, out| {
        backend.moe_combine(
            batch,
            &params.activations(),
            &route,
            &parts,
            Sum::Weighted,
            out,
        )
    });
    let want: f32 = values.iter().map(|v| v * 0.5).sum();
    assert_eq!(floats(DType::F32, &got), [want]);
}

/// A router of a fixture, and its rows.
fn router(
    backend: &Backend,
    file: &File,
    case: &str,
    top: usize,
    normalize: bool,
    scale: f32,
) -> (RouterParams, RouterWeights<Backend>, Buffer, usize) {
    let get = |part: &str| file.get(&format!("route.{case}.{part}")).unwrap();
    let (matrix, x) = (get("matrix"), get("x"));
    let [experts, hidden] = matrix.desc().shape[..] else {
        panic!("not a matrix")
    };
    let params = RouterParams {
        dtype: x.desc().dtype,
        hidden,
        experts,
        top,
        normalize: if normalize {
            Normalize::Several
        } else {
            Normalize::Never
        },
        scale,
        order: CombineOrder::ExpertId,
    };
    let weights = RouterWeights {
        matrix: backend.upload(&matrix).unwrap(),
        bias: backend.upload(&get("bias")).unwrap(),
    };
    let rows = x.desc().shape[0];
    (params, weights, backend.upload(&x).unwrap(), rows)
}

fn routed(
    backend: &Backend,
    params: &RouterParams,
    weights: &RouterWeights<Backend>,
    x: &Buffer,
    rows: usize,
) -> Vec<u8> {
    run(backend, &params.route(rows), 0xee, |batch, out| {
        backend.route(batch, params, weights, x, out)
    })
}

#[test]
fn routes_equal_the_references_for_each_row() {
    let backend = Backend::new().unwrap();
    let file = open();
    for (case, top, normalize, scale) in [
        ("small", 4, true, 2.5),
        ("one", 1, true, 1.0),
        ("many", 8, true, 1.5),
        ("raw", 3, false, 0.7),
        ("wide", 8, true, 1.0),
        ("near", 4, true, 1.0),
    ] {
        let (params, weights, x, rows) = router(&backend, &file, case, top, normalize, scale);
        let got = routed(&backend, &params, &weights, &x, rows);
        let get = |part: &str| file.get(&format!("route.{case}.{part}")).unwrap();
        let (ids, want) = (u32s(&get("ids")), get("weights"));
        let words: Vec<u32> = got
            .as_chunks()
            .0
            .iter()
            .map(|&w| u32::from_le_bytes(w))
            .collect();
        let want = want.bytes().as_chunks().0;
        let want: Vec<u32> = want.iter().map(|&w| u32::from_le_bytes(w)).collect();
        for (row, got) in words.chunks(2 * top).enumerate() {
            let range = row * top..(row + 1) * top;
            assert_eq!(got[..top], ids[range.clone()], "{case}, ids of row {row}");
            let name = format!("{case}, weights of row {row}");
            if gpu::measured() {
                assert_eq!(got[top..], want[range], "{name}");
            } else {
                let floats =
                    |words: &[u32]| words.iter().map(|&w| f32::from_bits(w)).collect::<Vec<_>>();
                gpu::near(&name, &floats(&got[top..]), &floats(&want[range]), 1e-6);
            }
        }
        // As the family reads it.
        let route = backend.upload(&view(DType::U32, rows, &got)).unwrap();
        let route = backend.read_route(&params, &route).unwrap();
        assert_eq!(route.rows.len(), rows);
        assert_eq!(u32::from(route.rows[0].ids[0]), ids[0]);
        // One row at a time.
        let x = get("x");
        for row in 0..rows {
            let one = backend.upload(&x.slice(row..row + 1).unwrap()).unwrap();
            let alone = routed(&backend, &params, &weights, &one, 1);
            assert_eq!(alone, got[row * top * 8..][..top * 8], "{case}, row {row}");
        }
    }
}

/// The same picks as the CPU's, and weights within its tolerance: also where scores aren't numbers.
#[test]
fn routes_agree_with_the_cpus() {
    let (backend, cpu) = (Backend::new().unwrap(), Cpu::new());
    let file = open();
    for (case, top, normalize) in [("small", 4, true), ("many", 8, true), ("raw", 3, false)] {
        for odd in [
            &[][..],
            &[5],
            &[37],
            &[5, 37, 2],
            &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        ] {
            let (params, weights, x, rows) = router(&backend, &file, case, top, normalize, 1.5);
            let get = |part: &str| file.get(&format!("route.{case}.{part}")).unwrap();
            let mut bias = get("bias").to_f32s().unwrap();
            for &id in odd {
                if let Some(value) = bias.get_mut(id) {
                    *value = f32::NAN;
                }
            }
            if let [first, _, ..] = odd {
                // Infinities with the others.
                bias[first + 1] = f32::INFINITY;
                bias[first + 2] = f32::NEG_INFINITY;
                bias[first + 3] = -0.0;
            }
            let bias = bytes(DType::F32, &bias);
            let bias = view(DType::F32, 1, &bias);
            let weights = RouterWeights {
                bias: backend.upload(&bias).unwrap(),
                ..weights
            };
            let got = routed(&backend, &params, &weights, &x, rows);
            let got = params.decode(&got).unwrap();

            let queue = cpu.new_queue().unwrap();
            let mut batch = queue.batch();
            let weights = RouterWeights {
                matrix: cpu.upload(&get("matrix")).unwrap(),
                bias: cpu.upload(&bias).unwrap(),
            };
            let x = cpu.upload(&get("x")).unwrap();
            let mut out = cpu.alloc(&params.route(rows)).unwrap();
            cpu.route(&mut batch, &params, &weights, &x, &mut out)
                .unwrap();
            queue.commit(batch).wait_host().unwrap();
            let want = cpu.read_route(&params, &out).unwrap();
            for (got, want) in got.rows.iter().zip(&want.rows) {
                assert_eq!(got.ids, want.ids, "{case}, {odd:?}");
                for (g, w) in got.weights.iter().zip(&want.weights) {
                    assert!((g - w).abs() <= 1e-5, "{case}, {odd:?}: {g} instead of {w}");
                }
            }
        }
    }
}

/// NaN is last, also after minus infinity, and at the last pick.
#[test]
fn scores_that_are_not_numbers_are_last() {
    let backend = Backend::new().unwrap();
    let (nan, inf) = (f32::NAN, f32::INFINITY);
    for (bias, ids) in [
        (vec![nan, -inf, 0.0], vec![2, 1]),
        (vec![inf, nan], vec![0]),
        (vec![nan, nan, -inf, nan], vec![2, 0, 1, 3]),
        (vec![-0.0, 0.0, nan], vec![0, 1]),
    ] {
        let params = RouterParams {
            dtype: DType::F32,
            hidden: 1,
            experts: bias.len(),
            top: ids.len(),
            normalize: Normalize::Never,
            scale: 1.0,
            order: CombineOrder::ExpertId,
        };
        // Scores that are all zero.
        let f32s = |values: &[f32]| {
            view(DType::F32, 1, &bytes(DType::F32, values))
                .bytes()
                .to_vec()
        };
        let (matrix, bias) = (f32s(&vec![-200.0; bias.len()]), f32s(&bias));
        let x = f32s(&[1.0]);
        let weights = RouterWeights {
            matrix: backend.upload(&view(DType::F32, 1, &matrix)).unwrap(),
            bias: backend.upload(&view(DType::F32, 1, &bias)).unwrap(),
        };
        let buffer = backend.upload(&view(DType::F32, 1, &x)).unwrap();
        let got = routed(&backend, &params, &weights, &buffer, 1);
        assert_eq!(params.decode(&got).unwrap().rows[0].ids, ids);

        let cpu = Cpu::new();
        let queue = cpu.new_queue().unwrap();
        let mut batch = queue.batch();
        let weights = RouterWeights {
            matrix: cpu.upload(&view(DType::F32, 1, &matrix)).unwrap(),
            bias: cpu.upload(&view(DType::F32, 1, &bias)).unwrap(),
        };
        let buffer = cpu.upload(&view(DType::F32, 1, &x)).unwrap();
        let mut out = cpu.alloc(&params.route(1)).unwrap();
        cpu.route(&mut batch, &params, &weights, &buffer, &mut out)
            .unwrap();
        queue.commit(batch).wait_host().unwrap();
        assert_eq!(cpu.read_route(&params, &out).unwrap().rows[0].ids, ids);
    }
}

/// Scores that tie, in one SIMD lane and across them, at the first pick and the last.
#[test]
fn ties_go_to_the_lower_expert() {
    let backend = Backend::new().unwrap();
    let experts = 70;
    // All scores are equal, so the bias decides.
    let picked = |bias: &[f32]| {
        let params = RouterParams {
            dtype: DType::F32,
            hidden: 2,
            experts,
            top: 4,
            normalize: Normalize::Several,
            scale: 1.0,
            order: CombineOrder::ExpertId,
        };
        let f32s = |values: &[f32]| {
            let bytes = bytes(DType::F32, values);
            backend.upload(&view(DType::F32, 1, &bytes)).unwrap()
        };
        let weights = RouterWeights {
            matrix: f32s(&vec![0.0; experts * 2]),
            bias: f32s(bias),
        };
        let got = routed(&backend, &params, &weights, &f32s(&[1.0, -1.0]), 1);
        let got = params.decode(&got).unwrap();
        assert_eq!(got.rows[0].weights, [0.25; 4]);
        got.rows[0].ids.clone()
    };
    let best = |ids: &[usize]| {
        let mut bias = vec![0.0; experts];
        for (at, &id) in ids.iter().enumerate() {
            bias[id] = if at < 2 { 2.0 } else { 1.0 };
        }
        picked(&bias)
    };
    assert_eq!(best(&[]), [0, 1, 2, 3]);
    // The first two tie above the rest, 5 and 37 in one lane; then 69 and 6 tie; 0 is the first of those left.
    assert_eq!(best(&[37, 5]), [5, 37, 0, 1]);
    assert_eq!(best(&[68, 4, 36]), [4, 68, 36, 0]);
    assert_eq!(best(&[40, 9, 69, 6, 33]), [9, 40, 6, 33]);
    // One step apart isn't a tie, also at the last pick.
    let near = |id, other: usize| {
        let mut bias = vec![0.0; experts];
        bias[..3].fill(2.0);
        (bias[other], bias[id]) = (1.0, 1.0_f32.next_up());
        picked(&bias)[3]
    };
    for (id, other) in [(40, 8), (8, 40), (41, 8), (69, 3), (3, 69)] {
        assert_eq!(usize::from(near(id, other)), id, "{id} and {other}");
    }
}

#[test]
fn routes_that_cannot_be_are_refused() {
    let backend = Backend::new().unwrap();
    let file = open();
    let (params, weights, x, rows) = router(&backend, &file, "small", 4, true, 1.0);
    let queue = backend.new_queue().unwrap();
    let mut batch = queue.batch();
    let mut out = backend.alloc(&params.route(rows)).unwrap();
    for bad in [
        RouterParams { top: 0, ..params },
        RouterParams { top: 41, ..params },
        RouterParams {
            experts: 39,
            ..params
        },
        RouterParams {
            hidden: 32,
            ..params
        },
        RouterParams { top: 3, ..params },
        RouterParams {
            dtype: DType::F16,
            ..params
        },
    ] {
        let got = backend.route(&mut batch, &bad, &weights, &x, &mut out);
        assert_matches!(got, Err(Error::Shape(_) | Error::Unsupported(_)), "{bad:?}");
    }
    let buffer = |len| backend.alloc(&desc(DType::F32, 1, len)).unwrap();
    // Each with the route and the rows that it asks for.
    let bad = RouterParams { top: 41, ..params };
    let mut large = backend.alloc(&bad.route(rows)).unwrap();
    let got = backend.route(&mut batch, &bad, &weights, &x, &mut large);
    assert_matches!(got, Err(Error::Shape(_)));
    for (matrix, bias) in [(40 * 63, 40), (40 * 64, 39)] {
        let bad = RouterWeights {
            matrix: buffer(matrix),
            bias: buffer(bias),
        };
        let got = backend.route(&mut batch, &params, &bad, &x, &mut out);
        assert_matches!(got, Err(Error::Shape(_)), "{matrix}, {bias}");
    }
    assert!(!out.in_use() && !x.in_use());
    // One past the last isn't an expert.
    let words: Vec<u8> = [40, 1, 2, 3, 0, 0, 0, 0_u32]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    let route = backend.upload(&view(DType::U32, 1, &words)).unwrap();
    assert_matches!(backend.read_route(&params, &route), Err(Error::Backend(_)));
}

/// Weights are divided by a sum that isn't zero, even where all scores are.
#[test]
fn scores_of_zero_give_weights_of_zero() {
    let backend = Backend::new().unwrap();
    let params = RouterParams {
        dtype: DType::F32,
        hidden: 1,
        experts: 5,
        top: 3,
        normalize: Normalize::Several,
        scale: 1.0,
        order: CombineOrder::ExpertId,
    };
    let f32s = |values: &[f32]| {
        let bytes = bytes(DType::F32, values);
        backend.upload(&view(DType::F32, 1, &bytes)).unwrap()
    };
    let weights = RouterWeights {
        matrix: f32s(&[-200.0; 5]),
        bias: f32s(&[0.0; 5]),
    };
    let got = routed(&backend, &params, &weights, &f32s(&[1.0]), 1);
    let row = &params.decode(&got).unwrap().rows[0];
    assert_eq!(
        (&row.ids[..], &row.weights[..]),
        (&[0, 1, 2][..], &[0.0; 3][..])
    );
}

/// Calls that don't fit record nothing, and keep no lease.
#[test]
fn blocks_that_do_not_fit_record_nothing() {
    let backend = Backend::new().unwrap();
    let file = open();
    let stack = Stack::open(&file, 0);
    let store = stack.store(&backend, 0);
    let x = file.get("experts.g64.x").unwrap().slice(0..2).unwrap();
    let x = backend.upload(&x).unwrap();
    let route = one_each(&[1, 3]);
    let mut batch = backend.new_queue().unwrap().batch();
    let mut out = backend.alloc(&stack.params.rows(2)).unwrap();
    let mut short = backend.alloc(&stack.params.rows(1)).unwrap();
    let leased =
        |route: &Routing| request(&store, 0, &Picks::all(route), Priority::Demand).unwrap();
    let call = |batch: &mut Batch, params: &SwigluParams, experts, out: &mut Buffer, kind| {
        MoeExperts::<Swiglu, Affine>::moe_experts(
            &backend,
            batch,
            params,
            &stack.layout,
            &choices(kind),
            &x,
            experts,
            out,
        )
    };
    let wider = params(DType::BF16, 128, 128, None);
    let got = call(&mut batch, &wider, leased(&route), &mut out, Stored);
    assert_matches!(got, Err(Error::Shape(_)));
    let got = call(
        &mut batch,
        &stack.params,
        leased(&route),
        &mut short,
        Stored,
    );
    assert_matches!(got, Err(Error::Shape(_)));
    let far = one_each(&[1, 3, 0]);
    let mut long = backend.alloc(&stack.params.rows(3)).unwrap();
    let got = call(&mut batch, &stack.params, leased(&far), &mut long, Stored);
    assert_matches!(got, Err(Error::Shape(_)));
    // A record that is shorter than its layout.
    let mut slot = Slot::new(&backend, 0, &desc(DType::U8, 1, 64)).unwrap();
    Slot::assign(&mut slot, key(1), &backend)
        .unwrap()
        .finish(Ok(()));
    let experts = vec![ExpertRows {
        lease: Slot::lease(&slot).unwrap(),
        picks: vec![pick(0, 0), pick(1, 0)],
        weights: Vec::new(),
    }];
    let got = call(&mut batch, &stack.params, experts, &mut out, Stored);
    assert_matches!(got, Err(Error::Shape(_)));
    assert!(!Slot::is_busy(&slot));
    assert!(!x.in_use() && !out.in_use() && !short.in_use());
    // All four slots are free again.
    drop(leased(&one_each(&[0, 1, 2, 3])));

    let parts = [PickRows {
        picks: &[pick(0, 0)],
        rows: &short,
    }];
    let got = backend.moe_combine(
        &mut batch,
        &stack.params.activations(),
        &route,
        &parts,
        Sum::Weighted,
        &mut out,
    );
    assert_matches!(got, Err(Error::Shape(_)));
    // All picks, with too few rows for them, then an output of too few rows, then a pick without a weight.
    let picks = [pick(0, 0), pick(1, 0)];
    let two = backend.alloc(&stack.params.rows(2)).unwrap();
    let part = |rows| {
        [PickRows {
            picks: &picks,
            rows,
        }]
    };
    let mut unpaired = route.clone();
    unpaired.rows[1].weights.clear();
    let (full, less) = (part(&two), part(&short));
    let mut none = backend.alloc(&stack.params.rows(1)).unwrap();
    let mut long = backend.alloc(&stack.params.rows(2)).unwrap();
    for (route, parts, out) in [
        (&route, &less, &mut out),
        (&route, &full, &mut none),
        (&unpaired, &full, &mut long),
    ] {
        let got = backend.moe_combine(
            &mut batch,
            &stack.params.activations(),
            route,
            parts,
            Sum::Weighted,
            out,
        );
        assert_matches!(got, Err(Error::Shape(_)));
    }
    assert!(!out.in_use() && !short.in_use() && !two.in_use());
}

/// Experts wait for their loads, hold their leases until the batch resolves, and fail before writing anything if any load
/// fails, also the last.
#[test]
fn experts_wait_for_their_loads_and_hold_their_leases() {
    let backend = Backend::new().unwrap();
    let file = open();
    let stack = Stack::open(&file, 0);
    let x = file.get("experts.g64.x").unwrap().slice(0..2).unwrap();
    let x = backend.upload(&x).unwrap();
    for fails in [false, true] {
        let queue = backend.new_queue().unwrap();
        let size = desc(DType::U8, 1, stack.layout.size());
        let mut slots = [0, 1].map(|index| Slot::new(&backend, index, &size).unwrap());
        let fills = [0_u16, 1].map(|expert| {
            let slot = &mut slots[usize::from(expert)];
            Slot::assign(slot, key(expert), &backend).unwrap()
        });
        let experts = (0..)
            .zip(&slots)
            .map(|(row, slot)| ExpertRows {
                lease: Slot::lease(slot).unwrap(),
                picks: vec![pick(row, 0)],
                weights: Vec::new(),
            })
            .collect();
        let filled = vec![0xee; stack.params.rows(2).byte_len()];
        let out = TensorView::new(stack.params.rows(2), &filled).unwrap();
        let mut out = backend.upload(&out).unwrap();
        let mut batch = queue.batch();
        MoeExperts::<Swiglu, Affine>::moe_experts(
            &backend,
            &mut batch,
            &stack.params,
            &stack.layout,
            &choices(Stored),
            &x,
            experts,
            &mut out,
        )
        .unwrap();
        let done = queue.commit(batch);
        let [first, second] = fills;
        for (fill, record) in [&first, &second].into_iter().zip(&stack.records) {
            rheon_core::BufferWriter::write(fill.writer(), 0, record).unwrap();
        }
        first.finish(Ok(()));
        assert!(done.poll().is_none());
        assert!(slots.iter().all(Slot::is_busy));
        second.finish(if fails {
            Err(Error::Backend("short read".into()))
        } else {
            Ok(())
        });
        assert_eq!(done.wait_host().is_err(), fails);
        assert_eq!(out.to_bytes() == filled, fails);
        assert!(!slots.iter().any(Slot::is_busy));
    }
}

/// Also the leases of experts that serve no pick.
#[test]
fn queued_experts_hold_their_leases() {
    let backend = Backend::new().unwrap();
    let file = open();
    let stack = Stack::open(&file, 0);
    let x = file.get("experts.g64.x").unwrap().slice(0..2).unwrap();
    let x = backend.upload(&x).unwrap();
    let queue = backend.new_queue().unwrap();
    let (gate, opened) = backend.host_completion().unwrap();
    let mut slot = Slot::new(&backend, 0, &desc(DType::U8, 1, stack.layout.size())).unwrap();
    Slot::assign(&mut slot, key(0), &backend)
        .unwrap()
        .finish(Ok(()));
    let experts = vec![ExpertRows {
        lease: Slot::lease(&slot).unwrap(),
        picks: Vec::new(),
        weights: Vec::new(),
    }];
    let mut none = backend.alloc(&stack.params.rows(0)).unwrap();
    let mut batch = queue.batch();
    batch.wait(&opened);
    MoeExperts::<Swiglu, Affine>::moe_experts(
        &backend,
        &mut batch,
        &stack.params,
        &stack.layout,
        &choices(Stored),
        &x,
        experts,
        &mut none,
    )
    .unwrap();
    let done = queue.commit(batch);
    assert!(Slot::is_busy(&slot));
    gate.complete(Ok(()));
    done.wait_host().unwrap();
    assert!(!Slot::is_busy(&slot));
    // The gate of a batch keeps its leases too.
    let queue = backend.new_queue().unwrap();
    let (gate, opened) = backend.host_completion().unwrap();
    let store = stack.store(&backend, 0);
    let experts = request(&store, 0, &Picks::all(&one_each(&[2, 2])), Priority::Demand).unwrap();
    let mut out = backend.alloc(&stack.params.rows(2)).unwrap();
    let mut batch = queue.batch();
    batch.wait(&opened);
    MoeExperts::<Swiglu, Affine>::moe_experts(
        &backend,
        &mut batch,
        &stack.params,
        &stack.layout,
        &choices(Stored),
        &x,
        experts,
        &mut out,
    )
    .unwrap();
    let done = queue.commit(batch);
    let rest = request(
        &store,
        0,
        &Picks::all(&one_each(&[0, 1, 3])),
        Priority::Demand,
    )
    .unwrap();
    let full = request(&store, 1, &Picks::all(&one_each(&[0])), Priority::Demand);
    assert_matches!(full, Err(Error::Pinned));
    drop(rest);
    gate.complete(Ok(()));
    done.wait_host().unwrap();
}

type List = <Backend as MoeRouted<Swiglu, Affine>>::List;

impl Stack {
    /// The experts of `ids`, all loaded.
    fn resident(&self, backend: &Backend, ids: &[u16]) -> Resident<Backend> {
        let mut reader = MemoryReader::new();
        let records = (0..).zip(self.records.iter().cloned());
        reader.add(0, &self.layout, records).unwrap();
        Resident::load(backend, &reader, ids.iter().copied().map(key)).unwrap()
    }

    /// A list of them.
    fn list(&self, backend: &Backend, leases: Vec<Lease<Backend>>) -> Arc<List> {
        let count = self.records.len();
        let list = MoeRouted::<Swiglu, Affine>::list(
            backend,
            &self.params,
            &self.layout,
            count,
            leases,
            None,
        );
        Arc::new(list.unwrap())
    }

    /// A router to the experts that picks `top` per row.
    fn router(&self, top: usize, order: CombineOrder) -> RouterParams {
        RouterParams {
            dtype: self.params.dtype,
            hidden: self.params.hidden,
            experts: self.records.len(),
            top,
            normalize: Normalize::Several,
            scale: 1.0,
            order,
        }
    }

    #[expect(clippy::too_many_arguments, reason = "one call's arguments")]
    fn routed(
        &self,
        backend: &Backend,
        batch: &mut Batch,
        list: &Arc<List>,
        arithmetic: &RecordArithmetic,
        router: &RouterParams,
        [picks, x]: [&Buffer; 2],
        out: &mut Buffer,
    ) -> rheon_core::Result<()> {
        MoeRouted::<Swiglu, Affine>::moe_routed(
            backend,
            batch,
            &self.params,
            list,
            arithmetic,
            router,
            picks,
            x,
            out,
        )
    }

    /// `rows` rows of made-up values.
    fn inputs(&self, rows: usize) -> Vec<u8> {
        let values = (0..rows * self.params.hidden).map(|at| u16::try_from(at * 7919 % 1009));
        let values = values.map(|v| (f32::from(v.unwrap()) - 504.0) / 300.0);
        bytes(self.params.dtype, &values.collect::<Vec<_>>())
    }
}

/// A route as a router writes it.
fn written(backend: &Backend, route: &Routing) -> Buffer {
    let rows = route.rows.iter().flat_map(|row| {
        let ids = row.ids.iter().flat_map(|&id| u32::from(id).to_le_bytes());
        ids.chain(row.weights.iter().flat_map(|w| w.to_le_bytes()))
    });
    let rows: Vec<u8> = rows.collect();
    backend
        .upload(&view(DType::U32, route.rows.len(), &rows))
        .unwrap()
}

/// Rows of three picks: some rows have an expert twice, and all have each.
fn three_each(rows: usize, order: CombineOrder) -> Routing {
    let row = |at: usize| {
        let ids = [at * 7 + 3, at * 5 + 1, at / 3].map(|id| u16::try_from(id % 4).unwrap());
        let weights = [3, 5, 7].map(|by| f32::from(u16::try_from((at * by + 1) % 11).unwrap()));
        RouteRow {
            ids: ids.into(),
            weights: weights.map(|w| (w - 4.0) / 3.0).into(),
        }
    };
    Routing {
        rows: (0..rows).map(row).collect(),
        order,
    }
}

const ORDERS: [CombineOrder; 2] = [CombineOrder::ExpertId, CombineOrder::Pick];

/// How experts that the GPU finds are calculated.
const FOUND: [[WeightArithmetic; 3]; 4] = [
    [Stored; 3],
    [Fused; 3],
    [Fused, Stored, Fused],
    [Stored, Fused, Stored],
];

#[test]
fn experts_that_the_gpu_finds_are_those_of_a_route_on_the_host() {
    let backend = Backend::new().unwrap();
    let file = open();
    let mut stacks: Vec<_> = (0..4).map(|case| Stack::open(&file, case)).collect();
    for (bits, group) in [(1, 64), (2, 64), (4, 32), (4, 64), (4, 128), (8, 32)] {
        stacks.extend([DType::BF16, DType::F32].map(|scales| Stack::made(bits, group, scales)));
    }
    for (at, stack) in stacks.iter().enumerate() {
        let store = stack.resident(&backend, &[0, 1, 2, 3]);
        let list = stack.list(&backend, store.stay(0).unwrap());
        for rows in [1, 5, 130] {
            let x = stack.inputs(rows);
            let x = view(stack.params.dtype, rows, &x);
            let answers = ORDERS.map(|order| {
                let mut route = three_each(rows, order);
                if rows > 100 {
                    route.rows[7].weights[1] = f32::NAN;
                    route.rows[8].weights[0] = f32::INFINITY;
                }
                let (picks, x_) = (written(&backend, &route), backend.upload(&x).unwrap());
                let router = stack.router(3, order);
                let [got, ..] = FOUND.map(|arithmetic| {
                    let arithmetic = arithmetic.into();
                    let got = run(&backend, &stack.params.rows(rows), 0xee, |batch, out| {
                        let buffers = [&picks, &x_];
                        stack.routed(&backend, batch, &list, &arithmetic, &router, buffers, out)
                    });
                    let want = block_on(&backend, stack, &arithmetic, &x, &route, Buffer::to_bytes);
                    let name = format!("{at}, {rows}, {order:?}, {arithmetic:?}");
                    same(&name, &got, &want, stack.params.dtype);
                    got
                });
                got
            });
            assert!(rows == 1 || answers[0] != answers[1], "{at}, {rows}");
        }
    }
}

/// The router, the experts and what reads them are in one batch.
#[test]
fn experts_can_follow_their_router_in_a_batch() {
    let backend = Backend::new().unwrap();
    let stack = Stack::made(4, 64, DType::BF16);
    let store = stack.resident(&backend, &[0, 1, 2, 3]);
    let list = stack.list(&backend, store.stay(0).unwrap());
    let (rows, hidden) = (9, stack.params.hidden);
    let router = stack.router(2, CombineOrder::Pick);
    let matrix = (0..4 * hidden).map(|at| f32::from(u16::try_from(at * 31 % 97).unwrap()) / 97.0);
    let matrix = bytes(DType::F32, &matrix.map(|v| v - 0.5).collect::<Vec<_>>());
    let weights = RouterWeights {
        matrix: backend.upload(&view(DType::F32, 4, &matrix)).unwrap(),
        bias: backend.upload(&view(DType::F32, 4, &[0; 16])).unwrap(),
    };
    let x = stack.inputs(rows);
    let x = view(DType::BF16, rows, &x);
    let x_ = backend.upload(&x).unwrap();
    let mut picks = backend.alloc(&router.route(rows)).unwrap();
    let mut first = backend.alloc(&stack.params.rows(rows)).unwrap();
    let got = run(&backend, &stack.params.rows(rows), 0xee, |batch, out| {
        backend.route(batch, &router, &weights, &x_, &mut picks)?;
        stack.routed(
            &backend,
            batch,
            &list,
            &choices(Stored),
            &router,
            [&picks, &x_],
            &mut first,
        )?;
        // Again, from its own answer, and with the same route.
        stack.routed(
            &backend,
            batch,
            &list,
            &choices(Stored),
            &router,
            [&picks, &first],
            out,
        )
    });
    let route = backend.read_route(&router, &picks).unwrap();
    let mut seen: Vec<_> = route.rows.iter().flat_map(|row| row.ids.clone()).collect();
    seen.sort_unstable();
    seen.dedup();
    assert!(seen.len() > 2, "{seen:?}");
    let first = block_on(
        &backend,
        &stack,
        &choices(Stored),
        &x,
        &route,
        Buffer::to_bytes,
    );
    let first = view(DType::BF16, rows, &first);
    let want = block_on(
        &backend,
        &stack,
        &choices(Stored),
        &first,
        &route,
        Buffer::to_bytes,
    );
    same("twice", &got, &want, DType::BF16);
}

/// One that isn't on the list, and ids that aren't experts. The batch fails, and what comes after it works.
#[test]
fn picks_of_experts_that_are_not_listed_fail_their_batch() {
    let backend = Backend::new().unwrap();
    let stack = Stack::made(4, 64, DType::BF16);
    let store = stack.resident(&backend, &[0, 1, 3]);
    let list = stack.list(&backend, store.stay(0).unwrap());
    let x = stack.inputs(3);
    let x = backend.upload(&view(DType::BF16, 3, &x)).unwrap();
    let queue = backend.new_queue().unwrap();
    let commit = |ids: [[u32; 2]; 3]| {
        let route: Vec<u8> = ids
            .iter()
            .flat_map(|ids| ids.iter().flat_map(|id| id.to_le_bytes()))
            .collect();
        let rows = route
            .chunks(8)
            .flat_map(|ids| [ids, &[0, 0, 128, 63, 0, 0, 128, 63]].concat());
        let rows: Vec<u8> = rows.collect();
        let picks = backend.upload(&view(DType::U32, 3, &rows)).unwrap();
        let mut out = backend.alloc(&stack.params.rows(3)).unwrap();
        let mut batch = queue.batch();
        let router = stack.router(2, CombineOrder::ExpertId);
        stack
            .routed(
                &backend,
                &mut batch,
                &list,
                &choices(Stored),
                &router,
                [&picks, &x],
                &mut out,
            )
            .unwrap();
        (queue.commit(batch), out)
    };
    let good = [[0, 1], [3, 3], [1, 0]];
    let (done, want) = commit(good);
    done.wait_host().unwrap();
    for wrong in [2, 4, 65_536 + 1, 1 << 31, u32::MAX] {
        for at in 0..3 {
            let mut ids = good;
            ids[at][at % 2] = wrong;
            let (failed, _out) = commit(ids);
            let (done, out) = commit(good);
            assert_matches!(failed.wait_host(), Err(Error::Upstream(_)), "{wrong}");
            done.wait_host().unwrap();
            assert_eq!(out.to_bytes(), want.to_bytes());
        }
    }
}

/// Also with other work after it in the same batch.
#[test]
fn a_batch_with_a_missing_pick_fails_whatever_follows() {
    let backend = Backend::new().unwrap();
    let stack = Stack::made(4, 64, DType::BF16);
    let store = stack.resident(&backend, &[0, 1]);
    let list = stack.list(&backend, store.stay(0).unwrap());
    let x = stack.inputs(1);
    let x = backend.upload(&view(DType::BF16, 1, &x)).unwrap();
    let queue = backend.new_queue().unwrap();
    for (id, fails) in [(2, true), (1, false)] {
        let picks = written(&backend, &one_each(&[id]));
        let [mut out, mut copy] = [(); 2].map(|()| backend.alloc(&stack.params.rows(1)).unwrap());
        let mut batch = queue.batch();
        let router = stack.router(1, CombineOrder::Pick);
        stack
            .routed(
                &backend,
                &mut batch,
                &list,
                &choices(Stored),
                &router,
                [&picks, &x],
                &mut out,
            )
            .unwrap();
        batch.copy(&out, &mut copy).unwrap();
        assert_eq!(queue.commit(batch).wait_host().is_err(), fails);
    }
}

/// Two queues read a list's experts, which stay until both are done.
#[test]
fn a_list_in_two_queues_holds_its_experts_for_both() {
    let backend = Backend::new().unwrap();
    let stack = Stack::made(4, 64, DType::BF16);
    let mut reader = MemoryReader::new();
    let records = (0..).zip(stack.records.iter().cloned());
    reader.add(0, &stack.layout, records).unwrap();
    let store = OnDemand::new(Arc::new(backend.clone()), 2, reader).unwrap();
    let ask = |ids: &[u16]| store.request(0, ids, Priority::Demand);
    let list = stack.list(&backend, ask(&[0, 1]).unwrap());
    let x = stack.inputs(1);
    let x = backend.upload(&view(DType::BF16, 1, &x)).unwrap();
    let picks = written(&backend, &one_each(&[1]));
    let router = stack.router(1, CombineOrder::Pick);
    let queues = [(); 2].map(|()| backend.new_queue().unwrap());
    let runs = queues.each_ref().map(|queue| {
        let (gate, opened) = backend.host_completion().unwrap();
        let mut out = backend.alloc(&stack.params.rows(1)).unwrap();
        let mut batch = queue.batch();
        batch.wait(&opened);
        stack
            .routed(
                &backend,
                &mut batch,
                &list,
                &choices(Stored),
                &router,
                [&picks, &x],
                &mut out,
            )
            .unwrap();
        (gate, queue.commit(batch), out)
    });
    drop(list);
    let mut outs = Vec::new();
    for (gate, done, out) in runs {
        assert_matches!(ask(&[2]), Err(Error::Pinned));
        gate.complete(Ok(()));
        done.wait_host().unwrap();
        outs.push(out.to_bytes());
    }
    assert_eq!(outs[0], outs[1]);
    ask(&[2, 3]).unwrap();
}

/// A layer runs by a route on the host if an expert, picked or not, isn't one that the GPU can find.
#[test]
fn an_expert_that_is_not_supported_leaves_its_layer_to_the_host() {
    let backend = Backend::new().unwrap();
    let params = params(DType::BF16, 128, 256, None);
    let quantized = |scales| AffineLayout::Quantized {
        params: AffineParams::new(4, 64).unwrap(),
        scales,
    };
    let layout = |scales| {
        let shapes = swiglu_shapes(&params);
        RecordLayout::new(shapes.map(|[r, c]| (r, c, quantized(scales)))).unwrap()
    };
    // The same size, so one store's slots hold both.
    let [own, other] = [DType::BF16, DType::F16].map(layout);
    let mut reader = MemoryReader::new();
    reader.add(0, &other, [(0, vec![0; other.size()])]).unwrap();
    let store = Resident::load(&backend, &reader, [key(0)]).unwrap();
    let list = |records: &RecordLayout<AffineLayout>| {
        let leases = store.stay(0).unwrap();
        let list = MoeRouted::<Swiglu, Affine>::list(&backend, &params, records, 1, leases, None);
        MoeRouted::<Swiglu, Affine>::takes(&backend, &list.unwrap(), &choices(Stored))
    };
    assert!(list(&own));
    assert!(!list(&other));
}

/// Until the GPU is done, though the list is gone.
#[test]
fn lists_hold_their_experts_until_the_gpu_is_done() {
    let backend = Backend::new().unwrap();
    let stack = Stack::made(4, 64, DType::BF16);
    let mut reader = MemoryReader::new();
    let records = (0..).zip(stack.records.iter().cloned());
    reader.add(0, &stack.layout, records).unwrap();
    let store = OnDemand::new(Arc::new(backend.clone()), 2, reader).unwrap();
    let ask = |ids: &[u16]| store.request(0, ids, Priority::Demand);
    let list = stack.list(&backend, ask(&[0, 1]).unwrap());
    let x = stack.inputs(1);
    let x = backend.upload(&view(DType::BF16, 1, &x)).unwrap();
    let route = Routing {
        rows: vec![RouteRow {
            ids: vec![0, 1],
            weights: vec![1.0; 2],
        }],
        order: CombineOrder::Pick,
    };
    let picks = written(&backend, &route);
    let mut out = backend.alloc(&stack.params.rows(1)).unwrap();
    let queue = backend.new_queue().unwrap();
    let (gate, opened) = backend.host_completion().unwrap();
    let mut batch = queue.batch();
    batch.wait(&opened);
    let router = stack.router(2, CombineOrder::Pick);
    stack
        .routed(
            &backend,
            &mut batch,
            &list,
            &choices(Stored),
            &router,
            [&picks, &x],
            &mut out,
        )
        .unwrap();
    let done = queue.commit(batch);
    drop(list);
    assert_matches!(ask(&[2]), Err(Error::Pinned));
    gate.complete(Ok(()));
    done.wait_host().unwrap();
    ask(&[2, 3]).unwrap();
}

#[test]
fn experts_that_the_gpu_cannot_find_are_not_taken() {
    let backend = Backend::new().unwrap();
    let file = open();
    let takes = |stack: &Stack, arithmetic| {
        let store = stack.resident(&backend, &[0, 1, 2, 3]);
        let list = stack.list(&backend, store.stay(0).unwrap());
        MoeRouted::<Swiglu, Affine>::takes(&backend, &list, &choices(arithmetic))
    };
    let quantized = Stack::made(4, 64, DType::BF16);
    assert!(takes(&quantized, Stored));
    assert!(takes(&quantized, Fused));
    assert!(!takes(&quantized, Rounded));
    // Some of its matrices are unquantized.
    let uneven = Stack::open(&file, 4);
    assert!(!takes(&uneven, Stored));
    // Nothing is there.
    let none = quantized.list(&backend, Vec::new());
    assert!(!MoeRouted::<Swiglu, Affine>::takes(
        &backend,
        &none,
        &choices(Stored)
    ));
    // What isn't taken is refused, and records nothing.
    let store = uneven.resident(&backend, &[0]);
    let list = uneven.list(&backend, store.stay(0).unwrap());
    let x = backend.alloc(&uneven.params.rows(1)).unwrap();
    let mut out = backend.alloc(&uneven.params.rows(1)).unwrap();
    let picks = written(&backend, &one_each(&[0]));
    let mut batch = backend.new_queue().unwrap().batch();
    let router = uneven.router(1, CombineOrder::Pick);
    let got = uneven.routed(
        &backend,
        &mut batch,
        &list,
        &choices(Stored),
        &router,
        [&picks, &x],
        &mut out,
    );
    assert_matches!(got, Err(Error::Unsupported(_)));
}

impl Stack {
    /// A block in two halves: the picks of `listed` start early, and `rest` are the others. In between, the listed may go.
    fn halves(
        &self,
        backend: &Backend,
        arithmetic: &RecordArithmetic,
        x: &Buffer,
        route: &Routing,
        listed: &[u16],
    ) -> Vec<u8> {
        let (rows, top) = (route.rows.len(), route.rows[0].ids.len());
        let store = self.resident(backend, &[0, 1, 2, 3]);
        let leases = store.request(0, listed, Priority::Demand).unwrap();
        let list = self.list(backend, leases);
        let picks = written(backend, route);
        let mut outputs = backend.alloc(&self.params.rows(rows * top)).unwrap();
        let queue = backend.new_queue().unwrap();
        let mut batch = queue.batch();
        MoeEarly::<Swiglu, Affine>::moe_early(
            backend,
            &mut batch,
            &self.params,
            &list,
            arithmetic,
            &self.router(top, route.order),
            &picks,
            x,
            &mut outputs,
        )
        .unwrap();
        queue.commit(batch).wait_host().unwrap();
        // Others' experts come to where the listed were.
        drop((list, store));
        let store = self.resident(backend, &[3, 2, 1, 0]);
        let rest = Picks::select(route, |id| !listed.contains(&id));
        let rest = request(&store, 0, &rest, Priority::Demand).unwrap();
        let mut out = backend.alloc(&self.params.rows(rows)).unwrap();
        let mut batch = queue.batch();
        MoeEarly::<Swiglu, Affine>::moe_rest(
            backend,
            &mut batch,
            &self.params,
            &self.layout,
            arithmetic,
            x,
            route,
            &outputs,
            rest,
            &mut out,
        )
        .unwrap();
        queue.commit(batch).wait_host().unwrap();
        out.to_bytes()
    }
}

/// The same bytes for every split of the experts, few and many rows, both orders, and weights that aren't numbers.
#[test]
fn early_picks_and_the_rest_are_a_block() {
    let backend = Backend::new().unwrap();
    for (bits, scales) in [(4, DType::BF16), (8, DType::F32)] {
        let stack = Stack::made(bits, 64, scales);
        for (rows, order) in [1, 5, 130].into_iter().flat_map(|n| ORDERS.map(|o| (n, o))) {
            let mut route = three_each(rows, order);
            if rows > 100 {
                route.rows[7].weights[1] = f32::NAN;
            }
            let x = stack.inputs(rows);
            let x = view(scales, rows, &x);
            let wants = FOUND.map(|arithmetic| {
                let arithmetic = arithmetic.into();
                let want = block_on(&backend, &stack, &arithmetic, &x, &route, Buffer::to_bytes);
                (arithmetic, want)
            });
            let x = backend.upload(&x).unwrap();
            for split in 0..16_u16 {
                let listed: Vec<u16> = (0..4).filter(|id| split >> id & 1 == 1).collect();
                // A list of none isn't taken.
                if listed.is_empty() {
                    continue;
                }
                for (arithmetic, want) in &wants {
                    let got = stack.halves(&backend, arithmetic, &x, &route, &listed);
                    let name = format!("{bits}, {rows}, {order:?}, {split:b}, {arithmetic:?}");
                    same(&name, &got, want, scales);
                }
            }
        }
    }
}

/// An id that isn't an expert fails the early half; an expert that isn't listed doesn't.
#[test]
fn early_picks_have_to_be_experts() {
    let backend = Backend::new().unwrap();
    let stack = Stack::made(4, 64, DType::BF16);
    let store = stack.resident(&backend, &[1]);
    let list = stack.list(&backend, store.stay(0).unwrap());
    let x = stack.inputs(1);
    let x = backend.upload(&view(DType::BF16, 1, &x)).unwrap();
    let queue = backend.new_queue().unwrap();
    for (id, fails) in [
        (1_u32, false),
        (3, false),
        (4, true),
        (1 << 31, true),
        (u32::MAX, true),
    ] {
        let route = [id.to_le_bytes(), 1.0_f32.to_le_bytes()].concat();
        let picks = backend.upload(&view(DType::U32, 1, &route)).unwrap();
        let mut outputs = backend.alloc(&stack.params.rows(1)).unwrap();
        let mut batch = queue.batch();
        MoeEarly::<Swiglu, Affine>::moe_early(
            &backend,
            &mut batch,
            &stack.params,
            &list,
            &RecordArithmetic::default(),
            &stack.router(1, CombineOrder::Pick),
            &picks,
            &x,
            &mut outputs,
        )
        .unwrap();
        assert_eq!(queue.commit(batch).wait_host().is_err(), fails, "{id}");
    }
}

/// A combination's operands.
struct Combined<'a> {
    backend: &'a Backend,
    name: &'a str,
    dtype: DType,
    params: &'a SwigluParams,
    route: &'a Routing,
    picks: &'a [PickId],
    /// Every pick's output, in order.
    y: &'a [u8],
    rows: usize,
    sum: Sum<'a, Backend>,
}

impl Combined<'_> {
    /// The combination of `parts`, and of `placed` if there is one.
    fn run(
        &self,
        parts: &[PickRows<'_, Backend>],
        placed: Option<(&[PickId], &Landed<Backend, ()>)>,
    ) -> Vec<u8> {
        let (backend, activations) = (self.backend, self.params.activations());
        run(
            backend,
            &self.params.rows(self.rows),
            0xee,
            |batch, out| match placed {
                Some((picks, landed)) => backend.moe_combine_placed(
                    batch,
                    &activations,
                    self.route,
                    parts,
                    picks,
                    landed,
                    self.sum,
                    out,
                ),
                None => backend.moe_combine(batch, &activations, self.route, parts, self.sum, out),
            },
        )
    }

    /// Pinned memory holding `bytes`, as another device would leave them.
    fn arena(&self, bytes: &[u8]) -> Pinning {
        let arena = self.backend.pinned(bytes.len()).unwrap();
        // SAFETY: nothing else uses the memory until this write has finished.
        let mut whole = unsafe { Backend::part(&arena, 0..bytes.len(), ()) }.unwrap();
        whole.overwrite(bytes).unwrap();
        arena
    }

    /// The rows of `picks` picks in `arena`, where `place` says.
    fn landed(&self, arena: &Pinning, place: Buffer, picks: usize) -> Landed<Backend, ()> {
        let len = self.params.rows(picks).byte_len();
        let (signal, done) = self.backend.host_completion().unwrap();
        signal.complete(Ok(()));
        let value = self.dtype.size_bytes();
        // SAFETY: the test owns the arena, and writes neither it nor the place while the combine may read them.
        unsafe { Landed::new(arena.clone(), place, (len, value), done, ()) }
    }

    /// A place that holds `at`.
    fn place(&self, at: usize) -> Buffer {
        let mut place = self.backend.alloc(&desc(DType::F32, 1, 1)).unwrap();
        place
            .overwrite(&u32::try_from(at).unwrap().to_ne_bytes())
            .unwrap();
        place
    }
}

/// Combinations with some or all rows where a word says, in a larger buffer as another device would leave them, equal `got`, the
/// plain combine's; `rest` holds the outputs of the picks after the first five.
fn placed_combinations(c: &Combined<'_>, rest: &Buffer, got: &[u8]) {
    let (hidden, picks) = (c.params.hidden, c.picks);
    let row = hidden * c.dtype.size_bytes();
    for placed in [5, picks.len()] {
        let before = 3 * hidden;
        let mut arena = vec![0x5a_u8; before * c.dtype.size_bytes()];
        arena.extend_from_slice(&c.y[..placed * row]);
        arena.extend(vec![0xa5; row]);
        let (arena, place) = (c.arena(&arena), c.place(before));
        let parts: Vec<_> = (placed < picks.len())
            .then(|| PickRows {
                picks: &picks[placed..],
                rows: rest,
            })
            .into_iter()
            .collect();
        let landed = c.landed(&arena, place, placed);
        same(
            c.name,
            &c.run(&parts, Some((&picks[..placed], &landed))),
            got,
            c.dtype,
        );
    }
}

/// A reply that lands after the combine reading it was recorded and committed: the place is written once the batch already waits,
/// as a network card and the thread that claims the reply do, and the combine reads the rows it says.
#[test]
fn a_place_written_after_its_combine_is_committed_is_read() {
    let backend = Backend::new().unwrap();
    let activations = Activations {
        dtype: DType::F32,
        width: 4,
    };
    let route = Routing {
        rows: vec![RouteRow {
            ids: vec![2, 5],
            weights: vec![0.5, 0.25],
        }],
        ..Routing::default()
    };
    let (local, landed) = ([1.0_f32, 2.0, 3.0, 4.0], [8.0_f32, -4.0, 16.0, 0.5]);
    let local_rows = backend
        .upload(&view(DType::F32, 1, &bytes(DType::F32, &local)))
        .unwrap();
    // Room for a few replies; this one lands at value 12, after other bytes.
    let arena = backend.pinned(64).unwrap();
    let mut place = backend.alloc(&desc(DType::U32, 1, 1)).unwrap();
    let writer = place.writer();
    let (signal, landed_in) = backend.host_completion().unwrap();
    let mut out = backend.alloc(&activations.rows(1)).unwrap();
    let queue = backend.new_queue().unwrap();
    // The combine waits for the reply to land, as `Landed` says.
    let mut batch = queue.batch();
    let first = PickId {
        row: 0,
        position: 0,
    };
    let second = PickId {
        row: 0,
        position: 1,
    };
    let parts = [PickRows {
        picks: &[first][..],
        rows: &local_rows,
    }];
    // SAFETY: the test writes the arena's bytes and the place only before the batch, which waits for that, runs.
    let token = unsafe { Landed::new(arena.clone(), place, (16, 4), landed_in, ()) };
    backend
        .moe_combine_placed(
            &mut batch,
            &activations,
            &route,
            &parts,
            &[second],
            &token,
            Sum::Weighted,
            &mut out,
        )
        .unwrap();
    let done = queue.commit(batch);
    thread::sleep(Duration::from_millis(20));
    // SAFETY: nothing reads or writes these bytes until the batch, which waits for this, runs.
    let mut there = unsafe { Backend::part(&arena, 48..64, ()) }.unwrap();
    there.overwrite(&bytes(DType::F32, &landed)).unwrap();
    writer.write(0, &12_u32.to_ne_bytes()).unwrap();
    signal.complete(Ok(()));
    done.wait_host().unwrap();
    let want: Vec<f32> = local
        .iter()
        .zip(landed)
        .map(|(a, b)| 0.5 * a + 0.25 * b)
        .collect();
    assert_eq!(floats(DType::F32, &out.to_bytes()), want);
}

/// Experts each with a layout of its own: dense `bf16` ones, plain or escaped, their escape counts differing.
#[derive(Clone)]
struct Each {
    layouts: Vec<RecordLayout<AffineLayout>>,
    records: Vec<Vec<u8>>,
}

impl Each {
    /// Four experts of dense `bf16` matrices, as `params` shapes them, escaped if `escaped` (each its own number of rare exponents).
    fn dense(params: &SwigluParams, escaped: bool) -> Self {
        let plain = AffineLayout::Dense(DenseLayout::Plain(DType::BF16));
        let layout = RecordLayout::new(swiglu_shapes(params).map(|[r, c]| (r, c, plain))).unwrap();
        let (mut layouts, mut records) = (Vec::new(), Vec::new());
        for expert in 0..4_u32 {
            // Each matrix of its own values: gate and up differ.
            let parts: Vec<Vec<u8>> =
                (layout.matrices().iter().flat_map(|m| &m.parts).zip(0_u32..))
                    .map(|(part, matrix)| {
                        let count = u32::try_from(part.desc.numel()).unwrap();
                        (0..count)
                            .flat_map(|at| {
                                let seed = at * 37 + expert * 101 + matrix * 211;
                                let v = f32::from(u16::try_from(seed % 997).unwrap()) / 997.0 - 0.5;
                                let rare = at % (13 + expert) == 2;
                                bf16::from_f32(if rare { v * 1e-9 } else { v }).to_le_bytes()
                            })
                            .collect()
                    })
                    .collect();
            let record = layout.pack(parts.iter().map(Vec::as_slice)).unwrap();
            if escaped {
                let (layout, record) = encode_record(&layout, &record, &AffineEncoding::Escaped)
                    .unwrap()
                    .unwrap();
                layouts.push(layout);
                records.push(record);
            } else {
                layouts.push(layout.clone());
                records.push(record);
            }
        }
        Self { layouts, records }
    }
}

impl Records<AffineLayout> for Each {
    fn of(&self, key: ExpertKey) -> rheon_core::Result<&RecordLayout<AffineLayout>> {
        self.layouts
            .get(usize::from(key.expert))
            .ok_or(Error::InvalidConfig("no such expert".into()))
    }

    fn layouts(&self) -> &[RecordLayout<AffineLayout>] {
        &self.layouts
    }
}

impl rheon_experts::Reader for Each {
    fn size(&self) -> usize {
        self.records.iter().map(Vec::len).max().unwrap_or(0)
    }

    fn parts(&self, key: ExpertKey) -> rheon_core::Result<Vec<Range<usize>>> {
        Ok(self
            .of(key)?
            .parts()
            .map(|part| part.range.clone())
            .collect())
    }

    fn read(&self, key: ExpertKey, part: usize) -> rheon_core::Result<std::borrow::Cow<'_, [u8]>> {
        let range = self
            .parts(key)?
            .get(part)
            .cloned()
            .ok_or(Error::InvalidConfig("no such part".into()))?;
        Ok(std::borrow::Cow::Borrowed(
            &self.records[usize::from(key.expert)][range],
        ))
    }
}

/// Dense experts, plain and escaped with their own escape counts, routed on the device give the bytes of the same picks routed on the
/// host: an id repeated across rows, several in a row, both combine orders; an early route of an expert that isn't listed gives zeros.
#[test]
fn dense_experts_routed_on_the_device_are_those_of_a_route_on_the_host() {
    let backend = Backend::new().unwrap();
    let params = params(DType::BF16, 128, 256, None);
    for escaped in [false, true] {
        let each = Arc::new(Each::dense(&params, escaped));
        let layouts: Vec<_> = each.layouts.iter().map(RecordLayout::size).collect();
        if escaped {
            assert!(
                layouts.windows(2).any(|pair| pair[0] != pair[1])
                    || each.layouts.windows(2).any(|pair| pair[0] != pair[1])
            );
        }
        let store = Resident::load(&backend, &*each, (0..4).map(key)).unwrap();
        let list = MoeRouted::<Swiglu, Affine>::list(
            &backend,
            &params,
            &*each,
            4,
            store.stay(0).unwrap(),
            None,
        )
        .unwrap();
        let list = Arc::new(list);
        assert!(
            MoeRouted::<Swiglu, Affine>::takes(&backend, &list, &choices(Stored)),
            "escaped {escaped}"
        );
        for rows in [1, 5, 33] {
            let values = (0..rows * params.hidden)
                .map(|at| f32::from(u16::try_from(at * 7919 % 1009).unwrap()) / 1009.0 - 0.5);
            let x = bytes(DType::BF16, &values.collect::<Vec<_>>());
            let x = view(DType::BF16, rows, &x);
            for order in ORDERS {
                let route = three_each(rows, order);
                let (picks, x_) = (written(&backend, &route), backend.upload(&x).unwrap());
                let router = RouterParams {
                    dtype: params.dtype,
                    hidden: params.hidden,
                    experts: 4,
                    top: 3,
                    normalize: Normalize::Several,
                    scale: 1.0,
                    order,
                };
                let got = run(&backend, &params.rows(rows), 0xee, |batch, out| {
                    MoeRouted::<Swiglu, Affine>::moe_routed(
                        &backend,
                        batch,
                        &params,
                        &list,
                        &choices(Stored),
                        &router,
                        &picks,
                        &x_,
                        out,
                    )
                });
                // On the host: the same picks, gathered.
                let host = OnDemand::new(Arc::new(backend.clone()), 4, (*each).clone()).unwrap();
                let experts = request(&host, 0, &Picks::all(&route), Priority::Demand).unwrap();
                let want = run(&backend, &params.rows(rows), 0x11, |batch, out| {
                    MoeBlock::<Swiglu, Affine>::moe_block(
                        &backend,
                        batch,
                        &params,
                        &*each,
                        &choices(Stored),
                        &x_,
                        &route,
                        experts,
                        out,
                    )
                });
                assert_eq!(got, want, "escaped {escaped}, {rows} rows, {order:?}");
            }
        }
    }
}

/// A layer of plain and escaped experts isn't routed on the device, so it lands; a full route picking an expert that isn't listed
/// fails its batch.
#[test]
fn mixed_dense_layers_land_and_a_full_route_needs_every_expert() {
    let backend = Backend::new().unwrap();
    let params = params(DType::BF16, 128, 256, None);
    let (plain, escaped) = (Each::dense(&params, false), Each::dense(&params, true));
    let mixed = Each {
        layouts: [&plain.layouts[..2], &escaped.layouts[2..]].concat(),
        records: [&plain.records[..2], &escaped.records[2..]].concat(),
    };
    let store = Resident::load(&backend, &mixed, (0..4).map(key)).unwrap();
    let list = MoeRouted::<Swiglu, Affine>::list(
        &backend,
        &params,
        &mixed,
        4,
        store.stay(0).unwrap(),
        None,
    )
    .unwrap();
    assert!(!MoeRouted::<Swiglu, Affine>::takes(
        &backend,
        &list,
        &choices(Stored)
    ));
    // Experts 0 to 2 listed, a route that picks 3.
    let store = Resident::load(&backend, &escaped, (0..3).map(key)).unwrap();
    let list = Arc::new(
        MoeRouted::<Swiglu, Affine>::list(
            &backend,
            &params,
            &escaped,
            4,
            store.stay(0).unwrap(),
            None,
        )
        .unwrap(),
    );
    let route = one_each(&[3]);
    let picks = written(&backend, &route);
    let x = backend
        .upload(&view(DType::BF16, 1, &vec![0; params.hidden * 2]))
        .unwrap();
    let router = RouterParams {
        dtype: params.dtype,
        hidden: params.hidden,
        experts: 4,
        top: 1,
        normalize: Normalize::Several,
        scale: 1.0,
        order: CombineOrder::Pick,
    };
    let queue = backend.new_queue().unwrap();
    let mut out = backend.alloc(&params.rows(1)).unwrap();
    let mut batch = queue.batch();
    MoeRouted::<Swiglu, Affine>::moe_routed(
        &backend,
        &mut batch,
        &params,
        &list,
        &choices(Stored),
        &router,
        &picks,
        &x,
        &mut out,
    )
    .unwrap();
    assert!(queue.commit(batch).wait_host().is_err());
}

/// An early route's picks of an expert that isn't listed give exact zeros, and those of listed ones their outputs, for plain and
/// escaped dense experts and a plain width that leaves a partial tile of outputs.
#[test]
fn an_early_route_of_dense_experts_gives_zeros_for_absent_ones() {
    let backend = Backend::new().unwrap();
    for (params, escaped) in [
        (params(DType::BF16, 128, 256, None), false),
        (params(DType::BF16, 128, 256, None), true),
        (params(DType::BF16, 128, 200, None), false),
    ] {
        let each = Each::dense(&params, escaped);
        let early = |listed: u16| {
            let store = Resident::load(&backend, &each, (0..listed).map(key)).unwrap();
            let list = MoeRouted::<Swiglu, Affine>::list(
                &backend,
                &params,
                &each,
                4,
                store.stay(0).unwrap(),
                None,
            )
            .unwrap();
            let list = Arc::new(list);
            let route = Routing {
                rows: vec![
                    RouteRow {
                        ids: vec![0, 3],
                        weights: vec![0.5, 0.5]
                    };
                    2
                ],
                order: CombineOrder::Pick,
            };
            let picks = written(&backend, &route);
            let values: Vec<f32> = (0..2 * params.hidden)
                .map(|at| f32::from(u16::try_from(at % 97).unwrap()) / 97.0 - 0.5)
                .collect();
            let x = backend
                .upload(&view(DType::BF16, 2, &bytes(DType::BF16, &values)))
                .unwrap();
            let router = RouterParams {
                dtype: params.dtype,
                hidden: params.hidden,
                experts: 4,
                top: 2,
                normalize: Normalize::Several,
                scale: 1.0,
                order: CombineOrder::Pick,
            };
            run(&backend, &params.rows(4), 0xee, |batch, out| {
                MoeEarly::<Swiglu, Affine>::moe_early(
                    &backend,
                    batch,
                    &params,
                    &list,
                    &choices(Stored),
                    &router,
                    &picks,
                    &x,
                    out,
                )
            })
        };
        let (some, all) = (early(3), early(4));
        let row = params.hidden * 2;
        for pick in 0..4 {
            let got = &some[pick * row..][..row];
            if pick % 2 == 0 {
                assert_eq!(got, &all[pick * row..][..row], "{escaped}, pick {pick}");
            } else {
                assert!(got.iter().all(|&b| b == 0), "{escaped}, pick {pick}");
            }
        }
    }
}
