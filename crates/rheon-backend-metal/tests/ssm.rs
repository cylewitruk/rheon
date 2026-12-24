//! Delta attention against MLX's answers on a GPU, byte for byte; see `fixtures/generate_ssm.py`.

#![cfg(target_os = "macos")]

use std::{assert_matches, ops::Range};

use rheon_backend_cpu::Backend as Cpu;
use rheon_backend_metal::{Backend, Buffer, Matrix};
use rheon_core::{
    Backend as _, Completion as _, DType, Dense, DenseMatrix, Error, Profile, QuantFormat,
    Queue as _, TensorDesc, TensorView,
    WeightArithmetic::{self, Rounded, Stored},
};
use rheon_layers::{
    base::Linear,
    ssm::{
        DeltaArithmetic, DeltaAttention, DeltaParams, DeltaState, DeltaWeights, ExactDeltaAttention,
    },
};
use rheon_quant_mlx::{Affine, AffineParams, AffineTensors};
use rheon_testing::values::{
    bytes as as_bytes, floats, rows_desc as desc, rows_view as view, same,
};
use rheon_weights_safetensors::Safetensors;
use rows::gpu;

mod rows;

type Weights = DeltaWeights<Matrix, Backend>;

type File = Safetensors<&'static [u8]>;

fn open() -> File {
    Safetensors::parse(include_bytes!("fixtures/mlx_ssm.safetensors").as_slice()).unwrap()
}

const CASES: [(&str, usize, usize, usize); 6] = [
    ("small", 3, 64, 4),
    ("wide", 2, 128, 4),
    ("narrow", 2, 32, 2),
    ("single", 2, 64, 1),
    ("three", 2, 96, 3),
    ("long", 2, 64, 4),
];

/// A layer of the fixtures.
struct Case<'a> {
    file: &'a File,
    name: &'static str,
    params: DeltaParams,
    rows: usize,
}

impl<'a> Case<'a> {
    fn new(file: &'a File, at: usize) -> Self {
        let (name, heads, dim, taps) = CASES[at];
        let x = file.get(&format!("{name}.x")).unwrap();
        let [rows, hidden] = x.desc().shape[..] else {
            panic!("not rows")
        };
        let params = DeltaParams {
            dtype: x.desc().dtype,
            hidden,
            heads,
            dim,
            taps,
            bound: -5.0,
            norm_eps: 1e-5,
        };
        Self {
            file,
            name,
            params,
            rows,
        }
    }

    fn get(&self, part: &str) -> Option<TensorView<'a>> {
        self.file.get(&format!("{}.{part}", self.name))
    }

    /// A buffer's bytes, or none for a window of no rows.
    fn bytes(&self, part: &str) -> Vec<u8> {
        self.get(part).map_or(Vec::new(), |t| t.bytes().to_vec())
    }

    fn weights<B>(&self, backend: &B) -> DeltaWeights<B::Matrix, B>
    where
        B: Linear<Affine>,
    {
        let matrix = |name: &str| {
            let get = |part: &str| self.get(&format!("{name}.{part}"));
            let weight = get("weight").unwrap();
            let tensors = match (get("scales"), get("biases")) {
                (Some(scales), Some(biases)) => AffineTensors::Quantized {
                    shape: [weight.desc().shape[0], weight.desc().shape[1] * 8],
                    weight,
                    scales,
                    biases,
                    params: AffineParams::new(4, 64).unwrap(),
                },
                _ => AffineTensors::Dense(DenseMatrix::new(weight).unwrap().into()),
            };
            backend.matrix(&tensors).unwrap()
        };
        let buffer = |name: &str| backend.upload(&self.get(name).unwrap()).unwrap();
        DeltaWeights {
            q: matrix("q"),
            k: matrix("k"),
            v: matrix("v"),
            f_a: matrix("f_a"),
            f_b: matrix("f_b"),
            g_a: matrix("g_a"),
            g_b: matrix("g_b"),
            b: matrix("b"),
            o: matrix("o"),
            conv: buffer("conv"),
            decay: buffer("decay"),
            bias: buffer("bias"),
            norm: buffer("norm"),
        }
    }

    fn start(&self) -> Memory {
        Memory {
            window: self.bytes("window"),
            state: self.bytes("state"),
        }
    }

    fn x(&self, rows: Range<usize>) -> Vec<u8> {
        let x = self.get("x").unwrap().slice(rows).unwrap();
        x.bytes().to_vec()
    }
}

/// A sequence's window and state.
#[derive(Clone, Debug, PartialEq)]
struct Memory {
    window: Vec<u8>,
    state: Vec<u8>,
}

/// Runs sequences of rows through a layer, and returns their outputs and what they leave.
fn layer<Q, B>(
    backend: &B,
    params: &DeltaParams,
    weights: &DeltaWeights<B::Matrix, B>,
    arithmetic: &DeltaArithmetic,
    sequences: &[(Vec<u8>, Memory)],
    read: impl Fn(&B::Buffer) -> Vec<u8>,
) -> Result<(Vec<u8>, Vec<Memory>), Error>
where
    Q: QuantFormat,
    B: DeltaAttention<Q>,
{
    let row = params.hidden * params.dtype.size_bytes();
    let upload = |desc: TensorDesc, bytes: &[u8]| {
        backend
            .upload(&TensorView::new(desc, bytes).unwrap())
            .unwrap()
    };
    let memory: Vec<_> = sequences
        .iter()
        .map(|(_, memory)| {
            let window = upload(params.window(), &memory.window);
            (window, upload(params.state(), &memory.state))
        })
        .collect();
    // Destinations start with other values.
    let noise = |desc: TensorDesc| {
        let bytes = vec![0xee; desc.byte_len()];
        upload(desc, &bytes)
    };
    let mut next: Vec<_> = sequences
        .iter()
        .map(|_| (noise(params.window()), noise(params.state())))
        .collect();
    let mut states: Vec<_> = sequences
        .iter()
        .zip(&memory)
        .zip(&mut next)
        .map(|(((x, _), memory), next)| DeltaState {
            slot: 0,
            every_row: false,
            rows: x.len() / row,
            window: &memory.0,
            state: &memory.1,
            next_window: &mut next.0,
            next_state: &mut next.1,
        })
        .collect();
    let x: Vec<u8> = sequences.iter().flat_map(|(x, _)| x.clone()).collect();
    let rows = params.rows(x.len() / row);
    let mut out = noise(rows.clone());
    let x = upload(rows, &x);
    let queue = backend.new_queue()?;
    let mut batch = queue.batch();
    backend.delta_attention(
        &mut batch,
        params,
        weights,
        arithmetic,
        &x,
        &mut states,
        &mut out,
    )?;
    queue.commit(batch).wait_host()?;
    let left = next
        .iter()
        .map(|(window, state)| Memory {
            window: if params.taps == 1 {
                Vec::new()
            } else {
                read(window)
            },
            state: read(state),
        })
        .collect();
    Ok((read(&out), left))
}

fn metal(
    backend: &Backend,
    case: &Case<'_>,
    sequences: &[(Vec<u8>, Memory)],
) -> (Vec<u8>, Vec<Memory>) {
    metal_in(Profile::Replay, backend, case, sequences)
}

fn choices(profile: Profile) -> DeltaArithmetic {
    DeltaArithmetic {
        profile,
        ..DeltaArithmetic::default()
    }
}

/// The same, as `profile` rounds.
fn metal_in(
    profile: Profile,
    backend: &Backend,
    case: &Case<'_>,
    sequences: &[(Vec<u8>, Memory)],
) -> (Vec<u8>, Vec<Memory>) {
    let weights = case.weights(backend);
    let choices = choices(profile);
    layer::<Affine, _>(
        backend,
        &case.params,
        &weights,
        &choices,
        sequences,
        Buffer::to_bytes,
    )
    .unwrap()
}

#[test]
fn layers_equal_the_references_in_one_step_or_a_row_at_a_time() {
    let backend = Backend::new().unwrap();
    let file = open();
    for at in 0..CASES.len() {
        let case = Case::new(&file, at);
        let dtype = case.params.dtype;
        let (out, left) = metal(&backend, &case, &[(case.x(0..case.rows), case.start())]);
        gpu::like_mlx(case.name, &out, &case.bytes("out"), dtype);
        let name = format!("{}, window", case.name);
        same(&name, &left[0].window, &case.bytes("next_window"), dtype);
        let name = format!("{}, state", case.name);
        gpu::like_mlx(&name, &left[0].state, &case.bytes("next_state"), DType::F32);

        // Every way of splitting the rows in two steps, and one row a step.
        for at in 1..case.rows {
            let (first, middle) = metal(&backend, &case, &[(case.x(0..at), case.start())]);
            let rest = (case.x(at..case.rows), middle[0].clone());
            let (second, last) = metal(&backend, &case, &[rest]);
            assert_eq!([first, second].concat(), out, "{}, {at}", case.name);
            assert_eq!(last, left, "{}, {at}", case.name);
        }
        let mut memory = case.start();
        let mut rows = Vec::new();
        let states = case.get("states").unwrap();
        for row in 0..case.rows {
            let (out, next) = metal(&backend, &case, &[(case.x(row..row + 1), memory)]);
            rows.extend(out);
            memory = next[0].clone();
            let want = states.index(row).unwrap();
            gpu::like_mlx(case.name, &memory.state, want.bytes(), DType::F32);
        }
        assert_eq!(rows, out, "{}", case.name);
        assert_eq!(memory, left[0], "{}", case.name);
    }
}

/// Sequences of unequal length, and one without rows, whose window and state stay.
#[test]
fn sequences_do_not_change_each_other() {
    let backend = Backend::new().unwrap();
    let file = open();
    for at in 0..CASES.len() {
        let case = Case::new(&file, at);
        let (_, other) = metal(&backend, &case, &[(case.x(0..1), case.start())]);
        let sequences = [
            (case.x(0..case.rows), case.start()),
            (Vec::new(), other[0].clone()),
            (case.x(0..1), other[0].clone()),
            (Vec::new(), case.start()),
        ];
        let (out, left) = metal(&backend, &case, &sequences);
        assert_eq!(left[1], other[0], "{}", case.name);
        assert_eq!(left[3], case.start(), "{}", case.name);
        let row = out.len() / (case.rows + 1);
        for (at, range) in [(0, 0..case.rows), (2, case.rows..case.rows + 1)] {
            let (alone, memory) = metal(&backend, &case, &sequences[at..=at]);
            assert_eq!(
                alone,
                out[range.start * row..range.end * row],
                "{}",
                case.name
            );
            assert_eq!(memory[0], left[at], "{}", case.name);
        }
    }
}

#[test]
fn layers_agree_with_the_cpus() {
    let (backend, cpu) = (Backend::new().unwrap(), Cpu::new());
    let file = open();
    for at in 0..CASES.len() {
        let case = Case::new(&file, at);
        for profile in [Profile::Replay, Profile::Native] {
            // The state after every row.
            for rows in 1..=case.rows {
                let sequences = [(case.x(0..rows), case.start())];
                let (got, left) = metal_in(profile, &backend, &case, &sequences);
                let (want, kept) = layer::<Affine, _>(
                    &cpu,
                    &case.params,
                    &case.weights(&cpu),
                    &choices(profile),
                    &sequences,
                    rheon_backend_cpu::Buffer::to_bytes,
                )
                .unwrap();
                let name = format!("{}, {profile:?}, {rows}", case.name);
                close(&name, case.params.dtype, &got, &want);
                close(&name, DType::F32, &left[0].state, &kept[0].state);
            }
        }
    }
}

/// Unit vectors that aren't rounded: the state is nearer the CPU's than rounding them would allow. Rows may be split anywhere.
#[test]
fn native_layers_keep_their_unit_vectors() {
    let (backend, cpu) = (Backend::new().unwrap(), Cpu::new());
    let file = open();
    let mut differ = 0;
    for at in 0..CASES.len() {
        let case = Case::new(&file, at);
        let run = |profile, sequence| metal_in(profile, &backend, &case, &[sequence]);
        // One row, so that the recurrence is of the same things on both.
        let first = (case.x(0..1), case.start());
        let (_, left) = run(Profile::Native, first.clone());
        let (_, rounded) = run(Profile::Replay, first.clone());
        let (_, kept) = layer::<Affine, _>(
            &cpu,
            &case.params,
            &case.weights(&cpu),
            &choices(Profile::Native),
            &[first],
            rheon_backend_cpu::Buffer::to_bytes,
        )
        .unwrap();
        let far = |state: &[u8]| {
            let (got, want) = (
                floats(DType::F32, state),
                floats(DType::F32, &kept[0].state),
            );
            let far = got.iter().zip(&want).map(|(g, w)| (g - w).abs());
            far.fold(0.0_f32, f32::max)
        };
        if case.params.dtype == DType::F32 {
            assert_eq!(left, rounded, "{}", case.name);
        } else {
            let (native, rounded) = (far(&left[0].state), far(&rounded[0].state));
            assert!(4.0 * native < rounded, "{}: {native} {rounded}", case.name);
            differ += 1;
        }
        let (whole, end) = run(Profile::Native, (case.x(0..case.rows), case.start()));
        let mut memory = case.start();
        let mut rows = Vec::new();
        for row in 0..case.rows {
            let (out, next) = run(Profile::Native, (case.x(row..row + 1), memory));
            rows.extend(out);
            memory = next.into_iter().next().unwrap();
        }
        assert_eq!((rows, memory), (whole, end[0].clone()), "{}", case.name);
    }
    assert!(differ > 1);
}

#[track_caller]
fn close(name: &str, dtype: DType, got: &[u8], want: &[u8]) {
    let (got, want) = (floats(dtype, got), floats(dtype, want));
    assert_eq!(got.len(), want.len(), "{name}");
    let largest = want.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
    for (g, w) in got.iter().zip(&want) {
        assert!(
            (g - w).abs() <= largest / 32.0,
            "{name}: {g} instead of {w}"
        );
    }
}

/// Heads whose width isn't a multiple of 32 threads, against the CPU, and split like the others.
#[test]
fn any_width_works() {
    let (backend, cpu) = (Backend::new().unwrap(), Cpu::new());
    for (dim, heads, dtype) in [
        (1, 3, DType::F32),
        (20, 2, DType::BF16),
        (100, 2, DType::F32),
        (33, 1, DType::BF16),
        (200, 1, DType::F32),
    ] {
        let params = DeltaParams {
            dtype,
            hidden: 10,
            heads,
            dim,
            taps: 3,
            bound: -2.0,
            norm_eps: 1e-5,
        };
        let width = params.width();
        let values = |count: usize, step: usize, scale: f32| -> Vec<f32> {
            let values = (0..count).map(|i| u8::try_from((i * step + count) % 197).unwrap());
            values.map(|v| (f32::from(v) - 98.0) / scale).collect()
        };
        let x = as_bytes(dtype, &values(4 * 10, 29, 60.0));
        let start = Memory {
            window: as_bytes(dtype, &values(2 * 3 * width, 31, 90.0)),
            state: as_bytes(DType::F32, &values(width * dim, 37, 400.0)),
        };
        let run = |sequences: &[(Vec<u8>, Memory)]| {
            let weights = made(&backend, &params, values);
            let choices = DeltaArithmetic::default();
            layer::<Affine, _>(
                &backend,
                &params,
                &weights,
                &choices,
                sequences,
                Buffer::to_bytes,
            )
            .unwrap()
        };
        let (got, left) = run(&[(x.clone(), start.clone())]);
        let row = x.len() / 4;
        let (first, middle) = run(&[(x[..3 * row].to_vec(), start.clone())]);
        let (second, last) = run(&[(x[3 * row..].to_vec(), middle[0].clone())]);
        assert_eq!(
            ([first, second].concat(), last),
            (got.clone(), left.clone()),
            "{dim}"
        );
        let (want, kept) = layer::<Affine, _>(
            &cpu,
            &params,
            &made(&cpu, &params, values),
            &DeltaArithmetic::default(),
            &[(x, start)],
            rheon_backend_cpu::Buffer::to_bytes,
        )
        .unwrap();
        let name = format!("{dim}");
        close(&name, dtype, &got, &want);
        close(&name, DType::F32, &left[0].state, &kept[0].state);
        close(&name, dtype, &left[0].window, &kept[0].window);
    }
}

/// Unquantized weights of made-up values.
fn made<B: Linear<Affine>>(
    backend: &B,
    params: &DeltaParams,
    values: impl Fn(usize, usize, f32) -> Vec<f32>,
) -> DeltaWeights<B::Matrix, B> {
    let width = params.width();
    let matrix = |rows: usize, cols: usize, step: usize| {
        let bytes = as_bytes(params.dtype, &values(rows * cols, step, 150.0));
        let matrix = DenseMatrix::new(view(params.dtype, rows, &bytes)).unwrap();
        backend
            .matrix(&AffineTensors::Dense(matrix.into()))
            .unwrap()
    };
    let buffer = |len: usize, step: usize| {
        let bytes = as_bytes(DType::F32, &values(len, step, 120.0));
        backend.upload(&view(DType::F32, 1, &bytes)).unwrap()
    };
    DeltaWeights {
        q: matrix(width, params.hidden, 23),
        k: matrix(width, params.hidden, 19),
        v: matrix(width, params.hidden, 17),
        f_a: matrix(5, params.hidden, 13),
        f_b: matrix(width, 5, 11),
        g_a: matrix(6, params.hidden, 7),
        g_b: matrix(width, 6, 5),
        b: matrix(params.heads, params.hidden, 3),
        o: matrix(params.hidden, width, 41),
        conv: buffer(params.taps * 3 * width, 43),
        decay: buffer(params.heads, 47),
        bias: buffer(width, 53),
        norm: buffer(params.dim, 59),
    }
}

/// Each product uses the weights that it is told to.
#[test]
fn each_product_has_its_own_arithmetic() {
    let backend = Backend::new().unwrap();
    let file = open();
    let case = Case::new(&file, 1);
    let weights = case.weights(&backend);
    // Enough rows for rounded weights to show.
    let x = case.x(0..case.rows).repeat(6);
    let set: [fn(&mut DeltaArithmetic, WeightArithmetic); 9] = [
        |a, w| a.q = w,
        |a, w| a.k = w,
        |a, w| a.v = w,
        |a, w| a.f_a = w,
        |a, w| a.f_b = w,
        |a, w| a.g_a = w,
        |a, w| a.g_b = w,
        |a, w| a.b = w,
        |a, w| a.o = w,
    ];
    let mut answers = Vec::new();
    for at in 0..=set.len() {
        let mut choices = DeltaArithmetic::default();
        if let Some(set) = set.get(at) {
            set(&mut choices, Rounded);
        }
        let sequences = [(x.clone(), case.start())];
        let (out, left) = layer::<Affine, _>(
            &backend,
            &case.params,
            &weights,
            &choices,
            &sequences,
            Buffer::to_bytes,
        )
        .unwrap();
        let state = left.into_iter().next().unwrap();
        answers.push((out, state.window, state.state));
    }
    assert_eq!(DeltaArithmetic::default().q, Stored);
    let plain = answers.pop().unwrap();
    for (at, answer) in answers.iter().enumerate() {
        assert_ne!(*answer, plain, "{at}");
    }
    answers.sort();
    answers.dedup();
    assert_eq!(answers.len(), set.len());
    // Only a product that reads them changes the window.
    let windows = answers.iter().filter(|a| a.1 != plain.1).count();
    assert_eq!(windows, 3);
}

#[test]
fn calls_that_do_not_fit_are_refused() {
    let backend = Backend::new().unwrap();
    let file = open();
    let case = Case::new(&file, 0);
    let good = [(case.x(0..2), case.start()), (case.x(2..5), case.start())];
    let run = |params: &DeltaParams, weights: &DeltaWeights<_, Backend>| {
        let choices = DeltaArithmetic::default();
        layer::<Affine, _>(&backend, params, weights, &choices, &good, Buffer::to_bytes)
    };
    run(&case.params, &case.weights(&backend)).unwrap();
    let rounded = DeltaArithmetic {
        b: Rounded,
        ..DeltaArithmetic::default()
    };
    let params = DeltaParams {
        bound: -1.0,
        ..case.params
    };
    let weights = case.weights(&backend);
    layer::<Affine, _>(
        &backend,
        &params,
        &weights,
        &rounded,
        &good,
        Buffer::to_bytes,
    )
    .unwrap();

    let small = |len: usize| backend.alloc(&desc(DType::F32, 1, len)).unwrap();
    let matrix = |rows: usize, cols: usize| {
        let bytes = vec![0; rows * cols * 2];
        let matrix = DenseMatrix::new(view(DType::BF16, rows, &bytes)).unwrap();
        Linear::<Affine>::matrix(&backend, &AffineTensors::Dense(matrix.into())).unwrap()
    };
    let width = case.params.width();
    let changes: [&dyn Fn(&mut Weights); 14] = [
        &|w| w.conv = small(4 * 3 * width - 1),
        &|w| w.decay = small(2),
        &|w| w.bias = small(width + 1),
        &|w| w.norm = small(63),
        &|w| w.q = matrix(width, 39),
        &|w| w.k = matrix(width - 1, 40),
        &|w| w.v = matrix(40, width),
        &|w| w.f_a = matrix(23, 40),
        &|w| w.f_b = matrix(width, 23),
        &|w| w.g_a = matrix(25, 40),
        &|w| w.g_b = matrix(width, 25),
        &|w| w.b = matrix(4, 40),
        &|w| w.o = matrix(40, width + 1),
        &|w| w.o = matrix(width, 40),
    ];
    for (at, change) in changes.iter().enumerate() {
        let mut weights = case.weights(&backend);
        change(&mut weights);
        assert_matches!(
            run(&case.params, &weights),
            Err(Error::Shape(_) | Error::Mismatch(_)),
            "{at}"
        );
    }
    for params in [
        DeltaParams {
            taps: 0,
            ..case.params
        },
        DeltaParams {
            heads: 0,
            ..case.params
        },
    ] {
        let weights = case.weights(&backend);
        let mut batch = backend.new_queue().unwrap().batch();
        let x = backend.alloc(&params.rows(0)).unwrap();
        let mut out = backend.alloc(&params.rows(0)).unwrap();
        let got = DeltaAttention::<Affine>::delta_attention(
            &backend,
            &mut batch,
            &params,
            &weights,
            &DeltaArithmetic::default(),
            &x,
            &mut [],
            &mut out,
        );
        assert_matches!(got, Err(Error::Mismatch(_)));
    }
}

/// Rows, outputs, windows and states of another size.
#[test]
fn buffers_that_do_not_fit_are_refused() {
    let backend = Backend::new().unwrap();
    let file = open();
    let case = Case::new(&file, 0);
    let p = case.params;
    let weights = case.weights(&backend);
    // The sizes of a call, by what they are of: rows of `x`, of `out` and of the sequence, then the values of the window, the state,
    // and what comes after them.
    let (window, state) = (p.window().numel(), p.state().numel());
    let good = [3, 3, 3, window, state, window, state];
    let call = |sizes: [usize; 7]| {
        let buffer = |desc: TensorDesc| backend.alloc(&desc).unwrap();
        let values = |dtype, len| buffer(desc(dtype, 1, len));
        let memory = |at: usize, dtype| values(dtype, sizes[at]);
        let (window, state) = (memory(3, p.dtype), memory(4, DType::F32));
        let (mut next_window, mut next_state) = (memory(5, p.dtype), memory(6, DType::F32));
        let mut sequences = [DeltaState {
            slot: 0,
            every_row: false,
            rows: sizes[2],
            window: &window,
            state: &state,
            next_window: &mut next_window,
            next_state: &mut next_state,
        }];
        let mut batch = backend.new_queue().unwrap().batch();
        DeltaAttention::<Affine>::delta_attention(
            &backend,
            &mut batch,
            &p,
            &weights,
            &DeltaArithmetic::default(),
            &buffer(p.rows(sizes[0])),
            &mut sequences,
            &mut buffer(p.rows(sizes[1])),
        )
    };
    call(good).unwrap();
    for at in 0..good.len() {
        for size in [good[at] - 1, good[at] + 1] {
            let mut sizes = good;
            sizes[at] = size;
            assert_matches!(
                call(sizes),
                Err(Error::Shape(_) | Error::Mismatch(_)),
                "{at}, {size}"
            );
        }
    }
}

#[test]
fn quantized_matrices_are_not_dense_ones() {
    let backend = Backend::new().unwrap();
    let file = open();
    let wide = Case::new(&file, 1);
    let weights = wide.weights(&backend);
    let mut batch = backend.new_queue().unwrap().batch();
    let buffer = |desc: TensorDesc| backend.alloc(&desc).unwrap();
    let (window, state) = (buffer(wide.params.window()), buffer(wide.params.state()));
    let (mut next_window, mut next_state) =
        (buffer(wide.params.window()), buffer(wide.params.state()));
    let mut sequences = [DeltaState {
        slot: 0,
        every_row: false,
        rows: 1,
        window: &window,
        state: &state,
        next_window: &mut next_window,
        next_state: &mut next_state,
    }];
    let got = DeltaAttention::<Dense>::delta_attention(
        &backend,
        &mut batch,
        &wide.params,
        &weights,
        &DeltaArithmetic::default(),
        &buffer(wide.params.rows(1)),
        &mut sequences,
        &mut buffer(wide.params.rows(1)),
    );
    assert_matches!(got, Err(Error::Unsupported(_)));
}

/// The layers whose matrices are all unquantized, through the format that claims to be exact.
#[test]
fn dense_layers_are_exact() {
    fn run<B: ExactDeltaAttention<Dense>>(
        backend: &B,
        case: &Case<'_>,
        weights: &DeltaWeights<B::Matrix, B>,
        sequence: (Vec<u8>, Memory),
        read: impl Fn(&B::Buffer) -> Vec<u8>,
    ) -> (Vec<u8>, Memory) {
        let choices = DeltaArithmetic::default();
        let sequences = [sequence];
        let done = layer::<Dense, _>(backend, &case.params, weights, &choices, &sequences, read);
        let (out, mut left) = done.unwrap();
        (out, left.pop().unwrap())
    }
    let backend = Backend::new().unwrap();
    let file = open();
    for at in (0..CASES.len()).filter(|at| *at != 1) {
        let case = Case::new(&file, at);
        let weights = case.weights(&backend);
        let (mut rows, mut memory) = (Vec::new(), case.start());
        for row in 0..case.rows {
            let sequence = (case.x(row..row + 1), memory);
            let (out, next) = run(&backend, &case, &weights, sequence, Buffer::to_bytes);
            rows.extend(out);
            memory = next;
        }
        let sequence = (case.x(0..case.rows), case.start());
        let (out, left) = run(&backend, &case, &weights, sequence, Buffer::to_bytes);
        assert_eq!((rows, memory), (out.clone(), left), "{}", case.name);
        gpu::like_mlx(case.name, &out, &case.bytes("out"), case.params.dtype);
    }
}

/// Sizes whose products overflow are errors.
#[test]
fn sizes_that_overflow_are_refused() {
    let backend = Backend::new().unwrap();
    let file = open();
    let case = Case::new(&file, 0);
    let weights = case.weights(&backend);
    let half = usize::MAX / 2;
    for params in [
        DeltaParams {
            dim: half,
            ..case.params
        },
        DeltaParams {
            heads: half,
            ..case.params
        },
    ] {
        let mut batch = backend.new_queue().unwrap().batch();
        let x = backend.alloc(&case.params.rows(1)).unwrap();
        let mut out = backend.alloc(&case.params.rows(1)).unwrap();
        let got = DeltaAttention::<Affine>::delta_attention(
            &backend,
            &mut batch,
            &params,
            &weights,
            &DeltaArithmetic::default(),
            &x,
            &mut [],
            &mut out,
        );
        assert_matches!(got, Err(Error::Mismatch(_)));
    }
}
