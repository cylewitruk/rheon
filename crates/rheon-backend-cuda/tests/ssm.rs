//! Delta attention and gated delta attention against the CPU backend; and rows that don't depend on how they are split, or on the
//! other sequences of a call, on the device.

use rheon_core::{
    Backend, Completion as _, DType, Dense, Error, Profile, Queue as _, ReadBack, TensorDesc,
};
use rheon_layers::ssm::{
    DeltaArithmetic, DeltaAttention, DeltaParams, DeltaState, DeltaWeights, GatedDelta,
    GatedDeltaArithmetic, GatedDeltaParams, GatedDeltaWeights, OutputGate,
};
use rheon_testing::{
    device::{self, noise, read_bytes as read, seeded_matrix as matrix, upload_bytes, weights},
    values::{bytes, close_to_largest as close, floats, pattern},
};

type Cpu = rheon_backend_cpu::Backend;
type Cuda = rheon_backend_cuda::Backend;

/// A layer of either kind, and its weights.
enum Layer<B: Backend + rheon_layers::base::Linear<Dense>> {
    Delta(DeltaParams, DeltaWeights<B::Matrix, B>),
    Gated(GatedDeltaParams, GatedDeltaWeights<B::Matrix, B>),
}

trait Layers: DeltaAttention<Dense> + GatedDelta<Dense> + ReadBack {}

impl<B: DeltaAttention<Dense> + GatedDelta<Dense> + ReadBack> Layers for B {}

fn delta(dtype: DType) -> DeltaParams {
    DeltaParams {
        dtype,
        hidden: 12,
        heads: 2,
        dim: 5,
        taps: 4,
        bound: -5.0,
        norm_eps: 1e-5,
    }
}

fn gated(dtype: DType, gate: OutputGate) -> GatedDeltaParams {
    GatedDeltaParams {
        dtype,
        hidden: 12,
        key_heads: 2,
        value_heads: 4,
        key_dim: 3,
        value_dim: 5,
        taps: 4,
        norm_eps: 1e-6,
        gate,
    }
}

impl<B: Layers> Layer<B> {
    fn delta(backend: &B, p: DeltaParams) -> Self {
        let (t, width) = (p.dtype, p.width());
        let weights = DeltaWeights {
            q: matrix(backend, t, [width, p.hidden], 23),
            k: matrix(backend, t, [width, p.hidden], 19),
            v: matrix(backend, t, [width, p.hidden], 17),
            f_a: matrix(backend, t, [5, p.hidden], 13),
            f_b: matrix(backend, t, [width, 5], 11),
            g_a: matrix(backend, t, [6, p.hidden], 7),
            g_b: matrix(backend, t, [width, 6], 5),
            b: matrix(backend, t, [p.heads, p.hidden], 3),
            o: matrix(backend, t, [p.hidden, width], 41),
            conv: weights(backend, p.taps * 3 * width, 43),
            decay: weights(backend, p.heads, 47),
            bias: weights(backend, width, 53),
            norm: weights(backend, p.dim, 59),
        };
        Self::Delta(p, weights)
    }

    fn gated(backend: &B, p: GatedDeltaParams, zero_gate: bool) -> Self {
        let t = p.dtype;
        let weights = GatedDeltaWeights {
            qkv: matrix(backend, t, [p.channels(), p.hidden], 23),
            z: if zero_gate {
                device::matrix(
                    backend,
                    t,
                    [p.values(), p.hidden],
                    &vec![0.0; p.values() * p.hidden],
                )
            } else {
                matrix(backend, t, [p.values(), p.hidden], 19)
            },
            b: matrix(backend, t, [p.value_heads, p.hidden], 17),
            a: matrix(backend, t, [p.value_heads, p.hidden], 13),
            o: matrix(backend, t, [p.hidden, p.values()], 41),
            conv: weights(backend, p.taps * p.channels(), 43),
            decay: weights(backend, p.value_heads, 47),
            bias: weights(backend, p.value_heads, 53),
            norm: weights(backend, p.value_dim, 59),
        };
        Self::Gated(p, weights)
    }

    fn descs(&self) -> (DType, usize, TensorDesc, TensorDesc) {
        match self {
            Self::Delta(p, _) => (p.dtype, p.hidden, p.window(), p.state()),
            Self::Gated(p, _) => (p.dtype, p.hidden, p.window(), p.state()),
        }
    }

    fn record(
        &self,
        backend: &B,
        batch: &mut B::Batch,
        profile: Profile,
        x: &B::Buffer,
        states: &mut [DeltaState<'_, B>],
        out: &mut B::Buffer,
    ) -> Result<(), Error> {
        match self {
            Self::Delta(p, w) => {
                let a = DeltaArithmetic {
                    profile,
                    ..DeltaArithmetic::default()
                };
                DeltaAttention::<Dense>::delta_attention(backend, batch, p, w, &a, x, states, out)
            }
            Self::Gated(p, w) => {
                let a = GatedDeltaArithmetic {
                    profile,
                    ..GatedDeltaArithmetic::default()
                };
                GatedDelta::<Dense>::gated_delta(backend, batch, p, w, &a, x, states, out)
            }
        }
    }
}

/// A sequence's window and state.
#[derive(Clone, Debug, PartialEq)]
struct Memory {
    window: Vec<u8>,
    state: Vec<u8>,
}

/// Rows `rows` of a long made-up input.
fn input(dtype: DType, rows: std::ops::Range<usize>) -> Vec<u8> {
    let values = pattern(rows.end * 12, 5);
    bytes(dtype, &values[rows.start * 12..])
}

/// Runs a call of sequences, each its rows and the memory it starts from, in a slot beside a slot of noise, and returns the output
/// and each sequence's memory in each slot it writes: after each row if `every_row`, else after the last.
fn layer<B: Layers>(
    backend: &B,
    layer: &Layer<B>,
    sequences: &[(std::ops::Range<usize>, Memory)],
    every_row: bool,
) -> (Vec<u8>, Vec<Vec<Memory>>) {
    let (dtype, hidden, window, state) = layer.descs();
    let lens = [window.byte_len(), state.byte_len()];
    let memory: Vec<_> = sequences
        .iter()
        .map(|(_, m)| {
            // In slot 1 of 2.
            let slotted = |len: usize, bytes: &[u8]| {
                upload_bytes(backend, &[vec![0xee; len], bytes.to_vec()].concat())
            };
            (slotted(lens[0], &m.window), slotted(lens[1], &m.state))
        })
        .collect();
    let mut next: Vec<_> = sequences
        .iter()
        .map(|(rows, _)| {
            let slots = if every_row { rows.len() } else { 1 };
            lens.map(|len| noise(backend, (slots * len).max(1)))
        })
        .collect();
    let mut states: Vec<_> = sequences
        .iter()
        .zip(&memory)
        .zip(&mut next)
        .map(
            |(((rows, _), (window, state)), [next_window, next_state])| DeltaState {
                rows: rows.len(),
                window,
                state,
                slot: 1,
                next_window,
                next_state,
                every_row,
            },
        )
        .collect();
    let x: Vec<u8> = sequences
        .iter()
        .flat_map(|(rows, _)| input(dtype, rows.clone()))
        .collect();
    let rows = x.len() / (hidden * dtype.size_bytes());
    let x = upload_bytes(backend, &x);
    let mut out = noise(backend, rows * hidden * dtype.size_bytes());
    let queue = backend.new_queue().unwrap();
    let mut batch = queue.batch();
    layer
        .record(
            backend,
            &mut batch,
            Profile::Native,
            &x,
            &mut states,
            &mut out,
        )
        .unwrap();
    queue.commit(batch).wait_host().unwrap();
    drop(states);
    let left = next
        .iter()
        .zip(sequences)
        .map(|([window, state], (rows, _))| {
            let (window, state) = (read(backend, window), read(backend, state));
            let slots = if every_row { rows.len() } else { 1 };
            (0..slots)
                .map(|slot| Memory {
                    window: window[slot * lens[0]..][..lens[0]].to_vec(),
                    state: state[slot * lens[1]..][..lens[1]].to_vec(),
                })
                .collect()
        })
        .collect();
    (read(backend, &out), left)
}

/// The memory a sequence starts with.
fn empty<B: Layers>(layer: &Layer<B>) -> Memory {
    let (_, _, window, state) = layer.descs();
    Memory {
        window: vec![0; window.byte_len()],
        state: vec![0; state.byte_len()],
    }
}

/// Outputs of steps of `sizes` rows one after another, and the memory they leave.
fn steps_of<B: Layers>(
    backend: &B,
    l: &Layer<B>,
    sizes: &[usize],
    every_row: bool,
) -> (Vec<u8>, Memory) {
    let (mut memory, mut all, mut at) = (empty(l), Vec::new(), 0);
    for &rows in sizes {
        let (out, mut left) = layer(backend, l, &[(at..at + rows, memory)], every_row);
        all.extend(out);
        memory = left.pop().unwrap().pop().unwrap();
        at += rows;
    }
    (all, memory)
}

const DTYPES: [DType; 2] = [DType::F32, DType::BF16];

/// Both recurrent layers, including each output gate with signed projections.
fn layers<B: Layers>(backend: &B, dtype: DType) -> [Layer<B>; 3] {
    [
        Layer::delta(backend, delta(dtype)),
        Layer::gated(backend, gated(dtype, OutputGate::Silu), false),
        Layer::gated(backend, gated(dtype, OutputGate::Sigmoid), false),
    ]
}

#[test]
#[ignore = "needs a CUDA device"]
fn recurrent_layers_agree_with_the_cpus() {
    let (cuda, cpu) = (Cuda::new().unwrap(), Cpu::new());
    for dtype in DTYPES {
        for (on_device, on_cpu) in layers(&cuda, dtype).iter().zip(&layers(&cpu, dtype)) {
            let (got, memory) = steps_of(&cuda, on_device, &[6, 1, 4], false);
            let (want, kept) = steps_of(&cpu, on_cpu, &[6, 1, 4], false);
            let what = format!("{dtype:?}, {:?}", on_device.descs().3);
            close(&what, dtype, &got, &want);
            close(&what, dtype, &memory.window, &kept.window);
            close(&what, DType::F32, &memory.state, &kept.state);
        }
    }
}

/// At zero, SiLU clears the row while sigmoid keeps half the normalized values.
#[test]
#[ignore = "needs a CUDA device"]
fn zero_gate_distinguishes_sigmoid_from_silu() {
    let (cuda, cpu) = (Cuda::new().unwrap(), Cpu::new());
    for dtype in DTYPES {
        for gate in [OutputGate::Silu, OutputGate::Sigmoid] {
            let on_cpu = Layer::gated(&cpu, gated(dtype, gate), true);
            let on_device = Layer::gated(&cuda, gated(dtype, gate), true);
            let (want, _) = steps_of(&cpu, &on_cpu, &[4], false);
            let (got, _) = steps_of(&cuda, &on_device, &[3, 1], false);

            let nonzero = floats(dtype, &want).iter().any(|&v| v != 0.0);
            assert_eq!(nonzero, gate == OutputGate::Sigmoid);
            close(&format!("{dtype:?} {gate:?} at zero"), dtype, &got, &want);
        }
    }
}

/// The same bytes in one step, a row at a time, with memory after every row, and beside another sequence.
#[test]
#[ignore = "needs a CUDA device"]
fn recurrent_rows_do_not_depend_on_how_they_are_split() {
    let cuda = Cuda::new().unwrap();
    for dtype in DTYPES {
        for l in layers(&cuda, dtype) {
            let what = format!("{dtype:?}, {:?}", l.descs().3);
            let (whole, memory) = steps_of(&cuda, &l, &[9], false);
            for (sizes, every_row) in [
                (&[1; 9][..], false),
                (&[4, 5], false),
                (&[9], true),
                (&[2, 7], true),
            ] {
                let (split, left) = steps_of(&cuda, &l, sizes, every_row);
                assert_eq!(split, whole, "{what}, {sizes:?}, {every_row}");
                assert_eq!(left, memory, "{what}, {sizes:?}, {every_row}");
            }
            let row = whole.len() / 9;
            // Every slot is the memory after its prefix, and a step from a middle one goes on as the whole.
            let (_, mut slots) = layer(&cuda, &l, &[(0..9, empty(&l))], true);
            let slots = slots.pop().unwrap();
            for (at, slot) in slots.iter().enumerate() {
                assert_eq!(
                    *slot,
                    steps_of(&cuda, &l, &[at + 1], false).1,
                    "{what}, slot {at}"
                );
            }
            let (rest, _) = layer(&cuda, &l, &[(4..9, slots[3].clone())], false);
            assert_eq!(rest[..], whole[4 * row..], "{what}, from slot 3");
            let (pair, _) = layer(&cuda, &l, &[(0..3, empty(&l)), (0..9, empty(&l))], false);
            assert_eq!(pair[..3 * row], whole[..3 * row], "{what}");
            assert_eq!(pair[3 * row..], whole, "{what}");
        }
    }
}

#[test]
#[ignore = "needs a CUDA device"]
fn recurrent_layers_that_replay_are_refused() {
    let cuda = Cuda::new().unwrap();
    for l in layers(&cuda, DType::F32) {
        let (_, _, window, state) = l.descs();
        let lens = [window.byte_len(), state.byte_len()];
        let (x, mut out) = (noise(&cuda, 12 * 4), noise(&cuda, 12 * 4));
        let [window, state] = lens.map(|len| noise(&cuda, len));
        let [mut next_window, mut next_state] = lens.map(|len| noise(&cuda, len));
        let mut states = [DeltaState {
            rows: 1,
            window: &window,
            state: &state,
            slot: 0,
            next_window: &mut next_window,
            next_state: &mut next_state,
            every_row: false,
        }];
        let queue = cuda.new_queue().unwrap();
        let mut batch = queue.batch();
        let refused = l.record(
            &cuda,
            &mut batch,
            Profile::Replay,
            &x,
            &mut states,
            &mut out,
        );
        std::assert_matches!(refused, Err(Error::Unsupported(_)));
    }
}
