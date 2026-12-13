//! Gated delta attention and partial rotation (Qwen3.5's) against their authors' public code, and the replay of MLX's at the model's
//! key width. `fixtures/generate_gated.py` and `fixtures/generate_gated_mlx.py` record those.

mod common;

use common::{Case, NAMED_TYPES, bits, close, empty, read, run};
use rheon_backend_cpu::{Backend, Buffer, Matrix};
use rheon_core::{DType, Dense, DenseMatrix, Profile, TensorDesc, TensorView};
use rheon_layers::{
    attn::{Channels, Frequencies, Pairs, Rotate as _, RotateParams, Scaling, Span},
    base::Linear,
    ssm::{
        DeltaState, GatedDelta, GatedDeltaArithmetic, GatedDeltaParams, GatedDeltaWeights,
        OutputGate,
    },
};

const HIDDEN: usize = 64;

/// A case with `value_heads` heads of values, two of keys, in type `t`.
fn recorded(value_heads: usize, t: (&str, DType)) -> (Case, GatedDeltaParams) {
    recorded_with(value_heads, t, OutputGate::Silu)
}

/// The same, of the layer whose output gate is `gate`: Qwen3.5's or Qwen4's.
fn recorded_with(
    value_heads: usize,
    t: (&str, DType),
    gate: OutputGate,
) -> (Case, GatedDeltaParams) {
    let family = match gate {
        OutputGate::Silu => "heads",
        OutputGate::Sigmoid => "sigmoid",
    };
    let case = common::case("reference_gated", &format!("{family}{value_heads}"), t);
    let params = GatedDeltaParams {
        dtype: t.1,
        hidden: HIDDEN,
        key_heads: 2,
        value_heads,
        key_dim: 16,
        value_dim: 16,
        taps: 4,
        norm_eps: 1e-6,
        gate,
    };
    (case, params)
}

fn weights(case: &Case, p: &GatedDeltaParams) -> GatedDeltaWeights<Matrix, Backend> {
    let m = |name, rows: usize, cols: usize| {
        let desc = TensorDesc::new(p.dtype, [rows, cols]);
        let bytes = common::buffer(p.dtype, &case.floats(name)).to_bytes();
        let view = TensorView::new(desc, &bytes).unwrap();
        Linear::<Dense>::matrix(&Backend::new(), &DenseMatrix::new(view).unwrap().into()).unwrap()
    };
    GatedDeltaWeights {
        qkv: m("qkv", p.channels(), HIDDEN),
        z: m("z", p.values(), HIDDEN),
        b: m("b", p.value_heads, HIDDEN),
        a: m("a", p.value_heads, HIDDEN),
        o: m("o", HIDDEN, p.values()),
        conv: case.buffer(&Backend::new(), "conv"),
        decay: case.buffer(&Backend::new(), "decay"),
        bias: case.buffer(&Backend::new(), "bias"),
        norm: case.buffer(&Backend::new(), "norm"),
    }
}

/// A sequence's part of a call: its rows, the window and state it goes on from and the slot of them, and whether it keeps every
/// row's.
struct Part<'a> {
    rows: usize,
    memory: &'a (Buffer, Buffer),
    slot: usize,
    every_row: bool,
}

/// Runs `x`, the parts' rows in order, in one call, rounding as the authors' code does; returns the output and each part's next window
/// and state.
fn call(
    p: &GatedDeltaParams,
    w: &GatedDeltaWeights<Matrix, Backend>,
    parts: &[Part<'_>],
    x: &[f32],
) -> (Vec<f32>, Vec<(Buffer, Buffer)>) {
    call_as(Profile::Native, p, w, parts, x)
}

/// The same, rounding as `profile` says.
fn call_as(
    profile: Profile,
    p: &GatedDeltaParams,
    w: &GatedDeltaWeights<Matrix, Backend>,
    parts: &[Part<'_>],
    x: &[f32],
) -> (Vec<f32>, Vec<(Buffer, Buffer)>) {
    let rows = x.len() / HIDDEN;
    let slots = |part: &Part<'_>| if part.every_row { part.rows } else { 1 };
    let sized =
        |n: usize, desc: TensorDesc| empty(&TensorDesc::new(desc.dtype, [n * desc.numel()]));
    let mut next: Vec<_> = (parts.iter())
        .map(|part| {
            (
                sized(slots(part), p.window()),
                sized(slots(part), p.state()),
            )
        })
        .collect();
    let mut out = empty(&p.rows(rows));
    let x = common::buffer(p.dtype, x);
    run(|b, batch| {
        let mut sequences: Vec<_> = (parts.iter().zip(&mut next))
            .map(|(part, (window, state))| DeltaState {
                rows: part.rows,
                window: &part.memory.0,
                state: &part.memory.1,
                slot: part.slot,
                next_window: window,
                next_state: state,
                every_row: part.every_row,
            })
            .collect();
        let arithmetic = GatedDeltaArithmetic {
            profile,
            ..Default::default()
        };
        GatedDelta::<Dense>::gated_delta(b, batch, p, w, &arithmetic, &x, &mut sequences, &mut out)
    });
    (read(p.dtype, &out), next)
}

/// Runs the rows of `x` after `memory`, as one sequence.
fn step(
    p: &GatedDeltaParams,
    w: &GatedDeltaWeights<Matrix, Backend>,
    memory: &(Buffer, Buffer),
    x: &[f32],
) -> (Vec<f32>, (Buffer, Buffer)) {
    let part = Part {
        rows: x.len() / HIDDEN,
        memory,
        slot: 0,
        every_row: false,
    };
    let (out, mut next) = call(p, w, &[part], x);
    (out, next.remove(0))
}

fn start(p: &GatedDeltaParams) -> (Buffer, Buffer) {
    (empty(&p.window()), empty(&p.state()))
}

#[test]
fn gated_delta_attention_follows_its_authors_code() {
    for (value_heads, t) in [4, 8].into_iter().flat_map(|h| NAMED_TYPES.map(|t| (h, t))) {
        let (case, p) = recorded(value_heads, t);
        let w = weights(&case, &p);
        let (out, (_, state)) = step(&p, &w, &start(&p), &case.floats("x"));
        // In bf16 the authors' products and ours add in other orders.
        let limit = if t.1 == DType::F32 { 1e-5 } else { 1.0 / 512.0 };
        close(&out, &case.floats("out"), limit);
        close(&read(DType::F32, &state), &case.floats("state"), limit);
    }
}

#[test]
fn an_output_gate_of_a_sigmoid_follows_its_authors_code() {
    for t in NAMED_TYPES {
        let (case, p) = recorded_with(4, t, OutputGate::Sigmoid);
        let w = weights(&case, &p);
        let (out, _) = step(&p, &w, &start(&p), &case.floats("x"));
        let limit = if t.1 == DType::F32 { 1e-5 } else { 1.0 / 512.0 };
        close(&out, &case.floats("out"), limit);
        // Silu's isn't that: some gates are of a `z` below zero.
        let silu = GatedDeltaParams {
            gate: OutputGate::Silu,
            ..p
        };
        let (other, _) = step(&silu, &w, &start(&p), &case.floats("x"));
        assert!(
            other.iter().zip(&out).any(|(a, b)| (a - b).abs() > 0.01),
            "{t:?}"
        );
    }
}

#[test]
fn gated_delta_attention_does_not_depend_on_how_rows_are_split_or_grouped() {
    for t in NAMED_TYPES {
        let (case, p) = recorded(8, t);
        let w = weights(&case, &p);
        let x = case.floats("x");
        let (whole, (window, state)) = step(&p, &w, &start(&p), &x);
        let bytes = |pair: &(Buffer, Buffer)| (pair.0.to_bytes(), pair.1.to_bytes());

        // Cut unevenly: the same output, window and state, bit for bit.
        let (first, between) = step(&p, &w, &start(&p), &x[..3 * HIDDEN]);
        let (rest, after) = step(&p, &w, &between, &x[3 * HIDDEN..]);
        assert_eq!(bits(&[first, rest].concat()), bits(&whole));
        assert_eq!(bytes(&after), bytes(&(window, state)));

        // Every row's window and state kept, and the rest run on from the third row's slot.
        let fresh = start(&p);
        let kept = Part {
            rows: 7,
            memory: &fresh,
            slot: 0,
            every_row: true,
        };
        let (_, every) = call(&p, &w, &[kept], &x);
        let from = Part {
            rows: 4,
            memory: &every[0],
            slot: 2,
            every_row: false,
        };
        let (rest, _) = call(&p, &w, &[from], &x[3 * HIDDEN..]);
        assert_eq!(bits(&rest), bits(&whole[3 * HIDDEN..]));

        // Two sequences in one call keep apart: each as if alone.
        let two = [3, 4].map(|rows| Part {
            rows,
            memory: &fresh,
            slot: 0,
            every_row: false,
        });
        let (both, _) = call(&p, &w, &two, &x);
        let (second, _) = step(&p, &w, &start(&p), &x[3 * HIDDEN..]);
        assert_eq!(bits(&both[..3 * HIDDEN]), bits(&whole[..3 * HIDDEN]));
        assert_eq!(bits(&both[3 * HIDDEN..]), bits(&second));
    }
}

#[test]
fn partial_rotation_follows_its_authors_code() {
    let case = common::case("reference_gated", "rotary", ("float32", DType::F32));
    let params = RotateParams {
        dtype: DType::F32,
        heads: 2,
        dim: 16,
        rotated: 4,
        stride: 1,
        channels: Channels::First,
        pairs: Pairs::Halves,
    };
    let frequencies = Frequencies {
        dim: 4,
        theta: 1e7,
        scaling: Scaling::None,
    };
    let frequencies = common::buffer(DType::F32, &frequencies.table());
    let x = case.buffer(&Backend::new(), "x");
    let mut out = empty(&TensorDesc::new(DType::F32, [3, 32]));
    let spans = [Span { start: 5, rows: 3 }];
    run(|b, batch| b.rotate(batch, &params, &frequencies, &spans, &x, &mut out));
    close(&read(DType::F32, &out), &case.floats("out"), 1e-6);
}

#[test]
fn gated_delta_attention_replays_mlx_at_the_models_key_width() {
    let case = common::case("reference_gated_mlx", "heads4", ("bfloat16", DType::BF16));
    let p = GatedDeltaParams {
        dtype: DType::BF16,
        hidden: HIDDEN,
        key_heads: 2,
        value_heads: 4,
        key_dim: 128,
        value_dim: 128,
        taps: 4,
        norm_eps: 1e-6,
        gate: OutputGate::Silu,
    };
    let w = weights(&case, &p);
    let x = case.floats("x");
    let part = Part {
        rows: x.len() / HIDDEN,
        memory: &start(&p),
        slot: 0,
        every_row: false,
    };
    let (out, _) = call_as(Profile::Replay, &p, &w, &[part], &x);
    // The fixture runs mlx-lm's layer in training mode: its generic recurrence, not its kernel. MLX's GPU and CPU differ by about
    // 1/500 there: their products sum in other orders, and so do ours.
    close(&out, &case.floats("out"), 1.0 / 256.0);
}
