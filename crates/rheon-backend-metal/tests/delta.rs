//! Gated delta attention against the CPU's, and against itself.

#![cfg(target_os = "macos")]

use rheon_backend_cpu::Backend as Cpu;
use rheon_core::{DType, Dense, DenseMatrix, Profile, TensorDesc, TensorView, WeightArithmetic};
use rheon_layers::{
    base::Linear,
    ssm::{
        DeltaState, GatedDelta, GatedDeltaArithmetic, GatedDeltaParams, GatedDeltaWeights,
        OutputGate,
    },
};
use rheon_testing::{
    device::{run, shaped as upload},
    values::{around as values, bytes, floats, near_largest as near},
};

use both::{Read, metal};

mod both;

const TYPES: [DType; 2] = [DType::F32, DType::BF16];

/// A sequence's rows, the slot of its window and state, and whether it keeps them after every row.
#[derive(Clone, Copy, Debug)]
struct Part {
    rows: usize,
    slot: usize,
    every_row: bool,
}

#[expect(clippy::cast_precision_loss, reason = "small sizes")]
fn matrix<B: Linear<Dense>>(
    backend: &B,
    dtype: DType,
    [rows, cols]: [usize; 2],
    seed: usize,
) -> B::Matrix {
    let bytes = bytes(
        dtype,
        &values(rows * cols, seed, 2.0 / (cols as f32).sqrt()),
    );
    let view = TensorView::new(TensorDesc::new(dtype, [rows, cols]), &bytes).unwrap();
    backend
        .matrix(&DenseMatrix::new(view).unwrap().into())
        .unwrap()
}

/// Weights; with `tail`, decay inputs of zero, an offset of −20 and `A_log` of 20, so that the softplus is deep in its tail.
fn weights<B: Linear<Dense>>(
    backend: &B,
    p: &GatedDeltaParams,
    tail: bool,
) -> GatedDeltaWeights<B::Matrix, B> {
    let t = p.dtype;
    let heads = p.value_heads;
    let (decay, bias) = if tail {
        (vec![20.0; heads], vec![-20.0; heads])
    } else {
        (values(heads, 7, 1.0), values(heads, 8, 1.0))
    };
    let a = if tail {
        let bytes = bytes(t, &vec![0.0; heads * p.hidden]);
        let view = TensorView::new(TensorDesc::new(t, [heads, p.hidden]), &bytes).unwrap();
        backend
            .matrix(&DenseMatrix::new(view).unwrap().into())
            .unwrap()
    } else {
        matrix(backend, t, [heads, p.hidden], 4)
    };
    GatedDeltaWeights {
        qkv: matrix(backend, t, [p.channels(), p.hidden], 1),
        z: matrix(backend, t, [p.values(), p.hidden], 2),
        b: matrix(backend, t, [p.value_heads, p.hidden], 3),
        a,
        o: matrix(backend, t, [p.hidden, p.values()], 5),
        conv: upload(
            backend,
            DType::F32,
            &[p.taps, p.channels()],
            &values(p.taps * p.channels(), 6, 0.6),
        ),
        decay: upload(backend, DType::F32, &[heads], &decay),
        bias: upload(backend, DType::F32, &[heads], &bias),
        norm: upload(
            backend,
            DType::F32,
            &[p.value_dim],
            &values(p.value_dim, 9, 0.5)
                .iter()
                .map(|w| 1.0 + w)
                .collect::<Vec<_>>(),
        ),
    }
}

/// The outputs, then each part's next windows and states.
type Made = (Vec<u8>, Vec<(Vec<u8>, Vec<u8>)>);

fn layer<B: Read + GatedDelta<Dense>>(
    backend: &B,
    p: &GatedDeltaParams,
    profile: Profile,
    parts: &[Part],
    x: &[f32],
) -> Made {
    layer_of(backend, p, profile, parts, x, false)
}

/// As [`layer`], with the weights of the softplus's tail if `tail`.
fn layer_of<B: Read + GatedDelta<Dense>>(
    backend: &B,
    p: &GatedDeltaParams,
    profile: Profile,
    parts: &[Part],
    x: &[f32],
    tail: bool,
) -> Made {
    let w = weights(backend, p, tail);
    let rows: usize = parts.iter().map(|part| part.rows).sum();
    let (window, state) = (p.window(), p.state());
    let kept = |i: usize| {
        let windows = upload(
            backend,
            p.dtype,
            &[3, window.numel()],
            &values(3 * window.numel(), 20 + i, 1.0),
        );
        let states = upload(
            backend,
            DType::F32,
            &[3, state.numel()],
            &values(3 * state.numel(), 30 + i, 0.3),
        );
        (windows, states)
    };
    let held: Vec<_> = (0..parts.len()).map(kept).collect();
    let slots = |part: &Part| if part.every_row { part.rows } else { 1 };
    let mut next: Vec<(B::Buffer, B::Buffer)> = parts
        .iter()
        .map(|part| {
            let s = slots(part).max(1);
            (
                backend
                    .alloc(&TensorDesc::new(p.dtype, [s, window.numel()]))
                    .unwrap(),
                backend
                    .alloc(&TensorDesc::new(DType::F32, [s, state.numel()]))
                    .unwrap(),
            )
        })
        .collect();
    let x = upload(backend, p.dtype, &[rows, p.hidden], x);
    let mut out = backend.alloc(&p.rows(rows)).unwrap();
    let arithmetic = GatedDeltaArithmetic {
        profile,
        qkv: WeightArithmetic::Stored,
        z: WeightArithmetic::Stored,
        b: WeightArithmetic::Stored,
        a: WeightArithmetic::Stored,
        o: WeightArithmetic::Stored,
    };
    run(backend, |batch| {
        let mut sequences: Vec<DeltaState<'_, B>> = parts
            .iter()
            .zip(&held)
            .zip(next.iter_mut())
            .map(
                |((part, (window, state)), (next_window, next_state))| DeltaState {
                    rows: part.rows,
                    window,
                    state,
                    slot: part.slot,
                    next_window,
                    next_state,
                    every_row: part.every_row,
                },
            )
            .collect();
        backend.gated_delta(batch, p, &w, &arithmetic, &x, &mut sequences, &mut out)
    })
    .unwrap();
    let kept = parts.iter().zip(&next).map(|(part, (window, state))| {
        let s = slots(part);
        let [w, st] = [B::read(window), B::read(state)];
        (
            w[..s * window_bytes(p)].to_vec(),
            st[..s * p.state().numel() * 4].to_vec(),
        )
    });
    (B::read(&out), kept.collect())
}

fn window_bytes(p: &GatedDeltaParams) -> usize {
    p.window().numel() * p.dtype.size_bytes()
}

const PARTS: [Part; 3] = [
    Part {
        rows: 4,
        slot: 1,
        every_row: false,
    },
    Part {
        rows: 3,
        slot: 0,
        every_row: true,
    },
    Part {
        rows: 1,
        slot: 2,
        every_row: false,
    },
];

fn params(
    dtype: DType,
    [hidden, key_heads, value_heads, key_dim, value_dim]: [usize; 5],
    gate: OutputGate,
) -> GatedDeltaParams {
    GatedDeltaParams {
        dtype,
        hidden,
        key_heads,
        value_heads,
        key_dim,
        value_dim,
        taps: 4,
        norm_eps: 1e-6,
        gate,
    }
}

#[test]
fn gated_delta_agrees_with_the_cpus() {
    let (cpu, metal) = (Cpu::new(), metal());
    for dtype in TYPES {
        // Qwen3.5's made-up test model, uneven heads, and the 35B's widths.
        for (sizes, gate) in [
            ([64, 2, 4, 32, 32], OutputGate::Silu),
            ([96, 1, 3, 40, 24], OutputGate::Sigmoid),
            ([2048, 16, 32, 128, 128], OutputGate::Silu),
        ] {
            for profile in [Profile::Native, Profile::Replay] {
                let p = params(dtype, sizes, gate);
                let rows: usize = PARTS.iter().map(|part| part.rows).sum();
                let x = values(rows * p.hidden, 3, 2.0);
                let name = format!("{dtype:?}, {sizes:?}, {gate:?}, {profile:?}");
                let ((got, got_kept), (want, want_kept)) = (
                    layer(&metal, &p, profile, &PARTS, &x),
                    layer(&cpu, &p, profile, &PARTS, &x),
                );
                let limit = if dtype == DType::F32 {
                    1e-5
                } else {
                    1.0 / 128.0
                };
                near(
                    &format!("{name}: out"),
                    &floats(dtype, &got),
                    &floats(dtype, &want),
                    limit,
                );
                for (i, ((gw, gs), (ww, ws))) in got_kept.iter().zip(&want_kept).enumerate() {
                    near(
                        &format!("{name}: window {i}"),
                        &floats(dtype, gw),
                        &floats(dtype, ww),
                        limit,
                    );
                    near(
                        &format!("{name}: state {i}"),
                        &floats(DType::F32, gs),
                        &floats(DType::F32, ws),
                        limit,
                    );
                }
            }
        }
    }
}

#[test]
fn steps_cut_anywhere_give_the_same_bytes() {
    let metal = metal();
    let p = params(DType::BF16, [64, 2, 4, 32, 32], OutputGate::Silu);
    let x = values(6 * 64, 5, 2.0);
    // One sequence alone, and beside another: its bytes don't change.
    let (alone, alone_kept) = layer(
        &metal,
        &p,
        Profile::Native,
        &[Part {
            rows: 6,
            slot: 0,
            every_row: true,
        }],
        &x,
    );
    let other = values(2 * 64, 9, 2.0);
    let both = [x.clone(), other].concat();
    let parts = [
        Part {
            rows: 6,
            slot: 0,
            every_row: true,
        },
        Part {
            rows: 2,
            slot: 1,
            every_row: false,
        },
    ];
    let (together, together_kept) = layer(&metal, &p, Profile::Native, &parts, &both);
    assert_eq!(&together[..alone.len()], alone.as_slice());
    assert_eq!(together_kept[0], alone_kept[0]);
}

#[test]
fn a_decay_deep_in_the_softplus_tail_is_the_cpus() {
    let (cpu, metal) = (Cpu::new(), metal());
    let p = params(DType::F32, [64, 2, 4, 32, 32], OutputGate::Silu);
    let rows: usize = PARTS.iter().map(|part| part.rows).sum();
    let x = values(rows * p.hidden, 3, 2.0);
    for profile in [Profile::Native, Profile::Replay] {
        let ((got, got_kept), (want, want_kept)) = (
            layer_of(&metal, &p, profile, &PARTS, &x, true),
            layer_of(&cpu, &p, profile, &PARTS, &x, true),
        );
        near(
            &format!("{profile:?}: out"),
            &floats(p.dtype, &got),
            &floats(p.dtype, &want),
            1e-5,
        );
        for (i, ((_, gs), (_, ws))) in got_kept.iter().zip(&want_kept).enumerate() {
            // The carried state decays by about e⁻¹ a row, not by one.
            near(
                &format!("{profile:?}: state {i}"),
                &floats(DType::F32, gs),
                &floats(DType::F32, ws),
                1e-5,
            );
        }
    }
}
