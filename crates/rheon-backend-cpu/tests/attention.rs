//! Delta attention: the definition, and independence from how rows are split into steps.

#![allow(
    clippy::many_single_char_names,
    reason = "the names in the definitions"
)]

mod common;

use std::assert_matches;

use common::{TYPES, bits, buffer, dot, empty, matrix, read, round, run, sigmoid, values};
use rheon_backend_cpu::{Backend, Buffer, Matrix};
use rheon_core::{Backend as _, DType, Dense, Error, Profile, Queue as _, TensorDesc};
use rheon_layers::ssm::{
    DeltaArithmetic, DeltaAttention, DeltaParams, DeltaState, DeltaWeights, ExactDeltaAttention,
};

const HIDDEN: usize = 4;

const fn delta(t: DType) -> DeltaParams {
    DeltaParams {
        dtype: t,
        hidden: HIDDEN,
        heads: 2,
        dim: 3,
        taps: 3,
        bound: -5.0,
        norm_eps: 1e-5,
    }
}

fn weight(rows: usize, cols: usize, seed: u16) -> (Vec<f32>, Matrix) {
    let w = values(DType::F32, rows * cols, seed);
    let m = matrix(rows, cols, &w);
    (w, m)
}

fn delta_weights() -> DeltaWeights<Matrix, Backend> {
    let m = |rows, cols, seed| weight(rows, cols, seed).1;
    let f32s = |n, seed| buffer(DType::F32, &values(DType::F32, n, seed));
    DeltaWeights {
        q: m(6, HIDDEN, 1),
        k: m(6, HIDDEN, 2),
        v: m(6, HIDDEN, 3),
        f_a: m(2, HIDDEN, 4),
        f_b: m(6, 2, 5),
        g_a: m(2, HIDDEN, 6),
        g_b: m(6, 2, 7),
        b: m(2, HIDDEN, 8),
        o: m(HIDDEN, 6, 9),
        conv: f32s(3 * 18, 10),
        decay: f32s(2, 11),
        bias: f32s(6, 12),
        norm: f32s(3, 13),
    }
}

/// A sequence's window and state.
struct Memory(Buffer, Buffer);

impl Memory {
    fn new(t: DType) -> Self {
        Self(empty(&delta(t).window()), empty(&delta(t).state()))
    }

    /// Runs `x` after this memory. Returns the output and the memory after it.
    fn step(&self, t: DType, x: &[f32]) -> (Vec<f32>, Self) {
        self.step_as(Profile::Replay, t, x)
    }

    fn step_as(&self, profile: Profile, t: DType, x: &[f32]) -> (Vec<f32>, Self) {
        let (p, rows) = (delta(t), x.len() / HIDDEN);
        let mut next = Self::new(t);
        let mut out = empty(&p.rows(rows));
        run(|b, batch| {
            let mut sequences = [DeltaState {
                slot: 0,
                every_row: false,
                rows,
                window: &self.0,
                state: &self.1,
                next_window: &mut next.0,
                next_state: &mut next.1,
            }];
            DeltaAttention::<Dense>::delta_attention(
                b,
                batch,
                &p,
                &delta_weights(),
                &DeltaArithmetic {
                    profile,
                    ..DeltaArithmetic::default()
                },
                &buffer(t, x),
                &mut sequences,
                &mut out,
            )
        });
        (read(t, &out), next)
    }

    /// A committed slot that no buffer can have is refused.
    fn slot_past_all(&self, t: DType) -> Result<(), Error> {
        let p = delta(t);
        let mut next = Self::new(t);
        let mut out = empty(&p.rows(1));
        let backend = Backend::new();
        let mut batch = backend.new_queue()?.batch();
        let mut sequences = [DeltaState {
            slot: usize::MAX,
            every_row: false,
            rows: 1,
            window: &self.0,
            state: &self.1,
            next_window: &mut next.0,
            next_state: &mut next.1,
        }];
        DeltaAttention::<Dense>::delta_attention(
            &backend,
            &mut batch,
            &p,
            &delta_weights(),
            &DeltaArithmetic::default(),
            &buffer(t, &[0.5; HIDDEN]),
            &mut sequences,
            &mut out,
        )
    }

    fn bytes(&self) -> [Vec<u8>; 2] {
        [self.0.to_bytes(), self.1.to_bytes()]
    }
}

#[test]
fn delta_slots_that_no_buffer_has_are_refused() {
    let memory = Memory::new(DType::F32);
    assert_matches!(memory.slot_past_all(DType::F32), Err(Error::Mismatch(_)));
}

#[test]
fn delta_attention_follows_its_definition() {
    let profiles = [Profile::Native, Profile::Replay];
    for (t, profile) in TYPES.into_iter().flat_map(|t| profiles.map(|p| (t, p))) {
        let w = |n: usize, seed| values(DType::F32, n, seed);
        let product = |w: &[f32], x: &[f32]| -> Vec<f32> {
            w.chunks(x.len()).map(|row| round(t, dot(row, x))).collect()
        };
        let xs = values(t, 4 * HIDDEN, 20);
        let mut window = vec![0.0; 2 * 18];
        let mut state = [0.0_f32; 2 * 3 * 3];
        let mut want = Vec::new();
        for x in xs.chunks(HIDDEN) {
            let qkv = [1, 2, 3].map(|s| product(&w(6 * HIDDEN, s), x)).concat();
            window.extend(qkv);
            let conv = w(3 * 18, 10);
            let mixed: Vec<f32> = (0..18)
                .map(|c| {
                    let sum = (window[c] * conv[c] + window[18 + c] * conv[18 + c])
                        + window[36 + c] * conv[36 + c];
                    round(t, sum * sigmoid(sum))
                })
                .collect();
            window.drain(..18);
            let a = product(&w(12, 5), &product(&w(2 * HIDDEN, 4), x));
            let gate = product(&w(12, 7), &product(&w(2 * HIDDEN, 6), x));
            let b = product(&w(2 * HIDDEN, 8), x);
            let mut y = Vec::new();
            for h in 0..2 {
                let unit = |x: &[f32], scale: f32| -> Vec<f32> {
                    let inverse = (dot(x, x) + 1e-6).sqrt().recip();
                    let unit = |x: &f32| (x * inverse) * scale;
                    match profile {
                        Profile::Native => x.iter().map(unit).collect(),
                        Profile::Replay => x.iter().map(|x| round(t, unit(x))).collect(),
                    }
                };
                let q = unit(&mixed[h * 3..][..3], 3.0_f32.sqrt().recip());
                let k = unit(&mixed[6 + h * 3..][..3], 1.0);
                let v = &mixed[12 + h * 3..][..3];
                let g: Vec<f32> = (0..3)
                    .map(|i| {
                        let a = a[h * 3 + i] + w(6, 12)[h * 3 + i];
                        (-5.0 * sigmoid(w(2, 11)[h] * a)).exp()
                    })
                    .collect();
                let beta = round(t, sigmoid(b[h]));
                let mut head = Vec::new();
                for (i, v) in v.iter().enumerate() {
                    let row = &mut state[h * 9 + i * 3..][..3];
                    for (s, g) in row.iter_mut().zip(&g) {
                        *s *= g;
                    }
                    let error = (v - dot(row, &k)) * beta;
                    for (s, k) in row.iter_mut().zip(&k) {
                        *s += k * error;
                    }
                    head.push(round(t, dot(row, &q)));
                }
                let inverse = (dot(&head, &head) / 3.0 + 1e-5).sqrt().recip();
                for (i, v) in head.iter().enumerate() {
                    let normed = w(3, 13)[i] * (v * inverse);
                    y.push(round(t, normed * sigmoid(gate[h * 3 + i])));
                }
            }
            want.extend(product(&w(6 * HIDDEN, 9), &y));
        }
        let (got, memory) = Memory::new(t).step_as(profile, t, &xs);
        assert_eq!(bits(&got), bits(&want), "{t:?}");
        assert_eq!(bits(&read(t, &memory.0)), bits(&window), "{t:?}");
        assert_eq!(bits(&memory.1.to_f32s()), bits(&state), "{t:?}");
    }
}

#[test]
fn delta_attention_does_not_depend_on_how_rows_are_split() {
    fn exact<B: ExactDeltaAttention<Dense>>(_: &B) {}
    exact(&Backend::new());

    for t in TYPES {
        let x = values(t, 5 * HIDDEN, 21);
        let (whole, end) = Memory::new(t).step(t, &x);
        let (mut pieces, mut memory) = (Vec::new(), Memory::new(t));
        for x in [&x[..HIDDEN], &x[HIDDEN..4 * HIDDEN], &x[4 * HIDDEN..]] {
            let (out, next) = memory.step(t, x);
            pieces.extend(out);
            memory = next;
        }
        assert_eq!(bits(&pieces), bits(&whole));
        assert_eq!(memory.bytes(), end.bytes());
    }
}

#[test]
fn delta_attention_keeps_sequences_apart() {
    let t = DType::BF16;
    let p = delta(t);
    let (a, b) = (values(t, 2 * HIDDEN, 22), values(t, 3 * HIDDEN, 23));
    let (_, start) = Memory::new(t).step(t, &values(t, HIDDEN, 24));
    let fresh = Memory::new(t);
    let (mut end_a, mut end_b) = (Memory::new(t), Memory::new(t));
    let mut out = empty(&p.rows(5));
    run(|backend, batch| {
        let mut sequences = [
            DeltaState {
                slot: 0,
                every_row: false,
                rows: 2,
                window: &start.0,
                state: &start.1,
                next_window: &mut end_a.0,
                next_state: &mut end_a.1,
            },
            DeltaState {
                slot: 0,
                every_row: false,
                rows: 3,
                window: &fresh.0,
                state: &fresh.1,
                next_window: &mut end_b.0,
                next_state: &mut end_b.1,
            },
        ];
        let x = buffer(t, &[&a[..], &b].concat());
        DeltaAttention::<Dense>::delta_attention(
            backend,
            batch,
            &p,
            &delta_weights(),
            &DeltaArithmetic::default(),
            &x,
            &mut sequences,
            &mut out,
        )
    });
    let (alone_a, memory_a) = start.step(t, &a);
    let (alone_b, memory_b) = fresh.step(t, &b);
    assert_eq!(bits(&read(t, &out)), bits(&[alone_a, alone_b].concat()));
    assert_eq!(
        [end_a.bytes(), end_b.bytes()],
        [memory_a.bytes(), memory_b.bytes()]
    );
}

#[test]
fn delta_attention_rejects_sizes_that_do_not_fit() {
    let backend = Backend::new();
    let mut batch = backend.new_queue().unwrap().batch();
    let t = DType::F32;
    let p = delta(t);
    let mut run = |rows: usize, x: usize, window: usize| {
        let memory = Memory::new(t);
        let (mut a, mut b) = (empty(&TensorDesc::new(t, [window])), empty(&p.state()));
        let mut sequences = [DeltaState {
            slot: 0,
            every_row: false,
            rows,
            window: &memory.0,
            state: &memory.1,
            next_window: &mut a,
            next_state: &mut b,
        }];
        let x = buffer(t, &vec![0.0; x]);
        let mut out = empty(&p.rows(2));
        DeltaAttention::<Dense>::delta_attention(
            &backend,
            &mut batch,
            &p,
            &delta_weights(),
            &DeltaArithmetic::default(),
            &x,
            &mut sequences,
            &mut out,
        )
    };
    run(2, 8, 36).unwrap();
    for (rows, x, window) in [(1, 8, 36), (3, 8, 36), (2, 7, 36), (2, 4, 36), (2, 8, 18)] {
        assert_matches!(
            run(rows, x, window),
            Err(Error::Shape(_) | Error::Mismatch(_)),
            "{rows} {x} {window}"
        );
    }
}
