//! Latent and delta attention: the definitions, and independence from how rows are split into steps.

#![allow(
    clippy::many_single_char_names,
    reason = "the names in the definitions"
)]

mod common;

use std::assert_matches;

use common::{TYPES, bits, buffer, close, dot, empty, matrix, read, round, run, sigmoid, values};
use rheon_backend_cpu::{Backend, Buffer, Matrix};
use rheon_core::{Backend as _, DType, Dense, Error, Profile, Queue as _, TensorDesc};
use rheon_layers::{
    attn::{
        CacheRows, Chunk, ExactLatentAttention, IndexState, IndexWeights, LatentArithmetic,
        LatentAttention, LatentParams, LatentState, LatentWeights, PooledIndex, Rounding,
    },
    ssm::{
        DeltaArithmetic, DeltaAttention, DeltaParams, DeltaState, DeltaWeights, ExactDeltaAttention,
    },
};

const HIDDEN: usize = 4;

// ---- delta attention ----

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
    assert_matches!(memory.slot_past_all(DType::F32), Err(Error::Shape(_)));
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
            Err(Error::Shape(_)),
            "{rows} {x} {window}"
        );
    }
}

// ---- latent attention ----

const LATENT: usize = 5;
const INDEX: PooledIndex = PooledIndex {
    heads: 2,
    dim: 3,
    topk: 4,
    block: 2,
    tail: true,
};

const fn latent(t: DType, index: Option<PooledIndex>) -> LatentParams {
    LatentParams {
        dtype: t,
        hidden: HIDDEN,
        heads: 2,
        query: 4,
        value: 3,
        latent: LATENT,
        norm_eps: 1e-5,
        index,
    }
}

fn latent_weights(index: bool) -> LatentWeights<Matrix, Backend> {
    let m = |rows, cols, seed| weight(rows, cols, seed).1;
    let f32s = |n, seed| buffer(DType::F32, &values(DType::F32, n, seed));
    LatentWeights {
        q_a: m(3, HIDDEN, 31),
        q_norm: f32s(3, 32),
        q_b: m(8, 3, 33),
        kv_a: m(LATENT, HIDDEN, 34),
        kv_norm: f32s(LATENT, 35),
        keys: vec![m(4, LATENT, 36), m(4, LATENT, 37)],
        values: vec![m(3, LATENT, 38), m(3, LATENT, 39)],
        o: m(HIDDEN, 6, 40),
        index: index.then(|| IndexWeights {
            query: m(6, 3, 41),
            key: m(3, HIDDEN, 42),
            key_norm: f32s(3, 43),
            key_bias: f32s(3, 44),
            weight: m(2, HIDDEN, 45),
            gate: m(3, HIDDEN, 46),
            offsets: f32s(6, 47),
        }),
    }
}

/// A sequence's cache: one buffer per step, with the rows of it in use.
#[derive(Default)]
struct Cache {
    latents: Vec<(Buffer, usize)>,
    keys: Vec<(Buffer, usize)>,
    gates: Vec<(Buffer, usize)>,
    pooled: Vec<(Buffer, usize)>,
    profile: Profile,
}

fn cached(segments: &[(Buffer, usize)]) -> Vec<CacheRows<'_, Backend>> {
    segments
        .iter()
        .map(|(buffer, rows)| CacheRows {
            buffer,
            start: 0,
            rows: *rows,
        })
        .collect()
}

impl Cache {
    fn position(&self) -> usize {
        self.latents.iter().map(|s| s.1).sum()
    }

    /// Runs `x` after this cache, all in one chunk, and appends its rows.
    fn step(&mut self, p: &LatentParams, x: &[f32], rounding: Rounding) -> Vec<f32> {
        let (t, rows) = (p.dtype, x.len() / HIDDEN);
        let completed = p.index.map_or(0, |i| i.completed(self.position(), rows));
        let mut latents = empty(&p.latents(rows));
        let keys = |n| empty(&INDEX.keys(t, n));
        let (mut next_keys, mut next_gates, mut next_pooled) =
            (keys(rows), keys(rows), keys(completed));
        let mut out = empty(&p.rows(rows));
        run(|b, batch| {
            let mut sequences = [LatentState {
                chunks: vec![Chunk { rows, rounding }],
                latents: cached(&self.latents),
                next_latents: &mut latents,
                index: p.index.map(|_| IndexState {
                    keys: cached(&self.keys),
                    gates: cached(&self.gates),
                    pooled: cached(&self.pooled),
                    next_keys: &mut next_keys,
                    next_gates: &mut next_gates,
                    next_pooled: (completed > 0).then_some(&mut next_pooled),
                }),
            }];
            let weights = latent_weights(p.index.is_some());
            LatentAttention::<Dense>::latent_attention(
                b,
                batch,
                p,
                &weights,
                &LatentArithmetic {
                    profile: self.profile,
                    ..LatentArithmetic::default()
                },
                &buffer(t, x),
                &mut sequences,
                &mut out,
            )
        });
        self.latents.push((latents, rows));
        self.keys.push((next_keys, rows));
        self.gates.push((next_gates, rows));
        self.pooled.push((next_pooled, completed));
        read(t, &out)
    }

    /// All pooled keys, in order.
    fn pooled(&self, t: DType) -> Vec<f32> {
        self.pooled
            .iter()
            .flat_map(|(b, n)| read(t, b)[..n * 3].to_vec())
            .collect()
    }
}

/// `T(weight · T(x · inverse RMS))`.
fn rms(t: DType, x: &[f32], weight: &[f32]) -> Vec<f32> {
    let n = f32::from(u16::try_from(x.len()).unwrap());
    let inverse = (dot(x, x) / n + 1e-5).sqrt().recip();
    x.iter()
        .zip(weight)
        .map(|(x, w)| round(t, w * round(t, x * inverse)))
        .collect()
}

/// The output of the last of rows `xs`, from the definition, over the keys `chosen`.
fn attend(t: DType, xs: &[f32], chosen: &[usize], rounding: Rounding) -> Vec<f32> {
    let w = |n: usize, seed| values(DType::F32, n, seed);
    let product = |w: &[f32], x: &[f32]| -> Vec<f32> {
        w.chunks(x.len()).map(|row| round(t, dot(row, x))).collect()
    };
    let latents: Vec<Vec<f32>> = xs
        .chunks(HIDDEN)
        .map(|x| rms(t, &product(&w(LATENT * HIDDEN, 34), x), &w(LATENT, 35)))
        .collect();
    let x = &xs[xs.len() - HIDDEN..];
    let low = rms(t, &product(&w(3 * HIDDEN, 31), x), &w(3, 32));
    let queries = product(&w(24, 33), &low);
    let inner = |v: f32| {
        if rounding == Rounding::Staged {
            round(t, v)
        } else {
            v
        }
    };
    let mut heads = Vec::new();
    for h in 0..2 {
        let key = w(4 * LATENT, if h == 0 { 36 } else { 37 });
        let q: Vec<f32> = (0..LATENT)
            .map(|c| {
                let sum = (0..4)
                    .map(|r| queries[h * 4 + r] * key[r * LATENT + c])
                    .fold(0.0, |a, b| a + b);
                inner(0.5 * round(t, sum))
            })
            .collect();
        let scores: Vec<f32> = chosen
            .iter()
            .map(|&k| inner(dot(&q, &latents[k])))
            .collect();
        let top = scores.iter().copied().fold(f32::MIN, f32::max);
        let e: Vec<f32> = scores.iter().map(|s| (s - top).exp()).collect();
        let total: f32 = e.iter().sum();
        let out: Vec<f32> = (0..LATENT)
            .map(|c| {
                let terms = e
                    .iter()
                    .zip(chosen)
                    .map(|(e, &k)| inner(e / total) * latents[k][c]);
                round(t, terms.fold(0.0, |a, b| a + b))
            })
            .collect();
        heads.extend(product(&w(3 * LATENT, if h == 0 { 38 } else { 39 }), &out));
    }
    product(&w(HIDDEN * 6, 40), &heads)
}

#[test]
fn dense_attention_reads_every_key_up_to_its_own() {
    for t in TYPES {
        for rounding in [Rounding::Once, Rounding::Staged] {
            let x = values(t, 4 * HIDDEN, 50);
            let got = Cache::default().step(&latent(t, None), &x, rounding);
            for n in 1..=4 {
                let want = attend(t, &x[..n * HIDDEN], &(0..n).collect::<Vec<_>>(), rounding);
                assert_eq!(
                    bits(&got[(n - 1) * HIDDEN..][..HIDDEN]),
                    bits(&want),
                    "{t:?} {rounding:?}"
                );
            }
        }
    }
}

#[test]
fn the_two_roundings_differ_in_bf16() {
    let t = DType::BF16;
    let x = values(t, 4 * HIDDEN, 50);
    let run = |rounding| Cache::default().step(&latent(t, None), &x, rounding);
    assert_ne!(run(Rounding::Once), run(Rounding::Staged));
}

/// Pooled keys of the complete blocks of `xs`, from the definition.
fn pooled(t: DType, xs: &[f32]) -> Vec<f32> {
    let w = |n: usize, seed| values(DType::F32, n, seed);
    let product = |w: &[f32], x: &[f32]| -> Vec<f32> {
        w.chunks(x.len()).map(|row| round(t, dot(row, x))).collect()
    };
    let (norm, bias, offsets) = (w(3, 43), w(3, 44), w(6, 47));
    let keys: Vec<Vec<f32>> = xs
        .chunks(HIDDEN)
        .map(|x| {
            let key = product(&w(3 * HIDDEN, 42), x);
            let mean = key.iter().sum::<f32>() / 3.0;
            let variance = key.iter().map(|k| (k - mean) * (k - mean)).sum::<f32>() / 3.0;
            let inverse = (variance + 1e-6).sqrt().recip();
            let scaled = key.iter().map(|k| (k - mean) * inverse);
            scaled
                .enumerate()
                .map(|(i, k)| round(t, norm[i] * k + bias[i]))
                .collect()
        })
        .collect();
    let gates: Vec<Vec<f32>> = xs
        .chunks(HIDDEN)
        .map(|x| product(&w(3 * HIDDEN, 46), x))
        .collect();
    let blocks = keys.len() / 2;
    (0..blocks)
        .flat_map(|block| {
            let (keys, gates) = (&keys[block * 2..][..2], &gates[block * 2..][..2]);
            let pool = |c: usize| {
                let logits = [gates[0][c] + offsets[c], gates[1][c] + offsets[3 + c]];
                let top = logits[0].max(logits[1]);
                let e = logits.map(|l| (l - top).exp());
                let total = e[0] + e[1];
                round(t, (e[0] / total) * keys[0][c] + (e[1] / total) * keys[1][c])
            };
            [pool(0), pool(1), pool(2)]
        })
        .collect()
}

/// The keys the last of rows `xs` reads, from the definition.
fn choice(profile: Profile, t: DType, xs: &[f32]) -> Vec<usize> {
    let w = |n: usize, seed| values(DType::F32, n, seed);
    let product = |w: &[f32], x: &[f32]| -> Vec<f32> {
        w.chunks(x.len()).map(|row| round(t, dot(row, x))).collect()
    };
    let n = xs.len() / HIDDEN;
    if n <= INDEX.topk {
        return (0..n).collect();
    }
    let x = &xs[xs.len() - HIDDEN..];
    let low = rms(t, &product(&w(3 * HIDDEN, 31), x), &w(3, 32));
    let query = product(&w(18, 41), &low);
    let scale = round(t, 6.0_f32.sqrt().recip());
    let projected = product(&w(2 * HIDDEN, 45), x);
    let mut scores: Vec<(f32, usize)> = pooled(t, xs)
        .chunks(3)
        .enumerate()
        .map(|(block, key)| {
            let head = |h: usize| {
                let score = dot(&query[h * 3..][..3], key);
                match profile {
                    Profile::Native => {
                        let (heads, dim) = (2.0_f32.sqrt().recip(), 3.0_f32.sqrt().recip());
                        (projected[h] * heads) * (score * dim).max(0.0)
                    }
                    Profile::Replay => {
                        round(t, round(t, projected[h] * scale) * round(t, score).max(0.0))
                    }
                }
            };
            let sum = head(0) + head(1);
            let sum = match profile {
                Profile::Native => sum,
                Profile::Replay => round(t, sum),
            };
            (sum, block)
        })
        .collect();
    scores.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    let blocks: Vec<usize> = scores[..2].iter().map(|s| s.1).collect();
    let mut keys: Vec<usize> = blocks.iter().flat_map(|b| [b * 2, b * 2 + 1]).collect();
    if n % 2 == 1 {
        keys.push(n - 1);
    }
    keys
}

#[test]
fn sparse_attention_reads_the_best_blocks_and_the_unfinished_one() {
    for t in TYPES {
        let p = latent(t, Some(INDEX));
        let x = values(t, 11 * HIDDEN, 51);
        let mut cache = Cache::default();
        let got = cache.step(&p, &x, Rounding::Once);
        let mut skipped = 0;
        for n in 1..=11 {
            let chosen = choice(Profile::Replay, t, &x[..n * HIDDEN]);
            skipped += n - chosen.len();
            let want = attend(t, &x[..n * HIDDEN], &chosen, Rounding::Once);
            assert_eq!(
                bits(&got[(n - 1) * HIDDEN..][..HIDDEN]),
                bits(&want),
                "{t:?} row {n}"
            );
        }
        assert!(skipped > 0);
        close(&cache.pooled(t), &pooled(t, &x), 1e-6);
    }
}

/// Blocks whose scores round to one another in `bf16` are still told apart, and other blocks are read than in a replay.
#[test]
fn native_scores_are_not_rounded() {
    let p = latent(DType::BF16, Some(INDEX));
    let mut changed = 0;
    for seed in 0..97 {
        let x = values(p.dtype, 11 * HIDDEN, 100 + seed);
        let mut cache = Cache {
            profile: Profile::Native,
            ..Cache::default()
        };
        let got = cache.step(&p, &x, Rounding::Once);
        for n in 1..=11 {
            let rows = &x[..n * HIDDEN];
            let chosen = choice(Profile::Native, p.dtype, rows);
            let want = attend(p.dtype, rows, &chosen, Rounding::Once);
            assert_eq!(
                bits(&got[(n - 1) * HIDDEN..][..HIDDEN]),
                bits(&want),
                "seed {seed} row {n}"
            );
            changed += usize::from(chosen != choice(Profile::Replay, p.dtype, rows));
        }
    }
    assert!(changed > 0);
}

#[test]
fn native_attention_never_rounds_in_stages() {
    let p = latent(DType::F32, None);
    let backend = Backend::new();
    let queue = backend.new_queue().unwrap();
    let mut batch = queue.batch();
    let mut latents = empty(&p.latents(1));
    let mut sequences = [LatentState {
        chunks: vec![Chunk {
            rows: 1,
            rounding: Rounding::Staged,
        }],
        latents: Vec::new(),
        next_latents: &mut latents,
        index: None,
    }];
    let got = LatentAttention::<Dense>::latent_attention(
        &backend,
        &mut batch,
        &p,
        &latent_weights(false),
        &LatentArithmetic {
            profile: Profile::Native,
            ..LatentArithmetic::default()
        },
        &empty(&p.rows(1)),
        &mut sequences,
        &mut empty(&p.rows(1)),
    );
    assert_matches!(got, Err(Error::InvalidConfig(_)));
}

#[test]
fn without_a_tail_the_unfinished_block_is_not_read() {
    let t = DType::F32;
    let index = PooledIndex {
        tail: false,
        ..INDEX
    };
    let x = values(t, 7 * HIDDEN, 52);
    let got = Cache::default().step(&latent(t, Some(index)), &x, Rounding::Once);
    let mut chosen = choice(Profile::Replay, t, &x);
    assert_eq!(chosen.pop(), Some(6));
    let want = attend(t, &x, &chosen, Rounding::Once);
    assert_eq!(bits(&got[6 * HIDDEN..]), bits(&want));
}

#[test]
fn latent_attention_does_not_depend_on_how_rows_are_split() {
    fn exact<B: ExactLatentAttention<Dense>>(_: &B) {}
    exact(&Backend::new());

    for t in TYPES {
        for index in [None, Some(INDEX)] {
            let p = latent(t, index);
            let x = values(t, 11 * HIDDEN, 53);
            let mut whole = Cache::default();
            let want = whole.step(&p, &x, Rounding::Once);
            // Splits inside a block, at a block's end, and over several blocks.
            let mut pieces = Cache::default();
            let got: Vec<f32> = [0..1, 1..4, 4..5, 5..10, 10..11]
                .into_iter()
                .flat_map(|r| pieces.step(&p, &x[r.start * HIDDEN..r.end * HIDDEN], Rounding::Once))
                .collect();
            assert_eq!(bits(&got), bits(&want), "{t:?} {index:?}");
            if index.is_some() {
                assert_eq!(bits(&pieces.pooled(t)), bits(&whole.pooled(t)));
            }
        }
    }
}

#[test]
fn a_truncated_cache_continues_as_if_the_rest_had_not_run() {
    let t = DType::BF16;
    let p = latent(t, Some(INDEX));
    let (x, y) = (values(t, 8 * HIDDEN, 54), values(t, 3 * HIDDEN, 55));
    let mut cache = Cache::default();
    cache.step(&p, &x[..5 * HIDDEN], Rounding::Once);
    cache.step(&p, &x[5 * HIDDEN..], Rounding::Once);
    // Keep six rows: the second step's first, which completes block 2.
    for segments in [
        &mut cache.latents,
        &mut cache.keys,
        &mut cache.gates,
        &mut cache.pooled,
    ] {
        segments[1].1 = 1;
    }
    let got = cache.step(&p, &y, Rounding::Once);

    let mut fresh = Cache::default();
    fresh.step(&p, &x[..6 * HIDDEN], Rounding::Once);
    assert_eq!(bits(&got), bits(&fresh.step(&p, &y, Rounding::Once)));
    assert_eq!(bits(&cache.pooled(t)), bits(&fresh.pooled(t)));
}

#[test]
fn latent_attention_rejects_a_cache_that_does_not_fit() {
    let backend = Backend::new();
    let mut batch = backend.new_queue().unwrap().batch();
    let t = DType::F32;
    let p = latent(t, Some(INDEX));
    let x = buffer(t, &values(t, 2 * HIDDEN, 56));
    let (held, keys) = (empty(&p.latents(3)), empty(&INDEX.keys(t, 3)));
    let mut run = |latents: usize, unfinished: usize, pooled: usize, rows: usize, room: bool| {
        let (mut a, mut b, mut c) = (
            empty(&p.latents(2)),
            empty(&INDEX.keys(t, 2)),
            empty(&INDEX.keys(t, 2)),
        );
        let mut d = empty(&INDEX.keys(t, 1));
        let part = |buffer, rows| {
            vec![CacheRows {
                buffer,
                start: 0,
                rows,
            }]
        };
        let mut sequences = [LatentState {
            chunks: vec![Chunk {
                rows,
                rounding: Rounding::Once,
            }],
            latents: part(&held, latents),
            next_latents: &mut a,
            index: Some(IndexState {
                keys: part(&keys, unfinished),
                gates: part(&keys, unfinished),
                pooled: part(&keys, pooled),
                next_keys: &mut b,
                next_gates: &mut c,
                next_pooled: room.then_some(&mut d),
            }),
        }];
        let mut out = empty(&p.rows(2));
        LatentAttention::<Dense>::latent_attention(
            &backend,
            &mut batch,
            &p,
            &latent_weights(true),
            &LatentArithmetic::default(),
            &x,
            &mut sequences,
            &mut out,
        )
    };
    run(3, 1, 1, 2, true).unwrap();
    for (latents, unfinished, pooled, rows, room) in [
        (4, 1, 1, 2, true),
        (3, 0, 1, 2, true),
        (3, 1, 0, 2, true),
        (3, 1, 2, 2, true),
        (3, 1, 1, 1, true),
        (3, 1, 1, 2, false),
    ] {
        let got = run(latents, unfinished, pooled, rows, room);
        assert_matches!(
            got,
            Err(Error::Shape(_)),
            "{latents} {unfinished} {pooled} {rows} {room}"
        );
    }
}
