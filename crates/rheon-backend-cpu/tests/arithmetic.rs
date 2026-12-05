//! Each choice of weights reaches its own product, and no other.
//!
//! A quantized matrix with rounded weights gives the same product, bit for bit, as an unquantized copy of those weights.
//! So rounding one matrix of a layer has to equal replacing that matrix by its copy.

mod common;

use std::assert_matches;

use common::{bits, buffer, empty, matrix, read, run, values};
use rheon_backend_cpu::{Backend, Buffer, Matrix};
use rheon_core::{
    Backend as _, Completion as _, DType, Error, Profile, Queue as _, Result, TensorDesc,
    TensorView,
    WeightArithmetic::{self, Rounded, Stored},
};
use rheon_layers_attn::{
    Chunk, IndexState, IndexWeights, LatentArithmetic, LatentAttention, LatentParams, LatentState,
    LatentWeights, PooledIndex, Rounding,
};
use rheon_layers_base::Linear;
use rheon_layers_ssm::{DeltaArithmetic, DeltaAttention, DeltaParams, DeltaState, DeltaWeights};
use rheon_quant_mlx::{Affine, AffineParams, AffineTensors, AffineWeight};

const T: DType = DType::BF16;
const COLS: usize = 64;

/// A 4-bit matrix of `[rows, COLS]` whose scales are `scales`, or the unquantized copy of its rounded weights.
fn weight(rows: usize, seed: u16, scales: DType, copy: bool) -> Matrix {
    let bytes = |t: DType, v: &[f32]| buffer(t, v).to_bytes();
    let words: Vec<u8> = (0..rows * COLS / 8)
        .flat_map(|i| {
            let word =
                u32::try_from(i).unwrap().wrapping_mul(0x9E37_79B9) ^ (u32::from(seed) * 7919);
            word.to_le_bytes()
        })
        .collect();
    let part = |seed| -> Vec<f32> {
        let v = values(DType::F32, rows * 2, seed);
        v.iter().map(|v| v / 37.0).collect()
    };
    let parts = [part(seed + 50), part(seed + 51)].map(|v| bytes(scales, &v));
    let groups = TensorDesc::new(scales, [rows, 2]);
    let view = |bytes| TensorView::new(groups.clone(), bytes).unwrap();
    let words = TensorView::new(TensorDesc::new(DType::U32, [rows, COLS / 8]), &words).unwrap();
    let params = AffineParams::new(4, 32).unwrap();
    let (scales, biases) = (view(&parts[0]), view(&parts[1]));
    if copy {
        let weight = AffineWeight::new(&words, &scales, &biases, params).unwrap();
        let values: Vec<f32> = (0..rows).flat_map(|row| weight.embedding(row)).collect();
        return matrix(rows, COLS, &values);
    }
    let tensors = AffineTensors::Quantized {
        shape: [rows, COLS],
        weight: words,
        scales,
        biases,
        params,
    };
    Linear::<Affine>::matrix(&Backend::new(), &tensors).unwrap()
}

/// Checks that `run`, given an input and which matrix is rounded and which is replaced by its copy, treats matrix `at` the
/// same in both, and that rounding it changes the result. Some matrices only choose keys, and few inputs are close enough
/// to a tie to show it, so it goes on to the first that does.
fn check(at: usize, run: impl Fn(u16, Option<usize>, Option<usize>) -> Vec<f32>) {
    let mut changed = false;
    for input in 20..60 {
        let (stored, rounded) = (run(input, None, None), run(input, Some(at), None));
        let copied = run(input, None, Some(at));
        assert_eq!(bits(&rounded), bits(&copied), "matrix {at}, input {input}");
        changed = bits(&rounded) != bits(&stored);
        if changed {
            break;
        }
    }
    assert!(changed, "matrix {at} changes nothing");
}

fn choice(at: usize, rounded: Option<usize>) -> WeightArithmetic {
    if rounded == Some(at) { Rounded } else { Stored }
}

#[test]
fn products_use_the_weights_they_are_told_to() {
    let both = |rounded: Option<usize>, copied: Option<usize>| {
        let m = weight(6, 1, T, copied.is_some());
        let (x, y) = (values(T, 3 * COLS, 2), values(T, 18, 3));
        let mut out = empty(&TensorDesc::new(T, [3, 6]));
        let mut back = empty(&TensorDesc::new(T, [3, COLS]));
        run(|b, batch| {
            let a = [0, 1].map(|at| choice(at, rounded.or(copied)));
            Linear::<Affine>::matmul(b, batch, T, a[0], &m, &buffer(T, &x), &mut out)?;
            Linear::<Affine>::matmul_transposed(b, batch, T, a[1], &m, &buffer(T, &y), &mut back)
        });
        [read(T, &out), read(T, &back)]
    };
    let (stored, copy) = (both(None, None), both(None, Some(0)));
    for at in 0..2 {
        let rounded = both(Some(at), None);
        assert_eq!(bits(&rounded[at]), bits(&copy[at]), "product {at}");
        assert_ne!(bits(&rounded[at]), bits(&stored[at]), "product {at}");
        assert_eq!(
            bits(&rounded[1 - at]),
            bits(&stored[1 - at]),
            "the other product"
        );
    }
}

const DELTA: DeltaParams = DeltaParams {
    dtype: T,
    hidden: COLS,
    heads: 2,
    dim: 32,
    taps: 3,
    bound: -5.0,
    norm_eps: 1e-5,
};

fn delta_weights(scales: DType, copied: Option<usize>) -> DeltaWeights<Matrix, Backend> {
    let m = |at: usize, rows, seed| weight(rows, seed, scales, copied == Some(at));
    let f32s = |n, seed| buffer(DType::F32, &values(DType::F32, n, seed));
    DeltaWeights {
        q: m(0, 64, 1),
        k: m(1, 64, 2),
        v: m(2, 64, 3),
        f_a: m(3, 64, 4),
        f_b: m(4, 64, 5),
        g_a: m(5, 64, 6),
        g_b: m(6, 64, 7),
        b: m(7, 2, 8),
        o: m(8, 64, 9),
        conv: f32s(3 * 192, 10),
        decay: f32s(2, 11),
        bias: f32s(64, 12),
        norm: f32s(32, 13),
    }
}

fn delta_arithmetic(rounded: Option<usize>) -> DeltaArithmetic {
    DeltaArithmetic {
        profile: Profile::Replay,
        q: choice(0, rounded),
        k: choice(1, rounded),
        v: choice(2, rounded),
        f_a: choice(3, rounded),
        f_b: choice(4, rounded),
        g_a: choice(5, rounded),
        g_b: choice(6, rounded),
        b: choice(7, rounded),
        o: choice(8, rounded),
    }
}

/// Encodes delta attention of `rows` rows on a new batch, which runs if it could be encoded.
fn delta(
    scales: DType,
    t: DType,
    input: u16,
    rounded: Option<usize>,
    copied: Option<usize>,
) -> Result<Vec<f32>> {
    let p = DeltaParams { dtype: t, ..DELTA };
    let rows = 4;
    let (window, state) = (empty(&p.window()), empty(&p.state()));
    let (mut next_window, mut next_state) = (empty(&p.window()), empty(&p.state()));
    let mut out = empty(&p.rows(rows));
    let x = buffer(t, &values(t, rows * COLS, input));
    let queue = Backend::new().new_queue()?;
    let mut batch = queue.batch();
    DeltaAttention::<Affine>::delta_attention(
        &Backend::new(),
        &mut batch,
        &p,
        &delta_weights(scales, copied),
        &delta_arithmetic(rounded),
        &x,
        &mut [DeltaState {
            slot: 0,
            every_row: false,
            rows,
            window: &window,
            state: &state,
            next_window: &mut next_window,
            next_state: &mut next_state,
        }],
        &mut out,
    )?;
    finish(&queue, batch)?;
    Ok(read(t, &out))
}

fn finish(
    queue: &<Backend as rheon_core::Backend>::Queue,
    batch: rheon_backend_cpu::Batch,
) -> Result<()> {
    queue.commit(batch).wait_host()
}

#[test]
fn delta_attention_uses_the_weights_it_is_told_to() {
    for at in 0..9 {
        check(at, |input, rounded, copied| {
            delta(T, T, input, rounded, copied).unwrap()
        });
    }
}

const INDEX: PooledIndex = PooledIndex {
    heads: 2,
    dim: 4,
    topk: 2,
    block: 2,
    tail: true,
};

const LATENT: LatentParams = LatentParams {
    dtype: T,
    hidden: COLS,
    heads: 2,
    query: 8,
    value: 32,
    latent: COLS,
    norm_eps: 1e-5,
    index: Some(INDEX),
};

fn latent_weights(scales: DType, copied: Option<usize>) -> LatentWeights<Matrix, Backend> {
    let m = |at: usize, rows, seed| weight(rows, seed, scales, copied == Some(at));
    let f32s = |n, seed| buffer(DType::F32, &values(DType::F32, n, seed));
    LatentWeights {
        q_a: m(0, 64, 31),
        q_norm: f32s(64, 32),
        q_b: m(1, 16, 33),
        kv_a: m(2, 64, 34),
        kv_norm: f32s(64, 35),
        keys: vec![m(3, 8, 36), m(3, 8, 37)],
        values: vec![m(4, 32, 38), m(4, 32, 39)],
        o: m(5, 64, 40),
        index: Some(IndexWeights {
            query: m(6, 8, 41),
            key: m(7, 4, 42),
            key_norm: f32s(4, 43),
            key_bias: f32s(4, 44),
            weight: m(8, 2, 45),
            gate: m(9, 4, 46),
            offsets: f32s(8, 47),
        }),
    }
}

fn latent_arithmetic(rounded: Option<usize>) -> LatentArithmetic {
    LatentArithmetic {
        profile: Profile::Replay,
        q_a: choice(0, rounded),
        q_b: choice(1, rounded),
        kv_a: choice(2, rounded),
        keys: choice(3, rounded),
        values: choice(4, rounded),
        o: choice(5, rounded),
        query: choice(6, rounded),
        key: choice(7, rounded),
        weight: choice(8, rounded),
        gate: choice(9, rounded),
    }
}

/// The layer's outputs, then the index keys and pooled keys it caches.
fn latent(
    scales: DType,
    t: DType,
    input: u16,
    rounded: Option<usize>,
    copied: Option<usize>,
) -> Result<Vec<f32>> {
    let p = LatentParams { dtype: t, ..LATENT };
    // Enough rows for rounding the index's query or head weights to change the keys some row reads.
    let rows = 64;
    let mut next_latents = empty(&p.latents(rows));
    let keys = |n| empty(&INDEX.keys(t, n));
    let (mut next_keys, mut next_gates, mut next_pooled) = (keys(rows), keys(rows), keys(rows / 2));
    let mut out = empty(&p.rows(rows));
    let x = buffer(t, &values(t, rows * COLS, input));
    let queue = Backend::new().new_queue()?;
    let mut batch = queue.batch();
    LatentAttention::<Affine>::latent_attention(
        &Backend::new(),
        &mut batch,
        &p,
        &latent_weights(scales, copied),
        &latent_arithmetic(rounded),
        &x,
        &mut [LatentState {
            chunks: vec![Chunk {
                rows,
                rounding: Rounding::Staged,
            }],
            latents: Vec::new(),
            next_latents: &mut next_latents,
            index: Some(IndexState {
                keys: Vec::new(),
                gates: Vec::new(),
                pooled: Vec::new(),
                next_keys: &mut next_keys,
                next_gates: &mut next_gates,
                next_pooled: Some(&mut next_pooled),
            }),
        }],
        &mut out,
    )?;
    finish(&queue, batch)?;
    let cached: [&Buffer; 2] = [&next_keys, &next_pooled];
    let cached = cached.map(|b| read(t, b)).concat();
    Ok([read(t, &out), cached].concat())
}

#[test]
fn latent_attention_uses_the_weights_it_is_told_to() {
    for at in 0..10 {
        check(at, |input, rounded, copied| {
            latent(T, T, input, rounded, copied).unwrap()
        });
    }
}

#[test]
fn rounded_weights_need_bf16_scales_and_activations() {
    for (scales, t) in [(DType::F32, T), (T, DType::F32)] {
        let refused = |got: Result<Vec<f32>>| assert_matches!(got, Err(Error::Unsupported(_)));
        for at in 0..9 {
            refused(delta(scales, t, 20, Some(at), None));
        }
        for at in 0..10 {
            refused(latent(scales, t, 20, Some(at), None));
        }
        // Stored weights, and unquantized matrices, take anything.
        delta(scales, t, 20, None, None).unwrap();
        latent(scales, t, 20, None, None).unwrap();
        delta(scales, t, 20, Some(8), Some(8)).unwrap();
    }
}
