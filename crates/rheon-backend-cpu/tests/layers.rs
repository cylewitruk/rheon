//! Matrices, norms, feed-forward layers and residuals, with every rounding to the activation type.

mod common;

use std::assert_matches;

use common::{TYPES, bits, buffer, close, dot, empty, matrix, read, round, run, sigmoid, values};
use rheon_backend_cpu::{Backend, Buffer};
use rheon_core::{
    Backend as _, Completion as _, DType, Dense, Error, Queue as _, TensorDesc, WeightArithmetic,
    ir::Mix,
};
use rheon_layers_base::{DecideTokens as _, Embedding, Linear, NormParams, RmsNorm as _};
use rheon_layers_ffn::{
    ExactFeedForward, FeedForward, SwigluArithmetic, SwigluParams, SwigluWeights,
};
use rheon_layers_residual::{
    ExactResidual, HyperArithmetic, HyperConnections, HyperParams, HyperWeights, NormRounding,
    Plain, PlainParams, PlainWeights, Residual, Streams as _,
};

#[test]
fn a_product_rounds_each_output_once() {
    for t in TYPES {
        let (w, x) = (values(DType::F32, 6, 1), values(t, 4, 2));
        let m = matrix(3, 2, &w);
        let mut out = empty(&TensorDesc::new(t, [2, 3]));
        let mut back = empty(&TensorDesc::new(t, [2, 2]));
        run(|b, batch| {
            Linear::<Dense>::matmul(
                b,
                batch,
                t,
                WeightArithmetic::Stored,
                &m,
                &buffer(t, &x),
                &mut out,
            )?;
            Linear::<Dense>::matmul_transposed(
                b,
                batch,
                t,
                WeightArithmetic::Stored,
                &m,
                &out,
                &mut back,
            )
        });
        let want: Vec<f32> = x
            .chunks(2)
            .flat_map(|x| w.chunks(2).map(|w| round(t, dot(w, x))))
            .collect();
        assert_eq!(bits(&read(t, &out)), bits(&want));
        let want: Vec<f32> = want
            .chunks(3)
            .flat_map(|y| (0..2).map(|c| round(t, y[0] * w[c] + y[1] * w[2 + c] + y[2] * w[4 + c])))
            .collect();
        assert_eq!(bits(&read(t, &back)), bits(&want));
    }
}

#[test]
fn an_embedding_is_a_row_per_token() {
    let w = values(DType::F32, 6, 3);
    let m = matrix(3, 2, &w);
    let tokens = Buffer::from_bytes([2_u32, 0, 2].iter().flat_map(|t| t.to_le_bytes()).collect());
    for t in TYPES {
        let mut out = empty(&TensorDesc::new(t, [3, 2]));
        run(|b, batch| Embedding::<Dense>::embed(b, batch, t, &m, &tokens, &mut out));
        let want: Vec<f32> = [4, 5, 0, 1, 4, 5].iter().map(|&i| round(t, w[i])).collect();
        assert_eq!(read(t, &out), want);
    }
}

#[test]
fn a_row_by_index_too_wide_to_count_is_refused() {
    let backend = Backend::new();
    let mut batch = backend.new_queue().unwrap().batch();
    let one = || empty(&TensorDesc::new(DType::F32, [1]));
    let (a, b, mut out) = (one(), one(), one());
    let index = Buffer::from_bytes(0_u32.to_le_bytes().to_vec());
    let wide = usize::MAX / 4 + 2;
    let got = backend.add_row_at(
        &mut batch,
        DType::F32,
        wide,
        [&a, &b],
        (&index, 0),
        &mut out,
    );
    assert_matches!(got, Err(Error::Shape(_)));
}

#[test]
fn a_token_outside_the_embedding_fails_its_batch() {
    let backend = Backend::new();
    let queue = backend.new_queue().unwrap();
    let mut batch = queue.batch();
    let tokens = Buffer::from_bytes(3_u32.to_le_bytes().to_vec());
    let mut out = empty(&TensorDesc::new(DType::F32, [1, 2]));
    let m = matrix(3, 2, &[0.0; 6]);
    Embedding::<Dense>::embed(&backend, &mut batch, DType::F32, &m, &tokens, &mut out).unwrap();
    assert_matches!(queue.commit(batch).wait_host(), Err(Error::Upstream(_)));
}

/// `T(weight · T(x · inverse RMS))`.
fn rms(t: DType, x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let inverse = (dot(x, x) / f32::from(u16::try_from(x.len()).unwrap()) + eps)
        .sqrt()
        .recip();
    x.iter()
        .zip(weight)
        .map(|(x, w)| round(t, w * round(t, x * inverse)))
        .collect()
}

/// `T(x · inverse RMS · weight)`.
fn rms_once(t: DType, x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let inverse = (dot(x, x) / f32::from(u16::try_from(x.len()).unwrap()) + eps)
        .sqrt()
        .recip();
    x.iter()
        .zip(weight)
        .map(|(x, w)| round(t, x * inverse * w))
        .collect()
}

#[test]
fn a_norm_rounds_before_and_after_its_weight() {
    let params = |t| NormParams {
        dtype: t,
        width: 5,
        eps: 1e-5,
    };
    let weight = values(DType::F32, 5, 4);
    for t in TYPES {
        let x = values(t, 10, 5);
        let mut out = empty(&params(t).rows(2));
        let w = buffer(DType::F32, &weight);
        run(|b, batch| b.rms_norm(batch, &params(t), &w, &buffer(t, &x), &mut out));
        let want: Vec<f32> = x.chunks(5).flat_map(|x| rms(t, x, &weight, 1e-5)).collect();
        assert_eq!(bits(&read(t, &out)), bits(&want));
        if t == DType::BF16 {
            // Rounding only at the end would differ.
            let once = x.chunks(5).flat_map(|x| rms(DType::F32, x, &weight, 1e-5));
            let once: Vec<f32> = once.map(|v| round(t, v)).collect();
            assert_ne!(want, once);
        }
    }
}

#[test]
fn a_feed_forward_layer_rounds_each_projection_and_the_activation() {
    fn exact<B: ExactFeedForward<Dense>>(_: &B) {}
    exact(&Backend::new());

    let weights = || SwigluWeights {
        gate: matrix(3, 2, &values(DType::F32, 6, 6)),
        up: matrix(3, 2, &values(DType::F32, 6, 7)),
        down: matrix(2, 3, &values(DType::F32, 6, 8)),
    };
    for t in TYPES {
        for clamp in [None, Some(0.3)] {
            let params = SwigluParams {
                dtype: t,
                hidden: 2,
                intermediate: 3,
                clamp,
                stacked: false,
                arithmetic: SwigluArithmetic::DEFAULT,
            };
            let x = values(t, 4, 9);
            let mut out = empty(&params.rows(2));
            run(|b, batch| {
                FeedForward::<Dense>::feed_forward(
                    b,
                    batch,
                    &params,
                    &weights(),
                    &SwigluWeights::default(),
                    &buffer(t, &x),
                    &mut out,
                )
            });

            let (gate, up, down) = (
                values(DType::F32, 6, 6),
                values(DType::F32, 6, 7),
                values(DType::F32, 6, 8),
            );
            let want: Vec<f32> = x
                .chunks(2)
                .flat_map(|x| {
                    let act: Vec<f32> = gate
                        .chunks(2)
                        .zip(up.chunks(2))
                        .map(|(gate, up)| {
                            let (mut gate, mut up) = (round(t, dot(gate, x)), round(t, dot(up, x)));
                            if let Some(limit) = clamp.map(|l| round(t, l)) {
                                gate = gate.min(limit);
                                up = up.clamp(-limit, limit);
                            }
                            round(t, round(t, gate * sigmoid(gate)) * up)
                        })
                        .collect();
                    down.chunks(3)
                        .map(|d| round(t, dot(d, &act)))
                        .collect::<Vec<_>>()
                })
                .collect();
            assert_eq!(bits(&read(t, &out)), bits(&want), "{t:?} {clamp:?}");
        }
    }
}

#[test]
fn a_plain_residual_normalizes_then_adds() {
    let rounds = [NormRounding::Twice, NormRounding::Once];
    for (t, rounding) in TYPES.into_iter().flat_map(|t| rounds.map(|r| (t, r))) {
        let params = PlainParams {
            dtype: t,
            hidden: 3,
            norm_eps: 1e-5,
            rounding,
        };
        let norm = values(DType::F32, 3, 10);
        let weights = PlainWeights {
            norm: buffer(DType::F32, &norm),
        };
        let (x, y) = (values(t, 6, 11), values(t, 6, 12));
        let mut streams = empty(&params.streams(2));
        let (mut input, mut next) = (empty(&params.rows(2)), empty(&params.streams(2)));
        run(|b, batch| {
            Residual::<Plain>::start(b, batch, &params, &buffer(t, &x), &mut streams)?;
            let mix =
                Residual::<Plain>::enter(b, batch, &params, &weights, &streams, None, &mut input)?;
            Residual::<Plain>::exit(b, batch, &params, &streams, &buffer(t, &y), &mix, &mut next)
        });
        let twice: Vec<f32> = x.chunks(3).flat_map(|x| rms(t, x, &norm, 1e-5)).collect();
        let once: Vec<f32> = x
            .chunks(3)
            .flat_map(|x| rms_once(t, x, &norm, 1e-5))
            .collect();
        // In bf16 the two differ here.
        assert_eq!(t == DType::BF16, bits(&twice) != bits(&once));
        let want = if rounding == NormRounding::Once {
            once
        } else {
            twice
        };
        assert_eq!(bits(&read(t, &input)), bits(&want), "{t:?} {rounding:?}");
        let want: Vec<f32> = x.iter().zip(&y).map(|(x, y)| round(t, x + y)).collect();
        assert_eq!(bits(&read(t, &next)), bits(&want));
    }
}

const S: usize = 3;
const D: usize = 2;

const fn hyper(t: DType) -> HyperParams {
    HyperParams {
        dtype: t,
        hidden: D,
        streams: S,
        norm_eps: 1e-5,
        mix_eps: 1e-6,
        rounds: 4,
        arithmetic: HyperArithmetic::DEFAULT,
    }
}

/// Mixing matrix, offsets and scales.
fn mixing() -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let n = hyper(DType::F32).mixes();
    let base = values(DType::F32, n, 14);
    (
        values(DType::F32, n * S * D, 13),
        base,
        vec![0.5, 0.25, 1.5],
    )
}

fn hyper_weights(seed: u16) -> HyperWeights<Backend> {
    let (mix, base, scale) = mixing();
    HyperWeights {
        norm: buffer(DType::F32, &values(DType::F32, D, seed)),
        mix: buffer(DType::F32, &mix),
        base: buffer(DType::F32, &base),
        scale: buffer(DType::F32, &scale),
    }
}

/// A row's `pre`, `post` and `comb`, written out from the definition.
fn mixes(row: &[f32]) -> (Vec<f32>, Vec<f32>, [[f32; S]; S]) {
    let (mix, base, scale) = mixing();
    let inverse = (dot(row, row) / 6.0 + 1e-5).sqrt().recip();
    let z: Vec<f32> = row.iter().map(|x| x * inverse).collect();
    let m: Vec<f32> = mix.chunks(S * D).map(|w| dot(w, &z)).collect();
    let pre = (0..S)
        .map(|i| sigmoid(m[i] * scale[0] + base[i]) + 1e-6)
        .collect();
    let post = (S..2 * S)
        .map(|i| 2.0 * sigmoid(m[i] * scale[1] + base[i]))
        .collect();
    let mut comb = [[0.0_f32; S]; S];
    for (i, row) in comb.iter_mut().enumerate() {
        let logits: Vec<f32> = (0..S)
            .map(|j| 2 * S + i * S + j)
            .map(|k| m[k] * scale[2] + base[k])
            .collect();
        let total: f32 = logits.iter().map(|l| l.exp()).sum();
        for (c, l) in row.iter_mut().zip(&logits) {
            *c = l.exp() / total + 1e-6;
        }
    }
    for round in 0..4 {
        if round > 0 {
            for row in &mut comb {
                let sum: f32 = row.iter().sum();
                for v in row.iter_mut() {
                    *v /= sum + 1e-6;
                }
            }
        }
        for j in 0..S {
            let sum: f32 = comb.iter().map(|row| row[j]).sum();
            for row in &mut comb {
                row[j] /= sum + 1e-6;
            }
        }
    }
    (pre, post, comb)
}

/// The mix buffers of `streams`, with the sublayer's input.
fn enter(t: DType, streams: &[f32]) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let params = hyper(t);
    let mut input = empty(&params.rows(streams.len() / (S * D)));
    let mix = run(|b, batch| {
        Residual::<HyperConnections>::enter(
            b,
            batch,
            &params,
            &hyper_weights(15),
            &buffer(t, streams),
            None,
            &mut input,
        )
    });
    let Mix::Buffers(mix) = mix else {
        panic!("{mix:?}");
    };
    (read(t, &input), mix[0].to_f32s(), mix[1].to_f32s())
}

#[test]
fn hyper_connections_mix_the_streams_into_the_input() {
    for t in TYPES {
        let streams = values(t, 2 * S * D, 16);
        let (input, post, comb) = enter(t, &streams);
        let norm = values(DType::F32, D, 15);
        for (r, row) in streams.chunks(S * D).enumerate() {
            let (pre, want_post, want_comb) = mixes(row);
            close(&post[r * S..][..S], &want_post, 1e-5);
            close(&comb[r * S * S..][..S * S], want_comb.as_flattened(), 1e-5);
            let collapsed: Vec<f32> = (0..D)
                .map(|i| round(t, (0..S).map(|s| pre[s] * row[s * D + i]).sum()))
                .collect();
            let tolerance = if t == DType::BF16 { 0.01 } else { 1e-5 };
            close(
                &input[r * D..][..D],
                &rms(t, &collapsed, &norm, 1e-5),
                tolerance,
            );
        }
    }
}

#[test]
fn balanced_mixes_have_columns_that_sum_to_one() {
    let (_, _, comb) = enter(DType::F32, &values(DType::F32, S * D, 17));
    for j in 0..S {
        close(&[(0..S).map(|i| comb[i * S + j]).sum()], &[1.0], 1e-5);
    }
}

#[test]
fn hyper_connections_write_back_from_the_old_streams() {
    for t in TYPES {
        let params = hyper(t);
        let (streams, output) = (values(t, 2 * S * D, 18), values(t, 2 * D, 19));
        let (_, post, comb) = enter(t, &streams);
        let mut next = empty(&params.streams(2));
        run(|b, batch| {
            let mut input = empty(&params.rows(2));
            let old = buffer(t, &streams);
            let mix = Residual::<HyperConnections>::enter(
                b,
                batch,
                &params,
                &hyper_weights(15),
                &old,
                None,
                &mut input,
            )?;
            let output = buffer(t, &output);
            Residual::<HyperConnections>::exit(b, batch, &params, &old, &output, &mix, &mut next)
        });
        let mut want = Vec::new();
        for r in 0..2 {
            for s in 0..S {
                for i in 0..D {
                    let direct = round(t, round(t, post[r * S + s]) * output[r * D + i]);
                    let old = |from: usize| streams[(r * S + from) * D + i];
                    let weight = |from: usize| round(t, comb[(r * S + from) * S + s]);
                    let mixed = (weight(0) * old(0) + weight(1) * old(1)) + weight(2) * old(2);
                    want.push(round(t, direct + round(t, mixed)));
                }
            }
        }
        assert_eq!(bits(&read(t, &next)), bits(&want), "{t:?}");
    }
}

#[test]
fn a_step_is_an_exit_then_an_enter() {
    let t = DType::BF16;
    let params = hyper(t);
    let (streams, output) = (values(t, 2 * S * D, 20), values(t, 2 * D, 21));
    let (mut stepped, mut input) = (empty(&params.streams(2)), empty(&params.rows(2)));
    let (mut exited, mut entered) = (empty(&params.streams(2)), empty(&params.rows(2)));
    let (fused, split) = run(|b, batch| {
        let old = buffer(t, &streams);
        let output = buffer(t, &output);
        let mut first = empty(&params.rows(2));
        let (a, z) = (hyper_weights(15), hyper_weights(22));
        let mix =
            Residual::<HyperConnections>::enter(b, batch, &params, &a, &old, None, &mut first)?;
        let fused = Residual::<HyperConnections>::step(
            b,
            batch,
            &params,
            &z,
            &old,
            &output,
            &mix,
            &mut stepped,
            &mut input,
        )?;
        Residual::<HyperConnections>::exit(b, batch, &params, &old, &output, &mix, &mut exited)?;
        let split = Residual::<HyperConnections>::enter(
            b,
            batch,
            &params,
            &z,
            &exited,
            None,
            &mut entered,
        )?;
        Ok((fused, split))
    });
    assert_eq!(stepped.to_bytes(), exited.to_bytes());
    assert_eq!(input.to_bytes(), entered.to_bytes());
    let mix = |mix: &Mix<Backend>| match mix {
        Mix::Buffers(b) => b.iter().map(Buffer::to_bytes).collect::<Vec<_>>(),
        Mix::Unit => vec![],
    };
    assert_eq!(mix(&fused), mix(&split));
}

#[test]
fn merge_averages_the_streams_in_order_then_normalizes() {
    for t in TYPES {
        let params = hyper(t);
        let streams = values(t, 2 * S * D, 23);
        let norm = values(DType::F32, D, 24);
        let mut out = empty(&params.rows(2));
        run(|b, batch| {
            let weight = buffer(DType::F32, &norm);
            Residual::<HyperConnections>::merge(
                b,
                batch,
                &params,
                &weight,
                &buffer(t, &streams),
                None,
                &mut out,
            )
        });
        let want: Vec<f32> = streams
            .chunks(S * D)
            .flat_map(|row| {
                let merged: Vec<f32> = (0..D)
                    .map(|i| round(t, ((row[i] + row[D + i]) + row[2 * D + i]) * (1.0 / 3.0)))
                    .collect();
                rms(t, &merged, &norm, 1e-5)
            })
            .collect();
        assert_eq!(bits(&read(t, &out)), bits(&want), "{t:?}");
    }
}

#[test]
fn a_row_does_not_depend_on_the_others() {
    fn exact<B: ExactResidual<HyperConnections> + ExactResidual<Plain>>(_: &B) {}
    exact(&Backend::new());

    let t = DType::BF16;
    let streams = values(t, 2 * S * D, 25);
    let (input, post, comb) = enter(t, &streams);
    for r in 0..2 {
        let alone = enter(t, &streams[r * S * D..][..S * D]);
        assert_eq!(bits(&alone.0), bits(&input[r * D..][..D]));
        assert_eq!(bits(&alone.1), bits(&post[r * S..][..S]));
        assert_eq!(bits(&alone.2), bits(&comb[r * S * S..][..S * S]));
    }
}

#[test]
fn layers_reject_sizes_that_do_not_fit() {
    let backend = Backend::new();
    let mut batch = backend.new_queue().unwrap().batch();
    let t = DType::F32;
    let m = matrix(3, 2, &[0.0; 6]);
    let x = |n: usize| buffer(t, &vec![0.0; n]);
    for (from, to) in [(3, 3), (4, 5), (0, 0)] {
        let got = Linear::<Dense>::matmul(
            &backend,
            &mut batch,
            t,
            WeightArithmetic::Stored,
            &m,
            &x(from),
            &mut x(to),
        );
        assert_matches!(got, Err(Error::Shape(_)), "{from} {to}");
    }
    let params = hyper(t);
    for (streams, input) in [(5, 2), (6, 4), (0, 0)] {
        let got = Residual::<HyperConnections>::enter(
            &backend,
            &mut batch,
            &params,
            &hyper_weights(15),
            &x(streams),
            None,
            &mut x(input),
        );
        assert_matches!(got, Err(Error::Shape(_)), "{streams} {input}");
    }
    let got = Residual::<HyperConnections>::exit(
        &backend,
        &mut batch,
        &params,
        &x(6),
        &x(2),
        &Mix::Unit,
        &mut x(6),
    );
    assert_matches!(got, Err(Error::Shape(_)));
}
