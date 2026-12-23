//! Qwen4's hyper-connections against their authors' public code, in `bf16` and `f32`. `fixtures/generate_streams.py` records them.

mod common;

use std::{assert_matches, ops::Range, path::Path};

use common::{bits, buffer, empty, near, read, run};
use rheon_backend_cpu::Buffer;
use rheon_core::{DType, Error, TensorSource as _, ir::Mix};
use rheon_layers::residual::{GatedParams, GatedStreams, GatedWeights, Residual, Streams as _};
use rheon_weights_safetensors::Safetensors;

/// The fixture's cases: the type of their activations, and the prefix of their tensors' names.
const CASES: [(DType, &str); 2] = [(DType::BF16, ""), (DType::F32, "f32.")];

/// Rows of each case.
const ROWS: usize = 5;

/// The mixers' sizes, of activations of `dtype`.
const fn params(dtype: DType) -> GatedParams {
    GatedParams {
        dtype,
        hidden: 32,
        streams: 4,
        rank: 16,
        norm_eps: 1e-6,
    }
}

/// How far an `f32` value may be from the authors', relative to the larger of its size and one: 2^-20, as their sums run in other
/// orders (the farthest was within 2^-22).
const F32_LIMIT: f32 = 1.0 / 1_048_576.0;

/// Checks `got` against the authors' `want`: their bytes in `bf16`, within [`F32_LIMIT`] in `f32`.
#[track_caller]
fn as_theirs(t: DType, got: &[f32], want: &[f32], what: &str) {
    if t == DType::BF16 {
        assert_eq!(bits(got), bits(want), "{what}");
    } else {
        near(got, want, F32_LIMIT, &format!("{t:?} {what}"));
    }
}

/// The tensors of the case whose names start with `prefix`, as `f32`s.
fn fixture(prefix: &str) -> impl Fn(&str) -> Vec<f32> {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/reference_streams.safetensors");
    let file = Safetensors::read(&path).unwrap();
    let prefix = prefix.to_owned();
    move |name| {
        let name = format!("{prefix}{name}");
        file.require(&name).unwrap().to_f32s().unwrap()
    }
}

fn weights(
    f: &impl Fn(&str) -> Vec<f32>,
    name: &str,
    injects: bool,
) -> GatedWeights<rheon_backend_cpu::Backend> {
    let tensor = |part: &str| buffer(DType::F32, &f(&format!("{name}.{part}")));
    GatedWeights {
        stored: DType::F32,
        norm: tensor("norm"),
        down: tensor("down"),
        up: tensor("up"),
        inject: injects.then(|| tensor("inject")),
    }
}

#[test]
fn a_sublayer_reads_and_writes_the_streams_as_the_authors_do() {
    for (t, prefix) in CASES {
        let (f, p) = (fixture(prefix), params(t));
        let layer = weights(&f, "layer", true);
        let x = buffer(t, &f("layer.x"));
        let mut input = empty(&p.rows(ROWS));
        let mut next = empty(&p.streams(ROWS));
        let y = buffer(t, &f("layer.y"));
        let inject = run(|b, batch| {
            let mix = Residual::<GatedStreams>::enter(b, batch, &p, &layer, &x, None, &mut input)?;
            Residual::<GatedStreams>::exit(b, batch, &p, &x, &y, &mix, &mut next)?;
            let Mix::Buffers(mut mix) = mix else {
                unreachable!("a gated mix")
            };
            Ok(mix.remove(0))
        });
        as_theirs(t, &read(t, &input), &f("layer.input"), "input");
        as_theirs(t, &read(t, &inject), &f("layer.inject_weights"), "inject");
        as_theirs(t, &read(t, &next), &f("layer.next"), "next");
    }
}

#[test]
fn the_last_mixer_gives_the_rows_the_head_reads() {
    for (t, prefix) in CASES {
        let (f, p) = (fixture(prefix), params(t));
        let last = weights(&f, "last", false);
        let x = buffer(t, &f("layer.x"));
        let mut out = empty(&p.rows(ROWS));
        run(|b, batch| Residual::<GatedStreams>::merge(b, batch, &p, &last, &x, None, &mut out));
        as_theirs(t, &read(t, &out), &f("last.out"), "out");
    }
}

#[test]
fn a_mixer_injects_in_a_sublayer_and_not_before_the_head() {
    let (t, prefix) = CASES[0];
    let (f, p) = (fixture(prefix), params(t));
    let (layer, last) = (weights(&f, "layer", true), weights(&f, "last", false));
    let x = buffer(t, &f("layer.x"));
    let mut out: Buffer = empty(&p.rows(ROWS));
    let backend = rheon_backend_cpu::Backend::new();
    let queue = rheon_core::Backend::new_queue(&backend).unwrap();
    let mut batch = rheon_core::Queue::batch(&queue);
    let refused =
        Residual::<GatedStreams>::enter(&backend, &mut batch, &p, &last, &x, None, &mut out);
    assert_matches!(refused.err(), Some(Error::Contract(_)));
    let refused =
        Residual::<GatedStreams>::merge(&backend, &mut batch, &p, &layer, &x, None, &mut out);
    assert_matches!(refused, Err(Error::Contract(_)));
}

/// Rows `rows` of tensor `name`, `width` values each, as a buffer of `t`.
fn part(
    (f, t): (&impl Fn(&str) -> Vec<f32>, DType),
    name: &str,
    rows: Range<usize>,
    width: usize,
) -> Buffer {
    let all = f(name);
    buffer(t, &all[rows.start * width..rows.end * width])
}

#[test]
fn a_row_is_the_same_whatever_rows_are_beside_it() {
    for (t, prefix) in CASES {
        let (f, gated) = (fixture(prefix), params(t));
        let (layer, last) = (weights(&f, "layer", true), weights(&f, "last", false));
        let width = gated.streams * gated.hidden;
        // Two rows, then three, against the five at once.
        let call = |rows: Range<usize>| {
            let n = rows.len();
            let x = part((&f, t), "layer.x", rows.clone(), width);
            let y = part((&f, t), "layer.y", rows, gated.hidden);
            let (mut input, mut next, mut out) = (
                empty(&gated.rows(n)),
                empty(&gated.streams(n)),
                empty(&gated.rows(n)),
            );
            let inject = run(|b, batch| {
                let mix = Residual::<GatedStreams>::enter(
                    b, batch, &gated, &layer, &x, None, &mut input,
                )?;
                Residual::<GatedStreams>::exit(b, batch, &gated, &x, &y, &mix, &mut next)?;
                Residual::<GatedStreams>::merge(b, batch, &gated, &last, &x, None, &mut out)?;
                let Mix::Buffers(mut mix) = mix else {
                    unreachable!("a gated mix")
                };
                Ok(mix.remove(0))
            });
            [&input, &inject, &next, &out].map(|buffer| bits(&read(t, buffer)))
        };
        let (whole, parts) = (call(0..ROWS), [call(0..2), call(2..ROWS)]);
        for at in 0..4 {
            assert_eq!(
                [parts[0][at].clone(), parts[1][at].clone()].concat(),
                whole[at],
                "{t:?} {at}"
            );
        }
    }
}
