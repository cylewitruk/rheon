//! Qwen4's hyper-connections against their authors' public code. `fixtures/generate_streams.py` records them.

mod common;

use std::{assert_matches, path::Path};

use common::{bits, buffer, empty, read, run};
use rheon_backend_cpu::Buffer;
use rheon_core::{DType, Error, TensorSource as _, ir::Mix};
use rheon_layers::residual::{GatedParams, GatedStreams, GatedWeights, Residual, Streams as _};
use rheon_weights_safetensors::Safetensors;

const T: DType = DType::BF16;

const PARAMS: GatedParams = GatedParams {
    dtype: T,
    hidden: 32,
    streams: 4,
    rank: 16,
    norm_eps: 1e-6,
};

fn fixture() -> impl Fn(&str) -> Vec<f32> {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/reference_streams.safetensors");
    let file = Safetensors::read(&path).unwrap();
    move |name| file.require(name).unwrap().to_f32s().unwrap()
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
    let f = fixture();
    let layer = weights(&f, "layer", true);
    let x = buffer(T, &f("layer.x"));
    let rows = f("layer.x").len() / (PARAMS.streams * PARAMS.hidden);
    let mut input = empty(&PARAMS.rows(rows));
    let mut next = empty(&PARAMS.streams(rows));
    let y = buffer(T, &f("layer.y"));
    let inject = run(|b, batch| {
        let mix = Residual::<GatedStreams>::enter(b, batch, &PARAMS, &layer, &x, None, &mut input)?;
        Residual::<GatedStreams>::exit(b, batch, &PARAMS, &x, &y, &mix, &mut next)?;
        let Mix::Buffers(mut mix) = mix else {
            unreachable!("a gated mix")
        };
        Ok(mix.remove(0))
    });
    assert_eq!(bits(&read(T, &input)), bits(&f("layer.input")));
    assert_eq!(bits(&read(T, &inject)), bits(&f("layer.inject_weights")));
    assert_eq!(bits(&read(T, &next)), bits(&f("layer.next")));
}

#[test]
fn the_last_mixer_gives_the_rows_the_head_reads() {
    let f = fixture();
    let last = weights(&f, "last", false);
    let x = buffer(T, &f("layer.x"));
    let rows = f("layer.x").len() / (PARAMS.streams * PARAMS.hidden);
    let mut out = empty(&PARAMS.rows(rows));
    run(|b, batch| Residual::<GatedStreams>::merge(b, batch, &PARAMS, &last, &x, None, &mut out));
    assert_eq!(bits(&read(T, &out)), bits(&f("last.out")));
}

#[test]
fn a_mixer_injects_in_a_sublayer_and_not_before_the_head() {
    let f = fixture();
    let (layer, last) = (weights(&f, "layer", true), weights(&f, "last", false));
    let x = buffer(T, &f("layer.x"));
    let mut out: Buffer = empty(&PARAMS.rows(5));
    let backend = rheon_backend_cpu::Backend::new();
    let queue = rheon_core::Backend::new_queue(&backend).unwrap();
    let mut batch = rheon_core::Queue::batch(&queue);
    let refused =
        Residual::<GatedStreams>::enter(&backend, &mut batch, &PARAMS, &last, &x, None, &mut out);
    assert_matches!(refused.err(), Some(Error::Shape(_)));
    let refused =
        Residual::<GatedStreams>::merge(&backend, &mut batch, &PARAMS, &layer, &x, None, &mut out);
    assert_matches!(refused, Err(Error::Shape(_)));
}

/// The rows of `x` from `from`, as a buffer of `T`.
fn part(
    f: &impl Fn(&str) -> Vec<f32>,
    name: &str,
    rows: std::ops::Range<usize>,
    width: usize,
) -> Buffer {
    let all = f(name);
    buffer(T, &all[rows.start * width..rows.end * width])
}

#[test]
fn a_row_is_the_same_whatever_rows_are_beside_it() {
    let f = fixture();
    let (layer, last) = (weights(&f, "layer", true), weights(&f, "last", false));
    let width = PARAMS.streams * PARAMS.hidden;
    // Two rows, then three, against the five at once.
    let call = |rows: std::ops::Range<usize>| {
        let n = rows.len();
        let x = part(&f, "layer.x", rows.clone(), width);
        let y = part(&f, "layer.y", rows, PARAMS.hidden);
        let (mut input, mut next, mut out) = (
            empty(&PARAMS.rows(n)),
            empty(&PARAMS.streams(n)),
            empty(&PARAMS.rows(n)),
        );
        let inject = run(|b, batch| {
            let mix =
                Residual::<GatedStreams>::enter(b, batch, &PARAMS, &layer, &x, None, &mut input)?;
            Residual::<GatedStreams>::exit(b, batch, &PARAMS, &x, &y, &mix, &mut next)?;
            Residual::<GatedStreams>::merge(b, batch, &PARAMS, &last, &x, None, &mut out)?;
            let Mix::Buffers(mut mix) = mix else {
                unreachable!("a gated mix")
            };
            Ok(mix.remove(0))
        });
        [&input, &inject, &next, &out].map(|buffer| bits(&read(T, buffer)))
    };
    let (whole, parts) = (call(0..5), [call(0..2), call(2..5)]);
    for at in 0..4 {
        assert_eq!(
            [parts[0][at].clone(), parts[1][at].clone()].concat(),
            whole[at],
            "{at}"
        );
    }
}
