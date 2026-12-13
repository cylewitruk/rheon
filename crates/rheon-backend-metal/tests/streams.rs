//! Gated streams against the CPU's, and against themselves.

#![cfg(target_os = "macos")]

use both::{Read, metal};
use rheon_backend_cpu::Backend as Cpu;
use rheon_backend_metal::Backend;
use rheon_core::{
    Backend as BackendTrait, Batch as _, Completion as _, DType, Queue as _, Result, TensorDesc,
    ir::Mix,
};
use rheon_layers::residual::{GatedParams, GatedStreams, GatedWeights, Residual, Streams as _};
use rheon_testing::{
    device::{run, shaped as upload},
    values::{around as values, floats, near_largest as near, same},
};

mod both;

const TYPES: [DType; 2] = [DType::F32, DType::BF16];

/// Sizes: a small mixer, one whose widths aren't multiples of 8, one wider than a SIMD group's step, and the open checkpoint's.
const SIZES: [[usize; 3]; 4] = [[32, 4, 16], [37, 3, 21], [320, 3, 40], [2048, 4, 256]];

fn params(dtype: DType, [hidden, streams, rank]: [usize; 3]) -> GatedParams {
    GatedParams {
        dtype,
        hidden,
        streams,
        rank,
        norm_eps: 1e-6,
    }
}

#[expect(clippy::cast_precision_loss, reason = "small sizes")]
fn weights<B: BackendTrait>(
    backend: &B,
    p: &GatedParams,
    stored: DType,
    injects: bool,
) -> GatedWeights<B> {
    let width = p.streams * p.hidden;
    let norm: Vec<f32> = values(width, 1, 0.5).iter().map(|w| 1.0 + w).collect();
    GatedWeights {
        stored,
        norm: upload(backend, DType::F32, &[width], &norm),
        down: upload(
            backend,
            stored,
            &[p.rank, width],
            &values(p.rank * width, 2, 2.0 / (width as f32).sqrt()),
        ),
        up: upload(
            backend,
            stored,
            &[width, p.rank],
            &values(width * p.rank, 3, 4.0 / (p.rank as f32).sqrt()),
        ),
        inject: injects.then(|| {
            let values = values(p.streams * width, 4, 2.0 / (width as f32).sqrt());
            upload(backend, stored, &[p.streams, width], &values)
        }),
    }
}

/// What a sublayer and the last mixer make of `rows` rows: its input, its injection, the streams after it, and the merged rows.
#[derive(Debug)]
struct Made {
    input: Vec<u8>,
    inject: Vec<u8>,
    next: Vec<u8>,
    merged: Vec<u8>,
}

trait Readable: Read + Residual<GatedStreams> {}

impl<B: Read + Residual<GatedStreams>> Readable for B {}

/// A sublayer's mixer and a last one.
type Mixers<B> = [GatedWeights<B>; 2];

fn mixers<B: BackendTrait>(backend: &B, p: &GatedParams, stored: DType) -> Mixers<B> {
    [
        weights(backend, p, stored, true),
        weights(backend, p, stored, false),
    ]
}

fn mix<B: Readable>(
    backend: &B,
    p: &GatedParams,
    [layer, last]: &Mixers<B>,
    rows: usize,
    seed: usize,
) -> Result<Made> {
    let width = p.streams * p.hidden;
    let streams = upload(
        backend,
        p.dtype,
        &[rows, width],
        &values(rows * width, seed, 2.0),
    );
    let y = upload(
        backend,
        p.dtype,
        &[rows, p.hidden],
        &values(rows * p.hidden, seed + 1, 1.0),
    );
    let mut input = backend.alloc(&p.rows(rows))?;
    let mut next = backend.alloc(&p.streams(rows))?;
    let mut merged = backend.alloc(&p.rows(rows))?;
    let mut inject = None;
    run(backend, |batch| {
        let mix =
            Residual::<GatedStreams>::enter(backend, batch, p, layer, &streams, None, &mut input)?;
        Residual::<GatedStreams>::exit(backend, batch, p, &streams, &y, &mix, &mut next)?;
        Residual::<GatedStreams>::merge(backend, batch, p, last, &streams, None, &mut merged)?;
        let Mix::Buffers(mut mix) = mix else {
            unreachable!("a gated mix")
        };
        inject = Some(mix.remove(0));
        Ok(())
    })?;
    Ok(Made {
        input: B::read(&input),
        inject: B::read(&inject.unwrap()),
        next: B::read(&next),
        merged: B::read(&merged),
    })
}

#[test]
fn mixers_agree_with_the_cpus() {
    let (cpu, metal) = (Cpu::new(), metal());
    for dtype in TYPES {
        for stored in TYPES {
            for size in SIZES {
                let p = params(dtype, size);
                let got = mix(&metal, &p, &mixers(&metal, &p, stored), 3, 5).unwrap();
                let want = mix(&cpu, &p, &mixers(&cpu, &p, stored), 3, 5).unwrap();
                let part = if dtype == DType::F32 {
                    2e-4
                } else {
                    1.0 / 64.0
                };
                for (name, got, want) in [
                    ("input", &got.input, &want.input),
                    ("inject", &got.inject, &want.inject),
                    ("next", &got.next, &want.next),
                    ("merged", &got.merged, &want.merged),
                ] {
                    let name = format!("{dtype:?}, {stored:?}, {size:?}, {name}");
                    near(&name, &floats(dtype, got), &floats(dtype, want), part);
                }
            }
        }
    }
}

#[test]
fn a_row_does_not_depend_on_the_others() {
    let backend = metal();
    for dtype in TYPES {
        for size in SIZES {
            let p = params(dtype, size);
            let weights = mixers(&backend, &p, DType::BF16);
            let alone = mix(&backend, &p, &weights, 1, 11).unwrap();
            for rows in [4, 9, 16] {
                let all = mix(&backend, &p, &weights, rows, 11).unwrap();
                let [row, injected] = [p.hidden, p.streams].map(|n| n * dtype.size_bytes());
                let name = |part: &str| format!("{dtype:?}, {size:?}, {rows}, {part}");
                same(&name("input"), &all.input[..row], &alone.input, dtype);
                same(&name("merged"), &all.merged[..row], &alone.merged, dtype);
                same(
                    &name("inject"),
                    &all.inject[..injected],
                    &alone.inject,
                    dtype,
                );
            }
        }
    }
}

#[test]
fn launches_apart_change_nothing_and_are_timed_each() {
    let p = params(DType::BF16, SIZES[2]);
    let weights = mixers(&metal(), &p, DType::BF16);
    let together = mix(&metal(), &p, &weights, 4, 13).unwrap();
    let backend = metal().with_launches_apart(true);
    assert_eq!(
        mix(&backend, &p, &weights, 4, 13).unwrap().input,
        together.input
    );
    let width = p.streams * p.hidden;
    let streams = upload(&backend, p.dtype, &[4, width], &values(4 * width, 13, 2.0));
    let mut input = backend.alloc(&p.rows(4)).unwrap();
    let queue = backend.new_timed_queue().unwrap();
    let mut batch = queue.batch();
    let id = batch.id();
    Residual::<GatedStreams>::enter(
        &backend,
        &mut batch,
        &p,
        &weights[0],
        &streams,
        None,
        &mut input,
    )
    .unwrap();
    queue.commit(batch).wait_host().unwrap();
    let launches: Vec<_> = queue
        .take_times(id)
        .into_iter()
        .map(|ran| ran.launches)
        .collect();
    assert_eq!(launches, [["gated_norm"], ["gated_low"], ["gated_up"]]);
}

/// `buffer`'s values in a buffer that starts 4 bytes into its memory.
fn shifted(
    backend: &Backend,
    buffer: &rheon_backend_metal::Buffer,
    desc: &TensorDesc,
) -> rheon_backend_metal::Buffer {
    let word = TensorDesc::new(DType::F32, [1]);
    let first = backend.alloc_with_room(&word, desc.byte_len()).unwrap();
    let mut after = backend.alloc_after(&first, desc).unwrap().unwrap();
    after.overwrite(&buffer.to_bytes()).unwrap();
    after
}

#[test]
fn matrices_that_start_off_their_alignment_give_the_same_bytes() {
    let backend = metal();
    let p = params(DType::BF16, SIZES[2]);
    let width = p.streams * p.hidden;
    let weights = mixers(&backend, &p, DType::BF16);
    let want = mix(&backend, &p, &weights, 3, 17).unwrap();
    let [layer, last] = weights;
    let shift = |w: GatedWeights<Backend>| {
        let desc = |shape: [usize; 2]| TensorDesc::new(DType::BF16, shape);
        GatedWeights {
            stored: w.stored,
            down: shifted(&backend, &w.down, &desc([p.rank, width])),
            up: shifted(&backend, &w.up, &desc([width, p.rank])),
            inject: w
                .inject
                .map(|i| shifted(&backend, &i, &desc([p.streams, width]))),
            norm: w.norm,
        }
    };
    let got = mix(&backend, &p, &[shift(layer), shift(last)], 3, 17).unwrap();
    same("input", &got.input, &want.input, DType::BF16);
    same("inject", &got.inject, &want.inject, DType::BF16);
    same("merged", &got.merged, &want.merged, DType::BF16);
}
