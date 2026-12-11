//! Residuals against the CPU's, and against themselves.

#![cfg(target_os = "macos")]

use std::{assert_matches, fmt::Debug};

use rheon_backend_cpu::{Backend as Cpu, Buffer as CpuBuffer};
use rheon_backend_metal::{Backend, Buffer};
use rheon_core::{
    Completion as _, DType, Error, Queue as _, Result, TensorDesc, TensorView, ir::Mix,
};
use rheon_layers_base::Add;
use rheon_layers_residual::{
    ExactResidual, HyperArithmetic, HyperConnections, HyperParams, HyperWeights, Merge, MixesFrom,
    NormRounding, Plain, PlainParams, PlainWeights, PreFrom, Residual, Streams as _, WriteBack,
};
use rows::{bytes, floats, gpu::near, same};

mod rows;

const TYPES: [DType; 2] = [DType::F32, DType::BF16];

/// Made-up values around zero, up to `most`.
fn values(count: usize, seed: usize, most: f32) -> Vec<f32> {
    let mixed = (0..count).map(|i| (seed * 13 + i * 37 + i * i * 7 + i / 11) % 197);
    mixed
        .map(|v| (f32::from(u8::try_from(v).unwrap()) - 98.0) / 98.0 * most)
        .collect()
}

fn upload<B: rheon_core::Backend>(backend: &B, desc: &TensorDesc, values: &[f32]) -> B::Buffer {
    let bytes = bytes(desc.dtype, values);
    let view = TensorView::new(desc.clone(), &bytes).unwrap();
    backend.upload(&view).unwrap()
}

/// A buffer that starts with other values.
fn noise<B: rheon_core::Backend>(backend: &B, desc: &TensorDesc) -> B::Buffer {
    let bytes = vec![0xee; desc.byte_len()];
    let view = TensorView::new(desc.clone(), &bytes).unwrap();
    backend.upload(&view).unwrap()
}

fn f32s(len: usize) -> TensorDesc {
    TensorDesc::new(DType::F32, [len])
}

/// A backend whose buffers can be read.
trait Readable: Debug + Residual<HyperConnections> + Residual<Plain> + Add {
    fn read(buffer: &Self::Buffer) -> Vec<u8>;
}

impl Readable for Backend {
    fn read(buffer: &Buffer) -> Vec<u8> {
        buffer.to_bytes()
    }
}

impl Readable for Cpu {
    fn read(buffer: &CpuBuffer) -> Vec<u8> {
        buffer.to_bytes()
    }
}

/// Runs what `record` records.
fn run<B: Readable, T>(backend: &B, record: impl FnOnce(&mut B::Batch) -> Result<T>) -> T {
    let queue = backend.new_queue().unwrap();
    let mut batch = queue.batch();
    let done = record(&mut batch).unwrap();
    queue.commit(batch).wait_host().unwrap();
    done
}

/// Weights of a sublayer, with mixes up to `most`.
fn weights<B: Readable>(
    backend: &B,
    params: &HyperParams,
    seed: usize,
    most: f32,
) -> HyperWeights<B> {
    let (mixes, width) = (params.mixes(), params.streams * params.hidden);
    let part = |len, seed, most| upload(backend, &f32s(len), &values(len, seed, most));
    #[expect(clippy::cast_precision_loss, reason = "widths are far below 2^24")]
    let each = 4.0 / (width as f32).sqrt();
    HyperWeights {
        norm: part(params.hidden, seed, 1.5),
        mix: part(mixes * width, seed + 1, each),
        base: part(mixes, seed + 2, most),
        scale: upload(backend, &f32s(3), &[0.5 * most, -0.75 * most, 0.625 * most]),
    }
}

/// What entering and leaving a sublayer gives, then entering the next and merging after it.
#[derive(Debug, Default, PartialEq)]
struct Round {
    streams: Vec<u8>,
    input: Vec<u8>,
    post: Vec<u8>,
    comb: Vec<u8>,
    pre: Vec<u8>,
    next: Vec<u8>,
    second: Vec<u8>,
    merged: Vec<u8>,
}

impl Round {
    fn extend(&mut self, row: Self) {
        self.streams.extend(row.streams);
        self.input.extend(row.input);
        self.post.extend(row.post);
        self.comb.extend(row.comb);
        self.pre.extend(row.pre);
        self.next.extend(row.next);
        self.second.extend(row.second);
        self.merged.extend(row.merged);
    }
}

/// The arithmetic choices: the default, each other one alone, and all of them.
const ARITHMETICS: [HyperArithmetic; 7] = {
    let d = HyperArithmetic::DEFAULT;
    [
        d,
        HyperArithmetic {
            pre: PreFrom::Previous,
            ..d
        },
        HyperArithmetic {
            mixes: MixesFrom::Raw,
            ..d
        },
        HyperArithmetic {
            norm: NormRounding::Once,
            ..d
        },
        HyperArithmetic {
            write_back: WriteBack::Once,
            ..d
        },
        HyperArithmetic {
            merge: Merge::ByPre,
            ..d
        },
        HyperArithmetic {
            pre: PreFrom::Previous,
            mixes: MixesFrom::Raw,
            norm: NormRounding::Once,
            write_back: WriteBack::Once,
            merge: Merge::ByPre,
        },
    ]
};

/// Runs rows of `x` through a sublayer whose streams start as `streams`.
fn round<B: Readable>(
    backend: &B,
    params: &HyperParams,
    weights: &HyperWeights<B>,
    x: &[f32],
    streams: &[f32],
) -> Round {
    let rows = x.len() / params.hidden;
    let x = upload(backend, &params.rows(rows), x);
    let old = upload(backend, &params.streams(rows), streams);
    let (mut first, mut next) = (
        noise(backend, &params.streams(rows)),
        noise(backend, &params.streams(rows)),
    );
    let (mut input, mut second, mut merged) = (
        noise(backend, &params.rows(rows)),
        noise(backend, &params.rows(rows)),
        noise(backend, &params.rows(rows)),
    );
    let mix = run(backend, |batch| {
        type Kind = HyperConnections;
        Residual::<Kind>::start(backend, batch, params, &x, &mut first)?;
        let mix = Residual::<Kind>::enter(backend, batch, params, weights, &old, None, &mut input)?;
        Residual::<Kind>::exit(backend, batch, params, &old, &x, &mix, &mut next)?;
        let after = Some(&mix);
        let then =
            Residual::<Kind>::enter(backend, batch, params, weights, &next, after, &mut second)?;
        let norm = &weights.norm;
        Residual::<Kind>::merge(
            backend,
            batch,
            params,
            norm,
            &next,
            Some(&then),
            &mut merged,
        )?;
        Ok(mix)
    });
    let Mix::Buffers(mix) = mix else {
        panic!("{mix:?}")
    };
    Round {
        streams: B::read(&first),
        input: B::read(&input),
        post: B::read(&mix[0]),
        comb: B::read(&mix[1]),
        pre: mix.get(2).map_or_else(Vec::new, B::read),
        next: B::read(&next),
        second: B::read(&second),
        merged: B::read(&merged),
    }
}

/// Shapes: streams, their width, rounds, and the sizes of the mixes.
const SHAPES: [(usize, usize, usize, f32); 12] = [
    (1, 5, 1, 1.0),
    (2, 1, 2, 1.0),
    (3, 8, 4, 2.0),
    (4, 16, 20, 1.0),
    (4, 33, 1, 3.0),
    (4, 1024, 20, 1.0),
    (4, 1030, 3, 1.0),
    (6, 700, 5, 0.0),
    // The most whose matrix a thread has, and more.
    (16, 9, 4, 1.0),
    (17, 9, 4, 1.0),
    // Where `exp` saturates.
    (3, 12, 20, 300.0),
    // The checkpoint's.
    (4, 5120, 20, 1.0),
];

fn params(dtype: DType, at: usize) -> (HyperParams, f32) {
    arithmetic_params(dtype, at, HyperArithmetic::DEFAULT)
}

fn arithmetic_params(dtype: DType, at: usize, arithmetic: HyperArithmetic) -> (HyperParams, f32) {
    let (streams, hidden, rounds, most) = SHAPES[at];
    let params = HyperParams {
        dtype,
        hidden,
        streams,
        norm_eps: 1e-5,
        // It shows wherever it's added.
        mix_eps: 0.03125,
        rounds,
        arithmetic,
    };
    (params, most)
}

fn inputs(params: &HyperParams, rows: usize) -> (Vec<f32>, Vec<f32>) {
    let row = params.hidden * params.streams;
    (
        values(rows * params.hidden, 5, 1.0),
        values(rows * row, 9, 2.0),
    )
}

#[test]
fn hyper_connections_agree_with_the_cpus() {
    let (metal, cpu) = (Backend::new().unwrap(), Cpu::new());
    for (arithmetic, dtype, at) in cases() {
        {
            let (params, most) = arithmetic_params(dtype, at, arithmetic);
            let (x, streams) = inputs(&params, 3);
            let of = |name: &str| format!("{arithmetic:?}, {dtype:?}, {at}, {name}");
            let got = round(
                &metal,
                &params,
                &weights(&metal, &params, 3, most),
                &x,
                &streams,
            );
            let want = round(
                &cpu,
                &params,
                &weights(&cpu, &params, 3, most),
                &x,
                &streams,
            );
            same(&of("start"), &got.streams, &want.streams, dtype);
            let part = if dtype == DType::F32 {
                2e-4
            } else {
                1.0 / 64.0
            };
            for (name, dtype, part, got, want) in [
                ("post", DType::F32, 2e-4, &got.post, &want.post),
                ("comb", DType::F32, 2e-4, &got.comb, &want.comb),
                ("pre", DType::F32, 2e-4, &got.pre, &want.pre),
                ("input", dtype, part, &got.input, &want.input),
                ("next", dtype, part, &got.next, &want.next),
                ("second", dtype, part, &got.second, &want.second),
                ("merged", dtype, part, &got.merged, &want.merged),
            ] {
                near(&of(name), &floats(dtype, got), &floats(dtype, want), part);
            }
        }
    }
}

/// Each arithmetic choice with each type and shape.
fn cases() -> impl Iterator<Item = (HyperArithmetic, DType, usize)> {
    ARITHMETICS.into_iter().flat_map(|arithmetic| {
        TYPES
            .into_iter()
            .flat_map(move |dtype| (0..SHAPES.len()).map(move |at| (arithmetic, dtype, at)))
    })
}

/// Products, sums and roundings alone, from the same mix.
#[test]
fn streams_after_a_sublayer_equal_the_cpus() {
    fn exit<B: Readable>(
        backend: &B,
        params: &HyperParams,
        [post, comb]: [&[f32]; 2],
        output: &[f32],
        streams: &[f32],
    ) -> Vec<u8> {
        let rows = output.len() / params.hidden;
        let mix = Mix::Buffers(vec![
            upload(backend, &params.post(rows), post),
            upload(backend, &params.comb(rows), comb),
        ]);
        let output = upload(backend, &params.rows(rows), output);
        let streams = upload(backend, &params.streams(rows), streams);
        let mut next = noise(backend, &params.streams(rows));
        run(backend, |batch| {
            Residual::<HyperConnections>::exit(
                backend, batch, params, &streams, &output, &mix, &mut next,
            )
        });
        B::read(&next)
    }
    let (metal, cpu) = (Backend::new().unwrap(), Cpu::new());
    for (arithmetic, dtype, at) in cases() {
        {
            let (params, _) = arithmetic_params(dtype, at, arithmetic);
            let (output, streams) = inputs(&params, 2);
            let post = values(2 * params.streams, 31, 1.7);
            let comb = values(2 * params.streams * params.streams, 37, 1.3);
            let mix = [&post[..], &comb[..]];
            let got = exit(&metal, &params, mix, &output, &streams);
            let want = exit(&cpu, &params, mix, &output, &streams);
            same(
                &format!("{arithmetic:?}, {dtype:?}, {at}"),
                &got,
                &want,
                dtype,
            );
        }
    }
}

#[test]
fn a_row_does_not_depend_on_the_others() {
    fn exact<B: ExactResidual<HyperConnections> + ExactResidual<Plain>>(_: &B) {}
    let metal = Backend::new().unwrap();
    exact(&metal);
    for (arithmetic, dtype, at) in cases() {
        {
            let (params, most) = arithmetic_params(dtype, at, arithmetic);
            let weights = weights(&metal, &params, 3, most);
            // More rows than a threadgroup of those that make the mixes.
            let rows = if params.hidden < 100 { 35 } else { 4 };
            let (x, streams) = inputs(&params, rows);
            let all = round(&metal, &params, &weights, &x, &streams);
            let width = params.hidden * params.streams;
            let mut alone = Round::default();
            for (x, streams) in x.chunks(params.hidden).zip(streams.chunks(width)) {
                alone.extend(round(&metal, &params, &weights, x, streams));
            }
            assert!(all == alone, "{arithmetic:?}, {dtype:?}, {at}");
        }
    }
}

/// The streams after a sublayer, the next one's input, and its mix.
fn step<B: Readable>(backend: &B, params: &HyperParams, fused: bool) -> [Vec<u8>; 4] {
    type Kind = HyperConnections;
    let (output, streams) = inputs(params, 2);
    let old = upload(backend, &params.streams(2), &streams);
    let output = upload(backend, &params.rows(2), &output);
    let (a, z) = (
        weights(backend, params, 3, 1.0),
        weights(backend, params, 41, 1.5),
    );
    let mut first = noise(backend, &params.rows(2));
    let mut next = noise(backend, &params.streams(2));
    let mut input = noise(backend, &params.rows(2));
    let mix = run(backend, |batch| {
        let mix = Residual::<Kind>::enter(backend, batch, params, &a, &old, None, &mut first)?;
        if fused {
            Residual::<Kind>::step(
                backend, batch, params, &z, &old, &output, &mix, &mut next, &mut input,
            )
        } else {
            Residual::<Kind>::exit(backend, batch, params, &old, &output, &mix, &mut next)?;
            Residual::<Kind>::enter(backend, batch, params, &z, &next, None, &mut input)
        }
    });
    let Mix::Buffers(mix) = mix else {
        panic!("{mix:?}")
    };
    [&next, &input, &mix[0], &mix[1]].map(B::read)
}

#[test]
fn a_step_is_an_exit_then_an_enter() {
    let metal = Backend::new().unwrap();
    for dtype in TYPES {
        let (params, _) = params(dtype, 3);
        assert_eq!(step(&metal, &params, true), step(&metal, &params, false));
    }
}

/// Work that came before it stays.
#[test]
fn a_step_that_fails_records_nothing() {
    fn check<B: Readable>(backend: &B) {
        type Kind = HyperConnections;
        let (params, _) = params(DType::BF16, 2);
        let (output, streams) = inputs(&params, 2);
        let old = upload(backend, &params.streams(2), &streams);
        let output = upload(backend, &params.rows(2), &output);
        let good = weights(backend, &params, 3, 1.0);
        let bad = HyperWeights {
            scale: upload(backend, &f32s(2), &[1.0, 1.0]),
            ..weights(backend, &params, 3, 1.0)
        };
        let mut first = noise(backend, &params.rows(2));
        let mut next = noise(backend, &params.streams(2));
        let mut input = noise(backend, &params.rows(2));
        run(backend, |batch| {
            let mix =
                Residual::<Kind>::enter(backend, batch, &params, &good, &old, None, &mut first)?;
            let failed = Residual::<Kind>::step(
                backend, batch, &params, &bad, &old, &output, &mix, &mut next, &mut input,
            );
            assert_matches!(failed, Err(Error::Shape(_)));
            Ok(())
        });
        for buffer in [&next, &input] {
            assert!(B::read(buffer).iter().all(|byte| *byte == 0xee));
        }
        assert!(B::read(&first).iter().any(|byte| *byte != 0xee));
    }
    check(&Backend::new().unwrap());
    check(&Cpu::new());
}

#[test]
fn plain_residuals_equal_a_copy_a_norm_and_a_sum() {
    fn check<B: Readable>(backend: &B, dtype: DType) -> [Vec<u8>; 3] {
        let params = PlainParams {
            dtype,
            hidden: 33,
            norm_eps: 1e-5,
            rounding: NormRounding::Twice,
        };
        let part = |seed| upload(backend, &params.rows(3), &values(3 * 33, seed, 2.0));
        let (x, output) = (part(1), part(2));
        let weights = PlainWeights {
            norm: upload(backend, &f32s(33), &values(33, 3, 1.5)),
        };
        let mut made = [(); 3].map(|()| noise(backend, &params.rows(3)));
        let [streams, input, next] = &mut made;
        run(backend, |batch| {
            Residual::<Plain>::start(backend, batch, &params, &x, streams)?;
            let mix =
                Residual::<Plain>::enter(backend, batch, &params, &weights, streams, None, input)?;
            assert_matches!(mix, Mix::Unit);
            Residual::<Plain>::exit(backend, batch, &params, streams, &output, &mix, next)
        });
        let [streams, _, _] = &made;
        assert_eq!(B::read(streams), B::read(&x));
        made.each_ref().map(B::read)
    }
    for dtype in TYPES {
        let got = check(&Backend::new().unwrap(), dtype);
        let want = check(&Cpu::new(), dtype);
        let part = if dtype == DType::F32 {
            1e-5
        } else {
            1.0 / 128.0
        };
        near(
            "norm",
            &floats(dtype, &got[1]),
            &floats(dtype, &want[1]),
            part,
        );
        same("sum", &got[2], &want[2], dtype);
    }
}

/// Each size of a call, off by one value.
#[test]
fn calls_that_do_not_fit_are_refused() {
    fn check<B: Readable>(backend: &B) {
        type Kind = HyperConnections;
        let params = params(DType::F32, 2).0;
        let (s, d, rows) = (params.streams, params.hidden, 2);
        let alloc = |len: usize| backend.alloc(&f32s(len)).unwrap();
        let mut batch = backend.new_queue().unwrap().batch();
        // Streams, rows, the norm, the mixing matrix, its offsets and scales, the write-back weights and matrices.
        let good = [
            rows * s * d,
            rows * d,
            d,
            params.mixes() * s * d,
            params.mixes(),
            3,
            rows * s,
            rows * s * s,
        ];
        let mut calls = |n: [usize; 8]| {
            let streams = alloc(n[0]);
            let (x, mut out, mut next) = (alloc(n[1]), alloc(n[1]), alloc(rows * s * d));
            let weights = HyperWeights {
                norm: alloc(n[2]),
                mix: alloc(n[3]),
                base: alloc(n[4]),
                scale: alloc(n[5]),
            };
            let mix = Mix::Buffers(vec![alloc(n[6]), alloc(n[7])]);
            let batch = &mut batch;
            let mut started = alloc(n[0]);
            [
                Residual::<Kind>::start(backend, batch, &params, &x, &mut started),
                Residual::<Kind>::enter(
                    backend, batch, &params, &weights, &streams, None, &mut out,
                )
                .map(|_| ()),
                Residual::<Kind>::exit(backend, batch, &params, &streams, &x, &mix, &mut next),
                Residual::<Kind>::merge(
                    backend,
                    batch,
                    &params,
                    &weights.norm,
                    &streams,
                    None,
                    &mut out,
                ),
            ]
        };
        assert!(calls(good).iter().all(Result::is_ok));
        // Which calls use each size.
        let used: [&[usize]; 8] = [
            &[0, 1, 2, 3],
            &[0, 1, 2, 3],
            &[1, 3],
            &[1],
            &[1],
            &[1],
            &[2],
            &[2],
        ];
        for (at, used) in used.into_iter().enumerate() {
            for size in [good[at] - 1, good[at] + 1] {
                let mut sizes = good;
                sizes[at] = size;
                for (call, done) in calls(sizes).into_iter().enumerate() {
                    let failed = matches!(done, Err(Error::Shape(_)));
                    assert_eq!(failed, used.contains(&call), "{at}, {size}, {call}");
                }
            }
        }
        let mut next = alloc(rows * s * d + 1);
        let (streams, x) = (alloc(good[0]), alloc(good[1]));
        for mix in [
            Mix::Unit,
            Mix::Buffers(vec![alloc(good[6])]),
            Mix::Buffers(vec![alloc(good[6]), alloc(good[7])]),
        ] {
            let done =
                Residual::<Kind>::exit(backend, &mut batch, &params, &streams, &x, &mix, &mut next);
            assert_matches!(done, Err(Error::Shape(_)));
        }
        for (streams, hidden) in [(0, d), (s, 0), (usize::MAX / 2, d), (s, usize::MAX / 2)] {
            let params = HyperParams {
                streams,
                hidden,
                ..params
            };
            let mut out = alloc(good[0]);
            let done = Residual::<Kind>::start(backend, &mut batch, &params, &x, &mut out);
            assert_matches!(done, Err(Error::Shape(_)));
        }
    }
    check(&Backend::new().unwrap());
    check(&Cpu::new());
}
