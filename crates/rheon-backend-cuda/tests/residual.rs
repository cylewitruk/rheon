//! Residual streams, plain and hyper-connections, against the CPU backend; and rows that don't depend on the others, on the device.

use rheon_core::{Backend, Completion as _, DType, Queue as _, ReadBack, Result, ir::Mix};
use rheon_layers_residual::{
    HyperArithmetic, HyperConnections, HyperParams, HyperWeights, Merge, MixesFrom, NormRounding,
    Plain, PlainParams, PlainWeights, PreFrom, Residual, Streams as _, WriteBack,
};
use values::{floats, function_limit, near, pattern, same};

mod layers;
mod values;

use layers::{noise, read, upload, values as made_up};

type Cpu = rheon_backend_cpu::Backend;
/// The device's backend, made only by [`device`].
type Device = rheon_backend_cuda::Backend;

fn device() -> Device {
    Device::new().unwrap()
}

const DTYPES: [DType; 2] = [DType::F32, DType::BF16];

trait Residuals: Residual<Plain> + Residual<HyperConnections> + ReadBack {}

impl<B: Residual<Plain> + Residual<HyperConnections> + ReadBack> Residuals for B {}

fn hyper(dtype: DType, rounds: usize) -> HyperParams {
    HyperParams {
        dtype,
        hidden: 10,
        streams: 4,
        norm_eps: 1e-6,
        mix_eps: 1e-6,
        rounds,
        arithmetic: HyperArithmetic::DEFAULT,
    }
}

fn hyper_weights<B: Backend>(backend: &B, p: &HyperParams) -> HyperWeights<B> {
    let f32s = |len: usize, seed: usize, scale: f32| {
        upload(backend, DType::F32, &made_up(len, seed, scale))
    };
    HyperWeights {
        norm: f32s(p.hidden, 7, 120.0),
        mix: f32s(p.mixes() * p.streams * p.hidden, 11, 300.0),
        base: f32s(p.mixes(), 13, 200.0),
        scale: f32s(3, 17, 60.0),
    }
}

/// What a sublayer's mix and write-back are: the input, the write-back weights, the stream-mixing matrices and the streams after it.
const PARTS: [(&str, bool); 4] = [
    ("input", true),
    ("post", false),
    ("comb", false),
    ("streams", true),
];

/// Starts the streams of `rows` rows, then runs two sublayers whose outputs are made up between their enter and exit, so that the
/// second's streams differ, and merges: each sublayer's [`PARTS`], then the merged rows.
fn hyper_layer<B: Residuals>(backend: &B, p: &HyperParams, rows: usize) -> Vec<Vec<u8>> {
    let w = hyper_weights(backend, p);
    let size = p.dtype.size_bytes();
    let x = upload(backend, p.dtype, &pattern(rows * p.hidden, 3));
    let streams = || noise(backend, rows * p.streams * p.hidden * size);
    let mut all = [streams(), streams(), streams()];
    let mut merged = noise(backend, rows * p.hidden * size);
    let queue = backend.new_queue().unwrap();
    let mut batch = queue.batch();
    let mut kept = Vec::new();
    Residual::<HyperConnections>::start(backend, &mut batch, p, &x, &mut all[0]).unwrap();
    for (layer, seed) in [(0, 5), (1, 9)] {
        let output = upload(backend, p.dtype, &pattern(rows * p.hidden, seed));
        let mut input = noise(backend, rows * p.hidden * size);
        let (before, after) = all.split_at_mut(layer + 1);
        let mix = Residual::<HyperConnections>::enter(
            backend,
            &mut batch,
            p,
            &w,
            &before[layer],
            None,
            &mut input,
        )
        .unwrap();
        Residual::<HyperConnections>::exit(
            backend,
            &mut batch,
            p,
            &before[layer],
            &output,
            &mix,
            &mut after[0],
        )
        .unwrap();
        let Mix::Buffers(mix) = mix else {
            panic!("a hyper-connection keeps its mix")
        };
        kept.push((input, mix));
    }
    Residual::<HyperConnections>::merge(
        backend,
        &mut batch,
        p,
        &w.norm,
        &all[2],
        None,
        &mut merged,
    )
    .unwrap();
    queue.commit(batch).wait_host().unwrap();
    let mut out = Vec::new();
    for ((input, mix), streams) in kept.iter().zip(&all[1..]) {
        out.extend([
            read(backend, input),
            read(backend, &mix[0]),
            read(backend, &mix[1]),
            read(backend, streams),
        ]);
    }
    out.push(read(backend, &merged));
    out
}

#[test]
#[ignore = "needs a CUDA device"]
fn hyper_connections_agree_with_the_cpus() {
    let (cuda, cpu) = (device(), Cpu::new());
    for dtype in DTYPES {
        for rounds in [0, 1, 3, 20] {
            let p = hyper(dtype, rounds);
            let (got, want) = (hyper_layer(&cuda, &p, 5), hyper_layer(&cpu, &p, 5));
            let parts = PARTS.iter().chain(&PARTS).chain(&[("merged", true)]);
            for (at, ((part, activations), (got, want))) in
                parts.zip(got.iter().zip(&want)).enumerate()
            {
                // `exp` in each sigmoid and softmax is the device's own, and a mix that moves a step moves what it weighs.
                let (kind, limit) = if *activations {
                    (dtype, 4 * function_limit(dtype))
                } else {
                    (DType::F32, 4 * function_limit(DType::F32))
                };
                same(
                    kind,
                    got,
                    want,
                    limit,
                    &format!("{dtype:?}, {rounds} rounds, {part} {at}"),
                );
            }
        }
    }
}

/// A row's bytes are the same alone as among others.
#[test]
#[ignore = "needs a CUDA device"]
fn a_row_does_not_depend_on_the_others() {
    let cuda = device();
    for dtype in DTYPES {
        let p = hyper(dtype, 3);
        let all = hyper_layer(&cuda, &p, 5);
        let one = hyper_layer(&cuda, &p, 1);
        for (all, one) in all.iter().zip(&one) {
            assert_eq!(all[..one.len()], one[..], "{dtype:?}");
        }
    }
}

fn plain_layer<B: Residuals>(backend: &B, p: &PlainParams, rows: usize) -> [Vec<u8>; 3] {
    let size = p.dtype.size_bytes();
    let w = PlainWeights {
        norm: upload(backend, DType::F32, &made_up(p.hidden, 7, 120.0)),
    };
    let x = upload(backend, p.dtype, &pattern(rows * p.hidden, 3));
    let output = upload(backend, p.dtype, &pattern(rows * p.hidden, 5));
    let [mut streams, mut next, mut input, mut merged] =
        [(); 4].map(|()| noise(backend, rows * p.hidden * size));
    let queue = backend.new_queue().unwrap();
    let mut batch = queue.batch();
    Residual::<Plain>::start(backend, &mut batch, p, &x, &mut streams).unwrap();
    let mix =
        Residual::<Plain>::enter(backend, &mut batch, p, &w, &streams, None, &mut input).unwrap();
    let Mix::Unit = mix else {
        panic!("a plain residual keeps no mix")
    };
    Residual::<Plain>::exit(backend, &mut batch, p, &streams, &output, &mix, &mut next).unwrap();
    Residual::<Plain>::merge(backend, &mut batch, p, &w.norm, &next, None, &mut merged).unwrap();
    queue.commit(batch).wait_host().unwrap();
    [&input, &next, &merged].map(|b| read(backend, b))
}

/// A copy, a norm and a sum: the CPU's bytes.
#[test]
#[ignore = "needs a CUDA device"]
fn plain_residuals_equal_the_cpus() {
    let (cuda, cpu) = (device(), Cpu::new());
    for dtype in DTYPES {
        for rounding in [NormRounding::Twice, NormRounding::Once] {
            let p = PlainParams {
                dtype,
                hidden: 37,
                norm_eps: 1e-5,
                rounding,
            };
            assert_eq!(p.count(), 1);
            let (got, want) = (plain_layer(&cuda, &p, 4), plain_layer(&cpu, &p, 4));
            for (got, want) in got.iter().zip(&want) {
                same(dtype, got, want, 0, &format!("{dtype:?}, {rounding:?}"));
            }
        }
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

/// Shapes: streams, their width, rounds, and the size of the mixes' offsets and scales.
const SHAPES: [(usize, usize, usize, f32); 8] = [
    (1, 5, 1, 1.0),
    (2, 1, 2, 1.0),
    (3, 8, 4, 2.0),
    (4, 33, 1, 3.0),
    (6, 700, 5, 0.0),
    (17, 9, 4, 1.0),
    // Where `exp` saturates.
    (3, 12, 20, 300.0),
    // The checkpoint's.
    (4, 5120, 20, 1.0),
];

/// Each arithmetic choice with each type and shape.
fn cases() -> impl Iterator<Item = (HyperArithmetic, DType, usize)> {
    ARITHMETICS.into_iter().flat_map(|arithmetic| {
        DTYPES
            .into_iter()
            .flat_map(move |dtype| (0..SHAPES.len()).map(move |at| (arithmetic, dtype, at)))
    })
}

fn arithmetic_params(dtype: DType, at: usize, arithmetic: HyperArithmetic) -> (HyperParams, f32) {
    let (streams, hidden, rounds, most) = SHAPES[at];
    let params = HyperParams {
        dtype,
        hidden,
        streams,
        norm_eps: 1e-5,
        // It shows wherever it's added.
        mix_eps: 0.031_25,
        rounds,
        arithmetic,
    };
    (params, most)
}

/// `count` made-up values in `[-most, most]`.
fn up_to(count: usize, seed: usize, most: f32) -> Vec<f32> {
    let values = made_up(count, seed, 98.0);
    values.into_iter().map(|v| v * most).collect()
}

/// Weights of a sublayer, with offsets and scales of the mixes up to `most`.
fn weights<B: Backend>(
    backend: &B,
    params: &HyperParams,
    seed: usize,
    most: f32,
) -> HyperWeights<B> {
    let (mixes, width) = (params.mixes(), params.streams * params.hidden);
    let part = |len, seed, most| upload(backend, DType::F32, &up_to(len, seed, most));
    #[expect(clippy::cast_precision_loss, reason = "widths are far below 2^24")]
    let each = 4.0 / (width as f32).sqrt();
    HyperWeights {
        norm: part(params.hidden, seed, 1.5),
        mix: part(mixes * width, seed + 1, each),
        base: part(mixes, seed + 2, most),
        scale: upload(
            backend,
            DType::F32,
            &[0.5 * most, -0.75 * most, 0.625 * most],
        ),
    }
}

/// Rows of a sublayer's output and of the streams it starts from.
fn inputs(params: &HyperParams, rows: usize) -> (Vec<f32>, Vec<f32>) {
    let width = params.hidden * params.streams;
    (
        up_to(rows * params.hidden, 5, 1.0),
        up_to(rows * width, 9, 2.0),
    )
}

/// What entering and leaving a sublayer gives, then entering the next with the first's mix, and merging by the second's.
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

    /// Each part's name, type and bytes.
    fn parts(&self, dtype: DType) -> [(&'static str, DType, &[u8]); 8] {
        [
            ("streams", dtype, &self.streams),
            ("input", dtype, &self.input),
            ("post", DType::F32, &self.post),
            ("comb", DType::F32, &self.comb),
            ("pre", DType::F32, &self.pre),
            ("next", dtype, &self.next),
            ("second", dtype, &self.second),
            ("merged", dtype, &self.merged),
        ]
    }
}

/// Runs rows of `x` through a sublayer whose streams start as `streams`, then the next sublayer, then merges.
fn round<B: Residuals>(
    backend: &B,
    params: &HyperParams,
    weights: &HyperWeights<B>,
    x: &[f32],
    streams: &[f32],
) -> Round {
    type Kind = HyperConnections;
    let rows = x.len() / params.hidden;
    let (row, all) = (params.rows(rows), params.streams(rows));
    let x = upload(backend, params.dtype, x);
    let old = upload(backend, params.dtype, streams);
    let [mut first, mut next] = [(); 2].map(|()| noise(backend, all.byte_len()));
    let [mut input, mut second, mut merged] = [(); 3].map(|()| noise(backend, row.byte_len()));
    let mix = run(backend, |batch| {
        Residual::<Kind>::start(backend, batch, params, &x, &mut first)?;
        let mix = Residual::<Kind>::enter(backend, batch, params, weights, &old, None, &mut input)?;
        Residual::<Kind>::exit(backend, batch, params, &old, &x, &mix, &mut next)?;
        let after = Some(&mix);
        let then =
            Residual::<Kind>::enter(backend, batch, params, weights, &next, after, &mut second)?;
        let norm = &weights.norm;
        let last = Some(&then);
        Residual::<Kind>::merge(backend, batch, params, norm, &next, last, &mut merged)?;
        Ok(mix)
    })
    .unwrap();
    let Mix::Buffers(mix) = mix else {
        panic!("a hyper-connection keeps its mix")
    };
    Round {
        streams: read(backend, &first),
        input: read(backend, &input),
        post: read(backend, &mix[0]),
        comb: read(backend, &mix[1]),
        pre: mix.get(2).map_or_else(Vec::new, |pre| read(backend, pre)),
        next: read(backend, &next),
        second: read(backend, &second),
        merged: read(backend, &merged),
    }
}

/// Runs what `record` records.
fn run<B: Backend, T>(backend: &B, record: impl FnOnce(&mut B::Batch) -> Result<T>) -> Result<T> {
    let queue = backend.new_queue()?;
    let mut batch = queue.batch();
    let done = record(&mut batch)?;
    queue.commit(batch).wait_host()?;
    Ok(done)
}

/// Every part of a round near the CPU's: where `exp` enters, the mixes, and all that they weigh.
#[track_caller]
fn near_rounds(name: &str, dtype: DType, got: &Round, want: &Round) {
    let part = if dtype == DType::F32 {
        2e-4
    } else {
        1.0 / 64.0
    };
    assert_eq!(got.streams, want.streams, "{name}: start");
    for ((what, kind, got), (_, _, want)) in got.parts(dtype).into_iter().zip(want.parts(dtype)) {
        let part = if kind == DType::F32 { 2e-4 } else { part };
        near(
            &format!("{name}, {what}"),
            &floats(kind, got),
            &floats(kind, want),
            part,
        );
    }
}

#[test]
#[ignore = "needs a CUDA device"]
fn hyper_connections_of_each_arithmetic_agree_with_the_cpus() {
    let (cuda, cpu) = (device(), Cpu::new());
    for (arithmetic, dtype, at) in cases() {
        let (params, most) = arithmetic_params(dtype, at, arithmetic);
        let (x, streams) = inputs(&params, 3);
        let got = round(
            &cuda,
            &params,
            &weights(&cuda, &params, 3, most),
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
        assert_eq!(got.pre.is_empty(), !arithmetic.carries_pre());
        near_rounds(
            &format!("{arithmetic:?}, {dtype:?}, {at}"),
            dtype,
            &got,
            &want,
        );
    }
}

/// Products, sums and roundings alone, from the same mix: the CPU's bytes.
#[test]
#[ignore = "needs a CUDA device"]
fn streams_after_a_sublayer_equal_the_cpus() {
    fn exit<B: Residuals>(
        backend: &B,
        params: &HyperParams,
        [post, comb]: [&[f32]; 2],
        output: &[f32],
        streams: &[f32],
    ) -> Vec<u8> {
        let rows = output.len() / params.hidden;
        let mix = Mix::Buffers(vec![
            upload(backend, DType::F32, post),
            upload(backend, DType::F32, comb),
        ]);
        let output = upload(backend, params.dtype, output);
        let streams = upload(backend, params.dtype, streams);
        let mut next = noise(backend, params.streams(rows).byte_len());
        run(backend, |batch| {
            Residual::<HyperConnections>::exit(
                backend, batch, params, &streams, &output, &mix, &mut next,
            )
        })
        .unwrap();
        read(backend, &next)
    }
    let (cuda, cpu) = (device(), Cpu::new());
    for (arithmetic, dtype, at) in cases() {
        let (params, _) = arithmetic_params(dtype, at, arithmetic);
        let (output, streams) = inputs(&params, 2);
        let post = up_to(2 * params.streams, 31, 1.7);
        let comb = up_to(2 * params.streams * params.streams, 37, 1.3);
        let mix = [&post[..], &comb[..]];
        let got = exit(&cuda, &params, mix, &output, &streams);
        let want = exit(&cpu, &params, mix, &output, &streams);
        same(
            dtype,
            &got,
            &want,
            0,
            &format!("{arithmetic:?}, {dtype:?}, {at}"),
        );
    }
}

/// Each choice changes only what it governs: the other parts keep the default's bytes.
#[test]
#[ignore = "needs a CUDA device"]
fn a_choice_keeps_the_defaults_bytes_elsewhere() {
    let (cuda, cpu) = (device(), Cpu::new());
    for dtype in DTYPES {
        for at in [3, SHAPES.len() - 1] {
            let (default, most) = arithmetic_params(dtype, at, HyperArithmetic::DEFAULT);
            let (x, streams) = inputs(&default, 3);
            let cuda_weights = weights(&cuda, &default, 3, most);
            let of = |params: &HyperParams| round(&cuda, params, &cuda_weights, &x, &streams);
            let base = of(&default);
            let cpu_base = round(
                &cpu,
                &default,
                &weights(&cpu, &default, 3, most),
                &x,
                &streams,
            );
            near_rounds(
                &format!("default, {dtype:?}, {at}"),
                dtype,
                &base,
                &cpu_base,
            );
            // Each choice, and the parts that it leaves as they are.
            let kept: [(HyperArithmetic, &[&str]); 4] = [
                (
                    ARITHMETICS[1],
                    &["streams", "post", "comb", "next", "merged"],
                ),
                (ARITHMETICS[3], &["streams", "post", "comb", "next"]),
                (ARITHMETICS[4], &["streams", "input", "post", "comb"]),
                (
                    ARITHMETICS[5],
                    &["streams", "input", "post", "comb", "next", "second"],
                ),
            ];
            for (arithmetic, kept) in kept {
                let params = HyperParams {
                    arithmetic,
                    ..default
                };
                let got = of(&params);
                let parts = got.parts(dtype).into_iter().zip(base.parts(dtype));
                for ((what, _, got), (_, _, want)) in
                    parts.filter(|((what, ..), _)| kept.contains(what))
                {
                    assert_eq!(got, want, "{arithmetic:?}, {dtype:?}, {at}, {what}");
                }
            }
        }
    }
}

/// A row's bytes are the same alone as among others, with each arithmetic.
#[test]
#[ignore = "needs a CUDA device"]
fn a_row_of_each_arithmetic_does_not_depend_on_the_others() {
    let (cuda, cpu) = (device(), Cpu::new());
    for (arithmetic, dtype, at) in cases() {
        let (params, most) = arithmetic_params(dtype, at, arithmetic);
        let weights_of = weights(&cuda, &params, 3, most);
        // More rows than a block of those that make the mixes.
        let rows = if params.hidden < 100 { 300 } else { 4 };
        let (x, streams) = inputs(&params, rows);
        let all = round(&cuda, &params, &weights_of, &x, &streams);
        let name = format!("{arithmetic:?}, {dtype:?}, {at}");
        let want = round(
            &cpu,
            &params,
            &weights(&cpu, &params, 3, most),
            &x,
            &streams,
        );
        near_rounds(&name, dtype, &all, &want);
        let width = params.hidden * params.streams;
        let mut alone = Round::default();
        for (x, streams) in x.chunks(params.hidden).zip(streams.chunks(width)).take(5) {
            alone.extend(round(&cuda, &params, &weights_of, x, streams));
        }
        for ((what, _, all), (_, _, alone)) in all.parts(dtype).into_iter().zip(alone.parts(dtype))
        {
            assert_eq!(all[..alone.len()], alone[..], "{name}, {what}");
        }
    }
}

/// The streams after a sublayer and the next one's input, from an exit then an enter, fused or not.
fn step<B: Residuals>(backend: &B, p: &HyperParams, fused: bool) -> [Vec<u8>; 2] {
    type Kind = HyperConnections;
    let (rows, size) = (3, p.dtype.size_bytes());
    let w = hyper_weights(backend, p);
    let x = upload(backend, p.dtype, &pattern(rows * p.hidden, 3));
    let output = upload(backend, p.dtype, &pattern(rows * p.hidden, 5));
    let [mut streams, mut next] =
        [(); 2].map(|()| noise(backend, rows * p.streams * p.hidden * size));
    let [mut input, mut again] = [(); 2].map(|()| noise(backend, rows * p.hidden * size));
    run(backend, |batch| {
        Residual::<Kind>::start(backend, batch, p, &x, &mut streams)?;
        let mix = Residual::<Kind>::enter(backend, batch, p, &w, &streams, None, &mut input)?;
        if fused {
            Residual::<Kind>::step(
                backend, batch, p, &w, &streams, &output, &mix, &mut next, &mut again,
            )?;
        } else {
            Residual::<Kind>::exit(backend, batch, p, &streams, &output, &mix, &mut next)?;
            let after = Some(&mix);
            Residual::<Kind>::enter(backend, batch, p, &w, &next, after, &mut again)?;
        }
        Ok(())
    })
    .unwrap();
    [read(backend, &next), read(backend, &again)]
}

/// An exit then an enter, fused or not, give the same bytes.
#[test]
#[ignore = "needs a CUDA device"]
fn a_step_is_an_exit_then_an_enter() {
    let (cuda, cpu) = (device(), Cpu::new());
    for arithmetic in ARITHMETICS {
        let p = HyperParams {
            arithmetic,
            ..hyper(DType::BF16, 3)
        };
        let fused = step(&cuda, &p, true);
        assert_eq!(fused, step(&cuda, &p, false), "{arithmetic:?}");
        for (got, want) in fused.iter().zip(step(&cpu, &p, true)) {
            let (got, want) = (floats(p.dtype, got), floats(p.dtype, &want));
            near(&format!("{arithmetic:?}"), &got, &want, 1.0 / 64.0);
        }
    }
}
