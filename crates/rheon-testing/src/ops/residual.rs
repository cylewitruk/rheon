//! Residual streams, plain and hyper-connections, against the CPU's; and rows that don't depend on the others, on the device.

use std::{assert_matches, fmt::Debug};

use rheon_core::{
    Backend, Completion as _, DType, Error, Queue as _, ReadBack, TensorDesc, TensorView, ir::Mix,
};
use rheon_layers::residual::{
    ExactResidual, HyperArithmetic, HyperConnections, HyperParams, HyperWeights, Merge, MixesFrom,
    NormRounding, Plain, PlainParams, PlainWeights, PreFrom, Residual, Streams as _, WriteBack,
};

use super::Pair;
use crate::{
    device::{read_bytes as read, run},
    values::{
        Made, TYPES, around, bytes, floats, function_limit, near_largest as near, pattern, same,
        scaled, within_steps,
    },
};

/// Declares the tests of [`ops::residual`]($crate::ops::residual) on the [`Pair`]($crate::ops::Pair) an expression gives, each with
/// the attributes after it.
#[macro_export]
macro_rules! residual_ops {
    ($pair:expr $(, #[$attr:meta])* $(,)?) => {
        $crate::residual_checks!($pair $(, #[$attr])*);
        $crate::tests_on! {
            [$(#[$attr])*] $pair, [$crate::ops::residual]:
            each_row_of_a_group_does_not_depend_on_the_others,
        }
    };
}

/// Check residual operations before a backend declares exactness.
#[macro_export]
macro_rules! residual_checks {
    ($pair:expr $(, #[$attr:meta])* $(,)?) => {
        $crate::tests_on! {
            [$(#[$attr])*] $pair, [$crate::ops::residual]:
            a_row_does_not_depend_on_the_others,
            plain_residuals_equal_a_copy_a_norm_and_a_sum,
            hyper_connections_of_each_arithmetic_agree_with_the_cpus,
            streams_after_a_sublayer_equal_the_cpus,
            a_choice_keeps_the_defaults_bytes_elsewhere,
            a_row_of_each_arithmetic_does_not_depend_on_the_others,
            a_step_is_an_exit_then_an_enter,
            a_step_that_fails_records_nothing,
            calls_that_do_not_fit_are_refused,
        }
    };
}

/// Declares the tests of [`ops::residual`]($crate::ops::residual) that hold where a device's arithmetic stays within a step or a few of
/// the CPU's, its norms in the CPU's order and its `exp` among it, on the [`Pair`]($crate::ops::Pair) an expression gives, each with
/// the attributes after it.
#[macro_export]
macro_rules! residual_close_ops {
    ($pair:expr $(, #[$attr:meta])* $(,)?) => {
        $crate::tests_on! {
            [$(#[$attr])*] $pair, [$crate::ops::residual]:
            hyper_connections_agree_with_the_cpus,
            plain_residuals_equal_the_cpus,
        }
    };
}

/// What the tests need of a backend.
pub trait Residuals: Debug + Residual<Plain> + Residual<HyperConnections> + ReadBack {}

impl<B: Debug + Residual<Plain> + Residual<HyperConnections> + ReadBack> Residuals for B {}

/// Values on a grid of 98ths of `most`, or of `most` scaled by 98ths.
const VALUES: [(&str, Made); 2] = [("around", around), ("scaled", up_to)];

/// `count` made-up values in `[-most, most]`.
fn up_to(count: usize, seed: usize, most: f32) -> Vec<f32> {
    let values = scaled(count, seed, 98.0);
    values.into_iter().map(|v| v * most).collect()
}

/// A buffer of `values`, described by `desc`.
fn upload<B: Backend>(backend: &B, desc: &TensorDesc, values: &[f32]) -> B::Buffer {
    let bytes = bytes(desc.dtype, values);
    backend
        .upload(&TensorView::new(desc.clone(), &bytes).unwrap())
        .unwrap()
}

/// A buffer described by `desc` that starts with other values.
fn noise<B: Backend>(backend: &B, desc: &TensorDesc) -> B::Buffer {
    let bytes = vec![0xee; desc.byte_len()];
    backend
        .upload(&TensorView::new(desc.clone(), &bytes).unwrap())
        .unwrap()
}

fn f32s(len: usize) -> TensorDesc {
    TensorDesc::new(DType::F32, [len])
}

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
    let part = |len: usize, seed: usize, scale: f32| {
        upload(backend, &f32s(len), &scaled(len, seed, scale))
    };
    HyperWeights {
        norm: part(p.hidden, 7, 120.0),
        mix: part(p.mixes() * p.streams * p.hidden, 11, 300.0),
        base: part(p.mixes(), 13, 200.0),
        scale: part(3, 17, 60.0),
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
    type Kind = HyperConnections;
    let w = hyper_weights(backend, p);
    let x = upload(backend, &p.rows(rows), &pattern(rows * p.hidden, 3));
    let mut all = [(); 3].map(|()| noise(backend, &p.streams(rows)));
    let mut merged = noise(backend, &p.rows(rows));
    let queue = backend.new_queue().unwrap();
    let mut batch = queue.batch();
    let mut kept = Vec::new();

    Residual::<Kind>::start(backend, &mut batch, p, &x, &mut all[0]).unwrap();
    for (layer, seed) in [(0, 5), (1, 9)] {
        let output = upload(backend, &p.rows(rows), &pattern(rows * p.hidden, seed));
        let mut input = noise(backend, &p.rows(rows));
        let (before, after) = all.split_at_mut(layer + 1);
        let streams = &before[layer];
        let mix =
            Residual::<Kind>::enter(backend, &mut batch, p, &w, streams, None, &mut input).unwrap();
        Residual::<Kind>::exit(
            backend,
            &mut batch,
            p,
            streams,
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
    Residual::<Kind>::merge(backend, &mut batch, p, &w.norm, &all[2], None, &mut merged).unwrap();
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

/// Two sublayers and a merge, of rounds of none to many: within a few steps of the CPU's.
pub fn hyper_connections_agree_with_the_cpus<D: Residuals, C: Residuals>(pair: &Pair<D, C>) {
    for dtype in TYPES {
        for rounds in [0, 1, 3, 20] {
            let p = hyper(dtype, rounds);
            let got = hyper_layer(&pair.device, &p, 5);
            let want = hyper_layer(&pair.cpu, &p, 5);
            let parts = PARTS.iter().chain(&PARTS).chain(&[("merged", true)]);
            for (at, ((part, activations), (got, want))) in
                parts.zip(got.iter().zip(&want)).enumerate()
            {
                // `exp` in each sigmoid and softmax is the device's own, and a mix that moves a step moves what it weighs.
                let kind = if *activations { dtype } else { DType::F32 };
                let name = format!("{dtype:?}, {rounds} rounds, {part} {at}");
                within_steps(kind, got, want, 4 * function_limit(kind), &name);
            }
        }
    }
}

/// A row's bytes are the same alone as among others.
pub fn a_row_does_not_depend_on_the_others<D: Residuals, C>(pair: &Pair<D, C>) {
    for dtype in TYPES {
        let p = hyper(dtype, 3);
        let all = hyper_layer(&pair.device, &p, 5);
        let one = hyper_layer(&pair.device, &p, 1);
        for (all, one) in all.iter().zip(&one) {
            assert_eq!(all[..one.len()], one[..], "{dtype:?}");
        }
    }
}

fn plain_layer<B: Residuals>(backend: &B, p: &PlainParams, rows: usize) -> [Vec<u8>; 3] {
    type Kind = Plain;
    let w = PlainWeights {
        norm: upload(backend, &f32s(p.hidden), &scaled(p.hidden, 7, 120.0)),
    };
    let x = upload(backend, &p.rows(rows), &pattern(rows * p.hidden, 3));
    let output = upload(backend, &p.rows(rows), &pattern(rows * p.hidden, 5));
    let [mut streams, mut next, mut input, mut merged] =
        [(); 4].map(|()| noise(backend, &p.rows(rows)));
    run(backend, |batch| {
        Residual::<Kind>::start(backend, batch, p, &x, &mut streams)?;
        let mix = Residual::<Kind>::enter(backend, batch, p, &w, &streams, None, &mut input)?;
        assert_matches!(mix, Mix::Unit, "a plain residual keeps no mix");
        Residual::<Kind>::exit(backend, batch, p, &streams, &output, &mix, &mut next)?;
        Residual::<Kind>::merge(backend, batch, p, &w.norm, &next, None, &mut merged)
    })
    .unwrap();
    [&input, &next, &merged].map(|b| read(backend, b))
}

/// A copy, a norm and a sum, the norm rounded once and twice: the CPU's bytes.
pub fn plain_residuals_equal_the_cpus<D: Residuals, C: Residuals>(pair: &Pair<D, C>) {
    for dtype in TYPES {
        for rounding in [NormRounding::Twice, NormRounding::Once] {
            let p = PlainParams {
                dtype,
                hidden: 37,
                norm_eps: 1e-5,
                rounding,
            };
            assert_eq!(p.count(), 1);
            let got = plain_layer(&pair.device, &p, 4);
            let want = plain_layer(&pair.cpu, &p, 4);
            for (got, want) in got.iter().zip(&want) {
                same(&format!("{dtype:?}, {rounding:?}"), got, want, dtype);
            }
        }
    }
}

/// The streams start as a copy of the rows; the norm is near the CPU's, and the sum its bytes.
pub fn plain_residuals_equal_a_copy_a_norm_and_a_sum<D: Residuals, C: Residuals>(
    pair: &Pair<D, C>,
) {
    fn check<B: Residuals>(backend: &B, dtype: DType) -> [Vec<u8>; 3] {
        let params = PlainParams {
            dtype,
            hidden: 33,
            norm_eps: 1e-5,
            rounding: NormRounding::Twice,
        };
        let part = |seed| upload(backend, &params.rows(3), &around(3 * 33, seed, 2.0));
        let (x, output) = (part(1), part(2));
        let weights = PlainWeights {
            norm: upload(backend, &f32s(33), &around(33, 3, 1.5)),
        };
        let mut made = [(); 3].map(|()| noise(backend, &params.rows(3)));
        let [streams, input, next] = &mut made;
        run(backend, |batch| {
            Residual::<Plain>::start(backend, batch, &params, &x, streams)?;
            let mix =
                Residual::<Plain>::enter(backend, batch, &params, &weights, streams, None, input)?;
            assert_matches!(mix, Mix::Unit);
            Residual::<Plain>::exit(backend, batch, &params, streams, &output, &mix, next)
        })
        .unwrap();
        let [streams, _, _] = &made;
        assert_eq!(read(backend, streams), read(backend, &x));
        made.each_ref().map(|buffer| read(backend, buffer))
    }

    for dtype in TYPES {
        let got = check(&pair.device, dtype);
        let want = check(&pair.cpu, dtype);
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

/// Each arithmetic choice with each type and shape.
fn cases() -> impl Iterator<Item = (HyperArithmetic, DType, usize)> {
    ARITHMETICS.into_iter().flat_map(|arithmetic| {
        TYPES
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

/// Weights of a sublayer, of `values`, with offsets and scales of the mixes up to `most`.
fn weights<B: Backend>(
    backend: &B,
    params: &HyperParams,
    (seed, most): (usize, f32),
    values: Made,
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

/// Rows of a sublayer's output and of the streams it starts from, of `values`.
fn inputs(params: &HyperParams, rows: usize, values: Made) -> (Vec<f32>, Vec<f32>) {
    let width = params.hidden * params.streams;
    (
        values(rows * params.hidden, 5, 1.0),
        values(rows * width, 9, 2.0),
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
    let x = upload(backend, &row, x);
    let old = upload(backend, &all, streams);
    let [mut first, mut next] = [(); 2].map(|()| noise(backend, &all));
    let [mut input, mut second, mut merged] = [(); 3].map(|()| noise(backend, &row));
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

/// A round of `params` from rows of `values`, its weights from `seed`.
fn round_of<B: Residuals>(
    backend: &B,
    (params, most): (&HyperParams, f32),
    rows: usize,
    values: Made,
) -> Round {
    let (x, streams) = inputs(params, rows, values);
    let weights = weights(backend, params, (3, most), values);
    round(backend, params, &weights, &x, &streams)
}

/// The start in the CPU's bytes, and every other part of a round near the CPU's: where `exp` enters, the mixes, and all that they
/// weigh.
#[track_caller]
fn near_rounds(name: &str, dtype: DType, got: &Round, want: &Round) {
    let part = if dtype == DType::F32 {
        2e-4
    } else {
        1.0 / 64.0
    };
    same(
        &format!("{name}: start"),
        &got.streams,
        &want.streams,
        dtype,
    );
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

/// Each arithmetic, type and shape, of both kinds of values: near the CPU's, and with the mix before it only where the arithmetic
/// carries one.
pub fn hyper_connections_of_each_arithmetic_agree_with_the_cpus<D: Residuals, C: Residuals>(
    pair: &Pair<D, C>,
) {
    for (arithmetic, dtype, at) in cases() {
        let (params, most) = arithmetic_params(dtype, at, arithmetic);
        for (kind, values) in VALUES {
            let got = round_of(&pair.device, (&params, most), 3, values);
            let want = round_of(&pair.cpu, (&params, most), 3, values);
            assert_eq!(got.pre.is_empty(), !arithmetic.carries_pre());
            let name = format!("{arithmetic:?}, {dtype:?}, {at}, {kind}");
            near_rounds(&name, dtype, &got, &want);
        }
    }
}

/// Products, sums and roundings alone, from the same mix: the CPU's bytes.
pub fn streams_after_a_sublayer_equal_the_cpus<D: Residuals, C: Residuals>(pair: &Pair<D, C>) {
    fn exit<B: Residuals>(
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
        })
        .unwrap();
        read(backend, &next)
    }

    for (arithmetic, dtype, at) in cases() {
        let (params, _) = arithmetic_params(dtype, at, arithmetic);
        for (kind, values) in VALUES {
            let (output, streams) = inputs(&params, 2, values);
            let post = values(2 * params.streams, 31, 1.7);
            let comb = values(2 * params.streams * params.streams, 37, 1.3);
            let mix = [&post[..], &comb[..]];
            let got = exit(&pair.device, &params, mix, &output, &streams);
            let want = exit(&pair.cpu, &params, mix, &output, &streams);
            let name = format!("{arithmetic:?}, {dtype:?}, {at}, {kind}");
            same(&name, &got, &want, dtype);
        }
    }
}

/// Each choice changes only what it governs: the other parts keep the default's bytes.
pub fn a_choice_keeps_the_defaults_bytes_elsewhere<D: Residuals, C: Residuals>(pair: &Pair<D, C>) {
    let device = &pair.device;
    for dtype in TYPES {
        // A few streams of an odd width, and the checkpoint's.
        for at in [4, SHAPES.len() - 1] {
            let (default, most) = arithmetic_params(dtype, at, HyperArithmetic::DEFAULT);
            let (x, streams) = inputs(&default, 3, up_to);
            let device_weights = weights(device, &default, (3, most), up_to);
            let of = |params: &HyperParams| round(device, params, &device_weights, &x, &streams);
            let base = of(&default);
            let cpu_base = round_of(&pair.cpu, (&default, most), 3, up_to);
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

/// Rows of `params` of `values` and its rows each alone, by `backend`: what all of them give, and what the first `alone` give alone.
fn all_and_alone<B: Residuals>(
    backend: &B,
    (params, most): (&HyperParams, f32),
    (rows, alone): (usize, usize),
    values: Made,
) -> (Round, Round) {
    let weights = weights(backend, params, (3, most), values);
    let (x, streams) = inputs(params, rows, values);
    let all = round(backend, params, &weights, &x, &streams);
    let width = params.hidden * params.streams;
    let mut each = Round::default();
    for (x, streams) in (x.chunks(params.hidden).zip(streams.chunks(width))).take(alone) {
        each.extend(round(backend, params, &weights, x, streams));
    }
    (all, each)
}

/// Checks that each part of `all` begins with `alone`'s.
#[track_caller]
fn begins_with(name: &str, dtype: DType, all: &Round, alone: &Round) {
    let parts = all.parts(dtype).into_iter().zip(alone.parts(dtype));
    for ((what, _, all), (_, _, alone)) in parts {
        assert_eq!(all[..alone.len()], alone[..], "{name}, {what}");
    }
}

/// A row's bytes are the same alone as among 300 others, with each arithmetic, and all of them near the CPU's.
pub fn a_row_of_each_arithmetic_does_not_depend_on_the_others<D: Residuals, C: Residuals>(
    pair: &Pair<D, C>,
) {
    for (arithmetic, dtype, at) in cases() {
        let (params, most) = arithmetic_params(dtype, at, arithmetic);
        // More rows than a block of those that make the mixes.
        let rows = if params.hidden < 100 { 300 } else { 4 };
        let (all, alone) = all_and_alone(&pair.device, (&params, most), (rows, 5), up_to);
        let name = format!("{arithmetic:?}, {dtype:?}, {at}");
        let want = round_of(&pair.cpu, (&params, most), rows, up_to);
        near_rounds(&name, dtype, &all, &want);
        begins_with(&name, dtype, &all, &alone);
    }
}

/// Every row of more than a group of those that make the mixes is the same alone, with each arithmetic: the device's residuals are
/// exact.
pub fn each_row_of_a_group_does_not_depend_on_the_others<D, C>(pair: &Pair<D, C>)
where
    D: Residuals + ExactResidual<HyperConnections> + ExactResidual<Plain>,
{
    check_group_rows(pair);
}

/// Check grouped rows byte for byte without requiring an exactness marker.
pub fn check_group_rows<D: Residuals, C>(pair: &Pair<D, C>) {
    for (arithmetic, dtype, at) in cases() {
        let (params, most) = arithmetic_params(dtype, at, arithmetic);
        let rows = if params.hidden < 100 { 35 } else { 4 };
        let (all, alone) = all_and_alone(&pair.device, (&params, most), (rows, rows), around);
        assert!(all == alone, "{arithmetic:?}, {dtype:?}, {at}");
    }
}

/// The streams after a sublayer and the next one's input, from a start, an enter, then an exit and an enter after its mix, fused or
/// not.
fn step_after_start<B: Residuals>(backend: &B, p: &HyperParams, fused: bool) -> [Vec<u8>; 2] {
    type Kind = HyperConnections;
    let rows = 3;
    let w = hyper_weights(backend, p);
    let x = upload(backend, &p.rows(rows), &pattern(rows * p.hidden, 3));
    let output = upload(backend, &p.rows(rows), &pattern(rows * p.hidden, 5));
    let [mut streams, mut next] = [(); 2].map(|()| noise(backend, &p.streams(rows)));
    let [mut input, mut again] = [(); 2].map(|()| noise(backend, &p.rows(rows)));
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

/// The streams after a sublayer, the next one's input, and its mix, the next sublayer of other weights, fused or not.
fn step_of_two_weights<B: Residuals>(
    backend: &B,
    params: &HyperParams,
    fused: bool,
) -> [Vec<u8>; 4] {
    type Kind = HyperConnections;
    let (output, streams) = inputs(params, 2, around);
    let old = upload(backend, &params.streams(2), &streams);
    let output = upload(backend, &params.rows(2), &output);
    let (a, z) = (
        weights(backend, params, (3, 1.0), around),
        weights(backend, params, (41, 1.5), around),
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
    })
    .unwrap();
    let Mix::Buffers(mix) = mix else {
        panic!("{mix:?}")
    };
    [&next, &input, &mix[0], &mix[1]].map(|buffer| read(backend, buffer))
}

/// An exit then an enter, fused or not, give the same bytes, of each arithmetic and near the CPU's; and so with the next sublayer's own
/// weights.
pub fn a_step_is_an_exit_then_an_enter<D: Residuals, C: Residuals>(pair: &Pair<D, C>) {
    let device = &pair.device;
    for arithmetic in ARITHMETICS {
        let p = HyperParams {
            arithmetic,
            ..hyper(DType::BF16, 3)
        };
        let fused = step_after_start(device, &p, true);
        assert_eq!(fused, step_after_start(device, &p, false), "{arithmetic:?}");
        for (got, want) in fused.iter().zip(step_after_start(&pair.cpu, &p, true)) {
            let (got, want) = (floats(p.dtype, got), floats(p.dtype, &want));
            near(&format!("{arithmetic:?}"), &got, &want, 1.0 / 64.0);
        }
    }

    for dtype in TYPES {
        let (params, _) = arithmetic_params(dtype, 3, HyperArithmetic::DEFAULT);
        assert_eq!(
            step_of_two_weights(device, &params, true),
            step_of_two_weights(device, &params, false),
            "{dtype:?}"
        );
    }
}

/// A step of weights that don't fit fails, and records nothing; work that came before it stays. On the device and the CPU.
pub fn a_step_that_fails_records_nothing<D: Residuals, C: Residuals>(pair: &Pair<D, C>) {
    fn check<B: Residuals>(backend: &B) {
        type Kind = HyperConnections;
        let (params, _) = arithmetic_params(DType::BF16, 2, HyperArithmetic::DEFAULT);
        let (output, streams) = inputs(&params, 2, around);
        let old = upload(backend, &params.streams(2), &streams);
        let output = upload(backend, &params.rows(2), &output);
        let good = weights(backend, &params, (3, 1.0), around);
        let bad = HyperWeights {
            scale: upload(backend, &f32s(2), &[1.0, 1.0]),
            ..weights(backend, &params, (3, 1.0), around)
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
            assert_matches!(failed, Err(Error::Mismatch(_)));
            Ok(())
        })
        .unwrap();
        for buffer in [&next, &input] {
            assert!(read(backend, buffer).iter().all(|byte| *byte == 0xee));
        }
        assert!(read(backend, &first).iter().any(|byte| *byte != 0xee));
    }
    check(&pair.device);
    check(&pair.cpu);
}

/// Each size of a call, off by one value, and calls of other mixes and sizes of streams: refused, on the device and the CPU.
pub fn calls_that_do_not_fit_are_refused<D: Residuals, C: Residuals>(pair: &Pair<D, C>) {
    fn check<B: Residuals>(backend: &B) {
        type Kind = HyperConnections;
        let params = arithmetic_params(DType::F32, 2, HyperArithmetic::DEFAULT).0;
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
                    let failed = matches!(done, Err(Error::Mismatch(_)));
                    assert_eq!(failed, used.contains(&call), "{at}, {size}, {call}");
                }
            }
        }

        // Mixes that aren't a hyper-connection's, into streams that fit; then one that is, into streams one value too long.
        let (streams, x) = (alloc(good[0]), alloc(good[1]));
        for (mix, next) in [
            (Mix::Unit, rows * s * d),
            (Mix::Buffers(vec![alloc(good[6])]), rows * s * d),
            (
                Mix::Buffers(vec![alloc(good[6]), alloc(good[7])]),
                rows * s * d + 1,
            ),
        ] {
            let mut next = alloc(next);
            let done =
                Residual::<Kind>::exit(backend, &mut batch, &params, &streams, &x, &mix, &mut next);
            assert_matches!(done, Err(Error::Mismatch(_)));
        }
        for (streams, hidden) in [(0, d), (s, 0), (usize::MAX / 2, d), (s, usize::MAX / 2)] {
            let params = HyperParams {
                streams,
                hidden,
                ..params
            };
            let mut out = alloc(good[0]);
            let done = Residual::<Kind>::start(backend, &mut batch, &params, &x, &mut out);
            assert_matches!(done, Err(Error::Mismatch(_)));
        }
    }
    check(&pair.device);
    check(&pair.cpu);
}
