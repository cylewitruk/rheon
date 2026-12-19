//! Rotation, gated pools, and reading keys and values, against the CPU's; and rows that don't depend on the others, on the device.

use rheon_core::{Backend, CacheRows, DType, ReadBack, Result};
use rheon_layers::{
    attn::{
        Attend, AttendParams, Channels, Combining, KeyedRows, Pairs, PoolGated, PoolParams, Rotate,
        RotateParams, ScoreStep, Span, SumFrom, Unrotate, Weighting,
        sources::{All, Window},
    },
    base::Unary,
};

use super::Pair;
use crate::{
    device::{noise, read_bytes as read, run, shaped as upload},
    values::{
        Made, TYPES, around, bytes, close_to_largest, floats, function_limit, near_largest as near,
        pattern, same, scaled, steps, within_steps,
    },
};

/// Declares the tests of [`ops::attn`]($crate::ops::attn) on the [`Pair`]($crate::ops::Pair) an expression gives, each with the
/// attributes after it.
#[macro_export]
macro_rules! attn_ops {
    ($pair:expr $(, #[$attr:meta])* $(,)?) => {
        $crate::tests_on! {
            [$(#[$attr])*] $pair, [$crate::ops::attn]:
            rotations_of_every_kind_are_the_cpus,
            a_rows_rotation_does_not_depend_on_the_others,
            gated_pools_are_near_the_cpus,
        }
    };
}

/// Declares the tests of [`ops::attn`]($crate::ops::attn) that hold where a device's arithmetic stays within a step or a few of the
/// CPU's, its sine, cosine and `exp` among it, on the [`Pair`]($crate::ops::Pair) an expression gives, each with the attributes after
/// it.
#[macro_export]
macro_rules! attn_close_ops {
    ($pair:expr $(, #[$attr:meta])* $(,)?) => {
        $crate::tests_on! {
            [$(#[$attr])*] $pair, [$crate::ops::attn]:
            rotations_equal_the_cpus,
            reads_equal_the_cpus,
        }
    };
}

/// Runs what `record` records into `len` bytes of noise, and returns them.
fn written<B: ReadBack>(
    backend: &B,
    len: usize,
    record: impl FnOnce(&mut B::Batch, &mut B::Buffer) -> Result<()>,
) -> Vec<u8> {
    let mut out = noise(backend, len);
    run(backend, |batch| record(batch, &mut out)).unwrap();
    read(backend, &out)
}

/// `x` turned by `p` at `spans`, or turned back if `back`.
#[expect(clippy::cast_precision_loss, reason = "small sizes")]
fn turned<B: Unrotate + ReadBack>(
    backend: &B,
    p: &RotateParams,
    spans: &[Span],
    x: &[f32],
    back: bool,
) -> Vec<u8> {
    let rows: usize = spans.iter().map(|s| s.rows).sum();
    let width = p.heads * p.dim;
    let frequencies: Vec<f32> = (0..p.rotated / 2)
        .map(|i| 10000_f32.powf(-2.0 * i as f32 / p.rotated as f32))
        .collect();
    let frequencies = upload(backend, DType::F32, &[p.rotated / 2], &frequencies);
    let x = upload(backend, p.dtype, &[rows, width], x);
    written(
        backend,
        rows * width * p.dtype.size_bytes(),
        |batch, out| {
            if back {
                backend.unrotate(batch, p, &frequencies, spans, &x, out)
            } else {
                backend.rotate(batch, p, &frequencies, spans, &x, out)
            }
        },
    )
}

/// Rotations of the first channels or the last, paired by halves or adjacent, both ways, of whole heads, parts of them and keys that
/// stand for blocks of places. Channels that don't turn are copied. Of values on a grid around zero, the others are near the CPU's; of
/// values on a grid of 50ths, within a step of the CPU's or, in `f32`, a millionth of the largest value, as the device's sine and
/// cosine may differ in a last bit.
pub fn rotations_of_every_kind_are_the_cpus<D, C>(pair: &Pair<D, C>)
where
    D: Unrotate + ReadBack,
    C: Unrotate + ReadBack,
{
    let spans = [
        Span { start: 0, rows: 3 },
        Span {
            start: 4093,
            rows: 5,
        },
        Span { start: 17, rows: 0 },
        Span { start: 9, rows: 1 },
    ];
    let ways = [
        (Channels::First, Pairs::Halves),
        (Channels::Last, Pairs::Adjacent),
        (Channels::First, Pairs::Adjacent),
        (Channels::Last, Pairs::Halves),
    ];
    for dtype in TYPES {
        for (channels, pairs) in ways {
            for back in [false, true] {
                for (heads, dim, rotated, stride) in [
                    (2, 8, 8, 1),
                    (3, 32, 8, 1),
                    (1, 128, 64, 1),
                    (2, 512, 64, 1),
                    (2, 16, 16, 64),
                ] {
                    let p = RotateParams {
                        dtype,
                        heads,
                        dim,
                        rotated,
                        stride,
                        channels,
                        pairs,
                    };
                    let name = format!(
                        "{dtype:?}, {heads} heads of {dim}, {rotated} of {channels:?} by {pairs:?}, every {stride}, back {back}"
                    );
                    let turning: Vec<usize> = (0..rotated / 2)
                        .flat_map(|i| <[usize; 2]>::from(p.pair(i)))
                        .collect();

                    // Values around zero: near the CPU's.
                    let x = around(9 * heads * dim, dim, 2.0);
                    let got = turned(&pair.device, &p, &spans, &x, back);
                    let want = turned(&pair.cpu, &p, &spans, &x, back);
                    let size = dtype.size_bytes();
                    for (at, (g, w)) in got.chunks(size).zip(want.chunks(size)).enumerate() {
                        if !turning.contains(&(at % dim)) {
                            same(&format!("{name}, channel {at}"), g, w, dtype);
                        }
                    }
                    let part = if dtype == DType::F32 {
                        1e-5
                    } else {
                        1.0 / 128.0
                    };
                    near(&name, &floats(dtype, &got), &floats(dtype, &want), part);

                    // Larger values: within a step.
                    let x = scaled(9 * heads * dim, dim, 50.0);
                    let got = turned(&pair.device, &p, &spans, &x, back);
                    let want = turned(&pair.cpu, &p, &spans, &x, back);
                    let largest = x.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
                    let (got, want) = (floats(dtype, &got), floats(dtype, &want));
                    assert_ne!(want, floats(dtype, &bytes(dtype, &x)), "{name}");
                    for (at, (g, w)) in got.iter().zip(&want).enumerate() {
                        let close = if turning.contains(&(at % dim)) {
                            steps(dtype, *g, *w) <= 1
                                || (dtype == DType::F32 && (g - w).abs() <= largest * 1e-6)
                        } else {
                            g.to_bits() == w.to_bits()
                        };
                        assert!(close, "{name}: value {at}: {g} against {w}");
                    }
                }
            }
        }
    }
}

fn rotated<B: Rotate + ReadBack>(backend: &B, dtype: DType, rotated: usize) -> Vec<u8> {
    let params = RotateParams {
        dtype,
        heads: 3,
        dim: 10,
        rotated,
        stride: 1,
        channels: Channels::First,
        pairs: Pairs::Halves,
    };
    let spans = [
        Span { start: 0, rows: 2 },
        Span {
            start: 4093,
            rows: 3,
        },
    ];
    let x = upload(backend, dtype, &[5, 30], &pattern(5 * 30, 3));
    let frequencies = (0..rotated / 2).map(|i| 0.9_f32.powi(i32::try_from(i).unwrap()));
    let frequencies: Vec<f32> = frequencies.collect();
    let frequencies = upload(backend, DType::F32, &[rotated / 2], &frequencies);
    written(backend, 5 * 30 * dtype.size_bytes(), |batch, out| {
        backend.rotate(batch, &params, &frequencies, &spans, &x, out)
    })
}

/// Values of every sign and size, all of a head and part of it turned: within a step of the CPU's, its sine and cosine rounded from
/// `f64`.
pub fn rotations_equal_the_cpus<D, C>(pair: &Pair<D, C>)
where
    D: Rotate + ReadBack,
    C: Rotate + ReadBack,
{
    for dtype in TYPES {
        for turning in [10, 6] {
            within_steps(
                dtype,
                &rotated(&pair.device, dtype, turning),
                &rotated(&pair.cpu, dtype, turning),
                1,
                &format!("{dtype:?}, {turning}"),
            );
        }
    }
}

/// A row's rotation is the same alone as among others.
pub fn a_rows_rotation_does_not_depend_on_the_others<D: Unrotate + ReadBack, C>(pair: &Pair<D, C>) {
    let device = &pair.device;
    let p = RotateParams {
        dtype: DType::BF16,
        heads: 2,
        dim: 64,
        rotated: 32,
        stride: 1,
        channels: Channels::First,
        pairs: Pairs::Halves,
    };
    let x = around(6 * 128, 5, 2.0);
    let all = turned(device, &p, &[Span { start: 10, rows: 6 }], &x, false);
    let last = turned(
        device,
        &p,
        &[Span { start: 14, rows: 2 }],
        &x[4 * 128..],
        false,
    );
    assert_eq!(&all[4 * 128 * 2..], last.as_slice());
}

/// `blocks` blocks of `values` and `gates` pooled by `params`, with `offset` if given.
fn gated<B: PoolGated + ReadBack>(
    backend: &B,
    params: &PoolParams,
    blocks: usize,
    [values, gates]: [&[f32]; 2],
    offset: Option<&[f32]>,
) -> Vec<u8> {
    let rows = blocks * params.block;
    let (v, g) = (
        upload(backend, params.inputs, &[rows, params.width], values),
        upload(backend, params.inputs, &[rows, params.width], gates),
    );
    let o = offset.map(|o| upload(backend, DType::F32, &[params.block, params.width], o));
    let len = blocks * params.width * params.dtype.size_bytes();
    written(backend, len, |batch, out| {
        backend.pool_gated(batch, params, &v, &g, o.as_ref(), out)
    })
}

/// Every pooling: values and gates of `T` or `f32`, with offsets or none, from `-0` or `+0`, blocks of two rows and four. Of values
/// around zero, within a hundredth of the CPU's largest; of others, within a 32nd and some of them large. A channel of `-0` values is
/// the zero its sum starts from on both.
pub fn gated_pools_are_near_the_cpus<D, C>(pair: &Pair<D, C>)
where
    D: PoolGated + ReadBack,
    C: PoolGated + ReadBack,
{
    let (width, blocks) = (12, 5);
    let made: [(&str, Made); 2] = [("around", around), ("scaled", scaled)];
    for block in [2, 4] {
        for (kind, values) in made {
            let mut v = values(blocks * block * width, 1, 2.0);
            for row in 0..blocks * block {
                v[row * width] = -0.0;
            }
            let (g, o) = (values(v.len(), 2, 4.0), values(block * width, 3, 1.0));
            for dtype in TYPES {
                for inputs in [dtype, DType::F32] {
                    for from in [SumFrom::Negative, SumFrom::Positive] {
                        for offset in [Some(&o[..]), None] {
                            let params = PoolParams {
                                dtype,
                                inputs,
                                width,
                                block,
                                from,
                            };
                            let name = format!("{params:?}, offset {}, {kind}", offset.is_some());
                            let got = gated(&pair.device, &params, blocks, [&v, &g], offset);
                            let want = gated(&pair.cpu, &params, blocks, [&v, &g], offset);
                            if kind == "around" {
                                let (got, want) = (floats(dtype, &got), floats(dtype, &want));
                                near(&name, &got, &want, 1e-2);
                            } else {
                                close_to_largest(&name, dtype, &got, &want);
                                let large = floats(dtype, &want).iter().any(|v| v.abs() > 0.1);
                                assert!(large, "{name}");
                            }
                            let size = dtype.size_bytes();
                            let zero = bytes(dtype, &[from.zero()]);
                            for out in [&got, &want] {
                                for channel in out.chunks(width * size) {
                                    assert_eq!(channel[..size], zero[..], "{name}");
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Two sequences: one in two pieces of cache, the other in one, with other rows around them; with a window, its cache starts later
/// than its first place.
fn attended<B: Attend<All> + Attend<Window> + ReadBack>(
    backend: &B,
    dtype: DType,
    window: Option<usize>,
    steps: Vec<ScoreStep<'_, B>>,
    sink: bool,
) -> Vec<u8> {
    let params = AttendParams {
        dtype,
        heads: 4,
        key_heads: 2,
        key: 6,
        value: 5,
        scale: 0.4,
    };
    let [keys, values] = [params.key, params.value].map(|w| w * params.key_heads);
    let cache = |width: usize, rows: usize, seed: u32| {
        upload(backend, dtype, &[rows, width], &pattern(rows * width, seed))
    };
    let (k0, k1, k2) = (cache(keys, 5, 1), cache(keys, 4, 2), cache(keys, 9, 3));
    let (v0, v1, v2) = (
        cache(values, 5, 4),
        cache(values, 4, 5),
        cache(values, 9, 6),
    );
    let rows = |buffer, start, rows| CacheRows {
        buffer,
        start,
        rows,
    };

    // All of a row's prefix for `All`; a window may start later.
    let (start, first) = if window.is_some() { (102, 98) } else { (4, 0) };
    let sequences = [
        KeyedRows {
            start: 5,
            rows: 2,
            first: 0,
            keys: vec![rows(&k0, 1, 4), rows(&k1, 0, 3)],
            values: vec![rows(&v0, 1, 4), rows(&v1, 0, 3)],
        },
        KeyedRows {
            start,
            rows: 3,
            first,
            keys: vec![rows(&k2, 2, 7)],
            values: vec![rows(&v2, 2, 7)],
        },
    ];
    let width = params.heads * params.key;
    let queries = upload(backend, dtype, &[5, width], &pattern(5 * width, 7));
    let sinks = upload(backend, DType::F32, &[4], &[0.5, -1.0, 2.0, 0.0]);
    let combining = Combining {
        steps,
        sink: sink.then_some(&sinks),
        weighting: Weighting::Wide,
    };
    let len = 5 * params.heads * params.value * dtype.size_bytes();
    written(backend, len, |batch, out| match window {
        Some(window) => Attend::<Window>::attend(
            backend, batch, &params, &window, &combining, &queries, &sequences, out,
        ),
        None => Attend::<All>::attend(
            backend,
            batch,
            &params,
            &(),
            &combining,
            &queries,
            &sequences,
            out,
        ),
    })
}

/// Each kind of step on scores, by `by`.
fn every_step<B: Backend>(by: &B::Buffer) -> Vec<ScoreStep<'_, B>> {
    let clamp = Unary::Clamp {
        low: Some(-3.0),
        high: Some(3.0),
    };
    vec![
        ScoreStep::Each(Unary::Tanh),
        ScoreStep::Offset(by),
        ScoreStep::Distance(by),
        ScoreStep::Each(clamp),
    ]
}

/// Reads of every key or a window, with a sink or none, and with every kind of step: within the steps of the device's `exp` of the
/// CPU's.
pub fn reads_equal_the_cpus<D, C>(pair: &Pair<D, C>)
where
    D: Attend<All> + Attend<Window> + ReadBack,
    C: Attend<All> + Attend<Window> + ReadBack,
{
    let (device, cpu) = (&pair.device, &pair.cpu);
    for dtype in TYPES {
        for window in [None, Some(3)] {
            for sink in [false, true] {
                let name = format!("{dtype:?}, {window:?}, sink {sink}");
                let want = attended(cpu, dtype, window, Vec::new(), sink);
                let got = attended(device, dtype, window, Vec::new(), sink);
                within_steps(dtype, &got, &want, function_limit(dtype), &name);
            }
        }

        // Every kind of step.
        let by = [0.25, -0.5, 1.0, 0.0];
        let (device_by, cpu_by) = (
            upload(device, DType::F32, &[4], &by),
            upload(cpu, DType::F32, &[4], &by),
        );
        let want = attended(cpu, dtype, Some(4), every_step(&cpu_by), true);
        let got = attended(device, dtype, Some(4), every_step(&device_by), true);
        let name = format!("{dtype:?}, steps");
        within_steps(dtype, &got, &want, function_limit(dtype), &name);
    }
}
