//! Rotation, gated pools, and reading keys and values, against the CPU backend; and rows that don't depend on how they are split, or
//! on the other sequences of a call, on the device.

use rheon_core::{Backend, CacheRows, Completion as _, DType, Queue as _, ReadBack};
use rheon_layers::{
    attn::{
        Attend, AttendParams, Channels, Combining, KeyedRows, Pairs, PoolGated, PoolParams, Rotate,
        RotateParams, ScoreStep, Span, SumFrom, Unrotate, Weighting,
        sources::{All, Window},
    },
    base::Unary,
};
use rheon_testing::{
    device::{noise, read_bytes as read, upload},
    values::{
        bytes, close_to_largest as close, floats, function_limit, pattern, scaled, steps,
        within_steps as same,
    },
};

type Cpu = rheon_backend_cpu::Backend;
type Cuda = rheon_backend_cuda::Backend;
type Device = Cuda;

/// The backend under test.
fn device() -> Device {
    Device::new().unwrap()
}

const DTYPES: [DType; 2] = [DType::F32, DType::BF16];

/// Runs what `record` records, and returns `out`'s bytes.
fn run<B: Backend + ReadBack>(
    backend: &B,
    out_len: usize,
    record: impl FnOnce(&mut B::Batch, &mut B::Buffer),
) -> Vec<u8> {
    let mut out = noise(backend, out_len);
    let queue = backend.new_queue().unwrap();
    let mut batch = queue.batch();
    record(&mut batch, &mut out);
    queue.commit(batch).wait_host().unwrap();
    read(backend, &out)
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
    let x = upload(backend, dtype, &pattern(5 * 30, 3));
    let frequencies = upload(
        backend,
        DType::F32,
        &(0..rotated / 2)
            .map(|i| 0.9_f32.powi(i32::try_from(i).unwrap()))
            .collect::<Vec<_>>(),
    );
    run(backend, 5 * 30 * dtype.size_bytes(), |batch, out| {
        backend
            .rotate(batch, &params, &frequencies, &spans, &x, out)
            .unwrap();
    })
}

/// `blocks` blocks of `values` and `gates` pooled by `params`, with `offset` if given.
fn gated<B: PoolGated + ReadBack>(
    backend: &B,
    params: &PoolParams,
    blocks: usize,
    [values, gates]: [&[f32]; 2],
    offset: Option<&[f32]>,
) -> Vec<u8> {
    let (v, g) = (
        upload(backend, params.inputs, values),
        upload(backend, params.inputs, gates),
    );
    let o = offset.map(|offset| upload(backend, DType::F32, offset));
    let len = blocks * params.width * params.dtype.size_bytes();
    run(backend, len, |batch, out| {
        backend
            .pool_gated(batch, params, &v, &g, o.as_ref(), out)
            .unwrap();
    })
}

/// Every pooling: values and gates of `T` or `f32`, with offsets or none, from `-0` or `+0`, blocks of two rows and four, GLM-5's form
/// among them: near the CPU's, and a channel of `-0` values the zero its sum starts from on both.
#[test]
#[ignore = "needs a CUDA device"]
fn gated_pools_are_near_the_cpus() {
    let (device, cpu) = (device(), Cpu::new());
    let (width, blocks) = (12, 5);
    for block in [2, 4] {
        let mut v = scaled(blocks * block * width, 1, 2.0);
        for row in 0..blocks * block {
            v[row * width] = -0.0;
        }
        let (g, o) = (scaled(v.len(), 2, 4.0), scaled(block * width, 3, 1.0));
        for dtype in DTYPES {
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
                        let what = format!("{params:?}, offset {}", offset.is_some());
                        let got = gated(&device, &params, blocks, [&v, &g], offset);
                        let want = gated(&cpu, &params, blocks, [&v, &g], offset);
                        close(&what, dtype, &got, &want);
                        let size = dtype.size_bytes();
                        let zero = bytes(dtype, &[from.zero()]);
                        for out in [&got, &want] {
                            for channel in out.chunks(width * size) {
                                assert_eq!(channel[..size], zero[..], "{what}");
                            }
                        }
                        assert!(floats(dtype, &want).iter().any(|v| v.abs() > 0.1), "{what}");
                    }
                }
            }
        }
    }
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
    let frequencies: Vec<f32> = (0..p.rotated / 2)
        .map(|i| 10000_f32.powf(-2.0 * i as f32 / p.rotated as f32))
        .collect();
    let frequencies = upload(backend, DType::F32, &frequencies);
    let x = upload(backend, p.dtype, x);
    run(
        backend,
        rows * p.heads * p.dim * p.dtype.size_bytes(),
        |batch, out| {
            if back {
                backend.unrotate(batch, p, &frequencies, spans, &x, out)
            } else {
                backend.rotate(batch, p, &frequencies, spans, &x, out)
            }
            .unwrap();
        },
    )
}

/// Rotations of the first channels or the last, paired by halves or adjacent, both ways, of whole heads, parts of them and keys that
/// stand for blocks of places: channels that don't turn copied, the others within a step of the CPU's or, in `f32`, a millionth of
/// the largest value, as the device's sine and cosine may differ in a last bit.
#[test]
#[ignore = "needs a CUDA device"]
fn rotations_of_every_kind_are_the_cpus() {
    let (device, cpu) = (device(), Cpu::new());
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
    for dtype in DTYPES {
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
                    let x = scaled(9 * heads * dim, dim, 50.0);
                    let got = turned(&device, &p, &spans, &x, back);
                    let want = turned(&cpu, &p, &spans, &x, back);
                    let what = format!(
                        "{dtype:?}, {heads} heads of {dim}, {rotated} of {channels:?} by {pairs:?}, every {stride}, back {back}"
                    );
                    let pairs: Vec<usize> = (0..rotated / 2)
                        .flat_map(|i| <[usize; 2]>::from(p.pair(i)))
                        .collect();
                    let largest = x.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
                    let (got, want) = (floats(dtype, &got), floats(dtype, &want));
                    assert_ne!(want, floats(dtype, &bytes(dtype, &x)), "{what}");
                    for (at, (g, w)) in got.iter().zip(&want).enumerate() {
                        let near = if pairs.contains(&(at % dim)) {
                            steps(dtype, *g, *w) <= 1
                                || (dtype == DType::F32 && (g - w).abs() <= largest * 1e-6)
                        } else {
                            g.to_bits() == w.to_bits()
                        };
                        assert!(near, "{what}: value {at}: {g} against {w}");
                    }
                }
            }
        }
    }
}

#[test]
#[ignore = "needs a CUDA device"]
fn rotations_equal_the_cpus() {
    let cuda = Cuda::new().unwrap();
    for dtype in DTYPES {
        for turned in [10, 6] {
            // The device's own sine and cosine, rounded from f64 as the CPU's.
            same(
                dtype,
                &rotated(&cuda, dtype, turned),
                &rotated(&Cpu::new(), dtype, turned),
                1,
                &format!("{dtype:?}, {turned}"),
            );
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
    let cache =
        |width: usize, rows: usize, seed: u32| upload(backend, dtype, &pattern(rows * width, seed));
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
    let queries = upload(backend, dtype, &pattern(5 * params.heads * params.key, 7));
    let sinks = upload(backend, DType::F32, &[0.5, -1.0, 2.0, 0.0]);
    let combining = Combining {
        steps,
        sink: sink.then_some(&sinks),
        weighting: Weighting::Wide,
    };
    run(
        backend,
        5 * params.heads * params.value * dtype.size_bytes(),
        |batch, out| match window {
            Some(window) => Attend::<Window>::attend(
                backend, batch, &params, &window, &combining, &queries, &sequences, out,
            )
            .unwrap(),
            None => Attend::<All>::attend(
                backend,
                batch,
                &params,
                &(),
                &combining,
                &queries,
                &sequences,
                out,
            )
            .unwrap(),
        },
    )
}

#[test]
#[ignore = "needs a CUDA device"]
fn reads_equal_the_cpus() {
    let (cuda, cpu) = (Cuda::new().unwrap(), Cpu::new());
    for dtype in DTYPES {
        for window in [None, Some(3)] {
            for sink in [false, true] {
                let what = format!("{dtype:?}, {window:?}, sink {sink}");
                let want = attended(&cpu, dtype, window, Vec::new(), sink);
                same(
                    dtype,
                    &attended(&cuda, dtype, window, Vec::new(), sink),
                    &want,
                    function_limit(dtype),
                    &what,
                );
            }
        }
        // Every kind of step.
        let by = [0.25, -0.5, 1.0, 0.0];
        let (cuda_by, cpu_by) = (
            upload(&cuda, DType::F32, &by),
            upload(&cpu, DType::F32, &by),
        );
        let clamp = Unary::Clamp {
            low: Some(-3.0),
            high: Some(3.0),
        };
        let want = attended(
            &cpu,
            dtype,
            Some(4),
            vec![
                ScoreStep::Each(Unary::Tanh),
                ScoreStep::Offset(&cpu_by),
                ScoreStep::Distance(&cpu_by),
                ScoreStep::Each(clamp),
            ],
            true,
        );
        let got = attended(
            &cuda,
            dtype,
            Some(4),
            vec![
                ScoreStep::Each(Unary::Tanh),
                ScoreStep::Offset(&cuda_by),
                ScoreStep::Distance(&cuda_by),
                ScoreStep::Each(clamp),
            ],
            true,
        );
        same(
            dtype,
            &got,
            &want,
            function_limit(dtype),
            &format!("{dtype:?}, steps"),
        );
    }
}
