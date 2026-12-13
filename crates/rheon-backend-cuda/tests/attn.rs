//! Rotation, reading keys and values, and latent attention, against the CPU backend; and rows that don't depend on how they are
//! split, or on the other sequences of a call, on the device.

use std::ops::Range;

use rheon_core::{
    Backend, CacheRows, Completion as _, DType, Dense, Error, Profile, Queue as _, ReadBack,
};
use rheon_layers::{
    attn::{
        Attend, AttendParams, Channels, Chunk, Combining, IndexState, IndexWeights, KeyedRows,
        LatentArithmetic, LatentAttention, LatentParams, LatentState, LatentWeights, Pairs,
        PoolGated, PoolParams, PooledIndex, Rotate, RotateParams, Rounding, ScoreStep, Span,
        SumFrom, Unrotate, Weighting,
        sources::{All, Window},
    },
    base::Unary,
};
use rheon_testing::{
    device::{
        matrix as matrix_of, noise, read_bytes as read, seeded_matrix as matrix, upload,
        upload_bytes, weights,
    },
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

/// Heads, dim, best keys, block and tail of an index.
const fn index(heads: usize, dim: usize, topk: usize, block: usize, tail: bool) -> PooledIndex {
    PooledIndex {
        heads,
        dim,
        topk,
        block,
        tail,
    }
}

fn params(dtype: DType, index: Option<PooledIndex>) -> LatentParams {
    LatentParams {
        dtype,
        hidden: 12,
        heads: 3,
        query: 7,
        value: 5,
        latent: 9,
        norm_eps: 1e-5,
        index,
    }
}

/// Made-up weights; the low-rank query is 6 wide.
fn made<B: LatentAttention<Dense>>(backend: &B, p: &LatentParams) -> LatentWeights<B::Matrix, B> {
    let (t, rank) = (p.dtype, 6);
    let heads = |rows: usize, seed: usize| {
        (0..p.heads)
            .map(|h| matrix(backend, t, [rows, p.latent], seed + 2 * h))
            .collect()
    };
    LatentWeights {
        q_a: matrix(backend, t, [rank, p.hidden], 23),
        q_norm: weights(backend, rank, 19),
        q_b: matrix(backend, t, [p.heads * p.query, rank], 17),
        kv_a: matrix(backend, t, [p.latent, p.hidden], 13),
        kv_norm: weights(backend, p.latent, 11),
        keys: heads(p.query, 7),
        values: heads(p.value, 5),
        o: matrix(backend, t, [p.hidden, p.heads * p.value], 41),
        index: p.index.map(|i| IndexWeights {
            query: matrix(backend, t, [i.heads * i.dim, rank], 43),
            key: matrix(backend, t, [i.dim, p.hidden], 47),
            key_norm: weights(backend, i.dim, 53),
            key_bias: weights(backend, i.dim, 59),
            weight: matrix(backend, t, [i.heads, p.hidden], 61),
            gate: matrix(backend, t, [i.dim, p.hidden], 67),
            offsets: weights(backend, i.block * i.dim, 71),
        }),
    }
}

/// Rows `rows` of a long made-up input.
fn input(dtype: DType, rows: Range<usize>) -> Vec<u8> {
    let values: Vec<f32> = rows
        .flat_map(|r| (0..12).map(move |c| r * 12 + c))
        .map(|i| {
            (f32::from(u16::try_from((i * 7919 + i * i * 31) % 10_007).unwrap()) - 5000.0) / 2500.0
        })
        .collect();
    bytes(dtype, &values)
}

/// A sequence's latents, index keys, gates and pooled keys, each as the bytes of its rows.
#[derive(Clone, Debug, Default, PartialEq)]
struct Cache([Vec<u8>; 4]);

/// One sequence's part of a step.
struct Step {
    rows: Range<usize>,
    cache: Cache,
}

/// Runs a step of sequences, and returns the output and each sequence's cache after it. Each cache is in two buffers, the second
/// with rows around the ones that are used.
#[expect(clippy::too_many_lines, reason = "a call's operands in order")]
fn latent<B: LatentAttention<Dense> + ReadBack>(
    backend: &B,
    p: &LatentParams,
    w: &LatentWeights<B::Matrix, B>,
    steps: &[Step],
) -> (Vec<u8>, Vec<Cache>) {
    let size = p.dtype.size_bytes();
    let dim = p.index.map_or(1, |i| i.dim);
    let widths = [p.latent, dim, dim, dim].map(|w| w * size);
    // Each part's first row in one buffer, the rest in another between a row of noise on each side.
    let held: Vec<[[B::Buffer; 2]; 4]> = steps
        .iter()
        .map(|s| {
            let mut part = 0;
            s.cache.0.each_ref().map(|bytes| {
                let width = widths[part];
                part += 1;
                let first = bytes.len().min(width);
                let rest = [
                    vec![0xee; width],
                    bytes[first..].to_vec(),
                    vec![0xee; width],
                ]
                .concat();
                let first = if first == 0 {
                    noise(backend, width)
                } else {
                    upload_bytes(backend, &bytes[..first])
                };
                [first, upload_bytes(backend, &rest)]
            })
        })
        .collect();
    let rows_of = |s: &Step, part: usize| s.cache.0[part].len() / widths[part];
    let mut next: Vec<[B::Buffer; 4]> = steps
        .iter()
        .map(|s| {
            let (rows, start) = (s.rows.len(), rows_of(s, 0));
            let completed = p.index.map_or(0, |i| i.completed(start, rows));
            [
                rows * widths[0],
                rows * widths[1],
                rows * widths[2],
                completed * widths[3],
            ]
            .map(|len| noise(backend, len.max(size)))
        })
        .collect();
    let cached = |at: usize, part: usize| -> Vec<CacheRows<'_, B>> {
        let rows = rows_of(&steps[at], part);
        let [first, rest] = &held[at][part];
        vec![
            CacheRows {
                buffer: first,
                start: 0,
                rows: rows.min(1),
            },
            CacheRows {
                buffer: rest,
                start: 1,
                rows: rows.saturating_sub(1),
            },
        ]
    };
    let mut states: Vec<_> = next
        .iter_mut()
        .enumerate()
        .map(|(at, [latents, keys, gates, pooled])| {
            let s = &steps[at];
            let completed = p
                .index
                .map_or(0, |i| i.completed(rows_of(s, 0), s.rows.len()));
            LatentState {
                chunks: vec![Chunk {
                    rows: s.rows.len(),
                    rounding: Rounding::Once,
                }],
                latents: cached(at, 0),
                next_latents: latents,
                index: p.index.map(|_| IndexState {
                    keys: cached(at, 1),
                    gates: cached(at, 2),
                    pooled: cached(at, 3),
                    next_keys: keys,
                    next_gates: gates,
                    next_pooled: (completed > 0).then_some(pooled),
                }),
            }
        })
        .collect();
    let x: Vec<u8> = steps
        .iter()
        .flat_map(|s| input(p.dtype, s.rows.clone()))
        .collect();
    let rows = x.len() / (p.hidden * size);
    let x = upload_bytes(backend, &x);
    let arithmetic = LatentArithmetic {
        profile: Profile::Native,
        ..LatentArithmetic::default()
    };
    let out = run(backend, rows * p.hidden * size, |batch, out| {
        backend
            .latent_attention(batch, p, w, &arithmetic, &x, &mut states, out)
            .unwrap();
    });
    drop(states);
    let left = steps
        .iter()
        .zip(&next)
        .map(|(s, next)| {
            let start = rows_of(s, 0);
            let completed = p.index.map_or(0, |i| i.completed(start, s.rows.len()));
            let mut part = 0;
            Cache(next.each_ref().map(|buffer| {
                let rows = if part == 3 { completed } else { s.rows.len() };
                let bytes = read(backend, buffer);
                part += 1;
                bytes[..rows * widths[part - 1]].to_vec()
            }))
        })
        .collect();
    (out, left)
}

impl Cache {
    fn push(&mut self, next: Self, index: bool) {
        for (part, (all, next)) in self.0.iter_mut().zip(next.0).enumerate() {
            if index || part == 0 {
                all.extend(next);
            }
        }
    }
}

/// The cache after steps of `sizes` rows, one after another, and their outputs.
fn steps_of<B: LatentAttention<Dense> + ReadBack>(
    backend: &B,
    p: &LatentParams,
    w: &LatentWeights<B::Matrix, B>,
    sizes: &[usize],
) -> (Vec<u8>, Cache) {
    let (mut cache, mut all, mut at) = (Cache::default(), Vec::new(), 0);
    for &rows in sizes {
        let (out, next) = latent(
            backend,
            p,
            w,
            &[Step {
                rows: at..at + rows,
                cache: cache.clone(),
            }],
        );
        all.extend(out);
        cache.push(next.into_iter().next().unwrap(), p.index.is_some());
        at += rows;
    }
    (all, cache)
}

const INDEXES: [Option<PooledIndex>; 3] = [
    None,
    Some(index(2, 4, 6, 2, true)),
    Some(index(3, 5, 4, 4, false)),
];

#[test]
#[ignore = "needs a CUDA device"]
fn latent_layers_agree_with_the_cpus() {
    let (cuda, cpu) = (Cuda::new().unwrap(), Cpu::new());
    for dtype in DTYPES {
        for index in INDEXES {
            let p = params(dtype, index);
            let (wd, wc) = (made(&cuda, &p), made(&cpu, &p));
            // A cache made in steps, then two sequences at once.
            let (got, cache) = steps_of(&cuda, &p, &wd, &[5, 1, 9]);
            let (want, kept) = steps_of(&cpu, &p, &wc, &[5, 1, 9]);
            let what = format!("{dtype:?}, {index:?}");
            close(&what, dtype, &got, &want);
            for (got, want) in cache.0.iter().zip(&kept.0) {
                close(&what, dtype, got, want);
            }
            let both = |backend_cache: &Cache| {
                [
                    Step {
                        rows: 15..18,
                        cache: backend_cache.clone(),
                    },
                    Step {
                        rows: 0..4,
                        cache: Cache::default(),
                    },
                ]
            };
            let (got, _) = latent(&cuda, &p, &wd, &both(&cache));
            let (want, _) = latent(&cpu, &p, &wc, &both(&kept));
            close(&format!("{what}, two sequences"), dtype, &got, &want);
        }
    }
}

/// Blocks whose scores tie, as all are zero, or are infinite or NaN, as head weights are: chosen as the CPU chooses them.
#[test]
#[ignore = "needs a CUDA device"]
fn ties_and_nans_are_chosen_as_on_the_cpu() {
    let (cuda, cpu) = (Cuda::new().unwrap(), Cpu::new());
    let index = index(2, 4, 4, 2, true);
    let p = params(DType::F32, Some(index));
    // Zero head weights, then one infinite value in each head's row.
    let zeros = vec![0.0; index.heads * p.hidden];
    let infinite: Vec<f32> = (0..index.heads * p.hidden)
        .map(|i| {
            if i % p.hidden == i / p.hidden {
                f32::INFINITY
            } else {
                0.0
            }
        })
        .collect();
    for weight in [zeros, infinite] {
        let (mut wd, mut wc) = (made(&cuda, &p), made(&cpu, &p));
        wd.index.as_mut().unwrap().weight =
            matrix_of(&cuda, p.dtype, [index.heads, p.hidden], &weight);
        wc.index.as_mut().unwrap().weight =
            matrix_of(&cpu, p.dtype, [index.heads, p.hidden], &weight);
        let (got, _) = steps_of(&cuda, &p, &wd, &[7, 6]);
        let (want, _) = steps_of(&cpu, &p, &wc, &[7, 6]);
        close(&format!("{:?}", weight[0]), p.dtype, &got, &want);
    }
}

/// The same bytes in one step, in steps of any size, and beside another sequence.
#[test]
#[ignore = "needs a CUDA device"]
fn latent_rows_do_not_depend_on_how_they_are_split() {
    let cuda = Cuda::new().unwrap();
    for dtype in DTYPES {
        for index in INDEXES {
            let p = params(dtype, index);
            let w = made(&cuda, &p);
            let what = format!("{dtype:?}, {index:?}");
            let (whole, cache) = steps_of(&cuda, &p, &w, &[17]);
            for sizes in [&[1; 17][..], &[3, 3, 3, 3, 3, 2], &[8, 9]] {
                let (split, kept) = steps_of(&cuda, &p, &w, sizes);
                assert_eq!(split, whole, "{what}, {sizes:?}");
                assert_eq!(kept, cache, "{what}, {sizes:?}");
            }
            let row = whole.len() / 17;
            let (both, _) = latent(
                &cuda,
                &p,
                &w,
                &[
                    Step {
                        rows: 0..3,
                        cache: Cache::default(),
                    },
                    Step {
                        rows: 0..17,
                        cache: Cache::default(),
                    },
                ],
            );
            assert_eq!(both[..3 * row], whole[..3 * row], "{what}");
            assert_eq!(both[3 * row..], whole, "{what}");
        }
    }
}

#[test]
#[ignore = "needs a CUDA device"]
fn latent_layers_that_replay_are_refused() {
    let cuda = Cuda::new().unwrap();
    let p = params(DType::F32, None);
    let w = made(&cuda, &p);
    let (x, mut out, mut next) = (
        noise(&cuda, 12 * 4),
        noise(&cuda, 12 * 4),
        noise(&cuda, 9 * 4),
    );
    let mut states = [LatentState {
        chunks: vec![Chunk {
            rows: 1,
            rounding: Rounding::Once,
        }],
        latents: Vec::new(),
        next_latents: &mut next,
        index: None,
    }];
    let replay = LatentArithmetic {
        profile: Profile::Replay,
        ..LatentArithmetic::default()
    };
    let queue = cuda.new_queue().unwrap();
    let mut batch = queue.batch();
    let refused = LatentAttention::<Dense>::latent_attention(
        &cuda,
        &mut batch,
        &p,
        &w,
        &replay,
        &x,
        &mut states,
        &mut out,
    );
    std::assert_matches!(refused, Err(Error::Unsupported(_)));
}
