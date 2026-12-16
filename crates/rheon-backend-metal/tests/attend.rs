//! Rotation, pooled keys and attention against the CPU's, and against themselves.

#![cfg(target_os = "macos")]

use rheon_backend_cpu::Backend as Cpu;
use std::{assert_matches, path::Path};

use rheon_core::{CacheRows, DType, Error, TensorDesc, TensorSource as _};
use rheon_layers::attn::{
    Attend, AttendParams, AttendPicked, Channels, Combining, KeyedRows, Pairs, PickedSource,
    PoolGated, PoolKeys, PoolParams, PooledIndex, RotateParams, ScoreStep, Span, SumFrom, UNPICKED,
    Unrotate, Weighting, sources::All,
};

use rheon_backend_metal::{Backend as Metal, ReadForm, attend_picked_in, tiles};
use rheon_testing::{
    device::{output, run, shaped as upload},
    values::{around as values, floats, near_largest as near, same},
};
use rheon_weights_safetensors::Safetensors;

use both::{Read, metal};

mod both;

const TYPES: [DType; 2] = [DType::F32, DType::BF16];

/// `x` turned by `p`, or turned back if `back`.
#[expect(clippy::cast_precision_loss, reason = "small sizes")]
fn turn<B: Read + Unrotate>(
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
    output(
        backend,
        &TensorDesc::new(p.dtype, [rows, width]),
        |batch, out| {
            if back {
                backend.unrotate(batch, p, &frequencies, spans, &x, out)
            } else {
                backend.rotate(batch, p, &frequencies, spans, &x, out)
            }
        },
    )
    .unwrap()
}

#[test]
fn rotations_agree_with_the_cpus() {
    let (cpu, metal) = (Cpu::new(), metal());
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
    for (dtype, (channels, pairs), back) in TYPES
        .into_iter()
        .flat_map(|dtype| ways.map(|way| (dtype, way)))
        .flat_map(|(dtype, way)| [false, true].map(|back| (dtype, way, back)))
    {
        // Whole heads, a part of each (Qwen's, DeepSeek's), and keys that stand for blocks.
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
            let x = values(9 * heads * dim, dim, 2.0);
            let [got, want] = [
                turn(&metal, &p, &spans, &x, back),
                turn(&cpu, &p, &spans, &x, back),
            ];
            let name = format!(
                "{dtype:?}, {heads} heads of {dim}, {rotated} of {channels:?} by {pairs:?} turned, \
                 every {stride}, back {back}"
            );
            // Channels that don't turn are copied.
            let turned: Vec<usize> = (0..rotated / 2)
                .flat_map(|i| <[usize; 2]>::from(p.pair(i)))
                .collect();
            let size = dtype.size_bytes();
            for (at, (g, w)) in got.chunks(size).zip(want.chunks(size)).enumerate() {
                if !turned.contains(&(at % dim)) {
                    same(&format!("{name}, channel {at}"), g, w, dtype);
                }
            }
            let tolerance = if dtype == DType::F32 {
                1e-5
            } else {
                1.0 / 128.0
            };
            near(
                &name,
                &floats(dtype, &got),
                &floats(dtype, &want),
                tolerance,
            );
        }
    }
}

#[test]
fn a_rows_rotation_does_not_depend_on_the_others() {
    let metal = metal();
    let p = RotateParams {
        dtype: DType::BF16,
        heads: 2,
        dim: 64,
        rotated: 32,
        stride: 1,
        channels: Channels::First,
        pairs: Pairs::Halves,
    };
    let x = values(6 * 128, 5, 2.0);
    let all = turn(&metal, &p, &[Span { start: 10, rows: 6 }], &x, false);
    let last = turn(
        &metal,
        &p,
        &[Span { start: 14, rows: 2 }],
        &x[4 * 128..],
        false,
    );
    assert_eq!(&all[4 * 128 * 2..], last.as_slice());
}

/// The pooled keys of sequences whose rows are in segments of `cuts` rows each, of `rows` in all, the segments in buffers of their own
/// or one after another in one.
fn pooled<B: Read + PoolKeys>(
    backend: &B,
    dtype: DType,
    index: &PooledIndex,
    sequences: &[(&[usize], &[f32])],
    apart: bool,
) -> Vec<u8> {
    let dim = index.dim;
    let mut buffers = Vec::new();
    let mut parts: Vec<Vec<(usize, usize, usize)>> = Vec::new();
    for (cuts, keys) in sequences {
        let mut own = Vec::new();
        if apart {
            let mut at = 0;
            for &rows in *cuts {
                // A segment of no rows is anywhere; buffers of none can't be made.
                if rows > 0 {
                    let part = &keys[at * dim..(at + rows) * dim];
                    buffers.push(upload(backend, dtype, &[rows, dim], part));
                }
                own.push((buffers.len() - 1, 0, rows));
                at += rows;
            }
        } else {
            let rows: usize = cuts.iter().sum();
            buffers.push(upload(backend, dtype, &[rows, dim], keys));
            let mut at = 0;
            for &cut in *cuts {
                own.push((buffers.len() - 1, at, cut));
                at += cut;
            }
        }
        parts.push(own);
    }
    let cached: Vec<Vec<CacheRows<'_, B>>> = parts
        .iter()
        .map(|own| {
            own.iter()
                .map(|&(b, start, rows)| CacheRows {
                    buffer: &buffers[b],
                    start,
                    rows,
                })
                .collect()
        })
        .collect();
    let refs: Vec<&[CacheRows<'_, B>]> = cached.iter().map(Vec::as_slice).collect();
    let blocks: usize = sequences
        .iter()
        .map(|(cuts, _)| cuts.iter().sum::<usize>() / index.block)
        .sum();
    output(backend, &index.keys(dtype, blocks), |batch, out| {
        backend.pool_keys(batch, dtype, index, &refs, out)
    })
    .unwrap()
}

#[test]
fn pooled_keys_are_the_cpus() {
    let (cpu, metal) = (Cpu::new(), metal());
    for dtype in TYPES {
        for (dim, block) in [(128, 4), (40, 64), (7, 3)] {
            let index = PooledIndex {
                heads: 1,
                dim,
                topk: 4 * block,
                block,
                tail: true,
            };
            let first: Vec<usize> = vec![5, 0, 1, 3 * block, 2];
            let second: Vec<usize> = vec![block - 1];
            let third: Vec<usize> = vec![2 * block + 1];
            let rows = |cuts: &[usize]| cuts.iter().sum::<usize>();
            let keys: Vec<Vec<f32>> = [&first, &second, &third]
                .iter()
                .enumerate()
                .map(|(i, c)| values(rows(c) * dim, i + dim, 3.0))
                .collect();
            let sequences: Vec<(&[usize], &[f32])> =
                vec![(&first, &keys[0]), (&second, &keys[1]), (&third, &keys[2])];
            let want = pooled(&cpu, dtype, &index, &sequences, true);
            for apart in [true, false] {
                let name = format!("{dtype:?}, {dim} wide, blocks of {block}, apart {apart}");
                same(
                    &name,
                    &pooled(&metal, dtype, &index, &sequences, apart),
                    &want,
                    dtype,
                );
            }
        }
    }
}

/// `blocks` blocks of `values` and `gates` pooled by `params`, with `offset` if given, by `record`.
fn gated<B: Read + PoolGated>(
    backend: &B,
    params: &PoolParams,
    blocks: usize,
    [values, gates]: [&[f32]; 2],
    offset: Option<&[f32]>,
    record: impl FnOnce(
        &mut B::Batch,
        [&B::Buffer; 2],
        Option<&B::Buffer>,
        &mut B::Buffer,
    ) -> rheon_core::Result<()>,
) -> rheon_core::Result<Vec<u8>> {
    let rows = blocks * params.block;
    let (v, g) = (
        upload(backend, params.inputs, &[rows, params.width], values),
        upload(backend, params.inputs, &[rows, params.width], gates),
    );
    let o = offset.map(|o| upload(backend, DType::F32, &[params.block, params.width], o));
    let out = TensorDesc::new(params.dtype, [blocks, params.width]);
    output(backend, &out, |batch, out| {
        record(batch, [&v, &g], o.as_ref(), out)
    })
}

/// Every pooling: values and gates of `T` or `f32`, with offsets or none, from `-0` or `+0`, blocks of two rows and four: near the
/// CPU's, and a channel of `-0` values the zero its sum starts from on both.
#[test]
fn gated_pools_are_near_the_cpus() {
    let (cpu, metal) = (Cpu::new(), metal());
    let width = 12;
    for (dtype, inputs, block, offset, from) in TYPES
        .into_iter()
        .flat_map(|t| [(t, t), (t, DType::F32)])
        .flat_map(|(t, i)| [2, 4].map(|b| (t, i, b)))
        .flat_map(|(t, i, b)| [true, false].map(|o| (t, i, b, o)))
        .flat_map(|(t, i, b, o)| [SumFrom::Negative, SumFrom::Positive].map(|f| (t, i, b, o, f)))
    {
        let blocks = 5;
        let mut v = values(blocks * block * width, 1, 2.0);
        for row in 0..blocks * block {
            v[row * width] = -0.0;
        }
        let (g, o) = (values(v.len(), 2, 4.0), values(block * width, 3, 1.0));
        let params = PoolParams {
            dtype,
            inputs,
            width,
            block,
            from,
        };
        let offset = offset.then_some(&o[..]);
        let name = format!("{params:?} {}", offset.is_some());
        let want = gated(
            &cpu,
            &params,
            blocks,
            [&v, &g],
            offset,
            |batch, [v, g], o, out| cpu.pool_gated(batch, &params, v, g, o, out),
        )
        .unwrap();
        let got = gated(
            &metal,
            &params,
            blocks,
            [&v, &g],
            offset,
            |batch, [v, g], o, out| metal.pool_gated(batch, &params, v, g, o, out),
        )
        .unwrap();
        let (got, want) = (floats(dtype, &got), floats(dtype, &want));
        near(&name, &got, &want, 1e-2);
        for (got, want) in got.iter().zip(&want).step_by(width) {
            let zero = from.zero().to_bits();
            assert_eq!([got.to_bits(), want.to_bits()], [zero; 2], "{name}");
        }
    }
}

/// A sequence for attention: its first row's place, rows, first key's place, and its keys and values, cut into segments of `cuts` rows.
#[derive(Clone)]
struct Keyed {
    start: usize,
    rows: usize,
    first: usize,
    cuts: Vec<usize>,
    keys: Vec<f32>,
    values: Vec<f32>,
}

/// The sequences' rows read, with picks if given (their width), and a sink if given; keys and values in a buffer of their own per
/// segment, or all in one.
fn attended<B: Read + Attend<All> + AttendPicked>(
    backend: &B,
    p: &AttendParams,
    sequences: &[Keyed],
    queries: &[f32],
    picks: Option<(&[u32], usize)>,
    sink: Option<&[f32]>,
    apart: bool,
) -> rheon_core::Result<Vec<u8>> {
    let how = How {
        picks,
        sink,
        steps: &[],
        apart,
    };
    attended_as(backend, p, sequences, queries, &how)
}

/// A step from scores to weights, with its values for each head.
enum Spec {
    Each(rheon_layers::base::Unary),
    Offset(Vec<f32>),
    Distance(Vec<f32>),
}

/// How a read goes: by picks of a width, with a sink, through steps, keys in buffers of their own or not.
struct How<'a> {
    picks: Option<(&'a [u32], usize)>,
    sink: Option<&'a [f32]>,
    steps: &'a [Spec],
    apart: bool,
}

/// Segments of the sequences' keys, then values: in buffers of their own, or one per sequence and tensor; each one's buffer, first row
/// and rows.
type Segments = [Vec<(usize, usize, usize)>; 2];

fn segments<B: Read>(
    backend: &B,
    p: &AttendParams,
    sequences: &[Keyed],
    apart: bool,
) -> (Vec<B::Buffer>, Vec<Segments>) {
    let w = p.widths().unwrap();
    let mut buffers = Vec::new();
    let mut held = Vec::new();
    for s in sequences {
        let mut own: Segments = [Vec::new(), Vec::new()];
        for (which, (all, width)) in [(&s.keys, w.keys), (&s.values, w.values)]
            .into_iter()
            .enumerate()
        {
            let total: usize = s.cuts.iter().sum();
            if !apart {
                buffers.push(upload(backend, p.dtype, &[total, width], all));
            }
            let mut at = 0;
            for &rows in &s.cuts {
                if apart && rows > 0 {
                    buffers.push(upload(
                        backend,
                        p.dtype,
                        &[rows, width],
                        &all[at * width..(at + rows) * width],
                    ));
                }
                own[which].push((buffers.len() - 1, if apart { 0 } else { at }, rows));
                at += rows;
            }
        }
        held.push(own);
    }
    (buffers, held)
}

fn attended_as<B: Read + Attend<All> + AttendPicked>(
    backend: &B,
    p: &AttendParams,
    sequences: &[Keyed],
    queries: &[f32],
    &How {
        picks,
        sink,
        steps,
        apart,
    }: &How<'_>,
) -> rheon_core::Result<Vec<u8>> {
    let w = p.widths()?;
    let (buffers, held) = segments(backend, p, sequences, apart);
    let cache = |list: &[(usize, usize, usize)]| -> Vec<CacheRows<'_, B>> {
        list.iter()
            .map(|&(b, start, rows)| CacheRows {
                buffer: &buffers[b],
                start,
                rows,
            })
            .collect()
    };
    let keyed: Vec<KeyedRows<'_, B>> = sequences
        .iter()
        .zip(&held)
        .map(|(s, [keys, values])| KeyedRows {
            start: s.start,
            rows: s.rows,
            first: s.first,
            keys: cache(keys),
            values: cache(values),
        })
        .collect();
    let rows: usize = sequences.iter().map(|s| s.rows).sum();
    let queries = upload(backend, p.dtype, &[rows, w.queries], queries);
    let sink = sink.map(|sink| upload(backend, DType::F32, &[p.heads], sink));
    let per_head: Vec<Option<B::Buffer>> = steps
        .iter()
        .map(|step| match step {
            Spec::Each(_) => None,
            Spec::Offset(v) | Spec::Distance(v) => Some(upload(backend, DType::F32, &[p.heads], v)),
        })
        .collect();
    let steps = steps
        .iter()
        .zip(&per_head)
        .map(|(step, buffer)| match (step, buffer) {
            (Spec::Each(op), _) => ScoreStep::Each(*op),
            (Spec::Offset(_), Some(b)) => ScoreStep::Offset(b),
            (Spec::Distance(_), Some(b)) => ScoreStep::Distance(b),
            _ => unreachable!("a buffer for each step that has one"),
        })
        .collect();
    let combining = Combining {
        steps,
        sink: sink.as_ref(),
        weighting: Weighting::Wide,
    };
    let picks = picks.map(|(picks, width)| {
        let bytes: Vec<u8> = picks.iter().flat_map(|w| w.to_le_bytes()).collect();
        let view = rheon_core::TensorView::new(TensorDesc::new(DType::U32, [rows, width]), &bytes)
            .unwrap();
        (backend.upload(&view).unwrap(), width)
    });
    let mut out = backend.alloc(&TensorDesc::new(p.dtype, [rows, w.read]))?;
    run(backend, |batch| match &picks {
        Some((picks, width)) => {
            let sources = [PickedSource::ascending(&keyed, (picks, *width))];
            let queries = CacheRows {
                buffer: &queries,
                start: 0,
                rows,
            };
            backend.attend_picked(batch, p, &combining, &queries, &sources, &mut out)
        }
        None => Attend::<All>::attend(
            backend,
            batch,
            p,
            &(),
            &combining,
            &queries,
            &keyed,
            &mut out,
        ),
    })?;
    Ok(B::read(&out))
}

fn sequence(
    start: usize,
    rows: usize,
    first: usize,
    cuts: Vec<usize>,
    w: rheon_layers::attn::HeadWidths,
    seed: usize,
) -> Keyed {
    let held: usize = cuts.iter().sum();
    Keyed {
        start,
        rows,
        first,
        cuts,
        keys: values(held * w.keys, seed, 2.0),
        values: values(held * w.values, seed + 1, 3.0),
    }
}

fn attention(dtype: DType, [heads, key_heads, key, value]: [usize; 4]) -> AttendParams {
    #[expect(clippy::cast_precision_loss, reason = "small sizes")]
    let scale = (key as f32).sqrt().recip();
    AttendParams {
        dtype,
        heads,
        key_heads,
        key,
        value,
        scale,
    }
}

#[test]
fn reads_by_places_agree_with_the_cpus() {
    let (cpu, metal) = (Cpu::new(), metal());
    for dtype in TYPES {
        // Qwen3.5's made-up test model, and the 35B's heads.
        for sizes in [[4, 2, 32, 32], [16, 2, 256, 256], [3, 1, 40, 24]] {
            let p = attention(dtype, sizes);
            let w = p.widths().unwrap();
            // A prompt in a sequence of its own; decoding rows that read 31, 32, 33, 1,024, 1,025 and 5,000 places.
            let mut sequences = vec![sequence(0, 40, 0, vec![17, 23], w, 1)];
            for (i, reads) in [31, 32, 33, 1024, 1025, 5000].into_iter().enumerate() {
                sequences.push(sequence(
                    reads - 1,
                    1,
                    0,
                    vec![reads / 3, reads - reads / 3],
                    w,
                    10 + i,
                ));
            }
            let rows: usize = sequences.iter().map(|s| s.rows).sum();
            let queries = values(rows * w.queries, 3, 2.0);
            let name = format!("{dtype:?}, {sizes:?}");
            let got = attended(&metal, &p, &sequences, &queries, None, None, true).unwrap();
            let want = attended(&cpu, &p, &sequences, &queries, None, None, true).unwrap();
            near(
                &name,
                &floats(dtype, &got),
                &floats(dtype, &want),
                if dtype == DType::F32 {
                    1e-5
                } else {
                    1.0 / 128.0
                },
            );
            // With a sink, and with keys in one buffer.
            let sink = values(p.heads, 4, 2.0);
            let got = attended(&metal, &p, &sequences, &queries, None, Some(&sink), false).unwrap();
            let want = attended(&cpu, &p, &sequences, &queries, None, Some(&sink), true).unwrap();
            near(
                &format!("{name}, a sink"),
                &floats(dtype, &got),
                &floats(dtype, &want),
                if dtype == DType::F32 {
                    1e-5
                } else {
                    1.0 / 128.0
                },
            );
        }
    }
}

#[test]
fn a_rows_read_depends_on_its_keys_alone() {
    let metal = metal();
    let p = attention(DType::BF16, [4, 2, 32, 32]);
    let w = p.widths().unwrap();
    let whole = vec![sequence(0, 2100, 0, vec![700, 1, 1399], w, 1)];
    let queries = values(2100 * w.queries, 3, 2.0);
    let all = attended(&metal, &p, &whole, &queries, None, None, true).unwrap();
    // The same rows in pieces, with keys in one buffer, beside another sequence.
    let row = w.read * 2;
    for (start, rows) in [(0, 1), (31, 2), (1023, 3), (2000, 100)] {
        let keyed = sequence(start, rows, 0, vec![start + rows], w, 1);
        let other = sequence(5, 1, 0, vec![6], w, 9);
        let mut both = queries[start * w.queries..(start + rows) * w.queries].to_vec();
        both.extend(values(w.queries, 8, 1.0));
        let got = attended(&metal, &p, &[keyed, other], &both, None, None, false).unwrap();
        assert!(
            got[..rows * row] == all[start * row..(start + rows) * row],
            "rows {start}.. of {rows}"
        );
    }
}

/// One sequence of `f32` with keys and values given, read by one row at the last place.
fn special(keys: Vec<f32>, values: Vec<f32>, sink: Option<f32>) -> [Vec<f32>; 2] {
    let p = attention(DType::F32, [1, 1, 2, 2]);
    let held = keys.len() / 2;
    let s = Keyed {
        start: held - 1,
        rows: 1,
        first: 0,
        cuts: vec![held],
        keys,
        values,
    };
    let queries = [1.0, 0.0];
    let sink = sink.map(|s| [s]);
    let read =
        |backend: &dyn Fn() -> rheon_core::Result<Vec<u8>>| floats(DType::F32, &backend().unwrap());
    let metal = metal();
    let cpu = Cpu::new();
    [
        read(&|| {
            attended(
                &metal,
                &p,
                std::slice::from_ref(&s),
                &queries,
                None,
                sink.as_ref().map(|s| &s[..]),
                true,
            )
        }),
        read(&|| {
            attended(
                &cpu,
                &p,
                std::slice::from_ref(&s),
                &queries,
                None,
                sink.as_ref().map(|s| &s[..]),
                true,
            )
        }),
    ]
}

#[test]
#[expect(clippy::cast_precision_loss, reason = "small sizes")]
fn scores_that_are_not_finite_and_values_near_the_largest_are_the_cpus() {
    let finite = |n: usize| -> Vec<f32> { (0..n).flat_map(|i| [i as f32 / 100.0, 0.0]).collect() };
    let values_of =
        |n: usize| -> Vec<f32> { (0..n).flat_map(|i| [i as f32, -(i as f32)]).collect() };
    // A leaf of only −∞ before finite scores, with a sink.
    let mut keys = [f32::NEG_INFINITY, 0.0].repeat(32);
    keys.extend(finite(40));
    let [got, want] = special(keys, values_of(72), Some(0.5));
    near("−∞ beside finite", &got, &want, 1e-6);
    // Only −∞, and a sink of −∞: NaN, as the CPU's.
    let [got, want] = special(
        [f32::NEG_INFINITY, 0.0].repeat(40),
        values_of(40),
        Some(f32::NEG_INFINITY),
    );
    assert!(
        got.iter().chain(&want).all(|v| v.is_nan()),
        "{got:?} {want:?}"
    );
    // NaN and +∞ scores: NaN.
    for bad in [f32::NAN, f32::INFINITY] {
        let mut keys = finite(50);
        keys[2 * 37] = bad;
        let [got, want] = special(keys, values_of(50), None);
        assert!(
            got.iter().chain(&want).all(|v| v.is_nan()),
            "{bad}: {got:?} {want:?}"
        );
    }
    // Two equal scores whose values are the largest; and scores 0 and −17 with such values.
    for second in [0.0, -17.0 * 2_f32.sqrt()] {
        let keys = vec![0.0, 0.0, second, 0.0];
        let [got, want] = special(keys, vec![f32::MAX, -f32::MAX, f32::MAX, -f32::MAX], None);
        assert_eq!(got, want, "scores 0 and {second}");
    }
}

/// A row's picks at `place`: every `every`th place of those it may read from `first`, then [`UNPICKED`] to `width`.
fn picks_of(first: usize, place: usize, every: usize, width: usize) -> Vec<u32> {
    let mut row: Vec<u32> = (first..=place)
        .step_by(every)
        .map(|p| u32::try_from(p).unwrap())
        .take(width)
        .collect();
    row.resize(width, UNPICKED);
    row
}

#[test]
fn reads_by_picks_agree_with_the_cpus() {
    let (cpu, metal) = (Cpu::new(), metal());
    for dtype in TYPES {
        for sizes in [[4, 2, 32, 32], [3, 1, 40, 24]] {
            let p = attention(dtype, sizes);
            let w = p.widths().unwrap();
            let width = 2100;
            // Rows of a prompt that read few, and decoding rows that read thousands, some keys before the sequence's first kept.
            let sequences = vec![
                sequence(3, 5, 0, vec![4, 4], w, 1),
                sequence(6000, 1, 100, vec![2000, 3901], w, 2),
            ];
            let mut picks = Vec::new();
            for r in 0..5 {
                picks.extend(picks_of(0, 3 + r, 1, width));
            }
            picks.extend(picks_of(100, 6000, 3, width));
            let queries = values(6 * w.queries, 3, 2.0);
            let name = format!("{dtype:?}, {sizes:?}");
            let got = attended(
                &metal,
                &p,
                &sequences,
                &queries,
                Some((&picks, width)),
                None,
                true,
            )
            .unwrap();
            let want = attended(
                &cpu,
                &p,
                &sequences,
                &queries,
                Some((&picks, width)),
                None,
                true,
            )
            .unwrap();
            near(
                &name,
                &floats(dtype, &got),
                &floats(dtype, &want),
                if dtype == DType::F32 {
                    1e-5
                } else {
                    1.0 / 128.0
                },
            );
        }
    }
}

/// A change that makes a row of picks wrong.
type Spoil = fn(&mut Vec<u32>);

#[test]
fn a_bad_pick_fails_its_batch() {
    let metal = metal();
    let p = attention(DType::BF16, [4, 2, 32, 32]);
    let w = p.widths().unwrap();
    let width = 40;
    let good = picks_of(10, 50, 1, width);
    let bads: [(&str, Spoil); 5] = [
        ("before the first key", |row| row[0] = 9),
        ("after the row", |row| row[39] = 51),
        ("out of order", |row| row.swap(3, 4)),
        ("twice", |row| row[5] = row[4]),
        ("after the end", |row| {
            row[30] = UNPICKED;
            row[31] = 45;
        }),
    ];
    for (what, spoil) in bads {
        let mut row = good.clone();
        spoil(&mut row);
        let s = sequence(50, 1, 10, vec![41], w, 1);
        let queries = values(w.queries, 3, 2.0);
        let result = attended(
            &metal,
            &p,
            std::slice::from_ref(&s),
            &queries,
            Some((&row, width)),
            None,
            true,
        );
        assert!(result.is_err(), "{what}");
    }
    let s = sequence(50, 1, 10, vec![41], w, 1);
    let queries = values(w.queries, 3, 2.0);
    attended(
        &metal,
        &p,
        std::slice::from_ref(&s),
        &queries,
        Some((&good, width)),
        None,
        true,
    )
    .unwrap();
}

#[test]
fn steps_with_values_of_their_own_are_the_cpus() {
    let (cpu, metal) = (Cpu::new(), metal());
    let p = attention(DType::F32, [4, 2, 32, 32]);
    let w = p.widths().unwrap();
    let sequences = vec![
        sequence(0, 6, 0, vec![6], w, 1),
        sequence(40, 1, 0, vec![41], w, 2),
    ];
    let queries = values(7 * w.queries, 3, 2.0);
    // A function first, so that the slopes' step isn't the first; each head its own slope and offset.
    let steps = [
        Spec::Each(rheon_layers::base::Unary::Scale(0.5)),
        Spec::Distance(vec![-0.5, -0.25, -0.125, 0.0625]),
        Spec::Offset(vec![1.0, -1.0, 2.0, -2.0]),
    ];
    let how = How {
        picks: None,
        sink: None,
        steps: &steps,
        apart: true,
    };
    let got = attended_as(&metal, &p, &sequences, &queries, &how).unwrap();
    let want = attended_as(&cpu, &p, &sequences, &queries, &how).unwrap();
    near(
        "steps",
        &floats(DType::F32, &got),
        &floats(DType::F32, &want),
        1e-5,
    );
}

#[test]
fn picks_are_read_as_far_as_their_first_unpicked() {
    let (cpu, metal) = (Cpu::new(), metal());
    let p = attention(DType::F32, [4, 2, 32, 32]);
    let w = p.widths().unwrap();
    let queries = values(w.queries, 3, 2.0);
    let s = sequence(9, 1, 0, vec![10], w, 1);
    // The same three picks at widths 3 and 1,025 give the same bytes, as the CPU's.
    let three = [2, 5, 9];
    let mut wide = three.to_vec();
    wide.resize(1025, UNPICKED);
    let read =
        |backend: &dyn Fn(&[u32], usize) -> Vec<u8>| [backend(&three, 3), backend(&wide, 1025)];
    let [narrow_metal, wide_metal] = read(&|picks, width| {
        attended(
            &metal,
            &p,
            std::slice::from_ref(&s),
            &queries,
            Some((picks, width)),
            None,
            true,
        )
        .unwrap()
    });
    let [narrow_cpu, _] = read(&|picks, width| {
        attended(
            &cpu,
            &p,
            std::slice::from_ref(&s),
            &queries,
            Some((picks, width)),
            None,
            true,
        )
        .unwrap()
    });
    assert_eq!(narrow_metal, wide_metal);
    near(
        "three picks",
        &floats(DType::F32, &narrow_metal),
        &floats(DType::F32, &narrow_cpu),
        1e-5,
    );
    // A row that picks nothing reads nothing: zeros, with a sink or without.
    let none = vec![UNPICKED; 40];
    for sink in [None, Some(&[0.5_f32, 1.0, -1.0, 2.0][..])] {
        let got = attended(
            &metal,
            &p,
            std::slice::from_ref(&s),
            &queries,
            Some((&none, 40)),
            sink,
            true,
        )
        .unwrap();
        assert!(
            floats(DType::F32, &got).iter().all(|v| *v == 0.0),
            "{sink:?}"
        );
    }
}

#[test]
#[expect(clippy::cast_precision_loss, reason = "small values")]
fn sinks_that_are_not_finite_are_the_cpus() {
    // Scores of only −∞, with sinks of NaN, +∞, −∞ and a finite one; and finite scores with each.
    let p = attention(DType::F32, [1, 1, 2, 2]);
    let s = |keys: Vec<f32>| Keyed {
        start: 39,
        rows: 1,
        first: 0,
        cuts: vec![40],
        keys,
        values: (0..80).map(|v| v as f32).collect(),
    };
    let queries = [1.0, 0.0];
    let (cpu, metal) = (Cpu::new(), metal());
    for keys in [
        [f32::NEG_INFINITY, 0.0].repeat(40),
        (0..40).flat_map(|i| [i as f32 / 10.0, 0.0]).collect(),
    ] {
        for sink in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.5] {
            let one = [s(keys.clone())];
            let got = floats(
                DType::F32,
                &attended(&metal, &p, &one, &queries, None, Some(&[sink]), true).unwrap(),
            );
            let want = floats(
                DType::F32,
                &attended(&cpu, &p, &one, &queries, None, Some(&[sink]), true).unwrap(),
            );
            let alike = got.iter().zip(&want).all(|(g, w)| {
                (g.is_nan() && w.is_nan()) || (g - w).abs() <= 1e-5 * w.abs().max(1.0)
            });
            assert!(alike, "sink {sink}, scores {}: {got:?} {want:?}", keys[0]);
        }
    }
}

#[test]
fn a_bad_pick_past_the_first_run_fails_the_batch() {
    let metal = metal();
    let p = attention(DType::BF16, [4, 2, 32, 32]);
    let w = p.widths().unwrap();
    let width = 2100;
    let s = sequence(3000, 1, 0, vec![3001], w, 1);
    let queries = values(w.queries, 3, 2.0);
    let good = picks_of(0, 3000, 1, width);
    for at in [1023, 1024, 1500, 2099] {
        let mut row = good.clone();
        row[at] = row[at - 1];
        let result = attended(
            &metal,
            &p,
            std::slice::from_ref(&s),
            &queries,
            Some((&row, width)),
            None,
            true,
        );
        assert!(result.is_err(), "a pick repeated at {at}");
    }
}

#[test]
fn places_past_32_bits_of_rows_are_read() {
    let (cpu, metal) = (Cpu::new(), metal());
    let p = attention(DType::F32, [2, 1, 32, 32]);
    let w = p.widths().unwrap();
    // Rows at 2^32 − 1 and 2^32, whose keys are the 5 places before and through them.
    let start = u32::MAX as usize;
    let s = sequence(start, 2, start - 3, vec![5], w, 1);
    let queries = values(2 * w.queries, 3, 2.0);
    let last = u32::MAX - 1;
    let picks: Vec<u32> = [[last - 2, last, UNPICKED], [last - 2, last - 1, last]].concat();
    let got = attended(
        &metal,
        &p,
        std::slice::from_ref(&s),
        &queries,
        Some((&picks, 3)),
        None,
        true,
    )
    .unwrap();
    let want = attended(
        &cpu,
        &p,
        std::slice::from_ref(&s),
        &queries,
        Some((&picks, 3)),
        None,
        true,
    )
    .unwrap();
    near(
        "past 32 bits",
        &floats(DType::F32, &got),
        &floats(DType::F32, &want),
        1e-5,
    );
    // The second row alone, at 2^32, is the same.
    let second = Keyed {
        start: start + 1,
        rows: 1,
        first: s.first,
        cuts: s.cuts.clone(),
        keys: s.keys.clone(),
        values: s.values.clone(),
    };
    let alone = attended(
        &metal,
        &p,
        &[second],
        &queries[w.queries..],
        Some((&picks[3..], 3)),
        None,
        true,
    )
    .unwrap();
    assert_eq!(alone, got[got.len() / 2..]);
}

/// A source that rows read by picks: its sequences' keys and values, and each row's picks, `width` of them.
struct Source {
    sequences: Vec<Keyed>,
    picks: Vec<u32>,
    width: usize,
}

/// The rows of `sources`' sequences, each reading its picks of every source in one softmax, with a sink if given.
fn read_sources<B: Reads>(
    backend: &B,
    p: &AttendParams,
    sources: &[Source],
    queries: &[f32],
    sink: Option<&[f32]>,
    (weighting, form): (Weighting, ReadForm),
) -> rheon_core::Result<Vec<u8>> {
    read_sources_in(backend, p, sources, queries, sink, (weighting, Some(form)))
}

/// As [`read_sources`], in `form` if given, else as the backend chooses.
fn read_sources_in<B: Reads>(
    backend: &B,
    p: &AttendParams,
    sources: &[Source],
    queries: &[f32],
    sink: Option<&[f32]>,
    (weighting, form): (Weighting, Option<ReadForm>),
) -> rheon_core::Result<Vec<u8>> {
    let w = p.widths()?;
    let rows: usize = sources[0].sequences.iter().map(|s| s.rows).sum();
    let held: Vec<_> = (sources.iter())
        .map(|source| segments(backend, p, &source.sequences, true))
        .collect();
    let keyed: Vec<Vec<KeyedRows<'_, B>>> = (sources.iter().zip(&held))
        .map(|(source, (buffers, held))| {
            (source.sequences.iter().zip(held))
                .map(|(s, [keys, values])| KeyedRows {
                    start: s.start,
                    rows: s.rows,
                    first: s.first,
                    keys: cache_rows(buffers, keys),
                    values: cache_rows(buffers, values),
                })
                .collect()
        })
        .collect();
    let picks: Vec<B::Buffer> = (sources.iter())
        .map(|source| upload_u32s(backend, &source.picks, [rows, source.width]))
        .collect();
    let picked: Vec<PickedSource<'_, B>> = (keyed.iter().zip(&picks).zip(sources))
        .map(|((keyed, picks), source)| PickedSource::ascending(keyed, (picks, source.width)))
        .collect();
    let queries = upload(backend, p.dtype, &[rows, w.queries], queries);
    let sink = sink.map(|sink| upload(backend, DType::F32, &[p.heads], sink));
    let combining = Combining {
        steps: Vec::new(),
        sink: sink.as_ref(),
        weighting,
    };
    let mut out = backend.alloc(&TensorDesc::new(p.dtype, [rows, w.read]))?;
    let queries = CacheRows {
        buffer: &queries,
        start: 0,
        rows,
    };
    run(backend, |batch| {
        backend.read_in(batch, form, p, &combining, &queries, &picked, &mut out)
    })?;
    Ok(B::read(&out))
}

/// A backend that reads by picks in a form, or as it chooses; without forms, as it reads.
trait Reads: Read + AttendPicked {
    #[expect(
        clippy::too_many_arguments,
        reason = "the operands of a read, and its form"
    )]
    fn read_in(
        &self,
        batch: &mut Self::Batch,
        form: Option<ReadForm>,
        params: &AttendParams,
        combining: &Combining<'_, Self>,
        queries: &CacheRows<'_, Self>,
        sources: &[PickedSource<'_, Self>],
        out: &mut Self::Buffer,
    ) -> rheon_core::Result<()>;
}

impl Reads for Cpu {
    fn read_in(
        &self,
        batch: &mut Self::Batch,
        _: Option<ReadForm>,
        params: &AttendParams,
        combining: &Combining<'_, Self>,
        queries: &CacheRows<'_, Self>,
        sources: &[PickedSource<'_, Self>],
        out: &mut Self::Buffer,
    ) -> rheon_core::Result<()> {
        self.attend_picked(batch, params, combining, queries, sources, out)
    }
}

impl Reads for Metal {
    fn read_in(
        &self,
        batch: &mut Self::Batch,
        form: Option<ReadForm>,
        params: &AttendParams,
        combining: &Combining<'_, Self>,
        queries: &CacheRows<'_, Self>,
        sources: &[PickedSource<'_, Self>],
        out: &mut Self::Buffer,
    ) -> rheon_core::Result<()> {
        attend_picked_in(self, batch, form, params, combining, queries, sources, out)
    }
}

/// The rows of `list`, each a buffer of `buffers`, a first row and rows.
fn cache_rows<'a, B: Read>(
    buffers: &'a [B::Buffer],
    list: &[(usize, usize, usize)],
) -> Vec<CacheRows<'a, B>> {
    list.iter()
        .map(|&(b, start, rows)| CacheRows {
            buffer: &buffers[b],
            start,
            rows,
        })
        .collect()
}

fn upload_u32s<B: Read>(backend: &B, words: &[u32], shape: [usize; 2]) -> B::Buffer {
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let view = rheon_core::TensorView::new(TensorDesc::new(DType::U32, shape), &bytes).unwrap();
    backend.upload(&view).unwrap()
}

/// Sources as a model of a window and compressed entries reads them: a window of the last places, entries of their own that start
/// elsewhere, and between them a source that only some rows pick from; or the first two alone.
fn sources(p: &AttendParams, three: bool, window: usize) -> Vec<Source> {
    // A prompt's rows, and a decoded row of another sequence.
    sources_of(p, three, window, &[(40, 6, 0), (900, 1, 500)])
}

/// As [`sources`], of sequences each of a first row's place, rows, and the window's first place.
fn sources_of(
    p: &AttendParams,
    three: bool,
    window: usize,
    spans: &[(usize, usize, usize)],
) -> Vec<Source> {
    let w = p.widths().unwrap();
    let rows: usize = spans.iter().map(|&(_, rows, _)| rows).sum();
    let places = || {
        spans
            .iter()
            .flat_map(|&(start, rows, _)| (start..start + rows).zip(std::iter::repeat(start)))
    };
    let window_rows = |seed| {
        (spans.iter())
            .map(|&(start, rows, first)| {
                sequence(start, rows, first, vec![start + rows - first], w, seed)
            })
            .collect()
    };
    let mut window_picks = Vec::with_capacity(rows * window);
    for (place, _) in places() {
        let first = place
            .saturating_sub(window - 1)
            .max(if place >= 900 { 500 } else { 0 });
        window_picks.extend(picks_of(first, place, 1, window));
    }
    let mut all = vec![Source {
        sequences: window_rows(1),
        picks: window_picks,
        width: window,
    }];
    if three {
        // Rows of the prompt pick nothing here, the decoded row a few.
        let middle = (spans.iter())
            .map(|&(start, rows, _)| sequence(start, rows, 7, vec![30], w, 3))
            .collect();
        let mut picks = Vec::new();
        for (place, _) in places() {
            picks.extend(if place >= 900 {
                picks_of(9, 30, 4, 12)
            } else {
                vec![UNPICKED; 12]
            });
        }
        all.push(Source {
            sequences: middle,
            picks,
            width: 12,
        });
    }
    let entries = (spans.iter())
        .map(|&(start, rows, _)| sequence(start, rows, 2, vec![60], w, 5))
        .collect();
    let mut picks = Vec::new();
    for (place, _) in places() {
        picks.extend(picks_of(2, (place / 4).min(61), 2, 20));
    }
    all.push(Source {
        sequences: entries,
        picks,
        width: 20,
    });
    all
}

#[test]
fn reads_of_several_sources_with_a_sink_agree_with_the_cpus() {
    let (cpu, metal) = (Cpu::new(), metal());
    for dtype in TYPES {
        for sizes in [[4, 1, 64, 64], [4, 2, 32, 32]] {
            let p = attention(dtype, sizes);
            let w = p.widths().unwrap();
            let queries = values(7 * w.queries, 3, 2.0);
            let sink = [0.5_f32, -1.0, 2.0, f32::NEG_INFINITY];
            for three in [false, true] {
                let sources = sources(&p, three, 16);
                let wide = Weighting::Wide;
                let got = read_sources(
                    &metal,
                    &p,
                    &sources,
                    &queries,
                    Some(&sink),
                    (wide, ReadForm::Tree),
                );
                let want = read_sources(
                    &cpu,
                    &p,
                    &sources,
                    &queries,
                    Some(&sink),
                    (wide, ReadForm::Tree),
                );
                let name = format!("{dtype:?}, {sizes:?}, three sources {three}");
                near(
                    &name,
                    &floats(dtype, &got.unwrap()),
                    &floats(dtype, &want.unwrap()),
                    if dtype == DType::F32 {
                        1e-5
                    } else {
                        1.0 / 128.0
                    },
                );
            }
        }
    }
}

#[test]
fn a_sources_padding_moves_no_other_sources_reads() {
    let metal = metal();
    let p = attention(DType::F32, [4, 1, 64, 64]);
    let w = p.widths().unwrap();
    let queries = values(7 * w.queries, 3, 2.0);
    let narrow = sources(&p, true, 16);
    let mut wide = sources(&p, true, 16);
    // The window's picks padded to 45 slots, moving the later sources' slots but none of the row's reads.
    let rows = wide[0].picks.len() / 16;
    wide[0].picks = (wide[0].picks.chunks(16))
        .flat_map(|row| row.iter().copied().chain([UNPICKED; 29]))
        .collect();
    wide[0].width = 45;
    assert_eq!(wide[0].picks.len(), rows * 45);
    let read = |sources| {
        read_sources(
            &metal,
            &p,
            sources,
            &queries,
            None,
            (Weighting::Wide, ReadForm::Tree),
        )
        .unwrap()
    };
    assert_eq!(read(&narrow), read(&wide));
}

#[test]
fn a_bad_pick_of_a_later_source_fails_its_batch() {
    let metal = metal();
    let p = attention(DType::BF16, [4, 1, 64, 64]);
    let w = p.widths().unwrap();
    let queries = values(7 * w.queries, 3, 2.0);
    let mut sources = sources(&p, false, 16);
    // An entry before the entries' first.
    sources[1].picks[0] = 1;
    let result = read_sources(
        &metal,
        &p,
        &sources,
        &queries,
        None,
        (Weighting::Wide, ReadForm::Tree),
    );
    assert!(result.is_err(), "{result:?}");
}

/// The forms of a read by blocks, each against the CPU's definition: by head, its channels whole and split.
const BY_HEAD: [ReadForm; 3] = [
    ReadForm::ByHead { splits: 1 },
    ReadForm::ByHead { splits: 2 },
    ReadForm::ByHead { splits: 4 },
];

/// Whether this GPU reads heads together: its 8 × 8 multiply-adds pass the probe.
fn together_here() -> bool {
    tiles(&metal()).unwrap()
}

/// What a read in a form gives where heads can't be read together: the read of its fallback, by head for `Blocks`, the tree for `Wide`.
const fn fallback(weighting: Weighting) -> ReadForm {
    match weighting {
        Weighting::Blocks { .. } => ReadForm::ByHead { splits: 1 },
        _ => ReadForm::Tree,
    }
}

/// The forms of a read by blocks that `p` can take here: by head, and heads together, its scores made by each split or once, if a key
/// head has 8 heads each and this GPU reads them together.
fn forms(p: &AttendParams) -> Vec<ReadForm> {
    let together = (p.heads / p.key_heads).is_multiple_of(8) && together_here();
    let splits = [1, 2, 4]
        .into_iter()
        .filter(|s| p.value.is_multiple_of(8 * s));
    let heads =
        splits.flat_map(|splits| [ReadForm::Heads { splits }, ReadForm::ScoresOnce { splits }]);
    BY_HEAD
        .into_iter()
        .chain(heads.filter(|_| together))
        .collect()
}

const BLOCKS: Weighting = Weighting::Blocks {
    slots: 64,
    rounded: DType::BF16,
};

fn tolerance(dtype: DType) -> f32 {
    if dtype == DType::F32 {
        1e-5
    } else {
        1.0 / 128.0
    }
}

#[test]
fn reads_by_blocks_agree_with_the_cpus_definition() {
    let (cpu, metal) = (Cpu::new(), metal());
    let weightings = [
        BLOCKS,
        Weighting::Blocks {
            slots: 64,
            rounded: DType::F32,
        },
        Weighting::Wide,
    ];
    for dtype in TYPES {
        for sizes in [
            [4, 1, 64, 64],
            [4, 2, 32, 32],
            [8, 1, 64, 64],
            [16, 2, 32, 32],
        ] {
            let p = attention(dtype, sizes);
            let sink: Vec<f32> = [0.5_f32, -1.0, 2.0, f32::NEG_INFINITY]
                .into_iter()
                .cycle()
                .take(p.heads)
                .collect();
            let w = p.widths().unwrap();
            let queries = values(7 * w.queries, 3, 2.0);
            for (three, window) in [(false, 40), (true, 40), (true, 70)] {
                let sources = sources(&p, three, window);
                for weighting in weightings {
                    for form in forms(&p) {
                        for sink in [None, Some(&sink[..])] {
                            let how = (weighting, form);
                            let got = read_sources(&metal, &p, &sources, &queries, sink, how);
                            let want = read_sources(&cpu, &p, &sources, &queries, sink, how);
                            let name = format!(
                                "{dtype:?}, {sizes:?}, three {three}, window {window}, {how:?}, sink {}",
                                sink.is_some()
                            );
                            near(
                                &name,
                                &floats(dtype, &got.unwrap()),
                                &floats(dtype, &want.unwrap()),
                                tolerance(dtype),
                            );
                        }
                    }
                }
            }
        }
    }
}

/// `attend_blocks` of `bf16` with 32 channels, read `Wide` with a sink. Under Metal's shader validation on macOS 27.2.1 (an Apple M4
/// Max), and only there, its answers are wrong: deterministic, with no fault reported, and right once any one of the global memory,
/// threadgroup memory or resource usage instrumentations is off, so we take it for the instrumentation's. A read is never by head
/// when `Wide` unless asked for.
#[test]
fn a_wide_read_by_head_with_a_sink_is_the_cpus() {
    let (cpu, metal) = (Cpu::new(), metal());
    let p = attention(DType::BF16, [4, 1, 32, 32]);
    let w = p.widths().unwrap();
    let queries = values(7 * w.queries, 3, 2.0);
    let sources = sources(&p, false, 40);
    let sink = [0.5, -1.0, 2.0, f32::NEG_INFINITY];
    let how = (Weighting::Wide, ReadForm::ByHead { splits: 1 });

    let got = read_sources(&metal, &p, &sources, &queries, Some(&sink), how).unwrap();
    let want = read_sources(&cpu, &p, &sources, &queries, Some(&sink), how).unwrap();

    near(
        "wide by head, sink",
        &floats(DType::BF16, &got),
        &floats(DType::BF16, &want),
        tolerance(DType::BF16),
    );
}

#[test]
fn a_rows_read_by_blocks_is_the_same_alone() {
    let metal = metal();
    let p = attention(DType::BF16, [8, 1, 64, 64]);
    let w = p.widths().unwrap();
    let queries = values(7 * w.queries, 3, 2.0);
    let all = sources(&p, true, 40);
    // The decoded row's sequence alone.
    let alone: Vec<Source> = (all.iter())
        .map(|source| Source {
            sequences: vec![source.sequences[1].clone()],
            picks: source.picks[6 * source.width..].to_vec(),
            width: source.width,
        })
        .collect();
    for weighting in [BLOCKS, Weighting::Wide] {
        for form in forms(&p) {
            let how = (weighting, form);
            let both = read_sources(&metal, &p, &all, &queries, None, how).unwrap();
            let one = read_sources(&metal, &p, &alone, &queries[6 * w.queries..], None, how);
            assert_eq!(&both[6 * w.read * 2..], one.unwrap().as_slice(), "{how:?}");
        }
    }
}

#[test]
fn a_sources_padding_moves_no_reads_of_wide_blocks() {
    let metal = metal();
    let p = attention(DType::F32, [8, 1, 64, 64]);
    let w = p.widths().unwrap();
    let queries = values(7 * w.queries, 3, 2.0);
    let narrow = sources(&p, true, 40);
    let mut wide = sources(&p, true, 40);
    wide[0].picks = (wide[0].picks.chunks(40))
        .flat_map(|row| row.iter().copied().chain([UNPICKED; 29]))
        .collect();
    wide[0].width = 69;
    for form in forms(&p) {
        let how = (Weighting::Wide, form);
        let got = read_sources(&metal, &p, &wide, &queries, None, how).unwrap();
        let want = read_sources(&metal, &p, &narrow, &queries, None, how).unwrap();
        assert_eq!(got, want, "{form:?}");
    }
}

/// The shape of [`alike`]'s read: 8 heads of 8 channels on one key head.
fn alike_params() -> AttendParams {
    attention(DType::F32, [8, 1, 8, 8])
}

/// 8 alike heads of 8 channels reading every key of one sequence, as `how` says, on Metal and on the CPU. Each key and value is given
/// by its first two channels, the others zero; each query is `[1, 0, …]`.
fn alike(
    keys: &[f32],
    values: &[f32],
    sink: Option<f32>,
    how: (Weighting, ReadForm),
) -> [Vec<f32>; 2] {
    let p = alike_params();
    let held = keys.len() / 2;
    let wide = |two: &[f32]| -> Vec<f32> {
        two.chunks(2)
            .flat_map(|pair| pair.iter().copied().chain([0.0; 6]))
            .collect()
    };
    let source = Source {
        sequences: vec![Keyed {
            start: held - 1,
            rows: 1,
            first: 0,
            cuts: vec![held],
            keys: wide(keys),
            values: wide(values),
        }],
        picks: (0..u32::try_from(held).unwrap()).collect(),
        width: held,
    };
    let sink = sink.map(|s| [s; 8]);
    let sink = sink.as_ref().map(|s| &s[..]);
    let queries: Vec<f32> = (0..8)
        .flat_map(|_| [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        .collect();
    let sources = std::slice::from_ref(&source);
    let got = read_sources(&metal(), &p, sources, &queries, sink, how);
    let want = read_sources(&Cpu::new(), &p, sources, &queries, sink, how);
    [
        floats(DType::F32, &got.unwrap()),
        floats(DType::F32, &want.unwrap()),
    ]
}

#[test]
fn scores_of_minus_infinity_below_the_floor_and_nan_are_the_cpus() {
    for form in forms(&alike_params()) {
        for weighting in [Weighting::Wide, BLOCKS] {
            let how = (weighting, form);
            // 64 scores of `-∞`, then one finite.
            let mut keys: Vec<f32> = (0..64).flat_map(|_| [f32::NEG_INFINITY, 0.0]).collect();
            keys.extend([0.5, 0.0]);
            let values: Vec<f32> = (0..65_u8).flat_map(|i| [f32::from(i), 1.0]).collect();
            let [got, want] = alike(&keys, &values, None, how);
            near(&format!("then finite, {how:?}"), &got, &want, 1e-6);
            // Every score `-∞`, under a finite sink, one of `-∞`, and none.
            let keys: Vec<f32> = (0..3).flat_map(|_| [f32::NEG_INFINITY, 0.0]).collect();
            for sink in [Some(1.5), Some(f32::NEG_INFINITY), None] {
                let [got, want] = alike(&keys, &[1.0; 6], sink, how);
                near(
                    &format!("all -inf, sink {sink:?}, {how:?}"),
                    &got,
                    &want,
                    1e-6,
                );
            }
            // One pick below the floor that `Blocks` starts from.
            let [got, want] = alike(&[-2e30, 0.0], &[3.0, -1.0], None, how);
            near(&format!("below the floor, {how:?}"), &got, &want, 1e-6);
            // A NaN score.
            let keys = vec![1.0, 0.0, f32::NAN, 0.0, 2.0, 0.0];
            let [got, want] = alike(&keys, &[1.0; 6], Some(0.0), how);
            near(&format!("NaN, {how:?}"), &got, &want, 1e-6);
        }
    }
}

#[test]
fn heads_together_give_the_same_bytes_split_any_way_and_with_scores_once() {
    let metal = metal();
    for dtype in TYPES {
        let p = attention(dtype, [8, 1, 64, 64]);
        let w = p.widths().unwrap();
        let queries = values(7 * w.queries, 3, 2.0);
        let sources = sources(&p, true, 70);
        let sink = [0.5_f32, -1.0, 2.0, f32::NEG_INFINITY, 0.0, 1.0, -2.0, 3.0];
        for weighting in [BLOCKS, Weighting::Wide] {
            let read = |form| {
                read_sources(
                    &metal,
                    &p,
                    &sources,
                    &queries,
                    Some(&sink),
                    (weighting, form),
                )
                .unwrap()
            };
            if !together_here() {
                let refused = read_sources(
                    &metal,
                    &p,
                    &sources,
                    &queries,
                    None,
                    (weighting, ReadForm::Heads { splits: 1 }),
                );
                assert_matches!(refused, Err(Error::Unsupported(_)));
                continue;
            }
            let first = read(ReadForm::Heads { splits: 1 });
            for splits in [1, 2, 4, 8] {
                for form in [ReadForm::Heads { splits }, ReadForm::ScoresOnce { splits }] {
                    assert_eq!(read(form), first, "{dtype:?}, {weighting:?}, {form:?}");
                }
            }
        }
    }
}

#[test]
fn reads_as_chosen_for_each_sequences_rows_are_the_heads_bytes() {
    let metal = metal();
    // The model's shape, and one whose value channels can't split 4 ways in 8s: a row alone takes 2.
    for sizes in [[8, 1, 64, 64], [8, 1, 40, 16]] {
        let p = attention(DType::BF16, sizes);
        let w = p.widths().unwrap();
        // A prompt of 9 rows (scores once) and a decoded row (heads together): each takes its own form.
        let spans = [(40, 9, 0), (900, 1, 500)];
        let queries = values(10 * w.queries, 3, 2.0);
        let sources = sources_of(&p, true, 70, &spans);
        // The decoded row alone, its call of one row.
        let alone: Vec<Source> = (sources.iter())
            .map(|source| Source {
                sequences: vec![source.sequences[1].clone()],
                picks: source.picks[9 * source.width..].to_vec(),
                width: source.width,
            })
            .collect();
        for weighting in [BLOCKS, Weighting::Wide] {
            let form = if together_here() {
                ReadForm::Heads { splits: 1 }
            } else {
                fallback(weighting)
            };
            let want =
                read_sources(&metal, &p, &sources, &queries, None, (weighting, form)).unwrap();
            let got = read_sources_in(&metal, &p, &sources, &queries, None, (weighting, None));
            assert_eq!(got.unwrap(), want, "{sizes:?}, {weighting:?}");
            let one = read_sources_in(
                &metal,
                &p,
                &alone,
                &queries[9 * w.queries..],
                None,
                (weighting, None),
            );
            assert_eq!(
                one.unwrap(),
                want[9 * w.read * 2..],
                "{sizes:?}, {weighting:?}, alone"
            );
        }
    }
}

/// A read's values as `bf16` numbers in order, so that values a step apart are 1 apart.
fn ordered(value: f32) -> i32 {
    let bits = i32::from(half::bf16::from_f32(value).to_bits());
    if bits & 0x8000 != 0 {
        -(bits & 0x7fff)
    } else {
        bits
    }
}

#[test]
fn the_references_read_is_every_forms_within_a_step_of_its_definition() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../rheon-backend-cpu/tests/fixtures/deepseek_pieces.safetensors");
    let file = Safetensors::read(&path).unwrap();
    let floats_of = |name: &str| file.require(name).unwrap().to_f32s().unwrap();
    let picks_of = |name: &str| -> (Vec<u32>, usize) {
        let bytes = file.require(name).unwrap().bytes();
        let words: Vec<u32> = (bytes.as_chunks().0.iter())
            .map(|&b| u32::try_from(i32::from_le_bytes(b)).unwrap_or(UNPICKED))
            .collect();
        let width = words.len() / 4;
        (words, width)
    };
    let p = attention(DType::BF16, [8, 1, 64, 64]);
    // The fixture's one sequence: 4 rows from place 5, reading 6 rows of its window and 5 entries, from place 0.
    let source = |cache: &str, picks: &str, held: usize| {
        let all = floats_of(cache);
        let (picks, width) = picks_of(picks);
        Source {
            sequences: vec![Keyed {
                start: 5,
                rows: 4,
                first: 0,
                cuts: vec![held],
                keys: all[..held * 64].to_vec(),
                values: all[..held * 64].to_vec(),
            }],
            picks,
            width,
        }
    };
    let sources = [
        source("attend.window", "attend.window_picks", 6),
        source("attend.entries", "attend.entry_picks", 5),
    ];
    let (queries, sink) = (floats_of("attend.queries"), floats_of("attend.sink"));
    let tiled = [
        ReadForm::Heads { splits: 1 },
        ReadForm::Heads { splits: 4 },
        ReadForm::ScoresOnce { splits: 2 },
    ];
    let mut forms = vec![None, Some(ReadForm::ByHead { splits: 1 })];
    if together_here() {
        forms.extend(tiled.map(Some));
    }
    for weighting in [BLOCKS, Weighting::Wide] {
        let defined = read_sources(
            &Cpu::new(),
            &p,
            &sources,
            &queries,
            Some(&sink),
            (weighting, ReadForm::Tree),
        );
        let defined = floats(DType::BF16, &defined.unwrap());
        for &form in &forms {
            let got = read_sources_in(
                &metal(),
                &p,
                &sources,
                &queries,
                Some(&sink),
                (weighting, form),
            );
            let got = floats(DType::BF16, &got.unwrap());
            let far = (got.iter().zip(&defined))
                .filter(|&(g, d)| !g.is_finite() || (ordered(*g) - ordered(*d)).abs() > 1)
                .count();
            assert_eq!(far, 0, "{weighting:?}, {form:?}");
        }
    }
}

#[test]
fn a_block_of_no_score_adds_nothing_beside_values_past_the_largest() {
    // 64 scores of `-∞` whose values are infinite, then one finite: read `Wide`, the block adds nothing in every form.
    let mut keys: Vec<f32> = (0..64).flat_map(|_| [f32::NEG_INFINITY, 0.0]).collect();
    keys.extend([0.5, 0.0]);
    let mut values: Vec<f32> = (0..64).flat_map(|_| [f32::INFINITY, 1.0]).collect();
    values.extend([3.0, 1.0]);
    let read = |form| {
        let p = alike_params();
        let held = keys.len() / 2;
        let wide = |two: &[f32]| -> Vec<f32> {
            two.chunks(2)
                .flat_map(|pair| pair.iter().copied().chain([0.0; 6]))
                .collect()
        };
        let source = Source {
            sequences: vec![Keyed {
                start: held - 1,
                rows: 1,
                first: 0,
                cuts: vec![held],
                keys: wide(&keys),
                values: wide(&values),
            }],
            picks: (0..u32::try_from(held).unwrap()).collect(),
            width: held,
        };
        let queries: Vec<f32> = (0..8)
            .flat_map(|_| [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            .collect();
        let got = read_sources(
            &metal(),
            &p,
            std::slice::from_ref(&source),
            &queries,
            None,
            (Weighting::Wide, form),
        );
        floats(DType::F32, &got.unwrap())
    };
    let by_head = read(ReadForm::ByHead { splits: 1 });
    assert!(by_head.iter().all(|v| v.is_finite()), "{by_head:?}");
    if !together_here() {
        return;
    }
    for form in [
        ReadForm::Heads { splits: 1 },
        ReadForm::ScoresOnce { splits: 1 },
    ] {
        assert_eq!(read(form), by_head, "{form:?}");
    }
}

#[test]
fn keys_too_wide_for_threadgroup_memory_read_as_their_fallback_alone_and_in_a_batch() {
    let metal = metal();
    // 8 heads of 1,024 channels: their queries alone fill 32 KiB.
    let p = attention(DType::BF16, [8, 1, 1024, 64]);
    let w = p.widths().unwrap();
    let spans = [(40, 9, 0), (900, 1, 500)];
    let queries = values(10 * w.queries, 3, 2.0);
    let sources = sources_of(&p, false, 70, &spans);
    let alone: Vec<Source> = (sources.iter())
        .map(|source| Source {
            sequences: vec![source.sequences[1].clone()],
            picks: source.picks[9 * source.width..].to_vec(),
            width: source.width,
        })
        .collect();
    let room = metal.threadgroup_memory();
    for weighting in [BLOCKS, Weighting::Wide] {
        let got = read_sources_in(&metal, &p, &sources, &queries, None, (weighting, None)).unwrap();
        let one = read_sources_in(
            &metal,
            &p,
            &alone,
            &queries[9 * w.queries..],
            None,
            (weighting, None),
        )
        .unwrap();
        assert_eq!(one, got[9 * w.read * 2..], "{weighting:?}, alone");
        // Where the queries alone fill its memory.
        if room <= 8 * 1024 * size_of::<f32>() {
            let want = read_sources(
                &metal,
                &p,
                &sources,
                &queries,
                None,
                (weighting, fallback(weighting)),
            );
            assert_eq!(got, want.unwrap(), "{weighting:?}");
            let refused = read_sources(
                &metal,
                &p,
                &sources,
                &queries,
                None,
                (weighting, ReadForm::Heads { splits: 1 }),
            );
            assert_matches!(refused, Err(Error::Unsupported(_)));
        }
    }
}
