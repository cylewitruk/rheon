//! Rotation, pooled keys and attention against the CPU's, and against themselves.

#![cfg(target_os = "macos")]

use rheon_backend_cpu::Backend as Cpu;
use std::assert_matches;

use rheon_core::{CacheRows, DType, Error, TensorDesc};
use rheon_layers_attn::{
    Attend, AttendParams, AttendPicked, Channels, Combining, KeyedRows, Pairs, PickedSource,
    PoolGated, PoolKeys, PoolParams, PooledIndex, Rotate, RotateParams, ScoreStep, Span, SumFrom,
    UNPICKED, Weighting, sources::All,
};

use both::{Read, metal, output, run, upload, values};
use rows::{floats, gpu::near, same};

mod both;
mod rows;

const TYPES: [DType; 2] = [DType::F32, DType::BF16];

#[expect(clippy::cast_precision_loss, reason = "small sizes")]
fn turn<B: Read + Rotate>(backend: &B, p: &RotateParams, spans: &[Span], x: &[f32]) -> Vec<u8> {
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
        |batch, out| backend.rotate(batch, p, &frequencies, spans, &x, out),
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
    for dtype in TYPES {
        // Whole heads, a part of each (Qwen's), and keys that stand for blocks.
        for (heads, dim, rotated, stride) in [
            (2, 8, 8, 1),
            (3, 32, 8, 1),
            (1, 128, 64, 1),
            (2, 16, 16, 64),
        ] {
            let p = RotateParams {
                dtype,
                heads,
                dim,
                rotated,
                stride,
                channels: Channels::First,
                pairs: Pairs::Halves,
            };
            let x = values(9 * heads * dim, dim, 2.0);
            let [got, want] = [turn(&metal, &p, &spans, &x), turn(&cpu, &p, &spans, &x)];
            let name =
                format!("{dtype:?}, {heads} heads of {dim}, {rotated} turned, every {stride}");
            // Channels that don't turn are copied.
            let size = dtype.size_bytes();
            for (at, (g, w)) in got
                .chunks(dim * size)
                .zip(want.chunks(dim * size))
                .enumerate()
            {
                same(
                    &format!("{name}, head {at}"),
                    &g[rotated * size..],
                    &w[rotated * size..],
                    dtype,
                );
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
    let all = turn(&metal, &p, &[Span { start: 10, rows: 6 }], &x);
    let last = turn(&metal, &p, &[Span { start: 14, rows: 2 }], &x[4 * 128..]);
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

/// `blocks` blocks of `values` and `gates` pooled by `params`, with `offset`.
fn gated<B: Read + PoolGated>(
    backend: &B,
    params: &PoolParams,
    blocks: usize,
    [values, gates, offset]: [&[f32]; 3],
) -> rheon_core::Result<Vec<u8>> {
    let rows = blocks * params.block;
    let (v, g) = (
        upload(backend, params.inputs, &[rows, params.width], values),
        upload(backend, params.inputs, &[rows, params.width], gates),
    );
    let o = upload(backend, DType::F32, &[params.block, params.width], offset);
    let out = TensorDesc::new(params.dtype, [blocks, params.width]);
    output(backend, &out, |batch, out| {
        backend.pool_gated(batch, params, &v, &g, Some(&o), out)
    })
}

/// GLM-5's pooling, values and gates of `T` with offsets, from `-0`: near the CPU's, and a channel of `-0` values `-0` on both. Other
/// forms are refused until Metal computes them.
#[test]
fn gated_pools_are_near_the_cpus() {
    let (cpu, metal) = (Cpu::new(), metal());
    let (width, block, blocks) = (12, 4, 5);
    let mut v = values(blocks * block * width, 1, 2.0);
    for row in 0..blocks * block {
        v[row * width] = -0.0;
    }
    let (g, o) = (values(v.len(), 2, 4.0), values(block * width, 3, 1.0));
    for dtype in TYPES {
        let params = PoolParams {
            dtype,
            inputs: dtype,
            width,
            block,
            from: SumFrom::Negative,
        };
        let name = format!("{dtype:?}");
        let got = gated(&metal, &params, blocks, [&v, &g, &o]).unwrap();
        let want = gated(&cpu, &params, blocks, [&v, &g, &o]).unwrap();
        let (got, want) = (floats(dtype, &got), floats(dtype, &want));
        near(&name, &got, &want, 1e-2);
        for (got, want) in got.iter().zip(&want).step_by(width) {
            assert_eq!(
                [got.to_bits(), want.to_bits()],
                [(-0.0_f32).to_bits(); 2],
                "{name}"
            );
        }
        for other in [
            PoolParams {
                inputs: DType::F32,
                dtype: DType::BF16,
                ..params
            },
            PoolParams {
                from: SumFrom::Positive,
                ..params
            },
        ] {
            let got = gated(&metal, &other, blocks, [&v, &g, &o]);
            assert_matches!(got, Err(Error::Unsupported(_)), "{other:?}");
        }
    }
}

/// A sequence for attention: its first row's place, rows, first key's place, and its keys and values, cut into segments of `cuts` rows.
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
    Each(rheon_layers_base::Unary),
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
            let sources = [PickedSource {
                sequences: &keyed,
                picks: (picks, *width),
            }];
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
    w: rheon_layers_attn::HeadWidths,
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
        Spec::Each(rheon_layers_base::Unary::Scale(0.5)),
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
