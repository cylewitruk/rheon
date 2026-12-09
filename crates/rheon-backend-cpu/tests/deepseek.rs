//! The shared pieces that DeepSeek-V4.1 is built from, against its public code (`fixtures/generate_deepseek.py`) and their own
//! definitions: rotation of a head's last channels by adjacent pairs, `YaRN` and turning back; reading several sources by picks with
//! a sink; a gated reduction of blocks of rows; keeping the best of scores, and blocks' maxima.

mod common;

use std::path::Path;

use common::{bf16_steps, buffer, empty, read, run};
use half::bf16;
use rheon_backend_cpu::{Backend, Buffer};
use rheon_core::{CacheRows, DType, TensorDesc, TensorSource as _};
use rheon_layers_attn::{
    AttendParams, AttendPicked as _, Channels, Combining, Frequencies, KeyedRows, Pairs,
    PickBest as _, PickParams, PickedSource, PoolGated as _, PoolParams, Rotate as _, RotateParams,
    Scaling, Span, UNPICKED, Unrotate as _,
};
use rheon_layers_base::RowBlockMax as _;
use rheon_weights_safetensors::Safetensors;

fn fixture() -> Safetensors<Vec<u8>> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    Safetensors::read(&dir.join("tests/fixtures/deepseek_pieces.safetensors")).unwrap()
}

fn floats(file: &Safetensors<Vec<u8>>, name: &str) -> Vec<f32> {
    file.require(name).unwrap().to_f32s().unwrap()
}

fn ints(file: &Safetensors<Vec<u8>>, name: &str) -> Vec<i32> {
    let bytes = file.require(name).unwrap().bytes();
    bytes
        .as_chunks()
        .0
        .iter()
        .map(|&b| i32::from_le_bytes(b))
        .collect()
}

fn u32s(values: impl IntoIterator<Item = u32>) -> Buffer {
    Buffer::from_bytes(values.into_iter().flat_map(u32::to_le_bytes).collect())
}

const YARN: Scaling = Scaling::Yarn {
    factor: 16.0,
    original: 65536,
    beta_fast: 32.0,
    beta_slow: 1.0,
};

#[test]
fn yarn_frequencies_are_the_references() {
    let file = fixture();
    for (name, theta, scaling) in [("yarn", 1.6e5, YARN), ("plain", 1e4, Scaling::None)] {
        let got = Frequencies {
            dim: 64,
            theta,
            scaling,
        }
        .table();
        let want = floats(&file, &format!("rope.{name}.freqs"));
        // The reference raises theta in `f32`, rheon closer: they may part by a last bit.
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!(
                g.to_bits().abs_diff(w.to_bits()) <= 1,
                "{name} pair {i}: {g}, not {w}"
            );
        }
    }
    // Without YaRN, the pairs past the band's start, pair 15, are wrong: 16 of 32.
    let plain = Frequencies {
        dim: 64,
        theta: 1.6e5,
        scaling: Scaling::None,
    }
    .table();
    let want = floats(&file, "rope.yarn.freqs");
    let wrong = (plain.iter().zip(&want)).filter(|(g, w)| g.to_bits().abs_diff(w.to_bits()) > 1);
    assert_eq!(wrong.count(), 16);
    // With no positions it was made with, `YaRN` scales nothing, as the reference.
    let unmade = Frequencies {
        dim: 64,
        theta: 1.6e5,
        scaling: Scaling::Yarn {
            factor: 16.0,
            original: 0,
            beta_fast: 32.0,
            beta_slow: 1.0,
        },
    };
    assert_eq!(unmade.table(), plain);
}

/// Each row of `case`'s `x`, 2 heads of 128, turned at its place by the reference's `YaRN` frequencies, forward or back, with
/// `params`.
fn turned(file: &Safetensors<Vec<u8>>, case: &str, params: &RotateParams, back: bool) -> Vec<f32> {
    let x = floats(file, &format!("{case}.rope.x"));
    let frequencies = buffer(DType::F32, &floats(file, "rope.yarn.freqs"));
    let spans: Vec<Span> = (ints(file, &format!("{case}.rope.places")).iter())
        .map(|&p| Span {
            start: usize::try_from(p).unwrap(),
            rows: 1,
        })
        .collect();
    let input = buffer(DType::BF16, &x);
    let mut out = empty(&TensorDesc::new(DType::BF16, [x.len()]));
    run(|b, batch| {
        if back {
            b.unrotate(batch, params, &frequencies, &spans, &input, &mut out)
        } else {
            b.rotate(batch, params, &frequencies, &spans, &input, &mut out)
        }
    });
    read(DType::BF16, &out)
}

#[test]
fn the_last_channels_turn_by_adjacent_pairs_and_back_as_the_references() {
    let file = fixture();
    let params = RotateParams {
        dtype: DType::BF16,
        heads: 2,
        dim: 128,
        rotated: 64,
        stride: 1,
        channels: Channels::Last,
        pairs: Pairs::Adjacent,
    };
    for (back, name) in [(false, "turned"), (true, "back")] {
        let steps = |case: &str, params: &RotateParams| -> Vec<f32> {
            let got = turned(&file, case, params, back);
            let want = floats(&file, &format!("{case}.rope.{name}"));
            got.iter()
                .zip(&want)
                .map(|(g, w)| bf16_steps(*g, *w))
                .collect()
        };
        // Measured on the accepted implementation, both draws are the reference's to the bit: the bound is none.
        for case in ["calibrate", "check"] {
            let off = steps(case, &params);
            assert!(off.iter().all(|&s| s == 0.0), "{name} {case}: {off:?}");
        }
        // Halves, or the first channels, are far from it.
        for wrong in [
            RotateParams {
                pairs: Pairs::Halves,
                ..params
            },
            RotateParams {
                channels: Channels::First,
                ..params
            },
        ] {
            let off = steps("check", &wrong);
            let misses = off.iter().filter(|&&s| s > 0.0).count();
            assert!(misses > off.len() / 4, "{wrong:?}: {misses}");
        }
    }
}

/// `case`'s pooled pairs of rows, its values and gates read as `inputs`, rounded to them first.
fn pooled(file: &Safetensors<Vec<u8>>, case: &str, inputs: DType) -> Vec<f32> {
    let params = PoolParams {
        dtype: DType::BF16,
        inputs,
        width: 16,
        block: 2,
    };
    let rounded =
        |name: &str| common::rounded(inputs, &floats(file, &format!("{case}.pool.{name}")));
    let (v, g) = (
        buffer(inputs, &rounded("values")),
        buffer(inputs, &rounded("gates")),
    );
    let mut out = empty(&TensorDesc::new(DType::BF16, [4, 16]));
    run(|b, batch| b.pool_gated(batch, &params, &v, &g, None, &mut out));
    read(DType::BF16, &out)
}

#[test]
fn pairs_of_rows_pool_as_the_compressor_does() {
    let file = fixture();
    let steps = |case: &str, inputs: DType| -> Vec<f32> {
        let want = floats(&file, &format!("{case}.pool.out"));
        let got = pooled(&file, case, inputs);
        got.iter()
            .zip(&want)
            .map(|(g, w)| bf16_steps(*g, *w))
            .collect()
    };
    // Measured on the accepted implementation, both draws are the reference's to the bit: the bound is none.
    for case in ["calibrate", "check"] {
        let off = steps(case, DType::F32);
        assert!(off.iter().all(|&s| s == 0.0), "{case}: {off:?}");
    }
    // Values and gates rounded to bf16 first, as a product's output would be, miss it.
    let misses = steps("check", DType::BF16)
        .iter()
        .filter(|&&s| s > 0.0)
        .count();
    assert!(misses > 0, "rounded inputs: {misses}");
    // An offset of a row's own adds to its gates alone.
    let (values, gates) = (
        floats(&file, "check.pool.values"),
        floats(&file, "check.pool.gates"),
    );
    let offset: Vec<f32> = (0..32).map(|i| if i < 16 { 3.0 } else { 0.0 }).collect();
    let shifted: Vec<f32> = (gates.iter().enumerate())
        .map(|(i, g)| if i % 32 < 16 { g + 3.0 } else { *g })
        .collect();
    let params = PoolParams {
        dtype: DType::BF16,
        inputs: DType::F32,
        width: 16,
        block: 2,
    };
    let run_with = |gates: &[f32], offset: Option<&[f32]>| {
        let (v, g) = (buffer(DType::F32, &values), buffer(DType::F32, gates));
        let offset = offset.map(|o| buffer(DType::F32, o));
        let mut out = empty(&TensorDesc::new(DType::BF16, [4, 16]));
        run(|b, batch| b.pool_gated(batch, &params, &v, &g, offset.as_ref(), &mut out));
        read(DType::BF16, &out)
    };
    assert_eq!(run_with(&gates, Some(&offset)), run_with(&shifted, None));
}

/// Picks of `name`, a row of each row, with -1 for none, as `u32` places then [`UNPICKED`].
fn picks(file: &Safetensors<Vec<u8>>, name: &str) -> (Buffer, usize, Vec<Vec<usize>>) {
    let raw = ints(file, name);
    let width = raw.len() / 4;
    let rows: Vec<Vec<usize>> = (raw.chunks_exact(width))
        .map(|row| {
            row.iter()
                .filter_map(|&p| usize::try_from(p).ok())
                .collect()
        })
        .collect();
    let words = raw.iter().map(|&p| u32::try_from(p).unwrap_or(UNPICKED));
    (u32s(words), width, rows)
}

/// One sequence's 4 rows from place 5, reading the first `held` rows of `cache` as keys and as values.
fn keyed(cache: &Buffer, held: usize) -> Vec<KeyedRows<'_, Backend>> {
    let rows = || {
        vec![CacheRows {
            buffer: cache,
            start: 0,
            rows: held,
        }]
    };
    vec![KeyedRows {
        start: 5,
        rows: 4,
        first: 0,
        keys: rows(),
        values: rows(),
    }]
}

/// What the reference's read may give: the exact read, give or take its weights rounded to bf16 for the product with values, and its
/// own rounding to bf16.
fn read_bound(weights: &[f64], values: &[&[f32]], channel: usize, want: f32) -> f64 {
    let mass: f64 = weights
        .iter()
        .zip(values)
        .map(|(w, v)| w * f64::from(v[channel].abs()))
        .sum();
    mass * 2_f64.powi(-8) + f64::from(bf16::from_f32(want.abs()).to_f32()) * 2_f64.powi(-8)
}

#[test]
fn a_window_and_compressed_entries_read_in_one_softmax_with_a_sink() {
    let file = fixture();
    let (heads, d) = (8, 64);
    let (window, entries) = (
        floats(&file, "attend.window"),
        floats(&file, "attend.entries"),
    );
    let (queries, sink, want) = (
        floats(&file, "attend.queries"),
        floats(&file, "attend.sink"),
        floats(&file, "attend.out"),
    );
    let (window_picks, window_width, window_rows) = picks(&file, "attend.window_picks");
    let (entry_picks, entry_width, entry_rows) = picks(&file, "attend.entry_picks");
    let (window_buffer, entry_buffer) =
        (buffer(DType::BF16, &window), buffer(DType::BF16, &entries));
    let params = AttendParams {
        dtype: DType::BF16,
        heads,
        key_heads: 1,
        key: d,
        value: d,
        #[expect(clippy::cast_precision_loss, reason = "a small width")]
        scale: (d as f32).powf(-0.5),
    };
    let sinks = buffer(DType::F32, &sink);
    let read_with = |sources: &[usize], sink: bool| {
        let (w, e) = (keyed(&window_buffer, 6), keyed(&entry_buffer, 5));
        let all = [
            PickedSource {
                sequences: &w,
                picks: (&window_picks, window_width),
            },
            PickedSource {
                sequences: &e,
                picks: (&entry_picks, entry_width),
            },
        ];
        let chosen: Vec<PickedSource<'_, _>> = sources
            .iter()
            .map(|&i| PickedSource {
                sequences: all[i].sequences,
                picks: all[i].picks,
            })
            .collect();
        let combining = Combining {
            steps: Vec::new(),
            sink: sink.then_some(&sinks),
        };
        let q = buffer(DType::BF16, &queries);
        let mut out = empty(&TensorDesc::new(DType::BF16, [4, heads * d]));
        run(|b, batch| b.attend_picked(batch, &params, &combining, &q, &chosen, &mut out));
        read(DType::BF16, &out)
    };
    let got = read_with(&[0, 1], true);
    // A row that reads nothing gives zeros.
    assert!(got[2 * heads * d..3 * heads * d].iter().all(|v| *v == 0.0));
    let (mut without_sink, mut window_alone) = (0, 0);
    let (no_sink, alone) = (read_with(&[0, 1], false), read_with(&[0], true));
    for row in 0..4 {
        let read: Vec<&[f32]> = (window_rows[row].iter().map(|&p| &window[p * d..][..d]))
            .chain(entry_rows[row].iter().map(|&p| &entries[p * d..][..d]))
            .collect();
        for head in 0..heads {
            let query = &queries[(row * heads + head) * d..][..d];
            let scores: Vec<f64> = (read.iter())
                .map(|k| {
                    let dot: f64 = k
                        .iter()
                        .zip(query)
                        .map(|(k, q)| f64::from(*k) * f64::from(*q))
                        .sum();
                    dot * f64::from(params.scale)
                })
                .collect();
            let top = scores.iter().copied().fold(f64::from(sink[head]), f64::max);
            let total: f64 = scores.iter().map(|s| (s - top).exp()).sum::<f64>()
                + (f64::from(sink[head]) - top).exp();
            let weights: Vec<f64> = scores.iter().map(|s| (s - top).exp() / total).collect();
            for c in 0..d {
                let at = (row * heads + head) * d + c;
                let bound = read_bound(&weights, &read, c, want[at]);
                let near = |v: f32| f64::from((v - want[at]).abs()) <= bound;
                assert!(
                    near(got[at]),
                    "row {row} head {head} channel {c}: {} not {} ± {bound}",
                    got[at],
                    want[at]
                );
                without_sink += usize::from(!near(no_sink[at]));
                window_alone += usize::from(!near(alone[at]));
            }
        }
    }
    let outputs = 3 * heads * d;
    assert!(without_sink * 2 > outputs, "{without_sink} of {outputs}");
    assert!(window_alone * 8 > outputs, "{window_alone} of {outputs}");
}

#[test]
fn candidate_blocks_are_the_references_by_block_maxima_and_the_best_of_them() {
    let file = fixture();
    let (logits, lens, want) = (
        floats(&file, "blocks.logits"),
        ints(&file, "blocks.lens"),
        file.require("blocks.keep").unwrap().bytes().to_vec(),
    );
    let (rows, width, block, keep): (usize, usize, usize, usize) = (7, 37, 8, 3);
    let blocks = width.div_ceil(block);
    let mut maxima = empty(&TensorDesc::new(DType::F32, [rows, blocks]));
    let x = buffer(DType::F32, &logits);
    run(|b, batch| b.row_block_max(batch, width, block, &x, &mut maxima));
    let mut scores = read(DType::F32, &maxima);
    // The block of a row's newest entry is pinned in, as only partly filled.
    let lens: Vec<usize> = lens.iter().map(|&l| usize::try_from(l).unwrap()).collect();
    for (r, &len) in lens.iter().enumerate() {
        if len > 0 {
            scores[r * blocks + (len - 1) / block] = f32::INFINITY;
        }
    }
    let counts = u32s(
        lens.iter()
            .map(|&len| u32::try_from(len.div_ceil(block)).unwrap()),
    );
    let mut out = empty(&TensorDesc::new(DType::U32, [rows, keep]));
    let scores = buffer(DType::F32, &scores);
    let params = PickParams {
        places: blocks,
        keep,
    };
    run(|b, batch| b.pick_best(batch, &params, &scores, &counts, None, &mut out));
    let kept = read_u32s(&out);
    for r in 0..rows {
        let mut mask = vec![0_u8; width];
        for &b in kept[r * keep..][..keep].iter().filter(|&&b| b != UNPICKED) {
            let b = b as usize;
            mask[b * block..((b + 1) * block).min(width)].fill(1);
        }
        assert_eq!(
            mask,
            want[r * width..][..width],
            "row {r} of {} entries",
            lens[r]
        );
    }
}

fn read_u32s(buffer: &Buffer) -> Vec<u32> {
    buffer
        .to_bytes()
        .as_chunks()
        .0
        .iter()
        .map(|&b| u32::from_le_bytes(b))
        .collect()
}

/// Each row's picks of `scores`, `[rows, places]`, by `counts` and `mask`.
fn best(
    places: usize,
    keep: usize,
    scores: &[f32],
    counts: &[u32],
    mask: Option<&[u8]>,
) -> Vec<u32> {
    let params = PickParams { places, keep };
    let (s, c) = (buffer(DType::F32, scores), u32s(counts.iter().copied()));
    let m = mask.map(|m| Buffer::from_bytes(m.to_vec()));
    let mut out = empty(&TensorDesc::new(DType::U32, [counts.len(), keep]));
    run(|b, batch| b.pick_best(batch, &params, &s, &c, m.as_ref(), &mut out));
    read_u32s(&out)
}

#[test]
fn the_best_are_picked_by_rank_among_the_eligible_ascending_then_unpicked() {
    const U: u32 = UNPICKED;
    let nan = f32::NAN;
    let scores = [
        [3.0, 1.0, 2.0, 5.0, 4.0],
        [1.0, nan, 1.0, f32::NEG_INFINITY, 0.5],
        [9.0, 9.0, 9.0, 9.0, 9.0],
        [1.0, 2.0, 3.0, 4.0, 5.0],
    ]
    .concat();
    // None eligible, fewer than `keep`, all, and the first three.
    let got = best(5, 3, &scores, &[0, 2, 5, 3], None);
    assert_eq!(got, [[U, U, U], [0, 1, U], [0, 1, 2], [0, 1, 2]].concat());
    // NaN is last; -∞ is picked when eligible; equal scores keep the earlier.
    let got = best(5, 3, &scores, &[5, 5, 5, 5], None);
    assert_eq!(got, [[0, 3, 4], [0, 2, 4], [0, 1, 2], [2, 3, 4]].concat());
    let got = best(5, 4, &scores, &[5, 5, 5, 5], None);
    assert_eq!(got[4..8], [0, 2, 3, 4]);
    // A mask leaves out what it doesn't allow.
    let mask = [
        [1, 1, 1, 0, 1],
        [1, 0, 1, 1, 1],
        [0, 0, 1, 1, 0],
        [1, 1, 1, 1, 1],
    ]
    .concat();
    let got = best(5, 3, &scores, &[5, 5, 5, 4], Some(&mask));
    assert_eq!(got, [[0, 2, 4], [0, 2, 4], [2, 3, U], [1, 2, 3]].concat());
    // A count past the places is all of them.
    assert_eq!(
        best(5, 3, &scores, &[6, 6, 9, 6], Some(&mask)),
        best(5, 3, &scores, &[5, 5, 5, 5], Some(&mask))
    );
}

#[test]
fn a_block_maximum_pads_with_minus_infinity_and_keeps_nan() {
    let x = [1.0, 7.0, -2.0, f32::NAN, 4.0, -1.0, f32::NEG_INFINITY];
    let mut out = empty(&TensorDesc::new(DType::F32, [3]));
    let input = buffer(DType::F32, &x);
    run(|b, batch| b.row_block_max(batch, 7, 3, &input, &mut out));
    let got = read(DType::F32, &out);
    assert_eq!(got[0], 7.0);
    assert!(got[1].is_nan());
    assert_eq!(got[2], f32::NEG_INFINITY);
}

#[test]
fn sequences_whose_sources_start_elsewhere_read_as_each_alone() {
    let (heads, d) = (2, 4);
    let params = AttendParams {
        dtype: DType::F32,
        heads,
        key_heads: 1,
        key: d,
        value: d,
        scale: 0.5,
    };
    let window = buffer(DType::F32, &common::values(DType::F32, 8 * d, 1));
    let entries = buffer(DType::F32, &common::values(DType::F32, 6 * d, 2));
    let queries = common::values(DType::F32, 5 * heads * d, 3);
    // Sequence 0: 2 rows from place 4, its window rows 0..5 of the buffer from place 0, its entries rows 0..2 from 0. Sequence 1: 3
    // rows from place 7, its window rows 5..8 from place 5, its entries rows 2..6 from place 1.
    let sequence =
        |start, rows, cache: &'static str, first, at, held| (start, rows, cache, first, at, held);
    let all = [
        [sequence(4, 2, "w", 0, 0, 5), sequence(4, 2, "e", 0, 0, 2)],
        [sequence(7, 3, "w", 5, 5, 3), sequence(7, 3, "e", 1, 2, 4)],
    ];
    let picks = [
        vec![[0, 2, 4], [1, 3, UNPICKED]],
        vec![[5, 7, UNPICKED], [6, UNPICKED, UNPICKED], [5, 6, 7]],
    ];
    let entry_picks = [
        vec![[0, 1], [UNPICKED, UNPICKED]],
        vec![[1, 4], [2, 3], [UNPICKED, UNPICKED]],
    ];
    let read = |which: &[usize]| {
        let keyed = |source: usize| -> Vec<KeyedRows<'_, Backend>> {
            (which.iter())
                .map(|&s| {
                    let (start, rows, cache, first, at, held) = all[s][source];
                    let buffer = if cache == "w" { &window } else { &entries };
                    let cache = || {
                        vec![CacheRows {
                            buffer,
                            start: at,
                            rows: held,
                        }]
                    };
                    KeyedRows {
                        start,
                        rows,
                        first,
                        keys: cache(),
                        values: cache(),
                    }
                })
                .collect()
        };
        let (w, e) = (keyed(0), keyed(1));
        let words = |picks: &dyn Fn(usize) -> Vec<u32>| u32s(which.iter().flat_map(|&s| picks(s)));
        let wp = words(&|s| picks[s].concat());
        let ep = words(&|s| entry_picks[s].concat());
        let sources = [
            PickedSource {
                sequences: &w,
                picks: (&wp, 3),
            },
            PickedSource {
                sequences: &e,
                picks: (&ep, 2),
            },
        ];
        let rows: usize = which.iter().map(|&s| all[s][0].1).sum();
        let first: usize = which.first().map_or(0, |&s| if s == 0 { 0 } else { 2 });
        let q = buffer(
            DType::F32,
            &queries[first * heads * d..][..rows * heads * d],
        );
        let combining = Combining {
            steps: Vec::new(),
            sink: None,
        };
        let mut out = empty(&TensorDesc::new(DType::F32, [rows, heads * d]));
        run(|b, batch| b.attend_picked(batch, &params, &combining, &q, &sources, &mut out));
        read(DType::F32, &out)
    };
    let both = read(&[0, 1]);
    assert_eq!(both, [read(&[0]), read(&[1])].concat());
}
