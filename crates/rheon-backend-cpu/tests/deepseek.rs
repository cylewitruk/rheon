//! The shared pieces that DeepSeek-V4.1 is built from, against its public code (`fixtures/generate_deepseek.py`) and their own
//! definitions: rotation of a head's last channels by adjacent pairs, `YaRN` and turning back; reading several sources by picks with
//! a sink; a gated reduction of blocks of rows; keeping the best of scores, blocks' maxima and their places; scores of keys by
//! weighted heads.

mod common;

use std::{assert_matches, path::Path};

use common::{bf16_steps, buffer, empty, read, run};
use half::bf16;
use rheon_backend_cpu::{Backend, Buffer};
use rheon_core::{CacheRows, DType, DeviceBuffer as _, Profile, TensorDesc, TensorSource as _};
use rheon_layers::{
    attn::{
        AttendParams, AttendPicked as _, BlockOrder, Channels, Combining, DotOrder, Frequencies,
        HeadSum, IndexScores as _, KeyedRows, MaskBlocks as _, Pairs, PickBest as _, PickParams,
        PickedSource, PoolGated as _, PoolParams, Rotate as _, RotateParams, Scaling, ScoreParams,
        ScoredRows, Span, SumFrom, UNPICKED, Unrotate as _, Weighting,
    },
    base::RowBlockMax as _,
};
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

/// The first `rows` rows of `buffer`.
const fn whole(buffer: &Buffer, rows: usize) -> CacheRows<'_, Backend> {
    CacheRows {
        buffer,
        start: 0,
        rows,
    }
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
        from: SumFrom::Positive,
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
        from: SumFrom::Positive,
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

/// A channel whose values are all `-0` pools to `+0` from `+0`, as torch adds, and to `-0` from `-0`; other channels alike.
#[test]
fn a_channel_of_negative_zeros_keeps_the_zero_its_sum_starts_from() {
    let values: Vec<f32> = (0..8_u8)
        .map(|i| if i % 4 == 0 { -0.0 } else { f32::from(i) })
        .collect();
    let gates: Vec<f32> = (0..8_u8).map(|i| 0.25 * f32::from(i)).collect();
    let pooled = |from| {
        let params = PoolParams {
            dtype: DType::BF16,
            inputs: DType::F32,
            width: 4,
            block: 2,
            from,
        };
        let (v, g) = (buffer(DType::F32, &values), buffer(DType::F32, &gates));
        let mut out = empty(&TensorDesc::new(DType::BF16, [1, 4]));
        run(|b, batch| b.pool_gated(batch, &params, &v, &g, None, &mut out));
        out.to_bytes()
    };
    let (positive, negative) = (pooled(SumFrom::Positive), pooled(SumFrom::Negative));
    assert_eq!(positive[..2], bf16::from_f32(0.0).to_le_bytes());
    assert_eq!(negative[..2], bf16::from_f32(-0.0).to_le_bytes());
    assert_eq!(positive[2..], negative[2..]);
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
            PickedSource::ascending(&w, (&window_picks, window_width)),
            PickedSource::ascending(&e, (&entry_picks, entry_width)),
        ];
        let chosen: Vec<PickedSource<'_, _>> = sources
            .iter()
            .map(|&i| PickedSource::ascending(all[i].sequences, all[i].picks))
            .collect();
        let combining = Combining {
            steps: Vec::new(),
            sink: sink.then_some(&sinks),
            weighting: Weighting::Wide,
        };
        let q = buffer(DType::BF16, &queries);
        let mut out = empty(&TensorDesc::new(DType::BF16, [4, heads * d]));
        let q = whole(&q, 4);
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
        order: BlockOrder::ByPlace,
    };
    run(|b, batch| b.pick_best(batch, &params, &scores, &counts, None, &mut out));
    let mask = PickParams {
        places: width,
        keep,
        order: BlockOrder::ByPlace,
    };
    let mut masked = empty(&TensorDesc::new(DType::U8, [rows, width]));
    run(|b, batch| b.mask_blocks(batch, &mask, block, &out, &mut masked));
    let masked = masked.to_bytes();
    for r in 0..rows {
        assert_eq!(
            masked[r * width..][..width],
            want[r * width..][..width],
            "row {r} of {} entries",
            lens[r]
        );
    }
}

#[test]
fn a_mask_of_blocks_marks_each_picked_blocks_places_before_the_last() {
    const U: u32 = UNPICKED;
    let picks = u32s([[2, 0, U], [U, U, U], [1, U, 3]].concat());
    let params = PickParams {
        places: 7,
        keep: 3,
        order: BlockOrder::ByPlace,
    };
    let mut out = empty(&TensorDesc::new(DType::U8, [3, 7]));
    run(|b, batch| b.mask_blocks(batch, &params, 2, &picks, &mut out));
    let want = [[1, 1, 0, 0, 1, 1, 0], [0; 7], [0, 0, 1, 1, 0, 0, 1]].concat();
    assert_eq!(out.to_bytes(), want);
    // Rows of no places.
    let params = PickParams {
        places: 0,
        keep: 3,
        order: BlockOrder::ByPlace,
    };
    let mut none = empty(&TensorDesc::new(DType::U8, [3, 0]));
    run(|b, batch| b.mask_blocks(batch, &params, 2, &picks, &mut none));
    assert_eq!(none.byte_len(), 0);
}

/// Each row's scores of keys by [`IndexScores`], `places` of them, of rows of two sequences, each with its own keys.
fn index_scores(
    profile: Profile,
    places: usize,
    (queries, weights): (&[f32], &[f32]),
    keys: [&[f32]; 2],
    rows: [usize; 2],
) -> Vec<f32> {
    let params = ScoreParams {
        dtype: DType::BF16,
        heads: 2,
        dim: 2,
        scale: 0.75,
        inner: None,
        head_sum: HeadSum::default(),
        dots: DotOrder::default(),
        profile,
        places,
    };
    let (q, w) = (buffer(DType::BF16, queries), buffer(DType::BF16, weights));
    let all = rows.iter().sum();
    let [q, w] = [&q, &w].map(|buffer| CacheRows {
        buffer,
        start: 0,
        rows: all,
    });
    let keys = keys.map(|k| buffer(DType::BF16, k));
    let sequences: Vec<_> = (keys.iter().zip(rows))
        .map(|(k, rows)| ScoredRows {
            rows,
            keys: vec![CacheRows {
                buffer: k,
                start: 0,
                rows: k.byte_len() / 4,
            }],
        })
        .collect();
    let counts = rows.map(|rows| vec![usize::MAX; rows]).concat();
    let mut out = empty(&TensorDesc::new(DType::F32, [all, places]));
    run(|b, batch| b.index_scores(batch, &params, &q, &w, &sequences, &counts, &mut out));
    read(DType::F32, &out)
}

#[test]
fn index_scores_weigh_each_heads_rectified_product_rounding_as_their_profile_says() {
    let t = |v: f32| bf16::from_f32(v).to_f32();
    // Two rows of the first sequence, one of the second; two heads of two.
    let queries: Vec<f32> = [
        [1.0, 0.5, -1.0, 2.0],
        [0.3, 0.7, 1.1, -0.2],
        [2.0, 1.0, 1.0, 1.0],
    ]
    .concat()
    .into_iter()
    .map(t)
    .collect();
    let weights: Vec<f32> = [[1.0, 0.5], [1.3, -0.9], [0.1, 0.2]]
        .concat()
        .into_iter()
        .map(t)
        .collect();
    let first = [[1.0, 1.0], [0.25, -3.0], [f32::NAN, 0.0]].concat();
    let second = [3.0, 0.5];
    let scored =
        |profile| index_scores(profile, 3, (&queries, &weights), [&first, &second], [2, 1]);
    let (replay, native) = (scored(Profile::Replay), scored(Profile::Native));
    let score = |round: &dyn Fn(f32) -> f32, row: usize, key: &[f32]| {
        let (q, w) = (&queries[row * 4..][..4], &weights[row * 2..][..2]);
        let terms = (0..2).map(|h| {
            let dot = round(q[2 * h] * key[0] + q[2 * h + 1] * key[1]);
            round(round(w[h] * 0.75) * dot.max(0.0))
        });
        round(terms.fold(0.0, |sum, term| sum + term))
    };
    for (round, got) in [(&t as &dyn Fn(f32) -> f32, &replay), (&|v| v, &native)] {
        for row in 0..2 {
            for key in 0..2 {
                assert_eq!(
                    got[row * 3 + key].to_bits(),
                    score(round, row, &first[key * 2..][..2]).to_bits(),
                    "{row} {key}"
                );
            }
            // `max` keeps NaN.
            assert!(got[row * 3 + 2].is_nan());
        }
        assert_eq!(got[6].to_bits(), score(round, 2, &second).to_bits());
        // Places past the sequence's keys.
        assert_eq!(got[7..], [f32::NEG_INFINITY; 2]);
    }
    assert_ne!(replay, native);
}

/// The sum of `lanes`, a power of two of them, as a balanced tree.
fn tree(lanes: &[f32]) -> f32 {
    if let [one] = lanes {
        return *one;
    }
    let (first, second) = lanes.split_at(lanes.len() / 2);
    tree(first) + tree(second)
}

/// A score as [`IndexScores`] defines it, written out: each product from `-0` in order, scaled inside if `inner`, and the heads' terms
/// added in order or, if `interleaved`, in lanes of every 8th or 32nd head, then over the lanes one after another or as a balanced
/// tree.
fn defined(
    round: &dyn Fn(f32) -> f32,
    (queries, weights): (&[f32], &[f32]),
    key: &[f32],
    (scale, inner): (f32, Option<f32>),
    interleaved: bool,
) -> f32 {
    let dim = key.len();
    let terms: Vec<f32> = (weights.iter().enumerate())
        .map(|(h, w)| {
            let q = &queries[h * dim..][..dim];
            let product = round(q.iter().zip(key).fold(-0.0, |sum, (a, b)| sum + a * b));
            let product = inner.map_or(product, |s| round(product * s));
            round(round(w * scale) * if product > 0.0 { product } else { 0.0 })
        })
        .collect();
    if !interleaved {
        return round(terms.iter().fold(0.0, |sum, term| sum + term));
    }
    let width = if terms.len() < 32 {
        terms.len().min(8)
    } else {
        32
    };
    let mut lanes = vec![0.0_f32; width];
    for (h, term) in terms.iter().enumerate() {
        lanes[h % width] = round(term + lanes[h % width]);
    }
    if width < 32 {
        return lanes[1..]
            .iter()
            .fold(lanes[0], |sum, lane| round(lane + sum));
    }
    round(tree(&lanes))
}

/// Heads about 8 and 32, in lanes or in order, with a scale inside and without; queries and weights from their buffers' second row; rows
/// of all keys, of fewer, and of none: each score as defined, -∞ past a row's keys.
#[test]
fn index_scores_add_heads_and_scale_inside_as_their_settings_say() {
    let t = |v: f32| bf16::from_f32(v).to_f32();
    let made = |count: usize, step: usize| -> Vec<f32> {
        let values = (0..count).map(|i| f32::from(u8::try_from((i * step + i / 7) % 23).unwrap()));
        values.map(|v| t((v - 9.0) / 8.0)).collect()
    };
    let (dim, keys, places) = (4, 5, 6);
    let counts = [usize::MAX, 2, 0];
    let mut differs = false;
    for heads in [8, 9, 31, 32, 33] {
        let (queries, weights, key_values) = (
            made(4 * heads * dim, 7),
            made(4 * heads, 5),
            made(keys * dim, 3),
        );
        let [q, w, k] = [&queries, &weights, &key_values].map(|v| buffer(DType::BF16, v));
        let [q, w] = [&q, &w].map(|buffer| CacheRows {
            buffer,
            start: 1,
            rows: 3,
        });
        let sequences = [ScoredRows {
            rows: 3,
            keys: vec![CacheRows {
                buffer: &k,
                start: 0,
                rows: keys,
            }],
        }];
        for (profile, round) in [
            (Profile::Replay, &t as &dyn Fn(f32) -> f32),
            (Profile::Native, &|v| v),
        ] {
            let mut sums = Vec::new();
            for (head_sum, inner) in [
                (HeadSum::InOrder, None),
                (HeadSum::Interleaved, None),
                (HeadSum::Interleaved, Some(0.375)),
            ] {
                let params = ScoreParams {
                    dtype: DType::BF16,
                    heads,
                    dim,
                    scale: 0.75,
                    inner,
                    head_sum,
                    dots: DotOrder::Sequential,
                    profile,
                    places,
                };
                let mut out = empty(&TensorDesc::new(DType::F32, [3, places]));
                run(|b, batch| {
                    b.index_scores(batch, &params, &q, &w, &sequences, &counts, &mut out)
                });
                let got = read(DType::F32, &out);
                for (row, &count) in counts.iter().enumerate() {
                    let at = row + 1;
                    let inputs = (
                        &queries[at * heads * dim..][..heads * dim],
                        &weights[at * heads..][..heads],
                    );
                    let scored = count.min(keys);
                    for key in 0..scored {
                        let want = defined(
                            round,
                            inputs,
                            &key_values[key * dim..][..dim],
                            (0.75, inner),
                            head_sum == HeadSum::Interleaved,
                        );
                        let name = format!(
                            "{heads} heads, {profile:?}, {head_sum:?}, {inner:?}, row {row}, key {key}"
                        );
                        assert_eq!(got[row * places + key].to_bits(), want.to_bits(), "{name}");
                    }
                    assert!(
                        got[row * places + scored..(row + 1) * places]
                            .iter()
                            .all(|&v| v == f32::NEG_INFINITY)
                    );
                }
                sums.push(got);
            }
            differs |= sums[0] != sums[1];
        }
    }
    // The cases tell the two sums apart.
    assert!(differs);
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
    let params = PickParams {
        places,
        keep,
        order: BlockOrder::ByPlace,
    };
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
fn a_block_maximum_takes_plus_zero_over_minus_zero_in_either_order() {
    let x = [-0.0, 0.0, 0.0, -0.0, -0.0, -0.0];
    let mut out = empty(&TensorDesc::new(DType::F32, [3]));
    let input = buffer(DType::F32, &x);
    run(|b, batch| b.row_block_max(batch, 6, 2, &input, &mut out));
    let got: Vec<u32> = read(DType::F32, &out).iter().map(|v| v.to_bits()).collect();
    assert_eq!(got, [0, 0, (-0.0_f32).to_bits()]);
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
            PickedSource::ascending(&w, (&wp, 3)),
            PickedSource::ascending(&e, (&ep, 2)),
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
            weighting: Weighting::Wide,
        };
        let mut out = empty(&TensorDesc::new(DType::F32, [rows, heads * d]));
        let q = whole(&q, rows);
        run(|b, batch| b.attend_picked(batch, &params, &combining, &q, &sources, &mut out));
        read(DType::F32, &out)
    };
    let both = read(&[0, 1]);
    assert_eq!(both, [read(&[0]), read(&[1])].concat());
}

/// A read by picks of one row at place 200 of two heads on one key-value head, `D` wide, in `bf16`: a window of 80 rows from place
/// 121 and entries of 40 from 0, each row's picks `window` and `entries` of widths `widths`, its weights as `weighting` says.
mod blocks {
    use super::*;

    pub const D: usize = 8;
    pub const PLACE: usize = 200;

    pub fn params() -> AttendParams {
        AttendParams {
            dtype: DType::BF16,
            heads: 2,
            key_heads: 1,
            key: D,
            value: D,
            scale: 0.5,
        }
    }

    pub fn caches() -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let t = DType::BF16;
        (
            common::values(t, 80 * D, 4),
            common::values(t, 40 * D, 5),
            common::values(t, 2 * D, 6),
        )
    }

    /// `picks` as a row `width` wide, then unpicked.
    fn row(picks: &[u32], width: usize) -> Buffer {
        u32s(
            picks
                .iter()
                .copied()
                .chain(std::iter::repeat(UNPICKED))
                .take(width),
        )
    }

    pub fn attended(
        (window, entries): (&[u32], &[u32]),
        widths: (usize, usize),
        (weighting, sink): (Weighting, Option<[f32; 2]>),
        keys: (&[f32], &[f32], &[f32]),
    ) -> Vec<f32> {
        let t = DType::BF16;
        let (w, e, q) = (buffer(t, keys.0), buffer(t, keys.1), buffer(t, keys.2));
        let rows = |buffer, first, held| {
            let cache = || {
                vec![CacheRows {
                    buffer,
                    start: 0,
                    rows: held,
                }]
            };
            vec![KeyedRows {
                start: PLACE,
                rows: 1,
                first,
                keys: cache(),
                values: cache(),
            }]
        };
        let (ws, es) = (rows(&w, PLACE + 1 - 80, 80), rows(&e, 0, 40));
        let (wp, ep) = (row(window, widths.0), row(entries, widths.1));
        let sources = [
            PickedSource::ascending(&ws, (&wp, widths.0)),
            PickedSource::ascending(&es, (&ep, widths.1)),
        ];
        let sinks = sink.map(|s| buffer(DType::F32, &s));
        let combining = Combining {
            steps: Vec::new(),
            sink: sinks.as_ref(),
            weighting,
        };
        let mut out = empty(&TensorDesc::new(t, [1, 2 * D]));
        let q = whole(&q, 1);
        run(|b, batch| b.attend_picked(batch, &params(), &combining, &q, &sources, &mut out));
        super::read(t, &out)
    }

    /// The same by the definition of [`Weighting::Blocks`] of 64 slots, `bf16` weights.
    pub fn defined(
        (window, entries): (&[u32], &[u32]),
        widths: (usize, usize),
        sink: Option<[f32; 2]>,
        (wk, ek, q): (&[f32], &[f32], &[f32]),
    ) -> Vec<f32> {
        let bf16 = |v: f32| half::bf16::from_f32(v).to_f32();
        // Each pick's key, and its slot.
        let first = PLACE + 1 - 80;
        let picks: Vec<(&[f32], usize)> = (window.iter().enumerate())
            .map(|(rank, &p)| (&wk[(p as usize - first) * D..][..D], rank))
            .chain(
                entries
                    .iter()
                    .enumerate()
                    .map(|(rank, &p)| (&ek[p as usize * D..][..D], widths.0 + rank)),
            )
            .collect();
        if picks.is_empty() {
            return vec![0.0; 2 * D];
        }
        let mut out = Vec::new();
        for head in 0..2 {
            let query = &q[head * D..][..D];
            let (mut largest, mut denominator, mut sums) = (-1e30_f32, 0.0_f32, [0.0_f32; D]);
            for block in picks.chunk_by(|a, b| a.1 / 64 == b.1 / 64) {
                let scores: Vec<f32> = block
                    .iter()
                    .map(|(k, _)| 0.5 * k.iter().zip(query).map(|(a, b)| a * b).sum::<f32>())
                    .collect();
                let top = scores.iter().copied().fold(largest, |a, b| {
                    if a.is_nan() || b.is_nan() {
                        f32::NAN
                    } else {
                        a.max(b)
                    }
                });
                let rescale = (largest - top).exp();
                let e: Vec<f32> = scores.iter().map(|s| (s - top).exp()).collect();
                denominator = rescale * denominator + e.iter().sum::<f32>();
                let mut products = [0.0_f32; D];
                for ((k, _), e) in block.iter().zip(&e) {
                    for (p, v) in products.iter_mut().zip(*k) {
                        *p += bf16(*e) * v;
                    }
                }
                for (sum, p) in sums.iter_mut().zip(products) {
                    *sum = rescale * *sum + p;
                }
                largest = top;
            }
            if let Some(sink) = sink {
                denominator += (sink[head] - largest).exp();
            }
            out.extend(sums.iter().map(|sum| bf16(sum / denominator)));
        }
        out
    }
}

#[test]
fn weights_in_blocks_of_picks_are_their_definition() {
    let (wk, ek, q) = blocks::caches();
    let keys = (&wk[..], &ek[..], &q[..]);
    let all: Vec<u32> = (121..=200).collect();
    let entries: Vec<u32> = (0..40).collect();
    let blocked = Weighting::Blocks {
        slots: 64,
        rounded: DType::BF16,
    };
    let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    let sink = Some([0.25, -0.5]);
    // 63, 64 and 65 slots in all; a block crossing from the window to the entries.
    for (window, k) in [(40, 23), (40, 24), (40, 25), (60, 30)] {
        let picks = (&all[80 - window..], &entries[..k]);
        let got = blocks::attended(picks, (window, k), (blocked, sink), keys);
        assert_eq!(
            bits(&got),
            bits(&blocks::defined(picks, (window, k), sink, keys)),
            "{window} and {k}"
        );
    }
    // A larger score in a later block: a key that its queries favour, past slot 64.
    let mut favoured = ek.clone();
    favoured[30 * blocks::D..31 * blocks::D]
        .iter_mut()
        .zip(&q)
        .for_each(|(k, q)| *k = q * 4.0);
    let keys_later = (&wk[..], &favoured[..], &q[..]);
    let picks = (&all[20..], &entries[..]);
    let got = blocks::attended(picks, (60, 40), (blocked, sink), keys_later);
    assert_eq!(
        bits(&got),
        bits(&blocks::defined(picks, (60, 40), sink, keys_later))
    );
    // Padding that moves picks across slot 64: the window 60 slots wide or 70, holding the same 50 picks, each its own definition.
    for width in [60, 70] {
        let picks = (&all[30..], &entries[..20]);
        let got = blocks::attended(picks, (width, 20), (blocked, sink), keys);
        assert_eq!(
            bits(&got),
            bits(&blocks::defined(picks, (width, 20), sink, keys)),
            "{width}"
        );
    }
    // Weights in blocks differ from wide ones.
    let picks = (&all[20..], &entries[..]);
    let wide = blocks::attended(picks, (60, 40), (Weighting::Wide, sink), keys);
    assert_ne!(
        bits(&wide),
        bits(&blocks::attended(picks, (60, 40), (blocked, sink), keys))
    );
}

#[test]
fn a_row_with_no_pick_reads_zeros_and_a_nan_sink_only_its_heads_channels() {
    let (wk, ek, q) = blocks::caches();
    let keys = (&wk[..], &ek[..], &q[..]);
    let blocked = Weighting::Blocks {
        slots: 64,
        rounded: DType::BF16,
    };
    let none = blocks::attended((&[], &[]), (4, 3), (blocked, Some([1.0, 2.0])), keys);
    assert_eq!(none, [0.0; 2 * blocks::D]);
    let picks = (&[150, 151, 200][..], &[3, 7][..]);
    let got = blocks::attended(picks, (4, 3), (blocked, Some([f32::NAN, 0.5])), keys);
    assert!(got[..blocks::D].iter().all(|v| v.is_nan()));
    let want = blocks::defined(picks, (4, 3), Some([0.0, 0.5]), keys);
    assert_eq!(got[blocks::D..], want[blocks::D..]);
}

#[test]
fn weights_in_blocks_are_refused_by_other_reads_and_of_no_slots_or_types_not_floats() {
    let (wk, _, q) = blocks::caches();
    let (w, queries) = (buffer(DType::BF16, &wk), buffer(DType::BF16, &q));
    for weighting in [
        Weighting::Blocks {
            slots: 0,
            rounded: DType::BF16,
        },
        Weighting::Blocks {
            slots: 64,
            rounded: DType::U32,
        },
    ] {
        let combining: Combining<'_, Backend> = Combining {
            steps: Vec::new(),
            sink: None,
            weighting,
        };
        let cache = || {
            vec![CacheRows {
                buffer: &w,
                start: 0,
                rows: 80,
            }]
        };
        let rows = [KeyedRows {
            start: blocks::PLACE,
            rows: 1,
            first: blocks::PLACE + 1 - 80,
            keys: cache(),
            values: cache(),
        }];
        let picks = u32s([200]);
        let sources = [PickedSource::ascending(&rows, (&picks, 1))];
        let out = empty(&TensorDesc::new(DType::BF16, [1, 2 * blocks::D]));
        let checked = rheon_layers::attn::check_attend_picked(
            &blocks::params(),
            &combining,
            &whole(&queries, 1),
            &sources,
            &out,
        );
        assert!(checked.is_err(), "{weighting:?}");
    }
}

#[test]
fn a_decoded_row_whose_window_isnt_full_reads_its_entries_from_after_the_windows_slots() {
    // The window 128 slots wide holding 11 picks, then empty slots, so the entries start at slot 128, two blocks on. (The reference
    // lists a decoded row's empty window slots first; rheon's slots list picks first, as every picked read does.)
    let (wk, ek, q) = blocks::caches();
    let keys = (&wk[..], &ek[..], &q[..]);
    let blocked = Weighting::Blocks {
        slots: 64,
        rounded: DType::BF16,
    };
    let window: Vec<u32> = (190..=200).collect();
    let entries: Vec<u32> = (0..10).collect();
    let picks = (&window[..], &entries[..]);
    let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    let got = blocks::attended(picks, (128, 40), (blocked, Some([0.0, 1.0])), keys);
    assert_eq!(
        bits(&got),
        bits(&blocks::defined(picks, (128, 40), Some([0.0, 1.0]), keys))
    );
}

#[test]
fn a_dense_read_and_its_backward_refuse_weights_other_than_wide() {
    use rheon_core::{Backend as _, Queue as _};
    use rheon_layers::attn::{Attend, AttendBack, AttendGradients, sources::All};
    let b = Backend::new();
    let weighings = [
        Weighting::Blocks {
            slots: 64,
            rounded: DType::BF16,
        },
        Weighting::Once {
            profile: Profile::Native,
        },
        Weighting::Staged,
    ];
    let (wk, _, q) = blocks::caches();
    let (keys, queries) = (buffer(DType::BF16, &wk), buffer(DType::BF16, &q));
    let cache = || {
        vec![CacheRows {
            buffer: &keys,
            start: 0,
            rows: 80,
        }]
    };
    let rows = [KeyedRows {
        start: 79,
        rows: 1,
        first: 0,
        keys: cache(),
        values: cache(),
    }];
    let params = blocks::params();
    let (mut out, mut norms) = (
        empty(&TensorDesc::new(DType::BF16, [1, 2 * blocks::D])),
        empty(&AttendBack::<All>::norms(&b, &params, 1)),
    );
    let queue = b.new_queue().unwrap();
    let mut batch = queue.batch();
    let refused = |r: rheon_core::Result<()>| {
        assert_matches!(r, Err(rheon_core::Error::Unsupported(_)));
    };
    let dy = empty(&TensorDesc::new(DType::F32, [1, 2 * blocks::D]));
    for weighting in weighings {
        let combining: Combining<'_, Backend> = Combining {
            steps: Vec::new(),
            sink: None,
            weighting,
        };
        refused(Attend::<All>::attend(
            &b,
            &mut batch,
            &params,
            &(),
            &combining,
            &queries,
            &rows,
            &mut out,
        ));
        refused(AttendBack::<All>::attend_normalized(
            &b,
            &mut batch,
            &params,
            &(),
            &combining,
            &queries,
            &rows,
            &mut out,
            &mut norms,
        ));
        let gradients = AttendGradients {
            queries: None,
            sequences: Vec::new(),
        };
        refused(AttendBack::<All>::attend_back(
            &b,
            &mut batch,
            &params,
            &(),
            &combining,
            [&queries, &norms],
            &rows,
            &dy,
            gradients,
        ));
    }
}
