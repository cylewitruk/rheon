//! An index of weighted heads and its picks against the CPU's bytes: scores, the best of masked places, the places of picked blocks,
//! block maxima and masks of blocks.

use std::{ops::Range, slice};

use rheon_core::{CacheRows, DType, Profile, ReadBack, Result, TensorDesc, TensorView};
use rheon_layers::{
    attn::{
        BlockOrder, DotOrder, ExpandBlocks, HeadSum, IndexScores, MaskBlocks, PickBest, PickParams,
        PooledIndex, ScoreParams, ScoredRows, Span, UNPICKED,
    },
    base::{RowBlockMax, load},
};

use super::Pair;
use crate::{
    device::{output_over, shaped as upload},
    values::{floats as typed_floats, hashed as values, words},
};

/// Declares the tests of [`ops::index`]($crate::ops::index) on the [`Pair`]($crate::ops::Pair) an expression gives, each with the
/// attributes after it.
#[macro_export]
macro_rules! index_ops {
    ($pair:expr $(, #[$attr:meta])* $(,)?) => {
        $crate::tests_on! {
            [$(#[$attr])*] $pair, [$crate::ops::index]:
            scores_are_the_cpus,
            rows_of_fewer_places_than_keys_are_the_cpus,
            masked_picks_are_the_cpus,
            subnormal_masked_picks,
            the_best_of_a_million_places_are_the_cpus,
            the_best_of_each_rows_count_are_the_cpus,
            block_maxima_are_the_cpus,
            subnormal_block_maxima,
            masks_of_blocks_are_the_cpus,
            blocks_expand_to_the_cpus_places,
        }
    };
}

/// Declares the tests of [`ops::index`]($crate::ops::index) whose heads are added in lanes (`HeadSum::Interleaved`, as `Replay`
/// scores of a pooled index are) on the [`Pair`]($crate::ops::Pair) an expression gives, each with the attributes after it.
#[macro_export]
macro_rules! index_lanes_ops {
    ($pair:expr $(, #[$attr:meta])* $(,)?) => {
        $crate::tests_on! {
            [$(#[$attr])*] $pair, [$crate::ops::index]:
            heads_in_lanes_and_counted_rows_are_the_cpus,
            products_keep_each_rows_count,
        }
    };
}

/// The bytes of `out` after `record`, from a buffer of `0xA5` in every byte.
fn run<B: ReadBack>(
    backend: &B,
    out: &TensorDesc,
    record: impl FnOnce(&mut B::Batch, &mut B::Buffer) -> Result<()>,
) -> Vec<u8> {
    output_over(backend, out, 0xA5, record)
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    typed_floats(DType::F32, bytes)
}

/// Whether two scores are the same: their bytes, or both NaN.
fn alike(a: f32, b: f32) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
}

#[track_caller]
fn same_scores(name: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{name}");
    let wrong: Vec<_> = (got.iter().zip(want).enumerate())
        .filter(|(_, (g, w))| !alike(**g, **w))
        .collect();
    assert!(
        wrong.is_empty(),
        "{name}: {} of {} differ, first {:?}",
        wrong.len(),
        got.len(),
        wrong[0]
    );
}

/// A sequence: its rows, and its keys in segments of `cuts` keys, a buffer each; or, if `joined`, all in one buffer, one after another.
struct Sequence {
    rows: usize,
    cuts: Vec<usize>,
    joined: bool,
}

impl Sequence {
    fn new(rows: usize, cuts: &[usize], joined: bool) -> Self {
        Self {
            rows,
            cuts: cuts.to_vec(),
            joined,
        }
    }
}

/// Scores of `sequences`' rows by `backend`, with `queries` and `weights`, each from its buffer's second row, and each sequence's
/// `keys`, each row of its first `counts` keys.
fn scored<B: IndexScores + ReadBack>(
    backend: &B,
    params: &ScoreParams,
    (queries, weights): (&[f32], &[f32]),
    (sequences, keys): (&[Sequence], &[Vec<f32>]),
    counts: &[usize],
) -> Vec<f32> {
    let rows: usize = sequences.iter().map(|s| s.rows).sum();
    let (t, width, dim) = (params.dtype, params.heads * params.dim, params.dim);
    let before = |values: &[f32], width| [&vec![0.5; width][..], values].concat();
    let q = upload(backend, t, &[rows + 1, width], &before(queries, width));
    let w = upload(
        backend,
        t,
        &[rows + 1, params.heads],
        &before(weights, params.heads),
    );
    let [q, w] = [&q, &w].map(|buffer| CacheRows {
        buffer,
        start: 1,
        rows,
    });

    // A buffer a segment, or one a sequence; a segment of no keys still has a buffer, of one key it doesn't hold.
    let buffers: Vec<Vec<B::Buffer>> = (sequences.iter().zip(keys))
        .map(|(s, keys)| {
            let segments = if s.joined {
                vec![keys.len() / dim]
            } else {
                s.cuts.clone()
            };
            let mut at = 0;
            (segments.iter())
                .map(|&n| {
                    let part = &keys[at * dim..(at + n) * dim];
                    at += n;
                    let padded = [part, &vec![0.0; dim]].concat();
                    upload(backend, t, &[n.max(1), dim], &padded[..n.max(1) * dim])
                })
                .collect()
        })
        .collect();
    let scored: Vec<ScoredRows<'_, B>> = (sequences.iter().zip(&buffers))
        .map(|(s, buffers)| {
            let mut at = 0;
            let keys = (s.cuts.iter().enumerate())
                .map(|(i, &rows)| {
                    let (buffer, start) = if s.joined {
                        (&buffers[0], at)
                    } else {
                        (&buffers[i], 0)
                    };
                    at += rows;
                    CacheRows {
                        buffer,
                        start,
                        rows,
                    }
                })
                .collect();
            ScoredRows { rows: s.rows, keys }
        })
        .collect();

    let out = TensorDesc::new(DType::F32, [rows, params.places]);
    floats(&run(backend, &out, |batch, out| {
        backend.index_scores(batch, params, &q, &w, &scored, counts, out)
    }))
}

/// Scores of rows and keys with NaN, `-0` and `±∞` among them, in both profiles, alone and in a batch, keys in segments of their own
/// buffers, a sequence of no keys, a segment of none, partial tiles and unequal sequences, a scale, with and without one inside: the
/// CPU's bytes, NaN as NaN. Of rows of all their keys; and of rows of all, fewer and none, beside keys of a sequence in adjacent
/// segments of one buffer and a weight of NaN.
pub fn scores_are_the_cpus<D, C>(pair: &Pair<D, C>)
where
    D: IndexScores + ReadBack,
    C: IndexScores + ReadBack,
{
    for (dtype, heads, dim) in [
        (DType::BF16, 32, 128),
        (DType::BF16, 8, 24),
        (DType::F32, 4, 12),
    ] {
        for counted in [false, true] {
            let mut sequences = vec![
                Sequence::new(3, &[10, 27], false),
                Sequence::new(1, &[], false),
                Sequence::new(9, &[70], false),
                Sequence::new(2, &[33, 0, 5], false),
            ];
            if counted {
                sequences.push(Sequence::new(4, &[12, 8, 20], true));
            }
            let rows: usize = sequences.iter().map(|s| s.rows).sum();
            // All of their keys, or all of them, fewer and none.
            let counts: Vec<usize> = (0..rows)
                .map(|r| {
                    if counted {
                        [usize::MAX, 3 * r, 0][r % 3]
                    } else {
                        usize::MAX
                    }
                })
                .collect();
            let width = heads * dim;
            let mut queries = values(rows * width, 1);
            let mut weights = values(rows * heads, 2);
            let mut keys: Vec<Vec<f32>> = (sequences.iter().enumerate())
                .map(|(i, s)| values(s.cuts.iter().sum::<usize>() * dim, 3 + i as u64))
                .collect();
            queries[5] = f32::NAN;
            queries[width + 7] = f32::INFINITY;
            weights[3] = f32::NEG_INFINITY;
            if counted {
                weights[heads + 1] = f32::NAN;
            }
            keys[0][dim * 4 + 1] = f32::NEG_INFINITY;
            keys[2][dim * 9] = f32::NAN;

            for (profile, inner) in [Profile::Replay, Profile::Native]
                .into_iter()
                .flat_map(|profile| [(profile, None), (profile, Some(0.625))])
            {
                let params = ScoreParams {
                    dtype,
                    heads,
                    dim,
                    scale: 1.0 / f32::from(u16::try_from(width).unwrap()).sqrt(),
                    inner,
                    head_sum: HeadSum::InOrder,
                    dots: DotOrder::default(),
                    profile,
                    places: 80,
                };
                let name =
                    format!("{dtype:?} {heads}x{dim} {profile:?} {inner:?}, counted {counted}");
                let held = (&sequences[..], &keys[..]);
                same_alone_and_together(
                    pair,
                    (&params, &name),
                    (&queries, &weights),
                    held,
                    &counts,
                );
            }
        }
    }
}

/// Checks that `sequences`' scores are the CPU's in one call, and each sequence's alone; and not all zero or not finite.
#[track_caller]
fn same_alone_and_together<D, C>(
    pair: &Pair<D, C>,
    (params, name): (&ScoreParams, &str),
    (queries, weights): (&[f32], &[f32]),
    (sequences, keys): (&[Sequence], &[Vec<f32>]),
    counts: &[usize],
) where
    D: IndexScores + ReadBack,
    C: IndexScores + ReadBack,
{
    let (width, heads) = (params.heads * params.dim, params.heads);
    let inputs = (queries, weights);
    let want = scored(&pair.cpu, params, inputs, (sequences, keys), counts);
    assert!(want.iter().any(|v| v.is_finite() && *v != 0.0), "{name}");
    let got = scored(&pair.device, params, inputs, (sequences, keys), counts);
    same_scores(name, &got, &want);

    let mut at = 0;
    for (s, keys) in sequences.iter().zip(keys) {
        let alone = [Sequence::new(s.rows, &s.cuts, s.joined)];
        let part = (
            &queries[at * width..(at + s.rows) * width],
            &weights[at * heads..(at + s.rows) * heads],
        );
        let alone = (&alone[..], slice::from_ref(keys));
        let got = scored(&pair.device, params, part, alone, &counts[at..at + s.rows]);
        same_scores(
            &format!("{name} alone"),
            &got,
            &want[at * params.places..(at + s.rows) * params.places],
        );
        at += s.rows;
    }
}

/// Heads about 8 and 32, added in lanes or in order, with a scale inside, rows of all, fewer and no keys, products in order and in
/// blocks: the CPU's bytes, NaN as NaN.
pub fn heads_in_lanes_and_counted_rows_are_the_cpus<D, C>(pair: &Pair<D, C>)
where
    D: IndexScores + ReadBack,
    C: IndexScores + ReadBack,
{
    let (device, cpu) = (&pair.device, &pair.cpu);
    for (dtype, heads, dim) in [
        (DType::BF16, 8, 16),
        (DType::BF16, 9, 16),
        (DType::BF16, 31, 16),
        (DType::BF16, 32, 16),
        (DType::BF16, 33, 16),
        (DType::F32, 32, 12),
    ] {
        let sequences = [
            Sequence::new(4, &[30, 11], false),
            Sequence::new(3, &[70], false),
        ];
        let keys: Vec<Vec<f32>> = (sequences.iter().enumerate())
            .map(|(i, s)| values(s.cuts.iter().sum::<usize>() * dim, 3 + i as u64))
            .collect();
        let rows = 7;
        let inputs = (
            &values(rows * heads * dim, 1)[..],
            &values(rows * heads, 2)[..],
        );
        let counts = [usize::MAX, 35, 0, 7, 70, 64, 1];
        for (profile, dots, head_sum, inner) in [
            (
                Profile::Replay,
                DotOrder::Sequential,
                HeadSum::Interleaved,
                None,
            ),
            (
                Profile::Replay,
                DotOrder::Blocked,
                HeadSum::Interleaved,
                Some(0.375),
            ),
            (
                Profile::Native,
                DotOrder::Sequential,
                HeadSum::Interleaved,
                Some(0.375),
            ),
            (
                Profile::Native,
                DotOrder::Blocked,
                HeadSum::InOrder,
                Some(0.375),
            ),
        ] {
            let params = ScoreParams {
                dtype,
                heads,
                dim,
                scale: 0.125,
                inner,
                head_sum,
                dots,
                profile,
                places: 72,
            };
            let held = (&sequences[..], &keys[..]);
            let want = scored(cpu, &params, inputs, held, &counts);
            let got = scored(device, &params, inputs, held, &counts);
            same_scores(&format!("{params:?}"), &got, &want);
        }
    }
}

/// Rows of one call, of none, 5, 128 and 129 of 135 keys held in two segments, each keep the product of their own count of keys: each
/// row's scores are those it has alone with as many keys, -∞ past them. Rows of a sequence of no keys score -∞ everywhere.
pub fn products_keep_each_rows_count<D: IndexScores + ReadBack, C>(pair: &Pair<D, C>) {
    let device = &pair.device;
    // More keys than any row scores, so that the join stops inside the second segment.
    let (heads, dim, held) = (32, 128, 135);
    let index = PooledIndex {
        heads,
        dim,
        topk: 16,
        block: 16,
        tail: true,
    };
    let params = index.score_params(DType::BF16, Profile::Replay, held);
    let counts = [0, 5, 128, 129];
    let rows = counts.len();
    let inputs = (
        &values(rows * heads * dim, 1)[..],
        &values(rows * heads, 2)[..],
    );
    let keys = [values(held * dim, 3)];
    let all = [Sequence::new(rows, &[100, held - 100], false)];
    let got = scored(device, &params, inputs, (&all, &keys), &counts);

    for (row, &count) in counts.iter().enumerate() {
        let scored_row = &got[row * held..(row + 1) * held];
        assert!(
            scored_row[count..].iter().all(|&v| v == f32::NEG_INFINITY),
            "row {row}"
        );
        if count == 0 {
            continue;
        }
        let alone = [Sequence::new(1, &[count], false)];
        let keys = [keys[0][..count * dim].to_vec()];
        let row_inputs = (
            &inputs.0[row * heads * dim..][..heads * dim],
            &inputs.1[row * heads..][..heads],
        );
        let params = ScoreParams {
            places: count,
            ..params
        };
        let want = scored(device, &params, row_inputs, (&alone, &keys), &[usize::MAX]);
        same_scores(&format!("row {row}"), &scored_row[..count], &want);
    }

    // No keys.
    let none = [Sequence::new(2, &[], false)];
    let params = ScoreParams {
        places: 3,
        ..params
    };
    let two = (&inputs.0[..2 * heads * dim], &inputs.1[..2 * heads]);
    let got = scored(
        device,
        &params,
        two,
        (&none, &[Vec::new()]),
        &[usize::MAX; 2],
    );
    assert_eq!(got, [f32::NEG_INFINITY; 6]);
}

/// Rows of fewer places than their sequence's keys, held in segments of their own buffers and adjacent ones of one, scoring some, none
/// and as many keys as they have places: the CPU's bytes, and nothing written past a row's places.
pub fn rows_of_fewer_places_than_keys_are_the_cpus<D, C>(pair: &Pair<D, C>)
where
    D: IndexScores + ReadBack,
    C: IndexScores + ReadBack,
{
    let (device, cpu) = (&pair.device, &pair.cpu);
    let (dtype, heads, dim, places) = (DType::BF16, 8, 24, 3);
    let sequences = [
        Sequence::new(3, &[2, 3, 4], false),
        Sequence::new(2, &[5, 1], true),
    ];
    let counts = [3, 0, 1, 0, 2];
    let keys: Vec<Vec<f32>> = (sequences.iter().enumerate())
        .map(|(i, s)| values(s.cuts.iter().sum::<usize>() * dim, 3 + i as u64))
        .collect();
    let inputs = (&values(5 * heads * dim, 1)[..], &values(5 * heads, 2)[..]);
    for profile in [Profile::Replay, Profile::Native] {
        let params = ScoreParams {
            dtype,
            heads,
            dim,
            scale: 0.125,
            inner: None,
            head_sum: HeadSum::InOrder,
            dots: DotOrder::default(),
            profile,
            places,
        };
        let held = (&sequences[..], &keys[..]);
        let want = scored(cpu, &params, inputs, held, &counts);
        let got = scored(device, &params, inputs, held, &counts);
        same_scores(&format!("{profile:?}"), &got, &want);
    }
}

/// One head's score of one key by `backend`: `q` and `k` 8 wide (zeros past those given), weight `w`, scale 1, `Native`, in `dtype`.
pub fn one_score<B: IndexScores + ReadBack>(
    backend: &B,
    dtype: DType,
    q: &[f32],
    k: &[f32],
    w: f32,
) -> f32 {
    let (heads, dim) = (8, 8);
    let mut queries = vec![0.0; heads * dim];
    queries[..q.len()].copy_from_slice(q);
    let mut key = vec![0.0; dim];
    key[..k.len()].copy_from_slice(k);
    let mut weights = vec![0.0; heads];
    weights[0] = w;
    let params = ScoreParams {
        dtype,
        heads,
        dim,
        scale: 1.0,
        inner: None,
        head_sum: HeadSum::default(),
        dots: DotOrder::default(),
        profile: Profile::Native,
        places: 1,
    };
    let sequences = [Sequence::new(1, &[1], false)];
    let inputs = (&queries[..], &weights[..]);
    scored(
        backend,
        &params,
        inputs,
        (&sequences, &[key]),
        &[usize::MAX],
    )[0]
}

/// Scores to pick from: each row's count of places and a mask, if any, named.
pub struct PickCase {
    /// What is picked.
    pub params: PickParams,
    /// The scores of every row's places.
    pub scores: Vec<f32>,
    /// Each row's count of places.
    pub counts: Vec<u32>,
    /// What the mask is.
    pub name: &'static str,
    /// A byte a place, those not zero eligible.
    pub mask: Option<Vec<u8>>,
}

/// Picks with and without a mask, by place and by score: masks of none, some and all, bytes other than 1, ties masked out and ties
/// across the block's tiles at the cut, counts under and over, none and fewer eligible than kept, NaN, -∞ and subnormals beside zeros;
/// rows of one ranked chunk and of several, keeping fewer than a chunk, more, and more than they have.
pub fn pick_cases() -> Vec<PickCase> {
    pick_cases_with(f32::from_bits(1))
}

/// Put both signs of a small magnitude beside signed zeros.
fn pick_cases_with(tiny: f32) -> Vec<PickCase> {
    let pattern = [
        3.0,
        1.0,
        0.0,
        -1.0,
        2.0,
        f32::NAN,
        3.0,
        -0.0,
        f32::NEG_INFINITY,
        tiny,
        -tiny,
    ];
    let mut cases = Vec::new();
    for (places, keep) in [
        (300, 16),
        (512, 512),
        (768, 512),
        (769, 512),
        (1024, 512),
        (2500, 700),
        (5000, 64),
        (100, 128),
        (2500, 1500),
        (1500, 2048),
    ] {
        let counts = [
            0,
            1,
            keep - 1,
            keep,
            keep + 1,
            places / 2,
            places,
            places + 7,
        ];
        let counts: Vec<u32> = counts.iter().map(|&c| u32::try_from(c).unwrap()).collect();
        let rows = counts.len();
        let scores: Vec<f32> = (0..rows * places)
            .map(|i| pattern[(i * 7 + i / 13) % pattern.len()])
            .collect();
        let some = (0..rows * places).map(|i| [0, 1, 0, 2, 255, 0, 0][(i * 5 + i / 11) % 7]);
        let sparse = (0..rows * places).map(|i| u8::from(i % 97 < 3));
        let masks = [
            ("unmasked", None),
            ("none", Some(vec![0; rows * places])),
            ("all", Some(vec![1; rows * places])),
            ("some", Some(some.collect())),
            ("sparse", Some(sparse.collect())),
        ];
        for (name, mask) in masks {
            for order in [BlockOrder::ByPlace, BlockOrder::ByScore] {
                cases.push(PickCase {
                    params: PickParams {
                        places,
                        keep,
                        order,
                    },
                    scores: scores.clone(),
                    counts: counts.clone(),
                    name,
                    mask: mask.clone(),
                });
            }
        }
    }
    cases
}

/// Each row's picks of `case` by `backend`'s `record`, given the scores, counts and mask.
pub fn picked<B: ReadBack>(
    backend: &B,
    case: &PickCase,
    record: impl FnOnce(
        &mut B::Batch,
        [&B::Buffer; 2],
        Option<&B::Buffer>,
        &mut B::Buffer,
    ) -> Result<()>,
) -> Vec<u32> {
    let (params, rows) = (case.params, case.counts.len());
    let scores = upload(backend, DType::F32, &[rows, params.places], &case.scores);
    let counts = load::u32s(backend, &case.counts).unwrap();
    let mask = case.mask.as_ref().map(|mask| {
        let desc = TensorDesc::new(DType::U8, [rows, params.places]);
        backend
            .upload(&TensorView::new(desc, mask).unwrap())
            .unwrap()
    });
    let out = TensorDesc::new(DType::U32, [rows, params.keep]);
    words(&run(backend, &out, |batch, out| {
        record(batch, [&scores, &counts], mask.as_ref(), out)
    }))
}

/// Each row's picks of `case` by `backend`'s [`PickBest`].
fn best<B: PickBest + ReadBack>(backend: &B, case: &PickCase) -> Vec<u32> {
    picked(backend, case, |batch, [scores, counts], mask, out| {
        backend.pick_best(batch, &case.params, scores, counts, mask, out)
    })
}

/// Check masks, counts and ordering down to the smallest normal magnitude.
pub fn masked_picks_are_the_cpus<D, C>(pair: &Pair<D, C>)
where
    D: PickBest + ReadBack,
    C: PickBest + ReadBack,
{
    check_picks(pair, pick_cases_with(f32::MIN_POSITIVE));
}

/// Scores one subnormal step above and below zero must not tie with zero.
pub fn subnormal_masked_picks<D, C>(pair: &Pair<D, C>)
where
    D: PickBest + ReadBack,
    C: PickBest + ReadBack,
{
    check_picks(pair, pick_cases());
}

/// Compare exact pick indices, including their order at the cutoff.
fn check_picks<D, C>(pair: &Pair<D, C>, cases: Vec<PickCase>)
where
    D: PickBest + ReadBack,
    C: PickBest + ReadBack,
{
    for case in cases {
        let want = best(&pair.cpu, &case);
        assert!(want.iter().any(|&p| p != 0));
        let got = best(&pair.device, &case);
        assert_eq!(got, want, "{:?} {}", case.params, case.name);
    }
}

/// The best 512 of 1,048,576 places, most of them tied at the cut, some NaN and -∞: the CPU's picks.
pub fn the_best_of_a_million_places_are_the_cpus<D, C>(pair: &Pair<D, C>)
where
    D: PickBest + ReadBack,
    C: PickBest + ReadBack,
{
    let places = 1 << 20;
    #[expect(clippy::cast_precision_loss, reason = "small values")]
    let scores: Vec<f32> = (0..places)
        .map(|i| match i % 4099 {
            0 => 5.0 + (i / 4099 % 7) as f32,
            1 => f32::NAN,
            2 => f32::NEG_INFINITY,
            _ => 1.0,
        })
        .collect();
    let mask: Vec<u8> = (0..places).map(|i| u8::from(i % 5 != 3)).collect();
    for mask in [None, Some(mask)] {
        let case = PickCase {
            params: PickParams {
                places,
                keep: 512,
                order: BlockOrder::ByPlace,
            },
            scores: scores.clone(),
            counts: vec![u32::try_from(places).unwrap()],
            name: if mask.is_some() { "masked" } else { "unmasked" },
            mask,
        };
        let want = best(&pair.cpu, &case);
        assert!(!want.contains(&UNPICKED));
        let got = best(&pair.device, &case);
        assert_eq!(got, want, "{}", case.name);
    }
}

/// Rows of no count, fewer than kept, as many, more, all places and past them, keeping more than there are places too: the CPU's,
/// ties, NaN and both zeros included.
pub fn the_best_of_each_rows_count_are_the_cpus<D, C>(pair: &Pair<D, C>)
where
    D: PickBest + ReadBack,
    C: PickBest + ReadBack,
{
    let pattern = [
        3.0,
        1.0,
        0.0,
        -1.0,
        2.0,
        f32::NAN,
        3.0,
        -0.0,
        f32::NEG_INFINITY,
    ];
    for (places, keep) in [
        (300, 16),
        (768, 512),
        (769, 512),
        (5000, 64),
        (100, 128),
        (800, 1024),
    ] {
        let counts = [
            0,
            1,
            keep - 1,
            keep,
            keep + 1,
            places / 2,
            places,
            places + 7,
        ];
        let counts: Vec<u32> = counts.iter().map(|&c| u32::try_from(c).unwrap()).collect();
        let scores: Vec<f32> = (0..counts.len() * places)
            .map(|i| pattern[(i * 7 + i / 13) % pattern.len()])
            .collect();
        let case = PickCase {
            params: PickParams {
                places,
                keep,
                order: BlockOrder::ByPlace,
            },
            scores,
            counts,
            name: "unmasked",
            mask: None,
        };
        let got = best(&pair.device, &case);
        let want = best(&pair.cpu, &case);
        assert_eq!(got, want, "{:?}", case.params);
    }
}

/// Block maxima: a partial last block, both orders of `±0`, all `-0`, NaN of another payload and of either sign, infinities and
/// the smallest normal magnitude beside zeros.
pub fn block_maxima_are_the_cpus<D, C>(pair: &Pair<D, C>)
where
    D: RowBlockMax + ReadBack,
    C: RowBlockMax + ReadBack,
{
    check_block_maxima(pair, f32::MIN_POSITIVE);
}

/// A positive subnormal beats zero and a negative subnormal loses to negative zero.
pub fn subnormal_block_maxima<D, C>(pair: &Pair<D, C>)
where
    D: RowBlockMax + ReadBack,
    C: RowBlockMax + ReadBack,
{
    check_block_maxima(pair, f32::from_bits(1));
}

/// Compare the full rows and pin the expected bits of the special blocks.
fn check_block_maxima<D, C>(pair: &Pair<D, C>, tiny: f32)
where
    D: RowBlockMax + ReadBack,
    C: RowBlockMax + ReadBack,
{
    // A NaN of either sign in the partial last block.
    for nan in [f32::NAN, -f32::NAN] {
        let odd = f32::from_bits(0x7fa0_0001);
        let (width, block) = (37, 8);
        let mut x = values(3 * width, 9);
        x[..8].copy_from_slice(&[-0.0, 0.0, -0.0, -0.0, -1.0, -0.0, -2.0, -0.0]);
        x[8..16].copy_from_slice(&[0.0, -0.0, -3.0, -0.0, -1.0, 0.0, -2.0, -0.0]);
        x[16..24].copy_from_slice(&[-0.0; 8]);
        x[24..32].copy_from_slice(&[1.0, odd, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
        x[width..width + 8].copy_from_slice(&[f32::NEG_INFINITY; 8]);
        x[width + 8] = f32::INFINITY;
        x[2 * width + 36] = nan;
        x[2 * width..2 * width + 8].copy_from_slice(&[0.0, tiny, -0.0, 0.0, -1.0, 0.0, -0.0, 0.0]);
        x[2 * width + 8..2 * width + 16]
            .copy_from_slice(&[-0.0, -tiny, -0.0, -0.0, -1.0, -0.0, -0.0, -0.0]);

        let out = TensorDesc::new(DType::F32, [3, width.div_ceil(block)]);
        let got = {
            let device = &pair.device;
            let xs = upload(device, DType::F32, &[3, width], &x);
            run(device, &out, |batch, out| {
                device.row_block_max(batch, width, block, &xs, out)
            })
        };
        let want = {
            let cpu = &pair.cpu;
            let xs = upload(cpu, DType::F32, &[3, width], &x);
            run(cpu, &out, |batch, out| {
                cpu.row_block_max(batch, width, block, &xs, out)
            })
        };
        assert_eq!(words(&got), words(&want), "{nan}");

        let blocks = width.div_ceil(block);
        let bits = |at: Range<usize>| -> Vec<u32> {
            floats(&want)[at].iter().map(|v| v.to_bits()).collect()
        };
        assert_eq!(bits(0..4), [0, 0, (-0.0_f32).to_bits(), f32::NAN.to_bits()]);
        assert_eq!(
            bits(2 * blocks..2 * blocks + 2),
            [tiny.to_bits(), (-0.0_f32).to_bits()]
        );
        assert_eq!(bits(3 * blocks - 1..3 * blocks), [f32::NAN.to_bits()]);
    }
}

/// Masks of picked blocks: `UNPICKED` before a valid pick, a pick twice, picks past the places, a partial last block: the CPU's bytes.
pub fn masks_of_blocks_are_the_cpus<D, C>(pair: &Pair<D, C>)
where
    D: MaskBlocks + ReadBack,
    C: MaskBlocks + ReadBack,
{
    for (places, block) in [(100_usize, 8_usize), (64, 8), (13, 4), (1000, 1)] {
        let keep = 6;
        let blocks = u32::try_from(places.div_ceil(block)).unwrap();
        let picks: Vec<u32> = [
            [0, UNPICKED, 2, 2, blocks - 1, blocks],
            [UNPICKED; 6],
            [blocks + 5, 1, 0, UNPICKED, 3, 1],
        ]
        .concat();
        let params = PickParams {
            places,
            keep,
            order: BlockOrder::ByPlace,
        };
        let out = TensorDesc::new(DType::U8, [3, places]);
        let got = {
            let device = &pair.device;
            let p = load::u32s(device, &picks).unwrap();
            run(device, &out, |batch, out| {
                device.mask_blocks(batch, &params, block, &p, out)
            })
        };
        let want = {
            let cpu = &pair.cpu;
            let p = load::u32s(cpu, &picks).unwrap();
            run(cpu, &out, |batch, out| {
                cpu.mask_blocks(batch, &params, block, &p, out)
            })
        };
        assert!(want.contains(&1) && want.contains(&0));
        assert_eq!(got, want, "{places} places, blocks of {block}");
    }
}

/// `backend`'s places of picked blocks of `spans`, by `ids` if given, as words.
fn expanded<B: ExpandBlocks + ReadBack>(
    backend: &B,
    (index, order): (&PooledIndex, BlockOrder),
    spans: &[Span],
    ids: Option<&[u32]>,
) -> Vec<u32> {
    let rows = spans.iter().map(|s| s.rows).sum::<usize>();
    let out = TensorDesc::new(DType::U32, [rows, index.picks()]);
    let ids = ids.map(|ids| load::u32s(backend, ids).unwrap());
    words(&run(backend, &out, |batch, out| {
        backend.expand_blocks(batch, index, order, spans, ids.as_ref(), out)
    }))
}

/// The places of picked blocks, of rows that rank among rows that don't, by place and by score: ids up to the first unpicked or unseen,
/// then the tail; the first blocks of rows that don't rank; tails with and without; no unfinished block; and no ids at all: the CPU's
/// bytes.
pub fn blocks_expand_to_the_cpus_places<D, C>(pair: &Pair<D, C>)
where
    D: ExpandBlocks + ReadBack,
    C: ExpandBlocks + ReadBack,
{
    // Places 6 and 9 see 1 and 2 blocks; 13, 14 and 23 see 3, 3 and 6, and rank; 23's second id is of a block it doesn't see. By
    // score, 9 ranks too, as it sees more than `topk` places.
    let spans = [
        Span { start: 6, rows: 1 },
        Span { start: 9, rows: 1 },
        Span { start: 13, rows: 2 },
        Span { start: 23, rows: 1 },
    ];
    let by_place = [0, 2, UNPICKED, UNPICKED, 1, 6];
    let by_score = [1, 0, 2, 0, UNPICKED, 1, 5, 2];
    for tail in [true, false] {
        let index = PooledIndex {
            heads: 1,
            dim: 1,
            topk: 8,
            block: 4,
            tail,
        };
        let same = |order, ids: &[u32]| {
            let want = expanded(&pair.cpu, (&index, order), &spans, Some(ids));
            let got = expanded(&pair.device, (&index, order), &spans, Some(ids));
            assert_eq!(got, want, "{order:?}, tail {tail}");
            want
        };
        let by_place = same(BlockOrder::ByPlace, &by_place);
        let by_score = same(BlockOrder::ByScore, &by_score);
        if !tail {
            continue;
        }

        let row = |want: &[u32], r: usize| want[r * index.picks()..][..index.picks()].to_vec();
        assert_eq!(row(&by_place, 0)[..4], [0, 1, 2, 3]);
        assert_eq!(row(&by_place, 2)[..4], [0, 1, 2, 3]);
        assert_eq!(row(&by_place, 2)[4..10], [8, 9, 10, 11, 12, 13]);
        // Its ids begin unpicked: its tail alone.
        assert_eq!(row(&by_place, 3)[..4], [12, 13, 14, UNPICKED]);
        // Its first id; its unfinished block is empty.
        assert_eq!(row(&by_place, 4)[..5], [4, 5, 6, 7, UNPICKED]);
        // Its blocks in the order given, then its tail.
        assert_eq!(
            row(&by_score, 1)[..11],
            [4, 5, 6, 7, 0, 1, 2, 3, 8, 9, UNPICKED]
        );
        assert_eq!(
            row(&by_score, 4)[..9],
            [20, 21, 22, 23, 8, 9, 10, 11, UNPICKED]
        );
    }

    // Rows that don't rank, without ids.
    let index = PooledIndex {
        heads: 1,
        dim: 1,
        topk: 8,
        block: 4,
        tail: true,
    };
    let spans = [Span { start: 0, rows: 8 }];
    let order = (&index, BlockOrder::ByScore);
    let want = expanded(&pair.cpu, order, &spans, None);
    assert_eq!(expanded(&pair.device, order, &spans, None), want);
}
