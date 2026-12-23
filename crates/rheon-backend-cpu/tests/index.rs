//! Qwen4's index against its authors' public code. `fixtures/generate_index.py` records that.

mod common;

use common::{Case, NAMED_TYPES, bits, buffer, empty, read, run};
use std::assert_matches;

use rheon_backend_cpu::Buffer;
use rheon_core::{Completion as _, DType, Error, TensorDesc};
use rheon_layers::{
    attn::{
        BlockOrder, CacheRows, Channels, ExpandBlocks as _, Pairs, PoolKeys as _, PooledIndex,
        RectifiedParams, RectifiedScores as _, Rotate as _, RotateParams, ScoredRows, Span,
        UNPICKED,
    },
    base::{NormParams, RmsNormOnce as _},
};
use rheon_mixers::{IndexedRows, pick_places};

const ROWS: usize = 27;
const HEADS: usize = 3;
const DIM: usize = 12;
const BLOCKS: usize = ROWS / 4;

const INDEX: PooledIndex = PooledIndex {
    heads: HEADS,
    dim: DIM,
    topk: 8,
    block: 4,
    tail: true,
};

fn case(t: (&str, DType)) -> Case {
    common::case("reference_index", "index", t)
}

/// The fixture's index queries and keys, apart.
fn split(case: &Case) -> (Vec<f32>, Vec<f32>) {
    let qk = case.floats("qk");
    let rows = qk.as_chunks::<{ (HEADS + 1) * DIM }>().0.iter();
    let q = rows.clone().flat_map(|row| &row[..HEADS * DIM]).copied();
    (
        q.collect(),
        rows.flat_map(|row| &row[HEADS * DIM..]).copied().collect(),
    )
}

/// `x`, `heads` a row, normed by `weight` and turned: row `j` at place `stride · j`.
fn normed_and_turned(
    case: &Case,
    weight: &str,
    x: &[f32],
    heads: usize,
    stride: usize,
) -> Vec<f32> {
    let t = case.dtype;
    let x = buffer(t, x);
    let rows = x.to_bytes().len() / (t.size_bytes() * heads * DIM);
    let [weight, frequencies] =
        [weight, "frequencies"].map(|name| Buffer::from_f32s(&case.floats(name)));
    let norm = NormParams {
        dtype: t,
        width: DIM,
        eps: 1e-6,
    };
    let rotate = RotateParams {
        dtype: t,
        heads,
        dim: DIM,
        rotated: 8,
        stride,
        channels: Channels::First,
        pairs: Pairs::Halves,
    };
    let desc = TensorDesc::new(t, [rows, heads * DIM]);
    let (mut normed, mut out) = (empty(&desc), empty(&desc));
    run(|b, batch| {
        b.rms_norm_once(batch, &norm, Some(&weight), &x, &mut normed)?;
        let spans = [Span { start: 0, rows }];
        b.rotate(batch, &rotate, &frequencies, &spans, &normed, &mut out)
    });
    read(t, &out)
}

/// Each row's picks, `width` of them, as its places, which must be ascending and then [`UNPICKED`].
fn places(picks: &Buffer, width: usize) -> Vec<Vec<usize>> {
    let words: Vec<u32> = picks
        .to_bytes()
        .as_chunks()
        .0
        .iter()
        .map(|&w| u32::from_le_bytes(w))
        .collect();
    words
        .chunks_exact(width)
        .map(|row| {
            let picked = row.iter().take_while(|&&p| p != UNPICKED);
            let picked: Vec<usize> = picked.map(|&p| usize::try_from(p).unwrap()).collect();
            assert!(
                row[picked.len()..].iter().all(|&p| p == UNPICKED),
                "{row:?}"
            );
            assert!(picked.is_sorted_by(|a, b| a < b), "{row:?}");
            picked
        })
        .collect()
}

/// The places of the rows that each row reads, for steps that begin at `starts`, as the authors' mask has them.
fn picked(case: &Case, queries: &[f32], pooled: &[f32], starts: &[usize]) -> Vec<Vec<usize>> {
    let t = case.dtype;
    let (queries, pooled) = (buffer(t, queries), buffer(t, pooled));
    let ends = starts.iter().skip(1).copied().chain([ROWS]);
    let sequences: Vec<_> = (starts.iter().zip(ends))
        .map(|(&start, end)| IndexedRows {
            span: Span {
                start,
                rows: end - start,
            },
            pooled: vec![vec![CacheRows {
                buffer: &pooled,
                start: 0,
                rows: BLOCKS,
            }]],
        })
        .collect();
    let out = run(|b, batch| pick_places(b, batch, t, &INDEX, &queries, &sequences));
    places(&out, INDEX.picks())
}

/// The step between `v`, which is normal, and the next value of type `t` above it.
fn step_of(t: DType, v: f32) -> f32 {
    let mantissa = if t == DType::BF16 { 7 } else { 23 };
    let exponent = (v.to_bits() >> 23) & 0xff;
    f32::from_bits(exponent.saturating_sub(mantissa) << 23)
}

fn authors_picks(case: &Case) -> Vec<Vec<usize>> {
    let mask = case.ints("mask");
    let rows = mask.as_chunks::<ROWS>().0.iter();
    rows.map(|row| (0..ROWS).filter(|&p| row[p] == 1).collect())
        .collect()
}

#[test]
fn means_norms_turns_and_picks_are_the_authors() {
    for t in NAMED_TYPES {
        let case = case(t);
        let (q, k) = split(&case);
        // Keys in two buffers, cut inside a block.
        let (first, rest) = k.split_at(6 * DIM);
        let parts = [first, rest].map(|part| buffer(t.1, part));
        let mut means = empty(&INDEX.keys(t.1, BLOCKS));
        run(|b, batch| {
            let rows = [(0, 6), (0, ROWS - 6)];
            let rows: Vec<_> = (parts.iter().zip(rows))
                .map(|(buffer, (start, rows))| CacheRows {
                    buffer,
                    start,
                    rows,
                })
                .collect();
            b.pool_keys(batch, t.1, &INDEX, &[&rows], &mut means)
        });
        let means = read(t.1, &means);
        assert_eq!(bits(&means), bits(&case.floats("means")), "{t:?}");
        // The authors turn in steps of `T`, and their `cos` and `sin` are `T`.
        let pooled = normed_and_turned(&case, "k_norm", &means, 1, 4);
        let queries = normed_and_turned(&case, "q_norm", &q, HEADS, 1);
        // The authors turn in steps of `T`, with `cos` and `sin` rounded to `T`; `Rotate` rounds once. Steps at each head's largest
        // value.
        let steps = if t.1 == DType::BF16 { 1.0 } else { 4.0 };
        for (ours, name) in [(&pooled, "pooled"), (&queries, "queries")] {
            let theirs = case.floats(name);
            for (a, b) in ours
                .as_chunks::<DIM>()
                .0
                .iter()
                .zip(theirs.as_chunks::<DIM>().0)
            {
                let step = step_of(t.1, b.iter().fold(0.0_f32, |m, v| m.max(v.abs())));
                let far = a
                    .iter()
                    .zip(b)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0, f32::max);
                assert!(far <= steps * step, "{t:?} {name}: {a:?} {b:?}");
            }
        }
        // Theirs, and ours, whole and in steps.
        let want = authors_picks(&case);
        let theirs = (case.floats("queries"), case.floats("pooled"));
        assert_eq!(picked(&case, &theirs.0, &theirs.1, &[0]), want, "{t:?}");
        for starts in [&[0][..], &[0, 13], &[0, 1, 12, 26]] {
            assert_eq!(
                picked(&case, &queries, &pooled, starts),
                want,
                "{t:?} {starts:?}"
            );
        }
    }
}

/// The block that a row at place 1 picks of two, one row a block, with one pick: of keys `pooled`, `dim` wide, all scored by a query
/// of ones.
fn one_of_two(pooled: &[f32], dim: usize) -> usize {
    let t = DType::F32;
    let index = PooledIndex {
        heads: 1,
        dim,
        topk: 1,
        block: 1,
        tail: true,
    };
    let (pooled, queries) = (buffer(t, pooled), buffer(t, &vec![1.0; dim]));
    let sequences = [IndexedRows {
        span: Span { start: 1, rows: 1 },
        pooled: vec![vec![CacheRows {
            buffer: &pooled,
            start: 0,
            rows: 2,
        }]],
    }];
    let out = run(|b, batch| pick_places(b, batch, t, &index, &queries, &sequences));
    let [picked] = &places(&out, index.picks())[..] else {
        panic!("one row")
    };
    assert_eq!(picked.len(), 1);
    picked[0]
}

#[test]
fn ties_go_to_the_earlier_block_and_nan_to_none() {
    assert_eq!(one_of_two(&[3.0, 3.0], 1), 0);
    // `max(-1, 0)` ties with 0.
    assert_eq!(one_of_two(&[-1.0, 0.0], 1), 0);
    assert_eq!(one_of_two(&[f32::NAN, 0.0], 1), 1);
    assert_eq!(one_of_two(&[0.0, f32::NAN], 1), 0);
}

#[test]
fn without_a_budget_a_row_reads_its_unfinished_block_alone() {
    let t = DType::F32;
    let index = PooledIndex {
        heads: 1,
        dim: 1,
        topk: 0,
        block: 2,
        tail: true,
    };
    let (pooled, queries) = (buffer(t, &[1.0; 3]), buffer(t, &[1.0; 2]));
    let rows = |start, rows| IndexedRows {
        span: Span { start, rows },
        pooled: vec![vec![CacheRows {
            buffer: &pooled,
            start: 0,
            rows: 3,
        }]],
    };
    // A sequence without rows beside one of two.
    let sequences = [rows(0, 0), rows(4, 2)];
    let out = run(|b, batch| pick_places(b, batch, t, &index, &queries, &sequences));
    assert_eq!(places(&out, index.picks()), [vec![4], vec![]]);
}

#[test]
fn a_row_that_doesnt_rank_reads_the_places_unranked_gives() {
    for order in [BlockOrder::ByPlace, BlockOrder::ByScore] {
        for (topk, block, tail) in [
            (8, 4, true),
            (8, 4, false),
            (0, 4, true),
            (0, 2, true),
            (6, 3, true),
            (2, 1, false),
        ] {
            let index = PooledIndex {
                topk,
                block,
                tail,
                ..INDEX
            };
            // A sequence's rows from its first through its last that doesn't rank, or 40.
            let rows = (0..40).take_while(|&p| !index.ranks(p, order)).count();
            let spans = [Span { start: 0, rows }];
            let mut out = empty(&TensorDesc::new(DType::U32, [rows, index.picks()]));
            run(|b, batch| b.expand_blocks(batch, &index, order, &spans, None, &mut out));

            let want: Vec<Vec<usize>> = (0..rows).map(|p| index.unranked(p).collect()).collect();
            assert_eq!(places(&out, index.picks()), want, "{order:?} {index:?}");
        }
    }
}

#[test]
fn scores_are_divided_as_the_authors_divide_them() {
    // Two sums apart by one step whose scores, divided by `√2`, are not; the earlier, smaller one wins then.
    #[expect(
        clippy::cast_possible_truncation,
        reason = "rounded as the authors round it"
    )]
    let root = 2.0_f64.sqrt() as f32;
    let small = std::iter::successors(Some(1.9_f32), |a| Some(a.next_up()))
        .find(|a| (a.next_up() / root).to_bits() == (a / root).to_bits())
        .unwrap();
    assert_eq!(one_of_two(&[small, 0.0, small.next_up(), 0.0], 2), 0);
    assert_eq!(one_of_two(&[small, 0.0, small.next_up() + 0.01, 0.0], 2), 1);
}

#[test]
fn calls_whose_sizes_dont_fit_are_refused() {
    let t = DType::F32;
    let (queries, pooled) = (
        empty(&TensorDesc::new(t, [4, HEADS * DIM])),
        empty(&INDEX.keys(t, 1)),
    );
    let rows = |rows| IndexedRows {
        span: Span { start: 4, rows },
        pooled: vec![vec![CacheRows {
            buffer: &pooled,
            start: 0,
            rows: 1,
        }]],
    };
    let backend = rheon_backend_cpu::Backend::new();
    let queue = rheon_core::Backend::new_queue(&backend).unwrap();
    let refused = |index: &PooledIndex, sequences: &[IndexedRows<'_, _>]| {
        let mut batch = rheon_core::Queue::batch(&queue);
        pick_places(&backend, &mut batch, t, index, &queries, sequences).map(|_| ())
    };
    // A block's key short, rows short, a budget of part of a block, and sizes that overflow a row of picks.
    let wide = PooledIndex {
        topk: usize::MAX,
        block: 3,
        ..INDEX
    };
    for (index, sequences) in [
        (INDEX, vec![rows(4)]),
        (INDEX, vec![rows(3)]),
        (PooledIndex { topk: 6, ..INDEX }, vec![rows(3)]),
        (wide, vec![rows(4)]),
    ] {
        assert_matches!(
            refused(&index, &sequences),
            Err(Error::Mismatch(_)),
            "{index:?}"
        );
    }
    // Places short of a row's.
    let mut short = empty(&TensorDesc::new(DType::U32, [4, INDEX.picks() - 1]));
    let mut batch = rheon_core::Queue::batch(&queue);
    let spans = [Span { start: 4, rows: 4 }];
    assert_matches!(
        backend.expand_blocks(
            &mut batch,
            &INDEX,
            BlockOrder::ByPlace,
            &spans,
            None,
            &mut short
        ),
        Err(Error::Mismatch(_))
    );
    let long = PooledIndex {
        block: usize::MAX / 2,
        topk: 0,
        ..INDEX
    };
    let one = empty(&INDEX.keys(t, 1));
    let rows = [CacheRows {
        buffer: &one,
        start: 0,
        rows: 1,
    }];
    let mut out = empty(&INDEX.keys(t, 0));
    let got = backend.pool_keys(&mut batch, t, &long, &[&rows], &mut out);
    assert_matches!(got, Err(Error::Mismatch(_)));
}

/// A row scores the first of its keys that its count says, however many its sequence holds; more than fit its places are refused.
#[test]
fn a_row_scores_its_count_of_the_keys_held() {
    let t = DType::F32;
    let params = RectifiedParams {
        dtype: t,
        heads: 1,
        dim: 2,
        divisor: 1.0,
        places: 2,
    };
    let (asked, keys) = (buffer(t, &[1.0, 0.0]), buffer(t, &vec![2.0; 200]));
    let queries = CacheRows {
        buffer: &asked,
        start: 0,
        rows: 1,
    };
    let scored = |count: usize| {
        let mut out = empty(&TensorDesc::new(DType::F32, [1, 2]));
        let sequences = [ScoredRows {
            rows: 1,
            keys: vec![CacheRows {
                buffer: &keys,
                start: 0,
                rows: 100,
            }],
        }];
        let backend = rheon_backend_cpu::Backend::new();
        let queue = rheon_core::Backend::new_queue(&backend).unwrap();
        let mut batch = rheon_core::Queue::batch(&queue);
        let got = backend.rectified_scores(
            &mut batch,
            &params,
            &queries,
            &sequences,
            &[count],
            &mut out,
        );
        rheon_core::Queue::commit(&queue, batch)
            .wait_host()
            .unwrap();
        got.map(|()| read(DType::F32, &out))
    };
    assert_eq!(scored(2).unwrap(), [2.0, 2.0]);
    assert_matches!(scored(3), Err(Error::Mismatch(_)));
}
