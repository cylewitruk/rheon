//! The shared grouping of an index's picks, [`best_blocks`], with one part of its own: a scorer that adds up a block's pooled key, beside
//! the ready-made [`Best`]; and a selector that keeps each row's latest blocks, beside the ready-made [`Rectified`] scores. Each against
//! picks worked out here.

use rheon_backend_cpu::{Backend, Batch, Buffer};
use std::{cell::RefCell, iter, ops::Range};

use rheon_core::{
    Backend as _, CacheRows, Completion as _, DType, Queue as _, ReadBack as _, Result,
};
use rheon_layers::{
    attn::{BlockOrder, PooledIndex, RectifiedParams, Span, UNPICKED},
    base::{CopyRows as _, load},
};
use rheon_mixers::{Best, BlockScorer, BlockSelector, IndexedRows, Rectified, best_blocks};

/// Width of a pooled key.
const DIM: usize = 2;

/// Blocks of 4 places, 2 of them kept: rows see more than they keep from place 11 on, and more than `topk` places from 8 on.
const INDEX: PooledIndex = PooledIndex {
    heads: 1,
    dim: DIM,
    topk: 8,
    block: 4,
    tail: true,
};

/// Each block's score: the sum of its pooled key, whatever the row, worked on the host from the keys' bytes. It keeps, for each group
/// it scores, how many keys it was given and how many places it scored.
#[derive(Default)]
struct Summed {
    asked: RefCell<Vec<(usize, usize)>>,
}

impl BlockScorer<Backend> for Summed {
    fn held(&self, pooled: &[Vec<CacheRows<'_, Backend>>]) -> Result<usize> {
        let [keys] = pooled else {
            panic!("one kind of key")
        };
        Ok(keys.iter().map(|part| part.rows).sum())
    }

    fn score_blocks(
        &self,
        b: &Backend,
        batch: &mut Batch,
        rows: Range<usize>,
        pooled: &[Vec<CacheRows<'_, Backend>>],
        counts: &[usize],
        places: usize,
        out: &mut Buffer,
    ) -> Result<()> {
        let [keys] = pooled else {
            panic!("one kind of key")
        };
        let mut sums = Vec::new();
        for part in keys {
            let values = floats(&b.read_back(part.buffer)?);
            let rows = &values[part.start * DIM..(part.start + part.rows) * DIM];
            sums.extend(
                rows.as_chunks::<DIM>()
                    .0
                    .iter()
                    .map(|key| key.iter().sum::<f32>()),
            );
        }
        self.asked.borrow_mut().push((sums.len(), places));

        // Every row's scores of the blocks it sees; the rest, -∞.
        let score = |count: usize, p: usize| {
            if p < count {
                sums[p]
            } else {
                f32::NEG_INFINITY
            }
        };
        let scores: Vec<f32> = (counts.iter())
            .flat_map(|&count| (0..places).map(move |p| score(count, p)))
            .collect();
        let made = load::f32s(b, &scores)?;
        let made = CacheRows {
            buffer: &made,
            start: 0,
            rows: rows.len(),
        };
        b.copy_rows(batch, places * DType::F32.size_bytes(), &[made], out)
    }
}

/// Each row's latest `keep` blocks of those it sees, by place, whatever their scores.
struct Latest;

impl BlockSelector<Backend> for Latest {
    fn order(&self) -> BlockOrder {
        BlockOrder::ByPlace
    }

    fn select_blocks(
        &self,
        b: &Backend,
        batch: &mut Batch,
        _: usize,
        keep: usize,
        _: &Buffer,
        counts: &[usize],
        out: &mut Buffer,
    ) -> Result<()> {
        let ids: Vec<u32> = (counts.iter())
            .flat_map(|&count| {
                let latest = count.saturating_sub(keep)..count;
                let ids = latest.map(|block| u32::try_from(block).unwrap());
                ids.chain(iter::repeat(UNPICKED)).take(keep)
            })
            .collect();
        let made = load::u32s(b, &ids)?;
        let made = CacheRows {
            buffer: &made,
            start: 0,
            rows: counts.len(),
        };
        b.copy_rows(batch, keep * DType::U32.size_bytes(), &[made], out)
    }
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    let words = bytes.as_chunks::<4>().0.iter();
    words.map(|w| f32::from_le_bytes(*w)).collect()
}

fn words(bytes: &[u8]) -> Vec<u32> {
    let words = bytes.as_chunks::<4>().0.iter();
    words.map(|w| u32::from_le_bytes(*w)).collect()
}

/// Two sequences: one of 80 rows from place 0, whose 20 blocks' keys are in two buffers, and one of 3 rows from place 30, whose 8
/// blocks' keys follow a row of other values. A block's key adds up to `(7b) mod 5`, so many tie.
struct Sequences {
    buffers: [Buffer; 3],
}

impl Sequences {
    const SPANS: [Span; 2] = [Span { start: 0, rows: 80 }, Span { start: 30, rows: 3 }];

    /// The sum of block `b`'s key.
    #[expect(clippy::cast_precision_loss, reason = "small numbers")]
    fn sum(b: usize) -> f32 {
        ((7 * b) % 5) as f32
    }

    fn new(b: Backend) -> Self {
        let keys = |blocks: Range<usize>| -> Vec<f32> {
            blocks.flat_map(|b| [Self::sum(b) - 0.5, 0.5]).collect()
        };
        let first = load::f32s(&b, &keys(0..9)).unwrap();
        let second = load::f32s(&b, &keys(9..20)).unwrap();
        let third = load::f32s(&b, &[[9.0, 9.0].as_slice(), &keys(0..8)].concat()).unwrap();
        Self {
            buffers: [first, second, third],
        }
    }

    fn rows(&self) -> [IndexedRows<'_, Backend>; 2] {
        let [first, second, third] = &self.buffers;
        let rows = |buffer, start, rows| CacheRows {
            buffer,
            start,
            rows,
        };
        [
            IndexedRows {
                span: Self::SPANS[0],
                pooled: vec![vec![rows(first, 0, 9), rows(second, 0, 11)]],
            },
            IndexedRows {
                span: Self::SPANS[1],
                pooled: vec![vec![rows(third, 1, 8)]],
            },
        ]
    }

    /// Each row's place, of every sequence's, in order.
    fn places() -> impl Iterator<Item = usize> {
        Self::SPANS
            .into_iter()
            .flat_map(|s| s.start..s.start + s.rows)
    }
}

/// The ids by [`best_blocks`] of `scorer` and `selector`, a row of `keep` each.
fn picked(
    b: Backend,
    scorer: &impl BlockScorer<Backend>,
    selector: &impl BlockSelector<Backend>,
    sequences: &[IndexedRows<'_, Backend>],
) -> Vec<Vec<u32>> {
    let queue = b.new_queue().unwrap();
    let mut batch = queue.batch();
    let ids = best_blocks(&b, &mut batch, &INDEX, (scorer, selector), sequences).unwrap();
    queue.commit(batch).wait_host().unwrap();
    let ids = words(&b.read_back(&ids.unwrap()).unwrap());
    let keep = INDEX.topk / INDEX.block;
    ids.chunks_exact(keep).map(<[u32]>::to_vec).collect()
}

/// A scorer of its own, the sum of a block's key, picks by the shared grouping and [`Best`] what is worked out here: of each row that
/// ranks, its 2 highest sums, the earlier of equal ones, best first or by place.
#[test]
fn a_scorer_of_its_own_picks_through_the_shared_grouping() {
    let b = Backend::new();
    let sequences = Sequences::new(b);
    let keep = 2;
    for order in [BlockOrder::ByScore, BlockOrder::ByPlace] {
        let scorer = Summed::default();
        let got = picked(b, &scorer, &Best(order), &sequences.rows());

        let ranks = |n: usize| match order {
            BlockOrder::ByScore => n > 8,
            BlockOrder::ByPlace => n / 4 > keep,
        };
        let want: Vec<Vec<u32>> = (Sequences::places().map(|p| p + 1))
            .filter(|&n| ranks(n))
            .map(|n| {
                let mut blocks: Vec<usize> = (0..n / 4).collect();
                blocks.sort_by(|&x, &y| {
                    Sequences::sum(y)
                        .total_cmp(&Sequences::sum(x))
                        .then(x.cmp(&y))
                });
                blocks.truncate(keep);
                if order == BlockOrder::ByPlace {
                    blocks.sort_unstable();
                }
                blocks
                    .into_iter()
                    .map(|b| u32::try_from(b).unwrap())
                    .collect()
            })
            .collect();
        assert_eq!(got, want, "{order:?}");

        // In groups of 64 rows and fewer, each given the keys of the blocks its last row sees: 18 of the first sequence's 20 in its
        // first group (rows 8 to 71 by score, 11 to 74 by place), then 20; the second sequence's 8.
        assert_eq!(
            *scorer.asked.borrow(),
            [(18, 18), (20, 20), (8, 8)],
            "{order:?}"
        );
    }
}

/// A selector of its own, each row's latest 2 blocks, picks by the shared grouping beside [`Rectified`] scores what is worked out here:
/// of each row that sees more blocks than it keeps, the last 2 that it sees.
#[test]
fn a_selector_of_its_own_picks_through_the_shared_grouping() {
    let b = Backend::new();
    let sequences = Sequences::new(b);
    let rows: usize = Sequences::SPANS.iter().map(|s| s.rows).sum();
    let queries = load::f32s(&b, &vec![1.0; rows * DIM]).unwrap();
    let scorer = Rectified {
        params: RectifiedParams {
            dtype: DType::F32,
            heads: 1,
            dim: DIM,
            divisor: 1.0,
            places: 0,
        },
        queries: &queries,
    };
    let got = picked(b, &scorer, &Latest, &sequences.rows());

    let want: Vec<Vec<u32>> = (Sequences::places().map(|p| (p + 1) / 4))
        .filter(|&seen| seen > 2)
        .map(|seen| {
            vec![
                u32::try_from(seen - 2).unwrap(),
                u32::try_from(seen - 1).unwrap(),
            ]
        })
        .collect();
    assert_eq!(got, want);
}

/// Without a row that ranks, nothing is scored or picked.
#[test]
fn rows_that_dont_rank_pick_nothing() {
    let b = Backend::new();
    let sequences = Sequences::new(b);
    let mut rows = sequences.rows();
    rows[0].span = Span { start: 0, rows: 8 };
    rows[1].span = Span { start: 0, rows: 0 };
    let scorer = Summed::default();
    let queue = b.new_queue().unwrap();
    let mut batch = queue.batch();
    let ids = best_blocks(
        &b,
        &mut batch,
        &INDEX,
        (&scorer, &Best(BlockOrder::ByScore)),
        &rows,
    );
    assert!(ids.unwrap().is_none());
    assert!(scorer.asked.borrow().is_empty());
}
