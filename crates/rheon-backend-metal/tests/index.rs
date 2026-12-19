//! An index of pooled keys against the CPU's. Values are on a grid whose products and sums are exact in `f32`, so that any order of
//! adding gives the same scores, ties included, and the picks have to be the same.

#![cfg(target_os = "macos")]

use std::ops::Range;

use rheon_backend_cpu::Backend as Cpu;
use rheon_backend_metal::Backend;
use rheon_core::{Backend as BackendTrait, CacheRows, Completion as _, DType, Queue as _};
use rheon_layers::{
    attn::{BlockOrder, ExpandBlocks, PickBest, PooledIndex, RectifiedScores, Span, UNPICKED},
    base::{CopyRows, load},
};
use rheon_mixers::{Best, BlockScorer, IndexedRows, best_blocks, pick_places};
use rheon_testing::device::shaped as upload;

/// Picks as runs of consecutive places, or of [`UNPICKED`], each its first word and length, in bytes.
fn runs(values: &[u32]) -> Vec<u8> {
    let mut runs: Vec<[u32; 2]> = Vec::new();
    for &w in values {
        match runs.last_mut() {
            Some([UNPICKED, length]) if w == UNPICKED => *length += 1,
            Some([first, length])
                if *first != UNPICKED && first.checked_add(*length) == Some(w) =>
            {
                *length += 1;
            }
            _ => runs.push([w, 1]),
        }
    }
    runs.iter()
        .flatten()
        .flat_map(|w| w.to_le_bytes())
        .collect()
}

/// Values in eighths from -2 to 2, some of them repeating, so that blocks tie.
fn values(count: usize, seed: usize) -> Vec<f32> {
    let mixed = (0..count).map(|i| (seed * 31 + i * 17 + (i / 5) * 3) % 33);
    mixed
        .map(|v| (f32::from(u8::try_from(v).unwrap()) - 16.0) / 8.0)
        .collect()
}

/// A sequence's step: its first place and rows, and how its pooled keys are cut into segments of one buffer, or two.
struct Step {
    start: usize,
    rows: usize,
    cuts: &'static [usize],
    apart: bool,
}

const STEPS: [Step; 8] = [
    Step {
        start: 0,
        rows: 3,
        cuts: &[],
        apart: false,
    },
    Step {
        start: 30,
        rows: 5,
        cuts: &[],
        apart: false,
    },
    Step {
        start: 120,
        rows: 9,
        cuts: &[10],
        apart: false,
    },
    Step {
        start: 300,
        rows: 4,
        cuts: &[7, 40],
        apart: true,
    },
    Step {
        start: 1027,
        rows: 2,
        cuts: &[],
        apart: false,
    },
    Step {
        start: 4100,
        rows: 17,
        cuts: &[700],
        apart: true,
    },
    // Across the budget of 2,048 places in blocks of 4, then decoded rows.
    Step {
        start: 2040,
        rows: 20,
        cuts: &[],
        apart: false,
    },
    Step {
        start: 2060,
        rows: 1,
        cuts: &[300],
        apart: false,
    },
];

fn picks<B: BackendTrait + RectifiedScores + PickBest + ExpandBlocks + CopyRows>(
    backend: &B,
    index: &PooledIndex,
    dtype: DType,
    steps: &[Step],
) -> Vec<u32>
where
    B::Buffer: Readable,
{
    let width = index.heads * index.dim;
    let rows: usize = steps.iter().map(|s| s.rows).sum();
    let queries = upload(backend, dtype, &[rows, width], &values(rows * width, 1));
    // Each sequence's keys, as one buffer or two, the second starting where the first cut is.
    let keys: Vec<Vec<B::Buffer>> = (steps.iter().enumerate())
        .map(|(at, s)| {
            let blocks = (s.start + s.rows) / index.block + 3;
            let all = values(blocks * index.dim, at + 7);
            match (s.apart, s.cuts.first()) {
                (true, Some(&cut)) => vec![
                    upload(backend, dtype, &[cut, index.dim], &all[..cut * index.dim]),
                    upload(
                        backend,
                        dtype,
                        &[blocks - cut, index.dim],
                        &all[cut * index.dim..],
                    ),
                ],
                _ => vec![upload(backend, dtype, &[blocks, index.dim], &all)],
            }
        })
        .collect();
    let sequences: Vec<IndexedRows<'_, B>> = (steps.iter().zip(&keys))
        .map(|(s, buffers)| {
            let blocks = (s.start + s.rows) / index.block + 3;
            let mut edges: Vec<usize> = s.cuts.to_vec();
            edges.insert(0, 0);
            edges.push(blocks);
            let pooled = edges
                .windows(2)
                .map(|edge| {
                    let (buffer, base) = match (s.apart, buffers.len()) {
                        (true, 2) if edge[0] >= s.cuts[0] => (&buffers[1], s.cuts[0]),
                        _ => (&buffers[0], 0),
                    };
                    CacheRows {
                        buffer,
                        start: edge[0] - base,
                        rows: edge[1] - edge[0],
                    }
                })
                .collect();
            IndexedRows {
                span: Span {
                    start: s.start,
                    rows: s.rows,
                },
                pooled: vec![pooled],
            }
        })
        .collect();
    let queue = backend.new_queue().unwrap();
    let mut batch = queue.batch();
    let out = pick_places(backend, &mut batch, dtype, index, &queries, &sequences).unwrap();
    queue.commit(batch).wait_host().unwrap();
    assert_eq!(rows, out.bytes().len() / 4 / index.picks().max(1));
    let bytes = out.bytes();
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| u32::from_le_bytes(*word))
        .collect()
}

trait Readable {
    fn bytes(&self) -> Vec<u8>;
}

impl Readable for rheon_backend_metal::Buffer {
    fn bytes(&self) -> Vec<u8> {
        self.to_bytes()
    }
}

impl Readable for rheon_backend_cpu::Buffer {
    fn bytes(&self) -> Vec<u8> {
        self.to_bytes()
    }
}

#[test]
fn picks_equal_the_cpus() {
    let (metal, cpu) = (Backend::new().unwrap(), Cpu::new());
    let indexes = [
        PooledIndex {
            heads: 4,
            dim: 128,
            topk: 32,
            block: 4,
            tail: true,
        },
        PooledIndex {
            heads: 3,
            dim: 40,
            topk: 24,
            block: 3,
            tail: false,
        },
        PooledIndex {
            heads: 1,
            dim: 300,
            topk: 4096,
            block: 4,
            tail: true,
        },
        PooledIndex {
            heads: 2,
            dim: 64,
            topk: 0,
            block: 4,
            tail: true,
        },
        // The checkpoint's, and the dense default.
        PooledIndex {
            heads: 4,
            dim: 128,
            topk: 2048,
            block: 4,
            tail: true,
        },
        PooledIndex {
            heads: 16,
            dim: 256,
            topk: 2048,
            block: 4,
            tail: true,
        },
    ];
    for (at, index) in indexes.iter().enumerate() {
        for dtype in [DType::F32, DType::BF16] {
            let got = picks(&metal, index, dtype, &STEPS);
            let want = picks(&cpu, index, dtype, &STEPS);
            rheon_testing::recorded!().check(&format!("picks_{at}_{dtype:?}"), &runs(&want));
            let rows = got.chunks(index.picks()).zip(want.chunks(index.picks()));
            for (row, (got, want)) in rows.enumerate() {
                assert_eq!(got, want, "{index:?}, {dtype:?}, row {row}");
            }
        }
    }
}

/// The picks of one row at `place` whose queries are all `query`, of blocks whose pooled keys are `key(block)` in their first channel
/// and zero elsewhere: exact scores, ties as the keys tie.
fn exact_picks<B: BackendTrait + RectifiedScores + PickBest + ExpandBlocks + CopyRows>(
    backend: &B,
    index: &PooledIndex,
    place: usize,
    key: impl Fn(usize) -> f32,
) -> Vec<u32>
where
    B::Buffer: Readable,
{
    let dtype = DType::F32;
    let mut query = vec![0.0; index.heads * index.dim];
    for head in 0..index.heads {
        query[head * index.dim] = 1.0;
    }
    let queries = upload(backend, dtype, &[1, query.len()], &query);
    let blocks = (place + 1) / index.block;
    let keys: Vec<f32> = (0..blocks)
        .flat_map(|b| (0..index.dim).map(move |d| (b, d)))
        .map(|(b, d)| if d == 0 { key(b) } else { 0.0 })
        .collect();
    let keys = upload(backend, dtype, &[blocks, index.dim], &keys);
    let sequences = [IndexedRows {
        span: Span {
            start: place,
            rows: 1,
        },
        pooled: vec![vec![CacheRows {
            buffer: &keys,
            start: 0,
            rows: blocks,
        }]],
    }];
    let queue = backend.new_queue().unwrap();
    let mut batch = queue.batch();
    let out = pick_places(backend, &mut batch, dtype, index, &queries, &sequences).unwrap();
    queue.commit(batch).wait_host().unwrap();
    out.bytes()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| u32::from_le_bytes(*w))
        .collect()
}

#[test]
fn ties_nan_and_zeros_are_ranked_as_the_cpu_ranks_them() {
    let index = PooledIndex {
        heads: 2,
        dim: 8,
        topk: 256,
        block: 4,
        tail: true,
    };
    let (cpu, metal) = (Cpu::new(), Backend::new().unwrap());
    // Ten thousand blocks: a few best ones across the first 4,096, then ties at the cut everywhere, NaN, and both zeros. Rows that see
    // few blocks are ranked by counting, the others by a threshold: both the same.
    let pattern = [3.0, 1.0, 0.0, -1.0, 2.0, f32::NAN, 3.0, -0.0];
    let many = |b: usize| {
        if (4090..4100).contains(&b) {
            5.0
        } else {
            pattern[b % pattern.len()]
        }
    };
    // Few positive scores: in the small row the cut is at zero, whose ties are taken lowest first, NaN never. (Raw scores, both zeros
    // and kept NaN are the unit test's in `src/index.rs`.)
    let few = |b: usize| {
        if b.is_multiple_of(15) {
            1.0
        } else {
            [0.0, -0.0, f32::NAN, -2.0][b % 4]
        }
    };
    for (name, place, key) in [
        ("many", 40_003, &many as &dyn Fn(usize) -> f32),
        ("few", 12_003, &few),
        ("few, counted", 1_203, &few),
    ] {
        let got = exact_picks(&metal, &index, place, key);
        let want = exact_picks(&cpu, &index, place, key);
        let file = name.replace(", ", "_");
        rheon_testing::recorded!().check(&format!("ranked_{file}"), &runs(&want));
        assert_eq!(got, want, "{name}");
    }
}

/// The picks of one sequence's rows from `start`, of `bf16` `queries` and pooled `keys`, through the mixer's function.
fn chosen<B: BackendTrait + RectifiedScores + PickBest + ExpandBlocks + CopyRows>(
    backend: &B,
    index: &PooledIndex,
    start: usize,
    (queries, keys): (&[f32], &[f32]),
) -> Vec<u32>
where
    B::Buffer: Readable,
{
    let rows = queries.len() / (index.heads * index.dim);
    let blocks = keys.len() / index.dim;
    let asked = upload(
        backend,
        DType::BF16,
        &[rows, index.heads * index.dim],
        queries,
    );
    let pooled = upload(backend, DType::BF16, &[blocks, index.dim], keys);
    let sequences = [IndexedRows {
        span: Span { start, rows },
        pooled: vec![vec![CacheRows {
            buffer: &pooled,
            start: 0,
            rows: blocks,
        }]],
    }];
    let queue = backend.new_queue().unwrap();
    let mut batch = queue.batch();
    let out = pick_places(backend, &mut batch, DType::BF16, index, &asked, &sequences).unwrap();
    queue.commit(batch).wait_host().unwrap();
    let bytes = out.bytes();
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| u32::from_le_bytes(*w))
        .collect()
}

/// A step whose later rows rank and earlier ones don't, its `bf16` queries 6 bytes wide, each ranking row choosing another block by
/// its own query: the CPU's picks, and the blocks the queries choose. Then 70 rows that rank, in two groups: the CPU's.
#[test]
fn rows_that_rank_after_rows_that_dont_pick_as_the_cpu_picks() {
    let index = PooledIndex {
        heads: 1,
        dim: 3,
        topk: 2,
        block: 2,
        tail: true,
    };
    let unit = |c: usize| (0..3).map(move |i| if i == c { 1.0 } else { 0.0 });
    // Block `b`'s key is one in channel `b`. Places 2 to 5 see 1, 2, 2 and 3 blocks and keep 1: 3, 4 and 5 rank, choosing blocks 1,
    // 0 and 2 by their queries.
    let keys: Vec<f32> = (0..3).flat_map(unit).collect();
    let queries: Vec<f32> = [0, 1, 0, 2].into_iter().flat_map(unit).collect();
    let got = chosen(&Backend::new().unwrap(), &index, 2, (&queries, &keys));
    let want = chosen(&Cpu::new(), &index, 2, (&queries, &keys));
    assert_eq!(got, want);
    let u = UNPICKED;
    assert_eq!(want, [0, 1, 2, 2, 3, u, 0, 1, 4, 4, 5, u]);
    // Many rows that rank, in two groups.
    let steps = [Step {
        start: 10,
        rows: 70,
        cuts: &[],
        apart: false,
    }];
    let many = PooledIndex { topk: 4, ..index };
    let got = picks(&Backend::new().unwrap(), &many, DType::BF16, &steps);
    let want = picks(&Cpu::new(), &many, DType::BF16, &steps);
    assert_eq!(got, want);
}

/// Scores of its own blocks, the same for every row, with places past a row's count left to `garbage`: NaN, +∞ and large values, as an
/// unwritten buffer may hold.
struct Padded {
    scores: Vec<f32>,
}

impl Padded {
    const GARBAGE: [f32; 3] = [f32::NAN, f32::INFINITY, 1e30];
}

impl<B: CopyRows> BlockScorer<B> for Padded {
    fn held(&self, pooled: &[Vec<CacheRows<'_, B>>]) -> rheon_core::Result<usize> {
        Ok(pooled[0].iter().map(|part| part.rows).sum())
    }

    fn score_blocks(
        &self,
        b: &B,
        batch: &mut B::Batch,
        rows: Range<usize>,
        _: &[Vec<CacheRows<'_, B>>],
        counts: &[usize],
        places: usize,
        out: &mut B::Buffer,
    ) -> rheon_core::Result<()> {
        let score = |count: usize, p: usize| {
            if p < count {
                self.scores[p]
            } else {
                Self::GARBAGE[p % 3]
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

/// A scorer that leaves what is past each row's count unscored, with garbage there: the picks of every row by score and by place, in
/// groups of rows of more places than are ranked together, are the CPU's.
#[test]
fn places_past_a_rows_count_are_never_picked() {
    let (metal, cpu) = (Backend::new().unwrap(), Cpu::new());
    let index = PooledIndex {
        heads: 1,
        dim: 1,
        topk: 8,
        block: 1,
        tail: true,
    };
    let rows = 2200;
    #[expect(clippy::cast_precision_loss, reason = "small numbers")]
    let scorer = Padded {
        scores: (0..rows).map(|b| ((7 * b) % 13) as f32).collect(),
    };
    for order in [BlockOrder::ByScore, BlockOrder::ByPlace] {
        let got = best_of(&metal, &index, &scorer, order, rows);
        let want = best_of(&cpu, &index, &scorer, order, rows);
        assert!(!got.contains(&UNPICKED), "{order:?}");
        assert_eq!(got, want, "{order:?}");
    }
}

/// The ids by [`best_blocks`] of `scorer` and [`Best`] in `order`, of one sequence of `rows` rows from place 0.
fn best_of<B: BackendTrait + PickBest + CopyRows>(
    backend: &B,
    index: &PooledIndex,
    scorer: &Padded,
    order: BlockOrder,
    rows: usize,
) -> Vec<u32>
where
    B::Buffer: Readable,
{
    let pooled = backend.alloc(&index.keys(DType::F32, rows)).unwrap();
    let sequences = [IndexedRows {
        span: Span { start: 0, rows },
        pooled: vec![vec![CacheRows {
            buffer: &pooled,
            start: 0,
            rows,
        }]],
    }];
    let queue = backend.new_queue().unwrap();
    let mut batch = queue.batch();
    let selector = Best(order);
    let ids = best_blocks(backend, &mut batch, index, (scorer, &selector), &sequences).unwrap();
    queue.commit(batch).wait_host().unwrap();
    let bytes = ids.unwrap().bytes();
    let words = bytes.as_chunks::<4>().0.iter();
    words.map(|w| u32::from_le_bytes(*w)).collect()
}
