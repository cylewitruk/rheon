//! An index of pooled keys against the CPU's. Values are on a grid whose products and sums are exact in `f32`, so that any order of
//! adding gives the same scores, ties included, and the picks have to be the same.

#![cfg(target_os = "macos")]

use rheon_backend_cpu::Backend as Cpu;
use rheon_backend_metal::Backend;
use rheon_core::{
    Backend as BackendTrait, CacheRows, Completion as _, DType, Queue as _, TensorDesc, TensorView,
};
use rheon_layers_attn::{PickBlocks, PooledIndex, PooledRows};
use rows::bytes;

mod rows;

/// Values in eighths from -2 to 2, some of them repeating, so that blocks tie.
fn values(count: usize, seed: usize) -> Vec<f32> {
    let mixed = (0..count).map(|i| (seed * 31 + i * 17 + (i / 5) * 3) % 33);
    mixed
        .map(|v| (f32::from(u8::try_from(v).unwrap()) - 16.0) / 8.0)
        .collect()
}

fn upload<B: BackendTrait>(
    backend: &B,
    dtype: DType,
    shape: &[usize],
    values: &[f32],
) -> B::Buffer {
    let bytes = bytes(dtype, values);
    backend
        .upload(&TensorView::new(TensorDesc::new(dtype, shape), &bytes).unwrap())
        .unwrap()
}

/// A sequence's step: its first place and rows, and how its pooled keys are cut into segments of one buffer, or two.
struct Step {
    start: usize,
    rows: usize,
    cuts: &'static [usize],
    apart: bool,
}

const STEPS: [Step; 6] = [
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
];

fn picks<B: BackendTrait + PickBlocks>(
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
    let sequences: Vec<PooledRows<'_, B>> = (steps.iter().zip(&keys))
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
            PooledRows {
                start: s.start,
                rows: s.rows,
                pooled,
            }
        })
        .collect();
    let mut out = backend
        .alloc(&TensorDesc::new(DType::U32, [rows, index.picks()]))
        .unwrap();
    let queue = backend.new_queue().unwrap();
    let mut batch = queue.batch();
    backend
        .pick_blocks(&mut batch, dtype, index, &queries, &sequences, &mut out)
        .unwrap();
    queue.commit(batch).wait_host().unwrap();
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
    ];
    for index in indexes {
        for dtype in [DType::F32, DType::BF16] {
            let got = picks(&metal, &index, dtype, &STEPS);
            let want = picks(&cpu, &index, dtype, &STEPS);
            let rows = got.chunks(index.picks()).zip(want.chunks(index.picks()));
            for (row, (got, want)) in rows.enumerate() {
                assert_eq!(got, want, "{index:?}, {dtype:?}, row {row}");
            }
        }
    }
}

/// The picks of one row at `place` whose queries are all `query`, of blocks whose pooled keys are `key(block)` in their first channel
/// and zero elsewhere: exact scores, ties as the keys tie.
fn exact_picks<B: BackendTrait + PickBlocks>(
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
    let sequences = [PooledRows {
        start: place,
        rows: 1,
        pooled: vec![CacheRows {
            buffer: &keys,
            start: 0,
            rows: blocks,
        }],
    }];
    let mut out = backend
        .alloc(&TensorDesc::new(DType::U32, [1, index.picks()]))
        .unwrap();
    let queue = backend.new_queue().unwrap();
    let mut batch = queue.batch();
    backend
        .pick_blocks(&mut batch, dtype, index, &queries, &sequences, &mut out)
        .unwrap();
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
        assert_eq!(got, want, "{name}");
    }
}
