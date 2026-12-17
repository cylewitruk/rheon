//! The whole latent-attention op's intermediates, on the CPU and on Metal, as recorded before its parts move into shared ops: each
//! part's inputs (latent and index queries, index head weights before they are scaled, and the step's latents) and outputs (index
//! keys, gates, pooled keys, each row's block scores and picks in order, what each head reads, and the output). Its cases are where
//! the parts' arithmetic changes: rows about `topk`, a block completed over two steps, index heads about 8 and 32, 64 and 65 ranked
//! rows, segmented caches of several sequences, a replay's mixed rounding with rounded products, narrow `bf16` index keys, and rows
//! that cross 128 blocks. The CPU's hold anywhere; Metal's on the kind of GPU they were recorded on. Shared parts fed the captured inputs
//! give the captured outputs: scores, picks and reads.

use std::{collections::BTreeMap, iter, slice};

use rheon_arch_glm5::mixers::{LatentParts, latent_by_parts};
use rheon_backend_cpu::Backend as Cpu;
use rheon_core::{
    Backend, CacheRows, Completion as _, DType, DenseMatrix,
    Profile::{self, Native, Replay},
    Queue as _, ReadBack, TensorDesc, TensorView,
    WeightArithmetic::Rounded,
};
use rheon_layers::{
    attn::{
        AttendParams, AttendPicked, BlockOrder, CaptureLatent, Chunk, Combining, ExpandBlocks,
        IndexScores, IndexState, IndexWeights, KeyedRows, LatentArithmetic, LatentAttention,
        LatentCapture, LatentParams, LatentState, LatentWeights, PickBest, PickOrder, PickedReads,
        PickedSource, PooledIndex,
        Rounding::{self, Once, Staged},
        ScoredRows, Span, UNPICKED, Weighting,
    },
    base::CopyRows,
};
use rheon_mixers::{Best, IndexedRows, Weighted, best_blocks};
use rheon_quant_mlx::{Affine, AffineParams, AffineTensors};
use rheon_testing::{device, recorded::same_tensors, values};
use rheon_weights_safetensors::{Safetensors, write};

/// What runs the layer, whole and keeping what it computes on its way, or by parts, and reads its buffers back.
trait Runs: CaptureLatent<Affine> + LatentParts<Affine> + ReadBack {}

impl<B: CaptureLatent<Affine> + LatentParts<Affine> + ReadBack> Runs for B {}

/// How a step runs the layer.
#[derive(Clone, Copy, PartialEq, Eq)]
enum How {
    /// The whole op.
    Whole,
    /// The whole op, keeping what it computes on its way.
    Captured,
    /// By parts.
    ByParts,
}

/// Widths of every case's layer: its rows, the query's rank, a head's query and value, and a latent; and its heads.
const HIDDEN: usize = 32;
const RANK: usize = 32;
const QUERY: usize = 8;
const VALUE: usize = 16;
const LATENT: usize = 32;
const HEADS: usize = 2;

/// Rows of a prompt chunk up to which GLM-5 keeps a decode step's arithmetic.
const DECODE_ROWS: usize = 16;

/// One sequence's rows of a step, in chunks of a number of rows and where they round in a replay.
type Rows = &'static [(usize, Rounding)];

/// A layer and the steps it runs.
struct Case {
    name: &'static str,
    dtype: DType,
    index: PooledIndex,
    /// Whether its matrices are in 4 bits, but the gate's, and which steps of a replay round some products' weights.
    limits: Limits,
    /// Each sequence's positions before the first step, made up.
    held: &'static [usize],
    /// Each step's rows of each sequence.
    steps: &'static [&'static [Rows]],
    /// How many segments each sequence's cache is in.
    segments: usize,
}

impl Case {
    /// The profiles it runs in.
    fn profiles(&self) -> &'static [Profile] {
        if self.limits == Limits::None {
            &[Native, Replay]
        } else {
            &[Replay]
        }
    }

    fn params(&self) -> LatentParams {
        LatentParams {
            dtype: self.dtype,
            hidden: HIDDEN,
            heads: HEADS,
            query: QUERY,
            value: VALUE,
            latent: LATENT,
            norm_eps: 1e-5,
            index: Some(self.index),
        }
    }

    /// Which weights each product of a step of `rows` rows uses in `profile`.
    fn arithmetic(&self, profile: Profile, rows: usize) -> LatentArithmetic {
        let plain = LatentArithmetic {
            profile,
            ..LatentArithmetic::default()
        };
        let rounds = match self.limits {
            Limits::None => false,
            Limits::Every => true,
            Limits::Long => rows > DECODE_ROWS,
        };
        if !rounds {
            return plain;
        }
        // Of each kind of product, some round their weights and some don't.
        LatentArithmetic {
            q_a: Rounded,
            q_b: Rounded,
            kv_a: Rounded,
            keys: Rounded,
            values: Rounded,
            query: Rounded,
            weight: Rounded,
            ..plain
        }
    }

    /// A number from its name and `at`.
    fn seed(&self, at: u64) -> u64 {
        let name = self.name.bytes().map(u64::from);
        name.fold(at, |seed, b| seed.wrapping_mul(131).wrapping_add(b))
    }

    /// `count` made-up values of `at`, within `most`.
    fn values(&self, count: usize, at: u64, most: f32) -> Vec<f32> {
        let values = values::hashed(count, self.seed(at));
        values.into_iter().map(|v| v * most / 4.0).collect()
    }
}

/// Whether a case's matrices are in 4 bits, but the gate's, and which steps of a replay round some products' weights.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Limits {
    /// Its matrices are as they are, and no product rounds its weights.
    None,
    /// Every step rounds them.
    Every,
    /// As GLM-5 rounds them: in a step of a prompt chunk longer than a decode step's.
    Long,
}

/// An index of `heads` heads `dim` wide, which keeps `topk` keys in blocks of `block`, and reads a row's unfinished block.
const fn index(heads: usize, dim: usize, topk: usize, block: usize) -> PooledIndex {
    PooledIndex {
        heads,
        dim,
        topk,
        block,
        tail: true,
    }
}

/// Rows about `topk` (8): 7, 8, 9 and 12 positions, a block completed over two steps, and a decoded row.
const ABOUT_TOPK: &[&[Rows]] = &[
    &[&[(3, Staged), (4, Once), (3, Staged)]],
    &[&[(3, Once)]],
    &[&[(1, Staged)]],
];

/// GLM-5's own schedule of a replay, as its latent mixer chunks a step: a short prompt's rows a chunk each, in stages up to `topk` (8)
/// positions and once from there; then a decoded row.
const SHORT_PROMPT: &[&[Rows]] = &[
    &[&[
        (1, Staged),
        (1, Staged),
        (1, Staged),
        (1, Staged),
        (1, Staged),
        (1, Staged),
        (1, Staged),
        (1, Staged),
        (1, Once),
        (1, Once),
        (1, Once),
        (1, Once),
    ]],
    &[&[(1, Once)]],
];

/// GLM-5's own schedule of a replay of a prompt longer than 16 rows: all of it in stages; then a decoded row.
const LONG_PROMPT: &[&[Rows]] = &[&[&[(20, Staged)]], &[&[(1, Once)]]];

/// A prompt whose rows from the ninth on rank their blocks, and a decoded row.
const fn prompt(rows: usize) -> &'static [&'static [Rows]] {
    match rows {
        12 => &[&[&[(6, Once), (6, Staged)]], &[&[(1, Once)]]],
        72 => &[&[&[(72, Once)]]],
        73 => &[&[&[(73, Once)]]],
        _ => panic!("a prompt of another length"),
    }
}

/// Every case.
fn cases() -> Vec<Case> {
    let plain = |name, dtype, index, steps| Case {
        name,
        dtype,
        index,
        limits: Limits::None,
        held: &[0],
        steps,
        segments: 1,
    };
    let mut cases = vec![
        plain("topk_bf16", DType::BF16, index(8, 16, 8, 4), ABOUT_TOPK),
        plain("topk_f32", DType::F32, index(8, 16, 8, 4), ABOUT_TOPK),
    ];
    for (name, heads) in [
        ("heads_8", 8),
        ("heads_9", 9),
        ("heads_31", 31),
        ("heads_32", 32),
        ("heads_33", 33),
    ] {
        cases.push(plain(name, DType::BF16, index(heads, 16, 8, 4), prompt(12)));
    }
    cases.extend([
        plain("ranked_64", DType::BF16, index(8, 16, 8, 4), prompt(72)),
        plain("ranked_65", DType::BF16, index(8, 16, 8, 4), prompt(73)),
        // One index head, whose term is `-0` where its weight is below zero and its product isn't above.
        plain("one_head", DType::BF16, index(1, 16, 8, 4), prompt(12)),
        plain("width_5", DType::BF16, index(8, 5, 8, 4), prompt(12)),
        plain("width_1", DType::BF16, index(8, 1, 8, 4), prompt(12)),
        Case {
            held: &[9, 0, 21],
            segments: 3,
            ..plain(
                "sequences",
                DType::BF16,
                index(8, 16, 8, 4),
                &[
                    &[&[(2, Once)], &[(5, Staged)], &[(1, Once)]],
                    &[&[(1, Staged)], &[(1, Once)], &[(3, Once)]],
                ],
            )
        },
        Case {
            limits: Limits::Every,
            ..plain(
                "limits",
                DType::BF16,
                index(8, 16, 8, 4),
                &[&[&[(3, Staged), (5, Once), (4, Staged)]], &[&[(1, Staged)]]],
            )
        },
        // As GLM-5 schedules a replay's rows, with and without limits.
        plain(
            "short_prompt",
            DType::BF16,
            index(8, 16, 8, 4),
            SHORT_PROMPT,
        ),
        Case {
            limits: Limits::Long,
            ..plain("long_prompt", DType::BF16, index(8, 16, 8, 4), LONG_PROMPT)
        },
        // Picks of single positions, as DeepSeek's sparse attention picks: rows of 2,101 and 2,102 positions, 2,048 picks.
        Case {
            held: &[2100],
            ..plain(
                "tokens",
                DType::BF16,
                index(8, 16, 2048, 1),
                &[&[&[(2, Once)]]],
            )
        },
        // Rows of 2,061 to 2,068 positions, in one call: 128 blocks, then 129.
        Case {
            held: &[2060],
            ..plain(
                "crossing",
                DType::BF16,
                index(32, 128, 64, 16),
                &[&[&[(4, Once), (4, Staged)]]],
            )
        },
    ]);
    cases
}

/// The layer of a case, on a backend.
struct Layer<B: Runs> {
    params: LatentParams,
    weights: LatentWeights<B::Matrix, B>,
}

impl<B: Runs> Layer<B> {
    /// Made-up weights; matrices in 4 bits, but the gate's, if the case has limits.
    fn new(b: &B, case: &Case) -> Self {
        let (q, index) = (case.limits != Limits::None, case.index);
        let mut made = 0;
        let mut matrix = |rows: usize, cols: usize, quantized: bool| {
            made += 1;
            let values = case.values(rows * cols, made, 1.0);
            matrix(b, case.dtype, &values, [rows, cols], quantized)
        };
        let q_a = matrix(RANK, HIDDEN, q);
        let q_b = matrix(HEADS * QUERY, RANK, q);
        let kv_a = matrix(LATENT, HIDDEN, q);
        let keys = (0..HEADS).map(|_| matrix(QUERY, LATENT, q)).collect();
        let values = (0..HEADS).map(|_| matrix(VALUE, LATENT, q)).collect();
        let o = matrix(HIDDEN, HEADS * VALUE, q);
        let index_weights = IndexWeights {
            query: matrix(index.heads * index.dim, RANK, q),
            key: matrix(index.dim, HIDDEN, q),
            weight: matrix(index.heads, HIDDEN, q),
            // GLM-5's gate isn't quantized.
            gate: matrix(index.dim, HIDDEN, false),
            key_norm: f32s(b, &case.values(index.dim, 101, 2.0)),
            key_bias: f32s(b, &case.values(index.dim, 102, 0.5)),
            offsets: f32s(b, &case.values(index.block * index.dim, 103, 1.0)),
        };
        let weights = LatentWeights {
            q_a,
            q_norm: f32s(b, &case.values(RANK, 104, 2.0)),
            q_b,
            kv_a,
            kv_norm: f32s(b, &case.values(LATENT, 105, 2.0)),
            keys,
            values,
            o,
            index: Some(index_weights),
        };
        Self {
            params: case.params(),
            weights,
        }
    }
}

/// A matrix of `values` of `dtype`, `[rows, cols]`; MLX's 4 bits in groups of 32 if `quantized`.
fn matrix<B: Runs>(
    b: &B,
    dtype: DType,
    values: &[f32],
    [rows, cols]: [usize; 2],
    quantized: bool,
) -> B::Matrix {
    let view = |dtype, shape: [usize; 2], bytes| {
        TensorView::new(TensorDesc::new(dtype, shape), bytes).unwrap()
    };
    if !quantized {
        let bytes = values::bytes(dtype, values);
        let dense = DenseMatrix::new(view(dtype, [rows, cols], &bytes)).unwrap();
        return b.matrix(&AffineTensors::Dense(dense.into())).unwrap();
    }
    let params = AffineParams::new(4, 32).unwrap();
    let q = params.quantize(values, cols).unwrap();
    let words: Vec<u8> = q.weight.iter().flat_map(|w| w.to_le_bytes()).collect();
    let [scales, biases] = [&q.scales, &q.biases]
        .map(|of| -> Vec<u8> { of.iter().flat_map(|v| v.to_le_bytes()).collect() });
    let groups = [rows, cols / 32];
    let tensors = AffineTensors::Quantized {
        shape: [rows, cols],
        weight: view(DType::U32, [rows, cols / 8], &words),
        scales: view(DType::BF16, groups, &scales),
        biases: view(DType::BF16, groups, &biases),
        params,
    };
    b.matrix(&tensors).unwrap()
}

/// A buffer of `values` as `f32`.
fn f32s<B: Backend>(b: &B, values: &[f32]) -> B::Buffer {
    device::upload(b, DType::F32, values)
}

/// A sequence's cache: its latents, index keys, gates and pooled keys, each the bytes of its rows in order.
#[derive(Clone, Default)]
struct Cache([Vec<u8>; 4]);

impl Cache {
    /// `n` positions of made-up rows.
    fn made(case: &Case, sequence: usize, n: usize) -> Self {
        let index = case.index;
        let rows = [
            n * LATENT,
            n * index.dim,
            n * index.dim,
            n / index.block * index.dim,
        ];
        let mut part = 0;
        Self(rows.map(|count| {
            part += 1;
            let at = 1000 + 10 * sequence as u64 + part;
            values::bytes(case.dtype, &case.values(count, at, 2.0))
        }))
    }
}

/// `bytes`, rows of `row` bytes, in `segments` buffers, each with a row of other bytes before and after it; and each one's rows.
fn segmented<B: Backend>(b: &B, bytes: &[u8], row: usize, segments: usize) -> Segments<B> {
    let rows = bytes.len() / row;
    if rows == 0 {
        return Vec::new();
    }
    let per = rows.div_ceil(segments);
    let around = [vec![0x55; row], vec![0xaa; row]];
    let parts = bytes.chunks(per * row).map(|part| {
        let all = [&around[0][..], part, &around[1]].concat();
        (device::upload_bytes(b, &all), part.len() / row)
    });
    parts.collect()
}

/// Buffers of a cache's rows, and how many each holds.
type Segments<B> = Vec<(<B as Backend>::Buffer, usize)>;

/// The rows of `parts`, each from the second of its buffer's.
fn rows_of<B: Backend>(parts: &[(B::Buffer, usize)]) -> Vec<CacheRows<'_, B>> {
    let rows = parts.iter().map(|(buffer, rows)| CacheRows {
        buffer,
        start: 1,
        rows: *rows,
    });
    rows.collect()
}

/// Named tensors: a type, a shape and bytes each.
type Tensors = BTreeMap<String, (TensorDesc, Vec<u8>)>;

/// What a step wrote: its output, and each sequence's latents, index keys, gates and pooled keys.
#[derive(PartialEq)]
struct Wrote {
    out: Vec<u8>,
    next: Vec<[Vec<u8>; 4]>,
}

/// A step's layer and arithmetic, and its sequences' caches and chunks.
struct Step<'a, B: Runs> {
    case: &'a Case,
    layer: &'a Layer<B>,
    arithmetic: LatentArithmetic,
    caches: &'a [Cache],
    chunks: &'a [Vec<Chunk>],
    /// Its rows, those of each sequence after the last's.
    x: &'a [f32],
}

impl<B: Runs> Step<'_, B> {
    /// Each sequence's positions before the step.
    fn starts(&self) -> Vec<usize> {
        let size = self.case.dtype.size_bytes();
        let starts = self
            .caches
            .iter()
            .map(|cache| cache.0[0].len() / (LATENT * size));
        starts.collect()
    }

    /// Each sequence's rows of the step.
    fn counts(&self) -> Vec<usize> {
        let counts = self
            .chunks
            .iter()
            .map(|chunks| chunks.iter().map(|chunk| chunk.rows).sum());
        counts.collect()
    }

    /// Encodes the layer on `x` as `how` says, and returns what keeps what it computes on its way if captured.
    fn encode(
        &self,
        b: &B,
        how: How,
        batch: &mut B::Batch,
        x: &B::Buffer,
        states: &mut [LatentState<'_, B>],
        out: &mut B::Buffer,
    ) -> Option<<B as CaptureLatent<Affine>>::Capturing> {
        let (params, weights, arithmetic) =
            (&self.layer.params, &self.layer.weights, &self.arithmetic);
        match how {
            How::Captured => {
                let capturing =
                    b.capture_latent_attention(batch, params, weights, arithmetic, x, states, out);
                return Some(capturing.unwrap());
            }
            How::Whole => LatentAttention::<Affine>::latent_attention(
                b, batch, params, weights, arithmetic, x, states, out,
            ),
            How::ByParts => {
                latent_by_parts::<_, Affine>(b, batch, params, weights, arithmetic, x, states, out)
            }
        }
        .unwrap();
        None
    }

    /// Runs the step on `b` as `how` says, each sequence's cache in segments, and returns what it wrote, and what it computed on its way
    /// if captured.
    fn run(&self, b: &B, how: How) -> (Wrote, Option<LatentCapture>) {
        let (case, params) = (self.case, &self.layer.params);
        let (dtype, index) = (case.dtype, case.index);
        let size = dtype.size_bytes();
        let widths = [LATENT, index.dim, index.dim, index.dim];
        let counts = self.counts();
        let completed: Vec<usize> = (self.starts().into_iter().zip(&counts))
            .map(|(start, &rows)| index.completed(start, rows))
            .collect();

        // Each sequence's cache in segments, and room for what the step writes, full of other bytes.
        let held: Vec<[Segments<B>; 4]> = (self.caches.iter())
            .map(|cache| {
                let mut part = 0;
                cache.0.each_ref().map(|bytes| {
                    let row = widths[part] * size;
                    part += 1;
                    segmented(b, bytes, row, case.segments)
                })
            })
            .collect();
        let rows: Vec<[usize; 4]> = (counts.iter().zip(&completed))
            .map(|(&rows, &completed)| [rows, rows, rows, completed])
            .collect();
        let mut next: Vec<[B::Buffer; 4]> = (rows.iter())
            .map(|rows| {
                let mut part = 0;
                rows.map(|rows| {
                    let bytes = vec![0x77; rows.max(1) * widths[part] * size];
                    part += 1;
                    device::upload_bytes(b, &bytes)
                })
            })
            .collect();
        let mut states: Vec<LatentState<'_, B>> = (next.iter_mut().enumerate())
            .map(|(sequence, [latents, keys, gates, pooled])| {
                let [held_latents, held_keys, held_gates, held_pooled] = &held[sequence];
                LatentState {
                    chunks: self.chunks[sequence].clone(),
                    latents: rows_of(held_latents),
                    next_latents: latents,
                    index: Some(IndexState {
                        keys: rows_of(held_keys),
                        gates: rows_of(held_gates),
                        pooled: rows_of(held_pooled),
                        next_keys: keys,
                        next_gates: gates,
                        next_pooled: (completed[sequence] > 0).then_some(pooled),
                    }),
                }
            })
            .collect();
        let x = device::upload(b, dtype, self.x);
        let mut out = b.alloc(&params.rows(counts.iter().sum())).unwrap();

        let queue = b.new_queue().unwrap();
        let mut batch = queue.batch();
        let capturing = self.encode(b, how, &mut batch, &x, &mut states, &mut out);
        queue.commit(batch).wait_host().unwrap();
        drop(states);

        let next = (next.iter().zip(&rows))
            .map(|(buffers, rows)| {
                let mut part = 0;
                buffers.each_ref().map(|buffer| {
                    let bytes = rows[part] * widths[part] * size;
                    part += 1;
                    b.read_back(buffer).unwrap()[..bytes].to_vec()
                })
            })
            .collect();
        let wrote = Wrote {
            out: b.read_back(&out).unwrap(),
            next,
        };
        (
            wrote,
            capturing.map(|capturing| b.captured(capturing).unwrap()),
        )
    }
}

/// Each sequence's chunks of a step's `rows` in `profile`: all once in *Native*.
fn chunks(rows: &[Rows], profile: Profile) -> Vec<Vec<Chunk>> {
    let chunk = |&(rows, rounding): &(usize, Rounding)| Chunk {
        rows,
        rounding: if profile == Native { Once } else { rounding },
    };
    rows.iter()
        .map(|rows| rows.iter().map(chunk).collect())
        .collect()
}

/// Runs each step of `case` in `profile` on `b`, and adds what each captured and wrote to `tensors`.
fn run<B: Runs>(b: &B, case: &Case, profile: Profile, tensors: &mut Tensors) {
    let layer = Layer::new(b, case);
    let (dtype, index) = (case.dtype, case.index);
    let widths = [LATENT, index.dim, index.dim, index.dim];
    let mut caches: Vec<Cache> = (case.held.iter().enumerate())
        .map(|(sequence, &n)| Cache::made(case, sequence, n))
        .collect();
    let mut ranked = 0;
    for (at, rows) in case.steps.iter().enumerate() {
        let name = |part: &str| format!("{}.{profile:?}.{at}.{part}", case.name);
        let chunks = chunks(rows, profile);
        let total: usize = chunks.iter().flatten().map(|chunk| chunk.rows).sum();
        let step = Step {
            case,
            layer: &layer,
            arithmetic: case.arithmetic(profile, total),
            caches: &caches,
            chunks: &chunks,
            x: &case.values(total * HIDDEN, 2000 + at as u64, 2.0),
        };
        let (wrote, captured) = step.run(b, How::Captured);
        let captured = captured.unwrap();
        // Capturing changes nothing.
        assert!(step.run(b, How::Whole).0 == wrote, "{}", name(""));

        // What the step computed on its way, its rows one after another; values of `T` as `T`.
        let mut add = |part: String, dtype: DType, shape: Vec<usize>, bytes: Vec<u8>| {
            let desc = TensorDesc::new(dtype, shape);
            assert_eq!(desc.byte_len(), bytes.len(), "{part}");
            tensors.insert(part, (desc, bytes));
        };
        let wide = HEADS * LATENT;
        let typed = [
            ("queries", wide, &captured.queries),
            (
                "index_queries",
                index.heads * index.dim,
                &captured.index_queries,
            ),
            ("weights", index.heads, &captured.weights),
            ("read", wide, &captured.read),
        ];
        for (part, width, values) in typed {
            let bytes = values::bytes(dtype, values);
            add(name(part), dtype, vec![total, width], bytes);
        }
        add(name("out"), dtype, vec![total, HIDDEN], wrote.out);

        // Each ranked row's scores of its blocks, and its picks.
        let positions = (step.starts().into_iter().zip(step.counts()))
            .flat_map(|(start, rows)| start + 1..=start + rows);
        let rows = captured.scores.iter().zip(&captured.blocks);
        assert_eq!(rows.len(), total);
        for (row, (n, (scores, blocks))) in positions.zip(rows).enumerate() {
            let seen = if n > index.topk { n / index.block } else { 0 };
            let picks = (index.topk / index.block).min(seen);
            let shape = [scores.len(), blocks.len()];
            assert_eq!(shape, [seen, picks], "{}, row {row}", name(""));
            if picks > 0 {
                ranked += 1;
                let scores = values::bytes(DType::F32, scores);
                add(
                    name(&format!("scores.{row}")),
                    DType::F32,
                    vec![seen],
                    scores,
                );
                let ids = blocks.iter().flat_map(|id| id.to_le_bytes()).collect();
                add(name(&format!("blocks.{row}")), DType::U32, vec![picks], ids);
            }
        }

        // What each sequence's step wrote, which its cache keeps.
        let parts = ["latents", "keys", "gates", "pooled"];
        for (sequence, (cache, next)) in caches.iter_mut().zip(wrote.next).enumerate() {
            for (part, (held, bytes)) in cache.0.iter_mut().zip(next).enumerate() {
                let rows = bytes.len() / (widths[part] * dtype.size_bytes());
                if rows > 0 {
                    held.extend(&bytes);
                    let name = name(&format!("{sequence}.{}", parts[part]));
                    add(name, dtype, vec![rows, widths[part]], bytes);
                }
            }
        }
    }
    assert!(ranked > 0, "{}: no row ranks its blocks", case.name);
}

/// The bytes of every case's captures in `profile` on `b`, as a safetensors file.
fn captures<B: Runs>(b: &B, profile: Profile) -> Vec<u8> {
    let mut tensors = Tensors::new();
    for case in cases()
        .iter()
        .filter(|case| case.profiles().contains(&profile))
    {
        run(b, case, profile, &mut tensors);
    }
    let views = (tensors.iter()).map(|(name, (desc, bytes))| {
        (name.as_str(), TensorView::new(desc.clone(), bytes).unwrap())
    });
    write(views, &BTreeMap::new()).unwrap()
}

/// Checks captures, `got`, against those recorded as `name`, `want`, tensor by tensor, byte for byte; if `zero`, every recorded block
/// score of `-0` is taken as `+0`. Returns how many were.
fn same(name: &str, got: &[u8], want: &[u8], zero: bool) -> usize {
    let mut aligned = 0;
    let recorded = Safetensors::parse(want).unwrap();
    let tensors: Vec<(String, TensorDesc, Vec<u8>)> = (recorded.names())
        .map(|tensor| {
            let view = recorded.get(tensor).unwrap();
            let mut bytes = view.bytes().to_vec();
            if zero && tensor.contains(".scores.") {
                let scores = values::floats(DType::F32, &bytes).into_iter().map(|w| {
                    let negative = w.to_bits() == (-0.0_f32).to_bits();
                    aligned += usize::from(negative);
                    if negative { 0.0 } else { w }
                });
                bytes = values::bytes(DType::F32, &scores.collect::<Vec<_>>());
            }
            (tensor.to_owned(), view.desc().clone(), bytes)
        })
        .collect();
    let views = (tensors.iter()).map(|(tensor, desc, bytes)| {
        (
            tensor.as_str(),
            TensorView::new(desc.clone(), bytes).unwrap(),
        )
    });
    let want = write(views, &BTreeMap::new()).unwrap();
    same_tensors(name, got, &want, |tensor, _, _| {
        panic!("{name}: {tensor} isn't the bytes recorded, each score of `-0` taken as `+0`");
    });
    aligned
}

/// A step's captured inputs to its index and its read, as the whole op captured them: each sequence's places before the step, its
/// chunks of rows, and its pooled keys and latents through those the step writes; the step's index queries and head weights.
struct Captured {
    /// The case's name, profile and step, before a part's name.
    name: String,
    starts: Vec<usize>,
    rows: Vec<usize>,
    chunks: Vec<Vec<Chunk>>,
    pooled: Vec<Vec<u8>>,
    latents: Vec<Vec<u8>>,
    queries: Vec<u8>,
    weights: Vec<u8>,
}

impl Captured {
    /// Each row's complete blocks, if it ranks them.
    fn seen(&self, index: &PooledIndex) -> Vec<usize> {
        let places = (self.starts.iter().zip(&self.rows))
            .flat_map(|(&start, &rows)| start + 1..=start + rows);
        places
            .map(|n| if n > index.topk { n / index.block } else { 0 })
            .collect()
    }

    /// Each sequence's pooled keys, a row more, so that no buffer is empty.
    fn keys<B: Backend>(&self, b: &B, index: &PooledIndex, dtype: DType) -> Vec<B::Buffer> {
        let row = vec![0; index.dim * dtype.size_bytes()];
        (self.pooled.iter())
            .map(|held| device::upload_bytes(b, &[&held[..], &row].concat()))
            .collect()
    }

    /// The rows of each sequence's `keys`, as [`Self::keys`] made them.
    fn held<'a, B: Backend>(
        &self,
        index: &PooledIndex,
        dtype: DType,
        keys: &'a [B::Buffer],
    ) -> Vec<CacheRows<'a, B>> {
        (keys.iter().zip(&self.pooled))
            .map(|(buffer, held)| CacheRows {
                buffer,
                start: 0,
                rows: held.len() / (index.dim * dtype.size_bytes()),
            })
            .collect()
    }
}

/// Little-endian `u32`s.
fn words(bytes: &[u8]) -> Vec<u32> {
    let words = bytes.as_chunks::<4>().0.iter();
    words.map(|w| u32::from_le_bytes(*w)).collect()
}

/// Visits every step of every case in `profile`, with its captured inputs, and the file `recorded`'s tensors.
fn each_step(
    profile: Profile,
    recorded: &[u8],
    mut visit: impl FnMut(&Case, &Captured, &Safetensors<&[u8]>),
) {
    let recorded = Safetensors::parse(recorded).unwrap();
    for case in cases()
        .iter()
        .filter(|case| case.profiles().contains(&profile))
    {
        let made: Vec<Cache> = (case.held.iter().enumerate())
            .map(|(sequence, &n)| Cache::made(case, sequence, n))
            .collect();
        let mut pooled: Vec<Vec<u8>> = made.iter().map(|cache| cache.0[3].clone()).collect();
        let mut latents: Vec<Vec<u8>> = made.iter().map(|cache| cache.0[0].clone()).collect();
        let mut starts = case.held.to_vec();
        for (at, steps) in case.steps.iter().enumerate() {
            let name = format!("{}.{profile:?}.{at}.", case.name);
            let get = |part: &str| {
                recorded
                    .get(&format!("{name}{part}"))
                    .unwrap()
                    .bytes()
                    .to_vec()
            };
            let rows: Vec<usize> = (steps.iter())
                .map(|chunks| chunks.iter().map(|&(rows, _)| rows).sum())
                .collect();
            for (part, kept) in [("pooled", &mut pooled), ("latents", &mut latents)] {
                for (sequence, held) in kept.iter_mut().enumerate() {
                    if let Some(step) = recorded.get(&format!("{name}{sequence}.{part}")) {
                        held.extend(step.bytes());
                    }
                }
            }
            let chunks = chunks(steps, profile);
            let captured = Captured {
                starts: starts.clone(),
                rows: rows.clone(),
                chunks,
                pooled: pooled.clone(),
                latents: latents.clone(),
                queries: get("index_queries"),
                weights: get("weights"),
                name,
            };
            visit(case, &captured, &recorded);
            for (start, rows) in starts.iter_mut().zip(rows) {
                *start += rows;
            }
        }
    }
}

/// Each ranked row's block scores by [`IndexScores`] alone, as [`PooledIndex::score_params`] sets it, from the captured index queries,
/// head weights and pooled keys of every step of every case in `profile`, all of a step's rows in one call, against those captured
/// in the file `recorded`; if `zero`, each captured score of `-0` is taken as `+0`. Returns how many scores were compared.
fn scores_from_captures<B: IndexScores + ReadBack>(
    b: &B,
    profile: Profile,
    recorded: &[u8],
    zero: bool,
) -> usize {
    let mut compared = 0;
    each_step(profile, recorded, |case, step, recorded| {
        let (dtype, index) = (case.dtype, case.index);
        let get = |part: &str| {
            recorded
                .get(&format!("{}{part}", step.name))
                .unwrap()
                .bytes()
                .to_vec()
        };
        let seen = step.seen(&index);
        let places = seen.iter().copied().max().unwrap_or(0).max(1);
        let total = seen.len();
        let [queries, weights] =
            [&step.queries, &step.weights].map(|bytes| device::upload_bytes(b, bytes));
        let [queries, weights] = [&queries, &weights].map(|buffer| CacheRows {
            buffer,
            start: 0,
            rows: total,
        });
        let keys = step.keys(b, &index, dtype);
        let sequences: Vec<ScoredRows<'_, B>> = (step.rows.iter())
            .zip(step.held(&index, dtype, &keys))
            .map(|(&rows, held)| ScoredRows {
                rows,
                keys: vec![held],
            })
            .collect();
        let params = index.score_params(dtype, profile, places);
        let mut out = b
            .alloc(&TensorDesc::new(DType::F32, [total, places]))
            .unwrap();
        device::run(b, |batch| {
            b.index_scores(
                batch, &params, &queries, &weights, &sequences, &seen, &mut out,
            )
        })
        .unwrap();
        let got = values::floats(DType::F32, &b.read_back(&out).unwrap());

        for (row, &seen) in seen.iter().enumerate().filter(|(_, seen)| **seen > 0) {
            let want = values::floats(DType::F32, &get(&format!("scores.{row}")));
            let want = want.iter().map(|&w| if zero && w == 0.0 { 0.0 } else { w });
            let scored = &got[row * places..][..seen];
            for (place, (got, want)) in scored.iter().zip(want).enumerate() {
                let same = got.to_bits() == want.to_bits() || got.is_nan() && want.is_nan();
                assert!(
                    same,
                    "{}, row {row}, block {place}: {got} for {want}",
                    step.name
                );
            }
            // Past its blocks.
            let past = &got[row * places + seen..(row + 1) * places];
            assert!(past.iter().all(|&v| v == f32::NEG_INFINITY));
            compared += seen;
        }
    });
    compared
}

/// What the whole op picked, by shared parts from its captured inputs: each ranked row's blocks, best first, by `rheon-mixers`'
/// [`best_blocks`] with [`Weighted`] scores as [`PooledIndex::score_params`] sets them and [`Best`] by score; then the places each row
/// reads, by [`ExpandBlocks`] in that order, against the whole op's rule: a ranked row's blocks in order, then its unfinished one; any
/// other row's every place. Every step of every case in `profile`, a step's rows in one call, against the ids captured in the file
/// `recorded`. Returns how many rows ranked.
fn picks_from_captures<B: IndexScores + PickBest + ExpandBlocks + CopyRows + ReadBack>(
    b: &B,
    profile: Profile,
    recorded: &[u8],
) -> usize {
    let mut ranked = 0;
    each_step(profile, recorded, |case, step, recorded| {
        let (dtype, index) = (case.dtype, case.index);
        let total: usize = step.rows.iter().sum();
        let [queries, weights] =
            [&step.queries, &step.weights].map(|bytes| device::upload_bytes(b, bytes));
        let keys = step.keys(b, &index, dtype);
        let held = step.held(&index, dtype, &keys);
        let sequences: Vec<IndexedRows<'_, B>> = (step.starts.iter().zip(&step.rows).zip(held))
            .map(|((&start, &rows), held)| IndexedRows {
                span: Span { start, rows },
                pooled: vec![vec![held]],
            })
            .collect();
        let spans: Vec<Span> = sequences.iter().map(|s| s.span).collect();
        let scorer = Weighted {
            params: index.score_params(dtype, profile, 0),
            queries: &queries,
            weights: &weights,
        };
        let selector = Best(BlockOrder::ByScore);
        let mut places = b
            .alloc(&TensorDesc::new(DType::U32, [total, index.picks()]))
            .unwrap();
        let mut ids = None;
        device::run(b, |batch| {
            ids = best_blocks(b, batch, &index, (&scorer, &selector), &sequences)?;
            b.expand_blocks(
                batch,
                &index,
                BlockOrder::ByScore,
                &spans,
                ids.as_ref(),
                &mut places,
            )
        })
        .unwrap();
        let ids = ids.map(|ids| words(&b.read_back(&ids).unwrap()));
        let places = words(&b.read_back(&places).unwrap());

        // Each ranked row's ids, in order, and each row's places.
        let keep = index.topk / index.block;
        let mut listed = ids.iter().flat_map(|ids| ids.chunks_exact(keep));
        let positions = (step.starts.iter().zip(&step.rows))
            .flat_map(|(&start, &rows)| start + 1..=start + rows);
        for (row, (n, places)) in positions
            .zip(places.chunks_exact(index.picks()))
            .enumerate()
        {
            let ids = recorded.get(&format!("{}blocks.{row}", step.name));
            if let Some(want) = &ids {
                let got = listed.next().unwrap();
                assert_eq!(got, words(want.bytes()), "{}, row {row}", step.name);
                ranked += 1;
            }
            let read = read_places(&index, n, ids.map(|ids| words(ids.bytes())).as_deref());
            let unpicked = iter::repeat_n(UNPICKED, index.picks() - read.len());
            let want: Vec<u32> = read.into_iter().chain(unpicked).collect();
            assert_eq!(places, want, "{}, row {row}", step.name);
        }
        assert!(listed.next().is_none(), "{}", step.name);
    });
    ranked
}

/// The places that the whole op reads of a row with `n` positions, in order: those of its blocks `ids`, best first, and of its unfinished
/// block, if it ranks; else all.
fn read_places(index: &PooledIndex, n: usize, ids: Option<&[u32]>) -> Vec<u32> {
    let place = |p: usize| u32::try_from(p).unwrap();
    let Some(ids) = ids else {
        return (0..place(n)).collect();
    };
    let block = place(index.block);
    let blocks = ids.iter().flat_map(|&id| id * block..(id + 1) * block);
    blocks.chain(place(n - n % index.block)..place(n)).collect()
}

/// What each head read, by [`AttendPicked`] alone from the whole op's captured latent queries, latents and blocks, in segments: each
/// row's places in the whole op's order, best blocks first ([`PickOrder::Blocks`]), weighed [`Weighting::Once`] or, where the row's
/// chunk is staged, [`Weighting::Staged`] with its count of places. A call for each run of a sequence's rows that round alike, or one
/// for a step in *Native*. Every step of every case in `profile`, against what was captured in the file `recorded`. Returns how many
/// rows were compared.
fn reads_from_captures<B: AttendPicked + ReadBack>(
    b: &B,
    profile: Profile,
    recorded: &[u8],
) -> usize {
    let mut compared = 0;
    each_step(profile, recorded, |case, step, recorded| {
        let (dtype, index) = (case.dtype, case.index);
        let get = |part: &str| recorded.get(&format!("{}{part}", step.name));
        let params = AttendParams {
            dtype,
            heads: HEADS,
            key_heads: 1,
            key: LATENT,
            value: LATENT,
            scale: case.params().scale(),
        };
        let total: usize = step.rows.iter().sum();

        // Each row's places, as many as the widest's, and how many it has.
        let positions = (step.starts.iter().zip(&step.rows))
            .flat_map(|(&start, &rows)| start + 1..=start + rows);
        let rows: Vec<Vec<u32>> = (positions.enumerate())
            .map(|(row, n)| {
                let ids = get(&format!("blocks.{row}")).map(|ids| words(ids.bytes()));
                read_places(&index, n, ids.as_deref())
            })
            .collect();
        let lengths: Vec<usize> = rows.iter().map(Vec::len).collect();
        let width = lengths.iter().copied().max().unwrap();
        let picks: Vec<u8> = (rows.iter())
            .flat_map(|row| {
                row.iter()
                    .copied()
                    .chain(iter::repeat(UNPICKED))
                    .take(width)
            })
            .flat_map(u32::to_le_bytes)
            .collect();
        let picks = device::upload_bytes(b, &picks);
        let queries = device::upload_bytes(b, get("queries").unwrap().bytes());
        let latents: Vec<Segments<B>> = (step.latents.iter())
            .map(|held| segmented(b, held, LATENT * dtype.size_bytes(), case.segments))
            .collect();
        let mut out = b
            .alloc(&TensorDesc::new(dtype, [total, HEADS * LATENT]))
            .unwrap();

        let calls = calls(&step.chunks, profile);
        device::run(b, |batch| {
            for (runs, rounding, first) in &calls {
                let sequences: Vec<KeyedRows<'_, B>> = (runs.iter())
                    .map(|&[sequence, row, rows]| KeyedRows {
                        start: step.starts[sequence] + row,
                        rows,
                        first: 0,
                        keys: rows_of(&latents[sequence]),
                        values: rows_of(&latents[sequence]),
                    })
                    .collect();
                let rows: usize = runs.iter().map(|run| run[2]).sum();
                let (weighting, lengths) = match rounding {
                    Once => (Weighting::Once { profile }, None),
                    Staged => (Weighting::Staged, Some(&lengths[*first..first + rows])),
                };
                let combining = Combining {
                    steps: Vec::new(),
                    sink: None,
                    weighting,
                };
                let sources = [PickedSource {
                    sequences: &sequences,
                    reads: PickedReads::Listed {
                        picks: (&picks, width),
                        order: PickOrder::Blocks { block: index.block },
                        lengths,
                    },
                }];
                let queries = CacheRows {
                    buffer: &queries,
                    start: *first,
                    rows,
                };
                b.attend_picked(batch, &params, &combining, &queries, &sources, &mut out)?;
            }
            Ok(())
        })
        .unwrap();
        let got = b.read_back(&out).unwrap();
        let want = get("read").unwrap();
        assert!(
            got == want.bytes(),
            "{}: what each head read isn't the bytes captured",
            step.name
        );
        compared += total;
    });
    compared
}

/// A read's calls of a step's rows, chunks of each sequence's: each call's runs of rows, as each one's sequence, its first row and its
/// rows; how they round; and the call's first row of the step's. A call for each run of a sequence's chunks that round alike; in
/// *Native*, one for all.
fn calls(chunks: &[Vec<Chunk>], profile: Profile) -> Vec<(Vec<[usize; 3]>, Rounding, usize)> {
    let mut calls: Vec<(Vec<[usize; 3]>, Rounding, usize)> = Vec::new();
    let mut at = 0;
    for (sequence, chunks) in chunks.iter().enumerate() {
        let mut row = 0;
        for chunk in chunks.iter().filter(|chunk| chunk.rows > 0) {
            let run = [sequence, row, chunk.rows];
            match calls.last_mut() {
                Some((runs, rounding, _)) if *rounding == chunk.rounding => match runs.last_mut() {
                    Some(last) if last[0] == sequence => last[2] += chunk.rows,
                    _ if profile == Native => runs.push(run),
                    _ => calls.push((vec![run], chunk.rounding, at)),
                },
                _ => calls.push((vec![run], chunk.rounding, at)),
            }
            row += chunk.rows;
            at += chunk.rows;
        }
    }
    calls
}

/// Every step of every case in `profile`, by [`latent_by_parts`] on `b` from the case's made-up caches and what its steps before wrote,
/// against what the whole op wrote, as captured in the file `recorded`: the output, and each sequence's latents, index keys, gates and
/// pooled keys, which it goes on from. Returns how many steps were compared.
fn by_parts_from_captures<B: Runs>(b: &B, profile: Profile, recorded: &[u8]) -> usize {
    let recorded = Safetensors::parse(recorded).unwrap();
    let mut compared = 0;
    for case in cases()
        .iter()
        .filter(|case| case.profiles().contains(&profile))
    {
        let layer = Layer::new(b, case);
        let mut caches: Vec<Cache> = (case.held.iter().enumerate())
            .map(|(sequence, &n)| Cache::made(case, sequence, n))
            .collect();
        for (at, rows) in case.steps.iter().enumerate() {
            let name = |part: &str| format!("{}.{profile:?}.{at}.{part}", case.name);
            let chunks = chunks(rows, profile);
            let total: usize = chunks.iter().flatten().map(|chunk| chunk.rows).sum();
            let step = Step {
                case,
                layer: &layer,
                arithmetic: case.arithmetic(profile, total),
                caches: &caches,
                chunks: &chunks,
                x: &case.values(total * HIDDEN, 2000 + at as u64, 2.0),
            };
            let (wrote, _) = step.run(b, How::ByParts);

            let want = recorded.get(&name("out")).unwrap();
            assert!(wrote.out == want.bytes(), "{}: the output", name(""));
            let parts = ["latents", "keys", "gates", "pooled"];
            for (sequence, (cache, next)) in caches.iter_mut().zip(wrote.next).enumerate() {
                for (part, (held, bytes)) in cache.0.iter_mut().zip(next).enumerate() {
                    // Parts of no rows aren't recorded.
                    let part = format!("{sequence}.{}", parts[part]);
                    let want = recorded.get(&name(&part)).map(|want| want.bytes().to_vec());
                    assert!(bytes == want.unwrap_or_default(), "{}", name(&part));
                    held.extend(bytes);
                }
            }
            compared += 1;
        }
    }
    compared
}

/// By [`latent_by_parts`] on `b`, one sequence of `case` from its made-up cache: its rows of `x`, a step up to each of `ends`, all
/// rounding once in `profile`. Returns the outputs, one after another, and the cache after them.
fn split_by_parts<B: Runs>(
    b: &B,
    (case, layer): (&Case, &Layer<B>),
    profile: Profile,
    x: &[f32],
    ends: &[usize],
) -> (Vec<u8>, Cache) {
    let mut cache = Cache::made(case, 0, case.held[0]);
    let mut out = Vec::new();
    let starts = iter::once(0).chain(ends.iter().copied());
    for range in starts.zip(ends).map(|(start, &end)| start..end) {
        let rows = range.len();
        let chunks = [vec![Chunk {
            rows,
            rounding: Once,
        }]];
        let step = Step {
            case,
            layer,
            arithmetic: case.arithmetic(profile, rows),
            caches: slice::from_ref(&cache),
            chunks: &chunks,
            x: &x[range.start * HIDDEN..range.end * HIDDEN],
        };
        let (wrote, _) = step.run(b, How::ByParts);
        out.extend(wrote.out);
        for (held, bytes) in cache.0.iter_mut().zip(&wrote.next[0]) {
            held.extend(bytes);
        }
    }
    (out, cache)
}

/// A sequence's rows by parts are the same however they are cut into steps that round alike, past `topk` and across blocks, and the
/// same alone as beside other sequences in a step: their outputs and caches, in both profiles, on `b`.
fn by_parts_rows_are_their_own<B: Runs>(b: &B) {
    let cases = cases();
    let named = |name| cases.iter().find(|case| case.name == name).unwrap();
    for profile in [Native, Replay] {
        // Splits inside a block, at a block's end, about `topk`, and over many blocks.
        let case = named("ranked_65");
        let layer = Layer::new(b, case);
        let x = case.values(73 * HIDDEN, 3000, 2.0);
        let whole = split_by_parts(b, (case, &layer), profile, &x, &[73]);
        let split = split_by_parts(b, (case, &layer), profile, &x, &[1, 4, 9, 10, 40, 73]);
        assert!(split.0 == whole.0, "{profile:?}: the outputs");
        assert!(split.1.0 == whole.1.0, "{profile:?}: the caches");

        // Three sequences of a step, each alone.
        let case = named("sequences");
        let layer = Layer::new(b, case);
        let caches: Vec<Cache> = (case.held.iter().enumerate())
            .map(|(sequence, &n)| Cache::made(case, sequence, n))
            .collect();
        let rows = [2, 5, 1];
        let chunks: Vec<Vec<Chunk>> = (rows.iter())
            .map(|&rows| {
                vec![Chunk {
                    rows,
                    rounding: Once,
                }]
            })
            .collect();
        let x = case.values(8 * HIDDEN, 3001, 2.0);
        let step = Step {
            case,
            layer: &layer,
            arithmetic: case.arithmetic(profile, 8),
            caches: &caches,
            chunks: &chunks,
            x: &x,
        };
        let (together, _) = step.run(b, How::ByParts);
        let mut first = 0;
        let row = HIDDEN * case.dtype.size_bytes();
        for (sequence, &rows) in rows.iter().enumerate() {
            let alone = Step {
                caches: slice::from_ref(&caches[sequence]),
                chunks: slice::from_ref(&chunks[sequence]),
                x: &x[first * HIDDEN..(first + rows) * HIDDEN],
                ..step
            };
            let (wrote, _) = alone.run(b, How::ByParts);
            let out = &together.out[first * row..(first + rows) * row];
            assert!(
                wrote.out == out,
                "{profile:?}, sequence {sequence}: the output"
            );
            assert!(
                wrote.next[0] == together.next[sequence],
                "{profile:?}, sequence {sequence}"
            );
            first += rows;
        }
    }
}

/// Steps at GLM-5's `topk`, in blocks of 16 and of 4 (GLM-5.3-Flash's), where no row ranks its blocks, beside some where all or some
/// do: a prompt of 512 rows from the first place, and a decoded row after it; rows up to `topk` places, then a row and three rows past
/// it, which read every place but rank; rows on both sides of it in one step; and two sequences of a step whose rows don't rank, in
/// segments.
fn about_glm5s_topk() -> Vec<Case> {
    let mut cases = Vec::new();
    for (block, names) in [
        (
            16,
            ["prompt_512", "up_to_topk", "across_topk", "sequences_short"],
        ),
        (
            4,
            [
                "prompt_512_by_4",
                "up_to_topk_by_4",
                "across_topk_by_4",
                "sequences_short_by_4",
            ],
        ),
    ] {
        let plain = |name, held, steps| Case {
            name,
            dtype: DType::BF16,
            index: index(8, 16, 2048, block),
            limits: Limits::None,
            held,
            steps,
            segments: 1,
        };
        let [prompt, up_to, across, short] = names;
        cases.extend([
            plain(prompt, &[0], &[&[&[(512, Staged)]], &[&[(1, Once)]]]),
            plain(
                up_to,
                &[2040],
                &[&[&[(8, Staged)]], &[&[(1, Once)]], &[&[(3, Once)]]],
            ),
            plain(across, &[2044], &[&[&[(4, Staged), (4, Once)]]]),
            Case {
                segments: 3,
                ..plain(short, &[100, 0], &[&[&[(5, Once)], &[(7, Staged)]]])
            },
        ]);
    }
    cases
}

/// Every step of `case` in `profile` on `b`, by [`latent_by_parts`] and by the whole op, from the case's made-up caches and what its
/// steps before wrote: the same output and the same caches. Returns how many steps were compared.
fn by_parts_as_the_whole_op<B: Runs>(b: &B, case: &Case, profile: Profile) -> usize {
    let layer = Layer::new(b, case);
    let mut caches: Vec<Cache> = (case.held.iter().enumerate())
        .map(|(sequence, &n)| Cache::made(case, sequence, n))
        .collect();
    for (at, rows) in case.steps.iter().enumerate() {
        let chunks = chunks(rows, profile);
        let total: usize = chunks.iter().flatten().map(|chunk| chunk.rows).sum();
        let step = Step {
            case,
            layer: &layer,
            arithmetic: case.arithmetic(profile, total),
            caches: &caches,
            chunks: &chunks,
            x: &case.values(total * HIDDEN, 2000 + at as u64, 2.0),
        };
        let (whole, _) = step.run(b, How::Whole);
        let (by_parts, _) = step.run(b, How::ByParts);
        let name = format!("{}.{profile:?}.{at}", case.name);
        assert!(by_parts.out == whole.out, "{name}: the output");
        assert!(by_parts.next == whole.next, "{name}: the caches");
        for (cache, next) in caches.iter_mut().zip(whole.next) {
            for (held, bytes) in cache.0.iter_mut().zip(next) {
                held.extend(bytes);
            }
        }
    }
    case.steps.len()
}

/// Steps about GLM-5's `topk` by parts, the whole op's bytes on `b` in both profiles.
fn about_topk_by_parts_as_the_whole_op<B: Runs>(b: &B) {
    for profile in [Native, Replay] {
        for case in about_glm5s_topk() {
            assert!(by_parts_as_the_whole_op(b, &case, profile) > 0);
        }
    }
}

/// On the CPU.
#[test]
fn about_topk_by_parts_as_the_whole_op_on_the_cpu() {
    about_topk_by_parts_as_the_whole_op(&Cpu::new());
}

/// What the whole op wrote, by [`latent_by_parts`], on the CPU.
#[test]
fn by_parts_writes_the_cpus_captures() {
    for profile in [Native, Replay] {
        let recorded = recorded_captures(profile, "cpu");
        assert!(by_parts_from_captures(&Cpu::new(), profile, &recorded) > 0);
    }
}

/// On the CPU.
#[test]
fn by_parts_rows_are_their_own_on_the_cpu() {
    by_parts_rows_are_their_own(&Cpu::new());
}

/// The captures of `backend`'s name in `profile`, as recorded.
fn recorded_captures(profile: Profile, backend: &str) -> Vec<u8> {
    let path = rheon_testing::fixtures!().path(&format!(
        "recorded/latent_captures_{profile:?}_{backend}.bin"
    ));
    std::fs::read(path).unwrap()
}

/// The scores that the whole op captured, from its captured inputs, on the CPU.
#[test]
fn index_scores_alone_are_the_cpus_captures() {
    for profile in [Native, Replay] {
        let recorded = recorded_captures(profile, "cpu");
        assert!(scores_from_captures(&Cpu::new(), profile, &recorded, profile == Native) > 0);
    }
}

/// The blocks that the whole op picked, and the places it read, from its captured inputs by shared parts, on the CPU.
#[test]
fn picks_by_parts_are_the_cpus_captures() {
    for profile in [Native, Replay] {
        let recorded = recorded_captures(profile, "cpu");
        assert!(picks_from_captures(&Cpu::new(), profile, &recorded) > 0);
    }
}

/// What the whole op read, from its captured inputs by [`AttendPicked`] alone, on the CPU.
#[test]
fn reads_alone_are_the_cpus_captures() {
    for profile in [Native, Replay] {
        let recorded = recorded_captures(profile, "cpu");
        assert!(reads_from_captures(&Cpu::new(), profile, &recorded) > 0);
    }
}

/// The CPU's captures of each profile, as recorded. They were recorded while the *Native* sum of a block's heads started from `-0`;
/// it starts from `+0` now, as Metal's does, so every score of `-0` there is `+0` here, and nothing else changed.
#[test]
fn the_cpus_captures_are_those_recorded() {
    for profile in [Native, Replay] {
        let got = captures(&Cpu::new(), profile);
        let name = format!("latent_captures_{profile:?}_cpu");
        rheon_testing::recorded!().check_with(&name, &got, |got, want| {
            let aligned = same(&name, got, want, profile == Native);
            assert_eq!(
                aligned > 0,
                profile == Native,
                "{name}: {aligned} scores of -0"
            );
        });
    }
}

#[cfg(target_os = "macos")]
mod metal {
    use rheon_backend_metal::Backend;
    use rheon_core::Profile::{self, Native, Replay};

    use std::fs;

    use serde_json::Value;

    use super::{
        Cache, HIDDEN, How, Layer, Step, about_glm5s_topk, about_topk_by_parts_as_the_whole_op,
        by_parts_from_captures, by_parts_rows_are_their_own, captures, chunks, picks_from_captures,
        reads_from_captures, recorded_captures, scores_from_captures,
    };

    /// Whether this GPU is of the kind that Metal's captures were recorded on; says so if not.
    fn on_recorded_gpu() -> bool {
        let gpu = rheon_backend_metal::architecture().unwrap();
        let on = rheon_testing::recorded!().on_recorded_gpu(&gpu);
        if !on {
            eprintln!("skipped: Metal's captures were made on another kind of GPU than {gpu}");
        }
        on
    }

    /// The scores that the whole op captured, from its captured inputs, on Metal, where they were recorded.
    #[test]
    fn index_scores_alone_are_metals_captures() {
        if !on_recorded_gpu() {
            return;
        }
        for profile in [Native, Replay] {
            let recorded = recorded_captures(profile, "metal");
            let backend = Backend::new().unwrap();
            assert!(scores_from_captures(&backend, profile, &recorded, false) > 0);
        }
    }

    /// The blocks that the whole op picked, and the places it read, from its captured inputs by shared parts, on Metal, where they were
    /// recorded.
    #[test]
    fn picks_by_parts_are_metals_captures() {
        if !on_recorded_gpu() {
            return;
        }
        for profile in [Native, Replay] {
            let recorded = recorded_captures(profile, "metal");
            assert!(picks_from_captures(&Backend::new().unwrap(), profile, &recorded) > 0);
        }
    }

    /// What the whole op read, from its captured inputs by `AttendPicked` alone, on Metal, where it was recorded.
    #[test]
    fn reads_alone_are_metals_captures() {
        if !on_recorded_gpu() {
            return;
        }
        for profile in [Native, Replay] {
            let recorded = recorded_captures(profile, "metal");
            assert!(reads_from_captures(&Backend::new().unwrap(), profile, &recorded) > 0);
        }
    }

    /// What the whole op wrote, by [`latent_by_parts`](super::latent_by_parts), on Metal, where it was recorded.
    #[test]
    fn by_parts_writes_metals_captures() {
        if !on_recorded_gpu() {
            return;
        }
        for profile in [Native, Replay] {
            let recorded = recorded_captures(profile, "metal");
            assert!(by_parts_from_captures(&Backend::new().unwrap(), profile, &recorded) > 0);
        }
    }

    /// On Metal.
    #[test]
    fn about_topk_by_parts_as_the_whole_op_on_metal() {
        about_topk_by_parts_as_the_whole_op(&Backend::new().unwrap());
    }

    /// The kernels that the first step of the case named launches by parts, in `profile`, as Metal notes them: each one's name once a
    /// launch.
    fn launched_by_parts(name: &str, profile: Profile) -> Vec<String> {
        let cases = about_glm5s_topk();
        let case = cases.iter().find(|case| case.name == name).unwrap();
        let file = tempfile::NamedTempFile::new().unwrap();
        let backend = Backend::new().unwrap().with_gpu_times(file.path()).unwrap();
        let layer = Layer::new(&backend, case);
        let caches: Vec<Cache> = (case.held.iter().enumerate())
            .map(|(sequence, &n)| Cache::made(case, sequence, n))
            .collect();
        let chunks = chunks(case.steps[0], profile);
        let total: usize = chunks.iter().flatten().map(|chunk| chunk.rows).sum();
        let step = Step {
            case,
            layer: &layer,
            arithmetic: case.arithmetic(profile, total),
            caches: &caches,
            chunks: &chunks,
            x: &case.values(total * HIDDEN, 2000, 2.0),
        };
        step.run(&backend, How::ByParts);
        // The file is complete once the backend and what it was given have gone.
        drop(layer);
        drop(backend);
        let text = fs::read_to_string(file.path()).unwrap();
        let lines = text
            .lines()
            .skip(1)
            .map(|line| serde_json::from_str::<Value>(line).unwrap());
        let launched = lines.flat_map(|line| {
            let names = line["launches"].as_array().unwrap().clone();
            names
                .into_iter()
                .map(|name| name.as_str().unwrap().to_string())
        });
        launched.collect()
    }

    /// A step whose rows don't rank their blocks places, checks and gathers no picks: its rows read by ranges; one whose rows rank some
    /// does, its rows read by picks.
    #[test]
    fn unranked_steps_place_check_and_gather_no_picks() {
        let count = |launched: &[String], kernel: &str| {
            launched
                .iter()
                .filter(|name| name.starts_with(kernel))
                .count()
        };
        let picks = ["place_picks", "check_picks", "gather_picked"];
        for profile in [Native, Replay] {
            let unranked = launched_by_parts("prompt_512", profile);
            assert!(!unranked.is_empty(), "{profile:?}");
            for kernel in picks {
                assert_eq!(count(&unranked, kernel), 0, "{profile:?}: {kernel}");
            }
            // One read of the prompt's rows together, or one a row in stages.
            let reads = if profile == Native {
                ["attend_once", "1"]
            } else {
                ["scaled", "512"]
            };
            assert_eq!(
                count(&unranked, reads[0]).to_string(),
                reads[1],
                "{profile:?}"
            );

            // Its staged rows gather their keys by their picks in a replay.
            let ranked = launched_by_parts("across_topk", profile);
            assert!(count(&ranked, "place_picks") > 0, "{profile:?}");
            assert!(count(&ranked, "check_picks") > 0, "{profile:?}");
            let gathered = count(&ranked, "gather_picked");
            assert_eq!(gathered > 0, profile == Replay, "{profile:?}: {gathered}");
        }
    }

    /// On Metal.
    #[test]
    fn by_parts_rows_are_their_own_on_metal() {
        by_parts_rows_are_their_own(&Backend::new().unwrap());
    }

    /// Metal's captures of each profile, as recorded.
    #[test]
    fn metals_captures_are_those_recorded() {
        for profile in [Native, Replay] {
            let got = captures(&Backend::new().unwrap(), profile);
            rheon_testing::recorded!().check_gpu_tensors(
                &rheon_backend_metal::architecture().unwrap(),
                &format!("latent_captures_{profile:?}_metal"),
                &got,
            );
        }
    }
}
