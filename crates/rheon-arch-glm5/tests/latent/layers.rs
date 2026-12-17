//! Made-up layers of GLM-5's latent attention and the steps they run: rows about `topk`, a block completed over two steps, index heads
//! about 8 and 32, 64 and 65 ranked rows, segmented caches of several sequences, a replay's mixed rounding with rounded products,
//! narrow `bf16` index keys, rows that cross 128 blocks, and steps about GLM-5's own `topk`.

use rheon_arch_glm5::mixers::{LatentParts, latent_by_parts};
use rheon_core::{
    Backend, CacheRows, Completion as _, DType, DenseMatrix,
    Profile::{self, Native, Replay},
    Queue as _, ReadBack, TensorDesc, TensorView,
    WeightArithmetic::Rounded,
};
use rheon_layers::attn::{
    Chunk, IndexState, IndexWeights, LatentArithmetic, LatentParams, LatentState, LatentWeights,
    PooledIndex,
    Rounding::{self, Once, Staged},
};
use rheon_quant_mlx::{Affine, AffineParams, AffineTensors, AffineWeight};
use rheon_testing::{device, values};

/// What runs the layer by parts, and reads its buffers back.
pub trait Runs: LatentParts<Affine> + ReadBack {}

impl<B: LatentParts<Affine> + ReadBack> Runs for B {}

/// Widths of every case's layer: its rows, the query's rank, a head's query and value, and a latent; and its heads.
pub const HIDDEN: usize = 32;
pub const RANK: usize = 32;
pub const QUERY: usize = 8;
pub const VALUE: usize = 16;
pub const LATENT: usize = 32;
pub const HEADS: usize = 2;

/// Rows of a prompt chunk up to which GLM-5 keeps a decode step's arithmetic.
const DECODE_ROWS: usize = 16;

/// One sequence's rows of a step, in chunks of a number of rows and where they round in a replay.
pub type Rows = &'static [(usize, Rounding)];

/// A layer and the steps it runs.
pub struct Case {
    pub name: &'static str,
    pub dtype: DType,
    pub index: PooledIndex,
    /// Whether its matrices are in 4 bits, but the gate's, and which steps of a replay round some products' weights.
    pub limits: Limits,
    /// Each sequence's positions before the first step, made up.
    pub held: &'static [usize],
    /// Each step's rows of each sequence.
    pub steps: &'static [&'static [Rows]],
    /// How many segments each sequence's cache is in.
    pub segments: usize,
}

impl Case {
    /// Each sequence's made-up cache.
    pub fn caches(&self) -> Vec<Cache> {
        let made = self.held.iter().enumerate();
        made.map(|(sequence, &n)| Cache::made(self, sequence, n))
            .collect()
    }

    /// Runs each step of the case in `profile` by `run`, given the step's number and the step of `layer`: from the case's made-up
    /// caches, then what the steps before wrote, as `run` returns it.
    pub fn each_step<B: Runs>(
        &self,
        layer: &Layer<B>,
        profile: Profile,
        mut run: impl FnMut(usize, &Step<'_, B>) -> Wrote,
    ) {
        let mut caches = self.caches();
        for (at, rows) in self.steps.iter().enumerate() {
            let chunks = chunks(rows, profile);
            let total: usize = chunks.iter().flatten().map(|chunk| chunk.rows).sum();
            let step = Step {
                case: self,
                layer,
                arithmetic: self.arithmetic(profile, total),
                caches: &caches,
                chunks: &chunks,
                x: &self.values(total * HIDDEN, 2000 + at as u64, 2.0),
            };
            let wrote = run(at, &step);
            for (cache, next) in caches.iter_mut().zip(wrote.next) {
                for (held, bytes) in cache.0.iter_mut().zip(next) {
                    held.extend(bytes);
                }
            }
        }
    }

    /// The profiles it runs in.
    pub fn profiles(&self) -> &'static [Profile] {
        if self.limits == Limits::None {
            &[Native, Replay]
        } else {
            &[Replay]
        }
    }

    pub fn params(&self) -> LatentParams {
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
    pub fn arithmetic(&self, profile: Profile, rows: usize) -> LatentArithmetic {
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
    pub fn values(&self, count: usize, at: u64, most: f32) -> Vec<f32> {
        let values = values::hashed(count, self.seed(at));
        values.into_iter().map(|v| v * most / 4.0).collect()
    }
}

/// Whether a case's matrices are in 4 bits, but the gate's, and which steps of a replay round some products' weights.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Limits {
    /// Its matrices are as they are, and no product rounds its weights.
    None,
    /// Every step rounds them.
    Every,
    /// As GLM-5 rounds them: in a step of a prompt chunk longer than a decode step's.
    Long,
}

/// An index of `heads` heads `dim` wide, which keeps `topk` keys in blocks of `block`, and reads a row's unfinished block.
pub const fn index(heads: usize, dim: usize, topk: usize, block: usize) -> PooledIndex {
    PooledIndex {
        heads,
        dim,
        topk,
        block,
        tail: true,
    }
}

/// Rows about `topk` (8): 7, 8, 9 and 12 positions, a block completed over two steps, and a decoded row.
pub const ABOUT_TOPK: &[&[Rows]] = &[
    &[&[(3, Staged), (4, Once), (3, Staged)]],
    &[&[(3, Once)]],
    &[&[(1, Staged)]],
];

/// GLM-5's own schedule of a replay, as its latent mixer chunks a step: a short prompt's rows a chunk each, in stages up to `topk` (8)
/// positions and once from there; then a decoded row.
pub const SHORT_PROMPT: &[&[Rows]] = &[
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
pub const LONG_PROMPT: &[&[Rows]] = &[&[&[(20, Staged)]], &[&[(1, Once)]]];

/// A prompt whose rows from the ninth on rank their blocks, and a decoded row.
pub const fn prompt(rows: usize) -> &'static [&'static [Rows]] {
    match rows {
        12 => &[&[&[(6, Once), (6, Staged)]], &[&[(1, Once)]]],
        72 => &[&[&[(72, Once)]]],
        73 => &[&[&[(73, Once)]]],
        _ => panic!("a prompt of another length"),
    }
}

/// Every case.
pub fn cases() -> Vec<Case> {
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
pub struct Layer<B: Runs> {
    pub params: LatentParams,
    pub weights: LatentWeights<B::Matrix, B>,
}

/// How a made-up matrix is stored.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Form {
    Dense,
    /// MLX's 4 bits in groups of 32.
    FourBit,
    /// Unquantized: its 4-bit weights, rounded to its scales' type.
    Copied,
}

/// The number of the gate's product, in the order of [`LatentArithmetic`]'s.
pub const GATE: usize = 9;

impl<B: Runs> Layer<B> {
    /// Made-up weights; matrices in 4 bits, but the gate's, if the case has limits.
    pub fn new(b: &B, case: &Case) -> Self {
        let form = match case.limits {
            Limits::None => Form::Dense,
            Limits::Every | Limits::Long => Form::FourBit,
        };
        // GLM-5's gate isn't quantized.
        Self::of(
            b,
            case,
            |product| if product == GATE { Form::Dense } else { form },
        )
    }

    /// Made-up weights, each matrix stored as `form` says of its product's number, in the order of [`LatentArithmetic`]'s.
    pub fn of(b: &B, case: &Case, form: impl Fn(usize) -> Form) -> Self {
        let index = case.index;
        let mut made = 0;
        let mut matrix = |rows: usize, cols: usize, product: usize| {
            made += 1;
            let values = case.values(rows * cols, made, 1.0);
            matrix(b, case.dtype, &values, [rows, cols], form(product))
        };
        let q_a = matrix(RANK, HIDDEN, 0);
        let q_b = matrix(HEADS * QUERY, RANK, 1);
        let kv_a = matrix(LATENT, HIDDEN, 2);
        let keys = (0..HEADS).map(|_| matrix(QUERY, LATENT, 3)).collect();
        let values = (0..HEADS).map(|_| matrix(VALUE, LATENT, 4)).collect();
        let o = matrix(HIDDEN, HEADS * VALUE, 5);
        let index_weights = IndexWeights {
            query: matrix(index.heads * index.dim, RANK, 6),
            key: matrix(index.dim, HIDDEN, 7),
            weight: matrix(index.heads, HIDDEN, 8),
            gate: matrix(index.dim, HIDDEN, GATE),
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

/// A matrix of `values` of `dtype`, `[rows, cols]`, stored as `form` says.
pub fn matrix<B: Runs>(
    b: &B,
    dtype: DType,
    values: &[f32],
    [rows, cols]: [usize; 2],
    form: Form,
) -> B::Matrix {
    let view = |dtype, shape: [usize; 2], bytes| {
        TensorView::new(TensorDesc::new(dtype, shape), bytes).unwrap()
    };
    let dense = |values: &[f32]| {
        let bytes = values::bytes(dtype, values);
        let view = TensorView::new(TensorDesc::new(dtype, [rows, cols]), &bytes).unwrap();
        let dense = DenseMatrix::new(view).unwrap();
        b.matrix(&AffineTensors::Dense(dense.into())).unwrap()
    };
    if form == Form::Dense {
        return dense(values);
    }
    let params = AffineParams::new(4, 32).unwrap();
    let q = params.quantize(values, cols).unwrap();
    let words: Vec<u8> = q.weight.iter().flat_map(|w| w.to_le_bytes()).collect();
    let [scales, biases] = [&q.scales, &q.biases]
        .map(|of| -> Vec<u8> { of.iter().flat_map(|v| v.to_le_bytes()).collect() });
    let groups = [rows, cols / 32];
    let (words, scales, biases) = (
        view(DType::U32, [rows, cols / 8], &words),
        view(DType::BF16, groups, &scales),
        view(DType::BF16, groups, &biases),
    );
    if form == Form::Copied {
        let weight = AffineWeight::new(&words, &scales, &biases, params).unwrap();
        let rounded: Vec<f32> = (0..rows).flat_map(|row| weight.embedding(row)).collect();
        return dense(&rounded);
    }
    let tensors = AffineTensors::Quantized {
        shape: [rows, cols],
        weight: words,
        scales,
        biases,
        params,
    };
    b.matrix(&tensors).unwrap()
}

/// A buffer of `values` as `f32`.
pub fn f32s<B: Backend>(b: &B, values: &[f32]) -> B::Buffer {
    device::upload(b, DType::F32, values)
}

/// A sequence's cache: its latents, index keys, gates and pooled keys, each the bytes of its rows in order.
#[derive(Clone, Default)]
pub struct Cache(pub [Vec<u8>; 4]);

impl Cache {
    /// `n` positions of made-up rows.
    pub fn made(case: &Case, sequence: usize, n: usize) -> Self {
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
pub fn segmented<B: Backend>(b: &B, bytes: &[u8], row: usize, segments: usize) -> Segments<B> {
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
pub type Segments<B> = Vec<(<B as Backend>::Buffer, usize)>;

/// The rows of `parts`, each from the second of its buffer's.
pub fn rows_of<B: Backend>(parts: &[(B::Buffer, usize)]) -> Vec<CacheRows<'_, B>> {
    let rows = parts.iter().map(|(buffer, rows)| CacheRows {
        buffer,
        start: 1,
        rows: *rows,
    });
    rows.collect()
}

/// What a step wrote: its output, and each sequence's latents, index keys, gates and pooled keys.
#[derive(PartialEq)]
pub struct Wrote {
    pub out: Vec<u8>,
    pub next: Vec<[Vec<u8>; 4]>,
}

/// A step's layer and arithmetic, and its sequences' caches and chunks.
pub struct Step<'a, B: Runs> {
    pub case: &'a Case,
    pub layer: &'a Layer<B>,
    pub arithmetic: LatentArithmetic,
    pub caches: &'a [Cache],
    pub chunks: &'a [Vec<Chunk>],
    /// Its rows, those of each sequence after the last's.
    pub x: &'a [f32],
}

impl<B: Runs> Step<'_, B> {
    /// Each sequence's positions before the step.
    pub fn starts(&self) -> Vec<usize> {
        let size = self.case.dtype.size_bytes();
        let starts = self
            .caches
            .iter()
            .map(|cache| cache.0[0].len() / (LATENT * size));
        starts.collect()
    }

    /// Each sequence's rows of the step.
    pub fn counts(&self) -> Vec<usize> {
        let counts = self
            .chunks
            .iter()
            .map(|chunks| chunks.iter().map(|chunk| chunk.rows).sum());
        counts.collect()
    }

    /// Runs the step on `b` by [`latent_by_parts`], each sequence's cache in segments, and returns what it wrote.
    pub fn run(&self, b: &B) -> Wrote {
        let (params, weights) = (&self.layer.params, &self.layer.weights);
        let encode = |batch: &mut B::Batch,
                      x: &B::Buffer,
                      states: &mut [LatentState<'_, B>],
                      out: &mut B::Buffer| {
            latent_by_parts::<_, Affine>(
                b,
                batch,
                params,
                weights,
                &self.arithmetic,
                x,
                states,
                out,
            )
        };
        let (wrote, encoded) = self.run_by(b, encode);
        encoded.unwrap();
        wrote
    }

    /// Runs the step on `b` by `encode`, given its batch, the step's rows, each sequence's state and the output, each sequence's cache in
    /// segments; returns what it wrote, and what `encode` returned.
    pub fn run_by<T>(
        &self,
        b: &B,
        encode: impl FnOnce(&mut B::Batch, &B::Buffer, &mut [LatentState<'_, B>], &mut B::Buffer) -> T,
    ) -> (Wrote, T) {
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
        let encoded = encode(&mut batch, &x, &mut states, &mut out);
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
        (wrote, encoded)
    }
}

/// Each sequence's chunks of a step's `rows` in `profile`: all once in *Native*.
pub fn chunks(rows: &[Rows], profile: Profile) -> Vec<Vec<Chunk>> {
    let chunk = |&(rows, rounding): &(usize, Rounding)| Chunk {
        rows,
        rounding: if profile == Native { Once } else { rounding },
    };
    rows.iter()
        .map(|rows| rows.iter().map(chunk).collect())
        .collect()
}

/// Steps at GLM-5's `topk`, in blocks of 16 and of 4 (GLM-5.3-Flash's), where no row ranks its blocks, beside some where all or some
/// do: a prompt of 512 rows from the first place, and a decoded row after it; rows up to `topk` places, then a row and three rows past
/// it, which read every place but rank; rows on both sides of it in one step; and two sequences of a step whose rows don't rank, in
/// segments.
pub fn about_glm5s_topk() -> Vec<Case> {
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
