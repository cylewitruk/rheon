//! GLM-5's latent attention by shared parts on made-up layers ([`layers`]), on the CPU and on Metal: every step's output and the caches
//! it writes, as recorded; the same however a sequence's rows are cut into steps, and alone as beside other sequences; Metal's near the
//! CPU's; the blocks its index picks, against scores worked out on the host; the weights each product uses; and the caches and the
//! roundings it refuses.

mod layers;

use std::{assert_matches, collections::BTreeMap, iter, slice};

use layers::{
    Cache, Case, Form, HIDDEN, LATENT, Layer, Limits, Runs, Step, Wrote, about_glm5s_topk, cases,
    index,
};
use rheon_arch_glm5::mixers::latent_by_parts;
use rheon_backend_cpu::Backend as Cpu;
use rheon_core::{
    Backend as _, CacheRows, DType, Error,
    Profile::{self, Native, Replay},
    Queue as _, TensorDesc, TensorView,
    WeightArithmetic::{self, Rounded, Stored},
};
use rheon_layers::attn::{
    Chunk, IndexState, LatentArithmetic, LatentState,
    Rounding::{Once, Staged},
};
use rheon_quant_mlx::Affine;
use rheon_testing::device;
use rheon_weights_safetensors::write;

/// Every case with its steps about GLM-5's own `topk`.
fn every_case() -> Vec<Case> {
    let mut every = cases();
    every.extend(about_glm5s_topk());
    every
}

/// What every step of every case wrote by parts in `profile` on `b`, as a safetensors file: each step's output and each sequence's
/// latents, index keys, gates and pooled keys, those of no rows left out.
fn written<B: Runs>(b: &B, profile: Profile) -> Vec<u8> {
    let mut tensors = BTreeMap::new();
    for case in every_case()
        .iter()
        .filter(|case| case.profiles().contains(&profile))
    {
        let layer = Layer::new(b, case);
        let index = case.index;
        let widths = [LATENT, index.dim, index.dim, index.dim];
        case.each_step(&layer, profile, |at, step| {
            let wrote = step.run(b);
            let name = |part: &str| format!("{}.{profile:?}.{at}.{part}", case.name);
            let total = step.counts().iter().sum();
            let mut add = |name: String, shape: [usize; 2], bytes: Vec<u8>| {
                tensors.insert(name, (TensorDesc::new(case.dtype, shape), bytes));
            };
            add(name("out"), [total, HIDDEN], wrote.out.clone());
            let parts = ["latents", "keys", "gates", "pooled"];
            for (sequence, next) in wrote.next.iter().enumerate() {
                for (part, bytes) in next.iter().enumerate() {
                    let rows = bytes.len() / (widths[part] * case.dtype.size_bytes());
                    if rows > 0 {
                        let name = name(&format!("{sequence}.{}", parts[part]));
                        add(name, [rows, widths[part]], bytes.clone());
                    }
                }
            }
            wrote
        });
    }
    let views = (tensors.iter()).map(|(name, (desc, bytes))| {
        (name.as_str(), TensorView::new(desc.clone(), bytes).unwrap())
    });
    write(views, &BTreeMap::new()).unwrap()
}

/// Every step of every case in each profile, as recorded on the CPU.
#[test]
fn steps_are_those_recorded_on_the_cpu() {
    for profile in [Native, Replay] {
        let got = written(&Cpu::new(), profile);
        rheon_testing::recorded!().check_tensors(&format!("latent_parts_{profile:?}_cpu"), &got);
    }
}

/// By parts on `b`, one sequence of `case` from its made-up cache: its rows of `x`, a step up to each of `ends`, all rounding once in
/// `profile`. Returns the outputs, one after another, and the cache after them.
fn split<B: Runs>(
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
        let wrote = step.run(b);
        out.extend(wrote.out);
        for (held, bytes) in cache.0.iter_mut().zip(&wrote.next[0]) {
            held.extend(bytes);
        }
    }
    (out, cache)
}

/// A sequence's rows are the same however they are cut into steps that round alike, past `topk` and across blocks, and the same alone as
/// beside other sequences in a step: their outputs and caches, in both profiles, on `b`.
fn rows_are_their_own<B: Runs>(b: &B) {
    let cases = cases();
    let named = |name| cases.iter().find(|case| case.name == name).unwrap();
    for profile in [Native, Replay] {
        // Splits inside a block, at a block's end, about `topk`, and over many blocks.
        let case = named("ranked_65");
        let layer = Layer::new(b, case);
        let x = case.values(73 * HIDDEN, 3000, 2.0);
        let whole = split(b, (case, &layer), profile, &x, &[73]);
        let split = split(b, (case, &layer), profile, &x, &[1, 4, 9, 10, 40, 73]);
        assert!(split.0 == whole.0, "{profile:?}: the outputs");
        assert!(split.1.0 == whole.1.0, "{profile:?}: the caches");

        // Three sequences of a step, each alone.
        let case = named("sequences");
        let layer = Layer::new(b, case);
        let caches = case.caches();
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
        let together = step.run(b);
        let mut first = 0;
        let row = HIDDEN * case.dtype.size_bytes();
        for (sequence, &rows) in rows.iter().enumerate() {
            let alone = Step {
                caches: slice::from_ref(&caches[sequence]),
                chunks: slice::from_ref(&chunks[sequence]),
                x: &x[first * HIDDEN..(first + rows) * HIDDEN],
                ..step
            };
            let wrote = alone.run(b);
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

#[test]
fn rows_are_their_own_on_the_cpu() {
    rows_are_their_own(&Cpu::new());
}

/// A layer of `case` on the CPU whose matrices are all in 4 bits, the gate's too, but matrix `copied`, which is unquantized, its 4-bit
/// weights rounded: rows of a step of 64 from `input`, in a replay that rounds matrix `rounded`'s weights. Returns the output and the
/// index keys and pooled keys the step wrote.
fn weighed(case: &Case, input: u64, rounded: Option<usize>, copied: Option<usize>) -> Vec<u8> {
    let b = Cpu::new();
    let form = |product| {
        if copied == Some(product) {
            Form::Copied
        } else {
            Form::FourBit
        }
    };
    let layer = Layer::of(&b, case, form);
    let choice = |product: usize| -> WeightArithmetic {
        if rounded == Some(product) {
            Rounded
        } else {
            Stored
        }
    };
    let arithmetic = LatentArithmetic {
        profile: Replay,
        q_a: choice(0),
        q_b: choice(1),
        kv_a: choice(2),
        keys: choice(3),
        values: choice(4),
        o: choice(5),
        query: choice(6),
        key: choice(7),
        weight: choice(8),
        gate: choice(9),
    };
    let caches = case.caches();
    let chunks = [vec![Chunk {
        rows: 64,
        rounding: Staged,
    }]];
    let step = Step {
        case,
        layer: &layer,
        arithmetic,
        caches: &caches,
        chunks: &chunks,
        x: &case.values(64 * HIDDEN, input, 2.0),
    };
    let Wrote { out, next } = step.run(&b);
    [out, next[0][1].clone(), next[0][3].clone()].concat()
}

/// Each product uses the weights it is told to: rounding a matrix's weights gives what the unquantized copy of its rounded weights
/// gives, and changes the result. Some matrices only choose blocks, and few inputs are close enough to a tie to show it, so each goes
/// on to the first that does.
#[test]
fn each_product_uses_the_weights_it_is_told_to() {
    let case = Case {
        name: "weighed",
        dtype: DType::BF16,
        index: index(2, 16, 4, 2),
        limits: Limits::Every,
        held: &[0],
        steps: &[],
        segments: 1,
    };
    for at in 0..10 {
        let mut changed = false;
        for input in 20..60 {
            let stored = weighed(&case, input, None, None);
            let rounded = weighed(&case, input, Some(at), None);
            let copied = weighed(&case, input, None, Some(at));
            assert!(rounded == copied, "matrix {at}, input {input}");
            changed = rounded != stored;
            if changed {
                break;
            }
        }
        assert!(changed, "matrix {at} changes nothing");
    }
}

/// A cache whose parts don't fit each other or the step is refused before anything is encoded: more latents than index keys and
/// pooled keys hold, an unfinished block of another size, pooled keys of another count, fewer rows than the step's, and no room for
/// the block that the step completes.
#[test]
fn a_cache_that_does_not_fit_is_refused() {
    let b = Cpu::new();
    let case = Case {
        name: "fits",
        dtype: DType::F32,
        index: index(2, 16, 2, 2),
        limits: Limits::None,
        held: &[0],
        steps: &[],
        segments: 1,
    };
    let (layer, index) = (Layer::new(&b, &case), case.index);
    let (dtype, params) = (case.dtype, &layer.params);
    let x = device::upload(&b, dtype, &case.values(2 * HIDDEN, 56, 2.0));
    let (held, keys) = (
        b.alloc(&params.latents(4)).unwrap(),
        b.alloc(&index.keys(dtype, 4)).unwrap(),
    );
    let run = |latents: usize, unfinished: usize, pooled: usize, rows: usize, room: bool| {
        let (mut next_latents, mut next_keys, mut next_gates, mut next_pooled) = (
            b.alloc(&params.latents(2)).unwrap(),
            b.alloc(&index.keys(dtype, 2)).unwrap(),
            b.alloc(&index.keys(dtype, 2)).unwrap(),
            b.alloc(&index.keys(dtype, 1)).unwrap(),
        );
        let part = |buffer, rows| {
            vec![CacheRows {
                buffer,
                start: 0,
                rows,
            }]
        };
        let mut sequences = [LatentState {
            chunks: vec![Chunk {
                rows,
                rounding: Once,
            }],
            latents: part(&held, latents),
            next_latents: &mut next_latents,
            index: Some(IndexState {
                keys: part(&keys, unfinished),
                gates: part(&keys, unfinished),
                pooled: part(&keys, pooled),
                next_keys: &mut next_keys,
                next_gates: &mut next_gates,
                next_pooled: room.then_some(&mut next_pooled),
            }),
        }];
        let mut out = b.alloc(&params.rows(2)).unwrap();
        let queue = b.new_queue().unwrap();
        let mut batch = queue.batch();
        let arithmetic = LatentArithmetic::default();
        let (params, weights) = (&layer.params, &layer.weights);
        latent_by_parts::<_, Affine>(
            &b,
            &mut batch,
            params,
            weights,
            &arithmetic,
            &x,
            &mut sequences,
            &mut out,
        )
    };
    run(3, 1, 1, 2, true).unwrap();
    for (latents, unfinished, pooled, rows, room) in [
        (4, 1, 1, 2, true),
        (3, 0, 1, 2, true),
        (3, 1, 0, 2, true),
        (3, 1, 2, 2, true),
        (3, 1, 1, 1, true),
        (3, 1, 1, 2, false),
    ] {
        let got = run(latents, unfinished, pooled, rows, room);
        assert_matches!(
            got,
            Err(Error::Shape(_) | Error::Mismatch(_)),
            "{latents} {unfinished} {pooled} {rows} {room}"
        );
    }
}

/// A native step whose rows round in stages is refused before anything is encoded.
#[test]
fn native_rows_that_round_in_stages_are_refused() {
    let b = Cpu::new();
    let case = Case {
        name: "staged",
        dtype: DType::F32,
        index: index(2, 16, 2, 2),
        limits: Limits::None,
        held: &[0],
        steps: &[],
        segments: 1,
    };
    let (layer, index) = (Layer::new(&b, &case), case.index);
    let (dtype, params) = (case.dtype, &layer.params);
    let x = device::upload(&b, dtype, &case.values(2 * HIDDEN, 57, 2.0));
    let (mut next_latents, mut next_keys, mut next_gates, mut next_pooled) = (
        b.alloc(&params.latents(2)).unwrap(),
        b.alloc(&index.keys(dtype, 2)).unwrap(),
        b.alloc(&index.keys(dtype, 2)).unwrap(),
        b.alloc(&index.keys(dtype, 1)).unwrap(),
    );
    let mut sequences = [LatentState {
        chunks: vec![Chunk {
            rows: 2,
            rounding: Staged,
        }],
        latents: Vec::new(),
        next_latents: &mut next_latents,
        index: Some(IndexState {
            keys: Vec::new(),
            gates: Vec::new(),
            pooled: Vec::new(),
            next_keys: &mut next_keys,
            next_gates: &mut next_gates,
            next_pooled: Some(&mut next_pooled),
        }),
    }];
    let mut out = b.alloc(&params.rows(2)).unwrap();
    let queue = b.new_queue().unwrap();
    let mut batch = queue.batch();
    let arithmetic = LatentArithmetic {
        profile: Native,
        ..LatentArithmetic::default()
    };
    let got = latent_by_parts::<_, Affine>(
        &b,
        &mut batch,
        params,
        &layer.weights,
        &arithmetic,
        &x,
        &mut sequences,
        &mut out,
    );
    assert_matches!(got, Err(Error::InvalidConfig(_)));
}

/// GLM-5's index on its own: its scores against those worked out on the host, and its picks against the host's sort of the
/// backend's own scores.
mod picks {
    use std::{cmp::Ordering, iter};

    use rheon_arch_glm5::mixers::latent_places;
    use rheon_core::{
        Backend, CacheRows, Completion as _, DType,
        Profile::{self, Native, Replay},
        Queue as _, ReadBack,
    };
    use rheon_layers::{
        attn::{ExpandBlocks, IndexScores, PickBest, PooledIndex, ScoredRows, Span, UNPICKED},
        base::CopyRows,
    };
    use rheon_mixers::IndexedRows;
    use rheon_testing::{device, values};

    use super::index;

    /// What runs GLM-5's index, and reads its buffers back.
    pub trait Picks: IndexScores + PickBest + ExpandBlocks + CopyRows + ReadBack {}

    impl<B: IndexScores + PickBest + ExpandBlocks + CopyRows + ReadBack> Picks for B {}

    /// A step of an index: each sequence's places before it and its rows; and, made up, its rows' queries and head weights and each
    /// sequence's pooled keys, those of [`NAN`] and [`TIE`] as they say.
    struct Scored {
        name: &'static str,
        dtype: DType,
        index: PooledIndex,
        sequences: &'static [(usize, usize)],
    }

    /// A block of each sequence that has it, one of whose pooled key's values is NaN.
    const NAN: usize = 1;
    /// Two blocks of each sequence that has them, the second's pooled key a copy of the first's.
    const TIE: [usize; 2] = [0, 2];

    /// The case's inputs on a backend: its queries, head weights and each sequence's pooled keys, a row more, so that no buffer is
    /// empty.
    struct Inputs<B: Backend> {
        queries: B::Buffer,
        weights: B::Buffer,
        pooled: Vec<B::Buffer>,
    }

    /// Steps about `topk` (8, blocks of 4): rows of `k − 1`, `k`, `k + 1` and `k + block` places in a prompt, then a decoded row; a block
    /// completed over two steps; 64 and 65 rows that rank; index heads about 8 and 32; narrow keys; several sequences; and rows that
    /// cross 128 blocks of 16, 128 wide.
    fn scored() -> Vec<Scored> {
        let plain = |name, heads, dim, sequences| Scored {
            name,
            dtype: DType::BF16,
            index: index(heads, dim, 8, 4),
            sequences,
        };
        let mut all = vec![
            plain("prompt", 8, 16, &[(0, 12)]),
            plain("decoded", 8, 16, &[(12, 1)]),
            plain("over_two_steps_first", 8, 16, &[(9, 2)]),
            plain("over_two_steps_second", 8, 16, &[(11, 2)]),
            plain("ranked_64", 8, 16, &[(8, 64)]),
            plain("ranked_65", 8, 16, &[(8, 65)]),
            plain("width_5", 8, 5, &[(0, 14)]),
            plain("width_1", 8, 1, &[(0, 14)]),
            plain("sequences", 8, 16, &[(9, 3), (0, 5), (21, 1), (6, 4)]),
            // No row past `topk`: up to it, in one sequence and in two.
            plain("unranked", 8, 16, &[(0, 8)]),
            plain("unranked_sequences", 8, 16, &[(2, 6), (0, 3)]),
            Scored {
                dtype: DType::F32,
                ..plain("f32", 8, 16, &[(0, 14)])
            },
            // A replay's 32 lanes added in `f32` as `T`.
            Scored {
                dtype: DType::F32,
                ..plain("heads_32_f32", 32, 16, &[(0, 14)])
            },
            Scored {
                index: index(32, 128, 64, 16),
                ..plain("crossing", 32, 128, &[(2060, 8)])
            },
        ];
        for (name, heads) in [
            ("heads_8", 8),
            ("heads_9", 9),
            ("heads_31", 31),
            ("heads_32", 32),
            ("heads_33", 33),
        ] {
            all.push(plain(name, heads, 16, &[(0, 14)]));
        }
        all
    }

    /// Made-up values of the case, of `at`, rounded to its type.
    fn made(case: &Scored, count: usize, at: u64) -> Vec<f32> {
        let name = case.name.bytes().map(u64::from);
        let seed = name.fold(at, |seed, b| seed.wrapping_mul(131).wrapping_add(b));
        let values = values::hashed(count, seed).into_iter().map(|v| v / 2.0);
        values.map(|v| case.dtype.round(v)).collect()
    }

    impl Scored {
        /// Each row's place, those of each sequence after the last's.
        fn places(&self) -> Vec<usize> {
            let places = self.sequences.iter();
            places
                .flat_map(|&(start, rows)| start..start + rows)
                .collect()
        }

        /// A sequence's pooled keys, a row each of the blocks its step's last row sees.
        fn pooled(&self, sequence: usize) -> Vec<f32> {
            let (start, rows) = self.sequences[sequence];
            let (blocks, dim) = ((start + rows) / self.index.block, self.index.dim);
            let mut keys = made(self, blocks * dim, 100 + sequence as u64);
            if NAN < blocks {
                keys[NAN * dim] = f32::NAN;
            }
            let [first, copy] = TIE;
            if copy < blocks {
                keys.copy_within(first * dim..(first + 1) * dim, copy * dim);
            }
            keys
        }

        /// Its rows, of every sequence.
        fn rows(&self) -> usize {
            self.sequences.iter().map(|&(_, rows)| rows).sum()
        }

        /// Its rows' index queries, `heads · dim` each.
        fn queries(&self) -> Vec<f32> {
            made(self, self.rows() * self.index.heads * self.index.dim, 1)
        }

        /// Its rows' head weights.
        fn weights(&self) -> Vec<f32> {
            made(self, self.rows() * self.index.heads, 2)
        }

        /// Its [`Inputs`] on `b`.
        fn inputs<B: Backend>(&self, b: &B) -> Inputs<B> {
            let pooled = (0..self.sequences.len()).map(|sequence| {
                let keys = [self.pooled(sequence), vec![0.0; self.index.dim]].concat();
                device::upload(b, self.dtype, &keys)
            });
            Inputs {
                queries: device::upload(b, self.dtype, &self.queries()),
                weights: device::upload(b, self.dtype, &self.weights()),
                pooled: pooled.collect(),
            }
        }

        /// Each sequence's pooled keys, as `inputs` holds them.
        fn held<'a, B: Backend>(&self, inputs: &'a Inputs<B>) -> Vec<CacheRows<'a, B>> {
            let held =
                (inputs.pooled.iter().zip(self.sequences)).map(|(buffer, &(start, rows))| {
                    CacheRows {
                        buffer,
                        start: 0,
                        rows: (start + rows) / self.index.block,
                    }
                });
            held.collect()
        }

        /// Each row's scores of the blocks it sees, by [`defined`], with their sizes.
        fn defined(&self, profile: Profile) -> Vec<Vec<(f64, f64)>> {
            let (index, (heads, dim)) = (&self.index, (self.index.heads, self.index.dim));
            let (queries, weights) = (self.queries(), self.weights());
            let mut row = 0;
            let mut all = Vec::new();
            for (sequence, &(start, rows)) in self.sequences.iter().enumerate() {
                let pooled = self.pooled(sequence);
                for place in start..start + rows {
                    let inputs = (
                        &queries[row * heads * dim..][..heads * dim],
                        &weights[row * heads..][..heads],
                    );
                    let blocks = (place + 1) / index.block;
                    let scores = (0..blocks).map(|block| {
                        let key = &pooled[block * dim..][..dim];
                        defined((index, self.dtype, profile), inputs, key)
                    });
                    all.push(scores.collect());
                    row += 1;
                }
            }
            all
        }
    }

    /// A block's score for a row in `profile`, in `f64`, from the row's index `queries` (`heads · dim`) and head `weights` (`heads`) and
    /// its pooled `key`, as GLM-5's index defines it; and how large its terms are, which bounds what rounding can change of it. A replay
    /// rounds to `T`, `dtype`, as `rheon-layers`' latent attention says: each product, weight and term, and their sum in lanes.
    #[expect(
        clippy::cast_possible_truncation,
        reason = "rounds to `T` through `f32`"
    )]
    fn defined(
        (index, dtype, profile): (&PooledIndex, DType, Profile),
        (queries, weights): (&[f32], &[f32]),
        key: &[f32],
    ) -> (f64, f64) {
        let t = |v: f64| f64::from(dtype.round(v as f32));
        let relu = |v: f64| if v.is_nan() || v > 0.0 { v } else { 0.0 };
        let (heads, dim) = (index.heads, index.dim);
        let root = |n: usize| f64::from(u32::try_from(n).unwrap()).sqrt().recip();
        let products = (0..heads).map(|h| {
            let q = &queries[h * dim..][..dim];
            let terms = q
                .iter()
                .zip(key)
                .map(|(&q, &k)| f64::from(q) * f64::from(k));
            let size: f64 = terms.clone().map(f64::abs).sum();
            (terms.sum::<f64>(), size)
        });
        let products: Vec<(f64, f64)> = products.collect();
        let size = (products.iter().zip(weights))
            .map(|(&(_, size), &w)| size * f64::from(w).abs())
            .sum::<f64>();

        if profile == Native {
            let [w_scale, scale] = [heads, dim].map(root);
            let terms = (products.iter().zip(weights))
                .map(|(&(dot, _), &w)| f64::from(w) * w_scale * relu(dot * scale));
            return (terms.sum(), size * w_scale * scale);
        }

        // Each head's term, rounded; then the heads in lanes of every 8th or 32nd, each sum rounded, and the lanes one after another,
        // rounded each time, or 32 of them as a balanced tree in `f32`, rounded once.
        let scale = t(root(heads * dim));
        let terms: Vec<f64> = (products.iter().zip(weights))
            .map(|(&(dot, _), &w)| t(t(f64::from(w) * scale) * relu(t(dot))))
            .collect();
        (interleaved(t, &terms), size * scale)
    }

    /// Heads' `terms` added as a replay adds them, each sum rounded by `t`: in lanes of every 8th head (or all, if fewer) under 32 heads
    /// and every 32nd from 32 on; then 8 lanes one after another, rounded each time, or 32 as a balanced tree in `f32`, neighbours first,
    /// rounded once.
    pub fn interleaved(t: impl Fn(f64) -> f64, terms: &[f64]) -> f64 {
        let width = if terms.len() < 32 {
            terms.len().min(8)
        } else {
            32
        };
        let mut lanes = vec![0.0; width];
        for (h, term) in terms.iter().enumerate() {
            lanes[h % width] = t(term + lanes[h % width]);
        }
        if width < 32 {
            return lanes[1..].iter().fold(lanes[0], |sum, lane| t(lane + sum));
        }
        t(tree(&lanes))
    }

    /// The sum of `lanes`, a power of two of them, as a balanced tree, each addition in `f32`.
    #[expect(clippy::cast_possible_truncation, reason = "adds in `f32`")]
    fn tree(lanes: &[f64]) -> f64 {
        if let [one] = lanes {
            return *one;
        }
        let (first, second) = lanes.split_at(lanes.len() / 2);
        f64::from((tree(first) + tree(second)) as f32)
    }

    /// How far a device's score may be from [`defined`]'s, of terms of `size`: a few steps of `T` in a replay of `bf16`, of `f32`
    /// otherwise.
    fn slack(dtype: DType, profile: Profile, size: f64) -> f64 {
        let step = if dtype == DType::BF16 && profile == Replay {
            2.0_f64.powi(-8)
        } else {
            2.0_f64.powi(-20)
        };
        4.0 * step * size + f64::from(f32::MIN_POSITIVE)
    }

    /// Runs `encode` on `b` in a batch of its own.
    fn run<B: Backend>(b: &B, encode: impl FnOnce(&mut B::Batch)) {
        let queue = b.new_queue().unwrap();
        let mut batch = queue.batch();
        encode(&mut batch);
        queue.commit(batch).wait_host().unwrap();
    }

    /// Each row's scores on `b` of the blocks it sees, by [`IndexScores`] in GLM-5's settings in `profile`, from `inputs` of `case`.
    fn scores<B: Picks>(
        b: &B,
        case: &Scored,
        inputs: &Inputs<B>,
        profile: Profile,
    ) -> Vec<Vec<f32>> {
        let held = case.held(inputs);
        let counts: Vec<usize> = (case.places().iter())
            .map(|p| (p + 1) / case.index.block)
            .collect();
        let most = counts.iter().copied().max().unwrap().max(1);
        let rows = case.rows();
        let all = |buffer| CacheRows {
            buffer,
            start: 0,
            rows,
        };
        let sequences: Vec<ScoredRows<'_, B>> = (held.iter().zip(case.sequences))
            .map(|(keys, &(_, rows))| ScoredRows {
                rows,
                keys: vec![CacheRows { ..*keys }],
            })
            .collect();
        let params = case.index.score_params(case.dtype, profile, most);
        let mut out = device::f32s(b, rows * most);
        let (q, w) = (all(&inputs.queries), all(&inputs.weights));
        run(b, |batch| {
            let scored = b.index_scores(batch, &params, &q, &w, &sequences, &counts, &mut out);
            scored.unwrap();
        });
        let got = device::read(b, DType::F32, &out);
        (got.chunks(most).zip(&counts))
            .map(|(row, &count)| row[..count].to_vec())
            .collect()
    }

    /// Each row's scores of the blocks it sees by [`IndexScores`] in GLM-5's settings, near [`defined`]'s: NaN where they are.
    pub fn scores_are_near_those_defined<B: Picks>(b: &B) {
        let mut compared = 0;
        for case in scored() {
            let inputs = case.inputs(b);
            for profile in [Native, Replay] {
                let got = scores(b, &case, &inputs, profile);
                for (row, want) in case.defined(profile).iter().enumerate() {
                    for (block, &(want, size)) in want.iter().enumerate() {
                        let name = format!("{}, {profile:?}, row {row}, block {block}", case.name);
                        let got = f64::from(got[row][block]);
                        if want.is_nan() {
                            assert!(got.is_nan(), "{name}: {got}");
                        } else {
                            let slack = slack(case.dtype, profile, size);
                            assert!((got - want).abs() <= slack, "{name}: {got}, defined {want}");
                        }
                        compared += 1;
                    }
                }
            }
        }
        assert!(compared > 0);
    }

    /// The places each row reads, as [`latent_places`] gives them on `b`: a row of `topk` places or fewer reads every place; one past it
    /// reads its best blocks by the backend's own scores, best first, then its unfinished block. The best are sorted here: a higher
    /// score first, NaN last, and of equal scores the earlier block, so that NaN blocks are picked when too few others are seen. A step
    /// where no row is past `topk` has no places.
    pub fn picks_are_the_best_by_their_scores<B: Picks>(b: &B) {
        let (mut ranked, mut unranked) = (0, 0);
        for case in scored() {
            let index = case.index;
            let inputs = case.inputs(b);
            let held = case.held(&inputs);
            let indexed: Vec<IndexedRows<'_, B>> = (held.iter().zip(case.sequences))
                .map(|(keys, &(start, rows))| IndexedRows {
                    span: Span { start, rows },
                    pooled: vec![vec![CacheRows { ..*keys }]],
                })
                .collect();
            let places = case.places();
            for profile in [Native, Replay] {
                let mut got = None;
                run(b, |batch| {
                    let settings = (&index, case.dtype, profile);
                    let scored = (&inputs.queries, &inputs.weights);
                    got = latent_places(b, batch, settings, scored, &indexed).unwrap();
                });
                let past = |place: usize| place + 1 > index.topk;
                let ranks = places.iter().any(|&place| past(place));
                assert_eq!(got.is_some(), ranks, "{}, {profile:?}", case.name);
                let Some(got) = got else {
                    unranked += 1;
                    continue;
                };
                let got = words(&device::read_bytes(b, &got));
                let scores = scores(b, &case, &inputs, profile);
                for (row, &place) in places.iter().enumerate() {
                    let name = format!("{}, {profile:?}, row {row}", case.name);
                    let read = &got[row * index.picks()..(row + 1) * index.picks()];
                    let n = place + 1;

                    // Every place; or the best blocks' places, then those of the unfinished block.
                    let want: Vec<u32> = if past(place) {
                        ranked += 1;
                        let row = &scores[row];
                        let tie = (row.get(TIE[0]).zip(row.get(TIE[1])))
                            .is_none_or(|(first, copy)| first.to_bits() == copy.to_bits());
                        assert!(tie, "{name}: a copy's score");
                        let keep = index.topk / index.block;
                        let best = best(row);
                        let picked = best[..keep].iter().flat_map(|&block| {
                            (block * index.block..(block + 1) * index.block).map(word)
                        });
                        let unfinished = (n / index.block * index.block..n).map(word);
                        picked.chain(unfinished).collect()
                    } else {
                        (0..n).map(word).collect()
                    };
                    let want = want.into_iter().chain(iter::repeat(UNPICKED));
                    assert!(
                        read.iter().copied().eq(want.take(read.len())),
                        "{name}: {read:?}"
                    );
                }
            }
        }
        assert!(ranked > 0 && unranked > 0);
    }

    /// A row's blocks sorted by their `scores`: a higher score first, NaN last, and of equal scores the earlier block.
    fn best(scores: &[f32]) -> Vec<usize> {
        let mut blocks: Vec<usize> = (0..scores.len()).collect();
        blocks.sort_by(|&a, &b| {
            let (sa, sb) = (scores[a], scores[b]);
            let by_score = match (sa.is_nan(), sb.is_nan()) {
                (true, true) => Ordering::Equal,
                (true, false) => Ordering::Greater,
                (false, true) => Ordering::Less,
                (false, false) => sb.partial_cmp(&sa).unwrap(),
            };
            by_score.then(a.cmp(&b))
        });
        blocks
    }

    fn word(place: usize) -> u32 {
        u32::try_from(place).unwrap()
    }

    /// Little-endian `u32`s.
    fn words(bytes: &[u8]) -> Vec<u32> {
        let words = bytes.as_chunks::<4>().0.iter();
        words.map(|w| u32::from_le_bytes(*w)).collect()
    }
}

#[test]
fn index_scores_are_near_those_defined_on_the_cpu() {
    picks::scores_are_near_those_defined(&Cpu::new());
}

#[test]
fn picks_are_the_best_by_their_scores_on_the_cpu() {
    picks::picks_are_the_best_by_their_scores(&Cpu::new());
}

/// The host's sum of a replay's heads adds lanes as a device does: 32 neighbours first in `f32`, where they cancel; under 32 heads,
/// every eighth first, one after another.
#[test]
#[expect(
    clippy::cast_possible_truncation,
    reason = "rounds to `T` through `f32`"
)]
fn the_hosts_lanes_add_as_a_devices() {
    let f32s = |v: f64| f64::from(DType::F32.round(v as f32));
    let bf16 = |v: f64| f64::from(DType::BF16.round(v as f32));
    let mut terms = vec![0.0; 32];
    terms[..4].copy_from_slice(&[1e8, 1.0, -1e8, 1.0]);
    assert_eq!(
        picks::interleaved(f32s, &terms).to_bits(),
        0.0_f64.to_bits()
    );

    // Further apart, they don't cancel.
    terms[..4].copy_from_slice(&[1e8, -1e8, 1.0, 1.0]);
    assert_eq!(
        picks::interleaved(f32s, &terms).to_bits(),
        2.0_f64.to_bits()
    );

    let mut terms = vec![0.0; 9];
    (terms[0], terms[1], terms[8]) = (256.0, 1.0, -256.0);
    assert_eq!(
        picks::interleaved(bf16, &terms).to_bits(),
        1.0_f64.to_bits()
    );
}

#[cfg(target_os = "macos")]
mod metal {
    use std::fs;

    use rheon_backend_cpu::Backend as Cpu;
    use rheon_backend_metal::Backend;
    use rheon_core::Profile::{self, Native, Replay};
    use rheon_testing::values::close_to_largest;
    use serde_json::Value;

    use super::{Layer, Step, about_glm5s_topk, every_case, picks, rows_are_their_own, written};

    /// Every step of every case in each profile, as recorded on Metal, on the kind of GPU they were recorded on.
    #[test]
    fn steps_are_those_recorded_on_metal() {
        let gpu = rheon_backend_metal::architecture().unwrap();
        for profile in [Native, Replay] {
            let got = written(&Backend::new().unwrap(), profile);
            let name = format!("latent_parts_{profile:?}_metal");
            rheon_testing::recorded!().check_gpu_tensors(&gpu, &name, &got);
        }
    }

    /// Every step of every case in each profile, from the CPU's caches, near the CPU's: the output and what each sequence's step wrote.
    #[test]
    fn steps_are_near_the_cpus() {
        let (backend, cpu) = (Backend::new().unwrap(), Cpu::new());
        for case in every_case() {
            let (on_metal, on_cpu) = (Layer::new(&backend, &case), Layer::new(&cpu, &case));
            for &profile in case.profiles() {
                case.each_step(&on_cpu, profile, |at, step| {
                    let want = step.run(&cpu);
                    let got = Step {
                        case: step.case,
                        layer: &on_metal,
                        arithmetic: step.arithmetic,
                        caches: step.caches,
                        chunks: step.chunks,
                        x: step.x,
                    }
                    .run(&backend);
                    let name = format!("{}, {profile:?}, step {at}", case.name);
                    close_to_largest(&name, case.dtype, &got.out, &want.out);
                    for (got, want) in got.next.iter().flatten().zip(want.next.iter().flatten()) {
                        close_to_largest(&name, case.dtype, got, want);
                    }
                    want
                });
            }
        }
    }

    /// The kernels that the first step of the case named launches, in `profile`, as Metal notes them: each one's name once a launch.
    fn launched(name: &str, profile: Profile) -> Vec<String> {
        let cases = about_glm5s_topk();
        let case = cases.iter().find(|case| case.name == name).unwrap();
        let file = tempfile::NamedTempFile::new().unwrap();
        let backend = Backend::new().unwrap().with_gpu_times(file.path()).unwrap();
        let layer = Layer::new(&backend, case);
        let caches = case.caches();
        let chunks = super::layers::chunks(case.steps[0], profile);
        let total: usize = chunks.iter().flatten().map(|chunk| chunk.rows).sum();
        let step = Step {
            case,
            layer: &layer,
            arithmetic: case.arithmetic(profile, total),
            caches: &caches,
            chunks: &chunks,
            x: &case.values(total * super::HIDDEN, 2000, 2.0),
        };
        step.run(&backend);
        // The step is waited for, so the file has its lines once the backend has gone.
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
            let unranked = launched("prompt_512", profile);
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
            let ranked = launched("across_topk", profile);
            assert!(count(&ranked, "place_picks") > 0, "{profile:?}");
            assert!(count(&ranked, "check_picks") > 0, "{profile:?}");
            let gathered = count(&ranked, "gather_picked");
            assert_eq!(gathered > 0, profile == Replay, "{profile:?}: {gathered}");
        }
    }

    #[test]
    fn rows_are_their_own_on_metal() {
        rows_are_their_own(&Backend::new().unwrap());
    }

    #[test]
    fn index_scores_are_near_those_defined_on_metal() {
        picks::scores_are_near_those_defined(&Backend::new().unwrap());
    }

    #[test]
    fn picks_are_the_best_by_their_scores_on_metal() {
        picks::picks_are_the_best_by_their_scores(&Backend::new().unwrap());
    }
}
