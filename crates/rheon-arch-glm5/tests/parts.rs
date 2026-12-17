//! GLM-5's latent attention by parts on Metal, against MLX's answers for its sparse layers (`rheon-backend-metal`'s
//! `fixtures/generate_attn.py`): on the kind of GPU MLX's answers were made on, every byte of theirs. Their gates are added as by a matrix
//! stored by inputs. Also against the whole op on the same inputs: whatever the GPU, every byte it gives.

#![cfg(target_os = "macos")]

use std::assert_matches;

use rheon_arch_glm5::mixers::{LatentParts, latent_by_parts};
use rheon_backend_metal::{Backend, Buffer, Queue};
use rheon_core::{
    Backend as _, Batch as _, BatchId, Completion as _, DType, Dense, DenseMatrix, Error, Profile,
    QuantFormat, Queue as _, Result, TensorDesc, TensorView,
};
use rheon_layers::{
    attn::{
        CacheRows, Chunk, IndexState, IndexWeights, LatentArithmetic, LatentAttention,
        LatentParams, LatentState, LatentWeights, PooledIndex, Rounding,
    },
    base::{ExactGroupedLinear, ExactLinear, Linear},
};
use rheon_quant_mlx::{Affine, AffineParams, AffineTensors};
use rheon_weights_safetensors::Safetensors;

type File = Safetensors<Vec<u8>>;

/// MLX's answers.
fn open() -> File {
    rheon_backend_metal::testing::fixtures().file("mlx_attn")
}

/// A sparse layer of MLX's answers, reading each row's unfinished block: its name, its sizes, where it rounds, and whether its rows read
/// what MLX's did. Its caches are MLX's whatever its rows read.
struct Case {
    name: &'static str,
    params: LatentParams,
    rounding: Rounding,
    rows: usize,
    reads_as_mlx: bool,
}

/// Every such layer: one unquantized, one quantized but its gate, one quantized throughout; and one of `f32`, whose gates the order of
/// their terms tells apart, which MLX's leaves out the unfinished block and this one reads.
fn cases(file: &File) -> Vec<Case> {
    let index = |heads, dim, topk, block| PooledIndex {
        heads,
        dim,
        topk,
        block,
        tail: true,
    };
    // Name, heads, widths of a query, a value and a latent, the index, where it rounds, and whether MLX's index has a tail.
    let layers = [
        (
            "sparse_once",
            [4, 6, 5, 128],
            index(32, 16, 8, 4),
            Rounding::Once,
            true,
        ),
        (
            "quantized",
            [4, 64, 64, 128],
            index(32, 16, 8, 4),
            Rounding::Once,
            true,
        ),
        (
            "blocks",
            [4, 6, 5, 512],
            index(32, 8, 8, 2),
            Rounding::Once,
            true,
        ),
        (
            "sparse_staged",
            [16, 6, 5, 100],
            index(9, 12, 6, 2),
            Rounding::Staged,
            false,
        ),
    ];
    let case = |(name, [heads, query, value, latent], index, rounding, reads_as_mlx): (
        &'static str,
        [usize; 4],
        PooledIndex,
        Rounding,
        bool,
    )| {
        let x = file.get(&format!("{name}.x")).unwrap();
        let [rows, hidden] = x.desc().shape[..] else {
            panic!("not rows")
        };
        Case {
            name,
            params: LatentParams {
                dtype: x.desc().dtype,
                hidden,
                heads,
                query,
                value,
                latent,
                norm_eps: 1e-5,
                index: Some(index),
            },
            rounding,
            rows,
            reads_as_mlx,
        }
    };
    layers.into_iter().map(case).collect()
}

impl Case {
    fn get<'a>(&self, file: &'a File, part: &str) -> TensorView<'a> {
        file.get(&format!("{}.{part}", self.name)).unwrap()
    }

    /// Its weights, each matrix made by `matrix` of its name.
    fn weights<B: Linear<Q>, Q: QuantFormat>(
        &self,
        b: &B,
        file: &File,
        matrix: impl Fn(&str) -> B::Matrix,
    ) -> LatentWeights<B::Matrix, B> {
        let buffer = |name: &str| b.upload(&self.get(file, name)).unwrap();
        let heads = |name: &str| {
            let heads = 0..self.params.heads;
            heads
                .map(|head| matrix(&format!("{name}.{head}")))
                .collect()
        };
        LatentWeights {
            q_a: matrix("q_a"),
            q_norm: buffer("q_norm"),
            q_b: matrix("q_b"),
            kv_a: matrix("kv_a"),
            kv_norm: buffer("kv_norm"),
            keys: heads("keys"),
            values: heads("values"),
            o: matrix("o"),
            index: Some(IndexWeights {
                query: matrix("query"),
                key: matrix("key"),
                key_norm: buffer("key_norm"),
                key_bias: buffer("key_bias"),
                weight: matrix("weight"),
                gate: matrix("gate"),
                offsets: buffer("offsets"),
            }),
        }
    }

    /// Its weights in MLX's affine format: matrices with scales and biases in 4 bits, groups of 64.
    fn affine(
        &self,
        b: &Backend,
        file: &File,
    ) -> LatentWeights<<Backend as Linear<Affine>>::Matrix, Backend> {
        self.weights::<_, Affine>(b, file, |name| {
            let get = |part: &str| file.get(&format!("{}.{name}.{part}", self.name));
            let weight = get("weight").unwrap();
            let tensors = match (get("scales"), get("biases")) {
                (Some(scales), Some(biases)) => AffineTensors::Quantized {
                    shape: [weight.desc().shape[0], weight.desc().shape[1] * 8],
                    weight,
                    scales,
                    biases,
                    params: AffineParams::new(4, 64).unwrap(),
                },
                _ => AffineTensors::Dense(DenseMatrix::new(weight).unwrap().into()),
            };
            Linear::<Affine>::matrix(b, &tensors).unwrap()
        })
    }

    /// Its weights unquantized, if they all are.
    fn dense(
        &self,
        b: &Backend,
        file: &File,
    ) -> LatentWeights<<Backend as Linear<Dense>>::Matrix, Backend> {
        self.weights::<_, Dense>(b, file, |name| {
            let weight = file.get(&format!("{}.{name}.weight", self.name)).unwrap();
            Linear::<Dense>::matrix(b, &DenseMatrix::new(weight).unwrap().into()).unwrap()
        })
    }
}

/// How a layer runs.
#[derive(Clone, Copy)]
enum How {
    Whole,
    ByParts,
}

/// Where a step finds a sequence's caches: each in a buffer of its own, with the step's rows in another; in one with the step's right
/// behind it; or in three, with the step's in another.
#[derive(Clone, Copy, Debug)]
enum Layout {
    Apart,
    Adjacent,
    Segmented,
}

/// A sequence's caches: its latents, index keys, gates and pooled keys, each its rows' bytes in order.
#[derive(Clone, Debug, Default, PartialEq)]
struct Cache([Vec<u8>; 4]);

/// The outputs of a run's steps, one after another, and the caches they wrote.
type Written = (Vec<u8>, Cache);

/// Runs `case` in `profile` on its rows, a step of each of `sizes` after the last, as `how` says, with weights in format `Q`; returns
/// the outputs, one after another, and the caches the steps wrote.
fn run<Q: QuantFormat>(
    b: &Backend,
    (case, file): (&Case, &File),
    weights: &LatentWeights<<Backend as Linear<Q>>::Matrix, Backend>,
    (profile, how): (Profile, How),
    sizes: &[usize],
) -> Result<Written>
where
    Backend: LatentAttention<Q> + LatentParts<Q>,
{
    let queue = b.new_queue()?;
    let how = (profile, how, Layout::Apart);
    let (ran, _) = run_on(b, &queue, (case, file), weights, how, sizes)?;
    Ok(ran)
}

/// As [`run`], on `queue`, with the caches as `layout` has them; also returns each step's batch.
fn run_on<Q: QuantFormat>(
    b: &Backend,
    queue: &Queue,
    (case, file): (&Case, &File),
    weights: &LatentWeights<<Backend as Linear<Q>>::Matrix, Backend>,
    (profile, how, layout): (Profile, How, Layout),
    sizes: &[usize],
) -> Result<(Written, Vec<BatchId>)>
where
    Backend: LatentAttention<Q> + LatentParts<Q>,
{
    let (p, index) = (&case.params, case.params.index.unwrap());
    let size = p.dtype.size_bytes();
    let widths = [p.latent, index.dim, index.dim, index.dim].map(|width| width * size);
    let x = case.get(file, "x");
    let row = p.hidden * size;
    let mut cache = Cache::default();
    let mut outputs = Vec::new();
    let mut start = 0;
    let mut batches = Vec::new();
    for &rows in sizes {
        // What is held, and room for what the step writes, of other bytes.
        let completed = index.completed(start, rows);
        let room = [rows, rows, rows, completed];
        let (held, mut next) = laid_out(b, layout, &cache, widths, room);
        let held_rows = |part: usize| {
            let parts = held[part].iter().map(|(buffer, rows)| CacheRows {
                buffer,
                start: 0,
                rows: *rows,
            });
            parts.collect::<Vec<_>>()
        };
        let [latents, keys, gates, pooled] = &mut next[..] else {
            unreachable!()
        };
        let mut states = [LatentState {
            chunks: vec![Chunk {
                rows,
                // Rows of the native profile round once.
                rounding: match profile {
                    Profile::Native => Rounding::Once,
                    Profile::Replay => case.rounding,
                },
            }],
            latents: held_rows(0),
            next_latents: latents,
            index: Some(IndexState {
                keys: held_rows(1),
                gates: held_rows(2),
                pooled: held_rows(3),
                next_keys: keys,
                next_gates: gates,
                next_pooled: (completed > 0).then_some(pooled),
            }),
        }];
        let x = upload(b, &x.bytes()[start * row..(start + rows) * row]);
        let mut out = upload(b, &vec![0x33; rows * row]);

        let mut batch = queue.batch();
        batches.push(batch.id());
        let arithmetic = LatentArithmetic {
            profile,
            ..LatentArithmetic::default()
        };
        let operands = (p, weights, &arithmetic, &x);
        match how {
            How::Whole => b.latent_attention(
                &mut batch,
                operands.0,
                operands.1,
                operands.2,
                operands.3,
                &mut states,
                &mut out,
            ),
            How::ByParts => latent_by_parts::<_, Q>(
                b,
                &mut batch,
                operands.0,
                operands.1,
                operands.2,
                operands.3,
                &mut states,
                &mut out,
            ),
        }?;
        queue.commit(batch).wait_host()?;
        drop(states);

        outputs.extend(out.to_bytes());
        for (part, (kept, written)) in cache.0.iter_mut().zip(&next).enumerate() {
            kept.extend(&written.to_bytes()[..room[part] * widths[part]]);
        }
        start += rows;
    }
    assert_eq!(start, case.rows);
    Ok(((outputs, cache), batches))
}

/// A buffer of `bytes`, or of other bytes if there are none.
fn upload(b: &Backend, bytes: &[u8]) -> Buffer {
    let bytes = if bytes.is_empty() {
        vec![0x77; 2]
    } else {
        bytes.to_vec()
    };
    let desc = TensorDesc::new(DType::U8, [bytes.len()]);
    b.upload(&TensorView::new(desc, &bytes).unwrap()).unwrap()
}

/// A sequence's `cache` of rows `widths` bytes wide as `layout` has it, each part's buffers and their rows; and room for `room` rows of
/// each, of other bytes.
fn laid_out(
    b: &Backend,
    layout: Layout,
    cache: &Cache,
    widths: [usize; 4],
    room: [usize; 4],
) -> (Vec<Vec<(Buffer, usize)>>, Vec<Buffer>) {
    let segments = match layout {
        Layout::Segmented => 3,
        Layout::Apart | Layout::Adjacent => 1,
    };
    let held: Vec<Vec<(Buffer, usize)>> = (0..4)
        .map(|part| {
            let (bytes, width) = (&cache.0[part], widths[part]);
            let rows = bytes.len() / width;
            if rows == 0 {
                return vec![(upload(b, &[]), 0)];
            }
            let buffer = |bytes: &[u8]| match layout {
                Layout::Adjacent => {
                    let desc = TensorDesc::new(DType::U8, [bytes.len()]);
                    let mut buffer = b.alloc_with_room(&desc, room[part] * width).unwrap();
                    buffer.overwrite(bytes).unwrap();
                    buffer
                }
                Layout::Apart | Layout::Segmented => upload(b, bytes),
            };
            let segments = bytes.chunks(rows.div_ceil(segments) * width);
            segments
                .map(|segment| (buffer(segment), segment.len() / width))
                .collect()
        })
        .collect();

    // Adjacent rows' room right behind them.
    let next = (0..4)
        .map(|part| {
            let other = vec![0x55; room[part] * widths[part]];
            let behind = match (layout, &held[part][..]) {
                (Layout::Adjacent, [(before, rows)]) if *rows > 0 && room[part] > 0 => {
                    let desc = TensorDesc::new(DType::U8, [other.len()]);
                    let next = b.alloc_after(before, &desc).unwrap();
                    Some(next.expect("room right behind the rows"))
                }
                _ => None,
            };
            match behind {
                Some(mut next) => {
                    next.overwrite(&other).unwrap();
                    next
                }
                None => upload(b, &other),
            }
        })
        .collect();
    (held, next)
}

/// Checks `got`, the outputs and caches of all of `case`'s rows, against MLX's, every byte, on the kind of GPU they were made on: the
/// outputs if its rows read what MLX's did.
fn like_mlx(case: &Case, file: &File, (out, cache): &(Vec<u8>, Cache), name: &str) {
    let (gpu, made_on) = (
        rheon_backend_metal::architecture().unwrap(),
        &file.metadata()["gpu"],
    );
    if gpu != *made_on {
        eprintln!("skipped: MLX's answers were made on {made_on}, and this GPU is {gpu}");
        return;
    }
    if case.reads_as_mlx {
        assert!(*out == case.get(file, "out").bytes(), "{name}: the outputs");
    }
    let parts = ["latents", "index_keys", "gates", "pooled"];
    for (got, part) in cache.0.iter().zip(parts) {
        assert!(*got == case.get(file, part).bytes(), "{name}: {part}");
    }
}

/// Each case's rows in steps of all of them, of one, and of three then the rest.
fn splits(case: &Case) -> [Vec<usize>; 3] {
    [vec![case.rows], vec![1; case.rows], vec![3, case.rows - 3]]
}

/// Each case by parts in affine weights in a replay, in [`splits`]: MLX's bytes. Its gate is added as by a matrix stored by inputs, as
/// MLX adds it, which in `f32` only `matmul_by_inputs` gives.
#[test]
fn by_parts_give_mlxs_answers() {
    let b = Backend::new().unwrap();
    let file = open();
    for case in cases(&file) {
        let weights = case.affine(&b, &file);
        for sizes in &splits(&case) {
            let how = (Profile::Replay, How::ByParts);
            let parts = run::<Affine>(&b, (&case, &file), &weights, how, sizes).unwrap();
            like_mlx(&case, &file, &parts, &format!("{}, {sizes:?}", case.name));
        }
    }
}

/// Each case by parts in affine weights, in both profiles and [`splits`]: the whole op's bytes.
#[test]
fn by_parts_give_the_whole_ops_answers() {
    let b = Backend::new().unwrap();
    let file = open();
    for case in cases(&file) {
        let weights = case.affine(&b, &file);
        for profile in [Profile::Replay, Profile::Native] {
            for sizes in &splits(&case) {
                let name = format!("{}, {profile:?}, {sizes:?}", case.name);
                let run = |how| run::<Affine>(&b, (&case, &file), &weights, (profile, how), sizes);
                let (whole, parts) = (run(How::Whole).unwrap(), run(How::ByParts).unwrap());
                assert!(parts.0 == whole.0, "{name}: the outputs");
                assert!(parts.1 == whole.1, "{name}: the caches");
            }
        }
    }
}

/// The rows of `case`'s steps: one of the rows of a few blocks past `topk`, then decode steps that rank their blocks, the first of which
/// completes a block.
fn ranked(case: &Case) -> Vec<usize> {
    let index = case.params.index.unwrap();
    let first = (index.topk + 2 * index.block).next_multiple_of(index.block) - 1;
    assert!(index.completed(first, 1) > 0 && case.rows > first + 1);
    [first]
        .into_iter()
        .chain(vec![1; case.rows - first])
        .collect()
}

/// Decode steps that rank their blocks by parts give the same bytes wherever their sequence's caches are: in buffers of their own, in
/// one that the step's rows follow, or in segments.
#[test]
fn ranked_decode_steps_by_parts_are_the_same_in_any_layout() {
    let b = Backend::new().unwrap();
    let queue = b.new_queue().unwrap();
    let file = open();
    let case = cases(&file).into_iter().next().unwrap();
    let weights = case.affine(&b, &file);
    let sizes = ranked(&case);
    for profile in [Profile::Replay, Profile::Native] {
        let [apart, adjacent, segmented] = [Layout::Apart, Layout::Adjacent, Layout::Segmented]
            .map(|layout| {
                let how = (profile, How::ByParts, layout);
                let run = run_on::<Affine>(&b, &queue, (&case, &file), &weights, how, &sizes);
                run.unwrap().0
            });
        assert!(adjacent == apart, "{profile:?}: adjacent");
        assert!(segmented == apart, "{profile:?}: segmented");
    }
}

/// Decode steps that rank their blocks, one of which completes a block, give the whole op's bytes by parts wherever their sequence's
/// caches are: in buffers of their own, in one that the step's rows follow, or in segments. On the device each takes no more steps, each
/// waiting for the one before, than the whole op and as many more as were counted with copies of rows of whole words by blits. Each
/// blit is a step of its own that ends the launches' encoder, where the whole op copies by a kernel among its launches: the step's
/// latents, keys and gates kept, the rows joined to pool a block, and a cache in segments joined; and the check of its picks, which
/// the whole op places itself.
#[test]
fn ranked_decode_steps_by_parts_are_the_whole_ops_in_any_layout() {
    let b = Backend::new().unwrap();
    let queue = b.new_timed_queue().unwrap();
    let file = open();
    let case = cases(&file).into_iter().next().unwrap();
    let weights = case.affine(&b, &file);
    let sizes = ranked(&case);
    let first = sizes[0];
    // Steps by parts past the whole op's, at most, as counted.
    let more = |layout| match layout {
        Layout::Apart | Layout::Adjacent => 7,
        Layout::Segmented => 14,
    };
    for layout in [Layout::Apart, Layout::Adjacent, Layout::Segmented] {
        for profile in [Profile::Replay, Profile::Native] {
            let [whole, parts] = [How::Whole, How::ByParts].map(|how| {
                let how = (profile, how, layout);
                let run = run_on::<Affine>(&b, &queue, (&case, &file), &weights, how, &sizes);
                let (ran, batches) = run.unwrap();
                let steps = batches[1..].iter().map(|&batch| {
                    let times = queue.take_times(batch);
                    assert!(!times.is_empty(), "a decode step's times");
                    times.iter().map(|ran| ran.steps).sum::<usize>()
                });
                (ran, steps.collect::<Vec<_>>())
            });
            let name = format!("{layout:?}, {profile:?}");
            assert!(parts.0 == whole.0, "{name}");
            for (at, (parts, whole)) in parts.1.iter().zip(&whole.1).enumerate() {
                assert!(
                    *parts <= whole + more(layout),
                    "{name}, at {}: {parts} steps by parts, {whole} whole",
                    first + at
                );
            }
        }
    }
}

/// The layers by parts whose matrices are all unquantized, through the format that claims its products are exact: each row alone gives
/// what all of them do, and MLX's answers.
#[test]
fn dense_layers_by_parts_are_exact() {
    fn exact<B: ExactLinear<Dense> + ExactGroupedLinear<Dense> + LatentParts<Dense>>(_: &B) {}
    let b = Backend::new().unwrap();
    exact(&b);
    let file = open();
    let unquantized = ["sparse_once", "sparse_staged"];
    for case in cases(&file)
        .iter()
        .filter(|case| unquantized.contains(&case.name))
    {
        let weights = case.dense(&b, &file);
        let run = |sizes: &[usize]| {
            let how = (Profile::Replay, How::ByParts);
            run::<Dense>(&b, (case, &file), &weights, how, sizes).unwrap()
        };
        let rows = run(&vec![1; case.rows]);
        let all = run(&[case.rows]);
        assert!(rows == all, "{}", case.name);
        like_mlx(case, &file, &all, case.name);
    }
}

/// A matrix of another shape than the layer's sizes give is refused, though its bytes would be read as as many rows: a gate of half
/// its outputs and half its inputs.
#[test]
fn matrices_of_other_shapes_are_refused() {
    let b = Backend::new().unwrap();
    let file = open();
    let case = cases(&file).into_iter().next().unwrap();
    let mut weights = case.affine(&b, &file);
    let [dim, hidden] = [16, 32];
    let half = TensorView::new(
        TensorDesc::new(DType::BF16, [dim / 2, hidden / 2]),
        &case.get(&file, "gate.weight").bytes()[..dim / 2 * hidden / 2 * 2],
    )
    .unwrap();
    let gate = AffineTensors::Dense(DenseMatrix::new(half).unwrap().into());
    weights.index.as_mut().unwrap().gate = Linear::<Affine>::matrix(&b, &gate).unwrap();
    let how = (Profile::Replay, How::ByParts);
    let refused = run::<Affine>(&b, (&case, &file), &weights, how, &[case.rows]);
    assert_matches!(&refused, Err(Error::Shape(m)) if m.contains("gate"));
}

/// An index that leaves out each row's unfinished block is refused, as GLM-5's settings refuse it.
#[test]
fn an_index_without_a_tail_is_refused() {
    let b = Backend::new().unwrap();
    let file = open();
    let mut case = cases(&file).into_iter().next().unwrap();
    let weights = case.affine(&b, &file);
    let index = case.params.index.as_mut().unwrap();
    index.tail = false;
    let how = (Profile::Replay, How::ByParts);
    let refused = run::<Affine>(&b, (&case, &file), &weights, how, &[case.rows]);
    assert_matches!(refused, Err(Error::Unsupported(_)));
}
