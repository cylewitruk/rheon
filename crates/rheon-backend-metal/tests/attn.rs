//! Latent attention layers against MLX's answers on a GPU, byte for byte; see `fixtures/generate_attn.py`.

#![cfg(target_os = "macos")]

use std::{assert_matches, ops::Range};

use rheon_backend_cpu::Backend as Cpu;
use rheon_backend_metal::{Backend, Buffer, Matrix};
use rheon_core::{
    Backend as _, BufferWriter as _, Completion as _, DType, Dense, DenseMatrix, DeviceBuffer as _,
    Error, Frozen, Profile, QuantFormat, Queue as _, TensorDesc, TensorView,
    WeightArithmetic::{self, Rounded},
};
use rheon_layers::{
    attn::{
        CacheRows, Chunk, ExactLatentAttention, IndexState, IndexWeights, LatentArithmetic,
        LatentAttention, LatentParams, LatentState, LatentWeights, PooledIndex,
        Rounding::{self, Once, Staged},
    },
    base::Linear,
};
use rheon_quant_mlx::{Affine, AffineParams, AffineTensors};
use rheon_testing::values::{bytes as as_bytes, floats, rows_desc as desc, rows_view as view};
use rheon_weights_safetensors::Safetensors;
use rows::gpu;

mod rows;

type File = Safetensors<&'static [u8]>;
type Weights = LatentWeights<Matrix, Backend>;

fn open() -> File {
    Safetensors::parse(include_bytes!("fixtures/mlx_attn.safetensors").as_slice()).unwrap()
}

/// Heads, dim, best keys, block and tail of an index.
const fn index(heads: usize, dim: usize, topk: usize, block: usize, tail: bool) -> PooledIndex {
    PooledIndex {
        heads,
        dim,
        topk,
        block,
        tail,
    }
}

/// Name, heads, widths of a query, a value and a latent, where it rounds, and the index.
type Sizes = (&'static str, [usize; 4], Rounding, Option<PooledIndex>);

const LAYERS: [Sizes; 7] = [
    ("dense_staged", [16, 5, 4, 100], Staged, None),
    ("dense_wide", [16, 5, 4, 100], Staged, None),
    ("dense_once", [4, 6, 5, 128], Once, None),
    (
        "sparse_once",
        [4, 6, 5, 128],
        Once,
        Some(index(32, 16, 8, 4, true)),
    ),
    (
        "sparse_staged",
        [16, 6, 5, 100],
        Staged,
        Some(index(9, 12, 6, 2, false)),
    ),
    (
        "quantized",
        [4, 64, 64, 128],
        Once,
        Some(index(32, 16, 8, 4, true)),
    ),
    (
        "blocks",
        [4, 6, 5, 512],
        Once,
        Some(index(32, 8, 8, 2, true)),
    ),
];

/// A layer of the fixtures.
struct Layer<'a> {
    file: &'a File,
    name: &'static str,
    params: LatentParams,
    rounding: Rounding,
    rows: usize,
}

impl<'a> Layer<'a> {
    fn new(file: &'a File, at: usize) -> Self {
        let (name, [heads, query, value, latent], rounding, index) = LAYERS[at];
        let x = file.get(&format!("{name}.x")).unwrap();
        let [rows, hidden] = x.desc().shape[..] else {
            panic!("not rows")
        };
        let params = LatentParams {
            dtype: x.desc().dtype,
            hidden,
            heads,
            query,
            value,
            latent,
            norm_eps: 1e-5,
            index,
        };
        Self {
            file,
            name,
            params,
            rounding,
            rows,
        }
    }

    fn get(&self, part: &str) -> Option<TensorView<'a>> {
        self.file.get(&format!("{}.{part}", self.name))
    }

    fn weights<B: Linear<Affine>>(&self, backend: &B) -> LatentWeights<B::Matrix, B> {
        let matrix = |name: &str| {
            let get = |part: &str| self.get(&format!("{name}.{part}"));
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
            backend.matrix(&tensors).unwrap()
        };
        let buffer = |name: &str| backend.upload(&self.get(name).unwrap()).unwrap();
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
            index: self.params.index.map(|_| IndexWeights {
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

    fn x(&self, rows: Range<usize>) -> Vec<u8> {
        let x = self.get("x").unwrap().slice(rows).unwrap();
        x.bytes().to_vec()
    }

    /// The caches after `n` rows, in order.
    fn cached(&self, n: usize) -> Cache {
        let dim = self.params.index.map_or(0, |index| index.dim);
        let size = self.params.dtype.size_bytes();
        let part = |name: &str, width: usize, rows: usize| {
            let bytes = self.get(name).map_or(&[][..], |t| t.bytes());
            let bytes = bytes[..bytes.len().min(rows * width * size)].to_vec();
            vec![Held::new(bytes, rows)]
        };
        let blocks = self.params.index.map_or(0, |index| n / index.block);
        Cache([
            part("latents", self.params.latent, n),
            part("index_keys", dim, n),
            part("gates", dim, n),
            part("pooled", dim, blocks),
        ])
    }
}

/// Rows of a cache buffer.
#[derive(Clone, Debug, PartialEq)]
struct Held {
    bytes: Vec<u8>,
    start: usize,
    rows: usize,
}

impl Held {
    const fn new(bytes: Vec<u8>, rows: usize) -> Self {
        Self {
            bytes,
            start: 0,
            rows,
        }
    }
}

/// A sequence's latents, index keys, gates and pooled keys.
#[derive(Clone, Debug, Default, PartialEq)]
struct Cache([Vec<Held>; 4]);

impl Cache {
    /// The rows that are in use, next to each other.
    fn rows(&self, width: [usize; 4]) -> [Vec<u8>; 4] {
        let mut at = 0;
        self.0.each_ref().map(|parts| {
            let width = width[at];
            at += 1;
            let bytes = parts.iter().map(|held| {
                let range = held.start * width..(held.start + held.rows) * width;
                held.bytes[range].to_vec()
            });
            bytes.collect::<Vec<_>>().concat()
        })
    }

    fn push(&mut self, next: [Held; 4]) {
        for (parts, next) in self.0.iter_mut().zip(next) {
            parts.push(next);
        }
    }

    /// Without its last `latents`, and what follows from that.
    fn truncate(&mut self, latents: usize, block: usize) {
        let n: usize = self.0[0].iter().map(|held| held.rows).sum();
        let left = n - latents;
        for (parts, left) in self.0.iter_mut().zip([left, left, left, left / block]) {
            let mut kept = 0;
            for held in parts {
                held.rows = held.rows.min(left - kept);
                kept += held.rows;
            }
        }
    }
}

/// One sequence's part of a step.
struct Step {
    x: Vec<u8>,
    chunks: Vec<Chunk>,
    cache: Cache,
}

/// Runs a layer, and returns its outputs and each sequence's new rows of cache.
fn layer<Q: QuantFormat, B: LatentAttention<Q>>(
    backend: &B,
    params: &LatentParams,
    weights: &LatentWeights<B::Matrix, B>,
    arithmetic: &LatentArithmetic,
    steps: &[Step],
    read: impl Fn(&B::Buffer) -> Vec<u8>,
) -> Result<(Vec<u8>, Vec<[Held; 4]>), Error> {
    layer_in(backend, params, weights, arithmetic, steps, read, false)
}

/// The same, where a sequence's latents, and its pooled keys, are in one memory, and the step's are behind them.
#[expect(clippy::too_many_lines, reason = "a call's operands in order")]
fn layer_in<Q: QuantFormat, B: LatentAttention<Q>>(
    backend: &B,
    params: &LatentParams,
    weights: &LatentWeights<B::Matrix, B>,
    arithmetic: &LatentArithmetic,
    steps: &[Step],
    read: impl Fn(&B::Buffer) -> Vec<u8>,
    in_place: bool,
) -> Result<(Vec<u8>, Vec<[Held; 4]>), Error> {
    let (dtype, size) = (params.dtype, params.dtype.size_bytes());
    let dim = params.index.map_or(1, |index| index.dim);
    let widths = [params.latent, dim, dim, dim];
    let upload = |width: usize, bytes: &[u8]| {
        let rows = bytes.len() / (width * size);
        let desc = TensorDesc::new(dtype, [rows, width]);
        backend
            .upload(&TensorView::new(desc, bytes).unwrap())
            .unwrap()
    };
    let noise = |width: usize, rows: usize| upload(width, &vec![0xee; rows * width * size]);
    let held: Vec<Vec<Vec<_>>> = steps
        .iter()
        .map(|step| {
            let parts = step.cache.0.iter().zip(widths);
            parts
                .enumerate()
                .map(|(part, (parts, width))| {
                    if !in_place || part == 1 || part == 2 {
                        let own = parts
                            .iter()
                            .map(|h| Frozen::new(upload(width, &h.bytes)).unwrap());
                        return own.collect();
                    }
                    let row = width * size;
                    let rows = parts
                        .iter()
                        .map(|h| &h.bytes[h.start * row..(h.start + h.rows) * row]);
                    let rows = rows.collect::<Vec<_>>().concat();
                    if rows.is_empty() {
                        return Vec::new();
                    }
                    let desc = TensorDesc::new(DType::U8, [rows.len()]);
                    let mut all = backend.alloc_with_room(&desc, 100 * row).unwrap();
                    all.writer().write(0, &rows).unwrap();
                    vec![backend.freeze(None, all, rows.len()).unwrap()]
                })
                .collect()
        })
        .collect();
    let mut sizes = Vec::new();
    let mut next = Vec::new();
    for (at, step) in steps.iter().enumerate() {
        let rows: usize = step.chunks.iter().map(|chunk| chunk.rows).sum();
        let start: usize = step.cache.0[0].iter().map(|held| held.rows).sum();
        let completed = params.index.map_or(0, |index| index.completed(start, rows));
        sizes.push([rows, rows, rows, completed]);
        let behind = |part: usize, width: usize, rows: usize| match &held[at][part][..] {
            [before] if in_place && rows > 0 => {
                let desc = TensorDesc::new(dtype, [rows, width]);
                let next = backend.alloc_after(before, &desc).unwrap();
                let mut next = next.expect("room, for rows of whole words");
                let bytes = vec![0xee; desc.byte_len()];
                next.writer().write(0, &bytes).unwrap();
                next
            }
            _ => noise(width, rows),
        };
        next.push([
            behind(0, widths[0], rows),
            noise(dim, rows),
            noise(dim, rows),
            behind(3, dim, completed),
        ]);
    }
    let cached = |step: usize, part: usize| -> Vec<CacheRows<'_, B>> {
        let parts = &steps[step].cache.0[part];
        if let ([all], true) = (&held[step][part][..], in_place && (part == 0 || part == 3)) {
            let rows = parts.iter().map(|held| held.rows).sum();
            return vec![CacheRows {
                buffer: all,
                start: 0,
                rows,
            }];
        }
        let buffers = held[step][part].iter().zip(parts);
        let rows = buffers.map(|(buffer, held)| CacheRows {
            buffer: &**buffer,
            start: held.start,
            rows: held.rows,
        });
        rows.collect()
    };
    let mut states: Vec<_> = next
        .iter_mut()
        .enumerate()
        .map(|(at, [latents, keys, gates, pooled])| LatentState {
            chunks: steps[at].chunks.clone(),
            latents: cached(at, 0),
            next_latents: latents,
            index: params.index.map(|_| IndexState {
                keys: cached(at, 1),
                gates: cached(at, 2),
                pooled: cached(at, 3),
                next_keys: keys,
                next_gates: gates,
                next_pooled: (sizes[at][3] > 0).then_some(pooled),
            }),
        })
        .collect();
    let x: Vec<u8> = steps.iter().flat_map(|step| step.x.clone()).collect();
    let mut out = noise(params.hidden, x.len() / (params.hidden * size));
    let x = upload(params.hidden, &x);
    let queue = backend.new_queue()?;
    let mut batch = queue.batch();
    backend.latent_attention(
        &mut batch,
        params,
        weights,
        arithmetic,
        &x,
        &mut states,
        &mut out,
    )?;
    queue.commit(batch).wait_host()?;
    let left = next.iter().zip(&sizes).map(|(next, sizes)| {
        let mut part = 0;
        next.each_ref().map(|buffer| {
            let rows = sizes[part];
            part += 1;
            let bytes = if rows == 0 { Vec::new() } else { read(buffer) };
            Held::new(bytes, rows)
        })
    });
    Ok((read(&out), left.collect()))
}

fn chunk(rows: usize, rounding: Rounding) -> Vec<Chunk> {
    vec![Chunk { rows, rounding }]
}

/// Runs steps on the GPU with the layer's own weights.
fn metal(backend: &Backend, case: &Layer<'_>, steps: &[Step]) -> (Vec<u8>, Vec<[Held; 4]>) {
    metal_in(Profile::Replay, backend, case, steps)
}

/// The same, as `profile` rounds.
fn metal_in(
    profile: Profile,
    backend: &Backend,
    case: &Layer<'_>,
    steps: &[Step],
) -> (Vec<u8>, Vec<[Held; 4]>) {
    let weights = case.weights(backend);
    let choices = choices(profile);
    layer::<Affine, _>(
        backend,
        &case.params,
        &weights,
        &choices,
        steps,
        Buffer::to_bytes,
    )
    .unwrap()
}

fn choices(profile: Profile) -> LatentArithmetic {
    LatentArithmetic {
        profile,
        ..LatentArithmetic::default()
    }
}

/// Rows of the layer's `x` after `cache`.
fn step(case: &Layer<'_>, rows: Range<usize>, cache: Cache) -> Step {
    Step {
        chunks: chunk(rows.len(), case.rounding),
        x: case.x(rows),
        cache,
    }
}

fn widths(params: &LatentParams) -> [usize; 4] {
    let dim = params.index.map_or(0, |index| index.dim);
    [params.latent, dim, dim, dim].map(|width| width * params.dtype.size_bytes())
}

/// The outputs of steps of `sizes` rows one after another, and the cache they leave.
fn replay(
    backend: &Backend,
    case: &Layer<'_>,
    sizes: impl IntoIterator<Item = usize>,
) -> (Vec<u8>, Cache) {
    let mut cache = Cache::default();
    let mut all = Vec::new();
    let mut at = 0;
    for rows in sizes {
        let (out, next) = metal(backend, case, &[step(case, at..at + rows, cache.clone())]);
        all.extend(out);
        cache.push(next.into_iter().next().unwrap());
        at += rows;
    }
    assert_eq!(at, case.rows);
    (all, cache)
}

#[test]
fn layers_equal_the_references_however_their_rows_are_split() {
    let backend = Backend::new().unwrap();
    let file = open();
    for at in 0..LAYERS.len() {
        let case = Layer::new(&file, at);
        let dtype = case.params.dtype;
        let wide = widths(&case.params);
        let splits: [Vec<usize>; 4] = [
            vec![case.rows],
            vec![1; case.rows],
            vec![3, case.rows - 3],
            vec![case.rows - 4, 1, 3],
        ];
        for sizes in splits {
            let name = format!("{}, {sizes:?}", case.name);
            let (out, cache) = replay(&backend, &case, sizes);
            gpu::like_mlx(&name, &out, case.get("out").unwrap().bytes(), dtype);
            let got = cache.rows(wide);
            let parts = ["latents", "index_keys", "gates", "pooled"];
            for (got, part) in got.iter().zip(parts) {
                let want = case.get(part).map_or(&[][..], |t| t.bytes());
                gpu::like_mlx(&format!("{name}, {part}"), got, want, dtype);
            }
        }
    }
}

/// A cache in one segment, or in pieces with other rows around them, and with more keys and gates than are needed, or no more.
#[test]
fn how_a_cache_is_cut_changes_nothing() {
    let backend = Backend::new().unwrap();
    let file = open();
    for at in 0..LAYERS.len() {
        let case = Layer::new(&file, at);
        let wide = widths(&case.params);
        let row = case.params.hidden * case.params.dtype.size_bytes();
        for n in [1, 2, 4, case.rows - 2] {
            let whole = case.cached(n);
            let rows = n..case.rows;
            let (want, next) = metal(&backend, &case, &[step(&case, rows.clone(), whole.clone())]);
            let all = case.get("out").unwrap();
            gpu::like_mlx(case.name, &want, &all.bytes()[n * row..], case.params.dtype);
            // Single rows, in buffers that hold two others.
            let mut part = 0;
            let cut = Cache(whole.rows(wide).map(|bytes| {
                let width = wide[part];
                part += 1;
                let rows = bytes.chunks(width.max(1)).filter(|_| width > 0);
                rows.map(|row| Held {
                    bytes: [vec![0x55; width], row.to_vec(), vec![0xaa; width]].concat(),
                    start: 1,
                    rows: 1,
                })
                .collect()
            }));
            let (got, left) = metal(&backend, &case, &[step(&case, rows.clone(), cut.clone())]);
            assert_eq!((&got, &left), (&want, &next), "{}, {n}", case.name);
            // Only the keys and gates of the unfinished block.
            if let Some(index) = case.params.index {
                let mut fewer = cut;
                for part in [1, 2] {
                    let held = &mut fewer.0[part];
                    held.drain(..n - n % index.block);
                    held.insert(0, Held::new(vec![0x77; wide[part]], 0));
                }
                let (got, left) = metal(&backend, &case, &[step(&case, rows, fewer)]);
                assert_eq!((&got, &left), (&want, &next), "{}, {n}", case.name);
            }
        }
    }
}

/// The same bytes where a sequence's rows are together, and the step's behind them, as where they're copied next to each other.
#[test]
fn rows_that_stay_where_they_are_change_nothing() {
    let backend = Backend::new().unwrap();
    let file = open();
    for at in 0..LAYERS.len() {
        let case = Layer::new(&file, at);
        let weights = case.weights(&backend);
        let arithmetic = LatentArithmetic::default();
        let row = case.params.latent * case.params.dtype.size_bytes();
        for n in [1, 3, case.rows / 2, case.rows - 1] {
            for rows in [1, case.rows - n] {
                let steps = [step(&case, n..n + rows, case.cached(n))];
                let run = |in_place| {
                    let read = Buffer::to_bytes;
                    layer_in::<Affine, _>(
                        &backend,
                        &case.params,
                        &weights,
                        &arithmetic,
                        &steps,
                        read,
                        in_place,
                    )
                    .unwrap()
                };
                assert!(row.is_multiple_of(4));
                assert!(run(true) == run(false), "{}, {n}, {rows}", case.name);
            }
        }
    }
}

#[test]
fn sequences_do_not_change_each_other() {
    let backend = Backend::new().unwrap();
    let file = open();
    for at in 0..LAYERS.len() {
        let case = Layer::new(&file, at);
        let steps = |which: &[usize]| -> Vec<Step> {
            let make = |&which: &usize| match which {
                0 => step(&case, 4..case.rows, case.cached(4)),
                1 => step(&case, 0..0, case.cached(2)),
                2 => step(&case, 0..2, Cache::default()),
                _ => step(&case, case.rows - 1..case.rows, case.cached(case.rows - 1)),
            };
            which.iter().map(make).collect()
        };
        let (all, left) = metal(&backend, &case, &steps(&[0, 1, 2, 3]));
        let mut at = 0;
        for which in [0, 2, 3] {
            let (alone, next) = metal(&backend, &case, &steps(&[which]));
            assert_eq!(alone, all[at..at + alone.len()], "{}, {which}", case.name);
            assert_eq!(next[0], left[which], "{}, {which}", case.name);
            at += alone.len();
        }
        assert_eq!(at, all.len());
        let sequence = &left[1];
        assert!(sequence.iter().all(|held| held.rows == 0));
    }
}

/// After a step of which none, some or all rows are kept, another token gives what it gives after those rows alone.
#[test]
fn kept_rows_continue_as_if_the_others_had_not_run() {
    let backend = Backend::new().unwrap();
    let file = open();
    for at in [0, 3, 4, 5, 6] {
        let case = Layer::new(&file, at);
        let block = case.params.index.map_or(1, |index| index.block);
        let begun = case.rows - 5;
        for kept in 0..=4 {
            let mut cache = case.cached(begun);
            let (_, next) = metal(
                &backend,
                &case,
                &[step(&case, begun..begun + 4, cache.clone())],
            );
            cache.push(next.into_iter().next().unwrap());
            cache.truncate(4 - kept, block);
            let other = |cache: Cache| Step {
                x: case.x(1..2),
                chunks: chunk(1, case.rounding),
                cache,
            };
            let got = metal(&backend, &case, &[other(cache)]);
            let want = metal(&backend, &case, &[other(case.cached(begun + kept))]);
            assert_eq!(got, want, "{}, {kept}", case.name);
        }
    }
}

#[track_caller]
fn close(name: &str, dtype: DType, got: &[u8], want: &[u8]) {
    let (got, want) = (floats(dtype, got), floats(dtype, want));
    assert_eq!(got.len(), want.len(), "{name}");
    let largest = want.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
    for (g, w) in got.iter().zip(&want) {
        assert!(
            (g - w).abs() <= largest / 24.0,
            "{name}: {g} instead of {w}"
        );
    }
}

/// Also with the other rounding, and chunks of both.
#[test]
fn layers_agree_with_the_cpus() {
    let (backend, cpu) = (Backend::new().unwrap(), Cpu::new());
    let file = open();
    for at in 0..LAYERS.len() {
        let case = Layer::new(&file, at);
        let chunks = [
            (Profile::Native, chunk(case.rows, Once)),
            (Profile::Replay, chunk(case.rows, Once)),
            (Profile::Replay, chunk(case.rows, Staged)),
            (
                Profile::Replay,
                [chunk(2, Staged), chunk(case.rows - 2, Once)].concat(),
            ),
        ];
        for (chunks_at, (profile, chunks)) in chunks.into_iter().enumerate() {
            let name = format!("{}, {profile:?}, {chunks:?}", case.name);
            let steps = [Step {
                chunks,
                ..step(&case, 0..case.rows, Cache::default())
            }];
            let (got, left) = metal_in(profile, &backend, &case, &steps);
            let (want, kept) = layer::<Affine, _>(
                &cpu,
                &case.params,
                &case.weights(&cpu),
                &choices(profile),
                &steps,
                rheon_backend_cpu::Buffer::to_bytes,
            )
            .unwrap();
            close(&name, case.params.dtype, &got, &want);
            for (got, want) in left[0].iter().zip(&kept[0]).filter(|(got, _)| got.rows > 0) {
                close(&name, case.params.dtype, &got.bytes, &want.bytes);
            }
            // The output, then the latents, index keys, gates and pooled keys kept.
            let all = |out: &[u8], held: &[Held; 4]| -> Vec<u8> {
                let held = held.iter().flat_map(|h| h.bytes.iter().copied());
                out.iter().copied().chain(held).collect()
            };
            let file = format!("latent_{at}_{chunks_at}");
            rheon_testing::recorded!().check_gpu(
                &rheon_backend_metal::architecture().unwrap(),
                &format!("{file}_metal"),
                &all(&got, &left[0]),
            );
            rheon_testing::recorded!().check(&format!("{file}_cpu"), &all(&want, &kept[0]));
        }
    }
}

/// Steps of any size, one sequence's and several's, whose rows round as seldom as they can.
#[test]
fn native_rows_do_not_depend_on_how_they_are_split() {
    let backend = Backend::new().unwrap();
    let file = open();
    for at in 0..LAYERS.len() {
        let case = Layer::new(&file, at);
        let step = |rows: Range<usize>, cache: Cache| Step {
            chunks: chunk(rows.len(), Once),
            x: case.x(rows),
            cache,
        };
        let run = |steps: &[Step]| metal_in(Profile::Native, &backend, &case, steps);
        let (whole, left) = run(&[step(0..case.rows, Cache::default())]);
        let row = whole.len() / case.rows;
        for size in [1, 3] {
            let mut cache = Cache::default();
            let mut all = Vec::new();
            for start in (0..case.rows).step_by(size) {
                let rows = start..case.rows.min(start + size);
                let (out, next) = run(&[step(rows, cache.clone())]);
                all.extend(out);
                cache.push(next.into_iter().next().unwrap());
            }
            assert_eq!(all, whole, "{}, {size}", case.name);
            let mut once = Cache::default();
            once.push(left[0].clone());
            let widths = widths(&case.params);
            assert_eq!(cache.rows(widths), once.rows(widths), "{}", case.name);
        }
        let (both, _) = run(&[
            step(0..3, Cache::default()),
            step(0..case.rows, Cache::default()),
        ]);
        assert_eq!(both[..3 * row], whole[..3 * row], "{}", case.name);
        assert_eq!(both[3 * row..], whole, "{}", case.name);
    }
}

#[test]
fn native_rows_that_round_in_stages_are_refused() {
    let backend = Backend::new().unwrap();
    let file = open();
    let case = Layer::new(&file, 0);
    for chunks in [
        chunk(case.rows, Staged),
        [chunk(2, Once), chunk(case.rows - 2, Staged)].concat(),
    ] {
        let steps = [Step {
            chunks,
            ..step(&case, 0..case.rows, Cache::default())
        }];
        let weights = case.weights(&backend);
        let got = layer::<Affine, _>(
            &backend,
            &case.params,
            &weights,
            &choices(Profile::Native),
            &steps,
            Buffer::to_bytes,
        );
        assert_matches!(got, Err(Error::InvalidConfig(_)));
    }
}

/// A row's chunk decides where it rounds, whatever the chunks around it.
#[test]
fn each_chunk_rounds_where_it_says() {
    let backend = Backend::new().unwrap();
    let file = open();
    for at in [0, 3, 5] {
        let case = Layer::new(&file, at);
        let run = |chunks: Vec<Chunk>| {
            let steps = [Step {
                chunks,
                ..step(&case, 0..case.rows, Cache::default())
            }];
            metal(&backend, &case, &steps).0
        };
        let (once, staged) = (run(chunk(case.rows, Once)), run(chunk(case.rows, Staged)));
        assert_ne!(once, staged, "{}", case.name);
        let row = once.len() / case.rows;
        let mixed = run([
            chunk(3, Staged),
            chunk(2, Once),
            chunk(case.rows - 5, Staged),
        ]
        .concat());
        let want = [
            &staged[..3 * row],
            &once[3 * row..5 * row],
            &staged[5 * row..],
        ]
        .concat();
        assert_eq!(mixed, want, "{}", case.name);
    }
}

/// Heads whose matrices are stored in two ways, so that no launch takes all of them.
#[test]
fn heads_of_two_kinds_equal_the_references() {
    let backend = Backend::new().unwrap();
    let file = open();
    // Unquantized heads among 4-bit ones, against the CPU.
    let case = Layer::new(&file, 5);
    let steps = [step(&case, 0..case.rows, Cache::default())];
    let other = Cpu::new();
    let mut weights = case.weights(&backend);
    let mut host = case.weights(&other);
    let p = &case.params;
    let values: Vec<f32> = (0..p.query * p.latent)
        .map(|i| f32::from(u8::try_from((i * 31 + i / 9) % 199).unwrap()) / 4000.0 - 0.02)
        .collect();
    let bytes = as_bytes(p.dtype, &values);
    let dense = || {
        let matrix = DenseMatrix::new(view(p.dtype, p.query, &bytes)).unwrap();
        AffineTensors::Dense(matrix.into())
    };
    weights.keys[1] = Linear::<Affine>::matrix(&backend, &dense()).unwrap();
    host.keys[1] = Linear::<Affine>::matrix(&other, &dense()).unwrap();
    let choices = LatentArithmetic::default();
    let (got, _) =
        layer::<Affine, _>(&backend, p, &weights, &choices, &steps, Buffer::to_bytes).unwrap();
    let read = rheon_backend_cpu::Buffer::to_bytes;
    let (want, _) = layer::<Affine, _>(&other, p, &host, &choices, &steps, read).unwrap();
    close("two kinds", p.dtype, &got, &want);
    assert_ne!(got, metal(&backend, &case, &steps).0);
}

/// Each product uses the weights that it is told to.
#[test]
fn each_product_has_its_own_arithmetic() {
    let backend = Backend::new().unwrap();
    let file = open();
    let case = Layer::new(&file, 5);
    let weights = case.weights(&backend);
    let set: [fn(&mut LatentArithmetic, WeightArithmetic); 9] = [
        |a, w| a.q_a = w,
        |a, w| a.q_b = w,
        |a, w| a.kv_a = w,
        |a, w| a.keys = w,
        |a, w| a.values = w,
        |a, w| a.o = w,
        |a, w| a.query = w,
        |a, w| a.key = w,
        |a, w| a.weight = w,
    ];
    // Enough rows for rounded weights to show, also in which blocks are chosen.
    let count = 500;
    let x: Vec<f32> = (0..count * case.params.hidden)
        .map(|i| {
            let v = (i * 7919 + i * i * 31) % 10_007;
            (f32::from(u16::try_from(v).unwrap()) - 5000.0) / 2500.0
        })
        .collect();
    let steps = [Step {
        x: as_bytes(case.params.dtype, &x),
        chunks: chunk(count, case.rounding),
        cache: Cache::default(),
    }];
    let run = |choices: &LatentArithmetic| {
        let (out, left) = layer::<Affine, _>(
            &backend,
            &case.params,
            &weights,
            choices,
            &steps,
            Buffer::to_bytes,
        )
        .unwrap();
        let caches = left[0].each_ref().map(|held| held.bytes.clone());
        (out, caches)
    };
    let plain = run(&LatentArithmetic::default());
    let mut answers = Vec::new();
    for set in set {
        let mut choices = LatentArithmetic::default();
        set(&mut choices, Rounded);
        answers.push(run(&choices));
    }
    for (at, answer) in answers.iter().enumerate() {
        assert_ne!(*answer, plain, "{at}");
    }
    let changed = |part: usize| -> Vec<usize> {
        let answers = answers.iter().enumerate();
        let changed = answers.filter(|(_, a)| a.1[part] != plain.1[part]);
        changed.map(|(at, _)| at).collect()
    };
    // Latents come from one product, index keys from another, and pooled keys follow from those.
    assert_eq!((changed(0), changed(1)), (vec![2], vec![7]));
    assert_eq!((changed(2), changed(3)), (vec![], vec![7]));
    answers.sort();
    answers.dedup();
    assert_eq!(answers.len(), set.len());
}

/// Widths that aren't a multiple of the threads', against the CPU.
#[test]
fn any_width_works() {
    let (backend, cpu) = (Backend::new().unwrap(), Cpu::new());
    for (latent, heads, dtype, index) in [
        (1, 3, DType::F32, None),
        (20, 2, DType::BF16, Some(index(3, 5, 4, 2, true))),
        (33, 17, DType::F32, Some(index(40, 9, 6, 3, false))),
        (100, 1, DType::BF16, Some(index(1, 1, 2, 1, true))),
    ] {
        let params = LatentParams {
            dtype,
            hidden: 12,
            heads,
            query: 7,
            value: 3,
            latent,
            norm_eps: 1e-5,
            index,
        };
        let values = |count: usize, step: usize, scale: f32| -> Vec<f32> {
            let values = (0..count).map(|i| u8::try_from((i * step + count) % 197).unwrap());
            values.map(|v| (f32::from(v) - 98.0) / scale).collect()
        };
        for (profile, rounding) in [
            (Profile::Native, Once),
            (Profile::Replay, Once),
            (Profile::Replay, Staged),
        ] {
            let rows = 11;
            let steps = [Step {
                x: as_bytes(dtype, &values(rows * 12, 29, 60.0)),
                chunks: chunk(rows, rounding),
                cache: Cache::default(),
            }];
            let choices = choices(profile);
            let weights = made(&backend, &params, values);
            let (got, left) = layer::<Affine, _>(
                &backend,
                &params,
                &weights,
                &choices,
                &steps,
                Buffer::to_bytes,
            )
            .unwrap();
            let weights = made(&cpu, &params, values);
            let read = rheon_backend_cpu::Buffer::to_bytes;
            let (want, kept) =
                layer::<Affine, _>(&cpu, &params, &weights, &choices, &steps, read).unwrap();
            let name = format!("{latent}, {profile:?}, {rounding:?}");
            close(&name, dtype, &got, &want);
            for (got, want) in left[0].iter().zip(&kept[0]).filter(|(got, _)| got.rows > 0) {
                close(&name, dtype, &got.bytes, &want.bytes);
            }
        }
    }
}

/// Unquantized weights of made-up values.
fn made<B: Linear<Affine>>(
    backend: &B,
    params: &LatentParams,
    values: impl Fn(usize, usize, f32) -> Vec<f32>,
) -> LatentWeights<B::Matrix, B> {
    let (p, rank) = (params, 6);
    let matrix = |rows: usize, cols: usize, step: usize| {
        let bytes = as_bytes(p.dtype, &values(rows * cols, step, 150.0));
        let matrix = DenseMatrix::new(view(p.dtype, rows, &bytes)).unwrap();
        backend
            .matrix(&AffineTensors::Dense(matrix.into()))
            .unwrap()
    };
    let buffer = |len: usize, step: usize| {
        let bytes = as_bytes(DType::F32, &values(len, step, 120.0));
        backend.upload(&view(DType::F32, 1, &bytes)).unwrap()
    };
    let heads = |rows: usize, step: usize| {
        let heads = 0..p.heads;
        heads
            .map(|head| matrix(rows, p.latent, step + 2 * head))
            .collect()
    };
    LatentWeights {
        q_a: matrix(rank, p.hidden, 23),
        q_norm: buffer(rank, 19),
        q_b: matrix(p.heads * p.query, rank, 17),
        kv_a: matrix(p.latent, p.hidden, 13),
        kv_norm: buffer(p.latent, 11),
        keys: heads(p.query, 7),
        values: heads(p.value, 5),
        o: matrix(p.hidden, p.heads * p.value, 41),
        index: p.index.map(|i| IndexWeights {
            query: matrix(i.heads * i.dim, rank, 43),
            key: matrix(i.dim, p.hidden, 47),
            key_norm: buffer(i.dim, 53),
            key_bias: buffer(i.dim, 59),
            weight: matrix(i.heads, p.hidden, 61),
            gate: matrix(i.dim, p.hidden, 67),
            offsets: buffer(i.block * i.dim, 71),
        }),
    }
}

/// Over a thousand blocks, kept and not, at the widths where the choice goes over several launches.
#[test]
fn long_caches_choose_among_all_their_blocks() {
    long_caches(DType::F32);
    // Scores that `bf16` can't tell apart.
    assert!(long_caches(DType::BF16) > 0);
}

/// Checks rows after long caches against the CPU's, and returns how many caches two profiles choose differently from.
fn long_caches(dtype: DType) -> usize {
    let (backend, cpu) = (Backend::new().unwrap(), Cpu::new());
    // Enough picks in `bf16` that some are near-ties.
    let topk = if dtype == DType::F32 { 6 } else { 64 };
    let index = index(2, 4, topk, 2, true);
    let params = LatentParams {
        dtype,
        hidden: 12,
        heads: 2,
        query: 7,
        value: 3,
        latent: 8,
        norm_eps: 1e-5,
        index: Some(index),
    };
    let values = |count: usize, step: usize, scale: f32| -> Vec<f32> {
        let values = (0..count).map(|i| u8::try_from((i * step + count) % 197).unwrap());
        values.map(|v| (f32::from(v) - 98.0) / scale).collect()
    };
    let x = |rows: usize, seed: usize| -> Vec<u8> {
        let values: Vec<f32> = (0..rows * 12)
            .map(|i| {
                let v = (i * 7919 + i * i * 31 + seed) % 10_007;
                (f32::from(u16::try_from(v).unwrap()) - 5000.0) / 2500.0
            })
            .collect();
        as_bytes(dtype, &values)
    };
    let choices = LatentArithmetic::default();
    let native = self::choices(Profile::Native);
    let (weights, host) = (made(&backend, &params, values), made(&cpu, &params, values));
    // The cache of 4700 positions, made on the CPU.
    let long = Step {
        x: x(4700, 1),
        chunks: chunk(4700, Once),
        cache: Cache::default(),
    };
    let read = rheon_backend_cpu::Buffer::to_bytes;
    let (_, mut next) = layer::<Affine, _>(&cpu, &params, &host, &choices, &[long], read).unwrap();
    let mut cache = Cache::default();
    cache.push(next.pop().unwrap());
    let mut differ = 0;
    for n in [2045, 2047, 2049, 2051, 4095, 4099, 4697] {
        let mut kept = cache.clone();
        kept.truncate(4700 - n, 2);
        let steps = [Step {
            x: x(2, n),
            chunks: chunk(2, Once),
            cache: kept,
        }];
        let mut answers = Vec::new();
        for choices in [choices, native] {
            let (got, left) = layer::<Affine, _>(
                &backend,
                &params,
                &weights,
                &choices,
                &steps,
                Buffer::to_bytes,
            )
            .unwrap();
            let (want, _) =
                layer::<Affine, _>(&cpu, &params, &host, &choices, &steps, read).unwrap();
            // As the last picks of a replay in `bf16` are ties, they depend on how a product is added up.
            if dtype == DType::F32 || choices.profile == Profile::Native {
                close(&format!("{dtype:?}, {n}"), dtype, &got, &want);
            }
            assert_eq!(left[0][0].rows, 2);
            answers.push(got);
        }
        differ += usize::from(answers[0] != answers[1]);
    }
    differ
}

#[test]
fn quantized_matrices_are_not_dense_ones() {
    let backend = Backend::new().unwrap();
    let file = open();
    let case = Layer::new(&file, 5);
    let params = LatentParams {
        index: None,
        ..case.params
    };
    let weights = LatentWeights {
        index: None,
        ..case.weights(&backend)
    };
    let x = backend.alloc(&params.rows(1)).unwrap();
    let (mut out, mut latents) = (
        backend.alloc(&params.rows(1)).unwrap(),
        backend.alloc(&params.latents(1)).unwrap(),
    );
    let mut states = [LatentState {
        chunks: chunk(1, Once),
        latents: Vec::new(),
        next_latents: &mut latents,
        index: None,
    }];
    let mut batch = backend.new_queue().unwrap().batch();
    let got = LatentAttention::<Dense>::latent_attention(
        &backend,
        &mut batch,
        &params,
        &weights,
        &LatentArithmetic::default(),
        &x,
        &mut states,
        &mut out,
    );
    assert_matches!(got, Err(Error::Unsupported(_)));
}

#[test]
fn weights_that_do_not_fit_are_refused() {
    let backend = Backend::new().unwrap();
    let file = open();
    let case = Layer::new(&file, 3);
    let p = case.params;
    let run = |weights: &Weights| {
        let steps = [step(&case, 0..9, Cache::default())];
        let choices = LatentArithmetic::default();
        layer::<Affine, _>(&backend, &p, weights, &choices, &steps, Buffer::to_bytes)
    };
    run(&case.weights(&backend)).unwrap();
    let small = |len: usize| backend.alloc(&desc(DType::F32, 1, len)).unwrap();
    let matrix = |rows: usize, cols: usize| {
        let bytes = vec![0; rows * cols * 2];
        let matrix = DenseMatrix::new(view(DType::BF16, rows, &bytes)).unwrap();
        Linear::<Affine>::matrix(&backend, &AffineTensors::Dense(matrix.into())).unwrap()
    };
    let changes: [&dyn Fn(&mut Weights); 20] = [
        &|w| w.q_a = matrix(9, 31),
        &|w| w.q_a = matrix(8, 32),
        &|w| w.q_norm = small(8),
        &|w| w.q_b = matrix(24, 8),
        &|w| w.kv_a = matrix(127, 32),
        &|w| w.kv_norm = small(127),
        &|w| w.keys[3] = matrix(128, 6),
        &|w| w.keys.truncate(3),
        &|w| w.values[0] = matrix(4, 128),
        &|w| w.values.push(matrix(5, 128)),
        &|w| w.o = matrix(32, 19),
        &|w| w.index = None,
        &|w| w.index.as_mut().unwrap().query = matrix(511, 9),
        &|w| w.index.as_mut().unwrap().key = matrix(16, 31),
        &|w| w.index.as_mut().unwrap().key_norm = small(15),
        &|w| w.index.as_mut().unwrap().key_bias = small(17),
        &|w| w.index.as_mut().unwrap().weight = matrix(31, 32),
        &|w| w.index.as_mut().unwrap().gate = matrix(32, 16),
        &|w| w.index.as_mut().unwrap().offsets = small(63),
        &|w| w.o = matrix(20, 32),
    ];
    for (at, change) in changes.iter().enumerate() {
        let mut weights = case.weights(&backend);
        change(&mut weights);
        assert_matches!(run(&weights), Err(Error::Shape(_)), "{at}");
    }
}

/// An invalid sequence after a valid one: the call is refused.
#[test]
fn caches_that_do_not_fit_are_refused() {
    let backend = Backend::new().unwrap();
    let file = open();
    let case = Layer::new(&file, 3);
    let weights = case.weights(&backend);
    let run = |cache: Cache, rows: Range<usize>| {
        let steps = [
            step(&case, 0..2, Cache::default()),
            step(&case, rows, cache),
        ];
        let choices = LatentArithmetic::default();
        layer::<Affine, _>(
            &backend,
            &case.params,
            &weights,
            &choices,
            &steps,
            Buffer::to_bytes,
        )
    };
    run(case.cached(6), 6..8).unwrap();
    let changes: [fn(&mut Cache); 5] = [
        |c| c.0[0][0].start = 1,
        |c| c.0[1][0].rows = 1,
        |c| c.0[2][0].rows = 0,
        |c| c.0[3][0].rows = 0,
        |c| c.0[3].push(c.0[3][0].clone()),
    ];
    for (at, change) in changes.iter().enumerate() {
        let mut cache = case.cached(6);
        change(&mut cache);
        assert_matches!(run(cache, 6..8), Err(Error::Shape(_)), "{at}");
    }
}

/// The layers whose matrices are all unquantized, through the format that claims to be exact.
#[test]
fn dense_layers_are_exact() {
    fn run<B: ExactLatentAttention<Dense>>(
        backend: &B,
        case: &Layer<'_>,
        weights: &LatentWeights<B::Matrix, B>,
        steps: &[Step],
        read: impl Fn(&B::Buffer) -> Vec<u8>,
    ) -> Vec<u8> {
        let choices = LatentArithmetic::default();
        let done = layer::<Dense, _>(backend, &case.params, weights, &choices, steps, read);
        done.unwrap().0
    }
    let backend = Backend::new().unwrap();
    let file = open();
    for at in 0..5 {
        let case = Layer::new(&file, at);
        let weights = case.weights(&backend);
        let mut rows = Vec::new();
        for n in 0..case.rows {
            let steps = [step(&case, n..n + 1, case.cached(n))];
            rows.extend(run(&backend, &case, &weights, &steps, Buffer::to_bytes));
        }
        let steps = [step(&case, 0..case.rows, Cache::default())];
        let all = run(&backend, &case, &weights, &steps, Buffer::to_bytes);
        assert_eq!(rows, all, "{}", case.name);
        let want = case.get("out").unwrap();
        gpu::like_mlx(case.name, &all, want.bytes(), case.params.dtype);
    }
}

/// Sizes whose products overflow are errors, and keep what a batch holds.
#[test]
fn sizes_that_overflow_are_refused() {
    let backend = Backend::new().unwrap();
    let file = open();
    let case = Layer::new(&file, 3);
    let weights = case.weights(&backend);
    let half = usize::MAX / 2;
    let index = case.params.index.unwrap();
    let p = case.params;
    let sizes = [
        LatentParams { query: half, ..p },
        LatentParams { value: half, ..p },
        LatentParams { latent: half, ..p },
        LatentParams { hidden: half, ..p },
        LatentParams {
            index: Some(PooledIndex { dim: half, ..index }),
            ..p
        },
        LatentParams {
            index: Some(PooledIndex {
                block: half,
                topk: half,
                ..index
            }),
            ..p
        },
        LatentParams {
            index: Some(PooledIndex {
                heads: half,
                ..index
            }),
            ..p
        },
    ];
    for params in sizes {
        let queue = backend.new_queue().unwrap();
        let mut batch = queue.batch();
        // Work of another call.
        let layer_of = |batch: &mut _, params: &LatentParams, out: &mut Buffer| {
            let x = backend.alloc(&p.rows(1)).unwrap();
            let mut next = backend.alloc(&p.latents(1)).unwrap();
            let [mut keys, mut gates] =
                [(); 2].map(|()| backend.alloc(&index.keys(p.dtype, 1)).unwrap());
            let mut states = [LatentState {
                chunks: chunk(1, Once),
                latents: Vec::new(),
                next_latents: &mut next,
                index: Some(IndexState {
                    keys: Vec::new(),
                    gates: Vec::new(),
                    pooled: Vec::new(),
                    next_keys: &mut keys,
                    next_gates: &mut gates,
                    next_pooled: None,
                }),
            }];
            LatentAttention::<Affine>::latent_attention(
                &backend,
                batch,
                params,
                &weights,
                &LatentArithmetic::default(),
                &x,
                &mut states,
                out,
            )
        };
        let noise = vec![0xee; p.rows(1).byte_len()];
        let mut out = backend
            .upload(&TensorView::new(p.rows(1), &noise).unwrap())
            .unwrap();
        layer_of(&mut batch, &p, &mut out).unwrap();
        let mut other = backend.alloc(&p.rows(1)).unwrap();
        assert_matches!(
            layer_of(&mut batch, &params, &mut other),
            Err(Error::Shape(_)),
            "{params:?}"
        );
        queue.commit(batch).wait_host().unwrap();
        assert_ne!(out.to_bytes(), noise);
    }
}

/// Head weights so large that blocks' scores are infinite unless they are scaled first.
#[test]
fn head_weights_are_scaled() {
    let (backend, cpu) = (Backend::new().unwrap(), Cpu::new());
    let params = LatentParams {
        dtype: DType::F32,
        hidden: 12,
        heads: 2,
        query: 7,
        value: 3,
        latent: 8,
        norm_eps: 1e-5,
        index: Some(index(4, 16, 4, 2, false)),
    };
    let values = |count: usize, step: usize, scale: f32| -> Vec<f32> {
        // The matrix of head weights, by its step.
        if step == 61 {
            return vec![2.5e37; count];
        }
        let values = (0..count).map(|i| u8::try_from((i * step + count) % 197).unwrap());
        values.map(|v| (f32::from(v) - 98.0) / scale).collect()
    };
    let x: Vec<f32> = (0..40 * 12)
        .map(|i| {
            let v = (i * 7919 + i * i * 31) % 10_007;
            f32::from(u16::try_from(v).unwrap()) / 10_000.0
        })
        .collect();
    let steps = [Step {
        x: as_bytes(DType::F32, &x),
        chunks: chunk(40, Once),
        cache: Cache::default(),
    }];
    let choices = LatentArithmetic::default();
    let weights = made(&backend, &params, values);
    let (got, _) = layer::<Affine, _>(
        &backend,
        &params,
        &weights,
        &choices,
        &steps,
        Buffer::to_bytes,
    )
    .unwrap();
    let weights = made(&cpu, &params, values);
    let read = rheon_backend_cpu::Buffer::to_bytes;
    let (want, _) = layer::<Affine, _>(&cpu, &params, &weights, &choices, &steps, read).unwrap();
    close("scaled", DType::F32, &got, &want);
}
