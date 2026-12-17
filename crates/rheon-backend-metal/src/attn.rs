//! Gated pools of blocks of rows, as [`PoolGated`] says; and the tests of `attn.metal`'s kernels against MLX's answers.

use rheon_core::Result;
use rheon_layers::attn::{PoolGated, PoolParams, SumFrom, check_pool_gated};

use crate::{
    Backend, Batch, Buffer,
    access::Use,
    base::{self, Launch, Scalar, constant, view},
    dispatch::{Arguments, Grid},
    kernels::{Family, Kernel},
    memory::View,
};

/// Records the pooled rows of `blocks` whole blocks of `params`, as [`PoolGated`] pools them, with the `offsets` of a block if given.
///
/// # Safety
///
/// `values` and `gates` must hold the blocks' rows, `offsets` a block's, and `out` the pooled rows.
unsafe fn pool(
    backend: &Backend,
    batch: &mut Batch,
    params: &PoolParams,
    blocks: usize,
    [values, gates, out]: [View; 3],
    offsets: Option<View>,
) -> Result<()> {
    let [width, block] = [params.width, params.block];
    let arguments = [
        Scalar::new(params.dtype)?.to_string(),
        Scalar::new(params.inputs)?.to_string(),
        offsets.is_some().to_string(),
        (params.from == SumFrom::Positive).to_string(),
    ];
    let launch = Launch {
        kernel: Kernel::new(Family::Attn, "pool", &arguments),
        grid: Grid::Threads([width, blocks, 1]),
        group: [width.min(32), 1, 1],
    };
    // Without offsets, the kernel reads none: the values stand in for them.
    let offsets = offsets.unwrap_or_else(|| values.clone());
    let arguments = Arguments::in_order(
        [
            (values, Use::Read),
            (gates, Use::Read),
            (offsets, Use::Read),
            (out, Use::Write),
        ],
        [constant(width)?, constant(block)?],
    );
    // SAFETY: as for this function.
    unsafe { base::launch(backend, batch, &launch, arguments) }
}

impl PoolGated for Backend {
    fn pool_gated(
        &self,
        batch: &mut Batch,
        params: &PoolParams,
        values: &Buffer,
        gates: &Buffer,
        offset: Option<&Buffer>,
        out: &mut Buffer,
    ) -> Result<()> {
        let blocks = check_pool_gated::<Self>(params, values, gates, offset, out)?;
        if blocks == 0 {
            return Ok(());
        }
        let views = [values, gates, &*out].map(view);
        // SAFETY: the checked sizes say that the buffers hold the blocks.
        unsafe { pool(self, batch, params, blocks, views, offset.map(view)) }
    }
}

#[cfg(test)]
mod tests {
    use half::bf16;
    use rheon_core::{
        Backend as _, Completion as _, DType, Profile, Queue as _, ReadBack as _, TensorDesc,
        TensorView,
    };
    use rheon_layers::{
        attn::{
            AttendParams, BlockOrder, PickBest as _, PickParams, PooledIndex, ScoreParams,
            reciprocal_root,
        },
        base::load,
    };
    use rheon_weights_safetensors::Safetensors;

    use crate::{attend::latent, buffer, gpu, index};

    use super::{
        Arguments, Backend, Batch, Buffer, Launch, PoolParams, Result, Scalar, SumFrom, Use, base,
        constant, pool, view,
    };

    type File = Safetensors<&'static [u8]>;

    fn open() -> File {
        let file = include_bytes!("../tests/fixtures/mlx_attn.safetensors");
        Safetensors::parse(file.as_slice()).unwrap()
    }

    /// The numbers in the names of the cases that start with `prefix`, and the names.
    fn cases(file: &File, prefix: &str) -> Vec<(String, Vec<usize>)> {
        let names = file.names().filter(|name| name.starts_with(prefix));
        let mut names: Vec<String> = names
            .map(|name| name.rsplit_once('.').unwrap().0.to_string())
            .collect();
        names.sort();
        names.dedup();
        assert!(names.len() > 1);
        let numbers = |name: &String| {
            let numbers = name.split('.').filter_map(|part| part.parse().ok());
            (name.clone(), numbers.collect())
        };
        names.iter().map(numbers).collect()
    }

    /// What `record` writes to a buffer of `values` values of `dtype`.
    fn run(
        dtype: DType,
        values: usize,
        record: impl FnOnce(&Backend, &mut Batch, &Buffer) -> Result<()>,
    ) -> Vec<u8> {
        let backend = Backend::new().unwrap();
        let out = buffer(&backend, dtype, [values]);
        let queue = backend.new_queue().unwrap();
        let mut batch = queue.batch();
        record(&backend, &mut batch, &out).unwrap();
        queue.commit(batch).wait_host().unwrap();
        out.to_bytes()
    }

    /// `rows × cols` values that repeat a table.
    fn pattern(backend: &Backend, table: &TensorView<'_>, rows: usize, cols: usize) -> Buffer {
        let dtype = table.desc().dtype;
        let table: Vec<_> = table.bytes().chunks(dtype.size_bytes()).collect();
        let at = (0..rows).flat_map(|row| (0..cols).map(move |col| (row * 7 + col * 13) % 251));
        let bytes: Vec<u8> = at.flat_map(|at| table[at].to_vec()).collect();
        let desc = TensorDesc::new(dtype, [rows, cols]);
        backend
            .upload(&TensorView::new(desc, &bytes).unwrap())
            .unwrap()
    }

    #[test]
    fn softmax_equals_mlxs() {
        let file = open();
        for (name, numbers) in cases(&file, "softmax.") {
            let [rows, width] = numbers[..] else { panic!() };
            let want = file.get(&format!("{name}.out")).unwrap();
            let dtype = want.desc().dtype;
            let got = run(dtype, rows * width, |backend, batch, out| {
                let table = file.get(&format!("{name}.x")).unwrap();
                let x = pattern(backend, &table, rows, width);
                let launch: Launch = latent::softmax(Scalar::new(dtype)?, rows, width);
                let buffers = [(view(&x), Use::Read), (view(out), Use::Write)];
                let arguments = Arguments::in_order(buffers, [constant(width)?]);
                // SAFETY: both hold the rows.
                unsafe { base::launch(backend, batch, &launch, arguments) }
            });
            gpu::like_mlx(&name, &got, want.bytes(), dtype);
        }
    }

    #[test]
    fn pooled_keys_equal_the_references() {
        let file = open();
        for (name, _) in cases(&file, "pool.") {
            let get = |part: &str| file.get(&format!("{name}.{part}")).unwrap();
            let dtype = get("out").desc().dtype;
            let params = PoolParams {
                dtype,
                inputs: dtype,
                width: 24,
                block: 4,
                from: SumFrom::Negative,
            };
            let got = run(dtype, 5 * 24, |backend, batch, out| {
                let [keys, gates, offsets] = ["keys", "gates", "offsets"]
                    .map(|part| view(&backend.upload(&get(part)).unwrap()));
                let views = [keys, gates, view(out)];
                // SAFETY: the buffers hold five blocks of four positions.
                unsafe { pool(backend, batch, &params, 5, views, Some(offsets)) }
            });
            gpu::like_mlx(&name, &got, get("out").bytes(), dtype);
        }
    }

    /// The heads' terms of a replay, from weights that are already scaled.
    #[test]
    fn heads_are_added_as_mlx_adds_them() {
        let file = open();
        for (name, numbers) in cases(&file, "heads.") {
            let get = |part: &str| file.get(&format!("{name}.{part}")).unwrap();
            let want = get("sum");
            let dtype = want.desc().dtype;
            let index = PooledIndex {
                heads: numbers[0],
                dim: 1,
                topk: 1,
                block: 1,
                tail: false,
            };
            let scoring = ScoreParams {
                scale: 1.0,
                ..index.score_params(dtype, Profile::Replay, 60)
            };
            let got = run(DType::F32, 60, |backend, batch, out| {
                let [products, weights] =
                    ["scores", "weights"].map(|part| view(&backend.upload(&get(part)).unwrap()));
                let views = [products, weights, view(out)];
                // SAFETY: the buffers hold 60 blocks.
                unsafe { index::sum_heads(backend, batch, &scoring, 60, views) }
            });
            let values = |dtype, bytes: &[u8]| {
                let desc = TensorDesc::new(dtype, [60]);
                TensorView::new(desc, bytes).unwrap().to_f32s().unwrap()
            };
            let (got, want) = (values(DType::F32, &got), values(dtype, want.bytes()));
            assert!(got[7].is_nan() && want[7].is_nan(), "{name}");
            for (at, (got, want)) in got.iter().zip(&want).enumerate() {
                let equal = got.to_bits() == want.to_bits() || at == 7;
                assert!(equal, "{name}, {at}: {got} instead of {want}");
            }
        }
    }

    /// MLX's order of the best blocks, as `PickBest` ranks them best first, of scores of `bf16` widened to `f32`.
    #[test]
    fn blocks_are_in_mlxs_order() {
        let file = open();
        for (name, numbers) in cases(&file, "order.") {
            let [blocks, keep] = numbers[..] else {
                panic!()
            };
            let get = |part: &str| file.get(&format!("{name}.{part}")).unwrap();
            let backend = Backend::new().unwrap();
            let scores = load::f32s(&backend, &get("scores").to_f32s().unwrap()).unwrap();
            let counts = load::u32s(&backend, &[u32::try_from(blocks).unwrap()]).unwrap();
            let mut ids = buffer(&backend, DType::U32, [keep]);
            let params = PickParams {
                places: blocks,
                keep,
                order: BlockOrder::ByScore,
            };
            let queue = backend.new_queue().unwrap();
            let mut batch = queue.batch();
            (backend.pick_best(&mut batch, &params, &scores, &counts, None, &mut ids)).unwrap();
            // No launch writes what it reads.
            for (_, uses) in batch.launches() {
                let (read, written): (Vec<_>, Vec<_>) =
                    uses.into_iter().partition(|(_, mode)| *mode == Use::Read);
                assert!(
                    written
                        .iter()
                        .all(|(id, _)| read.iter().all(|(other, _)| id != other))
                );
            }
            queue.commit(batch).wait_host().unwrap();
            let got = backend.read_back(&ids).unwrap();
            assert_eq!(got, *get("ids").bytes(), "{name}");
        }
    }

    #[test]
    fn attention_in_one_step_equals_mlxs() {
        let file = open();
        for (name, numbers) in cases(&file, "once.") {
            let [heads, latent, keys] = numbers[..] else {
                panic!()
            };
            let get = |part: &str| file.get(&format!("{name}.{part}")).unwrap();
            let dtype = get("out").desc().dtype;
            // One key head whose keys are its values.
            let attend = AttendParams {
                dtype,
                heads,
                key_heads: 1,
                key: latent,
                value: latent,
                scale: reciprocal_root(&[latent]),
            };
            let got = run(dtype, heads * latent, |backend, batch, out| {
                let q = pattern(backend, &get("q"), heads, latent);
                let held = pattern(backend, &get("keys"), keys, latent);
                let count = view(&load::u32s(backend, &[u32::try_from(keys).unwrap()])?);
                let views = [view(&q), view(&held), view(out)];
                // SAFETY: the buffers hold the heads and every key.
                unsafe { latent::once(backend, batch, &attend, views, None, count, 1) }
            });
            gpu::like_mlx(&name, &got, get("out").bytes(), dtype);
        }
    }

    /// Rows that share a pool, scored together by the reference, whose last pick is a near-tie.
    #[test]
    fn near_ties_at_the_last_pick_are_the_references() {
        let file = open();
        let get = |part: &str| file.get(&format!("picks.{part}")).unwrap();
        let [heads, dim, blocks, keep] = [32, 128, 600, 4];
        let index = PooledIndex {
            heads,
            dim,
            topk: keep * 2,
            block: 2,
            tail: false,
        };
        let backend = Backend::new().unwrap();
        let [queries, weights, pool] =
            ["queries", "weights", "pool"].map(|part| view(&backend.upload(&get(part)).unwrap()));
        // The weights are scaled already.
        let scoring = ScoreParams {
            scale: 1.0,
            ..index.score_params(DType::BF16, Profile::Replay, blocks)
        };
        let picking = PickParams {
            places: blocks,
            keep,
            order: BlockOrder::ByScore,
        };
        let counts = load::u32s(&backend, &[u32::try_from(blocks).unwrap()]).unwrap();
        let mut picks = Vec::new();
        for row in 0..2 {
            let queue = backend.new_queue().unwrap();
            let mut batch = queue.batch();
            let scores = buffer(&backend, DType::F32, [blocks]);
            let mut ids = buffer(&backend, DType::U32, [keep]);
            let views = [
                queries.clone().skip(DType::BF16, row * heads * dim),
                weights.clone().skip(DType::BF16, row * heads),
                view(&scores),
            ];
            let keys = [(pool.clone(), 0, blocks)];
            // SAFETY: the buffers hold two rows and the pool, and a score per block.
            unsafe {
                index::record_scores(&backend, &mut batch, &scoring, views, &keys, &[blocks])
            }
            .unwrap();
            (backend.pick_best(&mut batch, &picking, &scores, &counts, None, &mut ids)).unwrap();
            queue.commit(batch).wait_host().unwrap();
            picks.push(ids.to_bytes());
        }
        assert_eq!(picks.concat(), get("ids").bytes());
        assert_ne!(picks[0], picks[1]);
    }

    /// Values above zero.
    fn made(count: usize, step: usize) -> Vec<bf16> {
        let values = (0..count).map(|i| u8::try_from((i * step + i / 13) % 101).unwrap());
        values
            .map(|v| bf16::from_f32((f32::from(v) + 1.0) / 64.0))
            .collect()
    }

    fn floats(bytes: &[u8]) -> Vec<f32> {
        let values = bytes.as_chunks::<4>().0.iter();
        values.map(|b| f32::from_le_bytes(*b)).collect()
    }

    /// The scores of blocks, written out from the definition.
    fn native_scores(query: &[bf16], pooled: &[bf16], weights: &[f32], scale: f32) -> Vec<f32> {
        let dim = query.len() / weights.len();
        let score = |key: &[bf16]| {
            let heads = query.chunks(dim).zip(weights);
            let terms = heads.map(|(query, weight)| {
                let products = query.iter().zip(key).map(|(a, b)| a.to_f64() * b.to_f64());
                f64::from(*weight) * (products.sum::<f64>() * f64::from(scale)).max(0.0)
            });
            #[expect(clippy::cast_possible_truncation, reason = "rounded to f32")]
            let score = terms.sum::<f64>() as f32;
            score
        };
        pooled.chunks(dim).map(score).collect()
    }

    /// Head weights and scores keep what `bf16` would lose, and blocks are ranked by it, also across merged lists. Each of two rows
    /// has weights of its own, and both are ranked together, in either order.
    #[test]
    #[expect(clippy::too_many_lines, reason = "one step's buffers and launches")]
    fn native_rows_pick_by_scores_that_are_not_rounded() {
        let (heads, dim, blocks, keep) = (3, 70, 2500, 6);
        let index = PooledIndex {
            heads,
            dim,
            topk: keep * 2,
            block: 2,
            tail: false,
        };
        let backend = Backend::new().unwrap();
        let (queries, projected) = (made(2 * heads * dim, 29), made(2 * heads, 17));
        // Blocks differ by less than `bf16` tells apart, in a few of their channels.
        let mut pooled: Vec<bf16> = made(dim, 7).repeat(blocks);
        for (block, key) in pooled.chunks_mut(dim).enumerate() {
            for (at, value) in key[..8].iter_mut().enumerate() {
                let small = u16::try_from(block * (1009 + 38 * at) % (251 - 11 * at)).unwrap();
                *value = bf16::from_f32(f32::from(small) / 65536.0);
            }
        }
        let upload = |values: &[bf16]| {
            let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            let desc = TensorDesc::new(DType::BF16, [values.len()]);
            backend
                .upload(&TensorView::new(desc, &bytes).unwrap())
                .unwrap()
        };
        let (q, p, x) = (upload(&queries), upload(&pooled), upload(&projected));
        let queue = backend.new_queue().unwrap();
        let mut batch = queue.batch();
        let params = index.score_params(DType::BF16, Profile::Native, blocks);
        let keys = [(view(&p), 0, blocks)];

        // Each row's scores on its own.
        let scores = [(); 2].map(|()| buffer(&backend, DType::F32, [blocks]));
        for (row, out) in scores.iter().enumerate() {
            let views = [
                view(&q).skip(DType::BF16, row * heads * dim),
                view(&x).skip(DType::BF16, row * heads),
                view(out),
            ];
            // SAFETY: the buffers hold two rows and the blocks, and a score per block.
            unsafe { index::record_scores(&backend, &mut batch, &params, views, &keys, &[blocks]) }
                .unwrap();
        }

        // Both rows' picks at the same time. Then the other way round.
        let swapped = |values: &[bf16]| {
            let (first, second) = values.split_at(values.len() / 2);
            [second, first].concat()
        };
        let groups = [
            (view(&q), view(&x)),
            (
                view(&upload(&swapped(&queries))),
                view(&upload(&swapped(&projected))),
            ),
        ];
        let picking = PickParams {
            places: blocks,
            keep,
            order: BlockOrder::ByScore,
        };
        let counts = u32::try_from(blocks).unwrap();
        let counts = load::u32s(&backend, &[counts; 2]).unwrap();
        let mut picks = Vec::new();
        for (queries, weights) in groups {
            let scores = buffer(&backend, DType::F32, [2, blocks]);
            let mut ids = buffer(&backend, DType::U32, [2, keep]);
            let views = [queries, weights, view(&scores)];
            // SAFETY: as above, for both rows.
            unsafe {
                index::record_scores(&backend, &mut batch, &params, views, &keys, &[blocks; 2])
            }
            .unwrap();
            (backend.pick_best(&mut batch, &picking, &scores, &counts, None, &mut ids)).unwrap();
            picks.push(ids);
        }
        queue.commit(batch).wait_host().unwrap();

        let [weight_scale, scale] = index.scales();
        let weights: Vec<f32> = projected
            .iter()
            .map(|x| x.to_f32() * weight_scale)
            .collect();
        let picked: Vec<Vec<usize>> = (picks.iter())
            .flat_map(|ids| {
                let bytes = ids.to_bytes();
                let ids: Vec<usize> = (bytes.as_chunks::<4>().0.iter())
                    .map(|id| u32::from_le_bytes(*id) as usize)
                    .collect();
                ids.chunks(keep).map(<[usize]>::to_vec).collect::<Vec<_>>()
            })
            .collect();
        let mut rows = Vec::new();
        for row in 0..2 {
            let query = &queries[row * heads * dim..][..heads * dim];
            let weights = &weights[row * heads..][..heads];
            let got = floats(&scores[row].to_bytes());
            gpu::near(
                "scores",
                &got,
                &native_scores(query, &pooled, weights, scale),
                1e-6,
            );
            let best = |scores: &[f32]| {
                let mut order: Vec<usize> = (0..blocks).collect();
                order.sort_by(|a, b| scores[*b].total_cmp(&scores[*a]).then(a.cmp(b)));
                order.truncate(keep);
                order
            };
            let rounded: Vec<f32> = got.iter().map(|v| bf16::from_f32(*v).to_f32()).collect();
            assert_ne!(best(&got), best(&rounded), "{row}");
            // The row in the first group, and in the second, swapped.
            let ids = [&picked[row], &picked[3 - row]];
            assert_eq!(*ids[0], best(&got), "{row}");
            assert_eq!(ids[0], ids[1], "{row}");
            rows.push(ids[0].clone());
        }
        assert_ne!(rows[0], rows[1]);
    }
}
