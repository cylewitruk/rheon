//! Latent attention.

#[cfg(feature = "testing")]
mod capture;

#[cfg(feature = "testing")]
use std::cell::RefCell;

use rheon_core::{
    Batch as _, DType, Dense, Error, Profile, Result, TensorDesc, backend::Backend as _,
};
use rheon_layers::{
    attn::{
        AttendParams, BlockOrder, CacheRows, ExactLatentAttention, IndexState, LatentArithmetic,
        LatentAttention, LatentParams, LatentState, LatentWeights, PoolGated, PoolParams,
        PooledIndex, Rounding, ScoreParams, SumFrom, check_latent, check_pool_gated,
        check_rounding,
    },
    base::{LayerNorm as _, Linear, NormParams, RmsNorm as _, load},
};

use crate::{
    Backend, Batch, Buffer,
    access::Use,
    attend::latent::{self, Staging},
    base::{self, Format, Launch, Matrix, Scalar, constant, view},
    dispatch::{Arguments, Grid},
    index::{self, Products},
    kernels::{Family, Kernel},
    memory::View,
};

/// Rows whose blocks are ranked at the same time.
const LANES: usize = 16;

/// Records one layer.
struct Layer<'a> {
    backend: &'a Backend,
    params: &'a LatentParams,
    profile: Profile,
    scalar: Scalar,
}

/// What a row reads: how many keys, and of how many best blocks.
#[derive(Clone, Copy)]
struct Choice {
    keys: usize,
    blocks: usize,
}

impl Choice {
    /// The keys that a row with `n` positions reads.
    fn new(index: Option<&PooledIndex>, n: usize) -> Self {
        let Some(index) = index.filter(|index| index.ranks(n - 1, BlockOrder::ByScore)) else {
            return Self { keys: n, blocks: 0 };
        };
        let (complete, tail) = (n / index.block, n % index.block);
        let blocks = complete.min(index.topk / index.block);
        Self {
            keys: blocks * index.block + if index.tail { tail } else { 0 },
            blocks,
        }
    }
}

/// What launches leave to the ones after them. All but the lanes is of one row at a time.
struct Scratch {
    /// Of a row's staged read; its partial sums also of an index's products.
    staging: Staging,
    /// Products of each index head with the blocks' pooled keys, `[index heads, blocks]` in *Replay*.
    heads: View,
    /// For rows that are ranked at the same time.
    lanes: Lanes,
    /// Where a test keeps what the layer computes.
    #[cfg(feature = "testing")]
    capture: Option<RefCell<capture::Capturing>>,
}

/// The rankings of the blocks of rows that are ranked at the same time, a lane a row, each next to the one before. A group's lanes
/// are as wide as its widest row.
struct Lanes {
    /// How many rows.
    rows: usize,
    /// Their scores, in `f32`, room for `[rows, blocks]`.
    scores: View,
    /// Lists of blocks, scratch of the ranking, room for `[rows, blocks]`.
    lists: [View; 2],
    /// The blocks each keeps, best first, room for `[rows, kept]`.
    ids: View,
    /// The places that each reads, in order, room for `[rows, reads]`.
    picks: View,
}

/// What the blocks of rows next to each other are ranked by.
struct Ranked {
    /// Each row's count of blocks, and how many of them it keeps.
    rows: Vec<[usize; 2]>,
    /// The rows' index queries and head weights before they are scaled, and the blocks' pooled keys, of the most blocks of any row.
    queries: View,
    weights: View,
    pooled: View,
}

/// The keys of one sequence, next to each other, and the step's place in them.
struct Sequence {
    latents: View,
    pooled: Option<View>,
    start: usize,
}

/// The step's rows of one layer.
struct Rows {
    /// Latent queries, `[rows, heads, latent]`.
    queries: Buffer,
    /// Index queries, `[rows, heads, dim]`, and head weights before they are scaled, `[rows, heads]`.
    index: Option<(Buffer, Buffer)>,
    /// What attention gives, `[rows, heads, latent]`.
    attended: Buffer,
}

impl Layer<'_> {
    fn values(&self, rows: usize, width: usize) -> Result<Buffer> {
        self.backend
            .alloc(&TensorDesc::new(self.params.dtype, [rows, width]))
    }

    /// Its reads, as [`AttendPicked`](rheon_layers::attn::AttendPicked) takes them: one key head whose keys are its values.
    fn attend_params(&self) -> AttendParams {
        let p = self.params;
        AttendParams {
            dtype: p.dtype,
            heads: p.heads,
            key_heads: 1,
            key: p.latent,
            value: p.latent,
            scale: p.scale(),
        }
    }

    /// Records a copy of `rows`, `width` values each, into `out`, which they fill.
    fn copy(
        &self,
        batch: &mut Batch,
        width: usize,
        rows: CacheRows<'_, Backend>,
        out: &Buffer,
    ) -> Result<()> {
        let bytes = width * self.params.dtype.size_bytes();
        base::copy_rows_by_kernel(self.backend, batch, bytes, &[rows], out)
    }

    /// Cached rows next to each other, and then those of `next`.
    ///
    /// # Safety
    ///
    /// The cached rows must have been checked, and `next`'s buffer hold its rows.
    unsafe fn together(
        &self,
        batch: &mut Batch,
        cached: &[CacheRows<'_, Backend>],
        next: Option<CacheRows<'_, Backend>>,
        width: usize,
    ) -> Result<View> {
        let parts: Vec<_> = cached
            .iter()
            .map(|part| CacheRows { ..*part })
            .chain(next)
            .collect();
        // SAFETY: as for this function.
        unsafe { base::together(self.backend, batch, self.params.dtype, width, &parts) }
    }

    /// Records the pooled keys of `blocks` whole blocks.
    ///
    /// # Safety
    ///
    /// `keys` and `gates` must hold the blocks' positions, `offsets` a block's, and `out` the pooled keys.
    unsafe fn pool_blocks(
        &self,
        batch: &mut Batch,
        index: &PooledIndex,
        blocks: usize,
        views: [View; 4],
    ) -> Result<()> {
        let dtype = self.scalar.dtype();
        let params = PoolParams {
            dtype,
            inputs: dtype,
            width: index.dim,
            block: index.block,
            from: SumFrom::Negative,
        };
        let [values, gates, offsets, out] = views;
        // SAFETY: as for this function.
        unsafe {
            pool(
                self.backend,
                batch,
                &params,
                blocks,
                [values, gates, out],
                Some(offsets),
            )
        }
    }

    /// Records the pooled keys of the blocks that a sequence completes, and returns those of all its blocks.
    ///
    /// # Safety
    ///
    /// The state must have been checked, and `keys` and `gates` hold the step's rows.
    unsafe fn pool(
        &self,
        batch: &mut Batch,
        index: &PooledIndex,
        offsets: &Buffer,
        state: &IndexState<'_, Backend>,
        [start, rows]: [usize; 2],
        [keys, gates]: [CacheRows<'_, Backend>; 2],
    ) -> Result<View> {
        let dim = index.dim;
        let completed = index.completed(start, rows);
        let Some(out) = state.next_pooled.as_deref().filter(|_| completed > 0) else {
            // SAFETY: as for this function.
            return unsafe { self.together(batch, &state.pooled, None, dim) };
        };
        let begun = start % index.block;
        // SAFETY: as for this function; the last rows of checked segments.
        let (keys, gates) = unsafe {
            (
                self.together(batch, &last(&state.keys, begun), Some(keys), dim)?,
                self.together(batch, &last(&state.gates, begun), Some(gates), dim)?,
            )
        };
        let views = [keys, gates, view(offsets), view(out)];
        let pooled = CacheRows {
            buffer: out,
            start: 0,
            rows: completed,
        };
        // SAFETY: as for this function: `completed` blocks of rows are there, and room for as many pooled keys.
        unsafe {
            self.pool_blocks(batch, index, completed, views)?;
            self.together(batch, &state.pooled, Some(pooled), dim)
        }
    }

    /// Records the choice of each row's best blocks, scored as `params` says, and returns their ids, best first. There must be a lane
    /// for each row.
    ///
    /// # Safety
    ///
    /// The views of `ranked` must hold what they are called.
    unsafe fn choose(
        &self,
        batch: &mut Batch,
        scratch: &Scratch,
        params: &ScoreParams,
        ranked: &Ranked,
    ) -> Result<Vec<View>> {
        let rows = ranked.rows.len();
        if rows == 0 {
            return Ok(Vec::new());
        }
        let widest = |at: usize| ranked.rows.iter().map(|row| row[at]).max().unwrap_or(0);
        let (places, keep) = (widest(0), widest(1));
        let lanes = &scratch.lanes;
        let scores = lanes.scores.clone().part(DType::F32, 0, rows * places);
        let lists = (lanes.lists.clone()).map(|list| list.part(DType::U32, 0, rows * places));
        let ids = lanes.ids.clone().part(DType::U32, 0, rows * keep);

        // Each row's scores of as many blocks as the widest row has, in one launch: those past its own blocks aren't ranked.
        let products = Products {
            heads: scratch.heads.clone(),
            sums: scratch.staging.sums.clone(),
        };
        let params = ScoreParams { places, ..*params };
        let views = [&ranked.queries, &ranked.weights, &scores].map(View::clone);
        let keys = [(ranked.pooled.clone(), 0, places)];
        // SAFETY: as for this function, and the scratch holds a product per head and block, and the lanes a score per row and block.
        unsafe {
            index::record_scores(
                self.backend,
                batch,
                &params,
                views,
                &keys,
                &vec![places; rows],
                Some(&products),
            )
        }?;

        // Each row's best, as `PickBest` ranks them: of all its blocks.
        let counts: Vec<u32> = (ranked.rows.iter())
            .map(|[blocks, _]| {
                u32::try_from(*blocks).map_err(|_| Error::Shape(format!("{blocks} blocks")))
            })
            .collect::<Result<_>>()?;
        let counts = view(&load::u32s(self.backend, &counts)?);
        let views = [scores.clone(), counts, ids.clone()];
        // SAFETY: as above; the lists hold an entry per row and block, and the ids as many per row as any keeps.
        unsafe {
            index::rank_picks(
                self.backend,
                batch,
                views,
                None,
                lists,
                [rows, places, keep],
            )
        }?;

        let ids: Vec<View> = (ranked.rows.iter().enumerate())
            .map(|(row, [_, kept])| ids.clone().part(DType::U32, row * keep, *kept))
            .collect();
        #[cfg(feature = "testing")]
        if let Some(capture) = &scratch.capture {
            let rows: Vec<_> = (ranked.rows.iter().zip(&ids).enumerate())
                .map(|(row, (&[blocks, kept], ids))| {
                    let scores = scores.clone().part(DType::F32, row * places, blocks);
                    ([blocks, kept], [scores, ids.clone()])
                })
                .collect();
            // SAFETY: as above.
            unsafe { capture.borrow_mut().ranked(self, batch, &rows) }?;
        }
        Ok(ids)
    }

    /// Scratch for every row of a call, one after another but for their rankings.
    fn reserve(&self, sequences: &[LatentState<'_, Backend>]) -> Result<Scratch> {
        let p = self.params;
        let attend = self.attend_params();
        // The most keys of a staged row and of any, the most blocks of a sparse one and that it keeps, and the most partial sums.
        let (mut keys, mut gathered, mut blocks, mut kept, mut sums) = (0, 0, 0, 0, 0);
        let mut reads = 0;
        let mut ranked = 0;
        for state in sequences {
            let start: usize = state.latents.iter().map(|part| part.rows).sum();
            let mut n = start;
            for chunk in &state.chunks {
                for _ in 0..chunk.rows {
                    n += 1;
                    let choice = Choice::new(p.index.as_ref(), n);
                    if let (Some(index), true) = (&p.index, choice.blocks > 0) {
                        reads = reads.max(choice.keys);
                        let complete = n / index.block;
                        blocks = blocks.max(complete);
                        kept = kept.max(choice.blocks);
                        ranked += 1;
                        if self.profile == Profile::Replay {
                            let params = index.score_params(p.dtype, self.profile, complete);
                            sums = sums.max(index::product(&params, complete)?.partial_values());
                        }
                    }
                    if chunk.rounding == Rounding::Staged {
                        keys = keys.max(choice.keys);
                        if choice.blocks > 0 {
                            gathered = gathered.max(choice.keys);
                        }
                        let products = latent::products(self.scalar, &attend, choice.keys);
                        let most = products.map(|product| product.partial_values());
                        sums = sums.max(most[0]).max(most[1]);
                    }
                }
            }
        }
        let heads = match self.profile {
            Profile::Native => 0,
            Profile::Replay => p.index.map_or(0, |index| index.heads),
        };
        let wide = |dtype, shape: [usize; 2]| {
            let buffer = self.backend.alloc(&TensorDesc::new(dtype, shape))?;
            Ok::<_, Error>(view(&buffer))
        };
        let lanes = match self.profile {
            Profile::Native => ranked.clamp(1, LANES),
            // Its rows share other scratch.
            Profile::Replay => 1,
        };
        let ids = || wide(DType::U32, [lanes, blocks]);
        let staged = if keys > 0 { p.heads } else { 0 };
        Ok(Scratch {
            staging: Staging {
                scaled: wide(p.dtype, [staged, p.latent])?,
                scores: wide(p.dtype, [staged, keys])?,
                weights: wide(p.dtype, [staged, keys])?,
                gathered: Some(wide(p.dtype, [gathered, p.latent])?),
                sums: wide(DType::F32, [sums, 1])?,
            },
            heads: wide(p.dtype, [heads, blocks])?,
            lanes: Lanes {
                rows: lanes,
                scores: wide(DType::F32, [lanes, blocks])?,
                lists: [ids()?, ids()?],
                ids: wide(DType::U32, [lanes, kept])?,
                picks: wide(DType::U32, [lanes, reads])?,
            },
            #[cfg(feature = "testing")]
            capture: None,
        })
    }

    /// Records the attention of one sequence's rows, which are `first` and after in the step.
    ///
    /// # Safety
    ///
    /// `rows` must hold the step's rows, `sequence` its keys, and `scratch` be [reserved](Self::reserve) for them.
    unsafe fn attend(
        &self,
        batch: &mut Batch,
        state: &LatentState<'_, Backend>,
        sequence: &Sequence,
        rows: &Rows,
        scratch: &Scratch,
        first: usize,
    ) -> Result<()> {
        let (p, dtype) = (self.params, self.params.dtype);
        let width = p.heads * p.latent;
        let attend = self.attend_params();
        let roundings = state
            .chunks
            .iter()
            .flat_map(|chunk| std::iter::repeat_n(chunk.rounding, chunk.rows));
        let all: Vec<_> = roundings.enumerate().collect();
        let chosen = |row: usize| Choice::new(p.index.as_ref(), sequence.start + row + 1);
        // Each row's count of keys.
        let counts = (0..all.len()).map(|row| {
            let keys = chosen(row).keys;
            u32::try_from(keys).map_err(|_| Error::Unsupported("reads past 2^32, on Metal"))
        });
        let counts = view(&load::u32s(
            self.backend,
            &counts.collect::<Result<Vec<_>>>()?,
        )?);
        for group in all.chunks(scratch.lanes.rows) {
            // A row ranks once it is past the index's first keys, so those of a group that do are its last.
            let ranked: Vec<usize> = (group.iter().map(|&(row, _)| row))
                .filter(|&row| chosen(row).blocks > 0)
                .collect();
            let mut ids = Vec::new().into_iter();
            if let (Some(index), Some((query, weights)), Some(pooled), Some(&from)) =
                (&p.index, &rows.index, &sequence.pooled, ranked.first())
            {
                let part = |buffer, values| {
                    view(buffer).part(dtype, (first + from) * values, ranked.len() * values)
                };
                let sizes = ranked.iter().map(|&row| {
                    let blocks = (sequence.start + row + 1) / index.block;
                    [blocks, chosen(row).blocks]
                });
                let ranked = Ranked {
                    rows: sizes.collect(),
                    queries: part(query, index.heads * index.dim),
                    weights: part(weights, index.heads),
                    pooled: pooled.clone(),
                };
                let params = index.score_params(dtype, self.profile, 0);
                // SAFETY: as for this function; there are no more rows than lanes.
                ids = unsafe { self.choose(batch, scratch, &params, &ranked) }?.into_iter();
            }

            // Every ranked row's places before any row reads, so that the reads run together: its blocks' and then its unfinished
            // block's, as `ExpandBlocks` places them, in its lane. Any other row reads its first keys.
            let widest = ranked.iter().map(|&row| chosen(row).keys).max();
            let mut listed = Vec::with_capacity(group.len());
            for (lane, &(row, _)) in group.iter().enumerate() {
                let (choice, place) = (chosen(row), sequence.start + row);
                let ids = if choice.blocks > 0 { ids.next() } else { None };
                let picks = match (&p.index, ids, widest) {
                    (Some(index), Some(ids), Some(widest)) => {
                        let picks = (scratch.lanes.picks.clone()).part(
                            DType::U32,
                            lane * widest,
                            choice.keys,
                        );
                        let sizes = [place, choice.blocks, index.block, choice.keys];
                        // SAFETY: as for this function; the lane holds the row's picks.
                        unsafe {
                            index::place_picks(
                                self.backend,
                                batch,
                                sizes,
                                index.tail,
                                Some(ids),
                                picks.clone(),
                            )
                        }?;
                        Some((picks, choice.keys))
                    }
                    _ => None,
                };
                listed.push(picks);
            }

            for (&(row, rounding), listed) in group.iter().zip(listed) {
                let keys = chosen(row).keys;
                let part = |buffer| view(buffer).part(dtype, (first + row) * width, width);
                let views = [
                    part(&rows.queries),
                    sequence.latents.clone(),
                    part(&rows.attended),
                ];
                let count = counts.clone().part(DType::U32, row, 1);
                // SAFETY: as for this function; every key read is one of the row's.
                unsafe {
                    match rounding {
                        Rounding::Once => {
                            latent::once(self.backend, batch, &attend, views, listed, count, 1)
                        }
                        Rounding::Staged => {
                            let read = (&attend, &scratch.staging);
                            let count = (count, keys);
                            latent::staged(self.backend, batch, read, views, listed, count)
                        }
                    }
                }?;
            }
        }
        Ok(())
    }
}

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

/// The last `rows` rows of `cached`.
fn last<'a>(cached: &[CacheRows<'a, Backend>], rows: usize) -> Vec<CacheRows<'a, Backend>> {
    let mut left = rows;
    let mut parts: Vec<_> = cached
        .iter()
        .rev()
        .map_while(|part| {
            let taken = part.rows.min(left);
            left -= taken;
            (taken > 0 || left > 0).then_some(CacheRows {
                buffer: part.buffer,
                start: part.start + part.rows - taken,
                rows: taken,
            })
        })
        .collect();
    parts.reverse();
    parts
}

impl<Q: Format> LatentAttention<Q> for Backend
where
    Self: Linear<Q, Matrix = Matrix>,
{
    fn latent_attention(
        &self,
        batch: &mut Batch,
        params: &LatentParams,
        weights: &LatentWeights<Matrix, Self>,
        arithmetic: &LatentArithmetic,
        x: &Buffer,
        sequences: &mut [LatentState<'_, Self>],
        out: &mut Buffer,
    ) -> Result<()> {
        self.latent::<Q>(
            batch,
            params,
            weights,
            arithmetic,
            x,
            sequences,
            out,
            |_| {},
        )
        .map(drop)
    }
}

impl Backend {
    /// Records [`LatentAttention::latent_attention`], once `tap` has seen its scratch, and returns the scratch.
    #[expect(
        clippy::many_single_char_names,
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "a layer's parts in order"
    )]
    fn latent<Q: Format>(
        &self,
        batch: &mut Batch,
        params: &LatentParams,
        weights: &LatentWeights<Matrix, Self>,
        arithmetic: &LatentArithmetic,
        x: &Buffer,
        sequences: &[LatentState<'_, Self>],
        out: &Buffer,
        tap: fn(&mut Scratch),
    ) -> Result<Scratch>
    where
        Self: Linear<Q, Matrix = Matrix>,
    {
        let p = params;
        let (w, a) = (weights, arithmetic);
        let (dtype, hidden) = (p.dtype, p.hidden);
        let layer = Layer {
            backend: self,
            params,
            profile: a.profile,
            scalar: Scalar::new(dtype)?,
        };
        let rank = w.q_a.shape()[0];
        let total = check_latent(params, weights, rank, x, sequences, out)?;
        check_rounding(a.profile, sequences)?;
        let matrices = [&w.q_a, &w.q_b, &w.kv_a, &w.o];
        let index_matrices = w.index.iter();
        let index_matrices = index_matrices.flat_map(|i| [&i.query, &i.key, &i.weight, &i.gate]);
        let mut all = matrices
            .into_iter()
            .chain(&w.keys)
            .chain(&w.values)
            .chain(index_matrices);
        all.try_for_each(Q::check)?;

        let norm = |width| NormParams {
            dtype,
            width,
            eps: p.norm_eps,
        };
        let (wide, heads) = (p.heads * p.query, p.heads);
        let [low, mut normed] = [layer.values(total, rank)?, layer.values(total, rank)?];
        let query = layer.values(total, wide)?;
        let (raw, mut latents) = (
            layer.values(total, p.latent)?,
            layer.values(total, p.latent)?,
        );
        let spread = heads * p.latent;
        let mut rows = Rows {
            queries: layer.values(total, spread)?,
            index: None,
            attended: layer.values(total, spread)?,
        };
        let outputs = heads * p.value;
        let values = layer.values(total, outputs)?;

        let mut scratch = layer.reserve(sequences)?;
        tap(&mut scratch);
        let product =
            |batch: &mut Batch, matrix: &Matrix, shape, choice, x: &Buffer, out: &Buffer| {
                matrix.check_shape(shape)?;
                base::whole_product(self, batch, dtype, choice, false, matrix, x, out)
            };
        batch.atomically(|batch| {
            product(batch, &w.q_a, [rank, hidden], a.q_a, x, &low)?;
            self.rms_norm(batch, &norm(rank), &w.q_norm, &low, &mut normed)?;
            product(batch, &w.q_b, [wide, rank], a.q_b, &normed, &query)?;
            product(batch, &w.kv_a, [p.latent, hidden], a.kv_a, x, &raw)?;
            self.rms_norm(batch, &norm(p.latent), &w.kv_norm, &raw, &mut latents)?;
            for (matrices, shape) in [
                (&w.keys, [p.query, p.latent]),
                (&w.values, [p.value, p.latent]),
            ] {
                matrices.iter().try_for_each(|m| m.check_shape(shape))?;
            }
            base::grouped(
                self,
                batch,
                dtype,
                a.keys,
                true,
                &w.keys,
                &query,
                &rows.queries,
            )?;

            let mut index_rows = None;
            if let (Some(index), Some(i)) = (&p.index, &w.index) {
                let (queries, projected) = (
                    layer.values(total, index.heads * index.dim)?,
                    layer.values(total, index.heads)?,
                );
                let [raw, keys, gates] = [(); 3].map(|()| layer.values(total, index.dim));
                let (raw, mut keys, mut gates) = (raw?, keys?, gates?);
                let shape = [index.heads * index.dim, rank];
                product(batch, &i.query, shape, a.query, &normed, &queries)?;
                product(
                    batch,
                    &i.weight,
                    [index.heads, hidden],
                    a.weight,
                    x,
                    &projected,
                )?;
                product(batch, &i.key, [index.dim, hidden], a.key, x, &raw)?;
                i.gate.check_shape([index.dim, hidden])?;
                self.matmul_by_inputs(batch, dtype, a.gate, &i.gate, x, &mut gates)?;
                let (norm, bias) = (index.key_norm(dtype), Some(&i.key_bias));
                self.layer_norm(batch, &norm, &i.key_norm, bias, &raw, &mut keys)?;
                rows.index = Some((queries, projected));
                index_rows = Some((index, i, keys, gates));
            }

            let mut first = 0;
            for state in sequences {
                let count: usize = state.chunks.iter().map(|chunk| chunk.rows).sum();
                if count == 0 {
                    continue;
                }
                let start = state.latents.iter().map(|part| part.rows).sum();
                let step = |buffer| CacheRows {
                    buffer,
                    start: first,
                    rows: count,
                };
                layer.copy(batch, p.latent, step(&latents), state.next_latents)?;
                let next = CacheRows {
                    buffer: &*state.next_latents,
                    start: 0,
                    rows: count,
                };
                // SAFETY: the call is checked, and the buffers hold the sequence's rows from `first` on.
                unsafe {
                    let kept = layer.together(batch, &state.latents, Some(next), p.latent)?;
                    let pooled = match (&index_rows, &state.index) {
                        (Some((index, i, keys, gates)), Some(held)) => {
                            layer.copy(batch, index.dim, step(keys), held.next_keys)?;
                            layer.copy(batch, index.dim, step(gates), held.next_gates)?;
                            let (place, next) = ([start, count], [step(keys), step(gates)]);
                            Some(layer.pool(batch, index, &i.offsets, held, place, next)?)
                        }
                        _ => None,
                    };
                    let sequence = Sequence {
                        latents: kept,
                        pooled,
                        start,
                    };
                    layer.attend(batch, state, &sequence, &rows, &scratch, first)?;
                }
                first += count;
            }

            #[cfg(feature = "testing")]
            if let Some(capture) = &scratch.capture {
                capture.borrow_mut().keep(p, sequences, &rows);
            }
            base::grouped(
                self,
                batch,
                dtype,
                a.values,
                false,
                &w.values,
                &rows.attended,
                &values,
            )?;
            product(batch, &w.o, [hidden, outputs], a.o, &values, out)
        })?;
        Ok(scratch)
    }
}

/// Rows are computed one at a time, over exactly the keys that each reads.
impl ExactLatentAttention<Dense> for Backend {}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use half::bf16;
    use rheon_core::{
        Backend as _, Batch as _, Completion as _, DenseMatrix, Queue as _, ReadBack as _,
        TensorView,
    };
    use rheon_layers::attn::{BlockOrder, Chunk, IndexWeights, PickBest as _, PickParams};
    use rheon_weights_safetensors::Safetensors;

    use crate::{buffer, gpu};

    use super::{
        Arguments, Backend, Batch, Buffer, CacheRows, Choice, DType, Dense, Error, IndexState,
        LatentArithmetic, LatentAttention, LatentParams, LatentState, LatentWeights, Launch, Layer,
        Linear, Matrix, PooledIndex, Profile, Ranked, Result, Rounding, Scalar, ScoreParams,
        TensorDesc, Use, base, constant, index, latent, load, view,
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

    fn params(dtype: DType, heads: usize, query: usize, latent: usize) -> LatentParams {
        LatentParams {
            dtype,
            hidden: 1,
            heads,
            query,
            value: 1,
            latent,
            norm_eps: 0.0,
            index: None,
        }
    }

    /// What `record` writes to a buffer of `values` values.
    fn run(
        params: &LatentParams,
        values: usize,
        record: impl FnOnce(&Layer<'_>, &mut Batch, &Buffer) -> Result<()>,
    ) -> Vec<u8> {
        let backend = Backend::new().unwrap();
        let layer = Layer {
            backend: &backend,
            params,
            profile: Profile::Replay,
            scalar: Scalar::new(params.dtype).unwrap(),
        };
        let out = buffer(&backend, params.dtype, [values]);
        let queue = backend.new_queue().unwrap();
        let mut batch = queue.batch();
        record(&layer, &mut batch, &out).unwrap();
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
            let params = params(want.desc().dtype, 1, 1, 1);
            let got = run(&params, rows * width, |layer, batch, out| {
                let table = file.get(&format!("{name}.x")).unwrap();
                let x = pattern(layer.backend, &table, rows, width);
                let launch: Launch = latent::softmax(layer.scalar, rows, width);
                let buffers = [(view(&x), Use::Read), (view(out), Use::Write)];
                let arguments = Arguments::in_order(buffers, [constant(width)?]);
                // SAFETY: both hold the rows.
                unsafe { base::launch(layer.backend, batch, &launch, arguments) }
            });
            gpu::like_mlx(&name, &got, want.bytes(), params.dtype);
        }
    }

    #[test]
    fn pooled_keys_equal_the_references() {
        let file = open();
        let index = PooledIndex {
            heads: 1,
            dim: 24,
            topk: 4,
            block: 4,
            tail: true,
        };
        for (name, _) in cases(&file, "pool.") {
            let get = |part: &str| file.get(&format!("{name}.{part}")).unwrap();
            let params = params(get("out").desc().dtype, 1, 1, 1);
            let got = run(&params, 5 * 24, |layer, batch, out| {
                let [keys, gates, offsets] = ["keys", "gates", "offsets"]
                    .map(|part| view(&layer.backend.upload(&get(part)).unwrap()));
                // SAFETY: the buffers hold five blocks of four positions.
                unsafe { layer.pool_blocks(batch, &index, 5, [keys, gates, offsets, view(out)]) }
            });
            gpu::like_mlx(&name, &got, get("out").bytes(), params.dtype);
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
            let got = run(&params(DType::F32, 1, 1, 1), 60, |layer, batch, out| {
                let [products, weights] = ["scores", "weights"]
                    .map(|part| view(&layer.backend.upload(&get(part)).unwrap()));
                let views = [products, weights, view(out)];
                // SAFETY: the buffers hold 60 blocks.
                unsafe { index::sum_heads(layer.backend, batch, &scoring, 60, views) }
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
            let params = params(get("out").desc().dtype, heads, latent, latent);
            let got = run(&params, heads * latent, |layer, batch, out| {
                let q = pattern(layer.backend, &get("q"), heads, latent);
                let held = pattern(layer.backend, &get("keys"), keys, latent);
                let count = view(&load::u32s(layer.backend, &[u32::try_from(keys).unwrap()])?);
                let views = [view(&q), view(&held), view(out)];
                let attend = layer.attend_params();
                // SAFETY: the buffers hold the heads and every key.
                unsafe { latent::once(layer.backend, batch, &attend, views, None, count, 1) }
            });
            gpu::like_mlx(&name, &got, get("out").bytes(), params.dtype);
        }
    }

    #[test]
    fn rows_read_their_best_blocks_and_the_rest() {
        let index = PooledIndex {
            heads: 1,
            dim: 1,
            topk: 8,
            block: 4,
            tail: true,
        };
        let choice = |index: Option<&PooledIndex>, n| {
            let choice = Choice::new(index, n);
            (choice.keys, choice.blocks)
        };
        assert_eq!(choice(None, 9), (9, 0));
        assert_eq!(choice(Some(&index), 8), (8, 0));
        assert_eq!(choice(Some(&index), 9), (9, 2));
        assert_eq!(choice(Some(&index), 11), (11, 2));
        assert_eq!(choice(Some(&index), 12), (8, 2));
        assert_eq!(choice(Some(&index), 21), (9, 2));
        let index = PooledIndex {
            tail: false,
            ..index
        };
        assert_eq!(choice(Some(&index), 21), (8, 2));
        assert!(latent::CHUNK.is_multiple_of(32));
    }

    fn matrix(backend: &Backend, shape: [usize; 2]) -> Matrix {
        let desc = TensorDesc::new(DType::F32, shape);
        let bytes = vec![0; desc.byte_len()];
        let matrix = DenseMatrix::new(TensorView::new(desc, &bytes).unwrap()).unwrap();
        Linear::<Dense>::matrix(backend, &matrix.into()).unwrap()
    }

    /// A layer of `index`, which has two heads of 3 values, with weights of zeros. `o` is the shape of its last matrix.
    fn indexed(
        backend: &Backend,
        index: PooledIndex,
        o: [usize; 2],
    ) -> (LatentParams, LatentWeights<Matrix, Backend>) {
        let params = LatentParams {
            hidden: 4,
            value: 3,
            index: Some(index),
            ..params(DType::F32, 2, 5, 6)
        };
        let values = |len| buffer(backend, DType::F32, [len]);
        let matrix = |shape| matrix(backend, shape);
        let weights = LatentWeights {
            q_a: matrix([7, 4]),
            q_norm: values(7),
            q_b: matrix([10, 7]),
            kv_a: matrix([6, 4]),
            kv_norm: values(6),
            keys: vec![matrix([5, 6]), matrix([5, 6])],
            values: vec![matrix([3, 6]), matrix([3, 6])],
            o: matrix(o),
            index: Some(IndexWeights {
                query: matrix([6, 7]),
                key: matrix([3, 4]),
                key_norm: values(3),
                key_bias: values(3),
                weight: matrix([2, 4]),
                gate: matrix([3, 4]),
                offsets: values(index.block * index.dim),
            }),
        };
        (params, weights)
    }

    /// A step of two rows after three, with an index. `o` is the shape of the layer's last matrix. Returns the call's result, what it
    /// recorded, and its buffers: the caches before and after, and the output.
    fn call(o: [usize; 2]) -> (Result<()>, Batch, [[u64; 4]; 2], u64) {
        let backend = Backend::new().unwrap();
        let index = PooledIndex {
            heads: 2,
            dim: 3,
            topk: 2,
            block: 2,
            tail: true,
        };
        let (params, weights) = indexed(&backend, index, o);
        let values = |len| buffer(&backend, DType::F32, [len]);
        let held = [18, 9, 9, 3].map(values);
        let mut next = [12, 6, 6, 3].map(values);
        let ids = [
            held.each_ref().map(|b| b.0.id()),
            next.each_ref().map(|b| b.0.id()),
        ];
        let part = |at: usize, rows| {
            vec![CacheRows {
                buffer: &held[at],
                start: 0,
                rows,
            }]
        };
        let [next_latents, next_keys, next_gates, next_pooled] = &mut next;
        let mut states = [LatentState {
            chunks: vec![Chunk {
                rows: 2,
                rounding: Rounding::Once,
            }],
            latents: part(0, 3),
            next_latents,
            index: Some(IndexState {
                keys: part(1, 3),
                gates: part(2, 3),
                pooled: part(3, 1),
                next_keys,
                next_gates,
                next_pooled: Some(next_pooled),
            }),
        }];
        let mut batch = backend.new_queue().unwrap().batch();
        let (x, mut out) = (values(8), values(8));
        let out_id = out.0.id();
        let done = LatentAttention::<Dense>::latent_attention(
            &backend,
            &mut batch,
            &params,
            &weights,
            &LatentArithmetic::default(),
            &x,
            &mut states,
            &mut out,
        );
        (done, batch, ids, out_id)
    }

    /// Every cache before the step is read, everything after it is written, and nothing before it is. All are launches: copies
    /// stay among them.
    #[test]
    fn commands_say_what_they_read_and_write() {
        let (done, batch, [held, next], out) = call([4, 6]);
        done.unwrap();
        let commands = batch.commands();
        assert_eq!(commands.len(), batch.launches().len());
        let uses = |id, mode| {
            let uses = commands.iter().filter(|uses| uses.contains(&(id, mode)));
            uses.count()
        };
        for id in held {
            assert!(uses(id, Use::Read) > 0);
            assert_eq!(uses(id, Use::Write), 0);
        }
        for id in next {
            assert_eq!(uses(id, Use::Write), 1);
        }
        assert_eq!(uses(out, Use::Write), 1);
        let last = commands.last().unwrap();
        assert!(last.contains(&(out, Use::Write)));
        // What is read was written before, or is a weight, a cache or the input.
        let mut written = Vec::new();
        for uses in &commands {
            for (id, mode) in uses {
                if *mode == Use::Read && next.contains(id) {
                    assert!(written.contains(id));
                }
            }
            written.extend(
                uses.iter()
                    .filter(|(_, m)| *m == Use::Write)
                    .map(|(id, _)| *id),
            );
        }
    }

    /// Ranked rows of a group score, rank, place their picks and read together: a step of 16 rows takes no more steps on the device,
    /// each waiting for the one before, when all of them rank than when one does.
    #[test]
    fn ranked_rows_of_a_group_wait_no_longer_than_one() {
        let backend = Backend::new().unwrap();
        let queue = backend.new_timed_queue().unwrap();
        let index = PooledIndex {
            heads: 2,
            dim: 3,
            topk: 32,
            block: 16,
            tail: false,
        };
        let (params, weights) = indexed(&backend, index, [4, 6]);
        let arithmetic = LatentArithmetic {
            profile: Profile::Native,
            ..LatentArithmetic::default()
        };
        let values = |len| buffer(&backend, DType::F32, [len]);
        let rows = 16;

        // After 17 positions only the last row ranks, of 2 blocks; after 1,023, every row does, of 64. Each step completes a block.
        let steps = [17, 1023].map(|history: usize| {
            let held = [history * 6, history * 3, history * 3, history / 16 * 3].map(values);
            let mut next = [rows * 6, rows * 3, rows * 3, 3].map(values);
            let cached = |at: usize, rows| {
                vec![CacheRows {
                    buffer: &held[at],
                    start: 0,
                    rows,
                }]
            };
            let [next_latents, next_keys, next_gates, next_pooled] = &mut next;
            let mut states = [LatentState {
                chunks: vec![Chunk {
                    rows,
                    rounding: Rounding::Once,
                }],
                latents: cached(0, history),
                next_latents,
                index: Some(IndexState {
                    keys: cached(1, history),
                    gates: cached(2, history),
                    pooled: cached(3, history / 16),
                    next_keys,
                    next_gates,
                    next_pooled: Some(next_pooled),
                }),
            }];
            let (x, mut out) = (values(4 * rows), values(4 * rows));
            let mut batch = queue.batch();
            LatentAttention::<Dense>::latent_attention(
                &backend,
                &mut batch,
                &params,
                &weights,
                &arithmetic,
                &x,
                &mut states,
                &mut out,
            )
            .unwrap();
            let id = batch.id();
            queue.commit(batch).wait_host().unwrap();
            let ran = queue.take_times(id);
            ran.iter().map(|ran| ran.steps).sum::<usize>()
        });

        assert!(
            steps[1] <= steps[0],
            "steps when one row ranks and all do: {steps:?}"
        );
    }

    /// Also when it is the last product that fails.
    #[test]
    fn layers_that_fail_record_nothing() {
        let (done, batch, ..) = call([4, 7]);
        assert_matches!(done, Err(Error::Shape(_)));
        assert!(batch.steps.is_empty());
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
        let params = LatentParams {
            index: Some(index),
            ..params(DType::BF16, 1, 1, 1)
        };
        let layer = Layer {
            backend: &backend,
            params: &params,
            profile: Profile::Replay,
            scalar: Scalar::Bf16,
        };
        let held = buffer(&backend, DType::BF16, [1]);
        let mut next = buffer(&backend, DType::BF16, [1]);
        let state = LatentState {
            chunks: vec![Chunk {
                rows: 1,
                rounding: Rounding::Once,
            }],
            latents: vec![CacheRows {
                buffer: &held,
                start: 0,
                rows: 2 * blocks - 1,
            }],
            next_latents: &mut next,
            index: None,
        };
        let scratch = layer.reserve(&[state]).unwrap();
        let [queries, weights, pool] =
            ["queries", "weights", "pool"].map(|part| view(&backend.upload(&get(part)).unwrap()));
        // The weights are scaled already.
        let scores = ScoreParams {
            scale: 1.0,
            ..index.score_params(DType::BF16, Profile::Replay, 0)
        };
        let mut picks = Vec::new();
        for row in 0..2 {
            let queue = backend.new_queue().unwrap();
            let mut batch = queue.batch();
            let ranked = Ranked {
                rows: vec![[blocks, keep]],
                queries: queries.clone().skip(DType::BF16, row * heads * dim),
                weights: weights.clone().skip(DType::BF16, row * heads),
                pooled: pool.clone(),
            };
            // SAFETY: the buffers hold two rows and the pool.
            let ids = unsafe { layer.choose(&mut batch, &scratch, &scores, &ranked) };
            queue.commit(batch).wait_host().unwrap();
            picks.push(ids.unwrap()[0].allocation().read()[..keep * 4].to_vec());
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
    /// has weights of its own.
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
        let params = LatentParams {
            index: Some(index),
            ..params(DType::BF16, 1, 1, 1)
        };
        let layer = Layer {
            backend: &backend,
            params: &params,
            profile: Profile::Native,
            scalar: Scalar::Bf16,
        };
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
        let scores = [(); 2].map(|()| view(&buffer(&backend, DType::F32, [blocks])));
        let held = buffer(&backend, DType::BF16, [1]);
        let mut next = buffer(&backend, DType::BF16, [1]);
        let state = LatentState {
            chunks: vec![Chunk {
                rows: 2,
                rounding: Rounding::Once,
            }],
            latents: vec![CacheRows {
                buffer: &held,
                start: 0,
                rows: 2 * blocks - 1,
            }],
            next_latents: &mut next,
            index: None,
        };
        let scratch = layer.reserve(&[state]).unwrap();
        let (q, p, x) = (upload(&queries), upload(&pooled), upload(&projected));
        let queue = backend.new_queue().unwrap();
        let mut batch = queue.batch();
        let params = index.score_params(DType::BF16, Profile::Native, blocks);
        for (row, out) in scores.iter().enumerate() {
            let views = [
                view(&q).skip(DType::BF16, row * heads * dim),
                view(&x).skip(DType::BF16, row * heads),
                out.clone(),
            ];
            let keys = [(view(&p), 0, blocks)];
            // SAFETY: the buffers hold two rows and the blocks, and a score per block.
            unsafe {
                index::record_scores(&backend, &mut batch, &params, views, &keys, &[blocks], None)
            }
            .unwrap();
        }
        // Both rows at the same time. Then the other way round, with the same scratch, whose lanes hold what the first group left.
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
        let mut picks = Vec::new();
        for (queries, weights) in groups {
            let ranked = Ranked {
                rows: vec![[blocks, keep]; 2],
                queries,
                weights,
                pooled: view(&p),
            };
            // SAFETY: as above.
            let ids = unsafe { layer.choose(&mut batch, &scratch, &params, &ranked) };
            for ids in ids.unwrap() {
                let kept = buffer(&backend, DType::U32, [keep]);
                // SAFETY: both hold the ids.
                unsafe {
                    let kinds = [Scalar::F32; 2];
                    let views = [ids, view(&kept)];
                    base::convert(&backend, &mut batch, kinds, keep, views)
                }
                .unwrap();
                picks.push(kept);
            }
        }
        queue.commit(batch).wait_host().unwrap();
        let [weight_scale, scale] = index.scales();
        let weights: Vec<f32> = projected
            .iter()
            .map(|x| x.to_f32() * weight_scale)
            .collect();
        let mut rows = Vec::new();
        for row in 0..2 {
            let query = &queries[row * heads * dim..][..heads * dim];
            let weights = &weights[row * heads..][..heads];
            let got = floats(&scores[row].allocation().read()[..blocks * 4]);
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
            let ids = [row, 3 - row].map(|at| -> Vec<usize> {
                let bytes = picks[at].to_bytes();
                let ids = bytes.as_chunks::<4>().0.iter();
                ids.map(|id| u32::from_le_bytes(*id) as usize).collect()
            });
            assert_eq!(ids[0], best(&got), "{row}");
            assert_eq!(ids[0], ids[1], "{row}");
            rows.push(ids);
        }
        assert_ne!(rows[0], rows[1]);
    }

    /// Scratch doesn't grow with the rows of a call that read as many keys.
    #[test]
    fn rows_share_their_scratch() {
        let params = LatentParams {
            hidden: 2,
            index: Some(PooledIndex {
                heads: 2,
                dim: 3,
                topk: 4,
                block: 2,
                tail: true,
            }),
            ..params(DType::F32, 3, 2, 128)
        };
        let backend = Backend::new().unwrap();
        let layer = Layer {
            backend: &backend,
            params: &params,
            profile: Profile::Replay,
            scalar: Scalar::F32,
        };
        let sizes = |rows: usize, rounding| {
            let held = buffer(&backend, DType::F32, [1]);
            let mut next = buffer(&backend, DType::F32, [1]);
            let state = LatentState {
                chunks: vec![Chunk { rows, rounding }],
                latents: vec![CacheRows {
                    buffer: &held,
                    start: 0,
                    rows: 100 - rows,
                }],
                next_latents: &mut next,
                index: None,
            };
            let s = layer.reserve(&[state]).unwrap();
            let lanes = s.lanes;
            assert_eq!(lanes.rows, 1);
            let [first, second] = lanes.lists;
            let views = [
                s.staging.scaled,
                s.staging.scores,
                s.staging.weights,
                s.staging.gathered.unwrap(),
                s.heads,
                lanes.scores,
                first,
                second,
                lanes.ids,
                lanes.picks,
                s.staging.sums,
            ];
            views.map(|view| view.allocation().len())
        };
        // Four keys in two blocks, and one more where a block is unfinished; fifty blocks, two of them kept; eight parts of a split
        // product.
        let (parts, scaled, gathered) = (8 * 3 * 5 * 4, 3 * 128 * 4, 5 * 128 * 4);
        let staged = [scaled, 60, 60, gathered, 400, 200, 200, 200, 8, 20, parts];
        assert_eq!(sizes(2, Rounding::Staged), staged);
        assert_eq!(sizes(90, Rounding::Staged), staged);
        // As launches use it.
        let values = |len| buffer(&backend, DType::F32, [len]);
        let (held, mut next) = (values(1), values(1));
        let state = LatentState {
            chunks: vec![Chunk {
                rows: 2,
                rounding: Rounding::Staged,
            }],
            latents: vec![CacheRows {
                buffer: &held,
                start: 0,
                rows: 2,
            }],
            next_latents: &mut next,
            index: None,
        };
        let scratch = layer.reserve(&[state]).unwrap();
        let mut batch = backend.new_queue().unwrap().batch();
        let (queries, keys, out) = (values(384), values(4 * 128), values(384));
        for n in [3, 4] {
            let choice = Choice::new(params.index.as_ref(), n);
            let views = [view(&queries), view(&keys), view(&out)];
            let (attend, count) = (layer.attend_params(), (view(&values(1)), choice.keys));
            let read = (&attend, &scratch.staging);
            // SAFETY: nothing is committed.
            unsafe { latent::staged(&backend, &mut batch, read, views, None, count) }.unwrap();
        }
        let sums = scratch.staging.sums.allocation().id();
        let writes = batch.launches().into_iter();
        let writes = writes.filter(|(_, uses)| uses.contains(&(sums, Use::Write)));
        assert_eq!(writes.count(), 2);
        assert_eq!(sizes(90, Rounding::Once)[..4], [0; 4]);
    }
}
