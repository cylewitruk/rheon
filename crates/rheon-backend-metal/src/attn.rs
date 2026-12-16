//! Latent attention.

#[cfg(feature = "testing")]
mod capture;

#[cfg(feature = "testing")]
use std::cell::RefCell;
use std::sync::Arc;

use rheon_core::{
    Batch as _, DType, Dense, Error, Profile, Result, TensorDesc, WeightArithmetic,
    backend::Backend as _,
};
use rheon_layers::{
    attn::{
        CacheRows, ExactLatentAttention, IndexState, LatentArithmetic, LatentAttention,
        LatentParams, LatentState, LatentWeights, PoolGated, PoolParams, PooledIndex, Rounding,
        SumFrom, check_latent, check_pool_gated, check_rounding,
    },
    base::{Linear, NormParams, RmsNorm as _},
};

use crate::{
    Backend, Batch, Buffer,
    access::Use,
    base::{self, Format, Launch, Matrix, Scalar, Size, constant, view},
    dispatch::{Arguments, Grid},
    gemm::Gemm,
    kernels::{Family, Kernel},
    memory::{Allocation, View},
};

/// Blocks that are ranked together.
const CHUNK: usize = 1024;

/// Rows whose blocks are ranked at the same time.
const LANES: usize = 16;

/// Keys that MLX's softmax takes in one pass.
const ONE_PASS: usize = 4096;

/// Records one layer.
struct Layer<'a> {
    backend: &'a Backend,
    params: &'a LatentParams,
    profile: Profile,
    scalar: Scalar,
}

/// What a row reads, as kernels take it.
#[derive(Clone, Copy)]
struct Choice {
    keys: usize,
    blocks: usize,
    block: usize,
    rest: usize,
}

impl Choice {
    /// The keys that a row with `n` positions reads.
    fn new(index: Option<&PooledIndex>, n: usize) -> Self {
        let Some(index) = index.filter(|index| n > index.topk) else {
            return Self {
                keys: n,
                blocks: 0,
                block: 1,
                rest: 0,
            };
        };
        let (complete, tail) = (n / index.block, n % index.block);
        let blocks = complete.min(index.topk / index.block);
        Self {
            keys: blocks * index.block + if index.tail { tail } else { 0 },
            blocks,
            block: index.block,
            rest: n - tail,
        }
    }

    fn bytes(&self) -> Result<[u8; 16]> {
        let values = [self.keys, self.blocks, self.block, self.rest].map(constant);
        let mut bytes = [0; 16];
        for (bytes, value) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(values) {
            *bytes = value?.to_ne_bytes();
        }
        Ok(bytes)
    }
}

/// What launches leave to the ones after them. All but the lanes is of one row at a time.
struct Scratch {
    /// Scaled queries, `[heads, latent]`.
    scaled: View,
    /// Scores and weights of keys, `[heads, keys]`.
    scores: View,
    weights: View,
    /// The keys that a row reads, `[keys, latent]`.
    gathered: View,
    /// Partial sums of products, in `f32`.
    sums: View,
    /// Scores of blocks, `[index heads, blocks]` in *Replay*.
    heads: View,
    /// For rows that are ranked at the same time, one each.
    lanes: Vec<Lane>,
    /// Where a test keeps what the layer computes.
    #[cfg(feature = "testing")]
    capture: Option<RefCell<capture::Capturing>>,
}

/// The ranking of a row's blocks.
struct Lane {
    /// Their scores.
    scores: View,
    /// Lists of blocks.
    ids: [View; 2],
}

/// What a row's blocks are ranked by.
struct Ranked {
    /// How many there are, and how many of them are kept.
    blocks: usize,
    keep: usize,
    /// The row's index query and head weights, and the blocks' pooled keys.
    query: View,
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
    /// Index queries, `[rows, heads, dim]`, and head weights, `[rows, heads]`, of the type of scores.
    index: Option<(Buffer, Buffer)>,
    /// What attention gives, `[rows, heads, latent]`.
    attended: Buffer,
}

impl Layer<'_> {
    fn values(&self, rows: usize, width: usize) -> Result<Buffer> {
        self.backend
            .alloc(&TensorDesc::new(self.params.dtype, [rows, width]))
    }

    fn scratch(&self, values: usize) -> Result<View> {
        Ok(view(&self.values(values, 1)?))
    }

    fn kernel(&self, template: &'static str) -> Kernel {
        Kernel::new(Family::Attn, template, &[self.scalar.to_string()])
    }

    /// The type of blocks' scores and of head weights.
    const fn scores(&self) -> (DType, Scalar) {
        match self.profile {
            Profile::Native => (DType::F32, Scalar::F32),
            Profile::Replay => (self.params.dtype, self.scalar),
        }
    }

    /// Records a copy of `[rows, width]` values to the start of `to`.
    ///
    /// # Safety
    ///
    /// Both views must hold them.
    unsafe fn copy(&self, batch: &mut Batch, values: usize, from: View, to: View) -> Result<()> {
        if values == 0 {
            return Ok(());
        }
        let kinds = [self.scalar; 2];
        // SAFETY: as for this function.
        unsafe { base::convert(self.backend, batch, kinds, values, [from, to]) }
    }

    /// Cached rows next to each other, and then `rows` rows of `next`.
    ///
    /// # Safety
    ///
    /// The cached rows must have been checked, and `next` hold the rows.
    unsafe fn together(
        &self,
        batch: &mut Batch,
        cached: &[CacheRows<'_, Backend>],
        next: View,
        rows: usize,
        width: usize,
    ) -> Result<View> {
        let dtype = self.params.dtype;
        let parts: Vec<_> = cached
            .iter()
            .map(|part| (view(part.buffer).skip(dtype, part.start * width), part.rows))
            .chain([(next, rows)])
            .collect();
        // SAFETY: as for this function.
        unsafe { base::together(self.backend, batch, dtype, width, &parts) }
    }

    /// Records `[a, b, width]` values as `[b, a, width]`.
    ///
    /// # Safety
    ///
    /// Both views must hold them.
    unsafe fn swap(
        &self,
        batch: &mut Batch,
        [a, b, width]: [usize; 3],
        from: View,
        to: View,
    ) -> Result<()> {
        let launch = Launch {
            kernel: self.kernel("swap_rows"),
            grid: Grid::Threads([width, b, a]),
            group: [width.min(32), 1, 1],
        };
        let buffers = [(from, Use::Read), (to, Use::Write)];
        let arguments = Arguments::in_order(buffers, [constant(width)?]);
        // SAFETY: as for this function.
        unsafe { base::launch(self.backend, batch, &launch, arguments) }
    }

    /// Records `values` values of `x` times a scale, both rounded to type `to`.
    ///
    /// # Safety
    ///
    /// Both views must hold them.
    unsafe fn scaled(
        &self,
        batch: &mut Batch,
        values: usize,
        (scale, to): (f32, Scalar),
        x: View,
        out: View,
    ) -> Result<()> {
        let kinds = [self.scalar, to].map(|kind| kind.to_string());
        let launch = Launch {
            kernel: Kernel::new(Family::Attn, "scaled", &kinds),
            grid: Grid::Threads([values, 1, 1]),
            group: [values.min(32), 1, 1],
        };
        let arguments = Arguments::default()
            .buffer(0, x, Use::Read)
            .buffer(1, out, Use::Write)
            .constant(2, scale.to_ne_bytes());
        // SAFETY: as for this function.
        unsafe { base::launch(self.backend, batch, &launch, arguments) }
    }

    /// Records each head's product with a matrix of its own, for `rows` rows of heads, `[rows, heads, …]` both in `x` and in `out`.
    ///
    /// # Safety
    ///
    /// Both buffers must hold them, and the matrices must not be records'.
    unsafe fn maps(
        &self,
        batch: &mut Batch,
        arithmetic: WeightArithmetic,
        transposed: bool,
        matrices: &[Matrix],
        rows: usize,
        [x, out]: [&Buffer; 2],
    ) -> Result<()> {
        let (backend, dtype, heads) = (self.backend, self.params.dtype, matrices.len());
        let [from, to] = matrices.first().map_or([0; 2], Matrix::shape);
        let [inputs, outputs] = if transposed { [from, to] } else { [to, from] };
        let size = |rows| Size {
            rows,
            inputs,
            outputs,
            together: outputs,
        };
        let all = size(rows * heads);
        // SAFETY: as for this function.
        let done = unsafe {
            let views = [view(x), view(out)];
            base::turns(
                backend, batch, dtype, arithmetic, transposed, matrices, views, all,
            )
        }?;
        if done {
            return Ok(());
        }
        // A head's rows follow each other.
        let (by_head, mapped) = if rows == 1 {
            (view(x), view(out))
        } else {
            let by_head = self.scratch(all.rows * inputs)?;
            // SAFETY: both hold `rows` rows of heads.
            unsafe { self.swap(batch, [rows, heads, inputs], view(x), by_head.clone()) }?;
            (by_head, self.scratch(all.rows * outputs)?)
        };
        for (head, matrix) in matrices.iter().enumerate() {
            let part = |of: &View, width: usize| {
                let values = rows * width;
                of.clone().part(dtype, head * values, values)
            };
            let (x, out) = (part(&by_head, inputs), part(&mapped, outputs));
            let size = size(rows);
            // SAFETY: the views hold the head's rows, and the matrix isn't a record's.
            unsafe {
                base::product(
                    backend, batch, dtype, arithmetic, transposed, matrix, x, out, size,
                )
            }?;
        }
        if rows > 1 {
            // SAFETY: both hold `rows` rows of heads.
            unsafe { self.swap(batch, [heads, rows, outputs], mapped, view(out)) }?;
        }
        Ok(())
    }

    /// Records the layer norm of `rows` rows of `width` values.
    ///
    /// # Safety
    ///
    /// `x` and `out` must hold the rows, and `weight` and `bias` a value per channel.
    unsafe fn layer_norm(
        &self,
        batch: &mut Batch,
        [rows, width]: [usize; 2],
        [x, weight, bias, out]: [&Buffer; 4],
    ) -> Result<()> {
        let threads = width.div_ceil(8).next_multiple_of(32).min(CHUNK);
        let launch = Launch {
            kernel: self.kernel("layer_norm"),
            grid: Grid::Groups([rows, 1, 1]),
            group: [threads, 1, 1],
        };
        let arguments = Arguments::default()
            .buffer(0, view(x), Use::Read)
            .buffer(1, view(weight), Use::Read)
            .buffer(2, view(bias), Use::Read)
            .buffer(3, view(out), Use::Write)
            .constant(4, constant(width)?.to_ne_bytes())
            .constant(5, 1e-6_f32.to_ne_bytes());
        // SAFETY: as for this function.
        unsafe { base::launch(self.backend, batch, &launch, arguments) }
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
        [keys, gates]: [View; 2],
    ) -> Result<View> {
        let dim = index.dim;
        let completed = index.completed(start, rows);
        let Some(out) = state.next_pooled.as_deref().filter(|_| completed > 0) else {
            // SAFETY: as for this function.
            return unsafe { self.together(batch, &state.pooled, self.scratch(0)?, 0, dim) };
        };
        let begun = start % index.block;
        // SAFETY: as for this function; the last rows of checked segments.
        let (keys, gates) = unsafe {
            (
                self.together(batch, &last(&state.keys, begun), keys, rows, dim)?,
                self.together(batch, &last(&state.gates, begun), gates, rows, dim)?,
            )
        };
        let views = [keys, gates, view(offsets), view(out)];
        // SAFETY: as for this function: `completed` blocks of rows are there, and room for as many pooled keys.
        unsafe {
            self.pool_blocks(batch, index, completed, views)?;
            self.together(batch, &state.pooled, view(out), completed, dim)
        }
    }

    /// Records the choice of each row's best blocks, and returns their ids, best first. There must be a lane for each row.
    ///
    /// # Safety
    ///
    /// The views of `rows` must hold what they are called.
    unsafe fn choose(
        &self,
        batch: &mut Batch,
        scratch: &Scratch,
        index: &PooledIndex,
        rows: &[Ranked],
    ) -> Result<Vec<View>> {
        let heads = &scratch.heads;
        for (row, lane) in rows.iter().zip(&scratch.lanes) {
            let blocks = row.blocks;
            let views = [&row.query, &row.pooled, &row.weights, &lane.scores];
            let [query, pooled, weights, scores] = views.map(View::clone);
            // SAFETY: as for this function, and the scratch holds a score per head and block, and the lane one per block.
            unsafe {
                match self.profile {
                    Profile::Native => {
                        let views = [query, pooled, weights, scores];
                        self.native_scores(batch, index, blocks, views)?;
                    }
                    Profile::Replay => {
                        let product = self.head_scores(index, blocks);
                        let views = [query, pooled, heads.clone()];
                        product.record(self.backend, batch, views, &scratch.sums)?;
                        let views = [heads.clone(), weights, scores];
                        self.block_scores(batch, [index.heads, blocks], views)?;
                    }
                }
            }
        }
        let rows = rows.iter().map(|row| [row.blocks, row.keep]);
        let rows: Vec<_> = rows.zip(&scratch.lanes).collect();
        // SAFETY: as above.
        let ids = unsafe { best(self.backend, batch, self.scores().1, &rows) }?;
        #[cfg(feature = "testing")]
        if let Some(capture) = &scratch.capture {
            // SAFETY: as above.
            unsafe { capture.borrow_mut().ranked(self, batch, &rows, &ids) }?;
        }
        Ok(ids)
    }

    /// Records the scores of blocks in `f32`.
    ///
    /// # Safety
    ///
    /// The views must hold a row's index query, the blocks' pooled keys, a weight per head, and a score per block.
    unsafe fn native_scores(
        &self,
        batch: &mut Batch,
        index: &PooledIndex,
        blocks: usize,
        [query, pooled, weights, out]: [View; 4],
    ) -> Result<()> {
        let launch = Launch {
            kernel: self.kernel("native_scores"),
            grid: Grid::Groups([blocks, 1, 1]),
            group: [32, 1, 1],
        };
        let buffers = [
            (query, Use::Read),
            (pooled, Use::Read),
            (weights, Use::Read),
            (out, Use::Write),
        ];
        let [_, scale] = index.scales();
        let sizes = [constant(index.heads)?, constant(index.dim)?];
        let arguments = Arguments::in_order(buffers, sizes).constant(6, scale.to_ne_bytes());
        // SAFETY: as for this function.
        unsafe { base::launch(self.backend, batch, &launch, arguments) }
    }

    /// Records the scores of blocks, from those of `heads` heads.
    ///
    /// # Safety
    ///
    /// The views must hold a score per head and block, a weight per head, and a score per block.
    unsafe fn block_scores(
        &self,
        batch: &mut Batch,
        [heads, blocks]: [usize; 2],
        [scores, weights, out]: [View; 3],
    ) -> Result<()> {
        let launch = Launch {
            kernel: self.kernel("block_scores"),
            grid: Grid::Groups([blocks, 1, 1]),
            group: [32, 1, 1],
        };
        let buffers = [(scores, Use::Read), (weights, Use::Read), (out, Use::Write)];
        let arguments = Arguments::in_order(buffers, [constant(heads)?, constant(blocks)?]);
        // SAFETY: as for this function.
        unsafe { base::launch(self.backend, batch, &launch, arguments) }
    }

    /// Records attention in `f32`.
    ///
    /// # Safety
    ///
    /// `queries` and `out` must hold a latent per head, `keys` every key that `choice` and `ids` name.
    unsafe fn once(
        &self,
        batch: &mut Batch,
        choice: &Choice,
        [queries, keys, ids, out]: [View; 4],
    ) -> Result<()> {
        let (heads, latent) = (self.params.heads, self.params.latent);
        let launch = Launch {
            kernel: Kernel::new(
                Family::Attn,
                "attend_once",
                &[self.scalar.to_string(), latent.to_string()],
            ),
            grid: Grid::Groups([heads, 1, 1]),
            group: [CHUNK, 1, 1],
        };
        let arguments = Arguments::default()
            .buffer(0, queries, Use::Read)
            .buffer(1, keys, Use::Read)
            .buffer(2, ids, Use::Read)
            .buffer(3, out, Use::Write)
            .constant(4, choice.bytes()?)
            .constant(5, self.params.scale().to_ne_bytes());
        // SAFETY: as for this function.
        unsafe { base::launch(self.backend, batch, &launch, arguments) }
    }

    /// Records attention with rounded scores and weights.
    ///
    /// # Safety
    ///
    /// As for [`once`](Self::once).
    unsafe fn staged(
        &self,
        batch: &mut Batch,
        scratch: &Scratch,
        choice: &Choice,
        [queries, keys, ids, out]: [View; 4],
    ) -> Result<()> {
        let (heads, latent, read) = (self.params.heads, self.params.latent, choice.keys);
        let keys = if choice.blocks == 0 {
            keys
        } else {
            let gathered = scratch.gathered.clone();
            let launch = Launch {
                kernel: self.kernel("gather_keys"),
                grid: Grid::Threads([latent, read, 1]),
                group: [latent.min(32), 1, 1],
            };
            let arguments = Arguments::default()
                .buffer(0, keys, Use::Read)
                .buffer(1, ids, Use::Read)
                .buffer(2, gathered.clone(), Use::Write)
                .constant(3, choice.bytes()?)
                .constant(4, constant(latent)?.to_ne_bytes());
            // SAFETY: as for this function, and `gathered` holds the keys.
            unsafe { base::launch(self.backend, batch, &launch, arguments) }?;
            gathered
        };
        let [scaled, scores, weights] =
            [&scratch.scaled, &scratch.scores, &scratch.weights].map(View::clone);
        let [product, sum] = self.staged_products(read);
        let sums = &scratch.sums;
        let softmax = self.softmax(heads, read);
        let arguments = Arguments::in_order(
            [(scores.clone(), Use::Read), (weights.clone(), Use::Write)],
            [constant(read)?],
        );
        let scale = (self.params.scale(), self.scalar);
        // SAFETY: as for this function: the scratch holds a latent per head, or a value per head and key.
        unsafe {
            self.scaled(batch, heads * latent, scale, queries, scaled.clone())?;
            let views = [scaled, keys.clone(), scores];
            product.record(self.backend, batch, views, sums)?;
            base::launch(self.backend, batch, &softmax, arguments)?;
            sum.record(self.backend, batch, [weights, keys, out], sums)
        }
    }

    /// The product of a row's index query with `blocks` pooled keys.
    const fn head_scores(&self, index: &PooledIndex, blocks: usize) -> Gemm {
        Gemm {
            scalar: self.scalar,
            rows: index.heads,
            inputs: index.dim,
            outputs: blocks,
            by_outputs: true,
        }
    }

    /// The products of a row's queries, and then of its weights, with `keys` keys.
    const fn staged_products(&self, keys: usize) -> [Gemm; 2] {
        let product = Gemm {
            scalar: self.scalar,
            rows: self.params.heads,
            inputs: self.params.latent,
            outputs: keys,
            by_outputs: true,
        };
        let sum = Gemm {
            inputs: keys,
            outputs: self.params.latent,
            by_outputs: false,
            ..product
        };
        [product, sum]
    }

    /// Scratch for every row of a call, one after another but for their rankings.
    fn reserve(&self, sequences: &[LatentState<'_, Backend>]) -> Result<Scratch> {
        let p = self.params;
        // The most keys and gathered keys of a staged row, the most blocks of a sparse one, and the most partial sums.
        let (mut keys, mut gathered, mut blocks, mut sums) = (0, 0, 0, 0);
        let mut ranked = 0;
        for state in sequences {
            let start: usize = state.latents.iter().map(|part| part.rows).sum();
            let mut n = start;
            for chunk in &state.chunks {
                for _ in 0..chunk.rows {
                    n += 1;
                    let choice = Choice::new(p.index.as_ref(), n);
                    if let (Some(index), true) = (&p.index, choice.blocks > 0) {
                        let complete = n / index.block;
                        blocks = blocks.max(complete);
                        ranked += 1;
                        if self.profile == Profile::Replay {
                            sums = sums.max(self.head_scores(index, complete).partial_values());
                        }
                    }
                    if chunk.rounding == Rounding::Staged {
                        keys = keys.max(choice.keys);
                        if choice.blocks > 0 {
                            gathered = gathered.max(choice.keys);
                        }
                        let products = self.staged_products(choice.keys);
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
        let (scores, _) = self.scores();
        let wide = |dtype, shape: [usize; 2]| {
            let buffer = self.backend.alloc(&TensorDesc::new(dtype, shape))?;
            Ok::<_, Error>(view(&buffer))
        };
        let ids = || wide(DType::U32, [blocks, 1]);
        let lanes = match self.profile {
            Profile::Native => ranked.clamp(1, LANES),
            // Its rows share other scratch.
            Profile::Replay => 1,
        };
        let staged = if keys > 0 { p.heads } else { 0 };
        Ok(Scratch {
            scaled: wide(p.dtype, [staged, p.latent])?,
            scores: wide(p.dtype, [staged, keys])?,
            weights: wide(p.dtype, [staged, keys])?,
            gathered: wide(p.dtype, [gathered, p.latent])?,
            sums: wide(DType::F32, [sums, 1])?,
            heads: wide(p.dtype, [heads, blocks])?,
            lanes: (0..lanes)
                .map(|_| {
                    Ok(Lane {
                        scores: wide(scores, [blocks, 1])?,
                        ids: [ids()?, ids()?],
                    })
                })
                .collect::<Result<_>>()?,
            #[cfg(feature = "testing")]
            capture: None,
        })
    }

    /// MLX's softmax of `rows` rows of `width` values.
    fn softmax(&self, rows: usize, width: usize) -> Launch {
        let (template, group) = if width <= ONE_PASS {
            let threads = width.div_ceil(4).next_multiple_of(32);
            ("softmax_single_row", threads)
        } else {
            ("softmax_looped", CHUNK)
        };
        let kinds = [self.scalar, Scalar::F32].map(|scalar| scalar.to_string());
        Launch {
            kernel: Kernel::new(Family::Softmax, template, &kinds),
            grid: Grid::Groups([rows, 1, 1]),
            group: [group, 1, 1],
        }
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
        let roundings = state
            .chunks
            .iter()
            .flat_map(|chunk| std::iter::repeat_n(chunk.rounding, chunk.rows));
        let none = View::from(Arc::new(Allocation::new(self.backend, 4)?));
        let all: Vec<_> = roundings.enumerate().collect();
        for group in all.chunks(scratch.lanes.len()) {
            let chosen = |row: usize| Choice::new(p.index.as_ref(), sequence.start + row + 1);
            let mut ids = Vec::new().into_iter();
            if let (Some(index), Some((query, weights)), Some(pooled)) =
                (&p.index, &rows.index, &sequence.pooled)
            {
                let sparse = group.iter().map(|&(row, _)| (row, chosen(row)));
                let ranked = sparse.filter(|(_, choice)| choice.blocks > 0);
                let ranked = ranked.map(|(row, choice)| {
                    let part = |buffer, dtype, values| {
                        view(buffer).part(dtype, (first + row) * values, values)
                    };
                    Ranked {
                        blocks: (sequence.start + row + 1) / index.block,
                        keep: choice.blocks,
                        query: part(query, dtype, index.heads * index.dim),
                        weights: part(weights, self.scores().0, index.heads),
                        pooled: pooled.clone(),
                    }
                });
                let ranked: Vec<_> = ranked.collect();
                // SAFETY: as for this function; there are no more rows than lanes.
                ids = unsafe { self.choose(batch, scratch, index, &ranked) }?.into_iter();
            }
            for &(row, rounding) in group {
                let choice = chosen(row);
                let ids = if choice.blocks > 0 { ids.next() } else { None };
                let part = |buffer| view(buffer).part(dtype, (first + row) * width, width);
                let views = [
                    part(&rows.queries),
                    sequence.latents.clone(),
                    ids.unwrap_or_else(|| none.clone()),
                    part(&rows.attended),
                ];
                // SAFETY: as for this function; every key chosen is one of the row's.
                unsafe {
                    match rounding {
                        Rounding::Once => self.once(batch, &choice, views),
                        Rounding::Staged => self.staged(batch, scratch, &choice, views),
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
    ) -> Result<Scratch> {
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
            // SAFETY: the buffers hold `total` rows of `heads` heads, and the matrices aren't records'.
            unsafe {
                let buffers = [&query, &rows.queries];
                layer.maps(batch, a.keys, true, &w.keys, total, buffers)?;
            }

            let mut index_rows = None;
            if let (Some(index), Some(i)) = (&p.index, &w.index) {
                let (queries, projected) = (
                    layer.values(total, index.heads * index.dim)?,
                    layer.values(total, index.heads)?,
                );
                let (wide, scalar) = layer.scores();
                let head_weights = self.alloc(&TensorDesc::new(wide, [total, index.heads]))?;
                let scale = match a.profile {
                    Profile::Native => index.scales()[0],
                    Profile::Replay => index.scale(),
                };
                let [raw, keys, gates] = [(); 3].map(|()| layer.values(total, index.dim));
                let (raw, keys, gates) = (raw?, keys?, gates?);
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
                base::exchanged(self, batch, dtype, a.gate, &i.gate, x, &gates)?;
                let count = total * index.heads;
                let views = [view(&projected), view(&head_weights)];
                // SAFETY: the buffers hold a weight per head and row, and an index key per row.
                unsafe {
                    let [from, to] = views;
                    layer.scaled(batch, count, (scale, scalar), from, to)?;
                    let buffers = [&raw, &i.key_norm, &i.key_bias, &keys];
                    layer.layer_norm(batch, [total, index.dim], buffers)?;
                }
                rows.index = Some((queries, head_weights));
                index_rows = Some((index, i, keys, gates, projected));
            }

            let mut first = 0;
            for state in &*sequences {
                let count: usize = state.chunks.iter().map(|chunk| chunk.rows).sum();
                if count == 0 {
                    continue;
                }
                let start = state.latents.iter().map(|part| part.rows).sum();
                let part = |buffer: &Buffer, width| view(buffer).skip(dtype, first * width);
                let next = view(state.next_latents);
                // SAFETY: the call is checked, and the buffers hold the sequence's rows from `first` on.
                unsafe {
                    let from = part(&latents, p.latent);
                    layer.copy(batch, count * p.latent, from, next.clone())?;
                    let kept = layer.together(batch, &state.latents, next, count, p.latent)?;
                    let pooled = match (&index_rows, &state.index) {
                        (Some((index, i, keys, gates, _)), Some(held)) => {
                            let (key, gate) = (part(keys, index.dim), part(gates, index.dim));
                            let values = count * index.dim;
                            layer.copy(batch, values, key.clone(), view(held.next_keys))?;
                            layer.copy(batch, values, gate.clone(), view(held.next_gates))?;
                            let step = [start, count];
                            let next = [key, gate];
                            Some(layer.pool(batch, index, &i.offsets, held, step, next)?)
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
                let projected = index_rows.as_ref().map(|(.., projected)| projected);
                capture.borrow_mut().keep(p, sequences, &rows, projected);
            }
            // SAFETY: as above.
            unsafe {
                let buffers = [&rows.attended, &values];
                layer.maps(batch, a.values, false, &w.values, total, buffers)?;
            }
            product(batch, &w.o, [hidden, outputs], a.o, &values, out)
        })?;
        Ok(scratch)
    }
}

/// Rows are computed one at a time, over exactly the keys that each reads.
impl ExactLatentAttention<Dense> for Backend {}

/// Records the ids of the best of each row's blocks, best first, and returns them. A row has how many blocks there are, and how many
/// of them are kept; its scores are of `scalar`.
///
/// # Safety
///
/// A row's lane must hold a score per block, and each of its lists an id.
unsafe fn best(
    backend: &Backend,
    batch: &mut Batch,
    scalar: Scalar,
    rows: &[([usize; 2], &Lane)],
) -> Result<Vec<View>> {
    let launch = |template, blocks: usize, group: usize| Launch {
        kernel: Kernel::new(Family::Attn, template, &[scalar.to_string()]),
        grid: Grid::Threads([blocks, 1, 1]),
        group: [blocks.min(group), 1, 1],
    };
    // Rows take each pass together, so that none waits for another.
    for &([blocks, keep], Lane { scores, ids }) in rows {
        let sizes = [blocks, keep, CHUNK].map(constant);
        let [blocks_, keep_, chunk_] = sizes;
        let buffers = [(scores.clone(), Use::Read), (ids[0].clone(), Use::Write)];
        let arguments = Arguments::in_order(buffers, [blocks_?, keep_?, chunk_?]);
        // A threadgroup per chunk.
        let rank = launch("rank_blocks", blocks, CHUNK);
        // SAFETY: both hold a value per block.
        unsafe { base::launch(backend, batch, &rank, arguments) }?;
    }
    let mut lists: Vec<_> = rows.iter().map(|(_, lane)| lane.ids.clone()).collect();
    let most = rows.iter().map(|([blocks, _], _)| *blocks).max();
    let mut span = CHUNK;
    while span < most.unwrap_or(0) {
        let merging = rows.iter().zip(&mut lists);
        for (&([blocks, keep], lane), lists) in merging.filter(|(row, _)| span < row.0[0]) {
            let [blocks_, keep_, span_] = [blocks, keep, span].map(constant);
            let buffers = [
                (lane.scores.clone(), Use::Read),
                (lists[0].clone(), Use::Read),
                (lists[1].clone(), Use::Write),
            ];
            let arguments = Arguments::in_order(buffers, [blocks_?, keep_?, span_?]);
            let merge = launch("merge_blocks", blocks, 32);
            // SAFETY: as above; a thread reads ids only from lists that the launch before it filled.
            unsafe { base::launch(backend, batch, &merge, arguments) }?;
            lists.swap(0, 1);
        }
        span *= 2;
    }
    Ok(lists.into_iter().map(|[list, _]| list).collect())
}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use half::bf16;
    use rheon_core::{Backend as _, Completion as _, DenseMatrix, Queue as _, TensorView};
    use rheon_layers::attn::{Chunk, IndexWeights};
    use rheon_weights_safetensors::Safetensors;

    use crate::{buffer, gpu};

    use super::{
        Arguments, Backend, Batch, Buffer, CHUNK, CacheRows, Choice, DType, Dense, Error,
        IndexState, Lane, LatentArithmetic, LatentAttention, LatentParams, LatentState,
        LatentWeights, Launch, Layer, Linear, Matrix, PooledIndex, Profile, Ranked, Result,
        Rounding, Scalar, TensorDesc, Use, View, base, best, constant, view,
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

    #[track_caller]
    fn same(name: &str, got: &[u8], want: &TensorView<'_>) {
        let size = want.desc().dtype.size_bytes();
        let pairs = got.chunks(size).zip(want.bytes().chunks(size));
        let wrong = pairs.filter(|(got, want)| got != want).count();
        assert_eq!((got.len(), wrong), (want.bytes().len(), 0), "{name}");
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
                let launch: Launch = layer.softmax(rows, width);
                let buffers = [(view(&x), Use::Read), (view(out), Use::Write)];
                let arguments = Arguments::in_order(buffers, [constant(width)?]);
                // SAFETY: both hold the rows.
                unsafe { base::launch(layer.backend, batch, &launch, arguments) }
            });
            gpu::like_mlx(&name, &got, want.bytes(), params.dtype);
        }
    }

    #[test]
    fn layer_norms_equal_mlxs() {
        let file = open();
        for (name, numbers) in cases(&file, "norm.") {
            let get = |part: &str| file.get(&format!("{name}.{part}")).unwrap();
            let params = params(get("out").desc().dtype, 1, 1, 1);
            let got = run(&params, 2 * numbers[0], |layer, batch, out| {
                let [x, weight, bias] =
                    ["x", "weight", "bias"].map(|part| layer.backend.upload(&get(part)).unwrap());
                // SAFETY: the buffers hold two rows, and what a row needs.
                unsafe { layer.layer_norm(batch, [2, numbers[0]], [&x, &weight, &bias, out]) }
            });
            same(&name, &got, &get("out"));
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

    #[test]
    fn heads_are_added_as_mlx_adds_them() {
        let file = open();
        for (name, numbers) in cases(&file, "heads.") {
            let get = |part: &str| file.get(&format!("{name}.{part}")).unwrap();
            let want = get("sum");
            let dtype = want.desc().dtype;
            let got = run(&params(dtype, 1, 1, 1), 60, |layer, batch, out| {
                let [scores, weights] = ["scores", "weights"]
                    .map(|part| view(&layer.backend.upload(&get(part)).unwrap()));
                // SAFETY: the buffers hold 60 blocks.
                unsafe { layer.block_scores(batch, [numbers[0], 60], [scores, weights, view(out)]) }
            });
            let values = |bytes: &[u8]| {
                let desc = TensorDesc::new(dtype, [60]);
                TensorView::new(desc, bytes).unwrap().to_f32s().unwrap()
            };
            let (got, want) = (values(&got), values(want.bytes()));
            assert!(got[7].is_nan() && want[7].is_nan(), "{name}");
            for (at, (got, want)) in got.iter().zip(&want).enumerate() {
                let equal = got.to_bits() == want.to_bits() || at == 7;
                assert!(equal, "{name}, {at}: {got} instead of {want}");
            }
        }
    }

    #[test]
    fn blocks_are_in_mlxs_order() {
        let file = open();
        for (name, numbers) in cases(&file, "order.") {
            let [blocks, keep] = numbers[..] else {
                panic!()
            };
            let get = |part: &str| file.get(&format!("{name}.{part}")).unwrap();
            let params = params(DType::U32, 1, 1, 1);
            let backend = Backend::new().unwrap();
            let typed = LatentParams {
                dtype: DType::BF16,
                ..params
            };
            let layer = Layer {
                backend: &backend,
                params: &typed,
                profile: Profile::Replay,
                scalar: Scalar::Bf16,
            };
            let scores = view(&backend.upload(&get("scores")).unwrap());
            let queue = backend.new_queue().unwrap();
            let mut batch = queue.batch();
            let lane = Lane {
                scores,
                ids: [(); 2].map(|()| view(&buffer(&backend, DType::U32, [blocks]))),
            };
            let rows = [([blocks, keep], &lane)];
            // SAFETY: the buffers hold a score and an id per block.
            let ids = unsafe { best(&backend, &mut batch, layer.scores().1, &rows) }.unwrap();
            let [ids] = &ids[..] else { panic!() };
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
            let got = ids.allocation().read();
            let want = get("ids");
            assert_eq!(got[..keep * 4], *want.bytes(), "{name}");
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
                let none = View::from(buffer(layer.backend, DType::U32, [1]).0);
                let views = [view(&q), view(&held), none, view(out)];
                // SAFETY: the buffers hold the heads and every key.
                unsafe { layer.once(batch, &Choice::new(None, keys), views) }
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
            (choice.keys, choice.blocks, choice.rest)
        };
        assert_eq!(choice(None, 9), (9, 0, 0));
        assert_eq!(choice(Some(&index), 8), (8, 0, 0));
        assert_eq!(choice(Some(&index), 9), (9, 2, 8));
        assert_eq!(choice(Some(&index), 11), (11, 2, 8));
        assert_eq!(choice(Some(&index), 12), (8, 2, 12));
        assert_eq!(choice(Some(&index), 21), (9, 2, 20));
        let index = PooledIndex {
            tail: false,
            ..index
        };
        assert_eq!(choice(Some(&index), 21), (8, 2, 20));
        assert!(CHUNK.is_multiple_of(32));
    }

    fn matrix(backend: &Backend, shape: [usize; 2]) -> Matrix {
        let desc = TensorDesc::new(DType::F32, shape);
        let bytes = vec![0; desc.byte_len()];
        let matrix = DenseMatrix::new(TensorView::new(desc, &bytes).unwrap()).unwrap();
        Linear::<Dense>::matrix(backend, &matrix.into()).unwrap()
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
        let params = LatentParams {
            hidden: 4,
            value: 3,
            index: Some(index),
            ..params(DType::F32, 2, 5, 6)
        };
        let values = |len| buffer(&backend, DType::F32, [len]);
        let weights = LatentWeights {
            q_a: matrix(&backend, [7, 4]),
            q_norm: values(7),
            q_b: matrix(&backend, [10, 7]),
            kv_a: matrix(&backend, [6, 4]),
            kv_norm: values(6),
            keys: vec![matrix(&backend, [5, 6]), matrix(&backend, [5, 6])],
            values: vec![matrix(&backend, [3, 6]), matrix(&backend, [3, 6])],
            o: matrix(&backend, o),
            index: Some(IndexWeights {
                query: matrix(&backend, [6, 7]),
                key: matrix(&backend, [3, 4]),
                key_norm: values(3),
                key_bias: values(3),
                weight: matrix(&backend, [2, 4]),
                gate: matrix(&backend, [3, 4]),
                offsets: values(6),
            }),
        };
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

    /// Every cache before the step is read, everything after it is written, and nothing before it is.
    #[test]
    fn launches_say_what_they_read_and_write() {
        let (done, batch, [held, next], out) = call([4, 6]);
        done.unwrap();
        let launches = batch.launches();
        let uses = |id, mode| {
            let uses = launches
                .iter()
                .filter(|(_, uses)| uses.contains(&(id, mode)));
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
        let last = launches.last().unwrap();
        assert!(last.1.contains(&(out, Use::Write)));
        // What is read was written before, or is a weight, a cache or the input.
        let mut written = Vec::new();
        for (_, uses) in &launches {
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
        let mut picks = Vec::new();
        for row in 0..2 {
            let queue = backend.new_queue().unwrap();
            let mut batch = queue.batch();
            let ranked = Ranked {
                blocks,
                keep,
                query: queries.clone().skip(DType::BF16, row * heads * dim),
                weights: weights.clone().skip(DType::BF16, row * heads),
                pooled: pool.clone(),
            };
            // SAFETY: the buffers hold two rows and the pool.
            let ids = unsafe { layer.choose(&mut batch, &scratch, &index, &[ranked]) };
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
        let weights = buffer(&backend, DType::F32, [2 * heads]);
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
        let [weight_scale, scale] = index.scales();
        // SAFETY: the buffers hold two rows' head weights.
        unsafe {
            let scale = (weight_scale, Scalar::F32);
            layer.scaled(&mut batch, 2 * heads, scale, view(&x), view(&weights))
        }
        .unwrap();
        let mut ranked = Vec::new();
        for (row, out) in scores.iter().enumerate() {
            let row = Ranked {
                blocks,
                keep,
                query: view(&q).skip(DType::BF16, row * heads * dim),
                weights: view(&weights).skip(DType::F32, row * heads),
                pooled: view(&p),
            };
            let views = [&row.query, &row.pooled, &row.weights, out];
            // SAFETY: the buffers hold two rows and the blocks, and a score per block.
            unsafe { layer.native_scores(&mut batch, &index, blocks, views.map(View::clone)) }
                .unwrap();
            ranked.push(row);
        }
        // Both rows at the same time. Then the other way round, with the same scratch, whose lanes hold what the first group left.
        let mut picks = Vec::new();
        for _ in 0..2 {
            // SAFETY: as above.
            let ids = unsafe { layer.choose(&mut batch, &scratch, &index, &ranked) };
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
            ranked.reverse();
        }
        queue.commit(batch).wait_host().unwrap();
        let weights = floats(&weights.to_bytes());
        for (got, x) in weights.iter().zip(&projected) {
            assert_eq!(got.to_bits(), (x.to_f32() * weight_scale).to_bits());
        }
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
            let Ok([lane]) = <[Lane; 1]>::try_from(s.lanes) else {
                panic!()
            };
            let [first, second] = lane.ids;
            let views = [
                s.scaled,
                s.scores,
                s.weights,
                s.gathered,
                s.heads,
                lane.scores,
                first,
                second,
                s.sums,
            ];
            views.map(|view| view.allocation().len())
        };
        // Four keys in two blocks, and one more where a block is unfinished; fifty blocks; eight parts of a split product.
        let parts = 8 * 3 * 5 * 4;
        let staged = [3 * 128 * 4, 60, 60, 5 * 128 * 4, 400, 200, 200, 200, parts];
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
            let ids = view(&values(1));
            let views = [view(&queries), view(&keys), ids, view(&out)];
            // SAFETY: nothing is committed.
            unsafe { layer.staged(&mut batch, &scratch, &choice, views) }.unwrap();
        }
        let sums = scratch.sums.allocation().id();
        let writes = batch.launches().into_iter();
        let writes = writes.filter(|(_, uses)| uses.contains(&(sums, Use::Write)));
        assert_eq!(writes.count(), 2);
        assert_eq!(sizes(90, Rounding::Once)[..4], [0; 4]);
    }
}
