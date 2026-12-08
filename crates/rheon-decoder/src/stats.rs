//! The head's scores' statistics against target tokens, over blocks of a chunk's rows, and their gradients.

use std::num::NonZeroUsize;

use rheon_core::{
    Backend, CacheRows, DType, DeviceBuffer as _, Error, QuantFormat, Result, TensorDesc,
    WeightArithmetic,
};
use rheon_layers_base::{
    AddGradient, Contribution, CopyRows, Embedding, ExactLinear, ExactLinearBack, ExactTerm,
    LinearBack, LinearGrad, NoTerm, Term, TokenStats, TokenStatsBack,
};

use crate::ends::{Ends, Picking, Table, TableParams, TableWeights};

/// How a chunk's rows are scored for their statistics: whole, or in blocks of rows, holding one block's scores at a time. Blocks
/// are taken only by a head whose rows' scores, and their gradients, don't depend on the call's width; [`EndsStats::path`] and
/// [`EndsBack::path`] choose before the step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Blocking {
    /// The chunk at once.
    Whole,
    /// Blocks of this many rows, the last one shorter.
    Rows(NonZeroUsize),
}

impl Blocking {
    /// Each block of `rows` rows: its first row, and its rows.
    pub fn blocks(self, rows: usize) -> impl Iterator<Item = (usize, usize)> {
        let size = self.size(rows);
        (0..rows)
            .step_by(size)
            .map(move |start| (start, size.min(rows - start)))
    }

    /// The rows of a block of `rows`, one at least.
    fn size(self, rows: usize) -> usize {
        match self {
            Self::Whole => rows.max(1),
            Self::Rows(size) => size.get().min(rows.max(1)),
        }
    }

    /// The sizes of `rows` rows' blocks, each once: a block's, and a shorter last one's.
    fn sizes(self, rows: usize) -> Vec<usize> {
        let size = self.size(rows);
        let tail = rows % size;
        let mut sizes = vec![size];
        sizes.extend((tail != 0).then_some(tail));
        sizes
    }
}

/// What a call over a chunk does: its statistics, or their gradient, written or added.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pass {
    /// The statistics.
    Forward,
    /// Their gradient: written, or added to what is there if `added`.
    Backward {
        /// Whether the rows' gradient is added.
        added: bool,
    },
}

/// A call over a chunk: its sizes, and what it allocates and copies, so that its room and its copies are known before it runs.
#[derive(Clone, Copy, Debug)]
struct Layout {
    rows: usize,
    hidden: usize,
    dtype: DType,
    vocab: usize,
    blocking: Blocking,
    pass: Pass,
}

/// The buffers held for blocks of one size, reused by each.
struct SlotDescs {
    /// The block's rows and targets, unless it is the whole chunk.
    copied: Option<[TensorDesc; 2]>,
    scores: TensorDesc,
    /// In a backward: the block's statistics' gradient, unless it is the whole chunk.
    seeds: Option<TensorDesc>,
    /// In a backward: the block's scores' gradient.
    dscores: Option<TensorDesc>,
}

impl Layout {
    const fn backward(&self) -> bool {
        matches!(self.pass, Pass::Backward { .. })
    }

    /// Whether the chunk is one block, which reads its operands and writes its output in place.
    fn single(&self) -> bool {
        self.blocking.size(self.rows) == self.rows
    }

    /// The slot of blocks of `rows` rows, whose scores are `scores`.
    fn slot(&self, scores: TensorDesc, rows: usize) -> SlotDescs {
        let part = rows != self.rows;
        SlotDescs {
            copied: part.then(|| {
                [
                    TensorDesc::new(self.dtype, [rows, self.hidden]),
                    TensorDesc::new(DType::U32, [rows]),
                ]
            }),
            scores,
            seeds: (part && self.backward()).then(|| TensorDesc::new(DType::F32, [rows, 2])),
            dscores: self
                .backward()
                .then(|| TensorDesc::new(DType::F32, [rows, self.vocab])),
        }
    }

    /// What a block of `rows` rows gives: its statistics, or in a backward its rows' gradient.
    fn given(&self, rows: usize) -> TensorDesc {
        if self.backward() {
            TensorDesc::new(DType::F32, [rows, self.hidden])
        } else {
            TensorDesc::new(DType::F32, [rows, 2])
        }
    }

    /// The widths of rows, in bytes, that it copies: none for one block; else each block's rows, targets and, in a backward,
    /// seeds, and the rows of what the blocks give, joined.
    /// Fails if a width is more than a number holds.
    fn copied(&self) -> Result<Vec<usize>> {
        if self.single() {
            return Ok(Vec::new());
        }
        let wide = |size: usize| {
            let width = self.hidden.checked_mul(size);
            width.ok_or_else(|| Error::Shape(format!("rows of {} values", self.hidden)))
        };
        let given = if self.backward() { wide(4)? } else { 8 };
        let mut widths = vec![wide(self.dtype.size_bytes())?, 4, given];
        widths.extend(self.backward().then_some(8));
        Ok(widths)
    }

    /// The bytes it holds at once, beside its operands and output: each size's slot, each block's `scratch`, which its batch keeps
    /// until it runs, and, for several blocks, what they give until joined and, for a contribution added, the whole one it adds.
    /// `scores` gives a block's scores, and `scratch` what its head's terms hold. Fails if that is more than a number holds.
    fn room(
        &self,
        scores: impl Fn(usize) -> TensorDesc,
        scratch: impl Fn(usize) -> Result<usize>,
    ) -> Result<usize> {
        let bytes = |desc: TensorDesc| {
            let len = desc.checked_byte_len();
            len.ok_or_else(|| Error::Shape(format!("room for {:?}", desc.shape)))
        };
        let mut room = 0_usize;
        let mut add = |len: usize| {
            room = room
                .checked_add(len)
                .ok_or_else(|| Error::Shape("room for a head's statistics".into()))?;
            Ok::<_, Error>(())
        };
        for rows in self.blocking.sizes(self.rows) {
            let slot = self.slot(scores(rows), rows);
            let descs = slot.copied.into_iter().flatten().chain([slot.scores]);
            for desc in descs.chain(slot.seeds).chain(slot.dscores) {
                add(bytes(desc)?)?;
            }
        }
        let size = self.blocking.size(self.rows);
        let (full, tail) = (self.rows / size, self.rows % size);
        let kept = scratch(size)?.checked_mul(full);
        add(kept.ok_or_else(|| Error::Shape("room for a head's terms".into()))?)?;
        if tail != 0 {
            add(scratch(tail)?)?;
        }
        if !self.single() {
            let given = bytes(self.given(self.rows))?;
            add(given)?;
            if self.pass == (Pass::Backward { added: true }) {
                add(given)?;
            }
        }
        Ok(room)
    }
}

/// The statistics of a model's scores against target tokens: its head, with terms `T`, and [`TokenStats`], over [blocks](Blocking)
/// of rows. The rows it scores are of its scores' type.
#[diagnostic::on_unimplemented(
    message = "`{Self}` doesn't give its statistics on `{B}` with weights in format `{Q}` and terms `{T}`",
    label = "this doesn't implement `EndsStats<{B}, {Q}, {T}>`"
)]
pub trait EndsStats<B: TokenStats + CopyRows, Q: QuantFormat, T: Term<B> = NoTerm>:
    Ends<B, Q>
{
    /// Whether blocks of rows give the whole chunk's statistics: a row's scores don't depend on the call's width.
    fn blocks() -> bool;

    /// The bytes a call over `shape`'s rows (`[rows, hidden]`) with the head's `terms` holds at once with `blocking` for `pass`,
    /// beside its operands and its output. A backend's own scratch for running the call is its own, which a budget reserves apart.
    fn room(
        params: &Self::Params,
        terms: &Self::Terms<&T::Record>,
        shape: [usize; 2],
        blocking: Blocking,
        pass: Pass,
    ) -> Result<usize> {
        let scratch = |rows| Self::scratch::<T>(params, terms, [rows, shape[1]]);
        layout::<B, Q, Self>(params, shape, blocking, pass)?
            .room(|rows| Self::scores(params, rows), scratch)
    }

    /// The widths of rows, in bytes, that such a call copies with [`CopyRows`].
    fn copied(
        params: &Self::Params,
        shape: [usize; 2],
        blocking: Blocking,
        pass: Pass,
    ) -> Result<Vec<usize>> {
        layout::<B, Q, Self>(params, shape, blocking, pass)?.copied()
    }

    /// The path of statistics alone over `shape`'s rows (`[rows, hidden]`), with the head's `terms`, chosen before the step:
    /// `wanted`, if the head takes blocks, `backend` copies their rows and their room fits `budget`; else the whole chunk, if its
    /// room does. Fails if neither fits.
    fn path(
        backend: &B,
        (params, terms): (&Self::Params, &Self::Terms<&T::Record>),
        shape: [usize; 2],
        wanted: Blocking,
        budget: usize,
    ) -> Result<Blocking> {
        chosen::<B, Q, T, Self>(
            backend,
            (params, terms),
            shape,
            (wanted, Self::blocks()),
            (budget, &[Pass::Forward]),
        )
    }

    /// Encodes, for each of the normed rows `x` and its target (`inputs`: `x`, then the targets, little-endian `u32`s), its scores'
    /// statistics, as [`TokenStats::token_stats`] writes them, into `stats`. Fails for blocks that the head doesn't take or
    /// `backend` doesn't copy.
    fn score_stats(
        backend: &B,
        batch: &mut B::Batch,
        params: &Self::Params,
        ends: (&Self::Weights, &Self::Terms<&T::Record>),
        blocking: Blocking,
        inputs: [&B::Buffer; 2],
        stats: &mut B::Buffer,
    ) -> Result<()> {
        let chunk = Chunk::of::<Q, T, Self>(
            backend,
            params,
            inputs,
            (blocking, Pass::Forward),
            Self::blocks(),
        )?;
        let layout = chunk.layout;
        layout.given(layout.rows).check_bytes(stats.byte_len())?;
        let (dtype, vocab) = (layout.dtype, layout.vocab);
        let mut held = Held::default();
        let mut parts = Vec::new();
        for (start, rows) in blocking.blocks(layout.rows) {
            let slot = held.slot::<Q, Self>(backend, batch, params, &chunk, (start, rows))?;
            let Slot { copied, scores, .. } = slot;
            let (x, targets) = operands(copied.as_ref(), &chunk);
            Self::score::<T>(backend, batch, params, ends, x, scores)?;
            if layout.single() {
                return backend.token_stats(batch, dtype, vocab, [scores, targets], stats);
            }
            let mut part = backend.alloc_unset(&layout.given(rows))?;
            backend.token_stats(batch, dtype, vocab, [scores, targets], &mut part)?;
            parts.push(part);
        }
        joined(backend, batch, &parts, 8, stats)
    }
}

/// The gradients of [`EndsStats`], of a head without terms: a term's share of them comes with its backward.
pub trait EndsBack<B, Q: QuantFormat>: EndsStats<B, Q>
where
    B: TokenStatsBack + CopyRows + AddGradient + LinearGrad,
{
    /// Whether blocks of rows give the whole chunk's gradients too: a row's gradients don't depend on the call's width.
    fn blocks_back() -> bool;

    /// Encodes the gradients of a block of the head's scores, `dscores`, `f32` rows: the input's, of rows `x`, into `dx`, and, if
    /// `head` is given, the head's own, going on in that fold after the rows it holds.
    #[expect(
        clippy::too_many_arguments,
        reason = "the operands of a head's backward"
    )]
    fn score_back(
        backend: &B,
        batch: &mut B::Batch,
        params: &Self::Params,
        weights: &Self::Weights,
        x: &B::Buffer,
        dscores: &B::Buffer,
        dx: Contribution<'_, B>,
        head: Option<&mut B::Fold>,
    ) -> Result<()>;

    /// The path of a training step's statistics and their gradient over `shape`'s rows (`[rows, hidden]`), chosen before the step
    /// and taken by both: as [`EndsStats::path`], where blocks are taken for both directions and the room of each, the gradient
    /// added if `added`, fits `budget`.
    fn path(
        backend: &B,
        params: &Self::Params,
        shape: [usize; 2],
        (wanted, budget): (Blocking, usize),
        added: bool,
    ) -> Result<Blocking> {
        let takes = Self::blocks() && Self::blocks_back();
        let passes = [Pass::Forward, Pass::Backward { added }];
        let none = Self::Terms::default();
        let head = (params, &none);
        chosen::<B, Q, NoTerm, Self>(backend, head, shape, (wanted, takes), (budget, &passes))
    }

    /// Encodes the gradient of the rows `x` (`inputs`, with their targets, as for [`EndsStats::score_stats`]) from their statistics'
    /// gradient `dstats`, `f32`, `[rows, 2]`, block by block, each block's scores made again. If `head` is given, the head's own
    /// gradient goes on in that fold, block after block, in row order, so that its bytes don't depend on the blocks. Fails for
    /// blocks that the head doesn't take for both directions or `backend` doesn't copy.
    #[expect(
        clippy::too_many_arguments,
        reason = "the operands of a head's statistics' backward"
    )]
    fn score_stats_back(
        backend: &B,
        batch: &mut B::Batch,
        params: &Self::Params,
        weights: &Self::Weights,
        blocking: Blocking,
        inputs: [&B::Buffer; 2],
        dstats: &B::Buffer,
        dx: Contribution<'_, B>,
        mut head: Option<&mut B::Fold>,
    ) -> Result<()> {
        let pass = Pass::Backward { added: dx.add };
        let takes = Self::blocks() && Self::blocks_back();
        let chunk = Chunk::of::<Q, NoTerm, Self>(backend, params, inputs, (blocking, pass), takes)?;
        let layout = chunk.layout;
        TensorDesc::new(DType::F32, [layout.rows, 2]).check_bytes(dstats.byte_len())?;
        layout.given(layout.rows).check_bytes(dx.out.byte_len())?;
        let (dtype, vocab) = (layout.dtype, layout.vocab);
        let mut held = Held::default();
        let mut parts = Vec::new();
        for (start, rows) in blocking.blocks(layout.rows) {
            let slot = held.slot::<Q, Self>(backend, batch, params, &chunk, (start, rows))?;
            let Slot {
                copied,
                scores,
                seeds,
                dscores,
                ..
            } = slot;
            let (x, targets) = operands(copied.as_ref(), &chunk);
            let none = Self::Terms::default();
            Self::score::<NoTerm>(backend, batch, params, (weights, &none), x, scores)?;
            if let Some(seeds) = seeds.as_mut() {
                let from = [CacheRows {
                    buffer: dstats,
                    start,
                    rows,
                }];
                backend.copy_rows(batch, 8, &from, seeds)?;
            }
            let seeds = seeds.as_ref().unwrap_or(dstats);
            let dscores = dscores
                .as_mut()
                .ok_or_else(|| Error::Shape("a backward's slot without its gradient".into()))?;
            let written = Contribution::written(&mut *dscores);
            backend.token_stats_back(batch, dtype, vocab, [scores, targets], seeds, written)?;
            let fold = head.as_deref_mut();
            if layout.single() {
                return Self::score_back(backend, batch, params, weights, x, dscores, dx, fold);
            }
            let mut part = backend.alloc_unset(&layout.given(rows))?;
            let into = Contribution::written(&mut part);
            Self::score_back(backend, batch, params, weights, x, dscores, into, fold)?;
            parts.push(part);
        }
        let width = layout.hidden * 4;
        // An added contribution is made whole first.
        if dx.add {
            let mut whole = backend.alloc_unset(&layout.given(layout.rows))?;
            joined(backend, batch, &parts, width, &mut whole)?;
            return backend.add_gradient(batch, &whole, dx.out);
        }
        joined(backend, batch, &parts, width, dx.out)
    }
}

/// The layout of a call of `E` over `[rows, hidden]` rows with `blocking`, for `pass`.
fn layout<B: Backend, Q: QuantFormat, E: Ends<B, Q> + ?Sized>(
    params: &E::Params,
    [rows, hidden]: [usize; 2],
    blocking: Blocking,
    pass: Pass,
) -> Result<Layout> {
    let scores = E::scores(params, 1);
    let [1, vocab] = scores.shape[..] else {
        return Err(Error::Shape(format!("scores of {:?}", scores.shape)));
    };
    Ok(Layout {
        rows,
        hidden,
        dtype: scores.dtype,
        vocab,
        blocking,
        pass,
    })
}

/// Whether `backend` copies the rows that `layout` copies.
fn copies<B: CopyRows>(backend: &B, widths: &[usize]) -> bool {
    widths.iter().all(|&width| backend.copies(width))
}

/// The path of `E` over `shape`'s rows for each of `passes`: `wanted`, if `takes` (the head takes blocks for them), `backend`
/// copies their rows and each's room fits `budget`; else the whole chunk, if each's room does. Rooms and copies are `E`'s own.
fn chosen<B, Q, T, E>(
    backend: &B,
    (params, terms): (&E::Params, &E::Terms<&T::Record>),
    shape: [usize; 2],
    (wanted, takes): (Blocking, bool),
    (budget, passes): (usize, &[Pass]),
) -> Result<Blocking>
where
    B: TokenStats + CopyRows,
    Q: QuantFormat,
    T: Term<B>,
    E: EndsStats<B, Q, T> + ?Sized,
{
    let fits = |blocking| {
        for &pass in passes {
            let widths = E::copied(params, shape, blocking, pass)?;
            let room = E::room(params, terms, shape, blocking, pass)?;
            if !copies(backend, &widths) || room > budget {
                return Ok::<_, Error>(false);
            }
        }
        Ok(true)
    };
    if wanted != Blocking::Whole && takes && fits(wanted)? {
        return Ok(wanted);
    }
    if fits(Blocking::Whole)? {
        return Ok(Blocking::Whole);
    }
    Err(Error::Unsupported(
        "a head's statistics whose room doesn't fit the budget",
    ))
}

/// A chunk's rows and targets, and the call over it.
struct Chunk<'a, B: Backend> {
    x: &'a B::Buffer,
    targets: &'a B::Buffer,
    layout: Layout,
}

impl<'a, B: TokenStats + CopyRows> Chunk<'a, B> {
    /// The chunk of `[x, targets]`, scored as `E` scores, a target a row, with `blocking` for `pass`. Fails unless `x` holds rows
    /// of its scores' type, or for blocks unless the head `takes` them and `backend` copies their rows.
    fn of<Q: QuantFormat, T: Term<B>, E: EndsStats<B, Q, T> + ?Sized>(
        backend: &B,
        params: &E::Params,
        [x, targets]: [&'a B::Buffer; 2],
        (blocking, pass): (Blocking, Pass),
        takes: bool,
    ) -> Result<Self> {
        let rows = TensorDesc::count_rows(DType::U32, 1, targets.byte_len())?;
        let mut layout = layout::<B, Q, E>(params, [rows, 1], blocking, pass)?;
        let width = x.byte_len() / rows;
        let size = layout.dtype.size_bytes();
        if width == 0 || width * rows != x.byte_len() || !width.is_multiple_of(size) {
            return Err(Error::Shape(format!(
                "{} bytes of rows for {rows} targets",
                x.byte_len()
            )));
        }
        layout.hidden = width / size;
        let copied = E::copied(params, [rows, layout.hidden], blocking, pass)?;
        let blocks = takes && copies(backend, &copied);
        if !(layout.single() || blocks) {
            return Err(Error::Unsupported(
                "blocks of a head that doesn't take them, or whose rows its backend doesn't copy",
            ));
        }
        Ok(Self { x, targets, layout })
    }
}

/// The buffers of blocks of one size, as [`Layout::slot`] has them.
struct Slot<B: Backend> {
    rows: usize,
    copied: Option<[B::Buffer; 2]>,
    scores: B::Buffer,
    seeds: Option<B::Buffer>,
    dscores: Option<B::Buffer>,
}

/// A block's rows and targets: those `copied`, or `chunk`'s own if it is the whole chunk.
fn operands<'a, B: Backend>(
    copied: Option<&'a [B::Buffer; 2]>,
    chunk: &Chunk<'a, B>,
) -> (&'a B::Buffer, &'a B::Buffer) {
    match copied {
        Some([x, targets]) => (x, targets),
        None => (chunk.x, chunk.targets),
    }
}

/// The slots held, one for each size of block.
struct Held<B: Backend>(Vec<Slot<B>>);

impl<B: Backend> Default for Held<B> {
    fn default() -> Self {
        Self(Vec::new())
    }
}

impl<B: CopyRows> Held<B> {
    /// The slot for block `(start, rows)` of `chunk`, its rows and targets encoded into it.
    fn slot<Q: QuantFormat, E: Ends<B, Q> + ?Sized>(
        &mut self,
        backend: &B,
        batch: &mut B::Batch,
        params: &E::Params,
        chunk: &Chunk<'_, B>,
        (start, rows): (usize, usize),
    ) -> Result<&mut Slot<B>> {
        let held = self.0.iter().position(|slot| slot.rows == rows);
        let at = if let Some(at) = held {
            at
        } else {
            let descs = chunk.layout.slot(E::scores(params, rows), rows);
            let alloc = |desc: &TensorDesc| backend.alloc_unset(desc);
            let copied = match &descs.copied {
                Some([x, targets]) => Some([alloc(x)?, alloc(targets)?]),
                None => None,
            };
            self.0.push(Slot {
                rows,
                copied,
                scores: alloc(&descs.scores)?,
                seeds: descs.seeds.as_ref().map(alloc).transpose()?,
                dscores: descs.dscores.as_ref().map(alloc).transpose()?,
            });
            self.0.len() - 1
        };
        let slot = &mut self.0[at];
        if let Some([x, targets]) = &mut slot.copied {
            let width = chunk.layout.hidden * chunk.layout.dtype.size_bytes();
            let from = |buffer| {
                [CacheRows {
                    buffer,
                    start,
                    rows,
                }]
            };
            backend.copy_rows(batch, width, &from(chunk.x), x)?;
            backend.copy_rows(batch, 4, &from(chunk.targets), targets)?;
        }
        Ok(slot)
    }
}

/// Encodes `parts`, each a block's rows `width` bytes wide, one after another into `out`, which they fill.
fn joined<B: CopyRows>(
    backend: &B,
    batch: &mut B::Batch,
    parts: &[B::Buffer],
    width: usize,
    out: &mut B::Buffer,
) -> Result<()> {
    let from: Vec<_> = parts
        .iter()
        .map(|buffer| CacheRows {
            buffer,
            start: 0,
            rows: buffer.byte_len() / width,
        })
        .collect();
    backend.copy_rows(batch, width, &from, out)
}

/// A [`Table`] that scores a chunk at once: any backend. A table's form of statistics is the type its model names, so another
/// form, a backend's tiled one say, is a type with implementations of its own.
#[derive(Clone, Copy, Debug)]
pub struct AtOnce;

/// A [`Table`] that scores a chunk in blocks of rows, where the backend's products of a row, and their input gradients, don't
/// depend on the call's width, nor its head's terms ([`ExactTerm`]). A term that doesn't say so takes a chunk at once only:
///
/// ```
/// # use rheon_backend_cpu::Backend;
/// # use rheon_core::{Backend as _, Dense, Result};
/// # use rheon_decoder::{AtOnce, EndsStats, Table, Whole};
/// # use rheon_layers_base::{Term, TermUse};
/// struct Wide;
///
/// impl Term<Backend> for Wide {
///     type Record = ();
/// #   fn fits((): &(), _: [usize; 2]) -> Result<()> { Ok(()) }
/// #   fn scratch((): &(), _: TermUse, _: usize) -> Result<usize> { Ok(0) }
/// #   fn add(_: &Backend, _: &mut <Backend as rheon_core::Backend>::Batch, _: TermUse, (): &(),
/// #       _: &<Backend as rheon_core::Backend>::Buffer, _: &mut <Backend as rheon_core::Backend>::Buffer) -> Result<()> { Ok(()) }
/// }
///
/// fn scored<E: EndsStats<Backend, Dense, Wide>>() {}
/// scored::<Table<Whole, AtOnce>>();
/// ```
///
/// ```compile_fail
/// # use rheon_backend_cpu::Backend;
/// # use rheon_core::{Backend as _, Dense, Result};
/// # use rheon_decoder::{Blocks, EndsStats, Table, Whole};
/// # use rheon_layers_base::{Term, TermUse};
/// # struct Wide;
/// # impl Term<Backend> for Wide {
/// #   type Record = ();
/// #   fn fits((): &(), _: [usize; 2]) -> Result<()> { Ok(()) }
/// #   fn scratch((): &(), _: TermUse, _: usize) -> Result<usize> { Ok(0) }
/// #   fn add(_: &Backend, _: &mut <Backend as rheon_core::Backend>::Batch, _: TermUse, (): &(),
/// #       _: &<Backend as rheon_core::Backend>::Buffer, _: &mut <Backend as rheon_core::Backend>::Buffer) -> Result<()> { Ok(()) }
/// # }
/// fn scored<E: EndsStats<Backend, Dense, Wide>>() {}
/// scored::<Table<Whole, Blocks>>();
/// ```
#[derive(Clone, Copy, Debug)]
pub struct Blocks;

impl<B, Q: QuantFormat, P: Picking<B>, T: Term<B>> EndsStats<B, Q, T> for Table<P, AtOnce>
where
    B: Embedding<Q> + TokenStats + CopyRows,
{
    fn blocks() -> bool {
        false
    }
}

/// Blocks take a head and terms whose rows' scores don't depend on the call's width.
impl<B, Q: QuantFormat, P: Picking<B>, T: ExactTerm<B>> EndsStats<B, Q, T> for Table<P, Blocks>
where
    B: Embedding<Q> + ExactLinear<Q> + TokenStats + CopyRows,
{
    fn blocks() -> bool {
        true
    }
}

impl<B, Q: QuantFormat, P: Picking<B>> EndsBack<B, Q> for Table<P, AtOnce>
where
    B: Embedding<Q> + LinearBack<Q> + TokenStatsBack + CopyRows + AddGradient + LinearGrad,
{
    fn blocks_back() -> bool {
        false
    }

    fn score_back(
        backend: &B,
        batch: &mut B::Batch,
        params: &TableParams,
        weights: &TableWeights<B::Matrix>,
        x: &B::Buffer,
        dscores: &B::Buffer,
        dx: Contribution<'_, B>,
        head: Option<&mut B::Fold>,
    ) -> Result<()> {
        table_back(backend, batch, (params, weights), [x, dscores], dx, head)
    }
}

impl<B, Q: QuantFormat, P: Picking<B>> EndsBack<B, Q> for Table<P, Blocks>
where
    B: Embedding<Q>
        + ExactLinear<Q>
        + ExactLinearBack<Q>
        + TokenStatsBack
        + CopyRows
        + AddGradient
        + LinearGrad,
{
    fn blocks_back() -> bool {
        true
    }

    fn score_back(
        backend: &B,
        batch: &mut B::Batch,
        params: &TableParams,
        weights: &TableWeights<B::Matrix>,
        x: &B::Buffer,
        dscores: &B::Buffer,
        dx: Contribution<'_, B>,
        head: Option<&mut B::Fold>,
    ) -> Result<()> {
        table_back(backend, batch, (params, weights), [x, dscores], dx, head)
    }
}

/// A table head's backward: its stored weights, as its forward uses, for the rows' gradient; `dscoresᵀ · x` for its own.
fn table_back<B: LinearBack<Q> + LinearGrad, Q: QuantFormat>(
    backend: &B,
    batch: &mut B::Batch,
    (params, weights): (&TableParams, &TableWeights<B::Matrix>),
    [x, dscores]: [&B::Buffer; 2],
    dx: Contribution<'_, B>,
    head: Option<&mut B::Fold>,
) -> Result<()> {
    let stored = WeightArithmetic::Stored;
    backend.linear_back(batch, params.dtype, stored, &weights.head, dscores, dx)?;
    if let Some(fold) = head {
        backend.linear_grad(batch, params.dtype, x, dscores, fold)?;
    }
    Ok(())
}
