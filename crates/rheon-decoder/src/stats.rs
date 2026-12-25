//! The head's scores' statistics against target tokens, over blocks of a chunk's rows, and their gradients.

use std::num::NonZeroUsize;

use rheon_core::{
    Backend, Batch as _, CacheRows, DType, DeviceBuffer as _, Error, QuantFormat, Result,
    TensorDesc, WeightArithmetic,
};
use rheon_layers::base::{
    AddGradient, Contribution, CopyRows, Embedding, ExactLinear, ExactLinearBack, ExactTerm,
    ExactTermBack, Linear, LinearBack, LinearGrad, NoTerm, ProductGrads, Term, TermAsked, TermBack,
    TermRows, TermSlot, TermUse, TokenStats, TokenStatsBack, product_again_with, product_back_with,
    trained_slot,
};

use crate::ends::{Ends, Picking, Table, TableParams, TableWeights};

/// Statistics and backward buffers for the output head.
#[derive(Debug, thiserror::Error)]
pub enum StatsError {
    /// The row width is invalid.
    #[error("rows of {hidden} values")]
    Width {
        /// Hidden width.
        hidden: usize,
    },
    /// Score storage overflows.
    #[error("room for {shape:?}")]
    Storage {
        /// Requested shape.
        shape: Vec<usize>,
    },
    /// Statistics storage overflows.
    #[error("room for a head's statistics")]
    Slots,
    /// Term storage overflows.
    #[error("room for a head's terms")]
    Terms,
    /// A backward slot lacks its gradient.
    #[error("a backward's slot without its gradient")]
    MissingGradient,
    /// The score shape is invalid.
    #[error("scores of {shape:?}")]
    Scores {
        /// Requested shape.
        shape: Vec<usize>,
    },
    /// The statistics do not fit the available budget.
    #[error("a head's statistics whose room doesn't fit the budget")]
    Budget,
    /// Input bytes do not fit the target count.
    #[error("{len} bytes of rows for {rows} targets")]
    Rows {
        /// Requested length.
        len: usize,
        /// Number of rows.
        rows: usize,
    },
    /// The backend or head cannot process blocks.
    #[error("blocks of a head that doesn't take them, or whose rows its backend doesn't copy")]
    Blocking,
    /// The backward size overflows.
    #[error("a head's backward of {rows} rows")]
    Backward {
        /// Number of rows.
        rows: usize,
    },
}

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

/// What a call over a chunk does: its statistics, or their gradients.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pass {
    /// The statistics.
    Forward,
    /// Their gradients, of those asked for.
    Backward(Asked),
}

impl Pass {
    /// What decides a call's copies: its direction, and in a backward the rows' gradient, if it is asked for.
    #[must_use]
    pub const fn copying(self) -> Self {
        match self {
            Self::Forward => Self::Forward,
            Self::Backward(asked) => Self::Backward(Asked {
                dx: asked.dx,
                head: false,
                terms: false,
            }),
        }
    }
}

/// What a head's backward is asked for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Asked {
    /// The rows' gradient, if it is asked for: added to what is there if `true`, else written.
    pub dx: Option<bool>,
    /// The head's own gradient.
    pub head: bool,
    /// The gradients of the head's terms.
    pub terms: bool,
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
        matches!(self.pass, Pass::Backward(_))
    }

    /// Whether it gives rows of its own: the statistics, or the rows' gradient if it is asked for.
    const fn gives(&self) -> bool {
        match self.pass {
            Pass::Forward => true,
            Pass::Backward(asked) => asked.dx.is_some(),
        }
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
    /// seeds, and the rows of what the blocks give, if anything, joined.
    /// Fails if a width is more than a number holds.
    fn copied(&self) -> Result<Vec<usize>> {
        if self.single() {
            return Ok(Vec::new());
        }
        let wide = |size: usize| {
            let width = self.hidden.checked_mul(size);
            width.ok_or_else(|| {
                Error::mismatch(StatsError::Width {
                    hidden: self.hidden,
                })
            })
        };
        let mut widths = vec![wide(self.dtype.size_bytes())?, 4];
        if self.gives() {
            widths.push(if self.backward() { wide(4)? } else { 8 });
        }
        widths.extend(self.backward().then_some(8));
        Ok(widths)
    }

    /// The bytes it holds at once, beside its operands and output: each size's slot, each block's `scratch`, which its batch keeps
    /// until it runs, and, for several blocks, what they give until joined, if anything, and, for a contribution added, the whole
    /// one it adds. `scores` gives a block's scores, and `scratch` what a call over a block's rows holds of its own: its head's
    /// terms' and, in a backward, its products'. Fails if that is more than a number holds.
    fn room(
        &self,
        scores: impl Fn(usize) -> TensorDesc,
        scratch: impl Fn(usize) -> Result<usize>,
    ) -> Result<usize> {
        let bytes = |desc: TensorDesc| {
            let len = desc.checked_byte_len();
            len.ok_or_else(|| {
                Error::mismatch(StatsError::Storage {
                    shape: desc.shape.clone(),
                })
            })
        };
        let mut room = 0_usize;
        let mut add = |len: usize| {
            room = room
                .checked_add(len)
                .ok_or_else(|| Error::mismatch(StatsError::Slots))?;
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
        add(kept.ok_or_else(|| Error::mismatch(StatsError::Terms))?)?;
        if tail != 0 {
            add(scratch(tail)?)?;
        }
        if !self.single() && self.gives() {
            let given = bytes(self.given(self.rows))?;
            add(given)?;
            if let Pass::Backward(Asked { dx: Some(true), .. }) = self.pass {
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
    Ends<B, Q, Picking: Picking<B>>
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

    /// The widths of rows, in bytes, that such a call copies with [`CopyRows`], given what decides them ([`Pass::copying`]).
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
        let room = |blocking, pass| Self::room(params, terms, shape, blocking, pass);
        chosen::<B, Q, T, Self>(
            backend,
            params,
            shape,
            (wanted, Self::blocks()),
            (budget, &[Pass::Forward]),
            room,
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

/// The gradients of [`EndsStats`], with the head's terms `T`.
#[diagnostic::on_unimplemented(
    message = "`{Self}` has no backward on `{B}` with weights in format `{Q}` and terms `{T}`",
    label = "this doesn't implement `EndsBack<{B}, {Q}, {T}>`"
)]
pub trait EndsBack<B, Q: QuantFormat, T: TermBack<B> = NoTerm>: EndsStats<B, Q, T>
where
    B: TokenStatsBack + CopyRows + AddGradient + LinearGrad,
{
    /// Whether blocks of rows give the whole chunk's gradients too: a row's gradients don't depend on the call's width.
    fn blocks_back() -> bool;

    /// Encodes the scores of rows `x` again, with weights and terms `ends`, into `out`, as [`score`](Ends::score) made them, and
    /// gives the base output a term that reads it read.
    fn score_again(
        backend: &B,
        batch: &mut B::Batch,
        params: &Self::Params,
        ends: (&Self::Weights, &Self::Terms<&T::Record>),
        x: &B::Buffer,
        out: &mut B::Buffer,
    ) -> Result<Option<B::Buffer>>;

    /// The bytes of its own that a call of [`score_again`](Self::score_again) and [`score_back`](Self::score_back) over `shape`'s
    /// rows (`[rows, hidden]`), with the head's `terms`, holds beside its operands until its batch runs, asked `asked`. Fails if
    /// that is more than a number holds.
    fn scratch_back(
        params: &Self::Params,
        terms: &Self::Terms<&T::Record>,
        shape: [usize; 2],
        asked: Asked,
    ) -> Result<usize>;

    /// Encodes the gradients of a block of the head's scores, `rows.dy`, `f32` rows, of the rows `rows.x`, with the base output a
    /// term that reads it read: what `asked` asks for, the input's and the head's own, going on in that fold after the rows it
    /// holds, and the gradients in progress of the terms that train, each beside its term (`ends`). Fails, before anything is
    /// encoded, for a gradient whose term's slot is empty or says another place.
    fn score_back(
        backend: &B,
        batch: &mut B::Batch,
        params: &Self::Params,
        ends: Trained<'_, '_, '_, B, Q, T, Self>,
        rows: TermRows<'_, B>,
        asked: ProductGrads<'_, B>,
    ) -> Result<()>;

    /// The bytes a backward over `shape`'s rows (`[rows, hidden]`) with the head's `terms` holds at once with `blocking`, asked
    /// `asked`, beside its operands and its output. A backend's own scratch for running the call is its own, which a budget
    /// reserves apart.
    fn room_back(
        params: &Self::Params,
        terms: &Self::Terms<&T::Record>,
        shape: [usize; 2],
        blocking: Blocking,
        asked: Asked,
    ) -> Result<usize> {
        let scratch = |rows| {
            // Blocks give their rows' gradients written; the chunk at once gives it as asked.
            let dx = asked.dx.map(|added| added && rows == shape[0]);
            Self::scratch_back(params, terms, [rows, shape[1]], Asked { dx, ..asked })
        };
        let pass = Pass::Backward(asked);
        layout::<B, Q, Self>(params, shape, blocking, pass)?
            .room(|rows| Self::scores(params, rows), scratch)
    }

    /// The path of a training step's statistics and their gradients over `shape`'s rows (`[rows, hidden]`), with the head's
    /// `terms`, chosen before the step and taken by both: as [`EndsStats::path`], where blocks are taken for both directions and
    /// the room of each, the backward asked `asked`, fits `budget`.
    fn path(
        backend: &B,
        (params, terms): (&Self::Params, &Self::Terms<&T::Record>),
        shape: [usize; 2],
        (wanted, budget): (Blocking, usize),
        asked: Asked,
    ) -> Result<Blocking> {
        let takes = Self::blocks() && Self::blocks_back();
        let passes = [Pass::Forward, Pass::Backward(asked)];
        let room = |blocking, pass| match pass {
            Pass::Forward => Self::room(params, terms, shape, blocking, pass),
            Pass::Backward(asked) => Self::room_back(params, terms, shape, blocking, asked),
        };
        chosen::<B, Q, T, Self>(
            backend,
            params,
            shape,
            (wanted, takes),
            (budget, &passes),
            room,
        )
    }

    /// Encodes the gradients of the rows `x` (`inputs`, with their targets, as for [`EndsStats::score_stats`]) from their statistics'
    /// gradient `dstats`, `f32`, `[rows, 2]`, block by block, each block's scores made again with the head's terms: what `asked`
    /// asks for, the rows' gradient and the head's own, and the gradients in progress of the terms that train (`ends`). The head's
    /// gradient and its terms' go on block after block, in row order, so that their bytes don't depend on the blocks. Fails for
    /// blocks that the head doesn't take for both directions or `backend` doesn't copy; either all of it is encoded, or, if it
    /// fails, none.
    #[expect(
        clippy::too_many_arguments,
        reason = "the operands of a head's statistics' backward"
    )]
    fn score_stats_back(
        backend: &B,
        batch: &mut B::Batch,
        params: &Self::Params,
        (weights, terms, grads): Trained<'_, '_, '_, B, Q, T, Self>,
        blocking: Blocking,
        inputs: [&B::Buffer; 2],
        dstats: &B::Buffer,
        asked: ProductGrads<'_, B>,
    ) -> Result<()> {
        let ProductGrads { dx, fold: mut head } = asked;
        // What decides the copies; only rooms read what else is asked.
        let pass = Pass::Backward(Asked {
            dx: dx.as_ref().map(|dx| dx.add),
            ..Asked::default()
        });
        let takes = Self::blocks() && Self::blocks_back();
        let chunk = Chunk::of::<Q, T, Self>(backend, params, inputs, (blocking, pass), takes)?;
        let layout = chunk.layout;
        TensorDesc::new(DType::F32, [layout.rows, 2]).check_bytes(dstats.byte_len())?;
        if let Some(dx) = &dx {
            layout.given(layout.rows).check_bytes(dx.out.byte_len())?;
        }
        let (dtype, vocab) = (layout.dtype, layout.vocab);
        batch.atomically(|batch| {
            let mut dx = dx;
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
                let base = Self::score_again(backend, batch, params, (weights, terms), x, scores)?;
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
                    .ok_or_else(|| Error::contract(StatsError::MissingGradient))?;
                let written = Contribution::written(&mut *dscores);
                backend.token_stats_back(batch, dtype, vocab, [scores, targets], seeds, written)?;
                let rows_of = TermRows {
                    x,
                    base: base.as_ref(),
                    dy: dscores,
                    kept: None,
                };
                let ends = (weights, terms, &mut *grads);
                let fold = head.as_deref_mut();
                if layout.single() {
                    let asked = ProductGrads {
                        dx: dx.take(),
                        fold,
                    };
                    return Self::score_back(backend, batch, params, ends, rows_of, asked);
                }
                let mut part = match dx {
                    Some(_) => Some(backend.alloc_unset(&layout.given(rows))?),
                    None => None,
                };
                let asked = ProductGrads {
                    dx: part.as_mut().map(Contribution::written),
                    fold,
                };
                Self::score_back(backend, batch, params, ends, rows_of, asked)?;
                parts.extend(part);
            }
            let Some(dx) = dx else {
                return Ok(());
            };
            let width = layout.hidden * 4;
            // An added contribution is made whole first.
            if dx.add {
                let mut whole = backend.alloc_unset(&layout.given(layout.rows))?;
                joined(backend, batch, &parts, width, &mut whole)?;
                return backend.add_gradient(batch, &whole, dx.out);
            }
            joined(backend, batch, &parts, width, dx.out)
        })
    }
}

/// A head's weights, its terms, and the gradients in progress of those that train.
pub type Trained<'a, 'r, 'g, B, Q, T, E> = (
    &'a <E as Ends<B, Q>>::Weights,
    &'a <E as Ends<B, Q>>::Terms<&'r <T as Term<B>>::Record>,
    &'g mut <E as Ends<B, Q>>::Terms<<T as TermBack<B>>::Grads>,
);

/// The layout of a call of `E` over `[rows, hidden]` rows with `blocking`, for `pass`.
fn layout<B: Backend, Q: QuantFormat, E: Ends<B, Q> + ?Sized>(
    params: &E::Params,
    [rows, hidden]: [usize; 2],
    blocking: Blocking,
    pass: Pass,
) -> Result<Layout> {
    E::check_statistics(params)?;
    let scores = E::scores(params, 1);
    let [1, vocab] = scores.shape[..] else {
        return Err(Error::mismatch(StatsError::Scores {
            shape: scores.shape.clone(),
        }));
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
/// copies their rows and each's room, as `room` gives it, fits `budget`; else the whole chunk, if each's room does. Copies are
/// `E`'s own.
fn chosen<B, Q, T, E>(
    backend: &B,
    params: &E::Params,
    shape: [usize; 2],
    (wanted, takes): (Blocking, bool),
    (budget, passes): (usize, &[Pass]),
    room: impl Fn(Blocking, Pass) -> Result<usize>,
) -> Result<Blocking>
where
    B: TokenStats + CopyRows,
    Q: QuantFormat,
    T: Term<B>,
    E: EndsStats<B, Q, T> + ?Sized,
{
    let fits = |blocking| {
        for &pass in passes {
            let widths = E::copied(params, shape, blocking, pass.copying())?;
            if !copies(backend, &widths) || room(blocking, pass)? > budget {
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
    Err(Error::capability(StatsError::Budget))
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
            return Err(Error::mismatch(StatsError::Rows {
                len: x.byte_len(),
                rows,
            }));
        }
        layout.hidden = width / size;
        let copied = E::copied(params, [rows, layout.hidden], blocking, pass.copying())?;
        let blocks = takes && copies(backend, &copied);
        if !(layout.single() || blocks) {
            return Err(Error::capability(StatsError::Blocking));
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
/// # use rheon_layers::base::{Term, TermUse};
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
/// # use rheon_layers::base::{Term, TermUse};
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
///
/// Its backward takes, in blocks, a term whose backward gives each row alone ([`ExactTermBack`]), not only its forward. At once, it
/// takes any term with a backward:
///
/// ```
/// # use rheon_backend_cpu::Backend;
/// # use rheon_core::{Backend as _, Dense, Result};
/// # use rheon_decoder::{AtOnce, Blocks, EndsBack, Table, Whole};
/// # use rheon_layers::base::{ExactTerm, Term, TermAsked, TermBack, TermGrads, TermRows, TermUse};
/// # type Batch = <Backend as rheon_core::Backend>::Batch;
/// # type Buffer = <Backend as rheon_core::Backend>::Buffer;
/// struct Forward;
///
/// impl Term<Backend> for Forward {
///     type Record = ();
/// #   fn fits((): &(), _: [usize; 2]) -> Result<()> { Ok(()) }
/// #   fn scratch((): &(), _: TermUse, _: usize) -> Result<usize> { Ok(0) }
/// #   fn add(_: &Backend, _: &mut Batch, _: TermUse, (): &(), _: &Buffer, _: &mut Buffer) -> Result<()> { Ok(()) }
/// }
///
/// impl ExactTerm<Backend> for Forward {}
///
/// impl TermBack<Backend> for Forward {
///     type Grads = ();
///     type Gradient = ();
/// #   fn grads(_: &Backend, (): &()) -> Result<()> { Ok(()) }
/// #   fn scratch_back((): &(), _: TermUse, _: usize, _: TermAsked) -> Result<usize> { Ok(0) }
/// #   fn back(_: &Backend, _: &mut Batch, _: TermUse, (): &(), _: TermRows<'_, Backend>, _: TermGrads<'_, Backend, ()>)
/// #       -> Result<()> { Ok(()) }
/// #   fn finish(_: &Backend, _: &mut Batch, (): ()) -> Result<()> { Ok(()) }
/// #   fn params((): &()) -> Vec<&Buffer> { Vec::new() }
/// #   fn gradients((): &()) -> Vec<&Buffer> { Vec::new() }
/// #   fn rebuilt((): &(), _: Vec<Buffer>) -> Result<()> { Ok(()) }
/// #   fn fits_as((): &(), (): &()) -> Result<()> { Ok(()) }
/// }
///
/// fn trained<E: EndsBack<Backend, Dense, Forward>>() {}
/// trained::<Table<Whole, AtOnce>>();
/// ```
///
/// and in blocks, not one whose backward gives rows only together:
///
/// ```compile_fail
/// # use rheon_backend_cpu::Backend;
/// # use rheon_core::{Backend as _, Dense, Result};
/// # use rheon_decoder::{AtOnce, Blocks, EndsBack, Table, Whole};
/// # use rheon_layers::base::{ExactTerm, Term, TermAsked, TermBack, TermGrads, TermRows, TermUse};
/// # type Batch = <Backend as rheon_core::Backend>::Batch;
/// # type Buffer = <Backend as rheon_core::Backend>::Buffer;
/// struct Forward;
///
/// impl Term<Backend> for Forward {
///     type Record = ();
/// #   fn fits((): &(), _: [usize; 2]) -> Result<()> { Ok(()) }
/// #   fn scratch((): &(), _: TermUse, _: usize) -> Result<usize> { Ok(0) }
/// #   fn add(_: &Backend, _: &mut Batch, _: TermUse, (): &(), _: &Buffer, _: &mut Buffer) -> Result<()> { Ok(()) }
/// }
///
/// impl ExactTerm<Backend> for Forward {}
///
/// impl TermBack<Backend> for Forward {
///     type Grads = ();
///     type Gradient = ();
/// #   fn grads(_: &Backend, (): &()) -> Result<()> { Ok(()) }
/// #   fn scratch_back((): &(), _: TermUse, _: usize, _: TermAsked) -> Result<usize> { Ok(0) }
/// #   fn back(_: &Backend, _: &mut Batch, _: TermUse, (): &(), _: TermRows<'_, Backend>, _: TermGrads<'_, Backend, ()>)
/// #       -> Result<()> { Ok(()) }
/// #   fn finish(_: &Backend, _: &mut Batch, (): ()) -> Result<()> { Ok(()) }
/// #   fn params((): &()) -> Vec<&Buffer> { Vec::new() }
/// #   fn gradients((): &()) -> Vec<&Buffer> { Vec::new() }
/// #   fn rebuilt((): &(), _: Vec<Buffer>) -> Result<()> { Ok(()) }
/// #   fn fits_as((): &(), (): &()) -> Result<()> { Ok(()) }
/// }
///
/// fn trained<E: EndsBack<Backend, Dense, Forward>>() {}
/// trained::<Table<Whole, Blocks>>();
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

impl<B, Q: QuantFormat, P: Picking<B>, T: TermBack<B>> EndsBack<B, Q, T> for Table<P, AtOnce>
where
    B: Embedding<Q> + LinearBack<Q> + TokenStatsBack + CopyRows + AddGradient + LinearGrad,
{
    fn blocks_back() -> bool {
        false
    }

    fn score_again(
        backend: &B,
        batch: &mut B::Batch,
        params: &TableParams,
        (weights, head): (&Self::Weights, &TermSlot<&T::Record>),
        x: &B::Buffer,
        out: &mut B::Buffer,
    ) -> Result<Option<B::Buffer>> {
        table_again::<B, Q, T>(backend, batch, (params, weights), *head, x, out)
    }

    fn scratch_back(
        params: &TableParams,
        head: &TermSlot<&T::Record>,
        shape: [usize; 2],
        asked: Asked,
    ) -> Result<usize> {
        table_scratch_back::<B, T>(params, *head, shape, asked)
    }

    fn score_back(
        backend: &B,
        batch: &mut B::Batch,
        params: &TableParams,
        ends: Trained<'_, '_, '_, B, Q, T, Self>,
        rows: TermRows<'_, B>,
        asked: ProductGrads<'_, B>,
    ) -> Result<()> {
        table_back::<B, Q, T>(backend, batch, params, ends, rows, asked)
    }
}

/// Blocks take a head and terms whose rows' gradients don't depend on the call's width.
impl<B, Q: QuantFormat, P: Picking<B>, T: ExactTermBack<B>> EndsBack<B, Q, T> for Table<P, Blocks>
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

    fn score_again(
        backend: &B,
        batch: &mut B::Batch,
        params: &TableParams,
        (weights, head): (&Self::Weights, &TermSlot<&T::Record>),
        x: &B::Buffer,
        out: &mut B::Buffer,
    ) -> Result<Option<B::Buffer>> {
        table_again::<B, Q, T>(backend, batch, (params, weights), *head, x, out)
    }

    fn scratch_back(
        params: &TableParams,
        head: &TermSlot<&T::Record>,
        shape: [usize; 2],
        asked: Asked,
    ) -> Result<usize> {
        table_scratch_back::<B, T>(params, *head, shape, asked)
    }

    fn score_back(
        backend: &B,
        batch: &mut B::Batch,
        params: &TableParams,
        ends: Trained<'_, '_, '_, B, Q, T, Self>,
        rows: TermRows<'_, B>,
        asked: ProductGrads<'_, B>,
    ) -> Result<()> {
        table_back::<B, Q, T>(backend, batch, params, ends, rows, asked)
    }
}

/// A table head's scores made again, with its term, as it made them.
fn table_again<B: Linear<Q>, Q: QuantFormat, T: TermBack<B>>(
    backend: &B,
    batch: &mut B::Batch,
    (params, weights): (&TableParams, &TableWeights<B::Matrix>),
    head: TermSlot<&T::Record>,
    x: &B::Buffer,
    out: &mut B::Buffer,
) -> Result<Option<B::Buffer>> {
    let stored = (params.dtype, WeightArithmetic::Stored);
    product_again_with::<B, Q, T>(backend, batch, stored, &weights.head, head, (x, None), out)
}

/// What a table head's call of `score_again` and `score_back` holds of its own, asked `asked`: its term's scratch and the base
/// output it reads, made again; its term's backward, each call of it; and its product's backward's, the base output's gradient for
/// a term that reads it and a whole `dx` that is added. A head without a term holds none.
fn table_scratch_back<B: Backend, T: TermBack<B>>(
    params: &TableParams,
    head: TermSlot<&T::Record>,
    [rows, hidden]: [usize; 2],
    asked: Asked,
) -> Result<usize> {
    let Some((record, at)) = head else {
        return Ok(0);
    };
    let usage = TermUse {
        dtype: params.dtype,
        arithmetic: WeightArithmetic::Stored,
        at,
        inputs: hidden,
        outputs: params.vocab,
    };
    let dx = asked.dx.is_some();
    let dbase = T::READS_BASE && (dx || asked.head);
    // The calls `product_back_with` makes of the term's backward: for the base output's gradient, with the parameters'; for its
    // share of `dx`, added; or for the parameters' alone.
    let mut calls = Vec::new();
    if dbase {
        calls.push(TermAsked {
            params: asked.terms,
            dx: None,
            dbase: true,
        });
    }
    if dx {
        calls.push(TermAsked {
            params: asked.terms && !dbase,
            dx: Some(true),
            dbase: false,
        });
    } else if asked.terms && !dbase {
        calls.push(TermAsked {
            params: true,
            ..TermAsked::default()
        });
    }
    let overflow = || Error::mismatch(StatsError::Backward { rows });
    let wide = |width: usize, size: usize| {
        let bytes = rows.checked_mul(width).and_then(|n| n.checked_mul(size));
        bytes.ok_or_else(overflow)
    };
    let mut room = T::scratch(record, usage, rows)?;
    let mut add = |bytes: usize| {
        room = room.checked_add(bytes).ok_or_else(overflow)?;
        Ok::<_, Error>(())
    };
    if T::READS_BASE {
        add(wide(params.vocab, params.dtype.size_bytes())?)?;
    }
    for call in calls {
        add(T::scratch_back(record, usage, rows, call)?)?;
    }
    if dbase {
        add(wide(params.vocab, 4)?)?;
    }
    if asked.dx == Some(true) {
        add(wide(hidden, 4)?)?;
    }
    Ok(room)
}

/// A table head's backward, through its product's with its term: its stored weights, as its forward uses.
fn table_back<B, Q, T>(
    backend: &B,
    batch: &mut B::Batch,
    params: &TableParams,
    (weights, head, grads): TableTrained<'_, '_, '_, B, Q, T>,
    rows: TermRows<'_, B>,
    asked: ProductGrads<'_, B>,
) -> Result<()>
where
    B: LinearBack<Q> + LinearGrad + AddGradient,
    Q: QuantFormat,
    T: TermBack<B>,
{
    let slot = trained_slot(*head, grads)?;
    let stored = (params.dtype, WeightArithmetic::Stored);
    product_back_with::<B, Q, T>(backend, batch, stored, &weights.head, slot, rows, asked)
}

/// A table head's weights, its term, and its gradient in progress, if it trains.
type TableTrained<'a, 'r, 'g, B, Q, T> = (
    &'a TableWeights<<B as Linear<Q>>::Matrix>,
    &'a TermSlot<&'r <T as Term<B>>::Record>,
    &'g mut TermSlot<<T as TermBack<B>>::Grads>,
);
