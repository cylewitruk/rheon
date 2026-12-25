use std::{fmt, marker::PhantomData, sync::Arc};

use rheon_core::{
    Backend, CacheRows, DType, Error, QuantFormat, Result, TensorDesc, WeightArithmetic,
};
use rheon_layers::base::{
    CopyRows, Embedding, Linear, SlotVisit, Term, TermSlot, TermUse, borrow_slot, check_slot,
    product_with,
};

use crate::stats::AtOnce;

/// Unsupported head and score operations.
#[derive(Debug, thiserror::Error)]
pub enum HeadError {
    /// The head cannot score a row subset.
    #[error("scoring some rows alone")]
    Selection,
    /// Statistics require scores no wider than the rows.
    #[error("statistics of a head whose scores are wider than its rows")]
    Statistics,
    /// The head cannot apply a term at wider precision.
    #[error("a term on a head whose scores are wider than its rows")]
    Term,
    /// The head cannot use the requested score type.
    #[error("a head's scores of other than its rows' type or f32")]
    ScoreType,
}

/// From tokens to rows, and from rows to scores, with weights in format `Q`.
#[diagnostic::on_unimplemented(
    message = "`{Self}` can't run on `{B}` with weights in format `{Q}`",
    label = "this doesn't implement `Ends<{B}, {Q}>`"
)]
pub trait Ends<B: Backend, Q: QuantFormat>: 'static {
    /// Sizes and settings.
    type Params: Clone + fmt::Debug + PartialEq + Send + Sync;
    /// What a model keeps.
    type Weights: Send + Sync;
    /// Each of its products' term, if it has one, of records `R`; none by default.
    type Terms<R: Send + Sync>: Default + Send + Sync;
    /// How some rows of a step are picked to score alone: a [`Picking`] of the backend that the model runs on, wherever its head does.
    /// [`Whole`] picks none.
    type Picking: 'static;

    /// `terms`, their records borrowed.
    fn borrow<R: Send + Sync>(terms: &Self::Terms<R>) -> Self::Terms<&R>;

    /// Fails unless each of `terms` fits its product in ends of `params` and `weights`.
    fn check_terms<T: Term<B>>(
        backend: &B,
        params: &Self::Params,
        weights: &Self::Weights,
        terms: &Self::Terms<T::Record>,
    ) -> Result<()>;

    /// Encodes the rows of `tokens`, which are `u32`, into `out`, which it fills.
    fn embed(
        backend: &B,
        batch: &mut B::Batch,
        params: &Self::Params,
        weights: &Self::Weights,
        tokens: &B::Buffer,
        out: &mut B::Buffer,
    ) -> Result<()>;

    /// Descriptor of the scores of `rows` rows.
    fn scores(params: &Self::Params, rows: usize) -> TensorDesc;

    /// Fails if statistics can't be taken of its scores, such as scores wider than its rows. By default they can.
    fn check_statistics(params: &Self::Params) -> Result<()> {
        let _ = params;
        Ok(())
    }

    /// The bytes that `terms` hold beside the scores, in a call of [`score`](Self::score) over `shape`'s rows (`[rows, hidden]`).
    /// Fails if that is more than a number holds.
    fn scratch<T: Term<B>>(
        params: &Self::Params,
        terms: &Self::Terms<&T::Record>,
        shape: [usize; 2],
    ) -> Result<usize>;

    /// Encodes scores of rows, which are normed, with weights and terms `ends`, into `out`, which it fills.
    fn score<T: Term<B>>(
        backend: &B,
        batch: &mut B::Batch,
        params: &Self::Params,
        ends: (&Self::Weights, &Self::Terms<&T::Record>),
        x: &B::Buffer,
        out: &mut B::Buffer,
    ) -> Result<()>;
}

/// The first half of [`Ends`]: from tokens to rows, with weights of its own in format `Q`.
#[diagnostic::on_unimplemented(
    message = "`{Self}` can't make rows of tokens on `{B}` with weights in format `{Q}`",
    label = "this doesn't implement `Embeds<{B}, {Q}>`"
)]
pub trait Embeds<B: Backend, Q: QuantFormat>: 'static {
    /// Sizes and settings.
    type Params: Clone + fmt::Debug + PartialEq + Send + Sync;
    /// What a model keeps.
    type Weights: Send + Sync;

    /// As [`Ends::embed`].
    fn embed(
        backend: &B,
        batch: &mut B::Batch,
        params: &Self::Params,
        weights: &Self::Weights,
        tokens: &B::Buffer,
        out: &mut B::Buffer,
    ) -> Result<()>;
}

/// The second half of [`Ends`]: from rows to scores, with weights of its own in format `Q`. Each of its items is as that of [`Ends`].
#[diagnostic::on_unimplemented(
    message = "`{Self}` can't score rows on `{B}` with weights in format `{Q}`",
    label = "this doesn't implement `Scores<{B}, {Q}>`"
)]
pub trait Scores<B: Backend, Q: QuantFormat>: 'static {
    /// Sizes and settings.
    type Params: Clone + fmt::Debug + PartialEq + Send + Sync;
    /// What a model keeps.
    type Weights: Send + Sync;
    /// Each of its products' term, if it has one, of records `R`; none by default.
    type Terms<R: Send + Sync>: Default + Send + Sync;
    /// As [`Ends::Picking`].
    type Picking: 'static;

    /// `terms`, their records borrowed.
    fn borrow<R: Send + Sync>(terms: &Self::Terms<R>) -> Self::Terms<&R>;

    /// As [`Ends::check_terms`].
    fn check_terms<T: Term<B>>(
        backend: &B,
        params: &Self::Params,
        weights: &Self::Weights,
        terms: &Self::Terms<T::Record>,
    ) -> Result<()>;

    /// As [`Ends::scores`].
    fn scores(params: &Self::Params, rows: usize) -> TensorDesc;

    /// As [`Ends::check_statistics`].
    fn check_statistics(params: &Self::Params) -> Result<()> {
        let _ = params;
        Ok(())
    }

    /// As [`Ends::scratch`].
    fn scratch<T: Term<B>>(
        params: &Self::Params,
        terms: &Self::Terms<&T::Record>,
        shape: [usize; 2],
    ) -> Result<usize>;

    /// As [`Ends::score`].
    fn score<T: Term<B>>(
        backend: &B,
        batch: &mut B::Batch,
        params: &Self::Params,
        head: (&Self::Weights, &Self::Terms<&T::Record>),
        x: &B::Buffer,
        out: &mut B::Buffer,
    ) -> Result<()>;
}

/// Ends of two: `E` makes the rows of tokens and `H` scores rows, each with weights of its own, such as an embedding in the host's memory
/// and a head on a GPU. Tied ones are two copies.
///
/// They give no statistics of their scores, and name no slots for terms, so a model of them doesn't train:
///
/// ```compile_fail,E0277
/// use rheon_backend_cpu::Backend;
/// use rheon_core::Dense;
/// use rheon_decoder::{Apart, EndsStats, Table};
///
/// fn trains<E: EndsStats<Backend, Dense>>() {}
///
/// trains::<Table>();
/// trains::<Apart<Table, Table>>();
/// ```
#[derive(Clone, Copy, Debug)]
pub struct Apart<E, H>(PhantomData<fn() -> (E, H)>);

/// Something for each half of [`Apart`]: its settings, its weights or its description.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Halves<E, H> {
    /// Of what makes the rows of tokens.
    pub embedding: E,
    /// Of what scores rows.
    pub head: H,
}

impl<B: Backend, Q: QuantFormat, E: Embeds<B, Q>, H: Scores<B, Q>> Ends<B, Q> for Apart<E, H> {
    type Params = Halves<E::Params, H::Params>;
    type Weights = Halves<E::Weights, H::Weights>;
    /// The head's.
    type Terms<R: Send + Sync> = H::Terms<R>;
    type Picking = H::Picking;

    fn borrow<R: Send + Sync>(terms: &H::Terms<R>) -> H::Terms<&R> {
        H::borrow(terms)
    }

    fn check_terms<T: Term<B>>(
        backend: &B,
        params: &Self::Params,
        weights: &Self::Weights,
        terms: &H::Terms<T::Record>,
    ) -> Result<()> {
        H::check_terms::<T>(backend, &params.head, &weights.head, terms)
    }

    fn embed(
        backend: &B,
        batch: &mut B::Batch,
        params: &Self::Params,
        weights: &Self::Weights,
        tokens: &B::Buffer,
        out: &mut B::Buffer,
    ) -> Result<()> {
        let (params, weights) = (&params.embedding, &weights.embedding);
        E::embed(backend, batch, params, weights, tokens, out)
    }

    fn scores(params: &Self::Params, rows: usize) -> TensorDesc {
        H::scores(&params.head, rows)
    }

    fn check_statistics(params: &Self::Params) -> Result<()> {
        H::check_statistics(&params.head)
    }

    fn scratch<T: Term<B>>(
        params: &Self::Params,
        terms: &H::Terms<&T::Record>,
        shape: [usize; 2],
    ) -> Result<usize> {
        H::scratch::<T>(&params.head, terms, shape)
    }

    fn score<T: Term<B>>(
        backend: &B,
        batch: &mut B::Batch,
        params: &Self::Params,
        (weights, terms): (&Self::Weights, &H::Terms<&T::Record>),
        x: &B::Buffer,
        out: &mut B::Buffer,
    ) -> Result<()> {
        H::score::<T>(backend, batch, &params.head, (&weights.head, terms), x, out)
    }
}

/// A matrix with a row for each token at either end, which may be one, that picks some rows of a step to score alone as `P` does,
/// and takes a chunk's rows for their statistics as `S` does.
#[derive(Clone, Copy, Debug)]
pub struct Table<P = Whole, S = AtOnce>(PhantomData<fn() -> (P, S)>);

/// How some rows of a step are picked to score them alone ([`Ends::Picking`]).
pub trait Picking<B: Backend>: 'static {
    /// Whether `backend` can pick some rows of a buffer, rows `width` bytes wide.
    fn picks(backend: &B, width: usize) -> bool;

    /// Encodes some rows of `x`, by their width in bytes and their numbers (`rows`), as the rows of `out`, in order.
    fn pick(
        backend: &B,
        batch: &mut B::Batch,
        x: &B::Buffer,
        rows: (usize, &[usize]),
        out: &mut B::Buffer,
    ) -> Result<()>;
}

/// Picks no rows: every row is scored.
#[derive(Clone, Copy, Debug)]
pub struct Whole;

impl<B: Backend> Picking<B> for Whole {
    fn picks(_: &B, _: usize) -> bool {
        false
    }

    fn pick(
        _: &B,
        _: &mut B::Batch,
        _: &B::Buffer,
        _: (usize, &[usize]),
        _: &mut B::Buffer,
    ) -> Result<()> {
        Err(Error::capability(HeadError::Selection))
    }
}

/// Picks rows by copying them, where the backend copies rows that wide.
#[derive(Clone, Copy, Debug)]
pub struct Copied;

impl<B: CopyRows> Picking<B> for Copied {
    fn picks(backend: &B, width: usize) -> bool {
        backend.copies(width)
    }

    fn pick(
        backend: &B,
        batch: &mut B::Batch,
        x: &B::Buffer,
        (width, rows): (usize, &[usize]),
        out: &mut B::Buffer,
    ) -> Result<()> {
        let from = |&start: &usize| CacheRows {
            buffer: x,
            start,
            rows: 1,
        };
        if let [row] = rows {
            return backend.copy_rows(batch, width, &[from(row)], out);
        }
        let from: Vec<_> = rows.iter().map(from).collect();
        backend.copy_rows(batch, width, &from, out)
    }
}

/// Sizes of a [`Table`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TableParams {
    /// Activation type.
    pub dtype: DType,
    /// Tokens in the vocabulary.
    pub vocab: usize,
    /// The type of the head's scores: `f32`, a product of rows of the activation type with `f32` outputs
    /// ([`Linear::matmul_wide`]); none, the activation type. No other type scores.
    pub logits: Option<DType>,
}

impl TableParams {
    /// The type of the head's scores.
    pub fn logits(&self) -> DType {
        self.logits.unwrap_or(self.dtype)
    }
}

/// The matrices of a [`Table`], `[vocab, hidden]`. Tied ones are the same.
#[derive(Debug)]
pub struct TableWeights<M> {
    /// Rows of tokens.
    pub embedding: Arc<M>,
    /// What scores rows.
    pub head: Arc<M>,
}

/// Its embedding alone.
impl<B: Embedding<Q>, Q: QuantFormat, P: 'static, S: 'static> Embeds<B, Q> for Table<P, S> {
    type Params = TableParams;
    type Weights = Arc<B::Matrix>;

    fn embed(
        backend: &B,
        batch: &mut B::Batch,
        params: &TableParams,
        embedding: &Arc<B::Matrix>,
        tokens: &B::Buffer,
        out: &mut B::Buffer,
    ) -> Result<()> {
        backend.embed(batch, params.dtype, embedding, tokens, out)
    }
}

/// Its head alone.
impl<B: Linear<Q>, Q: QuantFormat, P: 'static, S: 'static> Scores<B, Q> for Table<P, S> {
    type Params = TableParams;
    type Weights = Arc<B::Matrix>;
    type Terms<R: Send + Sync> = TermSlot<R>;
    type Picking = P;

    fn borrow<R: Send + Sync>(terms: &TermSlot<R>) -> TermSlot<&R> {
        borrow_slot(terms)
    }

    fn check_terms<T: Term<B>>(
        backend: &B,
        params: &TableParams,
        head: &Arc<B::Matrix>,
        terms: &TermSlot<T::Record>,
    ) -> Result<()> {
        check_logits(params, terms.is_some())?;
        check_slot::<B, Q, T>(backend, head, terms)
    }

    fn scores(params: &TableParams, rows: usize) -> TensorDesc {
        TensorDesc::new(params.logits(), [rows, params.vocab])
    }

    /// Not of scores wider than its rows: statistics read the rows as of the scores' type.
    fn check_statistics(params: &TableParams) -> Result<()> {
        if params.logits() == params.dtype {
            Ok(())
        } else {
            Err(Error::capability(HeadError::Statistics))
        }
    }

    fn scratch<T: Term<B>>(
        params: &TableParams,
        head: &TermSlot<&T::Record>,
        [rows, hidden]: [usize; 2],
    ) -> Result<usize> {
        head.map_or(Ok(0), |(record, at)| {
            let usage = TermUse {
                dtype: params.dtype,
                arithmetic: WeightArithmetic::Stored,
                at,
                inputs: hidden,
                outputs: params.vocab,
            };
            T::scratch(record, usage, rows)
        })
    }

    fn score<T: Term<B>>(
        backend: &B,
        batch: &mut B::Batch,
        params: &TableParams,
        (matrix, term): (&Arc<B::Matrix>, &TermSlot<&T::Record>),
        x: &B::Buffer,
        out: &mut B::Buffer,
    ) -> Result<()> {
        check_logits(params, term.is_some())?;
        if params.logits() == params.dtype {
            let stored = (params.dtype, WeightArithmetic::Stored);
            return product_with::<B, Q, T>(backend, batch, stored, matrix, *term, x, out);
        }
        let stored = WeightArithmetic::Stored;
        backend.matmul_wide(batch, params.dtype, stored, matrix, x, out)
    }
}

/// Its two halves, of one matrix where they are tied.
impl<B: Embedding<Q>, Q: QuantFormat, P: 'static, S: 'static> Ends<B, Q> for Table<P, S> {
    type Params = TableParams;
    type Weights = TableWeights<B::Matrix>;
    /// The head's: the embedding's rows take none yet, also where the head is the same table.
    type Terms<R: Send + Sync> = TermSlot<R>;
    type Picking = P;

    fn borrow<R: Send + Sync>(terms: &TermSlot<R>) -> TermSlot<&R> {
        borrow_slot(terms)
    }

    fn check_terms<T: Term<B>>(
        backend: &B,
        params: &TableParams,
        weights: &Self::Weights,
        terms: &TermSlot<T::Record>,
    ) -> Result<()> {
        <Self as Scores<B, Q>>::check_terms::<T>(backend, params, &weights.head, terms)
    }

    fn embed(
        backend: &B,
        batch: &mut B::Batch,
        params: &TableParams,
        weights: &Self::Weights,
        tokens: &B::Buffer,
        out: &mut B::Buffer,
    ) -> Result<()> {
        <Self as Embeds<B, Q>>::embed(backend, batch, params, &weights.embedding, tokens, out)
    }

    fn scores(params: &TableParams, rows: usize) -> TensorDesc {
        <Self as Scores<B, Q>>::scores(params, rows)
    }

    fn check_statistics(params: &TableParams) -> Result<()> {
        <Self as Scores<B, Q>>::check_statistics(params)
    }

    fn scratch<T: Term<B>>(
        params: &TableParams,
        head: &TermSlot<&T::Record>,
        shape: [usize; 2],
    ) -> Result<usize> {
        <Self as Scores<B, Q>>::scratch::<T>(params, head, shape)
    }

    fn score<T: Term<B>>(
        backend: &B,
        batch: &mut B::Batch,
        params: &TableParams,
        (weights, terms): (&Self::Weights, &TermSlot<&T::Record>),
        x: &B::Buffer,
        out: &mut B::Buffer,
    ) -> Result<()> {
        let head = (&weights.head, terms);
        <Self as Scores<B, Q>>::score::<T>(backend, batch, params, head, x, out)
    }
}

/// [`Ends`] that name their terms' slots, for term files.
pub trait EndsSlots<B: Backend, Q: QuantFormat>: Ends<B, Q> {
    /// Visits each of `terms`' slots that ends of `weights` have, by name.
    fn slots<R: Send + Sync>(
        weights: &Self::Weights,
        terms: &mut Self::Terms<R>,
        visit: &mut impl SlotVisit<R>,
    ) -> Result<()>;
}

impl<B: Embedding<Q>, Q: QuantFormat, P: 'static, S: 'static> EndsSlots<B, Q> for Table<P, S> {
    /// `head`.
    fn slots<R: Send + Sync>(
        _: &Self::Weights,
        terms: &mut TermSlot<R>,
        visit: &mut impl SlotVisit<R>,
    ) -> Result<()> {
        visit.slot(&["head"], terms)
    }
}

/// Fails unless a table head of `params` scores in its rows' type, or in `f32` without a term (`termed`).
pub fn check_logits(params: &TableParams, termed: bool) -> Result<()> {
    match params.logits() {
        logits if logits == params.dtype => Ok(()),
        DType::F32 if termed => Err(Error::capability(HeadError::Term)),
        DType::F32 => Ok(()),
        _ => Err(Error::capability(HeadError::ScoreType)),
    }
}
