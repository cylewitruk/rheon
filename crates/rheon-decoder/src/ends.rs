use std::{fmt, marker::PhantomData, sync::Arc};

use rheon_core::{
    Backend, CacheRows, DType, Error, QuantFormat, Result, TensorDesc, WeightArithmetic,
};
use rheon_layers::base::{
    CopyRows, Embedding, SlotVisit, Term, TermSlot, TermUse, borrow_slot, check_slot, product_with,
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

    /// `terms`, their records borrowed.
    fn borrow<R: Send + Sync>(terms: &Self::Terms<R>) -> Self::Terms<&R>;

    /// Fails unless each of `terms` fits its product in ends of `params` and `weights`.
    fn check_terms<T: Term<B>>(
        backend: &B,
        params: &Self::Params,
        weights: &Self::Weights,
        terms: &Self::Terms<T::Record>,
    ) -> Result<()>;

    /// Encodes the rows of `tokens`, which are `u32`.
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

    /// Encodes scores of rows, which are normed, with weights and terms `ends`.
    fn score<T: Term<B>>(
        backend: &B,
        batch: &mut B::Batch,
        params: &Self::Params,
        ends: (&Self::Weights, &Self::Terms<&T::Record>),
        x: &B::Buffer,
        out: &mut B::Buffer,
    ) -> Result<()>;

    /// Whether `backend` can pick some rows of `x`, rows `width` bytes wide, to score them alone. By default, as [`Whole`]: not.
    fn picks(backend: &B, width: usize) -> bool {
        Whole::picks(backend, width)
    }

    /// Encodes rows `rows` of `x`, which are `width` bytes wide, as the rows of `out`, in order.
    fn pick(
        backend: &B,
        batch: &mut B::Batch,
        x: &B::Buffer,
        rows: (usize, &[usize]),
        out: &mut B::Buffer,
    ) -> Result<()> {
        Whole::pick(backend, batch, x, rows, out)
    }
}

/// A matrix with a row for each token at either end, which may be one, that picks some rows of a step to score alone as `P` does,
/// and takes a chunk's rows for their statistics as `S` does.
#[derive(Clone, Copy, Debug)]
pub struct Table<P = Whole, S = AtOnce>(PhantomData<fn() -> (P, S)>);

/// How a [`Table`] picks some rows of a step to score alone, as [`Ends::picks`] and [`Ends::pick`] say.
pub trait Picking<B: Backend>: 'static {
    /// As [`Ends::picks`].
    fn picks(backend: &B, width: usize) -> bool;

    /// As [`Ends::pick`].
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

impl<B: Embedding<Q>, Q: QuantFormat, P: Picking<B>, S: 'static> Ends<B, Q> for Table<P, S> {
    type Params = TableParams;
    type Weights = TableWeights<B::Matrix>;
    /// The head's: the embedding's rows take none yet, also where the head is the same table.
    type Terms<R: Send + Sync> = TermSlot<R>;

    fn borrow<R: Send + Sync>(terms: &TermSlot<R>) -> TermSlot<&R> {
        borrow_slot(terms)
    }

    fn check_terms<T: Term<B>>(
        backend: &B,
        params: &TableParams,
        weights: &Self::Weights,
        terms: &TermSlot<T::Record>,
    ) -> Result<()> {
        check_logits(params, terms.is_some())?;
        check_slot::<B, Q, T>(backend, &weights.head, terms)
    }

    fn embed(
        backend: &B,
        batch: &mut B::Batch,
        params: &TableParams,
        weights: &Self::Weights,
        tokens: &B::Buffer,
        out: &mut B::Buffer,
    ) -> Result<()> {
        backend.embed(batch, params.dtype, &weights.embedding, tokens, out)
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
        (weights, head): (&Self::Weights, &TermSlot<&T::Record>),
        x: &B::Buffer,
        out: &mut B::Buffer,
    ) -> Result<()> {
        check_logits(params, head.is_some())?;
        if params.logits() == params.dtype {
            let stored = (params.dtype, WeightArithmetic::Stored);
            return product_with::<B, Q, T>(backend, batch, stored, &weights.head, *head, x, out);
        }
        let stored = WeightArithmetic::Stored;
        backend.matmul_wide(batch, params.dtype, stored, &weights.head, x, out)
    }

    fn picks(backend: &B, width: usize) -> bool {
        P::picks(backend, width)
    }

    fn pick(
        backend: &B,
        batch: &mut B::Batch,
        x: &B::Buffer,
        rows: (usize, &[usize]),
        out: &mut B::Buffer,
    ) -> Result<()> {
        P::pick(backend, batch, x, rows, out)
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

impl<B: Embedding<Q>, Q: QuantFormat, P: Picking<B>, S: 'static> EndsSlots<B, Q> for Table<P, S> {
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
