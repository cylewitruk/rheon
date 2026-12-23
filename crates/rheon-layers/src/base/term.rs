//! Terms: what a product takes beside its matrix, with parameters of its own, and adds to its output.

use std::convert::Infallible;

use rheon_core::{
    Backend, Batch as _, DType, DeviceBuffer as _, Error, QuantFormat, Result, TensorDesc,
    WeightArithmetic,
};

use crate::base::Linear;

/// Term placement and factor dimensions.
#[derive(Debug, thiserror::Error)]
pub enum TermError {
    /// The term dimensions disagree with its product.
    #[error("a term for [{outputs}, {inputs}] on a {shape:?} matrix")]
    Product {
        /// Output count.
        outputs: usize,
        /// Input count.
        inputs: usize,
        /// Requested shape.
        shape: [usize; 2],
    },
    /// The product cannot add terms before rounding.
    #[error("a term added inside its product's rounding")]
    BeforeRounding,
    /// The factor rank must be positive.
    #[error("a low-rank term of rank 0")]
    ZeroRank,
    /// The factor has an invalid shape.
    #[error("a term of {shape:?}")]
    Factor {
        /// Requested shape.
        shape: Vec<usize>,
    },
}

/// Where a term is added to its product's output: part of the product's arithmetic, which a model's contract sets.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum AddAt {
    /// After the base's rounding to the activation type, `T(base + term)`, which every backend can compose.
    #[default]
    Rounded,
    /// Before it, `T(Σ + term)`, which a backend does only with a kernel that adds to a product's sums
    /// ([`Linear::matmul_plus`]).
    Inside,
}

/// What a term is given of its product: the activations' type, the matrix's arithmetic, where the term is added, and the product's
/// widths, which its record must fit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TermUse {
    /// Activation type, `T`.
    pub dtype: DType,
    /// The weights the base product uses.
    pub arithmetic: WeightArithmetic,
    /// Where the term is added.
    pub at: AddAt,
    /// Values of a row the product reads.
    pub inputs: usize,
    /// Values of a row it writes.
    pub outputs: usize,
}

impl TermUse {
    /// Fails unless `matrix` is `[outputs, inputs]`.
    pub fn check<B: Linear<Q>, Q: QuantFormat>(
        &self,
        backend: &B,
        matrix: &B::Matrix,
    ) -> Result<()> {
        let shape = backend.shape(matrix);
        if shape == [self.outputs, self.inputs] {
            Ok(())
        } else {
            Err(Error::mismatch(TermError::Product {
                outputs: self.outputs,
                inputs: self.inputs,
                shape,
            }))
        }
    }

    /// The rows of `x` and of `out`, checked against the widths. Fails unless they hold the same number of rows, one at least.
    pub fn rows<B: Backend>(&self, x: &B::Buffer, out: &B::Buffer) -> Result<usize> {
        let rows = TensorDesc::count_rows(self.dtype, self.inputs, x.byte_len())?;
        TensorDesc::new(self.dtype, [rows, self.outputs]).check_bytes(out.byte_len())?;
        Ok(rows)
    }
}

/// What a product takes beside its matrix and its arithmetic: parameters of its own, and `y = base + t(x, base)`, added where
/// [`AddAt`] says. Which products have one, and its sizes, is a model's data: a product's term is an `Option` of its
/// [`Record`](Self::Record). A term runs what it does through backend families its impl bounds on, so a term from another crate
/// brings its own bounds.
pub trait Term<B: Backend>: Send + Sync + 'static {
    /// One product's term, as a model holds it.
    type Record: Send + Sync;

    /// Whether it reads the base output. A product with a bias then gives it the output without its bias.
    const READS_BASE: bool = false;

    /// Fails unless `record` fits a product of `shape`, `[outputs, inputs]`.
    fn fits(record: &Self::Record, shape: [usize; 2]) -> Result<()>;

    /// Bytes of its own buffers that a call holds beside its product's output, for the rows of a product that `usage` describes,
    /// until its batch runs; what a backend's families hold to run it is theirs. Fails if that is more than a number holds.
    fn scratch(record: &Self::Record, usage: TermUse, rows: usize) -> Result<usize>;

    /// Encodes `out = T(out + t(x, out))` for the rows of `x` and of `out`, where `out` holds the product's base output, rounded
    /// to the activation type: the term added after the base's rounding. Fails unless `record` fits `usage`'s widths.
    fn add(
        backend: &B,
        batch: &mut B::Batch,
        usage: TermUse,
        record: &Self::Record,
        x: &B::Buffer,
        out: &mut B::Buffer,
    ) -> Result<()>;

    /// Encodes the product of `matrix` and rows `x` with the term, into `out`, where `usage.at` says. By default after the base's
    /// rounding (the base, then [`add`](Self::add)); inside it is refused, and a term that a backend can add there overrides this.
    fn product<Q: QuantFormat>(
        backend: &B,
        batch: &mut B::Batch,
        usage: TermUse,
        matrix: &<B as Linear<Q>>::Matrix,
        record: &Self::Record,
        x: &B::Buffer,
        out: &mut B::Buffer,
    ) -> Result<()>
    where
        B: Linear<Q>,
    {
        rounded::<B, Q, Self>(backend, batch, usage, matrix, record, x, out)
    }

    /// Encodes a group of products of rows `x`, each with its term in `terms` added after the base's rounding, unbiased and not
    /// reading its base output, into `outs`: `bases` encodes their base products, then the terms are added together, each keeping
    /// what its backward reads where `terms` asks. Declines by default, encoding nothing and not calling `bases`: the caller then
    /// runs each product alone. Gives what each term kept, or none if it declined.
    fn group(
        _: &B,
        _: &mut B::Batch,
        _: &B::Buffer,
        _: &[GroupTerm<'_, Self::Record>],
        _: &mut [&mut B::Buffer],
        _: impl FnOnce(&mut B::Batch, &mut [&mut B::Buffer]) -> Result<()>,
    ) -> Result<Option<Vec<Option<B::Buffer>>>> {
        Ok(None)
    }
}

/// A term of a group on one input, as [`Term::group`] takes it: what it is given of its product, its record, and whether it keeps
/// what its backward reads.
#[derive(Debug)]
pub struct GroupTerm<'a, R> {
    /// What it is given of its product.
    pub usage: TermUse,
    /// Its record.
    pub record: &'a R,
    /// Whether it keeps what its backward reads.
    pub keep: bool,
}

impl<R> Clone for GroupTerm<'_, R> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<R> Copy for GroupTerm<'_, R> {}

/// The product of `matrix` and rows `x` with term `T` added after the base's rounding: the base, then [`Term::add`]. Fails for a
/// term added inside the rounding.
pub fn rounded<B: Linear<Q>, Q: QuantFormat, T: Term<B> + ?Sized>(
    backend: &B,
    batch: &mut B::Batch,
    usage: TermUse,
    matrix: &B::Matrix,
    record: &T::Record,
    x: &B::Buffer,
    out: &mut B::Buffer,
) -> Result<()> {
    if usage.at != AddAt::Rounded {
        return Err(Error::capability(TermError::BeforeRounding));
    }
    usage.check::<B, Q>(backend, matrix)?;
    backend.matmul(batch, usage.dtype, usage.arithmetic, matrix, x, out)?;
    T::add(backend, batch, usage, record, x, out)
}

/// A term that gives each row alone: the same bytes of a row, of its base output (or sums, inside the rounding), record and
/// arithmetic give the same bytes, whatever the call's width. It says nothing of the base product's own rows.
#[diagnostic::on_unimplemented(
    message = "`{Self}` may not give each row alone on `{B}`",
    label = "this doesn't implement `ExactTerm<{B}>`"
)]
pub trait ExactTerm<B: Backend>: Term<B> {}

/// A product's term, if it has one, and where it is added.
pub type TermSlot<R> = Option<(R, AddAt)>;

/// `slot`, its record borrowed.
pub fn borrow_slot<R>(slot: &TermSlot<R>) -> TermSlot<&R> {
    slot.as_ref().map(|(record, at)| (record, *at))
}

/// Fails unless the term in `slot`, if any, fits `matrix`.
pub fn check_slot<B: Linear<Q>, Q: QuantFormat, T: Term<B>>(
    backend: &B,
    matrix: &B::Matrix,
    slot: &TermSlot<T::Record>,
) -> Result<()> {
    slot.as_ref()
        .map_or(Ok(()), |(record, _)| T::fits(record, backend.shape(matrix)))
}

/// What a term in `slot` is given of a product of `matrix` on activations of `dtype`, with `arithmetic`.
pub fn slot_use<B: Linear<Q>, Q: QuantFormat, R>(
    backend: &B,
    (dtype, arithmetic): (DType, WeightArithmetic),
    matrix: &B::Matrix,
    slot: &TermSlot<R>,
) -> TermUse {
    let [outputs, inputs] = backend.shape(matrix);
    TermUse {
        dtype,
        arithmetic,
        at: slot.as_ref().map_or(AddAt::Rounded, |(_, at)| *at),
        inputs,
        outputs,
    }
}

/// Encodes the product of `matrix` and rows `x`, into `out`, with the term in `slot`, if any.
pub fn product_with<B: Linear<Q>, Q: QuantFormat, T: Term<B>>(
    backend: &B,
    batch: &mut B::Batch,
    (dtype, arithmetic): (DType, WeightArithmetic),
    matrix: &B::Matrix,
    slot: TermSlot<&T::Record>,
    x: &B::Buffer,
    out: &mut B::Buffer,
) -> Result<()> {
    let Some((record, _)) = slot else {
        return backend.matmul(batch, dtype, arithmetic, matrix, x, out);
    };
    let usage = slot_use::<B, Q, _>(backend, (dtype, arithmetic), matrix, &slot);
    batch.atomically(|batch| T::product::<Q>(backend, batch, usage, matrix, record, x, out))
}

/// No term: its record can't be made, so a product never has one.
#[derive(Clone, Copy, Debug)]
pub enum NoTerm {}

impl<B: Backend> Term<B> for NoTerm {
    type Record = Infallible;

    fn fits(record: &Infallible, _: [usize; 2]) -> Result<()> {
        match *record {}
    }

    fn scratch(record: &Infallible, _: TermUse, _: usize) -> Result<usize> {
        match *record {}
    }

    fn add(
        _: &B,
        _: &mut B::Batch,
        _: TermUse,
        record: &Infallible,
        _: &B::Buffer,
        _: &mut B::Buffer,
    ) -> Result<()> {
        match *record {}
    }
}

impl<B: Backend> ExactTerm<B> for NoTerm {}

/// Products of rows with two low-rank factors.
pub trait LowRankProduct: Backend {
    /// Encodes `t = ((x · aᵀ) · bᵀ) · scale` for each row of `x`, of type `dtype`, into `out`, `f32`: `factors` are `a`,
    /// `[rank, inputs]`, and `b`, `[outputs, rank]`, both `f32`. Every sum runs over its terms in order, in `f32`, and each row's
    /// bytes are its own, whatever the call's width.
    fn low_rank(
        &self,
        batch: &mut Self::Batch,
        dtype: DType,
        x: &Self::Buffer,
        factors: [&Self::Buffer; 2],
        rank_and_scale: (usize, f32),
        out: &mut Self::Buffer,
    ) -> Result<()>;
}

/// Low-rank products in two halves, the first of several terms' `A`s in one pass over their rows.
pub trait LowRankStacked: LowRankProduct {
    /// Encodes `h = x · aᵀ` for each row of `x`, of type `dtype`, and each of `factors`, an `a`, `[rank, inputs]`, `f32`, with its
    /// rank, into the matching one of `outs`, `f32`, `[rows, rank]`. Each sum runs over its terms in order, in `f32`, as
    /// [`low_rank`](LowRankProduct::low_rank) makes it, each row's bytes its own, however many `a`s a call takes.
    fn low_rank_down(
        &self,
        batch: &mut Self::Batch,
        dtype: DType,
        x: &Self::Buffer,
        factors: &[(&Self::Buffer, usize)],
        outs: &mut [&mut Self::Buffer],
    ) -> Result<()>;

    /// Encodes `t = (h · bᵀ) · scale` for each row of `h`, `f32`, `[rows, rank]`, into `out`, `f32`: `b` is `[outputs, rank]`,
    /// `f32`. Of [`low_rank_down`](Self::low_rank_down)'s `h`, it is [`low_rank`](LowRankProduct::low_rank)'s bytes.
    fn low_rank_up(
        &self,
        batch: &mut Self::Batch,
        h: &Self::Buffer,
        b: &Self::Buffer,
        rank_and_scale: (usize, f32),
        out: &mut Self::Buffer,
    ) -> Result<()>;
}

/// The addition of a term to a product's output.
pub trait AddTerm: Backend {
    /// Encodes `out = T(out + term)` for each value of `out`, of type `dtype`, and of `term`, `f32`. A term's zero is added as
    /// `−0.0`, which leaves the value's bits as they are, both zeros included, for every value but a NaN.
    fn add_term(
        &self,
        batch: &mut Self::Batch,
        dtype: DType,
        term: &Self::Buffer,
        out: &mut Self::Buffer,
    ) -> Result<()>;
}

/// LoRA: `((x · Aᵀ) · Bᵀ) · scale`, in `f32`, reading only `x`, as PEFT's. With `B` zero, and `x · Aᵀ` and the scale finite, it
/// adds zero.
#[derive(Clone, Copy, Debug)]
pub struct LowRank;

/// A [`LowRank`] term of one product.
#[derive(Debug)]
pub struct LowRankRecord<B: Backend> {
    /// `A`, `f32`, `[rank, inputs]`.
    pub a: B::Buffer,
    /// `B`, `f32`, `[outputs, rank]`.
    pub b: B::Buffer,
    /// Its rank.
    pub rank: usize,
    /// What its product is scaled by, as the method sets it: `alpha / rank` for LoRA.
    pub scale: f32,
}

impl<B: Backend> LowRankRecord<B> {
    /// Its rank, and the inputs and outputs of its product, as its factors' sizes give them. Fails for rank 0, or factors of sizes
    /// no product has.
    pub fn sizes(&self) -> Result<[usize; 3]> {
        if self.rank == 0 {
            return Err(Error::mismatch(TermError::ZeroRank));
        }
        let width = |len: usize| TensorDesc::count_rows(DType::F32, self.rank, len);
        Ok([
            self.rank,
            width(self.a.byte_len())?,
            width(self.b.byte_len())?,
        ])
    }

    /// Fails unless its factors fit a product of `shape`, `[outputs, inputs]`, with a rank of one at least.
    fn fits(&self, [outputs, inputs]: [usize; 2]) -> Result<()> {
        if self.rank == 0 {
            return Err(Error::mismatch(TermError::ZeroRank));
        }
        let factor = |len: usize, [rows, cols]: [usize; 2]| {
            TensorDesc::new(DType::F32, [rows, cols]).check_bytes(len)
        };
        factor(self.a.byte_len(), [self.rank, inputs])?;
        factor(self.b.byte_len(), [outputs, self.rank])
    }
}

impl<B: LowRankProduct> LowRankRecord<B> {
    /// Its `f32` output for rows `x` of a product that `usage` describes, writing `out`. Fails unless its factors fit the product's
    /// widths.
    fn term(
        &self,
        backend: &B,
        batch: &mut B::Batch,
        usage: TermUse,
        [x, out]: [&B::Buffer; 2],
    ) -> Result<B::Buffer> {
        let rows = usage.rows::<B>(x, out)?;
        self.fits([usage.outputs, usage.inputs])?;
        let desc = TensorDesc::new(DType::F32, [rows, usage.outputs]);
        let mut term = backend.alloc_unset(&desc)?;
        let factors = [&self.a, &self.b];
        let rank_and_scale = (self.rank, self.scale);
        backend.low_rank(batch, usage.dtype, x, factors, rank_and_scale, &mut term)?;
        Ok(term)
    }
}

impl<B: LowRankProduct + AddTerm> Term<B> for LowRank {
    type Record = LowRankRecord<B>;

    fn fits(record: &LowRankRecord<B>, shape: [usize; 2]) -> Result<()> {
        record.fits(shape)
    }

    /// The term, `f32`, `[rows, outputs]`.
    fn scratch(_: &LowRankRecord<B>, usage: TermUse, rows: usize) -> Result<usize> {
        let desc = TensorDesc::new(DType::F32, [rows, usage.outputs]);
        (desc.checked_byte_len()).ok_or_else(|| {
            Error::mismatch(TermError::Factor {
                shape: desc.shape.clone(),
            })
        })
    }

    fn add(
        backend: &B,
        batch: &mut B::Batch,
        usage: TermUse,
        record: &LowRankRecord<B>,
        x: &B::Buffer,
        out: &mut B::Buffer,
    ) -> Result<()> {
        let term = record.term(backend, batch, usage, [x, out])?;
        backend.add_term(batch, usage.dtype, &term, out)
    }

    /// Inside the base's rounding through [`Linear::matmul_plus`], where the backend has it.
    fn product<Q: QuantFormat>(
        backend: &B,
        batch: &mut B::Batch,
        usage: TermUse,
        matrix: &<B as Linear<Q>>::Matrix,
        record: &LowRankRecord<B>,
        x: &B::Buffer,
        out: &mut B::Buffer,
    ) -> Result<()>
    where
        B: Linear<Q>,
    {
        if usage.at == AddAt::Rounded {
            return rounded::<B, Q, Self>(backend, batch, usage, matrix, record, x, out);
        }
        usage.check::<B, Q>(backend, matrix)?;
        let term = record.term(backend, batch, usage, [x, out])?;
        let (dtype, arithmetic) = (usage.dtype, usage.arithmetic);
        backend.matmul_plus(batch, dtype, arithmetic, matrix, [x, &term], out)
    }
}

/// Each row's low-rank product and addition are its own, as [`LowRankProduct`] and [`AddTerm`] promise.
impl<B: LowRankProduct + AddTerm> ExactTerm<B> for LowRank {}
