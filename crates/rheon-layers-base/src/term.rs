//! Terms: what a product takes beside its matrix, with parameters of its own, and adds to its output.

use std::convert::Infallible;

use rheon_core::{
    Backend, DType, DeviceBuffer as _, Error, QuantFormat, Result, TensorDesc, WeightArithmetic,
};

use crate::Linear;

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
            Err(Error::Shape(format!(
                "a term for [{}, {}] on a {shape:?} matrix",
                self.outputs, self.inputs
            )))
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
}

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
        return Err(Error::Unsupported(
            "a term added inside its product's rounding",
        ));
    }
    usage.check::<B, Q>(backend, matrix)?;
    backend.matmul(batch, usage.dtype, usage.arithmetic, matrix, x, out)?;
    T::add(backend, batch, usage, record, x, out)
}

/// No term: its record can't be made, so a product never has one.
#[derive(Clone, Copy, Debug)]
pub enum NoTerm {}

impl<B: Backend> Term<B> for NoTerm {
    type Record = Infallible;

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

/// Products of rows with two low-rank factors.
pub trait LowRankProduct: Backend {
    /// Encodes `t = ((x · aᵀ) · bᵀ) · scale` for each row of `x`, of type `dtype`, into `out`, `f32`: `factors` are `a`,
    /// `[rank, inputs]`, and `b`, `[outputs, rank]`, both `f32`. Every sum runs over its terms in order, in `f32`.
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
        let factor = |len: usize, [rows, cols]: [usize; 2]| {
            TensorDesc::new(DType::F32, [rows, cols]).check_bytes(len)
        };
        factor(self.a.byte_len(), [self.rank, usage.inputs])?;
        factor(self.b.byte_len(), [usage.outputs, self.rank])?;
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
