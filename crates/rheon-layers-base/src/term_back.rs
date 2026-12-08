//! Terms' backwards: their parameters' gradients, their share of a product's input gradient, and what a term that reads the base
//! output gives that output's gradient.

use std::convert::Infallible;

use rheon_core::{
    Backend, Batch as _, DType, DeviceBuffer as _, Error, QuantFormat, Result, TensorDesc,
    WeightArithmetic,
};

use crate::{
    AddGradient, AddTerm, Contribution, Linear, LinearBack, LinearGrad, LowRank, LowRankProduct,
    LowRankRecord, NoTerm, Running, Term, TermSlot, TermUse, slot_use,
};

/// What a term's backward reads of its product's rows.
#[derive(Debug)]
pub struct TermRows<'a, B: Backend> {
    /// The forward's input rows, of the activation type.
    pub x: &'a B::Buffer,
    /// The base output the forward gave the term, before the term was added, of the activation type: given to a term that
    /// [reads it](Term::READS_BASE), and only to one.
    pub base: Option<&'a B::Buffer>,
    /// The gradient of the product's output, `f32`.
    pub dy: &'a B::Buffer,
}

impl<B: Backend> TermRows<'_, B> {
    /// How many rows they hold, checked against the widths of a product that `usage` describes. Fails unless `x`, `dy` and the
    /// base output, if given, hold the same number of rows, one at least.
    pub fn count(&self, usage: TermUse) -> Result<usize> {
        let rows = TensorDesc::count_rows(usage.dtype, usage.inputs, self.x.byte_len())?;
        TensorDesc::new(DType::F32, [rows, usage.outputs]).check_bytes(self.dy.byte_len())?;
        if let Some(base) = self.base {
            TensorDesc::new(usage.dtype, [rows, usage.outputs]).check_bytes(base.byte_len())?;
        }
        Ok(rows)
    }
}

impl<B: Backend> Clone for TermRows<'_, B> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<B: Backend> Copy for TermRows<'_, B> {}

/// What a term's backward is asked for, each apart.
#[derive(Debug)]
pub struct TermGrads<'a, B: Backend, G> {
    /// Its parameters' gradients, added to this gradient in progress.
    pub params: Option<&'a mut G>,
    /// Its share of the product's input gradient.
    pub dx: Option<Contribution<'a, B>>,
    /// What it gives the base output's gradient, `(∂t/∂base)ᵀ · dy`, `f32`, written: only of a term that reads the base output.
    pub dbase: Option<&'a mut B::Buffer>,
}

/// The backward of a [`Term`]: a capability of its own, so that a backend without it still runs a model with terms.
///
/// ```compile_fail
/// use rheon_core::Backend;
/// use rheon_layers_base::{Term, TermBack};
///
/// fn backward<B: Backend, T: TermBack<B>>() {}
/// // A term's forward isn't its backward.
/// fn forward_only<B: Backend, T: Term<B>>() {
///     backward::<B, T>();
/// }
/// ```
///
/// A backend without [`LowRankBack`] still runs a product with a [`LowRank`] term:
///
/// ```
/// use rheon_core::{Backend, DType, Dense, Result, WeightArithmetic};
/// use rheon_layers_base::{AddTerm, Linear, LowRank, LowRankProduct, LowRankRecord, product_with};
///
/// fn forward<B: Linear<Dense> + LowRankProduct + AddTerm>(
///     backend: &B,
///     batch: &mut B::Batch,
///     matrix: &B::Matrix,
///     record: &LowRankRecord<B>,
///     x: &B::Buffer,
///     out: &mut B::Buffer,
/// ) -> Result<()> {
///     let slot = Some((record, Default::default()));
///     let types = (DType::F32, WeightArithmetic::Stored);
///     product_with::<B, Dense, LowRank>(backend, batch, types, matrix, slot, x, out)
/// }
/// ```
#[diagnostic::on_unimplemented(
    message = "`{Self}` has no backward on `{B}`",
    label = "a term that trains needs `TermBack<{B}>`"
)]
pub trait TermBack<B: Backend>: Term<B> {
    /// A record's gradient in progress: what its sums need across calls.
    type Grads: Send;

    /// A record's gradient over one use and chunk: each of its parameters' partials, `f32`, which the record's owner adds in
    /// canonical order.
    type Gradient: Send;

    /// A gradient in progress for `record`, with no rows yet.
    fn grads(backend: &B, record: &Self::Record) -> Result<Self::Grads>;

    /// Encodes the term's backward for `rows` of a product that `usage` describes, wherever the term was added (its rounding is passed
    /// through), giving what `asked` asks for: its parameters' gradients of the rows, added to a gradient in progress after the rows
    /// it holds; its share of the product's input gradient; and, for a term that [reads the base output](Term::READS_BASE), what it
    /// gives that output's gradient. Fails unless `record` fits `usage`, unless `rows.base` is given exactly when the term reads the
    /// base output, and if `asked.dbase` is given for one that doesn't.
    fn back(
        backend: &B,
        batch: &mut B::Batch,
        usage: TermUse,
        record: &Self::Record,
        rows: TermRows<'_, B>,
        asked: TermGrads<'_, B, Self::Grads>,
    ) -> Result<()>;

    /// Encodes the end of `grads`, and gives the record's gradient.
    fn finish(backend: &B, batch: &mut B::Batch, grads: Self::Grads) -> Result<Self::Gradient>;
}

/// Fails unless `rows` hold a base output exactly when term `T` reads it, and `dbase` is asked for only of a term that does.
pub fn check_base<B: Backend, T: Term<B> + ?Sized>(
    rows: &TermRows<'_, B>,
    dbase: bool,
) -> Result<()> {
    let base = rows.base.is_some();
    if base == T::READS_BASE && (T::READS_BASE || !dbase) {
        Ok(())
    } else {
        Err(Error::InvalidConfig(format!(
            "a term's backward given a base output ({base}) or asked for its gradient ({dbase}), reading it: {}",
            T::READS_BASE
        )))
    }
}

/// The gradients of low-rank products.
pub trait LowRankBack: LowRankProduct {
    /// Encodes, for each row of the forward's `x`, of type `dtype`, and of `dy`, `f32`, what `outs` asks for: `h = x · aᵀ`, as
    /// [`low_rank`](LowRankProduct::low_rank) makes it, `g = dy · scale` and `dh = g · b`, for its factors' gradients, each written
    /// into its own buffer, `f32`; and `dx = dh · a`, as a contribution. `factors` are `a`, `[rank, inputs]`, and `b`, `[outputs, rank]`, both
    /// `f32`. Every sum runs over its terms in order, in `f32`, and each row's bytes are its own, whatever the call's width.
    fn low_rank_back(
        &self,
        batch: &mut Self::Batch,
        dtype: DType,
        x_and_dy: [&Self::Buffer; 2],
        factors: [&Self::Buffer; 2],
        rank_and_scale: (usize, f32),
        outs: LowRankOuts<'_, Self>,
    ) -> Result<()>;
}

/// What [`LowRankBack::low_rank_back`] is asked to write, each apart.
#[derive(Debug)]
pub struct LowRankOuts<'a, B: Backend> {
    /// `h`, `[rows, rank]`, `g`, `[rows, outputs]`, and `dh`, `[rows, rank]`, all `f32`.
    pub folds: Option<[&'a mut B::Buffer; 3]>,
    /// `dh · a`.
    pub dx: Option<Contribution<'a, B>>,
}

/// A [`LowRank`] record's gradient in progress: its factors', each a matrix's, and the sizes of the record it was made for.
#[derive(Debug)]
pub struct LowRankGrads<F> {
    a: F,
    b: F,
    sizes: [usize; 3],
}

/// A [`LowRank`] record's gradient.
#[derive(Debug)]
pub struct LowRankGradient<B: Backend> {
    /// `A`'s, `f32`, `[rank, inputs]`.
    pub a: B::Buffer,
    /// `B`'s, `f32`, `[outputs, rank]`.
    pub b: B::Buffer,
}

/// LoRA's backward as autograd makes it of PEFT's forward: `dB = Σ gᵀ · h` and `dA = Σ dhᵀ · x`, each summed over rows in order across
/// calls by [`LinearGrad`]'s fold, as a matrix's gradient is.
impl<B> TermBack<B> for LowRank
where
    B: LowRankBack + AddTerm + LinearGrad<Running>,
{
    type Grads = LowRankGrads<<B as LinearGrad<Running>>::Fold>;
    type Gradient = LowRankGradient<B>;

    fn grads(backend: &B, record: &LowRankRecord<B>) -> Result<Self::Grads> {
        let [rank, inputs, outputs] = record.sizes()?;
        Ok(LowRankGrads {
            a: backend.fold(rank, inputs)?,
            b: backend.fold(outputs, rank)?,
            sizes: [rank, inputs, outputs],
        })
    }

    fn back(
        backend: &B,
        batch: &mut B::Batch,
        usage: TermUse,
        record: &LowRankRecord<B>,
        rows: TermRows<'_, B>,
        asked: TermGrads<'_, B, Self::Grads>,
    ) -> Result<()> {
        check_base::<B, Self>(&rows, asked.dbase.is_some())?;
        Self::fits(record, [usage.outputs, usage.inputs])?;
        let count = rows.count(usage)?;
        let TermGrads { params, dx, .. } = asked;
        if let Some(grads) = &params {
            let sizes = record.sizes()?;
            if grads.sizes != sizes {
                return Err(Error::Shape(format!(
                    "a low-rank gradient of {:?} for a record of {sizes:?}",
                    grads.sizes
                )));
            }
        }
        if params.is_none() && dx.is_none() {
            return Ok(());
        }
        let rank = record.rank;
        let alloc =
            |width: usize| backend.alloc_unset(&TensorDesc::new(DType::F32, [count, width]));
        let mut folds = match params {
            Some(_) => Some([alloc(rank)?, alloc(usage.outputs)?, alloc(rank)?]),
            None => None,
        };
        batch.atomically(|batch| {
            let outs = LowRankOuts {
                folds: folds.as_mut().map(|[h, g, dh]| [h, g, dh]),
                dx,
            };
            let (inputs, factors) = ([rows.x, rows.dy], [&record.a, &record.b]);
            let rank_and_scale = (rank, record.scale);
            backend.low_rank_back(batch, usage.dtype, inputs, factors, rank_and_scale, outs)?;
            let (Some(grads), Some([h, g, dh])) = (params, folds.as_ref()) else {
                return Ok(());
            };
            backend.linear_grad(batch, DType::F32, h, g, &mut grads.b)?;
            backend.linear_grad(batch, usage.dtype, rows.x, dh, &mut grads.a)
        })
    }

    fn finish(backend: &B, batch: &mut B::Batch, grads: Self::Grads) -> Result<LowRankGradient<B>> {
        batch.atomically(|batch| {
            Ok(LowRankGradient {
                a: backend.finish(batch, grads.a)?,
                b: backend.finish(batch, grads.b)?,
            })
        })
    }
}

/// No term has no backward to run.
impl<B: Backend> TermBack<B> for NoTerm {
    type Grads = Infallible;
    type Gradient = Infallible;

    fn grads(_: &B, record: &Infallible) -> Result<Infallible> {
        match *record {}
    }

    fn back(
        _: &B,
        _: &mut B::Batch,
        _: TermUse,
        record: &Infallible,
        _: TermRows<'_, B>,
        _: TermGrads<'_, B, Infallible>,
    ) -> Result<()> {
        match *record {}
    }

    fn finish(_: &B, _: &mut B::Batch, grads: Infallible) -> Result<Infallible> {
        match grads {}
    }
}

/// Encodes the backward of the product of `matrix` with the term in `slot`, if any, for the forward's rows `x`, the base output it
/// gave a term that reads it, and `dy`, the product's output gradient, `f32`: the term's parameters' gradients added to its gradient
/// in progress, if asked for, and the input gradient, if asked for, made whole in `f32` and then given as one contribution. A term
/// that reads the base output gives its base gradient first (with its parameters'), `dy` is added to it, and the base product's input
/// gradient is made from that sum; then the term's share is added.
pub fn product_back_with<B, Q, T>(
    backend: &B,
    batch: &mut B::Batch,
    (dtype, arithmetic): (DType, WeightArithmetic),
    matrix: &<B as Linear<Q>>::Matrix,
    slot: TermSlot<(&T::Record, Option<&mut T::Grads>)>,
    rows: TermRows<'_, B>,
    dx: Option<Contribution<'_, B>>,
) -> Result<()>
where
    B: LinearBack<Q> + AddGradient,
    Q: QuantFormat,
    T: TermBack<B>,
{
    let Some(((record, params), at)) = slot else {
        return dx.map_or(Ok(()), |dx| {
            backend.linear_back(batch, dtype, arithmetic, matrix, rows.dy, dx)
        });
    };
    let usage = slot_use::<B, Q, _>(backend, (dtype, arithmetic), matrix, &Some(((), at)));
    usage.check::<B, Q>(backend, matrix)?;
    let count = rows.count(usage)?;
    let Some(Contribution { out, add }) = dx else {
        let asked = TermGrads {
            params,
            dx: None,
            dbase: None,
        };
        return batch.atomically(|batch| T::back(backend, batch, usage, record, rows, asked));
    };
    let alloc = |width: usize| backend.alloc_unset(&TensorDesc::new(DType::F32, [count, width]));
    let mut whole = if add {
        Some(alloc(usage.inputs)?)
    } else {
        None
    };
    let mut dbase = if T::READS_BASE {
        Some(alloc(usage.outputs)?)
    } else {
        None
    };
    batch.atomically(|batch| {
        let made = whole.as_mut().unwrap_or(&mut *out);
        let mut params = params;
        let base = match dbase.as_mut() {
            Some(dbase) => {
                let asked = TermGrads {
                    params: params.take(),
                    dx: None,
                    dbase: Some(&mut *dbase),
                };
                T::back(backend, batch, usage, record, rows, asked)?;
                backend.add_gradient(batch, rows.dy, dbase)?;
                &*dbase
            }
            None => rows.dy,
        };
        let written = Contribution::written(&mut *made);
        backend.linear_back(batch, dtype, arithmetic, matrix, base, written)?;
        let asked = TermGrads {
            params,
            dx: Some(Contribution::added(made)),
            dbase: None,
        };
        T::back(backend, batch, usage, record, rows, asked)?;
        match whole.as_ref() {
            Some(whole) => backend.add_gradient(batch, whole, out),
            None => Ok(()),
        }
    })
}
