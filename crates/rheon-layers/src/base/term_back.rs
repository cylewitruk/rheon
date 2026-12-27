//! Terms' backwards: their parameters' gradients, their share of a product's input gradient, and what a term that reads the base
//! output gives that output's gradient.

use std::{convert::Infallible, fmt};

use rheon_core::{
    Backend, Batch as _, DType, DeviceBuffer as _, Error, QuantFormat, Result, TensorDesc,
    WeightArithmetic,
};

use crate::base::{
    AddAt, AddGradient, AddTerm, BiasedLinear, Contribution, ExactTerm, Linear, LinearBack,
    LinearGrad, LowRank, LowRankProduct, LowRankRecord, NoTerm, Product, ProductError, Running,
    Term, TermSlot, TermUse, rounded, slot_use,
};

/// Base outputs, gradients and factors required for a term backward.
#[derive(Debug, thiserror::Error)]
pub enum TermBackError {
    /// The base output or its gradient conflicts with the term contract.
    #[error(
        "a term's backward given a base output ({base}) or asked for its gradient ({dbase}), reading it: {reads}"
    )]
    Base {
        /// Whether the base output was supplied.
        base: bool,
        /// Whether a base gradient was requested.
        dbase: bool,
        /// Whether the term reads its base output.
        reads: bool,
    },
    /// The backward size overflows.
    #[error("a low-rank backward of {rows} rows")]
    Rows {
        /// Number of rows.
        rows: usize,
    },
    /// The gradient dimensions differ from the record.
    #[error("a low-rank gradient of {actual:?} for a record of {sizes:?}")]
    Gradient {
        /// Observed value.
        actual: [usize; 3],
        /// Operand dimensions.
        sizes: [usize; 3],
    },
    /// A required intermediate was not saved.
    #[error("missing low-rank intermediate")]
    MissingHidden,
    /// A low-rank term requires two factors.
    #[error("{count} factors for a two-factor term")]
    Factors {
        /// Number of entries.
        count: usize,
    },
    /// The rebuilt factors differ in size.
    #[error("low-rank factors of {sizes:?} for a term of {old:?}")]
    Rebuilt {
        /// Operand dimensions.
        sizes: [usize; 3],
        /// Original dimensions.
        old: [usize; 3],
    },
    /// A product gradient differs from the weight shape.
    #[error("the gradient of a {sizes:?} matrix for a {shape:?} one")]
    Matrix {
        /// Operand dimensions.
        sizes: [usize; 2],
        /// Requested shape.
        shape: [usize; 2],
    },
    /// The biased product does not support this term placement.
    #[error("a term on a biased product added inside its rounding, or that reads its base output")]
    Biased,
    /// The gradient has no matching term.
    #[error("a term's gradient without its term, or of another place")]
    MissingTerm,
}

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
    /// What the term's forward kept for its backward, if it kept anything ([`StacksTerms`](crate::base::StacksTerms)).
    pub kept: Option<&'a B::Buffer>,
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

/// What a call of a term's backward is asked for, as [`TermGrads`] asks it: for rooms.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TermAsked {
    /// Its parameters' gradients.
    pub params: bool,
    /// Its share of the input gradient, if it is asked for: added to what is there if `true`, else written.
    pub dx: Option<bool>,
    /// The base output's gradient.
    pub dbase: bool,
}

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
/// use rheon_layers::base::{Term, TermBack};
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
/// use rheon_layers::base::{AddTerm, Linear, LowRank, LowRankProduct, LowRankRecord, product_with};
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
    /// A record's gradient in progress: what its sums need across calls. A part's terms hold them as they hold records.
    type Grads: Send + Sync;

    /// A record's gradient over one use and chunk: each of its parameters' partials, `f32`, which the record's owner adds in
    /// canonical order.
    type Gradient: Send;

    /// A gradient in progress for `record`, with no rows yet.
    fn grads(backend: &B, record: &Self::Record) -> Result<Self::Grads>;

    /// Bytes of its own buffers that a call of [`back`](Self::back) asked `asked` holds beside its operands, for the rows of a
    /// product that `usage` describes, until its batch runs. Fails if that is more than a number holds.
    fn scratch_back(
        record: &Self::Record,
        usage: TermUse,
        rows: usize,
        asked: TermAsked,
    ) -> Result<usize>;

    /// Encodes the product of `matrix` and rows `x` with the term into `out` again, as [`Term::product`] made it, for its
    /// backward, and gives the base output it read, if it [reads one](Term::READS_BASE): from what its forward `kept`, where it
    /// kept anything and can. By default a term that doesn't read its base runs `product`; one that does runs the base product into
    /// new memory and again into `out`, then [`Term::add`], as [`rounded`] makes it, and refuses a term added inside the rounding.
    /// A term that overrides `product` overrides this with it.
    fn again<Q: QuantFormat>(
        backend: &B,
        batch: &mut B::Batch,
        usage: TermUse,
        matrix: &<B as Linear<Q>>::Matrix,
        record: &Self::Record,
        (x, _kept): (&B::Buffer, Option<&B::Buffer>),
        out: &mut B::Buffer,
    ) -> Result<Option<B::Buffer>>
    where
        B: Linear<Q>,
    {
        if !Self::READS_BASE {
            return Self::product::<Q>(backend, batch, usage, matrix, record, x, out)
                .map(|()| None);
        }
        let rows = usage.rows::<B>(x, out)?;
        let mut base = backend.alloc_unset(&TensorDesc::new(usage.dtype, [rows, usage.outputs]))?;
        batch.atomically(|batch| {
            rounded::<B, Q, Self>(backend, batch, usage, matrix, record, x, out)?;
            backend.matmul(batch, usage.dtype, usage.arithmetic, matrix, x, &mut base)
        })?;
        Ok(Some(base))
    }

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

    /// `record`'s trainable tensors, `f32`: none where its parameters aren't buffers, which leaves it nothing to step.
    fn params(record: &Self::Record) -> Vec<&B::Buffer>;

    /// The tensors of `gradient`, given away, in the order of its record's [`params`](Self::params).
    fn gradients(gradient: Self::Gradient) -> Vec<B::Buffer>;

    /// `record` rebuilt with new tensors `params`, in the order of [`params`](Self::params). Fails unless they fit it.
    fn rebuilt(record: &Self::Record, params: Vec<B::Buffer>) -> Result<Self::Record>;

    /// Fails unless `record` fits every product that `old` fits.
    fn fits_as(record: &Self::Record, old: &Self::Record) -> Result<()>;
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
        Err(Error::contract(TermBackError::Base {
            base,
            dbase,
            reads: T::READS_BASE,
        }))
    }
}

/// The gradients of low-rank products.
pub trait LowRankBack: LowRankProduct {
    /// Encodes, for each row of the forward's `x`, of type `dtype`, and of `dy`, `f32`, what `outs` asks for: `h = x · aᵀ`, as
    /// [`low_rank`](LowRankProduct::low_rank) makes it, `g = dy · scale` and `dh = g · b`, for its factors' gradients, each written
    /// into its own buffer, `f32`; and `dx = dh · a`, as a contribution. `x` is read only for `h`. `factors` are `a`, `[rank, inputs]`, and `b`, `[outputs, rank]`, both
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
    /// `h`, `[rows, rank]`, `f32`: none where the forward kept it.
    pub h: Option<&'a mut B::Buffer>,
    /// `g`, `[rows, outputs]`, and `dh`, `[rows, rank]`, both `f32`.
    pub folds: Option<[&'a mut B::Buffer; 2]>,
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

/// A [`TermBack`] whose backward gives each row alone, as [`ExactTerm`] does its forward: a row's share of the input gradient and of
/// the base output's are the same bytes whatever the call's width, and its gradients summed over rows in order across calls give the
/// same bytes however the rows are split into calls.
#[diagnostic::on_unimplemented(
    message = "`{Self}`'s backward may not give each row alone on `{B}`",
    label = "this doesn't implement `ExactTermBack<{B}>`"
)]
pub trait ExactTermBack<B: Backend>: TermBack<B> + ExactTerm<B> {}

impl<B: Backend> ExactTermBack<B> for NoTerm {}

/// Each row's bytes are its own, as [`LowRankBack`] promises, and its folds go on in row order across calls.
impl<B> ExactTermBack<B> for LowRank
where
    B: LowRankBack + AddTerm + LinearGrad<Running>,
    <B as LinearGrad<Running>>::Fold: Sync,
{
}

/// LoRA's backward as autograd makes it of PEFT's forward: `dB = Σ gᵀ · h` and `dA = Σ dhᵀ · x`, each summed over rows in order across
/// calls by [`LinearGrad`]'s fold, as a matrix's gradient is.
impl<B> TermBack<B> for LowRank
where
    B: LowRankBack + AddTerm + LinearGrad<Running>,
    <B as LinearGrad<Running>>::Fold: Sync,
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

    /// `h`, `g` and `dh`, `f32`, for its factors' gradients.
    fn scratch_back(
        record: &LowRankRecord<B>,
        usage: TermUse,
        rows: usize,
        asked: TermAsked,
    ) -> Result<usize> {
        if !asked.params {
            return Ok(0);
        }
        let width = record
            .rank
            .checked_mul(2)
            .and_then(|w| w.checked_add(usage.outputs));
        let len = width.and_then(|w| w.checked_mul(rows)?.checked_mul(4));
        len.ok_or_else(|| Error::mismatch(TermBackError::Rows { rows }))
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
                return Err(Error::mismatch(TermBackError::Gradient {
                    actual: grads.sizes,
                    sizes,
                }));
            }
        }
        if params.is_none() && dx.is_none() {
            return Ok(());
        }
        let rank = record.rank;
        let alloc =
            |width: usize| backend.alloc_unset(&TensorDesc::new(DType::F32, [count, width]));
        if let Some(kept) = rows.kept {
            TensorDesc::new(DType::F32, [count, rank]).check_bytes(kept.byte_len())?;
        }
        // `h`, unless the forward kept it, `g` and `dh`.
        let mut folds = match params {
            Some(_) => Some((
                rows.kept
                    .map_or_else(|| alloc(rank).map(Some), |_| Ok(None))?,
                [alloc(usage.outputs)?, alloc(rank)?],
            )),
            None => None,
        };
        batch.atomically(|batch| {
            let (h, asked) = match folds.as_mut() {
                Some((h, [g, dh])) => (h.as_mut(), Some([g, dh])),
                None => (None, None),
            };
            let outs = LowRankOuts {
                h,
                folds: asked,
                dx,
            };
            let (inputs, factors) = ([rows.x, rows.dy], [&record.a, &record.b]);
            let rank_and_scale = (rank, record.scale);
            backend.low_rank_back(batch, usage.dtype, inputs, factors, rank_and_scale, outs)?;
            let (Some(grads), Some((made, [g, dh]))) = (params, folds.as_ref()) else {
                return Ok(());
            };
            let h = made
                .as_ref()
                .or(rows.kept)
                .ok_or_else(|| Error::contract(TermBackError::MissingHidden))?;
            backend.linear_grad(batch, DType::F32, h, g, &mut grads.b)?;
            backend.linear_grad(batch, usage.dtype, rows.x, dh, &mut grads.a)
        })
    }

    /// `a`, then `b`.
    fn params(record: &LowRankRecord<B>) -> Vec<&B::Buffer> {
        vec![&record.a, &record.b]
    }

    fn gradients(gradient: LowRankGradient<B>) -> Vec<B::Buffer> {
        vec![gradient.a, gradient.b]
    }

    fn rebuilt(record: &LowRankRecord<B>, params: Vec<B::Buffer>) -> Result<LowRankRecord<B>> {
        let [a, b]: [B::Buffer; 2] = params.try_into().map_err(|params: Vec<B::Buffer>| {
            Error::mismatch(TermBackError::Factors {
                count: params.len(),
            })
        })?;
        let rebuilt = LowRankRecord {
            a,
            b,
            rank: record.rank,
            scale: record.scale,
        };
        Self::fits_as(&rebuilt, record)?;
        Ok(rebuilt)
    }

    /// Of the same rank and factors' sizes.
    fn fits_as(record: &LowRankRecord<B>, old: &LowRankRecord<B>) -> Result<()> {
        let (sizes, old) = (record.sizes()?, old.sizes()?);
        if sizes != old {
            return Err(Error::mismatch(TermBackError::Rebuilt { sizes, old }));
        }
        Ok(())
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

    fn scratch_back(record: &Infallible, _: TermUse, _: usize, _: TermAsked) -> Result<usize> {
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

    fn params(record: &Infallible) -> Vec<&B::Buffer> {
        match *record {}
    }

    fn gradients(gradient: Infallible) -> Vec<B::Buffer> {
        match gradient {}
    }

    fn rebuilt(record: &Infallible, _: Vec<B::Buffer>) -> Result<Infallible> {
        match *record {}
    }

    fn fits_as(record: &Infallible, _: &Infallible) -> Result<()> {
        match *record {}
    }
}

/// What a product's backward is asked for, each apart.
pub struct ProductGrads<'a, B: LinearGrad> {
    /// Its input gradient, made whole in `f32` and then given as one contribution.
    pub dx: Option<Contribution<'a, B>>,
    /// Its matrix's gradient, going on in this fold after the rows it holds.
    pub fold: Option<&'a mut <B as LinearGrad>::Fold>,
}

impl<'a, B: LinearGrad> ProductGrads<'a, B> {
    /// The input gradient, if `dx` is given, and not the matrix's.
    pub const fn input(dx: Option<Contribution<'a, B>>) -> Self {
        Self { dx, fold: None }
    }
}

impl<B: LinearGrad> fmt::Debug for ProductGrads<'_, B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ProductGrads")
            .field("dx", &self.dx.as_ref().map(|dx| dx.add))
            .field("fold", &self.fold.is_some())
            .finish()
    }
}

/// Encodes the backward of the product of `matrix` with the term in `slot`, if any, for the forward's rows `x`, the base output it
/// gave a term that reads it, and `dy`, the product's output gradient, `f32`: the term's parameters' gradients added to its gradient
/// in progress, if given, and what `asked` asks for. The base output's whole gradient, `dy` plus what a term that reads the base
/// output gives (with its parameters' gradients), is made once for both: the input gradient, made from it and then the term's share
/// added, and the matrix's gradient, whose fold must be of the matrix's sizes. Either all of it is encoded, or, if it fails, none.
pub fn product_back_with<B, Q, T>(
    backend: &B,
    batch: &mut B::Batch,
    (dtype, arithmetic): (DType, WeightArithmetic),
    matrix: &<B as Linear<Q>>::Matrix,
    slot: TrainedSlot<'_, T::Record, T::Grads>,
    rows: TermRows<'_, B>,
    asked: ProductGrads<'_, B>,
) -> Result<()>
where
    B: LinearBack<Q> + LinearGrad + AddGradient,
    Q: QuantFormat,
    T: TermBack<B>,
{
    let ProductGrads { dx, fold } = asked;
    if let Some(fold) = &fold {
        let (sizes, shape) = (backend.sizes(fold), backend.shape(matrix));
        if sizes != shape {
            return Err(Error::mismatch(TermBackError::Matrix { sizes, shape }));
        }
    }
    let Some(((record, params), at)) = slot else {
        return batch.atomically(|batch| {
            if let Some(dx) = dx {
                backend.linear_back(batch, dtype, arithmetic, matrix, rows.dy, dx)?;
            }
            fold.map_or(Ok(()), |fold| {
                backend.linear_grad(batch, dtype, rows.x, rows.dy, fold)
            })
        });
    };
    let usage = slot_use::<B, Q, _>(backend, (dtype, arithmetic), matrix, &Some(((), at)));
    usage.check::<B, Q>(backend, matrix)?;
    let count = rows.count(usage)?;
    if dx.is_none() && fold.is_none() {
        let asked = TermGrads {
            params,
            dx: None,
            dbase: None,
        };
        return batch.atomically(|batch| T::back(backend, batch, usage, record, rows, asked));
    }
    let alloc = |width: usize| backend.alloc_unset(&TensorDesc::new(DType::F32, [count, width]));
    let mut whole = match &dx {
        Some(dx) if dx.add => Some(alloc(usage.inputs)?),
        _ => None,
    };
    let mut dbase = if T::READS_BASE {
        Some(alloc(usage.outputs)?)
    } else {
        None
    };
    batch.atomically(|batch| {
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
        if let Some(fold) = fold {
            backend.linear_grad(batch, dtype, rows.x, base, fold)?;
        }
        let Some(Contribution { out, .. }) = dx else {
            let asked = TermGrads {
                params,
                dx: None,
                dbase: None,
            };
            return match asked.params {
                Some(_) => T::back(backend, batch, usage, record, rows, asked),
                None => Ok(()),
            };
        };
        let made = whole.as_mut().unwrap_or(&mut *out);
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

/// Encodes the product of `matrix` and rows `x` with the term in `slot`, if any, again, into `out`, as [`product_with`](crate::base::product_with)
/// made it, for its backward, from what its forward kept, if anything, and gives the base output a term that reads it read
/// ([`TermBack::again`]).
pub fn product_again_with<B: Linear<Q>, Q: QuantFormat, T: TermBack<B>>(
    backend: &B,
    batch: &mut B::Batch,
    (dtype, arithmetic): (DType, WeightArithmetic),
    matrix: &B::Matrix,
    slot: TermSlot<&T::Record>,
    (x, kept): (&B::Buffer, Option<&B::Buffer>),
    out: &mut B::Buffer,
) -> Result<Option<B::Buffer>> {
    let Some((record, _)) = slot else {
        return backend
            .matmul(batch, dtype, arithmetic, matrix, x, out)
            .map(|()| None);
    };
    let usage = slot_use::<B, Q, _>(backend, (dtype, arithmetic), matrix, &slot);
    batch.atomically(|batch| T::again::<Q>(backend, batch, usage, matrix, record, (x, kept), out))
}

impl<M, B: Backend> Product<M, B> {
    /// Check the operands of a forward product whose output backward does not need to reconstruct.
    pub fn check_again<Q: QuantFormat, T: Term<B>>(
        &self,
        backend: &B,
        (dtype, arithmetic): (DType, WeightArithmetic),
        slot: TermSlot<&T::Record>,
        [outputs, inputs]: [usize; 2],
    ) -> Result<()>
    where
        B: Linear<Q, Matrix = M>,
    {
        let usage = TermUse {
            dtype,
            arithmetic,
            at: slot.map_or(AddAt::Rounded, |(_, at)| at),
            inputs,
            outputs,
        };
        usage.check::<B, Q>(backend, &self.matrix)?;
        if let Some((record, at)) = slot {
            if self.refuses_term::<T>(at) {
                return Err(Error::capability(ProductError::BiasedTerm));
            }
            T::fits(record, [outputs, inputs])?;
        }
        if let Some(bias) = &self.bias {
            TensorDesc::new(DType::F32, [outputs]).check_bytes(bias.byte_len())?;
        }
        Ok(())
    }

    /// Encodes the product with the term in `slot`, if any, again, as [`encode_slot`](Self::encode_slot) made it, for its backward,
    /// from what its forward kept, if anything, and gives the base output a term that reads it read. A biased product refuses the
    /// terms its forward refuses, and doesn't read what was kept.
    pub fn again_slot<Q: QuantFormat, T: TermBack<B>>(
        &self,
        backend: &B,
        batch: &mut B::Batch,
        arithmetic: (DType, WeightArithmetic),
        slot: TermSlot<&T::Record>,
        (x, kept): (&B::Buffer, Option<&B::Buffer>),
        out: &mut B::Buffer,
    ) -> Result<Option<B::Buffer>>
    where
        B: BiasedLinear<Q, Matrix = M>,
    {
        match &self.bias {
            None => product_again_with::<B, Q, T>(
                backend,
                batch,
                arithmetic,
                &self.matrix,
                slot,
                (x, kept),
                out,
            ),
            Some(_) => self
                .encode_slot::<Q, T>(backend, batch, arithmetic, slot, x, out)
                .map(|()| None),
        }
    }

    /// Encodes the product's backward, as [`product_back_with`] does of its matrix: a frozen bias gives no gradient. A biased product
    /// refuses the terms its forward refuses.
    pub fn back_slot<Q: QuantFormat, T: TermBack<B>>(
        &self,
        backend: &B,
        batch: &mut B::Batch,
        arithmetic: (DType, WeightArithmetic),
        slot: TrainedSlot<'_, T::Record, T::Grads>,
        rows: TermRows<'_, B>,
        asked: ProductGrads<'_, B>,
    ) -> Result<()>
    where
        B: BiasedLinear<Q, Matrix = M> + LinearBack<Q> + LinearGrad + AddGradient,
    {
        if slot
            .as_ref()
            .is_some_and(|(_, at)| self.refuses_term::<T>(*at))
        {
            return Err(Error::capability(TermBackError::Biased));
        }
        product_back_with::<B, Q, T>(backend, batch, arithmetic, &self.matrix, slot, rows, asked)
    }
}

/// A product's term, if it has one, with its gradient in progress, if it trains.
pub type TrainedSlot<'a, R, G> = TermSlot<(&'a R, Option<&'a mut G>)>;

/// The term in `slot` with its gradient in progress from `grads`, if it trains. Fails for a gradient whose term's slot is empty, or
/// says another place.
pub fn trained_slot<'a, R, G>(
    slot: TermSlot<&'a R>,
    grads: &'a mut TermSlot<G>,
) -> Result<TrainedSlot<'a, R, G>> {
    match (slot, grads.as_mut()) {
        (Some((record, at)), None) => Ok(Some(((record, None), at))),
        (None, None) => Ok(None),
        (Some((record, at)), Some((grads, place))) if *place == at => {
            Ok(Some(((record, Some(grads)), at)))
        }
        _ => Err(Error::contract(TermBackError::MissingTerm)),
    }
}

/// The term in a slot of [`trained_slot`]'s, without its gradient.
pub fn record_slot<'a, R, G>(slot: &TermSlot<(&'a R, Option<&mut G>)>) -> TermSlot<&'a R> {
    slot.as_ref().map(|((record, _), at)| (*record, *at))
}

/// Whether the term in a slot of [`trained_slot`]'s trains.
pub fn trains<R, G>(slot: &TermSlot<(&R, Option<&mut G>)>) -> bool {
    slot.as_ref().is_some_and(|((_, grads), _)| grads.is_some())
}
