//! Experts written as steps, which any backend that has the steps can run.

use std::marker::PhantomData;

use rheon_core::{
    Activations, Backend, Batch as _, DType, DeviceBuffer as _, Error, Expert, ExpertLayout,
    ExpertParams, Experts, PickId, QuantFormat, RecordArithmetic, Records, Result, TensorDesc,
    WeightArithmetic,
};

use super::MoeError;
use crate::{
    base::{Binary, Elementwise, Unary},
    ffn::SwigluParams,
    moe::{ExactExperts, ExpertRows, MoeCombine, RunsExperts, Swiglu, check_experts, pick_order},
};

/// Expert formula operands and matrix shapes.
#[derive(Debug, thiserror::Error)]
pub enum PartError {
    /// A matrix is missing.
    #[error("an expert without a matrix {matrix}")]
    Matrix {
        /// Index in the matrix list.
        matrix: usize,
    },
    /// The input width differs from the projection width.
    #[error("matrix {matrix} of {inputs} inputs for {actual}")]
    Product {
        /// Index in the matrix list.
        matrix: usize,
        /// Input count.
        inputs: usize,
        /// Observed value.
        actual: usize,
    },
    /// The vector cannot be added to these rows.
    #[error("vector {matrix} of {shape:?} for {actual}")]
    Vector {
        /// Index in the matrix list.
        matrix: usize,
        /// Requested shape.
        shape: [usize; 2],
        /// Observed value.
        actual: usize,
    },
    /// Elementwise operands have different widths.
    #[error("{actual} and {expected} values")]
    Widths {
        /// Observed value.
        actual: usize,
        /// Required value.
        expected: usize,
    },
    /// The record differs from the expert formula.
    #[error("record matrices {actual:?}, expected {expected:?}")]
    Record {
        /// Required value.
        expected: Vec<[usize; 2]>,
        /// Observed value.
        actual: Vec<[usize; 2]>,
    },
    /// The formula produced the wrong width.
    #[error("an expert that makes {actual} values of {width}")]
    Output {
        /// Observed value.
        actual: usize,
        /// Row width.
        width: usize,
    },
}

/// Checks an [`ExpertSteps::take`] call before anything is encoded, and returns the rows of `x`: `x` holds rows of `activations`, one
/// at least, each pick names one of them, and `out` holds a row for each pick.
pub fn check_take<B: Backend>(
    activations: &Activations,
    x: &B::Buffer,
    picks: &[PickId],
    out: &B::Buffer,
) -> Result<usize> {
    let rows = TensorDesc::count_rows(activations.dtype, activations.width, x.byte_len())?;
    activations.rows(picks.len()).check_bytes(out.byte_len())?;
    if let Some(pick) = picks.iter().find(|p| p.row >= rows) {
        return Err(Error::mismatch(MoeError::Pick { pick: *pick, rows }));
    }
    Ok(rows)
}

/// The steps that experts with matrices in format `Q` are made of, besides [`Elementwise`]'s. `T` is the type of activations.
pub trait ExpertSteps<Q: QuantFormat>: Elementwise {
    /// Encodes row `picks[i].row` of `x` as row `i` of `out`.
    fn take(
        &self,
        batch: &mut Self::Batch,
        activations: &Activations,
        x: &Self::Buffer,
        picks: &[PickId],
        out: &mut Self::Buffer,
    ) -> Result<()>;

    /// Encodes `out = T(x · Mᵀ)`, accumulated in `f32`, for the rows of each expert's picks in [`pick_order`], where `M` is matrix
    /// `matrix` of that expert's record.
    ///
    /// The batch has to wait for the experts' loads before, and to keep their leases.
    #[expect(clippy::too_many_arguments, reason = "the operands of a product")]
    fn record_product(
        &self,
        batch: &mut Self::Batch,
        dtype: DType,
        arithmetic: WeightArithmetic,
        records: &impl Records<Q::Layout>,
        experts: &[ExpertRows<Self>],
        matrix: usize,
        x: &Self::Buffer,
        out: &mut Self::Buffer,
    ) -> Result<()>;

    /// The same for `out = T(x + v)`, where `v` is matrix `matrix`, which has one column.
    #[expect(clippy::too_many_arguments, reason = "the operands of a sum")]
    fn record_sum(
        &self,
        batch: &mut Self::Batch,
        dtype: DType,
        records: &impl Records<Q::Layout>,
        experts: &[ExpertRows<Self>],
        matrix: usize,
        x: &Self::Buffer,
        out: &mut Self::Buffer,
    ) -> Result<()>;
}

/// The claim that each of a backend's [`ExpertSteps`], and its [`Elementwise`] ones, is deterministic and gives a row what it gives it
/// alone, whichever rows and experts are beside it, and so does its [`MoeCombine`]: as exact mode requires. Tests prove it; the trait
/// records it.
pub trait ExactExpertSteps<Q: QuantFormat>: ExpertSteps<Q> + MoeCombine {}

/// Records the steps of a call's experts. Rows are the picks', in [`pick_order`].
pub struct Steps<'a, B: ExpertSteps<Q>, Q: QuantFormat, R> {
    backend: &'a B,
    batch: &'a mut B::Batch,
    dtype: DType,
    shapes: Vec<[usize; 2]>,
    records: &'a R,
    arithmetic: &'a RecordArithmetic,
    experts: &'a [ExpertRows<B>],
    rows: usize,
    format: PhantomData<Q>,
}

/// Rows of values that a step made.
#[derive(Debug)]
pub struct Values<B: Backend> {
    buffer: B::Buffer,
    width: usize,
}

impl<B: ExpertSteps<Q>, Q: QuantFormat, R: Records<Q::Layout>> Steps<'_, B, Q, R> {
    fn alloc(&self, width: usize) -> Result<Values<B>> {
        let desc = TensorDesc::new(self.dtype, [self.rows, width]);
        Ok(Values {
            buffer: self.backend.alloc(&desc)?,
            width,
        })
    }

    fn shape(&self, matrix: usize) -> Result<[usize; 2]> {
        self.shapes
            .get(matrix)
            .copied()
            .ok_or_else(|| Error::mismatch(PartError::Matrix { matrix }))
    }

    /// `T(x · Mᵀ)`, for matrix `matrix` of each expert.
    pub fn product(&mut self, matrix: usize, x: &Values<B>) -> Result<Values<B>> {
        let [outputs, inputs] = self.shape(matrix)?;
        if inputs != x.width {
            return Err(Error::mismatch(PartError::Product {
                matrix,
                inputs,
                actual: x.width,
            }));
        }
        let mut out = self.alloc(outputs)?;
        self.backend.record_product(
            self.batch,
            self.dtype,
            self.arithmetic.at(matrix),
            self.records,
            self.experts,
            matrix,
            &x.buffer,
            &mut out.buffer,
        )?;
        Ok(out)
    }

    /// `T(x + v)`, for vector `matrix` of each expert.
    pub fn plus(&mut self, matrix: usize, x: &Values<B>) -> Result<Values<B>> {
        if self.shape(matrix)? != [x.width, 1] {
            return Err(Error::mismatch(PartError::Vector {
                matrix,
                shape: self.shapes[matrix],
                actual: x.width,
            }));
        }
        let mut out = self.alloc(x.width)?;
        self.backend.record_sum(
            self.batch,
            self.dtype,
            self.records,
            self.experts,
            matrix,
            &x.buffer,
            &mut out.buffer,
        )?;
        Ok(out)
    }

    /// `T(op(x))`.
    pub fn unary(&mut self, op: Unary, x: &Values<B>) -> Result<Values<B>> {
        let mut out = self.alloc(x.width)?;
        self.backend
            .unary(self.batch, self.dtype, op, &x.buffer, &mut out.buffer)?;
        Ok(out)
    }

    /// `T(op(a, b))`.
    pub fn binary(&mut self, op: Binary, a: &Values<B>, b: &Values<B>) -> Result<Values<B>> {
        if a.width != b.width {
            return Err(Error::mismatch(PartError::Widths {
                actual: a.width,
                expected: b.width,
            }));
        }
        let mut out = self.alloc(a.width)?;
        self.backend.binary(
            self.batch,
            self.dtype,
            op,
            &a.buffer,
            &b.buffer,
            &mut out.buffer,
        )?;
        Ok(out)
    }
}

/// An expert as steps, written once for every backend that has them.
pub trait Formula: Expert {
    /// Fails for settings its steps can't run: none by default.
    fn check(params: &Self::Params) -> Result<()> {
        let _ = params;
        Ok(())
    }

    /// Records what the experts make of `x`, one row per pick.
    fn encode<B: ExpertSteps<Q>, Q: QuantFormat, R: Records<Q::Layout>>(
        steps: &mut Steps<'_, B, Q, R>,
        params: &Self::Params,
        x: &Values<B>,
    ) -> Result<Values<B>>;
}

/// The claim that an expert's [`Formula`] takes the same steps whichever rows and experts are in a call, as exact mode requires: it
/// decides none by a call's size, nor goes on where a step fails. The trait records it; what each step gives is the backend's claim
/// ([`ExactExpertSteps`]).
pub trait ExactFormula: Formula {}

/// Its steps are its settings' alone, and one that fails fails it.
impl ExactFormula for Swiglu {}

impl Formula for Swiglu {
    /// Steps round to `T` each: the activation can't round once, nor weigh its pick.
    fn check(params: &SwigluParams) -> Result<()> {
        params.arithmetic.check_default()
    }

    fn encode<B: ExpertSteps<Q>, Q: QuantFormat, R: Records<Q::Layout>>(
        steps: &mut Steps<'_, B, Q, R>,
        params: &Self::Params,
        x: &Values<B>,
    ) -> Result<Values<B>> {
        Self::check(params)?;
        let (mut gate, mut up) = (steps.product(0, x)?, steps.product(1, x)?);
        if let Some(limit) = params.clamp {
            let clamp = |low| Unary::Clamp {
                low,
                high: Some(limit),
            };
            gate = steps.unary(clamp(None), &gate)?;
            up = steps.unary(clamp(Some(-limit)), &up)?;
        }
        let gate = steps.unary(Unary::Silu, &gate)?;
        let act = steps.binary(Binary::Multiply, &gate, &up)?;
        steps.product(2, &act)
    }
}

/// Step by step, as the kind's [`Formula`] says. Right on every backend that has the steps, and as fast as their number allows.
#[derive(Clone, Copy, Debug)]
pub struct ByParts;

impl<B, X: Experts> RunsExperts<B, X> for ByParts
where
    X::Kind: Formula,
    B: ExpertSteps<X::Quant> + MoeCombine,
{
    /// As the kind's [`Formula::check`].
    fn check(params: &ExpertParams<X>) -> Result<()> {
        X::Kind::check(params)
    }

    fn experts(
        backend: &B,
        batch: &mut B::Batch,
        params: &ExpertParams<X>,
        records: &impl Records<ExpertLayout<X>>,
        arithmetic: &RecordArithmetic,
        x: &B::Buffer,
        experts: Vec<ExpertRows<B>>,
        out: &mut B::Buffer,
    ) -> Result<()> {
        let activations = X::Kind::activations(params);
        let Activations { dtype, width } = activations;
        let shapes = X::Kind::shapes(params);
        for layout in records.layouts() {
            let stored = layout.matrices().iter().map(|m| [m.rows, m.cols]);
            if !stored.eq(shapes.iter().copied()) {
                return Err(Error::mismatch(PartError::Record {
                    expected: shapes,
                    actual: layout.matrices().iter().map(|m| [m.rows, m.cols]).collect(),
                }));
            }
        }
        let rows = TensorDesc::count_rows(dtype, width, x.byte_len())?;
        let total = check_experts(records, rows, &experts)?;
        activations.rows(total).check_bytes(out.byte_len())?;
        batch.atomically(|batch| {
            for expert in &experts {
                batch.wait(expert.lease.loaded());
            }
            if total == 0 {
                return Ok(());
            }
            let picks = pick_order(&experts);
            let mut steps = Steps {
                backend,
                batch: &mut *batch,
                dtype,
                shapes,
                records,
                arithmetic,
                experts: &experts,
                rows: total,
                format: PhantomData,
            };
            let mut taken = steps.alloc(width)?;
            backend.take(steps.batch, &activations, x, &picks, &mut taken.buffer)?;
            let made = X::Kind::encode(&mut steps, params, &taken)?;
            if made.width != width {
                return Err(Error::mismatch(PartError::Output {
                    actual: made.width,
                    width,
                }));
            }
            backend.unary(batch, dtype, Unary::Copy, &made.buffer, out)
        })?;
        for expert in experts {
            batch.retain(expert.lease);
        }
        Ok(())
    }
}

/// Where the kind's formula and the backend's steps claim it.
///
/// ```
/// use rheon_core::Experts;
/// use rheon_layers::moe::{ByParts, ExactExpertSteps, ExactExperts, ExactFormula};
///
/// fn exact<B: ExactExpertSteps<X::Quant>, X: Experts<Kind: ExactFormula>>() -> impl ExactExperts<B, X> {
///     ByParts
/// }
/// ```
///
/// Not where the formula claims nothing:
///
/// ```compile_fail,E0277
/// use rheon_core::Experts;
/// use rheon_layers::moe::{ByParts, ExactExpertSteps, ExactExperts, Formula};
///
/// fn exact<B: ExactExpertSteps<X::Quant>, X: Experts<Kind: Formula>>() -> impl ExactExperts<B, X> {
///     ByParts
/// }
/// ```
///
/// Nor on a backend that has the steps and claims nothing of them:
///
/// ```compile_fail,E0277
/// use rheon_core::Experts;
/// use rheon_layers::moe::{ByParts, ExactExperts, ExactFormula, ExpertSteps, MoeCombine};
///
/// fn exact<B: ExpertSteps<X::Quant> + MoeCombine, X: Experts<Kind: ExactFormula>>() -> impl ExactExperts<B, X> {
///     ByParts
/// }
/// ```
impl<B, X: Experts> ExactExperts<B, X> for ByParts
where
    X::Kind: ExactFormula,
    B: ExactExpertSteps<X::Quant>,
{
}
