//! Experts written as steps, which any backend that has the steps can run.

use std::marker::PhantomData;

use rheon_core::{
    Activations, Backend, Batch as _, DType, DeviceBuffer as _, Error, Expert, ExpertLayout,
    ExpertParams, Experts, PickId, QuantFormat, RecordArithmetic, Records, Result, TensorDesc,
    WeightArithmetic,
};

use crate::{ExpertRows, MoeCombine, RunsExperts, Swiglu, check_experts, pick_order};

/// A function of each value, computed in `f32` and rounded to `T`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Unary {
    /// The value.
    Copy,
    /// `v · sigmoid(v)`.
    Silu,
    /// `1 / (1 + exp(-v))`.
    Sigmoid,
    /// `max(v, 0)`.
    Relu,
    /// `v · v`.
    Square,
    /// The value times a setting.
    Scale(f32),
    /// The value plus a setting.
    Offset(f32),
    /// The value, no less than `T(low)` and no more than `T(high)`, if they are given. NaN stays.
    Clamp {
        /// The least value.
        low: Option<f32>,
        /// The greatest value.
        high: Option<f32>,
    },
}

/// A function of two values, computed in `f32` and rounded to `T`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Binary {
    /// Their sum.
    Add,
    /// Their product.
    Multiply,
}

/// The steps that experts with matrices in format `Q` are made of. `T` is the type of activations.
pub trait ExpertSteps<Q: QuantFormat>: Backend {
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

    /// Encodes `out = T(op(x))` for each value.
    fn unary(
        &self,
        batch: &mut Self::Batch,
        dtype: DType,
        op: Unary,
        x: &Self::Buffer,
        out: &mut Self::Buffer,
    ) -> Result<()>;

    /// Encodes `out = T(op(a, b))` for each value.
    fn binary(
        &self,
        batch: &mut Self::Batch,
        dtype: DType,
        op: Binary,
        a: &Self::Buffer,
        b: &Self::Buffer,
        out: &mut Self::Buffer,
    ) -> Result<()>;
}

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
            .ok_or_else(|| Error::Shape(format!("an expert without a matrix {matrix}")))
    }

    /// `T(x · Mᵀ)`, for matrix `matrix` of each expert.
    pub fn product(&mut self, matrix: usize, x: &Values<B>) -> Result<Values<B>> {
        let [outputs, inputs] = self.shape(matrix)?;
        if inputs != x.width {
            return Err(Error::Shape(format!(
                "matrix {matrix} of {inputs} inputs for {}",
                x.width
            )));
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
            return Err(Error::Shape(format!(
                "vector {matrix} of {:?} for {}",
                self.shapes[matrix], x.width
            )));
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
            return Err(Error::Shape(format!("{} and {} values", a.width, b.width)));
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
    /// Records what the experts make of `x`, one row per pick.
    fn encode<B: ExpertSteps<Q>, Q: QuantFormat, R: Records<Q::Layout>>(
        steps: &mut Steps<'_, B, Q, R>,
        params: &Self::Params,
        x: &Values<B>,
    ) -> Result<Values<B>>;
}

impl Formula for Swiglu {
    fn encode<B: ExpertSteps<Q>, Q: QuantFormat, R: Records<Q::Layout>>(
        steps: &mut Steps<'_, B, Q, R>,
        params: &Self::Params,
        x: &Values<B>,
    ) -> Result<Values<B>> {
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
                return Err(Error::Shape(format!("a record that isn't of {params:?}")));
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
                return Err(Error::Shape(format!(
                    "an expert that makes {} values of {width}",
                    made.width
                )));
            }
            backend.unary(batch, dtype, Unary::Copy, &made.buffer, out)
        })?;
        for expert in experts {
            batch.retain(expert.lease);
        }
        Ok(())
    }
}
