//! Projection terms on a resident SwiGLU expert.

use rheon_core::{
    Backend, Batch as _, DType, DeviceBuffer as _, Error, Lease, QuantFormat, RecordArithmetic,
    RecordMatrix, Result, TensorDesc,
};

use crate::{
    base::{
        AddAt, AddGradient, Contribution, Elementwise, LinearBack, LinearGrad, ProductGrads,
        TermBack, TermRows, load, product_again_with, product_back_with, product_with, record_slot,
        trains,
    },
    ffn::{SwigluBack, SwigluParams, SwigluTerms, SwigluTrained, SwigluWeights},
};

/// Native products on matrices in a leased expert record.
///
/// ```compile_fail,E0277
/// use rheon_core::{Backend, Dense};
/// use rheon_layers::moe::terms::LeasedMatrices;
///
/// fn needs_resident<B: LeasedMatrices<Dense>>() {}
/// fn forward_only<B: Backend>() {
///     needs_resident::<B>();
/// }
/// ```
#[diagnostic::on_unimplemented(
    message = "`{Self}` cannot use leased `{Q}` matrices in expert terms",
    label = "resident terms need `LeasedMatrices<{Q}>`"
)]
pub trait LeasedMatrices<Q: QuantFormat>: LinearBack<Q> {
    /// The matrix in the record. The caller orders reads after the lease loads and
    /// keeps it through completion.
    fn leased_matrix(
        &self,
        matrix: &RecordMatrix<Q::Layout>,
        lease: &Lease<Self>,
    ) -> Result<Self::Matrix>;
}

/// The weighted activation boundary shared by expert forwards and their replays.
///
/// ```compile_fail,E0277
/// use rheon_layers::{ffn::SwigluBack, moe::terms::PickedSwiglu};
///
/// fn needs_picks<B: PickedSwiglu>() {}
/// fn plain_activation<B: SwigluBack>() {
///     needs_picks::<B>();
/// }
/// ```
#[diagnostic::on_unimplemented(
    message = "`{Self}` cannot differentiate weighted expert projections",
    label = "expert terms need `PickedSwiglu`"
)]
pub trait PickedSwiglu: SwigluBack {
    /// As `swiglu`, multiplying each row by its pick weight before the activation rounds.
    fn picked_swiglu(
        &self,
        batch: &mut Self::Batch,
        params: &SwigluParams,
        gate_up: [&Self::Buffer; 2],
        weights: &[f32],
        out: &mut Self::Buffer,
    ) -> Result<()>;

    /// Each pick's unweighted output dotted with its output cotangent.
    fn expert_output_weight(
        &self,
        batch: &mut Self::Batch,
        params: &SwigluParams,
        out: &Self::Buffer,
        dy: &Self::Buffer,
        dw: &mut Self::Buffer,
    ) -> Result<()>;

    /// The unweighted value before the activation rounding dotted with its cotangent.
    fn expert_activation_weight(
        &self,
        batch: &mut Self::Batch,
        params: &SwigluParams,
        gate_up: [&Self::Buffer; 2],
        da: &Self::Buffer,
        dw: &mut Self::Buffer,
    ) -> Result<()>;
}

/// Contiguous rows of one expert's picks, in the same order for both directions.
pub struct Picked<'a, B: Backend> {
    /// The input activation rows.
    pub x: &'a B::Buffer,
    /// The pick's weight for each row.
    pub weights: &'a [f32],
}

/// The backward's requested outputs apart from term gradients.
pub struct PickedBack<'a, B: Backend> {
    /// The forward input rows and weights.
    pub picked: Picked<'a, B>,
    /// The unweighted output cotangent.
    pub dy: &'a B::Buffer,
    /// The input cotangent.
    pub dx: Option<&'a mut B::Buffer>,
    /// The weight cotangent.
    pub dw: Option<&'a mut B::Buffer>,
}

/// An expert's term call has incompatible rows.
#[derive(Debug, thiserror::Error)]
pub enum ExpertTermError {
    /// Every picked row needs a weight.
    #[error("{rows} picked rows for {weights} weights")]
    Rows {
        /// Rows in the expert input.
        rows: usize,
        /// Weights supplied.
        weights: usize,
    },
}

/// Checks the rows of an expert's term products before recording.
fn rows<B: Backend>(params: &SwigluParams, picked: &Picked<'_, B>) -> Result<usize> {
    let rows = params.count::<B>(picked.x);
    params.rows(rows).check_bytes(picked.x.byte_len())?;
    if rows != picked.weights.len() || rows == 0 {
        return Err(Error::mismatch(ExpertTermError::Rows {
            rows,
            weights: picked.weights.len(),
        }));
    }
    Ok(rows)
}

/// Runs an expert's projections with terms using the existing product and activation contracts.
pub fn expert_with<B, Q, T>(
    backend: &B,
    batch: &mut B::Batch,
    params: &SwigluParams,
    (matrices, arithmetic): (&SwigluWeights<B::Matrix>, &RecordArithmetic),
    terms: SwigluTerms<'_, T::Record>,
    picked: &Picked<'_, B>,
    out: &mut B::Buffer,
) -> Result<()>
where
    B: LeasedMatrices<Q> + PickedSwiglu,
    Q: QuantFormat,
    T: TermBack<B>,
{
    let rows = rows(params, picked)?;
    params.rows(rows).check_bytes(out.byte_len())?;
    let mut gate = backend.alloc_unset(&params.inner(rows))?;
    let mut up = backend.alloc_unset(&params.inner(rows))?;
    let mut act = backend.alloc_unset(&params.inner(rows))?;
    batch.atomically(|batch| {
        for (at, matrix, slot, out) in [
            (0, &matrices.gate, terms.gate, &mut gate),
            (1, &matrices.up, terms.up, &mut up),
        ] {
            product_with::<B, Q, T>(
                backend,
                batch,
                (params.dtype, arithmetic.at(at)),
                matrix,
                slot,
                picked.x,
                out,
            )?;
        }
        activation(
            backend,
            batch,
            params,
            [&gate, &up],
            picked.weights,
            &mut act,
        )?;
        product_with::<B, Q, T>(
            backend,
            batch,
            (params.dtype, arithmetic.at(2)),
            &matrices.down,
            terms.down,
            &act,
            out,
        )
    })
}

/// Replays the two projection paths' shared activation, preserving the pick's weighting point.
fn activation<B: PickedSwiglu>(
    backend: &B,
    batch: &mut B::Batch,
    params: &SwigluParams,
    [gate, up]: [&B::Buffer; 2],
    weights: &[f32],
    out: &mut B::Buffer,
) -> Result<()> {
    if params.arithmetic.weighs() {
        backend.picked_swiglu(batch, params, [gate, up], weights, out)
    } else {
        backend.swiglu(batch, params, gate, up, out)
    }
}

/// Replays the expert's intermediates and differentiates its products and pick weighting.
#[expect(
    clippy::too_many_lines,
    reason = "the two weighting points share one projection replay"
)]
pub fn expert_back_with<B, Q, T>(
    backend: &B,
    batch: &mut B::Batch,
    params: &SwigluParams,
    (matrices, arithmetic): (&SwigluWeights<B::Matrix>, &RecordArithmetic),
    slots: SwigluTrained<'_, T::Record, T::Grads>,
    back: PickedBack<'_, B>,
) -> Result<()>
where
    B: LeasedMatrices<Q> + PickedSwiglu + LinearGrad + AddGradient + Elementwise,
    Q: QuantFormat,
    T: TermBack<B>,
{
    let PickedBack { picked, dy, dx, dw } = back;
    let n = rows(params, &picked)?;
    let f32s = |width| TensorDesc::new(DType::F32, [n, width]);
    f32s(params.hidden).check_bytes(dy.byte_len())?;
    if let Some(dx) = dx.as_ref() {
        f32s(params.hidden).check_bytes(dx.byte_len())?;
    }
    if let Some(dw) = dw.as_ref() {
        TensorDesc::new(DType::F32, [n]).check_bytes(dw.byte_len())?;
    }
    let gate_up = dx.is_some() || trains(&slots.gate) || trains(&slots.up);
    let at_activation = params.arithmetic.weighs();
    let down_dx = gate_up || (at_activation && dw.is_some());
    let down_grads = trains(&slots.down);
    if !down_dx && !down_grads && dw.is_none() {
        return Ok(());
    }

    let inner = params.inner(n);
    let [mut gate, mut up, mut act] = [
        backend.alloc_unset(&inner)?,
        backend.alloc_unset(&inner)?,
        backend.alloc_unset(&inner)?,
    ];
    let added = |at| (params.dtype, arithmetic.at(at));
    batch.atomically(|batch| {
        let gate_base = product_again_with::<B, Q, T>(
            backend,
            batch,
            added(0),
            &matrices.gate,
            record_slot(&slots.gate),
            (picked.x, None),
            &mut gate,
        )?;
        let up_base = product_again_with::<B, Q, T>(
            backend,
            batch,
            added(1),
            &matrices.up,
            record_slot(&slots.up),
            (picked.x, None),
            &mut up,
        )?;
        activation(
            backend,
            batch,
            params,
            [&gate, &up],
            picked.weights,
            &mut act,
        )?;
        let needs_output = !at_activation && dw.is_some();
        let down_base =
            if needs_output || (T::READS_BASE && slots.down.is_some() && (down_dx || down_grads)) {
                let mut y = backend.alloc_unset(&params.rows(n))?;
                let base = product_again_with::<B, Q, T>(
                    backend,
                    batch,
                    added(2),
                    &matrices.down,
                    record_slot(&slots.down),
                    (&act, None),
                    &mut y,
                )?;
                Some((y, base))
            } else {
                None
            };
        let activation_dw = if at_activation {
            dw
        } else {
            if let (Some((y, _)), Some(dw)) = (&down_base, dw) {
                backend.expert_output_weight(batch, params, y, dy, dw)?;
            }
            None
        };
        if !down_dx && !down_grads {
            return Ok(());
        }

        let mut da = down_dx
            .then(|| backend.alloc_unset(&f32s(params.intermediate)))
            .transpose()?;
        let weight = |batch: &mut B::Batch, width, input| {
            let mut weighted = backend.alloc_unset(&f32s(width))?;
            let factors = load::f32s(backend, picked.weights)?;
            backend.scale_rows(batch, DType::F32, width, &factors, input, &mut weighted)?;
            Ok::<_, Error>(weighted)
        };
        let output_seed = if at_activation {
            None
        } else {
            Some(weight(batch, params.hidden, dy)?)
        };
        let down_rows = TermRows {
            x: &act,
            base: down_base.as_ref().and_then(|(_, base)| base.as_ref()),
            dy: output_seed.as_ref().unwrap_or(dy),
            kept: None,
        };
        let ask = ProductGrads::input(da.as_mut().map(Contribution::written));
        product_back_with::<B, Q, T>(
            backend,
            batch,
            added(2),
            &matrices.down,
            slots.down,
            down_rows,
            ask,
        )?;
        let Some(da) = da else {
            return Ok(());
        };
        if let Some(dw) = activation_dw {
            backend.expert_activation_weight(batch, params, [&gate, &up], &da, dw)?;
        }
        if !gate_up {
            return Ok(());
        }
        let activation_seed = if at_activation {
            Some(weight(batch, params.intermediate, &da)?)
        } else {
            None
        };
        let [mut dg, mut du] = [
            backend.alloc_unset(&f32s(params.intermediate))?,
            backend.alloc_unset(&f32s(params.intermediate))?,
        ];
        backend.swiglu_back(
            batch,
            params,
            [&gate, &up],
            activation_seed.as_ref().unwrap_or(&da),
            [
                Contribution::written(&mut dg),
                Contribution::written(&mut du),
            ],
        )?;
        let mut dx = dx;
        for (at, matrix, slot, base, dy) in [
            (0, &matrices.gate, slots.gate, gate_base.as_ref(), &dg),
            (1, &matrices.up, slots.up, up_base.as_ref(), &du),
        ] {
            let rows = TermRows {
                x: picked.x,
                base,
                dy,
                kept: None,
            };
            let dx = dx.as_deref_mut().map(|out| {
                if at == 0 {
                    Contribution::written(out)
                } else {
                    Contribution::added(out)
                }
            });
            product_back_with::<B, Q, T>(
                backend,
                batch,
                added(at),
                matrix,
                slot,
                rows,
                ProductGrads::input(dx),
            )?;
        }
        Ok(())
    })
}

/// The supported placement on resident expert products.
pub const EXPERT_TERM_ADD: AddAt = AddAt::Rounded;
