//! Gradients through leased expert records.

use rheon_core::{
    Activations, Backend, Batch as _, DType, DeviceBuffer as _, Error, Expert, ExpertLayout,
    ExpertParams, Experts, QuantFormat, RecordArithmetic, Records, Result, Routing, TensorDesc,
};

use super::{
    ExpertRows, MoeBlock, MoeCombine, MoeError, MoeExperts, Own, PickRows, RunsExperts, Sum,
    assignments, pick_order,
};
use crate::base::CopyRows;

/// The input and seed of an expert backward, and the gradients it writes.
pub struct ExpertBackward<'a, B: Backend> {
    /// Whether the forward ran from a listed device route.
    pub listed: Option<&'a Routing>,
    /// One activation row per token.
    pub x: &'a B::Buffer,
    /// One unweighted f32 output cotangent per token.
    pub dy: &'a B::Buffer,
    /// The f32 input cotangents, in expert-pick order for an expert call.
    pub inputs: Option<&'a mut B::Buffer>,
    /// The f32 weight cotangents, in expert-pick order for an expert call.
    pub weights: Option<&'a mut B::Buffer>,
}

/// Differentiates the backend's experts with frozen records.
#[diagnostic::on_unimplemented(
    message = "`{Self}` cannot differentiate experts `{K}` in `{Q}`",
    label = "this backend needs `MoeExpertsBack<{K}, {Q}>`"
)]
pub trait MoeExpertsBack<K: Expert, Q: QuantFormat>: MoeExperts<K, Q> {
    /// Replays the forward values it needs, differentiates each pick and retains the leases.
    fn moe_experts_back(
        &self,
        batch: &mut Self::Batch,
        params: &K::Params,
        records: &impl Records<Q::Layout>,
        arithmetic: &RecordArithmetic,
        experts: Vec<ExpertRows<Self>>,
        gradients: ExpertBackward<'_, Self>,
    ) -> Result<()>;
}

/// The backward of a way to run a set of experts.
#[diagnostic::on_unimplemented(
    message = "`{Self}` cannot differentiate experts `{X}` on `{B}`",
    label = "this does not implement `RunsExpertsBack<{B}, {X}>`"
)]
pub trait RunsExpertsBack<B: MoeCombine, X: Experts>: RunsExperts<B, X> {
    /// The expert-pick gradients, in the same order as its forward outputs.
    fn experts_back(
        backend: &B,
        batch: &mut B::Batch,
        params: &ExpertParams<X>,
        records: &impl Records<ExpertLayout<X>>,
        arithmetic: &RecordArithmetic,
        experts: Vec<ExpertRows<B>>,
        gradients: ExpertBackward<'_, B>,
    ) -> Result<()>;
}

impl<B, X> RunsExpertsBack<B, X> for Own
where
    B: MoeBlock<X::Kind, X::Quant> + MoeExpertsBack<X::Kind, X::Quant>,
    X: Experts,
{
    fn experts_back(
        backend: &B,
        batch: &mut B::Batch,
        params: &ExpertParams<X>,
        records: &impl Records<ExpertLayout<X>>,
        arithmetic: &RecordArithmetic,
        experts: Vec<ExpertRows<B>>,
        gradients: ExpertBackward<'_, B>,
    ) -> Result<()> {
        backend.moe_experts_back(batch, params, records, arithmetic, experts, gradients)
    }
}

/// Encodes the expert contribution to the input gradient and the original route's weight gradient.
#[expect(clippy::too_many_arguments, reason = "the operands of an expert layer")]
pub fn moe_block_back<B, X>(
    backend: &B,
    batch: &mut B::Batch,
    params: &ExpertParams<X>,
    records: &impl Records<ExpertLayout<X>>,
    arithmetic: &RecordArithmetic,
    route: &Routing,
    experts: Vec<ExpertRows<B>>,
    gradients: ExpertBackward<'_, B>,
) -> Result<()>
where
    B: MoeCombine + CopyRows,
    X: Experts<By: RunsExpertsBack<B, X>>,
{
    let ExpertBackward {
        listed,
        x,
        dy,
        inputs,
        weights,
    } = gradients;
    let activations = X::Kind::activations(params);
    let rows = route.rows.len();
    activations.rows(rows).check_bytes(x.byte_len())?;
    let gradient = Activations {
        dtype: DType::F32,
        width: activations.width,
    };
    gradient.rows(rows).check_bytes(dy.byte_len())?;
    if let Some(dx) = &inputs {
        gradient.rows(rows).check_bytes(dx.byte_len())?;
    }
    let places = checked_picks(route, &experts)?;
    if let Some(listed) = listed {
        let matches = listed.order == route.order
            && listed.rows.len() == route.rows.len()
            && listed.rows.iter().zip(&route.rows).all(|(a, b)| {
                a.ids == b.ids
                    && a.weights.len() == b.weights.len()
                    && a.weights
                        .iter()
                        .zip(&b.weights)
                        .all(|(&a, &b)| a.to_bits() == b.to_bits())
            });
        if !matches {
            return Err(Error::mismatch(MoeError::ListedPicks));
        }
    }

    let picks = pick_order(&experts);
    let amounts = TensorDesc::new(DType::F32, [picks.len()]);
    if let Some(dw) = &weights {
        amounts.check_bytes(dw.byte_len())?;
    }
    let mut per_input = inputs
        .as_ref()
        .map(|_| backend.alloc_unset(&gradient.rows(picks.len())))
        .transpose()?;
    let mut per_weight = weights
        .as_ref()
        .map(|_| backend.alloc_unset(&amounts))
        .transpose()?;
    batch.atomically(|batch| {
        if !picks.is_empty() {
            X::By::experts_back(
                backend,
                batch,
                params,
                records,
                arithmetic,
                experts,
                ExpertBackward {
                    listed,
                    x,
                    dy,
                    inputs: per_input.as_mut(),
                    weights: per_weight.as_mut(),
                },
            )?;
        }
        if let (Some(dx), Some(per_pick)) = (inputs, &per_input) {
            let parts = [PickRows {
                picks: &picks,
                rows: per_pick,
            }];
            backend.moe_combine(
                batch,
                &gradient,
                route,
                &parts,
                Sum::Added { shared: None },
                dx,
            )?;
        }
        if let (Some(dw), Some(per_pick)) = (weights, &per_weight)
            && !picks.is_empty()
        {
            let rows: Vec<_> = places.into_iter().flatten().collect();
            backend.copy_indexed(batch, DType::F32.size_bytes(), per_pick, &rows, dw)?;
        }
        Ok(())
    })
}

/// Checks the recorded picks and leases before replay from a rectangular device route.
pub fn check_listed_picks<B: Backend>(
    rows: usize,
    route: &Routing,
    experts: &[ExpertRows<B>],
) -> Result<()> {
    let top = route.rows.first().map_or(0, |row| row.ids.len());
    if route.rows.len() != rows || route.rows.iter().any(|row| row.ids.len() != top) {
        return Err(Error::mismatch(MoeError::ListedPicks));
    }
    checked_picks(route, experts)?;
    Ok(())
}

/// Checks every landed weight and returns the matching row of its expert's outputs.
fn checked_picks<B: Backend>(
    route: &Routing,
    experts: &[ExpertRows<B>],
) -> Result<Vec<Vec<usize>>> {
    route.validate()?;
    let places = assignments(route, experts)?;
    for expert in experts {
        let weights = expert.weights.iter().copied().chain(std::iter::repeat(1.0));
        for (pick, weight) in expert.picks.iter().zip(weights) {
            if route.rows[pick.row].weights[pick.position].to_bits() != weight.to_bits() {
                return Err(Error::mismatch(MoeError::PickWeight { pick: *pick }));
            }
        }
    }
    Ok(places)
}
