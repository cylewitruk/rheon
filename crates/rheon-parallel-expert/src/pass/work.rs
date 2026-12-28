//! A routing rank's local expert execution and parameter ownership.

use rheon_core::{
    Backend, Experts, LayerExperts, ParamUse, RecordArithmetic, Result,
    pass::{ParameterOwner, TrainAttempt},
};
use rheon_layers::moe::{ExpertBackward, ExpertRows, MoeCombine, RunsExperts, RunsExpertsBack};

use crate::BackwardId;

/// What a pass contributes to the plan and the training attempt.
pub trait ExpertPlan {
    /// Whether this layer holds trained expert parameters on any owner.
    fn trains(&self, _: u16) -> bool {
        false
    }

    /// The parameters held by this policy, declared before the model plans.
    fn training_uses(&self, _: &mut Vec<ParamUse>) {}

    /// Names all owners participating in its checkpoints.
    fn parameter_owners(&self, _: &mut Vec<ParameterOwner>) {}

    /// Selects owner versions restored from the same manifest as the trainer.
    fn resume(&self, _: &[(String, u64)], _: u32) {}

    /// Starts an attempt over the same version on each owner.
    fn begin(&self, _: TrainAttempt) -> Result<()> {
        Ok(())
    }

    /// Prepares the next version on all owners.
    fn prepare(&self, _: TrainAttempt) -> Result<()> {
        Ok(())
    }

    /// Selects the prepared version.
    fn publish(&self, _: TrainAttempt) {}

    /// Discards the given attempt if it is still active.
    fn discard(&self, _: TrainAttempt) {}
}

impl ExpertPlan for () {}

/// The same leased expert call in either direction.
pub struct ExpertCall<'a, B: Backend, X: Experts> {
    /// The captured forward chunk and original block, where training provides them.
    pub id: Option<BackwardId>,
    /// The records' layouts and operation settings.
    pub records: &'a LayerExperts<X>,
    /// The projection arithmetic for this call.
    pub arithmetic: &'a RecordArithmetic,
    /// The leased experts and their picks in expert order.
    pub experts: Vec<ExpertRows<B>>,
}

/// A replaceable local forward, over the leased records.
pub trait ExpertForward<B: MoeCombine, X: Experts>: ExpertPlan {
    /// Encodes one output per pick.
    fn forward(
        &self,
        backend: &B,
        batch: &mut B::Batch,
        call: ExpertCall<'_, B, X>,
        x: &B::Buffer,
        out: &mut B::Buffer,
    ) -> Result<()>;
}

/// A replaceable local backward, over the same records and captured picks.
pub trait ExpertWork<B: MoeCombine, X: Experts>: ExpertForward<B, X> {
    /// Encodes a partial backward, including local parameter gradients where owned.
    fn backward(
        &self,
        backend: &B,
        batch: &mut B::Batch,
        call: ExpertCall<'_, B, X>,
        back: ExpertBackward<'_, B>,
    ) -> Result<()>;
}

impl<B, X> ExpertForward<B, X> for ()
where
    B: MoeCombine,
    X: Experts<By: RunsExperts<B, X>>,
{
    fn forward(
        &self,
        backend: &B,
        batch: &mut B::Batch,
        call: ExpertCall<'_, B, X>,
        x: &B::Buffer,
        out: &mut B::Buffer,
    ) -> Result<()> {
        X::By::experts(
            backend,
            batch,
            call.records.params(),
            call.records,
            call.arithmetic,
            x,
            call.experts,
            out,
        )
    }
}

impl<B, X> ExpertWork<B, X> for ()
where
    B: MoeCombine,
    X: Experts<By: RunsExpertsBack<B, X>>,
{
    fn backward(
        &self,
        backend: &B,
        batch: &mut B::Batch,
        call: ExpertCall<'_, B, X>,
        back: ExpertBackward<'_, B>,
    ) -> Result<()> {
        X::By::experts_back(
            backend,
            batch,
            call.records.params(),
            call.records,
            call.arithmetic,
            call.experts,
            back,
        )
    }
}
