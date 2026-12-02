//! Lowering a step plan into backend batches.
//!
//! Each block is lowered by the crate that owns it: an architecture lowers its own blocks, and a plan pass
//! lowers the blocks it inserts. Lowerers compose statically as tuples, tried in order, and share one
//! [`Bindings`](crate::ir::Bindings) table, so values flow between them by [`ValueId`](crate::ir::ValueId).

use crate::{
    Architecture, Backend, Error, Result, SequenceState,
    ir::{Bindings, Stage, StepPlan},
    sequence::StepSequence,
};

/// What a lowerer works with.
pub struct LowerCx<'a, B: Backend, S: SequenceState> {
    /// Values bound so far.
    pub values: &'a mut Bindings<B>,
    /// The batch being encoded.
    pub batch: &'a mut B::Batch,
    /// Sequences in the step, in batch order.
    pub sequences: &'a [StepSequence<'a, S, B>],
}

/// Encodes the stages it owns.
pub trait Lower<B: Backend, S: SequenceState> {
    /// Encodes `stage` if this lowerer owns its block; returns `false` otherwise.
    fn lower(&self, stage: &Stage, cx: &mut LowerCx<'_, B, S>) -> Result<bool>;
}

impl<B: Backend, S: SequenceState> Lower<B, S> for () {
    fn lower(&self, _stage: &Stage, _cx: &mut LowerCx<'_, B, S>) -> Result<bool> {
        Ok(false)
    }
}

impl<B: Backend, A: Architecture<B>> Lower<B, A::State> for &A {
    fn lower(&self, stage: &Stage, cx: &mut LowerCx<'_, B, A::State>) -> Result<bool> {
        Architecture::lower(*self, stage, cx)
    }
}

macro_rules! impl_lower_tuple {
    ($($l:ident),+) => {
        impl<B: Backend, S: SequenceState, $($l: Lower<B, S>),+> Lower<B, S> for ($($l,)+) {
            #[allow(non_snake_case)]
            fn lower(&self, stage: &Stage, cx: &mut LowerCx<'_, B, S>) -> Result<bool> {
                let ($($l,)+) = self;
                $(if $l.lower(stage, cx)? {
                    return Ok(true);
                })+
                Ok(false)
            }
        }
    };
}

impl_lower_tuple!(L1);
impl_lower_tuple!(L1, L2);
impl_lower_tuple!(L1, L2, L3);
impl_lower_tuple!(L1, L2, L3, L4);
impl_lower_tuple!(L1, L2, L3, L4, L5);
impl_lower_tuple!(L1, L2, L3, L4, L5, L6);
impl_lower_tuple!(L1, L2, L3, L4, L5, L6, L7);
impl_lower_tuple!(L1, L2, L3, L4, L5, L6, L7, L8);

/// Validates `plan` and encodes every stage with `lowerers`. Fails if no lowerer owns a stage's block.
pub fn encode<B: Backend, S: SequenceState>(
    plan: &StepPlan<B>,
    lowerers: &impl Lower<B, S>,
    cx: &mut LowerCx<'_, B, S>,
) -> Result<()> {
    plan.validate()?;
    for stage in plan.stages() {
        if !lowerers.lower(stage, cx)? {
            return Err(Error::Unsupported(stage.block.name()));
        }
    }
    Ok(())
}
