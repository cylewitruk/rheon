//! Lowering a step plan into backend batches.
//!
//! Each block is lowered by the crate that owns it: an architecture lowers its own blocks (through
//! [`Arch`]), and a plan pass lowers the blocks it inserts. Lowerers compose statically as tuples, tried in
//! order, and share one [`Bindings`](crate::ir::Bindings) table, so values flow between them by
//! [`ValueId`](crate::ir::ValueId).

use std::ops::Range;

use crate::{
    Architecture, Backend, Error, Result, SequenceState,
    ir::{Bindings, Block, Stage, StepPlan, StepShape},
    sequence::StepSequences,
};

/// What a lowerer works with.
pub struct LowerCx<'a, B: Backend, S: SequenceState> {
    shape: StepShape,
    /// Values bound so far.
    pub values: &'a mut Bindings<B>,
    /// The batch being encoded. Lowerers encode into it and must not replace it; the step checks.
    pub batch: &'a mut B::Batch,
    /// Sequences in the step.
    pub sequences: &'a mut StepSequences<'a, S, B>,
}

impl<B: Backend, S: SequenceState> LowerCx<'_, B, S> {
    /// What the step does. Arithmetic may depend on it, but not on how many sequences share the step.
    pub const fn shape(&self) -> StepShape {
        self.shape
    }
}

/// Encodes the stages it owns.
#[diagnostic::on_unimplemented(
    message = "`{Self}` can't lower blocks for sequence state `{S}` on this backend",
    label = "this doesn't implement `Lower<{B}, {S}>`"
)]
pub trait Lower<B: Backend, S: SequenceState> {
    /// Whether this lowerer encodes `block`. Checked for every stage before anything is encoded.
    fn owns(&self, block: &Block) -> bool;
    /// Whether `plan` was made with this lowerer's settings. Checked before anything is encoded.
    fn accepts(&self, plan: &StepPlan<B>) -> Result<()> {
        let _ = plan;
        Ok(())
    }
    /// Encodes `stage`. Only called for a block this lowerer [owns](Self::owns).
    fn lower(&self, stage: &Stage, cx: &mut LowerCx<'_, B, S>) -> Result<()>;
}

impl<B: Backend, S: SequenceState> Lower<B, S> for () {
    fn owns(&self, _block: &Block) -> bool {
        false
    }

    fn lower(&self, stage: &Stage, _cx: &mut LowerCx<'_, B, S>) -> Result<()> {
        Err(Error::Unsupported(stage.block.name()))
    }
}

impl<B: Backend, S: SequenceState, L: Lower<B, S> + ?Sized> Lower<B, S> for &L {
    fn owns(&self, block: &Block) -> bool {
        (**self).owns(block)
    }

    fn accepts(&self, plan: &StepPlan<B>) -> Result<()> {
        (**self).accepts(plan)
    }

    fn lower(&self, stage: &Stage, cx: &mut LowerCx<'_, B, S>) -> Result<()> {
        (**self).lower(stage, cx)
    }
}

/// An architecture as a lowerer of its own blocks.
pub struct Arch<'a, A>(pub &'a A);

impl<B: Backend, A: Architecture<B>> Lower<B, A::State> for Arch<'_, A> {
    fn owns(&self, block: &Block) -> bool {
        self.0.owns(block)
    }

    fn accepts(&self, plan: &StepPlan<B>) -> Result<()> {
        self.0.accepts(plan)
    }

    fn lower(&self, stage: &Stage, cx: &mut LowerCx<'_, B, A::State>) -> Result<()> {
        self.0.lower(stage, cx)
    }
}

macro_rules! impl_lower_tuple {
    ($($l:ident),+) => {
        impl<B: Backend, S: SequenceState, $($l: Lower<B, S>),+> Lower<B, S> for ($($l,)+) {
            #[allow(non_snake_case)]
            fn owns(&self, block: &Block) -> bool {
                let ($($l,)+) = self;
                $($l.owns(block))||+
            }

            #[allow(non_snake_case)]
            fn accepts(&self, plan: &StepPlan<B>) -> Result<()> {
                let ($($l,)+) = self;
                $($l.accepts(plan)?;)+
                Ok(())
            }

            /// Dispatches to the first lowerer that owns the stage's block, the same decision
            /// [`check`] makes.
            #[allow(non_snake_case)]
            fn lower(&self, stage: &Stage, cx: &mut LowerCx<'_, B, S>) -> Result<()> {
                let ($($l,)+) = self;
                $(if $l.owns(&stage.block) {
                    return $l.lower(stage, cx);
                })+
                Err(Error::Unsupported(stage.block.name()))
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

/// Validates `plan` and checks that `lowerers` accept it and own every stage's block, without encoding anything.
pub fn check<B: Backend, S: SequenceState>(
    plan: &StepPlan<B>,
    lowerers: &impl Lower<B, S>,
) -> Result<()> {
    plan.validate()?;
    match plan.stages().iter().find(|s| !lowerers.owns(&s.block)) {
        Some(stage) => Err(Error::Unsupported(stage.block.name())),
        None => lowerers.accepts(plan),
    }
}

/// Encodes stages `stages` of `plan` with `lowerers` for `sequences`, each by the lowerer that owns its block. Call
/// [`check`] on the plan first.
pub fn encode<'a, B: Backend, S: SequenceState>(
    plan: &StepPlan<B>,
    stages: Range<usize>,
    lowerers: &impl Lower<B, S>,
    values: &'a mut Bindings<B>,
    batch: &'a mut B::Batch,
    sequences: &'a mut StepSequences<'a, S, B>,
) -> Result<()> {
    let Some(stages) = plan.stages().get(stages) else {
        return Err(Error::InvalidConfig("stage range outside the plan".into()));
    };
    let cx = &mut LowerCx {
        shape: plan.shape(),
        values,
        batch,
        sequences,
    };
    for stage in stages {
        if !lowerers.owns(&stage.block) {
            return Err(Error::Unsupported(stage.block.name()));
        }
        lowerers.lower(stage, cx)?;
    }
    Ok(())
}
