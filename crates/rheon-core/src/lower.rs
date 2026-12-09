//! Lowering a step plan into backend batches.
//!
//! Each block is lowered by the crate that owns it: an architecture lowers its own blocks (through
//! [`Arch`]), and a plan pass lowers the blocks it inserts. Lowerers compose statically as tuples, tried in
//! order, and share one [`Bindings`](crate::ir::Bindings) table, so values flow between them by
//! [`ValueId`](crate::ir::ValueId).

use std::ops::Range;

use crate::{
    Architecture, Backend, Error, Result, SequenceState,
    capability::{Stats, Trains},
    ir::{Bindings, Block, Effect, Stage, StateUse, StepPlan, StepShape},
    params::Lent,
    sequence::{StepSequence, StepSequences},
};

/// What a lowerer works with.
pub struct LowerCx<'a, B: Backend, S: SequenceState> {
    shape: StepShape,
    /// Values bound so far.
    pub values: &'a mut Bindings<B>,
    /// The batch being encoded. Lowerers encode into it and must not replace it; the step checks.
    pub batch: &'a mut B::Batch,
    /// Sequences in the step.
    pub sequences: StageSequences<'a, B, S>,
}

/// The sequences of a step, as far as the stage that is lowered may use them.
pub struct StageSequences<'a, B: Backend, S: SequenceState> {
    uses: Vec<StateUse>,
    /// A backward stage's: what its forward block used, read only.
    reads: Vec<StateUse>,
    all: &'a mut StepSequences<'a, S, B>,
}

impl<'a, B: Backend, S: SequenceState> StageSequences<'a, B, S> {
    /// Tokens of all sequences: the rows of the step.
    pub fn tokens(&self) -> usize {
        self.all.tokens()
    }

    /// The sequences.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = &StepSequence<'a, S, B>> {
        self.all.iter()
    }

    /// State `id` of each sequence, which the stage must use.
    pub fn held(&mut self, id: u16) -> Result<Vec<S::Held<'_>>> {
        let used = self.uses.iter().find(|used| used.state == id);
        let used =
            used.ok_or_else(|| Error::InvalidConfig(format!("a stage doesn't use state {id}")))?;
        self.all.held(*used)
    }

    /// State `id` of each sequence as the forward's step left it, which a backward stage reads: the step's part where its forward
    /// block wrote or read it, none where it read only what was kept.
    pub fn read(&mut self, id: u16) -> Result<Vec<S::Held<'_>>> {
        let used = self.reads.iter().find(|used| used.state == id);
        let used = used.ok_or_else(|| {
            Error::InvalidConfig(format!("a backward stage doesn't read state {id}"))
        })?;
        let effect = match used.effect {
            Effect::Writes | Effect::ReadsStep => Effect::ReadsStep,
            Effect::ReadsKept => Effect::ReadsKept,
        };
        self.all.held(StateUse { effect, ..*used })
    }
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
    /// States that `block`, which this lowerer [owns](Self::owns), uses. Compared with the plan's before anything is encoded.
    fn states(&self, block: &Block) -> Vec<StateUse> {
        let _ = block;
        Vec::new()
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

    fn states(&self, block: &Block) -> Vec<StateUse> {
        (**self).states(block)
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

    fn states(&self, block: &Block) -> Vec<StateUse> {
        self.0.states(block)
    }

    fn lower(&self, stage: &Stage, cx: &mut LowerCx<'_, B, A::State>) -> Result<()> {
        self.0.lower(stage, cx)
    }
}

/// An architecture as a lowerer of its statistics stages.
pub struct ArchStats<'a, A>(pub &'a A);

impl<B: Backend, A: Stats<B>> Lower<B, A::State> for ArchStats<'_, A> {
    fn owns(&self, block: &Block) -> bool {
        self.0.owns_stats(block)
    }

    fn lower(&self, stage: &Stage, cx: &mut LowerCx<'_, B, A::State>) -> Result<()> {
        self.0.lower_stats(stage, cx)
    }
}

/// An architecture as a lowerer of its stages' backwards, adding its parameters' gradients to those the second lends.
pub struct ArchBack<'a, A, L>(pub &'a A, pub &'a L);

impl<B: Backend, A: Trains<B>, L: Lent<A::Grads, A::Written>> Lower<B, A::State>
    for ArchBack<'_, A, L>
{
    fn owns(&self, block: &Block) -> bool {
        matches!(block, Block::Back(back) if self.0.owns_back(back))
    }

    /// Those its forward block uses, which it reads.
    fn states(&self, block: &Block) -> Vec<StateUse> {
        match block {
            Block::Back(back) => self.0.states(&back.of),
            _ => Vec::new(),
        }
    }

    fn lower(&self, stage: &Stage, cx: &mut LowerCx<'_, B, A::State>) -> Result<()> {
        self.0.lower_back(stage, self.1, cx)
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

            /// Those of the first lowerer that owns the block.
            #[allow(non_snake_case)]
            fn states(&self, block: &Block) -> Vec<StateUse> {
                let ($($l,)+) = self;
                $(if $l.owns(block) {
                    return $l.states(block);
                })+
                Vec::new()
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

/// Validates `plan` and checks that `lowerers` accept it, own every stage's block and know the states it uses, without encoding
/// anything.
pub fn check<B: Backend, S: SequenceState>(
    plan: &StepPlan<B>,
    lowerers: &impl Lower<B, S>,
) -> Result<()> {
    plan.validate()?;
    for (at, stage) in plan.stages().iter().enumerate() {
        if !lowerers.owns(&stage.block) {
            return Err(Error::Unsupported(stage.block.name()));
        }
        let states = lowerers.states(&stage.block);
        // A backward's are what its forward block used, which it reads.
        let used = match &stage.block {
            Block::Back(back) => &back.reads,
            _ => &stage.states,
        };
        if *used != states {
            return Err(Error::InvalidConfig(format!(
                "plan stage {at} ({:?}) uses states {used:?} and not {states:?}",
                stage.block
            )));
        }
    }
    lowerers.accepts(plan)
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
    let first = stages.start;
    let Some(stages) = plan.stages().get(stages) else {
        return Err(Error::InvalidConfig("stage range outside the plan".into()));
    };
    let cx = &mut LowerCx {
        shape: plan.shape(),
        values,
        batch,
        sequences: StageSequences {
            uses: Vec::new(),
            reads: Vec::new(),
            all: sequences,
        },
    };
    for (at, stage) in (first..).zip(stages) {
        // Not before: the host may look at what the last one before a cut read.
        if let Some(before) = at.checked_sub(1) {
            cx.values.drop_read(before, &plan.stages()[before]);
        }
        if !lowerers.owns(&stage.block) {
            return Err(Error::Unsupported(stage.block.name()));
        }
        cx.sequences.uses.clone_from(&stage.states);
        match &stage.block {
            Block::Back(back) => cx.sequences.reads.clone_from(&back.reads),
            _ => cx.sequences.reads.clear(),
        }
        lowerers.lower(stage, cx)?;
    }
    Ok(())
}
