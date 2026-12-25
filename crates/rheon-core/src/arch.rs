//! Model architectures and per-sequence state. The submission boundary around state lives in
//! [`sequence`](crate::sequence).

use crate::{
    Backend, BufferId, Error, ExpertCatalog, Experts, Result,
    ir::{Block, PlanCtx, Stage, StateUse, StepPlan, StepShape},
    lower::LowerCx,
};

/// Unsupported state access by a stage.
#[derive(Debug, thiserror::Error)]
pub enum StateAccessError {
    /// Only one state is supported.
    #[error("a stage that uses {count} states")]
    Multiple {
        /// Number of entries.
        count: usize,
    },
}

/// A model architecture. It describes step plans and lowers its own blocks; it never sees a cluster.
///
/// Op-family bounds go on the impl (`impl<B: MoeBlock<Q>> Architecture<B> for Model`), so lowering is
/// statically bounded and an unsupported backend fails to compile. Blocks inserted by plan passes
/// (dispatch, exchange, combine) are lowered by the crates that own those passes; see
/// [`Lower`](crate::lower::Lower) and [`Arch`](crate::lower::Arch).
pub trait Architecture<B: Backend>: Sized + Send + Sync {
    /// Model configuration: as read from a model's folder, or made in code.
    type Config;
    /// Per-sequence KV and recurrent state.
    type State: SequenceState;
    /// The model's experts: their kind, how they are stored, and how they are run. Passes that lower expert blocks use the same.
    type Experts: Experts;

    /// The catalog of the experts, if there are any.
    fn experts(&self) -> Option<&ExpertCatalog<Self::Experts>> {
        None
    }

    /// Builds the plan for `shape`.
    fn plan(cfg: &Self::Config, shape: StepShape, ctx: &mut PlanCtx<'_, B>) -> Result<StepPlan<B>>;

    /// Whether `block` is one of this architecture's blocks.
    fn owns(&self, block: &Block) -> bool;

    /// Whether `plan` was made with this model's settings, even if passes rewrote it since.
    fn accepts(&self, plan: &StepPlan<B>) -> Result<()> {
        let _ = plan;
        Ok(())
    }

    /// States that `block`, which this architecture [owns](Self::owns), uses. [`Self::plan`] says the same.
    fn states(&self, block: &Block) -> Vec<StateUse> {
        let _ = block;
        Vec::new()
    }

    /// Encodes `stage`. Only called for a block this architecture [owns](Self::owns).
    fn lower(&self, stage: &Stage, cx: &mut LowerCx<'_, B, Self::State>) -> Result<()>;
}

/// How a published step kept its accepted tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Commit {
    /// The state now covers exactly the accepted tokens.
    Truncated,
    /// The state can't truncate in place (recurrent state). The engine must restore the pre-step
    /// checkpoint and re-run the accepted tokens.
    Replay,
}

/// State of one sequence: KV pages it owns, recurrent state, and its committed position.
///
/// Pages that a step writes are returned to their pool when its `Pending` value drops; pools must not
/// reuse a page while its buffer is [in use](crate::DeviceBuffer::in_use).
pub trait SequenceState: Send {
    /// A snapshot that [`restore`](Self::restore) can return to.
    type Checkpoint: Send;
    /// One step's uncommitted work: the positions it reserves and the pages it writes, kept alive until
    /// the step is published or discarded. Dropping it discards the step.
    type Pending: Send;
    /// What the sequence belongs to, by which a model tells its own from others.
    type Model: ?Sized;
    /// What lowering sees of one state: what is kept, and the step's part, to be written or read.
    type Held<'a>
    where
        Self: 'a;

    /// Tokens committed so far.
    fn position(&self) -> usize;
    /// What the sequence belongs to.
    fn model(&self) -> &Self::Model;
    /// How many states a model keeps of a sequence, numbered from zero. A plan that advances it has one stage that writes each.
    fn states(&self) -> usize {
        0
    }
    /// Snapshots the committed state.
    fn checkpoint(&self) -> Self::Checkpoint;
    /// Returns to `checkpoint`, discarding everything after it. A checkpoint that doesn't fit this state, e.g. of
    /// another model, is handed back and changes nothing.
    fn restore(&mut self, checkpoint: Self::Checkpoint) -> Result<(), Self::Checkpoint>;
    /// Reserves room for a step of `tokens` tokens. The committed state doesn't change.
    fn stage(&mut self, tokens: usize) -> Result<Self::Pending>;
    /// The same, for a step whose rows are checked, of which any first part may be kept. A state that can't keep part of a step
    /// stages as usual, and then [publishing](Self::publish) fewer rows than staged asks for them again.
    fn stage_checked(&mut self, tokens: usize) -> Result<Self::Pending> {
        self.stage(tokens)
    }
    /// State `used` of this sequence and of `step`, with no more access than its effect needs. Lowering reaches a staged step only
    /// this way, so it can't swap the steps of two sequences.
    fn held<'a>(&'a self, step: &'a mut Self::Pending, used: StateUse) -> Result<Self::Held<'a>>;
    /// The states `used` of this sequence and of `step`, in that order, each as [`held`](Self::held) gives it: for a stage that uses
    /// several. A state is used once. By default, one state alone.
    fn held_each<'a>(
        &'a self,
        step: &'a mut Self::Pending,
        used: &[StateUse],
    ) -> Result<Vec<Self::Held<'a>>> {
        match used {
            [] => Ok(Vec::new()),
            [one] => Ok(vec![self.held(step, *one)?]),
            _ => Err(Error::capability(StateAccessError::Multiple {
                count: used.len(),
            })),
        }
    }
    /// Whether nothing can write `step`'s buffers any more. Asked once its work has completed: a buffer still
    /// [in use](crate::DeviceBuffer::in_use) then may have a writer that someone kept. Work outside the step must not
    /// read them before they publish, as that also counts as use. Also, if any of its rows are `accepted`, whether all that makes them
    /// complete has been recorded.
    fn settled(step: &Self::Pending, accepted: usize) -> bool {
        let _ = (step, accepted);
        true
    }
    /// Whether `step` may keep `accepted` tokens. A step that decided how many it keeps while it ran keeps only that many, or none.
    fn accepts(step: &Self::Pending, accepted: usize) -> bool {
        let _ = (step, accepted);
        true
    }
    /// The buffers that `step` writes, in an order that depends only on its sizes. A step whose buffers changed since it was staged
    /// isn't published. Steps that keep anything outside of buffers aren't told apart by it.
    fn buffers(step: &Self::Pending) -> Vec<BufferId> {
        let _ = step;
        Vec::new()
    }
    /// Publishes a step whose work completed, keeping its first `accepted` tokens.
    fn publish(&mut self, step: Self::Pending, accepted: usize) -> Commit;
}

/// A sequence state whose step a backward reads after the step is published: the step frozen, as its stages' readers see it.
pub trait FreezeStep<B: Backend>: SequenceState {
    /// A copy of `step`, staged on this state, encoded into `batch`: a step that reads, from this state as it is now, as `step` does,
    /// whatever publishing `step` then does.
    fn freeze(&self, step: &Self::Pending, batch: &mut B::Batch) -> Result<Self::Pending>;
}

/// Nothing to freeze.
impl<B: Backend> FreezeStep<B> for () {
    fn freeze(&self, (): &(), _: &mut B::Batch) -> Result<()> {
        Ok(())
    }
}

/// Stateless models and tests.
impl SequenceState for () {
    type Checkpoint = ();
    type Pending = ();
    type Model = ();
    type Held<'a> = ();

    fn position(&self) -> usize {
        0
    }

    fn model(&self) -> &() {
        self
    }

    fn checkpoint(&self) {}

    fn restore(&mut self, (): ()) -> Result<(), ()> {
        Ok(())
    }

    fn stage(&mut self, _tokens: usize) -> Result<()> {
        Ok(())
    }

    fn held<'a>(&'a self, (): &'a mut (), _: StateUse) -> Result<()> {
        Ok(())
    }

    fn publish(&mut self, (): (), _accepted: usize) -> Commit {
        Commit::Truncated
    }
}
