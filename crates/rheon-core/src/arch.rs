//! Model architectures and per-sequence state. The submission boundary around state lives in
//! [`sequence`](crate::sequence).

use serde::de::DeserializeOwned;

use crate::{
    Backend, ExpertCatalog, QuantFormat, Result,
    ir::{Block, PlanCtx, Stage, StepPlan, StepShape},
    lower::LowerCx,
};

/// A model architecture. It describes step plans and lowers its own blocks; it never sees a cluster.
///
/// Op-family bounds go on the impl (`impl<B: MoeBlock<Q>> Architecture<B> for Glm5Next`), so lowering is
/// statically bounded and an unsupported backend fails to compile. Blocks inserted by plan passes
/// (dispatch, exchange, combine) are lowered by the crates that own those passes; see
/// [`Lower`](crate::lower::Lower) and [`Arch`](crate::lower::Arch).
pub trait Architecture<B: Backend>: Sized + Send + Sync {
    /// Model configuration, as found in the model directory.
    type Config: DeserializeOwned;
    /// Per-sequence KV and recurrent state.
    type State: SequenceState;
    /// Format of the weights. Passes that lower this architecture's blocks use the same one.
    type Quant: QuantFormat;

    /// The model's experts, if it has any. Passes that lower expert blocks read the same catalog.
    fn experts(&self) -> Option<&ExpertCatalog<Self::Quant>> {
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
    /// What lowering sees of one layer: its committed state, and the step's part of it, to be written.
    type Layer<'a>
    where
        Self: 'a;

    /// Tokens committed so far.
    fn position(&self) -> usize;
    /// Snapshots the committed state.
    fn checkpoint(&self) -> Self::Checkpoint;
    /// Returns to `checkpoint`, discarding everything after it. A checkpoint that doesn't fit this state, e.g. of
    /// another model, is handed back and changes nothing.
    fn restore(&mut self, checkpoint: Self::Checkpoint) -> Result<(), Self::Checkpoint>;
    /// Reserves room for a step of `tokens` tokens. The committed state doesn't change.
    fn stage(&mut self, tokens: usize) -> Result<Self::Pending>;
    /// Layer `layer` of this state and of `step`. Lowering reaches a staged step only this way, so it can't swap
    /// the steps of two sequences.
    fn layer<'a>(&'a self, step: &'a mut Self::Pending, layer: u16) -> Result<Self::Layer<'a>>;
    /// Whether nothing can write `step`'s buffers any more. Asked once its work has completed: a buffer still
    /// [in use](crate::DeviceBuffer::in_use) then may have a writer that someone kept. Work outside the step must not
    /// read them before they publish, as that also counts as use.
    fn settled(step: &Self::Pending) -> bool {
        let _ = step;
        true
    }
    /// Publishes a step whose work completed, keeping its first `accepted` tokens.
    fn publish(&mut self, step: Self::Pending, accepted: usize) -> Commit;
}

/// Stateless models and tests.
impl SequenceState for () {
    type Checkpoint = ();
    type Pending = ();
    type Layer<'a> = ();

    fn position(&self) -> usize {
        0
    }

    fn checkpoint(&self) {}

    fn restore(&mut self, (): ()) -> Result<(), ()> {
        Ok(())
    }

    fn stage(&mut self, _tokens: usize) -> Result<()> {
        Ok(())
    }

    fn layer<'a>(&'a self, (): &'a mut (), _layer: u16) -> Result<()> {
        Ok(())
    }

    fn publish(&mut self, (): (), _accepted: usize) -> Commit {
        Commit::Truncated
    }
}
