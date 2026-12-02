//! Model architectures and per-sequence state. The submission boundary around state lives in
//! [`sequence`](crate::sequence).

use serde::de::DeserializeOwned;

use crate::{
    Backend, QuantFormat, Result,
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

    /// Builds the plan for `shape`.
    fn plan(cfg: &Self::Config, shape: StepShape, ctx: &mut PlanCtx<'_, B>) -> Result<StepPlan<B>>;

    /// Whether `block` is one of this architecture's blocks.
    fn owns(&self, block: &Block) -> bool;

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

    /// Tokens committed so far.
    fn position(&self) -> usize;
    /// Snapshots the committed state.
    fn checkpoint(&self) -> Self::Checkpoint;
    /// Returns to `checkpoint`, discarding everything after it.
    fn restore(&mut self, checkpoint: Self::Checkpoint);
    /// Reserves room for a step of `tokens` tokens. The committed state doesn't change.
    fn stage(&mut self, tokens: usize) -> Result<Self::Pending>;
    /// Publishes a step whose work completed, keeping its first `accepted` tokens.
    fn publish(&mut self, step: Self::Pending, accepted: usize) -> Commit;
}

/// Stateless models and tests.
impl SequenceState for () {
    type Checkpoint = ();
    type Pending = ();

    fn position(&self) -> usize {
        0
    }

    fn checkpoint(&self) {}

    fn restore(&mut self, (): ()) {}

    fn stage(&mut self, _tokens: usize) -> Result<()> {
        Ok(())
    }

    fn publish(&mut self, (): (), _accepted: usize) -> Commit {
        Commit::Truncated
    }
}
