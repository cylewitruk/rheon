//! What layers keep of a sequence.
//!
//! A [`State`] says what is kept and what a step makes of it. A model lists its states. Each has one stage that writes it, and any
//! number that read it. [`States`] keeps all of them for a sequence, and publishes all or nothing.

#![forbid(unsafe_code)]

mod both;
mod either;
mod grown;
mod paired;
mod pooled;
mod recurrent;
mod rows;
mod states;

pub use both::Both;
pub use either::{Either, Or};
pub use grown::{Grown, GrownStep, GrowthError};
pub use paired::{Decided, KeptPaired, PairError, Paired, PairedStep, Pairing, pair, successors};
pub use pooled::{KeptPooled, Pooled, PooledParams, PooledStep};
pub use recurrent::{KeptRecurrent, Recurrent, RecurrentParams, RecurrentStep};
pub use rows::{KeptGradRows, KeptRows, RowError, RowTensor, Rows, RowsParams, RowsStep, Written};
pub use states::{Pending, StateError, States, StatesCheckpoint};

use std::fmt;

use rheon_core::{Backend, BufferId, DeviceBuffer, Result};

/// A sequence's part of a step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Place {
    /// Rows that are kept.
    pub start: usize,
    /// Rows of the step.
    pub rows: usize,
}

/// A buffer that a step writes, as it is now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepBuffer {
    /// Which it is.
    pub id: BufferId,
    /// Whether somebody may still write it.
    pub in_use: bool,
}

impl StepBuffer {
    /// `buffer`.
    pub fn of(buffer: &impl DeviceBuffer) -> Self {
        Self {
            id: buffer.id(),
            in_use: buffer.in_use(),
        }
    }
}

/// What is kept of one sequence. It is shared by checkpoints and forks, and never written.
pub trait State<B: Backend>: 'static {
    /// Sizes and settings.
    type Params: Clone + fmt::Debug + PartialEq + Send + Sync;
    /// What is kept.
    type Kept: Clone + Send + Sync;
    /// What a step makes.
    type Step: Send;

    /// What is kept of no rows.
    fn empty(backend: &B, params: &Self::Params) -> Result<Self::Kept>;

    /// Room for a step.
    fn stage(
        backend: &B,
        params: &Self::Params,
        kept: &Self::Kept,
        at: Place,
    ) -> Result<Self::Step>;

    /// Room for a step whose rows are checked, of which any first part may be kept. By default, as [`stage`](Self::stage).
    fn stage_checked(
        backend: &B,
        params: &Self::Params,
        kept: &Self::Kept,
        at: Place,
    ) -> Result<Self::Step> {
        Self::stage(backend, params, kept, at)
    }

    /// The buffers of `step` that are kept, or may be, on whichever device. They also tell one sequence's step from another's, so whatever
    /// is kept belongs in buffers. Until nothing can write them any more, and unless they are still those that
    /// were staged, the step isn't published.
    fn buffers(step: &Self::Step) -> Vec<StepBuffer>;

    /// Whether a step at `at` may keep its first `accepted` rows, as what it decided while it ran says; a step that keeps another
    /// count fails before any state is kept. By default, any.
    fn accepts(params: &Self::Params, step: &Self::Step, at: Place, accepted: usize) -> bool {
        let _ = (params, step, at, accepted);
        true
    }

    /// Whether all that makes the first `accepted` rows of `step` whole has been recorded, such as the move of what is kept, so that they
    /// can be published. By default, yes.
    fn recorded(params: &Self::Params, step: &Self::Step, at: Place, accepted: usize) -> bool {
        let _ = (params, step, at, accepted);
        true
    }

    /// Whether the first `accepted` rows, at least one, can be kept without the rest.
    fn can_keep(params: &Self::Params, step: &Self::Step, at: Place, accepted: usize) -> bool;

    /// What is kept then, of `kept` and the step. It can't fail.
    fn kept(
        backend: &B,
        params: &Self::Params,
        kept: Self::Kept,
        step: Self::Step,
        at: Place,
        accepted: usize,
    ) -> Self::Kept;
}

/// A state's gradients, as a backward has them.
pub trait StateBack<B: Backend>: State<B> {
    /// The gradient of what one sequence's step wrote, `f32`. A stage that reads the step's rows adds to it; the stage that wrote
    /// them takes it.
    type Written: Send;
    /// A sequence's gradient of what it keeps, by the chunks that wrote it, `f32`: a later chunk's stage that reads what is kept adds
    /// to it, and an earlier chunk's writer begins its [`Written`](Self::Written) with its own part.
    type KeptGrad: Send;

    /// An empty gradient of what a sequence of `params`, in chunks at `chunks`, keeps.
    fn kept_grad(backend: &B, params: &Self::Params, chunks: &[Place]) -> Result<Self::KeptGrad>;

    /// The part of `grad` of the chunk at `chunk`, which later chunks' readers gave, taken: none if none gave any.
    fn take_kept(grad: &mut Self::KeptGrad, chunk: Place) -> Option<Self::Written>;
}

/// A state whose step's part a backward reads after the step is published: copied as the step's readers see it.
pub trait Freeze<B: Backend>: State<B> {
    /// A copy of `step`, staged from `kept`, encoded into `batch`: a step that its readers read, with `kept` as it is now, as they read
    /// `step`, whatever publishing `step` then does.
    fn freeze(
        backend: &B,
        batch: &mut B::Batch,
        params: &Self::Params,
        kept: &Self::Kept,
        step: &Self::Step,
    ) -> Result<Self::Step>;
}

/// Where each sequence's rows begin among a step's, of `held`, each sequence's state.
pub fn starts<B: Backend, S: State<B>>(held: &[Held<'_, B, S>]) -> Vec<usize> {
    let mut start = 0;
    (held.iter())
        .map(|held| {
            let first = start;
            start += held.at.rows;
            first
        })
        .collect()
}

/// The step's part of a state, as far as a stage may use it.
#[derive(Debug)]
pub enum Access<'a, T> {
    /// Not at all.
    None,
    /// To read, as another stage wrote it.
    Read(&'a T),
    /// To write, and to read then.
    Write(&'a mut T),
}

impl<T> Access<'_, T> {
    /// The step's part, if it may be used.
    pub fn get(&self) -> Option<&T> {
        match self {
            Self::None => None,
            Self::Read(step) => Some(step),
            Self::Write(step) => Some(step),
        }
    }
}

/// A state of one sequence, as a stage has it.
pub struct Held<'a, B: Backend, S: State<B>> {
    /// Sizes and settings.
    pub params: &'a S::Params,
    /// What is kept.
    pub kept: &'a S::Kept,
    /// The step's part.
    pub step: Access<'a, S::Step>,
    /// Where the sequence is.
    pub at: Place,
}

impl<B: Backend, S: State<B>> Held<'_, B, S> {
    /// The same, for a shorter time.
    pub fn reborrow(&mut self) -> Held<'_, B, S> {
        Held {
            params: self.params,
            kept: self.kept,
            step: match &mut self.step {
                Access::None => Access::None,
                Access::Read(step) => Access::Read(step),
                Access::Write(step) => Access::Write(step),
            },
            at: self.at,
        }
    }
}
