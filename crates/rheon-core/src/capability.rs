//! Capability requirements as traits.
//!
//! A capability states what it needs from the rest of the engine as trait bounds on these traits, so a
//! combination that can't work fails to compile, with a message naming what's missing. A bound only records
//! that a crate claims a property; fixtures prove it. What depends on the actual model, hardware or
//! configuration is checked when the engine is built.

use std::{ops::Range, sync::Arc};

use crate::{
    Architecture, Backend, Boundary, Cut, ExpertStore, FreezeStep, ParamKey, ParamUse, Queue,
    Result, SequenceState,
    ir::{self, Back, Backward, Bindings, Block, Stage, StepPlan, Training},
    lower::{Captures, LowerCx},
    params::Lent,
};

/// An architecture with a multi-token-prediction head, which speculative MTP decoding drafts with. Its state
/// must roll back, which every [`SequenceState`] can through its checkpoints.
///
/// ```compile_fail
/// use rheon_core::{Architecture, Backend, capability::MtpHead};
///
/// fn speculate<B: Backend, A: MtpHead<B>>() {}
/// // Any architecture isn't enough: this one hasn't declared an MTP head.
/// fn plain<B: Backend, A: Architecture<B>>() {
///     speculate::<B, A>();
/// }
/// ```
#[diagnostic::on_unimplemented(
    message = "`{Self}` has no MTP head, so it can't be used for speculative MTP decoding",
    label = "this architecture doesn't implement `MtpHead`"
)]
pub trait MtpHead<B: Backend>: Architecture<B> {}

/// Sequence state whose checkpoints can be written out and read back, for durable checkpoints. An
/// in-memory [`SequenceState::Checkpoint`] alone isn't enough.
///
/// ```compile_fail
/// use rheon_core::{SequenceState, capability::Persist};
///
/// fn durable<S: Persist>() {}
/// fn in_memory_only<S: SequenceState>() {
///     durable::<S>();
/// }
/// ```
#[diagnostic::on_unimplemented(
    message = "`{Self}` can't be checkpointed durably",
    label = "this sequence state doesn't implement `Persist`"
)]
pub trait Persist: SequenceState {
    /// Version of the written format. Reading a different version fails.
    const FORMAT_VERSION: u32;

    /// Appends `checkpoint`, in format [`FORMAT_VERSION`](Self::FORMAT_VERSION), to `out`.
    fn save(checkpoint: &Self::Checkpoint, out: &mut Vec<u8>) -> Result<()>;

    /// Reads a checkpoint written by [`save`](Self::save).
    fn load(bytes: &[u8]) -> Result<Self::Checkpoint>;
}

/// An architecture that is exact on backend `B`: under fixed arithmetic, every kernel it uses there is deterministic
/// and a row's bytes don't depend on the other rows of a call, nor on how a prompt is cut, as exact mode requires.
/// Arithmetic chosen by a step's shape is outside the claim.
///
/// Whoever composes the architecture implements it where its pieces and `B`'s op families claim their exact forms, so
/// neither the backend nor the family names the model.
///
/// ```compile_fail
/// use rheon_core::{Architecture, Backend, capability::ExactOn};
///
/// fn exact<B: Backend, A: ExactOn<B>>() {}
/// fn any_architecture<B: Backend, A: Architecture<B>>() {
///     exact::<B, A>();
/// }
/// ```
#[diagnostic::on_unimplemented(
    message = "`{Self}` isn't exact on backend `{B}`",
    label = "exact mode needs `ExactOn` for this model, its quantization and this backend"
)]
pub trait ExactOn<B: Backend>: Architecture<B> {}

/// An expert store that accepts prefetch hints, which a predictor such as router lookahead needs.
///
/// ```compile_fail
/// use rheon_core::{Backend, ExpertStore, capability::Hinted};
///
/// fn predict<B: Backend, S: Hinted<B>>() {}
/// fn any_store<B: Backend, S: ExpertStore<B>>() {
///     predict::<B, S>();
/// }
/// ```
#[diagnostic::on_unimplemented(
    message = "expert store `{Self}` doesn't accept prefetch hints",
    label = "a predictor needs a store that implements `Hinted`"
)]
pub trait Hinted<B: Backend>: ExpertStore<B> {
    /// Hints at likely future requests for experts `ids` of `layer`, served after demand reads.
    fn hint(&self, layer: u16, ids: &[u16]);
}

/// A store whose records are loaded for the life of the store.
#[diagnostic::on_unimplemented(
    message = "expert store `{Self}` does not keep resident records on `{B}`",
    label = "this does not implement `ResidentStore<{B}>`"
)]
pub trait ResidentStore<B: Backend>: ExpertStore<B> {}

impl<B: Backend, S: ResidentStore<B>> ResidentStore<B> for Arc<S> {}

/// An architecture that makes statistics of its rows on backend `B`: it lowers [`Block::Stats`] and [`Block::HeadStats`] stages, with
/// its own head, so that a term on the head or a cap on its scores stays. Every kind of training update needs it; its bounds are the
/// statistics families, which a backend without backward passes may still have.
///
/// ```compile_fail
/// use rheon_core::{Architecture, Backend, capability::Stats};
///
/// fn statistics<B: Backend, A: Stats<B>>() {}
/// fn any_architecture<B: Backend, A: Architecture<B>>() {
///     statistics::<B, A>();
/// }
/// ```
#[diagnostic::on_unimplemented(
    message = "`{Self}` can't make statistics of its rows on backend `{B}`",
    label = "training needs `Stats` for this model, its parts and this backend"
)]
pub trait Stats<B: Backend>: Architecture<B> {
    /// Whether `block`, a statistics stage, is one this architecture lowers.
    fn owns_stats(&self, block: &Block) -> bool;

    /// Encodes `stage`. Only called for a block this architecture [owns](Self::owns_stats).
    fn lower_stats(&self, stage: &Stage, cx: &mut LowerCx<'_, B, Self::State>) -> Result<()>;

    /// What a plan of statistics alone over `rows` rows asks of it, as its plan's context takes it: how its head takes the rows.
    fn statistics(&self, rows: usize) -> Result<Training>;
}

/// An architecture whose stages' backwards run on backend `B`: it lowers the [`Block::Back`] stages of its own blocks. A separate
/// capability from [`Architecture`], so that a backend without backward passes still runs the model; an update that runs backward
/// needs it.
///
/// ```compile_fail
/// use rheon_core::{Backend, capability::{Stats, Trains}};
///
/// fn backward<B: Backend, A: Trains<B>>() {}
/// // Statistics alone aren't enough: updates from forwards only need no more.
/// fn forwards_only<B: Backend, A: Stats<B>>() {
///     backward::<B, A>();
/// }
/// ```
#[diagnostic::on_unimplemented(
    message = "`{Self}` can't run backward passes on backend `{B}`",
    label = "an update that runs backward needs `Trains` for this model, its parts and this backend"
)]
pub trait Trains<B: Backend>: Stats<B, State: FreezeStep<B>> {
    /// A use's gradient in progress, of one trained record.
    type Grads: Send;
    /// A use's gradient over one step, its partial: tensors in `f32`.
    type Gradient: Send;
    /// A trained record, as an update rebuilds it.
    type Record: Send;
    /// The gradient of what one sequence's step wrote of a state.
    type Written: Send;
    /// A sequence's gradient of what a state keeps, by the chunks that wrote it.
    type KeptGrad: Send;

    /// Where a training forward submits a segment or lands on the host.
    fn forward_cuts(&self, forward: &StepPlan<B>) -> Vec<Cut> {
        ir::part_cuts(forward, forward)
    }

    /// What a training forward's host does before stage `stage` at a landing.
    fn training_land<Q: Queue<B>>(
        &self,
        at: &mut Boundary<'_, B, Q>,
        plan: &StepPlan<B>,
        stage: usize,
        values: &mut Bindings<B>,
        captures: &mut Captures<B>,
    ) -> Result<()> {
        let _ = (plan, stage, values, captures);
        at.wait()
    }

    /// Lands any device values of a completed forward that the backward reads on the host.
    fn finish_forward(
        &self,
        plan: &StepPlan<B>,
        backward: &Backward<B>,
        values: &mut Bindings<B>,
        captures: &mut Captures<B>,
    ) -> Result<()> {
        let _ = (plan, backward, values, captures);
        Ok(())
    }

    /// An empty sequence's state, of its current version.
    fn state(&self) -> Result<Self::State>;

    /// What a training plan over `rows` rows that trains `keys` asks of it, as its plan's context takes it: where its plans use
    /// them, and how its head takes the rows for what the backward is asked. Fails on a key it has no record for, or whose record has
    /// no tensors to step and rebuild.
    fn uses(&self, keys: &[ParamKey], rows: usize) -> Result<Training>;

    /// As [`uses`](Self::uses), with parameters contributed by passes before head planning.
    /// An architecture whose head has a budget uses all of them to decide its backward operands.
    fn uses_alongside(&self, keys: &[ParamKey], rows: usize, _: &[ParamUse]) -> Result<Training> {
        self.uses(keys, rows)
    }

    /// A gradient in progress for `key`'s record, with no rows yet.
    fn grads(&self, key: &ParamKey) -> Result<Self::Grads>;

    /// Encodes the end of `grads`, and gives its partial.
    fn finish(&self, batch: &mut B::Batch, grads: Self::Grads) -> Result<Self::Gradient>;

    /// The tensors of `gradient`, given away, in the order of its record's [`params`](Self::params).
    fn gradients(gradient: Self::Gradient) -> Vec<B::Buffer>;

    /// The trainable tensors of `key`'s record, `f32`.
    fn params(&self, key: &ParamKey) -> Result<Vec<&B::Buffer>>;

    /// `key`'s record rebuilt with new tensors `params`, in the order of [`params`](Self::params).
    fn rebuilt(&self, key: &ParamKey, params: Vec<B::Buffer>) -> Result<Self::Record>;

    /// Each state's gradient of what a sequence in chunks at `chunks` (the rows each covers) keeps, empty, of those of `states`;
    /// none for another, or one no backward reads.
    fn kept_grads(
        &self,
        states: &[u16],
        chunks: &[Range<usize>],
    ) -> Result<Vec<Option<Self::KeptGrad>>>;

    /// The part of `grad` of the chunk of rows `chunk`, which later chunks' readers gave, taken, as the place of what that chunk wrote
    /// begins: none if none gave any.
    fn take_kept(grad: &mut Self::KeptGrad, chunk: Range<usize>) -> Option<Self::Written>;

    /// Takes `records` in place of its own, all of them or, if one fails, none, and with them an identity of its own.
    fn publish(&mut self, records: Vec<(ParamKey, Self::Record)>) -> Result<()>;

    /// Whether `back`, the backward of a stage, is one this architecture lowers.
    fn owns_back(&self, back: &Back) -> bool;

    /// Encodes `stage`, a backward, adding its parameters' gradients to those `grads` lends. Only called for one this architecture
    /// [owns](Self::owns_back).
    fn lower_back(
        &self,
        stage: &Stage,
        grads: &impl Lent<Self::Grads, Self::Written, Self::KeptGrad>,
        cx: &mut LowerCx<'_, B, Self::State>,
    ) -> Result<()>;
}
