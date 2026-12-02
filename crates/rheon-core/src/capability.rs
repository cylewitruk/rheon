//! Capability requirements as traits.
//!
//! A capability states what it needs from the rest of the engine as trait bounds on these traits, so a
//! combination that can't work fails to compile, with a message naming what's missing. A bound only records
//! that a crate claims a property; fixtures prove it. What depends on the actual model, hardware or
//! configuration is checked when the engine is built.

use crate::{Architecture, Backend, ExpertStore, Result, SequenceState};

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

/// An architecture that is exact on backend `B`: every kernel it uses there is deterministic and independent
/// of batch width and composition, as exact mode requires.
///
/// The architecture's crate implements it where `B` has the exact form of each op family the architecture
/// uses, so neither the backend nor the family names the model.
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
