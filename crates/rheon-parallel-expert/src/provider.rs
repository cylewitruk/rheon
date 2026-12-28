//! What runs a model's experts beside the device that the model runs on: a provider at work ([`Provides`]), what of a layer is one
//! target's ([`Share`]), and that share while it is [`Underway`].

use std::{
    collections::BTreeMap,
    sync::Arc,
    time::{Duration, Instant},
};

use rheon_core::{
    Activations, Backend, Error, PickId, Picks, RecordArithmetic, Result, Routing, error::Cause,
};
use rheon_layers::moe::{PickRows, Sum};
use rheon_transport::{TransportError, once_free};

use crate::{
    Acknowledged, BackwardId, BackwardShare, Marks, Never, PickGradients, Placement, SplitError,
};

/// What one target is to run of one layer in one step.
pub struct Share<'a, B: Backend> {
    /// The backend that the model runs on.
    pub backend: &'a B,
    /// The step, counted from 1.
    pub step: u64,
    /// The captured chunk and original block when a training step sends this share.
    pub id: Option<BackwardId>,
    /// The layer.
    pub layer: u16,
    /// The target, by the number that the provider which has it gives it: the placement's, but within a provider made of others.
    pub target: u16,
    /// The target, by the number that the placement gives it, as reports and failures name it.
    pub placed: u16,
    /// The weights that the experts' products use.
    pub arithmetic: &'a RecordArithmetic,
    /// What it is given, in expert order: never empty.
    pub picks: &'a Picks,
    /// The rows that the layer's experts read, which are done.
    pub x: &'a B::Buffer,
    /// What a row of these, and one of the output, is.
    pub activations: Activations,
    /// Where exchanges are timed.
    pub marks: &'a Arc<Marks>,
    /// When its work began.
    pub begun: Instant,
}

/// A provider at work: what runs the experts that a [`Placement`] gives to other targets than the model's own part, which is 0 and stays
/// the pass's ([`ExpertParallel`](crate::ExpertParallel)).
///
/// The pass gives each target its [`Share`] of a layer, all of them before the model's device runs an expert of the layer, and adds the
/// results up in the model's order. A target makes one row for each pick of its share, in their order.
#[diagnostic::on_unimplemented(
    message = "`{Self}` doesn't provide experts to a model on the backend `{B}`",
    note = "a provider at work implements `rheon_parallel_expert::Provides`, as `Linked` does"
)]
pub trait Provides<B: Backend>: Send + Sync + 'static {
    /// A share that was sent.
    type Underway<'a>: Underway<B>;
    /// Rows that come back where the device reads them; [`Never`] if they are always written into the step's.
    type Landed: Placed<B>;

    /// Tells every target which experts it runs, once the model's engine is made, and waits until each is ready. What each says of its
    /// guesser, by target; one that isn't listed has none.
    fn placed(&self, placement: &Placement) -> Result<BTreeMap<u16, Acknowledged>>;

    /// Sends `share` so that its rows land where the device reads them. `None`, sending nothing, to have them written into the step's
    /// rows instead: by default always, and always unless it is the `first` of its layer to land, as a combine reads one such; the pass
    /// refuses a second.
    fn land(&self, share: &Share<'_, B>, first: bool) -> Result<Option<Self::Landed>> {
        let _ = (share, first);
        Ok(None)
    }

    /// Sends what of `share` goes elsewhere, whose results come into `rows`, one a pick. Whatever is sent is claimed by somebody before
    /// this returns, so that it is finished also if the step goes no further.
    fn send(&self, share: &Share<'_, B>, rows: &mut B::Buffer) -> Result<Self::Underway<'_>>;

    /// Tells every target that no more comes, by `until` if given. Every one is told; the first failure is returned. Again, it does
    /// nothing.
    fn stop(&self, until: Option<Instant>) -> Result<()>;

    /// Fails whatever waits for this rank, at once, for `why`: called before a failed rank cleans up.
    fn abort(&self, why: &str);

    /// Ends it, by `until` if given, once nothing else uses it.
    fn finish(self, until: Option<Instant>) -> Result<()>;
}

/// A provider whose owners can differentiate frozen resident experts.
///
/// ```compile_fail,E0277
/// use rheon_core::Backend;
/// use rheon_parallel_expert::{Provides, ProvidesBackward};
///
/// fn needs_backward<B: Backend, P: ProvidesBackward<B>>() {}
/// fn can_provide<B: Backend, P: Provides<B>>() {
///     needs_backward::<B, P>();
/// }
/// ```
#[diagnostic::on_unimplemented(
    message = "`{Self}` doesn't provide expert backwards on backend `{B}`",
    label = "a training pass needs `ProvidesBackward<{B}>`"
)]
pub trait ProvidesBackward<B: Backend>: Provides<B> {
    /// Sends a frozen backward and starts claiming its reply before returning.
    /// The completion covers every requested output, including reply validation.
    /// A copying provider calls `read` for the finished host rows. A device-local provider can use the buffers directly.
    fn send_backward<'a>(
        &self,
        backend: &B,
        share: &BackwardShare<'_, &B::Buffer>,
        read: impl FnOnce() -> Result<(&'a [u8], &'a [u8])>,
        out: PickGradients<&mut B::Buffer>,
    ) -> Result<B::Completion>;
}

impl<B: Backend> ProvidesBackward<B> for () {
    fn send_backward<'a>(
        &self,
        _: &B,
        share: &BackwardShare<'_, &B::Buffer>,
        _: impl FnOnce() -> Result<(&'a [u8], &'a [u8])>,
        _: PickGradients<&mut B::Buffer>,
    ) -> Result<B::Completion> {
        Err(Error::contract(crate::ExchangeError::Link {
            peer: share.target,
        }))
    }
}

/// A target's share of a layer, sent. Dropping it leaves nothing for the next step to find.
pub trait Underway<B: Backend> {
    /// Runs what of `share` is for the model's own device, recorded in the model's `batch`. Every share of the layer has been sent.
    fn run_here(
        &mut self,
        share: &Share<'_, B>,
        batch: &mut B::Batch,
        rows: &mut B::Buffer,
    ) -> Result<()> {
        let _ = (share, batch, rows);
        Ok(())
    }

    /// Has `batch`, which isn't submitted yet, wait for what was sent, and keep what has to live until it is done; then `rows` hold every
    /// result. It waits for nothing itself.
    ///
    /// The pass holds `rows` to their length. That each row is its pick's, computed as the share's arithmetic says, and that the batch waits
    /// for all of them is the provider's to keep: nothing else notices.
    fn receive(self, backend: &B, batch: &mut B::Batch, rows: &mut B::Buffer) -> Result<()>;
}

/// Rows that a target makes where the device reads them, for the combine of their layer.
pub trait Placed<B: Backend>: Send + 'static {
    /// Combines `parts` and the outputs of `picks`, which these are: the batch waits for them, and keeps them until it is done.
    #[expect(clippy::too_many_arguments, reason = "the operands of a combine")]
    fn combine(
        &self,
        backend: &B,
        batch: &mut B::Batch,
        activations: &Activations,
        route: &Routing,
        parts: &[PickRows<'_, B>],
        picks: &[PickId],
        sum: Sum<'_, B>,
        out: &mut B::Buffer,
    ) -> Result<()>;
}

impl<B: Backend> Underway<B> for Never {
    fn receive(self, _: &B, _: &mut B::Batch, _: &mut B::Buffer) -> Result<()> {
        match self {}
    }
}

impl<B: Backend> Placed<B> for Never {
    fn combine(
        &self,
        _: &B,
        _: &mut B::Batch,
        _: &Activations,
        _: &Routing,
        _: &[PickRows<'_, B>],
        _: &[PickId],
        _: Sum<'_, B>,
        _: &mut B::Buffer,
    ) -> Result<()> {
        match *self {}
    }
}

/// Nobody: the model's own device runs every expert.
impl<B: Backend> Provides<B> for () {
    type Underway<'a> = Never;
    type Landed = Never;

    fn placed(&self, _: &Placement) -> Result<BTreeMap<u16, Acknowledged>> {
        Ok(BTreeMap::new())
    }

    fn send(&self, share: &Share<'_, B>, _: &mut B::Buffer) -> Result<Never> {
        let target = share.target;
        Err(Error::contract(SplitError::Target { target }))
    }

    fn stop(&self, _: Option<Instant>) -> Result<()> {
        Ok(())
    }

    fn abort(&self, _: &str) {}

    fn finish(self, _: Option<Instant>) -> Result<()> {
        Ok(())
    }
}

/// A provider that is still used past its deadline.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("a provider of experts still used when it was to end")]
pub struct StillUsed;

/// Ends `provider` for `why`, in at most `within`, for a rank that failed: what waits for it fails at once, every target is told to stop,
/// and it is finished once nothing else uses it. A failure of these is left out, as the rank's own is told.
pub fn give_up<B: Backend, P: Provides<B>>(provider: Arc<P>, why: &str, within: Duration) {
    let until = Instant::now() + within;
    provider.abort(why);
    drop(provider.stop(Some(until)));
    drop(finish_when_free(provider, until));
}

/// Finishes `provider` by `until`, once nothing else uses it.
pub fn finish_when_free<B: Backend, P: Provides<B>>(
    provider: Arc<P>,
    until: Instant,
) -> Result<()> {
    let owned = when_free(provider, Some(until), P::abort)?;
    owned.finish(Some(until))
}

/// What `held` holds, once nothing else does. If something still does by `until`, it is given up with `abort`, told why, as what shares its
/// fate mustn't wait for it.
pub fn when_free<T>(
    held: Arc<T>,
    until: Option<Instant>,
    abort: impl FnOnce(&T, &str),
) -> Result<T> {
    once_free(held, until).map_err(|used| {
        abort(&used, &StillUsed.to_string());
        Error::Transport(TransportError::DeadlineLost(Cause::new(StillUsed)))
    })
}
