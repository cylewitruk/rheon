//! A state that another device keeps.

use std::{
    fmt,
    marker::PhantomData,
    sync::{Arc, Weak},
};

use rheon_core::{Backend, Error, Result};
use rheon_devices::Opens;
use rheon_states::{Access, Held, Place, State, StepBuffer};
use rheon_topology::{DeviceId, DeviceRef};

use crate::ElsewhereError;

/// The state `S` of a model on another backend, kept on backend `C`: nothing of it crosses.
///
/// What is kept outlives the device: a checkpoint that somebody still has keeps no engine from ending. A step needs the device.
pub struct StateElsewhere<C, S>(PhantomData<fn() -> (C, S)>);

/// Settings of [`StateElsewhere`]: those of the state, `P`, and where it is kept. Two are alike if they say the same of one device.
pub struct StateParams<C, P> {
    device: DeviceId,
    backend: Weak<C>,
    /// The state's.
    pub inner: P,
}

impl<C, P> StateParams<C, P> {
    /// Of a state with settings `inner` on `device`, whose backend is `backend`.
    pub fn new<D: Opens<Backend = C>>(device: &DeviceRef<D>, backend: &Arc<C>, inner: P) -> Self {
        Self {
            device: device.id().clone(),
            backend: Arc::downgrade(backend),
            inner,
        }
    }

    /// Where it is kept.
    pub const fn device(&self) -> &DeviceId {
        &self.device
    }

    fn backend(&self) -> Result<Arc<C>> {
        let ended = || Error::request(ElsewhereError::Ended(self.device.name()));
        self.backend.upgrade().ok_or_else(ended)
    }
}

impl<C, P: Clone> Clone for StateParams<C, P> {
    fn clone(&self) -> Self {
        Self {
            device: self.device.clone(),
            backend: Weak::clone(&self.backend),
            inner: self.inner.clone(),
        }
    }
}

impl<C, P: PartialEq> PartialEq for StateParams<C, P> {
    fn eq(&self, other: &Self) -> bool {
        self.device == other.device && self.inner == other.inner
    }
}

impl<C, P: fmt::Debug> fmt::Debug for StateParams<C, P> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StateParams")
            .field("device", &self.device)
            .field("inner", &self.inner)
            .finish_non_exhaustive()
    }
}

/// What a step makes of [`StateElsewhere`]: what it makes of the state, `T`, and the backend that it is on.
pub struct StepElsewhere<C, T> {
    backend: Arc<C>,
    inner: T,
}

impl<B: Backend, C: Backend, S: State<C>> State<B> for StateElsewhere<C, S> {
    type Params = StateParams<C, S::Params>;
    type Kept = S::Kept;
    type Step = StepElsewhere<C, S::Step>;

    fn empty(_: &B, params: &Self::Params) -> Result<S::Kept> {
        S::empty(&*params.backend()?, &params.inner)
    }

    fn stage(_: &B, params: &Self::Params, kept: &S::Kept, at: Place) -> Result<Self::Step> {
        let backend = params.backend()?;
        let inner = S::stage(&backend, &params.inner, kept, at)?;
        Ok(StepElsewhere { backend, inner })
    }

    fn stage_checked(
        _: &B,
        params: &Self::Params,
        kept: &S::Kept,
        at: Place,
    ) -> Result<Self::Step> {
        let backend = params.backend()?;
        let inner = S::stage_checked(&backend, &params.inner, kept, at)?;
        Ok(StepElsewhere { backend, inner })
    }

    fn buffers(step: &Self::Step) -> Vec<StepBuffer> {
        S::buffers(&step.inner)
    }

    fn accepts(params: &Self::Params, step: &Self::Step, at: Place, accepted: usize) -> bool {
        S::accepts(&params.inner, &step.inner, at, accepted)
    }

    fn recorded(params: &Self::Params, step: &Self::Step, at: Place, accepted: usize) -> bool {
        S::recorded(&params.inner, &step.inner, at, accepted)
    }

    fn can_keep(params: &Self::Params, step: &Self::Step, at: Place, accepted: usize) -> bool {
        S::can_keep(&params.inner, &step.inner, at, accepted)
    }

    fn kept(
        _: &B,
        params: &Self::Params,
        kept: S::Kept,
        step: Self::Step,
        at: Place,
        accepted: usize,
    ) -> S::Kept {
        let StepElsewhere { backend, inner } = step;
        S::kept(&backend, &params.inner, kept, inner, at, accepted)
    }
}

impl<C: Backend, S: State<C>> StateElsewhere<C, S> {
    /// `held` as the state that it is on its device: for a mixer that records there what reads and writes it.
    pub fn there<'s, B: Backend>(held: &'s mut Held<'_, B, Self>) -> Held<'s, C, S> {
        Held {
            params: &held.params.inner,
            kept: held.kept,
            step: match &mut held.step {
                Access::None => Access::None,
                Access::Read(step) => Access::Read(&step.inner),
                Access::Write(step) => Access::Write(&mut step.inner),
            },
            at: held.at,
        }
    }
}
