//! Completions resolved from the host, shared by backends whose completion points need no device support.

use std::sync::{Arc, Condvar, Mutex, PoisonError};

use crate::{Error, Result, backend};

/// Outcome shared by a completion's handles. Failures are shared, not re-wrapped, along a chain of waits.
pub type Outcome = std::result::Result<(), Arc<Error>>;

/// A one-shot completion point, created only with its producer.
#[derive(Clone, Debug)]
pub struct Completion(Arc<State>);

#[derive(Debug, Default)]
struct State {
    outcome: Mutex<Option<Outcome>>,
    resolved: Condvar,
}

impl Completion {
    fn resolve(&self, outcome: Outcome) {
        let mut slot = self
            .0
            .outcome
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if slot.is_none() {
            *slot = Some(outcome);
            self.0.resolved.notify_all();
        }
    }

    /// Blocks the calling thread until resolved, and returns the outcome as its producer gave it.
    pub fn wait_outcome(&self) -> Outcome {
        let slot = self
            .0
            .outcome
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let slot = self
            .0
            .resolved
            .wait_while(slot, |o| o.is_none())
            .unwrap_or_else(PoisonError::into_inner);
        slot.clone().unwrap_or(Ok(()))
    }
}

impl backend::Completion for Completion {
    fn poll(&self) -> Option<Result<()>> {
        let slot = self
            .0
            .outcome
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        slot.clone().map(|o| o.map_err(Error::Upstream))
    }

    fn wait_host(&self) -> Result<()> {
        self.wait_outcome().map_err(Error::Upstream)
    }
}

/// The single producer of a completion. Dropping it unresolved fails the completion with [`Error::Abandoned`];
/// queued batches hold one, so a stopped queue fails them rather than hanging.
#[derive(Debug)]
pub struct Signal(Option<Completion>);

impl Signal {
    /// A signal and the completion it resolves.
    pub fn new() -> (Self, Completion) {
        let completion = Completion(Arc::default());
        (Self(Some(completion.clone())), completion)
    }

    /// Resolves the completion with an outcome that may be shared with others.
    pub fn resolve(mut self, outcome: Outcome) {
        if let Some(completion) = self.0.take() {
            completion.resolve(outcome);
        }
    }
}

impl backend::Signal for Signal {
    fn complete(self, outcome: Result<()>) {
        self.resolve(outcome.map_err(Arc::new));
    }
}

impl Drop for Signal {
    fn drop(&mut self) {
        if let Some(completion) = self.0.take() {
            completion.resolve(Err(Arc::new(Error::Abandoned)));
        }
    }
}
