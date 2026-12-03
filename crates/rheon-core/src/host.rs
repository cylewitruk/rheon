//! What backends share: completions that are resolved from the host, and memories that hold several buffers.

use std::{
    collections::{BTreeMap, btree_map::Entry},
    sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError},
};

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

/// How far the live handles of one memory reach. Bytes past all of them are given out, to one at a time. Each handle counts from when it's
/// made until its last use has ended.
#[derive(Debug)]
pub struct Reach {
    len: usize,
    /// The ends of the handles, each with how many end there.
    ends: Mutex<BTreeMap<usize, usize>>,
}

impl Reach {
    /// A memory of `len` bytes, without a handle.
    pub const fn new(len: usize) -> Self {
        Self {
            len,
            ends: Mutex::new(BTreeMap::new()),
        }
    }

    /// Counts a handle that ends at `end`.
    pub fn add(&self, end: usize) {
        *self.lock().entry(end).or_default() += 1;
    }

    /// Counts a handle of `bytes` from `end` on, and returns where it ends; `None` if they don't fit, or a handle reaches further than
    /// `end`.
    pub fn add_after(&self, end: usize, bytes: usize) -> Option<usize> {
        let mut ends = self.lock();
        let last = ends.last_key_value().map_or(0, |(end, _)| *end);
        let next = end.checked_add(bytes).filter(|next| *next <= self.len)?;
        if last > end {
            return None;
        }
        *ends.entry(next).or_default() += 1;
        Some(next)
    }

    /// Takes back a handle that ends at `end`.
    pub fn release(&self, end: usize) {
        let mut ends = self.lock();
        if let Entry::Occupied(mut count) = ends.entry(end) {
            *count.get_mut() -= 1;
            if *count.get() == 0 {
                count.remove();
            }
        }
    }

    fn lock(&self) -> MutexGuard<'_, BTreeMap<usize, usize>> {
        self.ends.lock().unwrap_or_else(PoisonError::into_inner)
    }
}
