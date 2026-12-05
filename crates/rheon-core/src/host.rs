//! What backends share: completions that are resolved from the host, and memories that hold several buffers.

use std::{
    collections::{BTreeMap, btree_map::Entry},
    mem,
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
    slot: Mutex<Slot>,
    resolved: Condvar,
}

/// The outcome, once there is one, and the gates to tell of it until then: each with whether it waits for success.
#[derive(Debug, Default)]
struct Slot {
    outcome: Option<Outcome>,
    gates: Vec<(Arc<Gate>, bool)>,
}

/// Wakes a thread once each completion it waits for has succeeded, or one, or one it watches, has failed.
#[derive(Debug, Default)]
struct Gate {
    /// How many it waits for are left, and whether one has failed.
    state: Mutex<(usize, bool)>,
    changed: Condvar,
}

impl Gate {
    fn lock(&self) -> MutexGuard<'_, (usize, bool)> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Tells of an outcome of what it waits for, if `waits`, or watches.
    fn tell(&self, outcome: &Outcome, waits: bool) {
        let mut state = self.lock();
        match outcome {
            Ok(()) if waits => state.0 = state.0.saturating_sub(1),
            Ok(()) => return,
            Err(_) => state.1 = true,
        }
        drop(state);
        self.changed.notify_one();
    }
}

impl Completion {
    fn lock(&self) -> MutexGuard<'_, Slot> {
        self.0.slot.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn resolve(&self, outcome: Outcome) {
        let mut slot = self.lock();
        if slot.outcome.is_none() {
            let gates = mem::take(&mut slot.gates);
            for (gate, waits) in &gates {
                gate.tell(&outcome, *waits);
            }
            slot.outcome = Some(outcome);
            drop(slot);
            self.0.resolved.notify_all();
        }
    }

    /// Blocks the calling thread until resolved, and returns the outcome as its producer gave it.
    pub fn wait_outcome(&self) -> Outcome {
        let slot = self.lock();
        let slot = self
            .0
            .resolved
            .wait_while(slot, |slot| slot.outcome.is_none())
            .unwrap_or_else(PoisonError::into_inner);
        slot.outcome.clone().unwrap_or(Ok(()))
    }

    /// Blocks the calling thread until each of `waits` has succeeded, and returns true; or until one of them, or of `watched`, has
    /// failed, and returns false.
    pub fn wait_all(waits: &[Self], watched: &[Self]) -> bool {
        let now = |completion: &Self| completion.lock().outcome.as_ref().map(Result::is_ok);
        if waits.iter().all(|wait| now(wait) == Some(true)) {
            return !watched.iter().any(|part| now(part) == Some(false));
        }
        let gate = Arc::new(Gate::default());
        gate.lock().0 = waits.len();
        let all = || {
            waits
                .iter()
                .map(|c| (c, true))
                .chain(watched.iter().map(|c| (c, false)))
        };
        for (completion, waits) in all() {
            let mut slot = completion.lock();
            match &slot.outcome {
                Some(outcome) => gate.tell(outcome, waits),
                None => slot.gates.push((Arc::clone(&gate), waits)),
            }
        }
        let state = gate.lock();
        let state = gate
            .changed
            .wait_while(state, |(left, failed)| *left > 0 && !*failed);
        let failed = state.unwrap_or_else(PoisonError::into_inner).1;
        // What is still to come doesn't tell this gate.
        for (completion, _) in all() {
            completion
                .lock()
                .gates
                .retain(|(other, _)| !Arc::ptr_eq(other, &gate));
        }
        !failed
    }
}

impl backend::Completion for Completion {
    fn poll(&self) -> Option<Result<()>> {
        let slot = self.lock();
        slot.outcome.clone().map(|o| o.map_err(Error::Upstream))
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

#[cfg(test)]
mod tests {
    use std::{
        slice,
        sync::Arc,
        thread,
        time::{Duration, Instant},
    };

    use super::{Completion, Error, Outcome, Signal};

    fn failed() -> Outcome {
        Err(Arc::new(Error::Unassigned))
    }

    /// Gates that a completion still tells.
    fn gates(completion: &Completion) -> usize {
        completion.lock().gates.len()
    }

    /// Waits, up to a few seconds, until a gate waits for `completion`.
    fn registered(completion: &Completion) {
        let until = Instant::now() + Duration::from_secs(5);
        while gates(completion) == 0 {
            assert!(Instant::now() < until, "nothing waits for it");
            thread::yield_now();
        }
    }

    /// True once every wait has succeeded, whenever each does; false once one, or one watched, has failed.
    #[test]
    fn wait_all_is_told_by_each() {
        let (first, one) = Signal::new();
        let (second, two) = Signal::new();
        let (_running, watched) = Signal::new();
        first.resolve(Ok(()));
        let waits = [one.clone(), two.clone()];
        let waiting = {
            let watched = watched.clone();
            thread::spawn(move || Completion::wait_all(&waits, &[watched]))
        };
        registered(&two);
        second.resolve(Ok(()));
        assert!(waiting.join().unwrap());
        assert_eq!(gates(&watched), 0);
        let (dropped, abandoned) = Signal::new();
        let waiting = {
            let abandoned = abandoned.clone();
            thread::spawn(move || Completion::wait_all(&[abandoned], &[]))
        };
        registered(&abandoned);
        drop(dropped);
        assert!(!waiting.join().unwrap());
        let (_producer, never) = Signal::new();
        let (failing, part) = Signal::new();
        failing.resolve(failed());
        assert!(!Completion::wait_all(&[never], &[part]));
    }

    /// Waits that end early leave nothing behind on what is still to come.
    #[test]
    fn early_ends_leave_no_gates() {
        let (_producer, never) = Signal::new();
        for _ in 0..3 {
            let (failing, part) = Signal::new();
            failing.resolve(failed());
            assert!(!Completion::wait_all(slice::from_ref(&never), &[part]));
            let (failing, part) = Signal::new();
            let waiting = {
                let never = never.clone();
                thread::spawn(move || Completion::wait_all(&[never], &[part]))
            };
            registered(&never);
            failing.resolve(failed());
            assert!(!waiting.join().unwrap());
        }
        assert_eq!(gates(&never), 0);
    }
}
