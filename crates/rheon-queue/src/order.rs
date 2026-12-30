//! Resolves batches in the order they were committed, whatever order they finish in.

use std::{
    collections::VecDeque,
    mem,
    sync::{Arc, Mutex, MutexGuard, PoisonError},
};

use rheon_core::{
    Error,
    error::Failures,
    host::{Outcome, Signal},
    unwind,
};

/// A queue's unresolved batches. Each normally holds `P` until just before it resolves: the leases it pins.
#[derive(Debug)]
pub struct Order<P>(Mutex<Pending<P>>);

#[derive(Debug)]
struct Pending<P> {
    /// Number of the first entry.
    first: u64,
    entries: VecDeque<Entry<P>>,
    /// Whether a thread is resolving entries. It takes on those that finish meanwhile.
    publishing: bool,
}

#[derive(Debug)]
struct Entry<P> {
    signal: Signal,
    pinned: P,
    finished: Option<(Outcome, bool)>,
}

impl<P> Order<P> {
    /// An order without batches.
    pub fn new() -> Arc<Self> {
        Arc::new(Self(Mutex::new(Pending {
            first: 0,
            entries: VecDeque::new(),
            publishing: false,
        })))
    }

    /// Whether every batch has left the pending list for publication.
    pub fn idle(&self) -> bool {
        self.lock().entries.is_empty()
    }

    /// Adds a batch, and passes its owner to `send` before another can be added. Returns what `send` returns, which
    /// may hold the owner. If `send` drops the owner, or unwinds, the batch finishes once the order is unlocked.
    pub fn add<R>(
        self: &Arc<Self>,
        signal: Signal,
        pinned: P,
        send: impl FnOnce(Owner<P>) -> R,
    ) -> R {
        // Declared before the lock, so dropped after it, also when unwinding: finishing locks the order.
        let _kept;
        let mut order = self.lock();
        let number = order.first + order.entries.len() as u64;
        order.entries.push_back(Entry {
            signal,
            pinned,
            finished: None,
        });
        let owner = Owner(Arc::new(Finish {
            order: Arc::clone(self),
            number,
            state: Mutex::default(),
        }));
        _kept = owner.clone();
        send(owner)
    }

    fn finish(&self, number: u64, outcome: Outcome, retain_pins: bool) {
        let mut order = self.lock();
        let at = number
            .checked_sub(order.first)
            .and_then(|at| usize::try_from(at).ok());
        if let Some(entry) = at.and_then(|at| order.entries.get_mut(at)) {
            entry.finished = Some((outcome, retain_pins));
        }
        if mem::replace(&mut order.publishing, true) {
            return;
        }
        while let Some(entry) = order.entries.pop_front_if(|e| e.finished.is_some()) {
            order.first += 1;
            // Dropping pins and errors may run code that uses this order.
            drop(order);
            // So that the entries behind one that panics still resolve.
            unwind::contain(|| entry.publish());
            order = self.lock();
        }
        order.publishing = false;
    }

    fn lock(&self) -> MutexGuard<'_, Pending<P>> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl<P> Entry<P> {
    /// Unpin before resolving unless the device may still be running. An unpin panic
    /// faults even an already failed batch, preserving the operation error.
    fn publish(self) {
        let Self {
            signal,
            pinned,
            finished,
        } = self;
        let (outcome, retain_pins) = finished.unwrap_or_else(|| (abandoned(), false));
        if retain_pins {
            mem::forget(pinned);
            signal.resolve(outcome);
            return;
        }

        let unpinned = unwind::contain(|| drop(pinned));
        let outcome = if unpinned.is_some() {
            outcome
        } else {
            let mut failures = Failures::default();
            if let Err(error) = outcome {
                failures.record(0, error);
            }
            failures.record(1, Arc::new(Error::UnpinPanic));
            failures.into_error().map_or(Ok(()), Err)
        };
        signal.resolve(outcome);
    }
}

fn abandoned() -> Outcome {
    Err(Arc::new(Error::Abandoned))
}

/// A share in a batch that hasn't finished. The batch finishes when the last one is dropped: successfully if it was
/// marked as [run](Self::ran) and nothing [failed](Self::fail_at).
#[derive(Debug)]
pub struct Owner<P>(Arc<Finish<P>>);

impl<P> Owner<P> {
    /// Marks every command of the batch as submitted.
    pub fn ran(&self) {
        self.0.lock().ran = true;
    }

    /// Keeps the whole batch pinned indefinitely when the device may still be using it.
    pub fn retain_pins(&self) {
        self.0.lock().retain_pins = true;
    }

    /// Fails the batch at its `at`th part. The error of its earliest failed part counts, and of those the first.
    pub fn fail_at(&self, at: usize, error: Arc<Error>) {
        let left = self.0.lock().failures.record(at, error);
        // Unlocked, as dropping it may fail this batch again.
        unwind::contain(|| drop(left));
    }
}

impl<P> Clone for Owner<P> {
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0))
    }
}

#[derive(Debug)]
struct Finish<P> {
    order: Arc<Order<P>>,
    number: u64,
    state: Mutex<State>,
}

#[derive(Debug, Default)]
struct State {
    ran: bool,
    /// A part may still be using the batch after a failed wait.
    retain_pins: bool,
    failures: Failures,
}

impl<P> Finish<P> {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl<P> Drop for Finish<P> {
    fn drop(&mut self) {
        let state = mem::take(&mut *self.lock());
        let outcome = match state.failures.into_error() {
            Some(error) => Err(error),
            None if state.ran => Ok(()),
            None => abandoned(),
        };
        self.order.finish(self.number, outcome, state.retain_pins);
    }
}

#[cfg(test)]
mod tests {
    use std::{assert_matches, error, fmt, io, panic};

    use rheon_core::{Completion as _, Resource, host::Completion};

    use super::{Arc, Error, Order, Owner, Signal};

    /// Runs a function when dropped.
    struct OnDrop<F: FnMut()>(F);

    impl<F: FnMut()> Drop for OnDrop<F> {
        fn drop(&mut self) {
            (self.0)();
        }
    }

    type Pin = Arc<()>;
    type AnyPin = Box<dyn Send>;

    fn add(order: &Arc<Order<Pin>>) -> (Owner<Pin>, Completion, Pin) {
        let (signal, done) = Signal::new();
        let pin = Pin::default();
        let owner = order.add(signal, Arc::clone(&pin), |owner| owner);
        (owner, done, pin)
    }

    #[test]
    fn batches_resolve_in_order_and_stay_pinned_until_they_do() {
        let order = Order::new();
        let (first, first_done, _) = add(&order);
        let (second, second_done, pin) = add(&order);
        second.ran();
        drop(second);
        assert!(second_done.poll().is_none());
        assert_eq!(Arc::strong_count(&pin), 2);

        first.fail_at(0, Arc::new(Error::Unassigned(0)));
        drop(first);
        assert_matches!(first_done.poll(), Some(Err(Error::Upstream(e))) if matches!(*e, Error::Unassigned(0)));
        // The second one isn't the first one's failure.
        assert_matches!(second_done.poll(), Some(Ok(())));
        assert_eq!(Arc::strong_count(&pin), 1);
    }

    /// An unknown device wait retains only the affected batch, without delaying its successors.
    #[test]
    fn retained_pins_do_not_block_resolution() {
        let order = Order::new();
        let (first, first_done, pin) = add(&order);
        let (second, second_done, next_pin) = add(&order);

        second.ran();
        drop(second);
        first.clone().retain_pins();
        first.fail_at(0, Arc::new(Error::Unassigned(0)));
        assert!(second_done.poll().is_none());
        drop(first);

        assert_matches!(first_done.poll(), Some(Err(Error::Upstream(e))) if matches!(*e, Error::Unassigned(0)));
        assert_matches!(second_done.poll(), Some(Ok(())));
        assert_eq!(Arc::strong_count(&pin), 2);
        assert_eq!(Arc::strong_count(&next_pin), 1);
    }

    #[test]
    fn a_batch_finishes_once_every_share_is_dropped_with_its_first_error() {
        let order = Order::new();
        let (owner, done, _) = add(&order);
        let part = owner.clone();
        owner.ran();
        drop(owner);
        assert!(done.poll().is_none());
        part.fail_at(0, Arc::new(Error::Unassigned(0)));
        part.fail_at(0, Arc::new(Error::Pinned(Resource::Sequence)));
        drop(part);
        assert_matches!(done.poll(), Some(Err(Error::Upstream(e))) if matches!(*e, Error::Unassigned(0)));
    }

    /// Of the parts that failed, the earliest counts, whenever it is told.
    #[test]
    fn the_earliest_failed_part_counts() {
        let order = Order::new();
        let (owner, done, _) = add(&order);
        owner.fail_at(2, Arc::new(Error::Pinned(Resource::Sequence)));
        owner.fail_at(1, Arc::new(Error::Unassigned(0)));
        owner.fail_at(1, Arc::new(Error::Abandoned));
        owner.fail_at(3, Arc::new(Error::Abandoned));
        drop(owner);
        assert_matches!(done.poll(), Some(Err(Error::Upstream(e))) if matches!(*e, Error::Unassigned(0)));
    }

    #[test]
    fn a_batch_that_never_ran_is_abandoned() {
        let order = Order::new();
        let (owner, done, _) = add(&order);
        drop(owner);
        assert_matches!(done.poll(), Some(Err(Error::Upstream(e))) if matches!(*e, Error::Abandoned));
        let (owner, done, _) = add(&order);
        owner.ran();
        drop(owner);
        assert_matches!(done.poll(), Some(Ok(())));
    }

    #[test]
    fn a_batch_dropped_by_the_sender_unpins_and_is_abandoned() {
        let order = Order::new();
        let (signal, done) = Signal::new();
        let pin = Pin::default();
        let sent = order.add(signal, Arc::clone(&pin), Err::<(), Owner<Pin>>);
        assert_eq!(Arc::strong_count(&pin), 2);
        drop(sent);
        assert_matches!(done.poll(), Some(Err(Error::Upstream(e))) if matches!(*e, Error::Abandoned));
        assert_eq!(Arc::strong_count(&pin), 1);
    }

    /// A sender that drops a batch it couldn't send, or panics, abandons it, and the next batch still resolves.
    #[test]
    fn a_batch_dropped_or_unwound_while_sent_is_abandoned() {
        let order = Order::new();
        let (signal, dropped) = Signal::new();
        let sent = order.add(signal, Pin::default(), |owner| {
            drop(owner);
            false
        });
        assert!(!sent);
        assert_matches!(dropped.poll(), Some(Err(Error::Upstream(e))) if matches!(*e, Error::Abandoned));
        let (signal, unwound) = Signal::new();
        let added = panic::catch_unwind(|| {
            order.add(signal, Pin::default(), |_| -> () { panic!("test send") });
        });
        assert!(added.is_err());
        assert_matches!(unwound.poll(), Some(Err(Error::Upstream(e))) if matches!(*e, Error::Abandoned));
        let (owner, next, _) = add(&order);
        owner.ran();
        drop(owner);
        assert_matches!(next.poll(), Some(Ok(())));
    }

    /// Adds a batch and finishes it.
    fn finished(order: &Arc<Order<AnyPin>>, signal: Signal, pin: impl Send + 'static) {
        let owner = order.add(signal, Box::new(pin) as AnyPin, |owner| owner);
        owner.ran();
    }

    #[test]
    fn a_pin_may_add_and_finish_a_batch_when_it_drops() {
        let order = Order::new();
        let (signal, done) = Signal::new();
        let (inner_signal, inner_done) = Signal::new();
        let (weak, mut inner_signal) = (Arc::downgrade(&order), Some(inner_signal));
        let pin = OnDrop(move || {
            if let (Some(order), Some(signal)) = (weak.upgrade(), inner_signal.take()) {
                finished(&order, signal, ());
            }
        });
        finished(&order, signal, pin);
        assert_matches!(done.poll(), Some(Ok(())));
        assert_matches!(inner_done.poll(), Some(Ok(())));
    }

    #[test]
    fn a_pin_that_panics_does_not_replace_its_batchs_error() {
        let order = Order::new();
        let (signal, done) = Signal::new();
        let pin = OnDrop(|| panic!("test pin"));
        let first = order.add(signal, Box::new(pin) as AnyPin, |owner| owner);
        let (signal, next_done) = Signal::new();
        finished(&order, signal, ());
        first.fail_at(0, Arc::new(Error::Unassigned(0)));
        drop(first);

        let error = done.wait_host().unwrap_err();
        assert_matches!(error.primary(), Error::Unassigned(0));
        assert_matches!(error.fault(), Some(Error::UnpinPanic));
        assert_matches!(next_done.poll(), Some(Ok(())));
    }

    /// An error whose last handle is the batch's own is dropped while resolving.
    #[test]
    fn an_error_that_panics_when_dropped_stops_only_its_own_batch() {
        #[derive(Debug)]
        struct PanicsOnDrop;
        impl fmt::Display for PanicsOnDrop {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("test error")
            }
        }
        impl error::Error for PanicsOnDrop {}
        impl Drop for PanicsOnDrop {
            fn drop(&mut self) {
                panic!("test error");
            }
        }

        let order = Order::new();
        let (signal, done) = Signal::new();
        let first = order.add(signal, Box::new(()) as AnyPin, |owner| owner);
        let (signal, next_done) = Signal::new();
        finished(&order, signal, ());
        first.fail_at(0, Arc::new(Error::Io(io::Error::other(PanicsOnDrop))));
        drop(done);
        drop(first);
        assert_matches!(next_done.poll(), Some(Ok(())));
    }

    #[test]
    fn a_later_part_can_fault_the_engine_even_when_an_earlier_part_fails() {
        for reversed in [false, true] {
            let order = Order::new();
            let (owner, done, _) = add(&order);
            let mut parts = [
                (0, Error::Pinned(Resource::Sequence)),
                (1, Error::WorkerLost),
            ];
            if reversed {
                parts.reverse();
            }
            for (at, error) in parts {
                owner.fail_at(at, Arc::new(error));
            }
            drop(owner);

            let error = done.wait_host().unwrap_err();
            assert_matches!(error.primary(), Error::Pinned(_));
            assert_matches!(error.fault(), Some(Error::WorkerLost));
        }
    }

    #[test]
    fn a_pin_that_panics_fails_only_its_own_batch() {
        let order = Order::new();
        let (signal, done) = Signal::new();
        let pin = OnDrop(|| panic!("test pin"));
        let first = order.add(signal, Box::new(pin) as AnyPin, |owner| owner);
        let (signal, next_done) = Signal::new();
        finished(&order, signal, ());
        assert!(next_done.poll().is_none());
        first.ran();
        drop(first);
        assert_matches!(done.poll(), Some(Err(Error::Upstream(e))) if matches!(*e, Error::UnpinPanic));
        assert_matches!(next_done.poll(), Some(Ok(())));
    }
}
