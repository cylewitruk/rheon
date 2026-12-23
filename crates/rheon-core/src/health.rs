//! One permanent fault record per engine.

use std::{
    mem,
    sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError, Weak},
    task::Waker,
};

use crate::{Error, Result, unwind};

#[derive(Debug, Default)]
struct Record {
    cause: OnceLock<Arc<Error>>,
    subscribers: Mutex<Vec<Arc<Waker>>>,
}

impl Record {
    /// Serialize registration and cancellation with draining on fault.
    fn subscribers(&self) -> MutexGuard<'_, Vec<Arc<Waker>>> {
        self.subscribers
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }
}

/// Keeps a notification registered. Drop to cancel it before delivery.
#[derive(Debug)]
#[must_use = "dropping the subscription cancels notification"]
pub struct Subscription(Option<(Weak<Record>, Weak<Waker>)>);

impl Drop for Subscription {
    fn drop(&mut self) {
        let Some((record, ticket)) = self.0.take() else {
            return;
        };
        let (Some(record), Some(waker)) = (record.upgrade(), ticket.upgrade()) else {
            return;
        };

        // Only live subscriptions hold weak references. Serialize the final
        // cancellation with registration and release the waker after unlocking.
        let mut subscribers = record.subscribers();
        drop(ticket);
        if Arc::weak_count(&waker) == 0 {
            subscribers.retain(|other| !Arc::ptr_eq(&waker, other));
        }
    }
}

/// A read-only view that can outlive the engine without keeping it running.
#[derive(Clone, Debug, Default)]
pub struct Health {
    record: Arc<Record>,
}

impl Health {
    /// The first fault observed, even if the triggering operation returned a different error.
    pub fn fault(&self) -> Option<&Arc<Error>> {
        self.record.cause.get()
    }

    /// Refuses mutation once a permanent fault is known.
    pub fn check(&self) -> Result<()> {
        match self.fault() {
            Some(error) => Err(Error::Faulted(Arc::clone(error))),
            None => Ok(()),
        }
    }

    /// Wake once on fault, or immediately if it has already happened.
    /// Concurrent subscriptions for the same task share one notification.
    pub fn subscribe(&self, waker: Waker) -> Subscription {
        let mut subscribers = self.record.subscribers();
        if self.fault().is_some() {
            drop(subscribers);
            waker.wake();
            return Subscription(None);
        }

        let shared = if let Some(existing) = subscribers.iter().find(|old| old.will_wake(&waker)) {
            Arc::downgrade(existing)
        } else {
            let new = Arc::new(waker);
            let ticket = Arc::downgrade(&new);
            subscribers.push(new);
            ticket
        };
        Subscription(Some((Arc::downgrade(&self.record), shared)))
    }
}

/// The engine's writing end, shared with its outstanding work.
#[derive(Clone, Debug, Default)]
pub struct Faults(Health);

impl Faults {
    /// The shared view for the engine owner and wrappers.
    pub const fn health(&self) -> &Health {
        &self.0
    }

    /// Record an observed failure if it prevents reuse.
    pub fn record(&self, error: &Arc<Error>) {
        if let Some(notify) = self.publish(error) {
            notify();
        }
    }

    /// Record a synchronous fault while keeping the operation's diagnostic.
    pub fn observe<T>(&self, result: Result<T>) -> Result<T> {
        result.map_err(|error| {
            if let Error::Upstream(cause) | Error::Faulted(cause) = &error {
                self.record(cause);
                return error;
            }
            if error.fault().is_none() {
                return error;
            }
            let shared = Arc::new(error);
            self.record(&shared);
            Error::Upstream(shared)
        })
    }

    /// For completion producers. Publish before exposing readiness, then call
    /// the returned notification after releasing the completion lock.
    #[must_use = "notify subscribers after unlocking the completion"]
    pub fn publish(&self, error: &Arc<Error>) -> Option<impl FnOnce() + use<>> {
        let cause = error.shared_fault()?;
        self.0.record.cause.set(cause).ok()?;

        let record = Arc::clone(&self.0.record);
        Some(move || {
            let subscribers = mem::take(&mut *record.subscribers());
            for waker in subscribers {
                // A bad observer must not interrupt retirement or silence its peers.
                unwind::contain(move || waker.wake_by_ref());
            }
        })
    }
}
