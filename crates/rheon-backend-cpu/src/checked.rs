//! In debug builds, that a command reaches only the bytes its part holds, and writes only what it holds to write: what [`Uses`] records
//! is what the command does.
//!
//! [`Uses`]: crate::Uses

use std::{
    cell::RefCell,
    collections::BTreeMap,
    sync::{Arc, Mutex, MutexGuard, PoisonError},
};

use rheon_queue::access::Use;

/// What the running part holds, by part id; parts a command makes while it runs are its own, to write.
type Held = Arc<Mutex<BTreeMap<u64, Use>>>;

thread_local! {
    static HELD: RefCell<Option<Held>> = const { RefCell::new(None) };
}

/// Runs `run` on this thread as a part that holds `held`.
pub fn holding<T>(held: impl IntoIterator<Item = (u64, Use)>, run: impl FnOnce() -> T) -> T {
    let held = Arc::new(Mutex::new(held.into_iter().collect()));
    within(Some(held), run)
}

/// What this thread's part holds, for a thread that shares its work.
pub fn current() -> Option<Held> {
    HELD.with_borrow(Clone::clone)
}

/// Runs `run` on this thread as part of the work of what holds `held`, if anything; what held before holds again after, also if `run`
/// panics.
pub fn within<T>(held: Option<Held>, run: impl FnOnce() -> T) -> T {
    /// Puts back what held before, when dropped.
    struct Restored(Option<Held>);

    impl Drop for Restored {
        fn drop(&mut self) {
            HELD.set(self.0.take());
        }
    }

    let _restored = Restored(HELD.replace(held));
    run()
}

/// Counts part `id`, made while a command runs, as the command's own.
pub fn made(id: u64) {
    HELD.with_borrow(|held| {
        if let Some(held) = held {
            lock(held).insert(id, Use::Write);
        }
    });
}

/// Checks that the running part, if any, holds part `id` for `mode`.
#[track_caller]
pub fn used(id: u64, mode: Use) {
    HELD.with_borrow(|held| {
        if let Some(held) = held {
            let holds = lock(held).get(&id).copied();
            assert!(
                holds.is_some_and(|held| held >= mode),
                "a command's {mode:?} of bytes its part holds as {holds:?}"
            );
        }
    });
}

fn lock(held: &Mutex<BTreeMap<u64, Use>>) -> MutexGuard<'_, BTreeMap<u64, Use>> {
    held.lock().unwrap_or_else(PoisonError::into_inner)
}
