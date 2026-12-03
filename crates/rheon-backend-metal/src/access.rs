//! Who is using an allocation.

use std::sync::{
    Condvar, Mutex, MutexGuard, PoisonError,
    atomic::{AtomicU64, Ordering},
};

/// A number that no other allocation or queue of this process has.
pub fn unique_id() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// What a user does with an allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Use {
    Read,
    Write,
}

/// Who uses an allocation. Uses by the same queue don't conflict: Metal runs them in order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum User {
    /// A host thread.
    Host,
    /// Work submitted to the command queue with this [id](unique_id).
    Queue(u64),
}

/// The current uses of one allocation.
#[derive(Debug, Default)]
pub struct Access {
    uses: Mutex<Vec<(User, Use)>>,
    ended: Condvar,
}

impl Access {
    /// Waits until `user` can use the allocation as `mode`, and records that it does.
    pub fn begin(&self, user: User, mode: Use) {
        let conflicts = |uses: &mut Vec<(User, Use)>| {
            uses.iter().any(|&(other, other_mode)| {
                (user == User::Host || other != user) && mode.max(other_mode) == Use::Write
            })
        };
        let mut held = self
            .ended
            .wait_while(self.lock(), conflicts)
            .unwrap_or_else(PoisonError::into_inner);
        held.push((user, mode));
    }

    /// Ends a use that [`begin`](Self::begin) recorded.
    pub fn end(&self, user: User, mode: Use) {
        let mut held = self.lock();
        if let Some(at) = held.iter().position(|&h| h == (user, mode)) {
            held.swap_remove(at);
        }
        self.ended.notify_all();
    }

    fn lock(&self) -> MutexGuard<'_, Vec<(User, Use)>> {
        self.uses.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

#[cfg(test)]
mod tests {
    use std::{
        sync::{Arc, mpsc},
        thread,
        time::Duration,
    };

    use super::{
        Access,
        Use::{self, Read, Write},
        User, unique_id,
    };

    /// Whether `user` can begin while `held` is in use, and that it can once that has ended.
    fn passes(held: (User, Use), (user, mode): (User, Use)) -> bool {
        let access = Arc::new(Access::default());
        access.begin(held.0, held.1);
        let (tell, told) = mpsc::channel();
        let other = Arc::clone(&access);
        let waiter = thread::spawn(move || {
            other.begin(user, mode);
            tell.send(()).unwrap();
            other.end(user, mode);
        });
        let passed = told.recv_timeout(Duration::from_millis(50)).is_ok();
        access.end(held.0, held.1);
        waiter.join().unwrap();
        assert!(access.lock().is_empty());
        passed
    }

    #[test]
    fn only_readers_and_one_queue_share() {
        let (a, b) = (User::Queue(unique_id()), User::Queue(unique_id()));
        for (one, other) in [
            (a, b),
            (a, User::Host),
            (User::Host, a),
            (User::Host, User::Host),
        ] {
            assert!(passes((one, Read), (other, Read)), "{one:?}, {other:?}");
            assert!(!passes((one, Read), (other, Write)), "{one:?}, {other:?}");
            assert!(!passes((one, Write), (other, Read)), "{one:?}, {other:?}");
            assert!(!passes((one, Write), (other, Write)), "{one:?}, {other:?}");
        }
        for (held, asked) in [(Read, Write), (Write, Read), (Write, Write)] {
            assert!(passes((a, held), (a, asked)), "{held:?}, {asked:?}");
        }
    }

    #[test]
    fn a_use_lasts_until_it_has_ended_as_often_as_it_began() {
        let access = Arc::new(Access::default());
        let queue = User::Queue(unique_id());
        access.begin(queue, Read);
        access.begin(queue, Read);
        access.end(queue, Read);
        let (tell, told) = mpsc::channel();
        let other = Arc::clone(&access);
        let writer = thread::spawn(move || {
            other.begin(User::Host, Write);
            tell.send(()).unwrap();
        });
        assert!(told.recv_timeout(Duration::from_millis(50)).is_err());
        access.end(queue, Read);
        writer.join().unwrap();
        told.recv().unwrap();
    }
}
