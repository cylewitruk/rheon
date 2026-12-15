//! Who is using a memory.

use std::{
    ops::Range,
    slice,
    sync::{
        Condvar, Mutex, MutexGuard, PoisonError,
        atomic::{AtomicU64, Ordering},
    },
};

use rheon_core::host::Ranges;

/// A number that no other memory, allocation or queue of this process has.
pub fn unique_id() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// What a user does with bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Use {
    /// Reads them.
    Read,
    /// Writes them, and may read them.
    Write,
}

/// Who uses bytes. Uses by the same queue don't conflict: the queue runs them in order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum User {
    /// A host thread.
    Host,
    /// Work submitted to the command queue with this [id](unique_id).
    Queue(u64),
}

/// A use of some bytes of a memory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Claim {
    /// Whose it is.
    pub user: User,
    /// What they do.
    pub mode: Use,
    /// The bytes.
    pub bytes: Range<usize>,
}

impl Claim {
    /// Whether one of two users has to wait for the other.
    fn conflicts(&self, other: &Self) -> bool {
        let start = self.bytes.start.max(other.bytes.start);
        let overlaps = start < self.bytes.end.min(other.bytes.end);
        let apart = self.user == User::Host || other.user != self.user;
        apart && overlaps && self.mode.max(other.mode) == Use::Write
    }
}

/// The current uses of one memory.
#[derive(Debug, Default)]
pub struct Access {
    uses: Mutex<Ranges<(User, Use)>>,
    ended: Condvar,
}

impl Access {
    /// Waits until all of `claims`, which don't wait for each other, can be used, and records that they are. All at once: who holds some
    /// of a memory never waits for more of it here.
    pub fn begin(&self, claims: &[Claim]) {
        let conflicts = |uses: &mut Ranges<_>| {
            claims.iter().any(|claim| {
                let mut around = uses.around(&claim.bytes);
                around.any(|(bytes, &(user, mode))| claim.conflicts(&Claim { user, mode, bytes }))
            })
        };
        let mut held = self
            .ended
            .wait_while(self.lock(), conflicts)
            .unwrap_or_else(PoisonError::into_inner);
        for claim in claims {
            held.add(&claim.bytes, (claim.user, claim.mode));
        }
    }

    /// Ends a use that [`begin`](Self::begin) recorded, and no other: equal ones are as good as each other.
    pub fn end(&self, claim: &Claim) {
        self.lock().remove(&claim.bytes, &(claim.user, claim.mode));
        self.ended.notify_all();
    }

    /// Waits until the host can use `bytes` with `mode`, and records that it does until what this returns is dropped.
    pub fn hold(&self, bytes: Range<usize>, mode: Use) -> Held<'_> {
        let user = User::Host;
        let claim = Claim { user, mode, bytes };
        self.begin(slice::from_ref(&claim));
        Held {
            access: self,
            claim,
        }
    }

    fn lock(&self) -> MutexGuard<'_, Ranges<(User, Use)>> {
        self.uses.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// A host thread's use of some bytes of a memory, until it is dropped.
#[derive(Debug)]
#[must_use = "a use ends when it is dropped"]
pub struct Held<'a> {
    access: &'a Access,
    claim: Claim,
}

impl Drop for Held<'_> {
    fn drop(&mut self) {
        self.access.end(&self.claim);
    }
}

#[cfg(test)]
mod tests {
    use std::{
        hint,
        ops::Range,
        slice,
        sync::{Arc, mpsc},
        thread,
        time::{Duration, Instant},
    };

    use super::{
        Access, Claim,
        Use::{self, Read, Write},
        User, unique_id,
    };

    const fn claim(user: User, mode: Use, start: usize, end: usize) -> Claim {
        let bytes = start..end;
        Claim { user, mode, bytes }
    }

    /// Whether `user` can begin while `held` is in use, and that it can once that has ended.
    fn passes((held, held_mode): (User, Use), (user, mode): (User, Use)) -> bool {
        passes_at(&claim(held, held_mode, 0, 8), claim(user, mode, 0, 8))
    }

    fn passes_at(held: &Claim, asked: Claim) -> bool {
        let access = Arc::new(Access::default());
        access.begin(slice::from_ref(held));
        let (tell, told) = mpsc::channel();
        let other = Arc::clone(&access);
        let waiter = thread::spawn(move || {
            other.begin(slice::from_ref(&asked));
            tell.send(()).unwrap();
            other.end(&asked);
        });
        let passed = told.recv_timeout(Duration::from_millis(50)).is_ok();
        access.end(held);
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
        let held = claim(User::Queue(unique_id()), Read, 0, 8);
        access.begin(slice::from_ref(&held));
        access.begin(slice::from_ref(&held));
        access.end(&held);
        let (tell, told) = mpsc::channel();
        let other = Arc::clone(&access);
        let writer = thread::spawn(move || {
            other.begin(&[claim(User::Host, Write, 0, 8)]);
            tell.send(()).unwrap();
        });
        assert!(told.recv_timeout(Duration::from_millis(50)).is_err());
        access.end(&held);
        writer.join().unwrap();
        told.recv().unwrap();
    }

    /// Only bytes that both use count.
    #[test]
    fn uses_of_other_bytes_do_not_wait() {
        let queues = [(); 2].map(|()| User::Queue(unique_id()));
        for other in [queues[1], User::Host] {
            let held = claim(queues[0], Write, 4, 8);
            for (start, end) in [(0, 4), (8, 12), (5, 5)] {
                assert!(passes_at(&held, claim(other, Write, start, end)));
            }
            for (start, end) in [(0, 5), (7, 12), (5, 6), (0, 12)] {
                assert!(!passes_at(&held, claim(other, Read, start, end)));
            }
        }
    }

    /// Two that ask for the same ranges in opposite order don't wait for each other.
    #[test]
    fn ranges_are_taken_at_once() {
        let access = Arc::new(Access::default());
        let threads = [false, true].map(|backwards| {
            let access = Arc::clone(&access);
            thread::spawn(move || {
                let user = User::Queue(unique_id());
                let mut claims = [claim(user, Write, 0, 4), claim(user, Write, 4, 8)];
                if backwards {
                    claims.reverse();
                }
                for _ in 0..200 {
                    access.begin(&claims);
                    for claim in &claims {
                        access.end(claim);
                    }
                }
            })
        });
        for thread in threads {
            thread.join().unwrap();
        }
        assert!(access.lock().is_empty());
    }

    /// Of two uses by one queue, ending one leaves the other.
    #[test]
    fn a_use_that_ends_leaves_the_others() {
        let access = Access::default();
        let queue = User::Queue(unique_id());
        let (one, two) = (claim(queue, Write, 0, 4), claim(queue, Write, 2, 6));
        access.begin(slice::from_ref(&one));
        access.begin(slice::from_ref(&two));
        access.end(&one);
        let held = access.lock();
        let left: Vec<_> = held.around(&(0..8)).collect();
        assert_eq!(left, [(two.bytes, &(queue, Write))]);
    }

    /// What a memory's uses take while a host's tables of a large store's experts, all in that memory, hold a read each.
    #[test]
    #[ignore = "a measurement, in release"]
    fn uses_beside_a_large_stores_reads() {
        const EXPERT: usize = 1 << 20;
        const LAYER: usize = 256;
        let reads = |user, experts: Range<usize>| -> Vec<Claim> {
            experts
                .map(|e| claim(user, Read, e * EXPERT, (e + 1) * EXPERT))
                .collect()
        };
        let queue = User::Queue(unique_id());
        for layers in [0, 1, 8, 60] {
            let access = Access::default();
            let standing = layers * LAYER;
            for layer in 0..layers {
                access.begin(&reads(User::Host, layer * LAYER..(layer + 1) * LAYER));
            }
            let piece = (standing + LAYER) * EXPERT;
            for (what, claims) in [
                (
                    "a piece is loaded",
                    vec![claim(User::Host, Write, piece, piece + (1 << 19))],
                ),
                ("a launch reads 24 experts", reads(queue, 0..24)),
                (
                    "a table of a layer is made and dropped",
                    reads(User::Host, 0..LAYER),
                ),
            ] {
                let mut took: Vec<_> = (0..101)
                    .map(|_| {
                        let start = Instant::now();
                        access.begin(hint::black_box(&claims));
                        for claim in &claims {
                            access.end(claim);
                        }
                        start.elapsed()
                    })
                    .collect();
                took.sort_unstable();
                println!(
                    "{standing} standing, {what}: {:?} (median of 101)",
                    took[50]
                );
            }
        }
    }
}
