//! Uses of memory granted to a user, held until they end.

use std::{slice, sync::Arc};

use crate::access::{Access, Claim, Use, User};

/// Some bytes of a memory, whose uses its memory's [`Access`] records.
///
/// Several of these may be of one memory. Each must have the same [`memory_id`](Self::memory_id) as the others of its memory, and
/// no other's, for as long as it lives; return the one [`Access`] of that memory; and claim bytes counted from the memory's start.
/// A memory's id orders grants; it isn't the id of these bytes, so uses of different bytes of one memory stay apart.
pub trait Claimed {
    /// The memory's id: uses of one memory are taken at once, and memories in order of their ids.
    fn memory_id(&self) -> u64;
    /// `user`'s use of these bytes with `mode`, counted from the memory's start.
    fn claim(&self, user: User, mode: Use) -> Claim;
    /// Who uses the memory: the same for all of its bytes.
    fn access(&self) -> &Access;
}

/// A use of memory, held until it is dropped: a queue's, once its device has finished.
#[derive(Debug)]
pub struct Grant<A: Claimed> {
    held: Arc<A>,
    claim: Claim,
}

impl<A: Claimed> Grant<A> {
    /// Waits until `user` can use each of `wanted` once, with its use. Those of a memory are taken at once, and memories in order.
    pub fn all(user: User, wanted: Vec<(Arc<A>, Use)>) -> Vec<Self> {
        Wanted::new(user, wanted).grant()
    }

    /// Waits until `user` can use `held` with `mode`.
    pub fn one(user: User, held: Arc<A>, mode: Use) -> Self {
        let claim = held.claim(user, mode);
        held.access().begin(slice::from_ref(&claim));
        Self { held, claim }
    }

    /// What is used.
    pub const fn held(&self) -> &Arc<A> {
        &self.held
    }
}

impl<A: Claimed> Drop for Grant<A> {
    fn drop(&mut self) {
        self.held.access().end(&self.claim);
    }
}

/// Uses of memory, set out before they are granted, so that granting only waits for them.
#[derive(Debug)]
pub struct Wanted<A: Claimed> {
    /// What is used, in order of memories.
    held: Vec<Arc<A>>,
    /// The use of each, in the same order.
    claims: Vec<Claim>,
    /// Where the uses of each memory end.
    ends: Vec<usize>,
    /// Room for the grants.
    grants: Vec<Grant<A>>,
}

impl<A: Claimed> Wanted<A> {
    /// `user`'s use of each of `wanted`, which is there once.
    pub fn new(user: User, mut wanted: Vec<(Arc<A>, Use)>) -> Self {
        wanted.sort_by_key(|(held, _)| held.memory_id());
        let claims = wanted
            .iter()
            .map(|(held, mode)| held.claim(user, *mode))
            .collect();
        let mut ends: Vec<_> = (1..wanted.len())
            .filter(|&at| wanted[at - 1].0.memory_id() != wanted[at].0.memory_id())
            .collect();
        if !wanted.is_empty() {
            ends.push(wanted.len());
        }
        Self {
            grants: Vec::with_capacity(wanted.len()),
            held: wanted.into_iter().map(|(held, _)| held).collect(),
            claims,
            ends,
        }
    }

    /// Waits until each use can begin. Those of a memory are taken at once, and memories in order.
    pub fn grant(self) -> Vec<Grant<A>> {
        let Self {
            held,
            claims,
            ends,
            mut grants,
        } = self;
        let (mut held, mut start) = (held.into_iter(), 0);
        for end in ends {
            let of_one = &claims[start..end];
            held.as_slice()[0].access().begin(of_one);
            // Held at once, so that an unwind ends what has begun.
            let of_one = held.by_ref().zip(of_one.iter().cloned());
            grants.extend(
                of_one
                    .take(end - start)
                    .map(|(held, claim)| Grant { held, claim }),
            );
            start = end;
        }
        grants
    }
}

#[cfg(test)]
mod tests {
    use std::{
        ops::Range,
        sync::{Arc, mpsc},
        thread,
        time::Duration,
    };

    use super::{Claimed, Grant, Wanted};
    use crate::access::{
        Access, Claim,
        Use::{self, Read, Write},
        User, unique_id,
    };

    /// Bytes of a memory.
    #[derive(Debug)]
    struct Part {
        memory: u64,
        access: Arc<Access>,
        bytes: Range<usize>,
    }

    impl Claimed for Part {
        fn memory_id(&self) -> u64 {
            self.memory
        }

        fn claim(&self, user: User, mode: Use) -> Claim {
            let bytes = self.bytes.clone();
            Claim { user, mode, bytes }
        }

        fn access(&self) -> &Access {
            &self.access
        }
    }

    /// A memory: its id and who uses it.
    fn memory() -> (u64, Arc<Access>) {
        (unique_id(), Arc::default())
    }

    fn part((memory, access): &(u64, Arc<Access>), bytes: Range<usize>) -> Arc<Part> {
        let (memory, access) = (*memory, Arc::clone(access));
        Arc::new(Part {
            memory,
            access,
            bytes,
        })
    }

    /// Uses of one memory are granted at once; a host write to their bytes waits until the grants are dropped.
    #[test]
    fn a_grant_holds_its_uses_until_dropped() {
        let memory = memory();
        let queue = User::Queue(unique_id());
        let wanted = vec![(part(&memory, 0..4), Write), (part(&memory, 4..8), Read)];
        let grants = Wanted::new(queue, wanted).grant();
        assert_eq!(grants.len(), 2);
        let (tell, told) = mpsc::channel();
        let host = part(&memory, 6..7);
        let writer = thread::spawn(move || {
            let _grant = Grant::one(User::Host, host, Write);
            tell.send(()).unwrap();
        });
        assert!(told.recv_timeout(Duration::from_millis(50)).is_err());
        drop(grants);
        writer.join().unwrap();
        told.recv().unwrap();
    }

    /// Two users that ask for two memories in opposite orders don't wait for each other: memories are taken in order of their ids.
    #[test]
    fn memories_are_granted_in_order() {
        let memories = Arc::new([memory(), memory()]);
        let threads = [false, true].map(|backwards| {
            let memories = Arc::clone(&memories);
            thread::spawn(move || {
                let user = User::Queue(unique_id());
                for _ in 0..200 {
                    let mut wanted: Vec<_> = memories
                        .iter()
                        .map(|memory| (part(memory, 0..4), Write))
                        .collect();
                    if backwards {
                        wanted.reverse();
                    }
                    drop(Grant::all(user, wanted));
                }
            })
        });
        for thread in threads {
            thread.join().unwrap();
        }
    }
}
