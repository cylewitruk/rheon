//! Where the slots of a [`Cache`](super::Cache) lie in memory: what its layout is made of, and what makes one.

use std::sync::Arc;

use rheon_cluster::Gib;
use rheon_core::{Backend, Blocks, Error, Result, budget::bytes, records::COPY_BLOCK};
use rheon_experts::{self as experts, Clearing, Keep, Ranked, Reader, SlotSize};

use crate::builder::StoreError;

/// How much room slots have that are cut from it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Budget {
    /// So much memory.
    Memory(Gib),
    /// So many slots of the largest record.
    Slots(u32),
}

impl Budget {
    /// The slots of `size` bytes that it is for; none of no size, as of a reader that has no experts.
    fn slots(self, size: usize) -> Result<usize> {
        match self {
            Self::Memory(memory) => Ok(whole(memory)?.checked_div(size).unwrap_or(0)),
            Self::Slots(slots) => usize::try_from(slots).map_err(Error::request),
        }
    }
}

/// `memory` in bytes.
fn whole(memory: Gib) -> Result<usize> {
    usize::try_from(memory.bytes()).map_err(Error::request)
}

/// A layout whose slots a rule `K` can evict from: any rule from slots that are all alike, and one that is [`Ranked`] from others.
pub trait EvictedBy<K: Keep> {}

/// What makes slots on backend `B` that rule `K` evicts from.
#[diagnostic::on_unimplemented(
    message = "`{Self}` has no slots on the backend `{B}` that `{K}` evicts from",
    note = "an arena divides blocks of memory, which a backend gives out as `rheon::Blocks`"
)]
pub trait MakeLayout<B: Backend, K: Keep>: EvictedBy<K> {
    /// Where they lie.
    type Room: experts::Room<B> + 'static;

    /// The room that a store will take for records of at most `largest` bytes, as it says it then.
    fn size(&self, largest: usize) -> Result<[usize; 2]>;

    /// Its slots that any expert may use, for records of at most `largest` bytes, if they are a fixed number whichever experts it holds
    /// ([`MakeStore::slots`](super::MakeStore::slots)). By default it doesn't say.
    fn slots(&self, largest: usize) -> Result<Option<usize>> {
        let _ = largest;
        Ok(None)
    }

    /// A store on `backend` with `room`, that size, of what `reader` reads, that evicts by `rule`.
    fn store<R: Reader>(
        self,
        backend: &Arc<B>,
        room: [usize; 2],
        reader: R,
        rule: K,
    ) -> Result<experts::OnDemand<B, R, K, Self::Room>>;
}

/// As many slots as its budget holds, each as large as the largest record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Equal(pub Budget);

impl<K: Keep> EvictedBy<K> for Equal {}

impl<B: Backend, K: Keep> MakeLayout<B, K> for Equal {
    type Room = experts::EqualSlots;

    fn size(&self, largest: usize) -> Result<[usize; 2]> {
        Ok([self.0.slots(largest)?, largest])
    }

    /// As many as its budget holds.
    fn slots(&self, largest: usize) -> Result<Option<usize>> {
        self.0.slots(largest).map(Some)
    }

    fn store<R: Reader>(
        self,
        backend: &Arc<B>,
        [slots, _]: [usize; 2],
        reader: R,
        rule: K,
    ) -> Result<experts::OnDemand<B, R, K>> {
        let slots = u32::try_from(slots).map_err(Error::request)?;
        experts::OnDemand::with_rule(Arc::clone(backend), slots, reader, rule)
    }
}

/// Slots as large as their records, in an arena of so much memory, or of the whole pages of so many slots of the largest record. That says
/// how many bytes it has, and not how many of the largest fit at once: that depends on the backend's blocks.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Arena {
    /// How large it is.
    pub budget: Budget,
    /// Which experts leave for one that fits nowhere.
    pub clearing: Clearing,
}

impl Arena {
    /// One of `budget`, in which room is cleared as it is unless told otherwise.
    pub fn of(budget: Budget) -> Self {
        Self {
            budget,
            clearing: Clearing::default(),
        }
    }
}

impl<K: Ranked> EvictedBy<K> for Arena {}

impl<B: Blocks, K: Ranked> MakeLayout<B, K> for Arena {
    type Room = experts::ArenaSlots<B>;

    fn size(&self, largest: usize) -> Result<[usize; 2]> {
        let all = match self.budget {
            Budget::Memory(memory) => whole(memory)?,
            Budget::Slots(_) => {
                let pages = bytes(largest.div_ceil(COPY_BLOCK), COPY_BLOCK)?;
                bytes(self.budget.slots(largest)?, pages)?
            }
        };
        Ok(one(all, largest))
    }

    fn store<R: Reader>(
        self,
        backend: &Arc<B>,
        [rooms, all]: [usize; 2],
        reader: R,
        rule: K,
    ) -> Result<experts::OnDemand<B, R, K, Self::Room>> {
        let room = experts::ArenaSlots::new(&**backend, rooms * all, self.clearing)?;
        Ok(experts::OnDemand::in_arena(
            Arc::clone(backend),
            room,
            reader,
            rule,
        ))
    }
}

/// So many slots of each of a few sizes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sized(pub Vec<SlotSize>);

impl<K: Ranked> EvictedBy<K> for Sized {}

impl<B: Backend, K: Ranked> MakeLayout<B, K> for Sized {
    type Room = experts::SizedSlots;

    /// Fails for none at all, which could hold nothing that is asked for.
    fn size(&self, largest: usize) -> Result<[usize; 2]> {
        let none = || Error::request(StoreError::SlotSizes);
        let all = self.0.iter().try_fold(0_usize, |all, size| {
            all.checked_add(bytes(size.slots, size.bytes)?)
                .ok_or_else(none)
        })?;
        if all == 0 {
            return Err(none());
        }
        Ok(one(all, largest))
    }

    fn store<R: Reader>(
        self,
        backend: &Arc<B>,
        [rooms, _]: [usize; 2],
        reader: R,
        rule: K,
    ) -> Result<experts::OnDemand<B, R, K, Self::Room>> {
        // None for a rank that runs no experts.
        let sizes = if rooms == 0 { Vec::new() } else { self.0 };
        experts::OnDemand::in_sizes(Arc::clone(backend), sizes, reader, rule)
    }
}

/// One room of `all` bytes, or none, where the largest record takes `largest`.
const fn one(all: usize, largest: usize) -> [usize; 2] {
    match all {
        0 => [0, largest],
        all => [1, all],
    }
}
