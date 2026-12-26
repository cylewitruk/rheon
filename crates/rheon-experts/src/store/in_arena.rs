//! Slots of the size of their experts' records, packed into blocks of memory.

use std::{collections::BTreeMap, ops::Range};

use rheon_core::{Blocks, Error, ExpertKey, Result, Slot, SlotStatus, records::COPY_BLOCK};

use super::{Pool, Room, largest_first};
use crate::{
    Keep,
    arena::{Arena, Fit, Look, Standing},
    by_worth::ByWorth,
    slots::Slots,
};

/// Which experts leave for one that fits nowhere.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Clearing {
    /// Neighbours that are worth least together, looked for as far as this says.
    Neighbours(Look),
    /// Those worth least, wherever they are, until it fits.
    Least,
}

/// Neighbours around the eight largest holes and those worth least: within a percent or two of the reads of a store without gaps, in the
/// replays of `bench/`'s `arena`.
impl Default for Clearing {
    fn default() -> Self {
        Self::Neighbours(Look {
            holes: 8,
            sure: 1.0,
        })
    }
}

/// Slots as large as their experts' records, each made when its expert is loaded, in whatever part of a few blocks it fits: for experts
/// of unlike sizes. A record starts at a multiple of [`COPY_BLOCK`], where it can be read straight from a copy.
#[derive(Debug)]
pub struct ArenaSlots<B: Blocks> {
    blocks: Vec<B::Block>,
    /// Pages of each block.
    pages: u32,
    /// Where slots are, by their numbers: the blocks' pages in turn.
    arena: Arena,
    /// Numbers that have no slot.
    spare: Vec<usize>,
    clearing: Clearing,
    /// Bytes it was made for.
    bytes: usize,
}

/// Idle slots found for a request, those worth least first.
#[derive(Debug, Default)]
pub struct Found {
    slots: Vec<usize>,
    /// How many were asked for: if they are fewer, there were no more.
    asked: usize,
}

/// A slot's number, as the arena has it.
fn id(at: usize) -> u32 {
    u32::try_from(at).unwrap_or(u32::MAX)
}

/// The pages that `bytes` take: at least one.
const fn pages(bytes: usize) -> usize {
    let pages = bytes.div_ceil(COPY_BLOCK);
    if pages == 0 { 1 } else { pages }
}

impl<B: Blocks> ArenaSlots<B> {
    /// `bytes` of memory, in as few blocks as the backend can make, all of one size.
    pub fn new(backend: &B, bytes: usize, clearing: Clearing) -> Result<Self> {
        Self::in_blocks_of(backend, bytes, clearing, backend.largest_block())
    }

    /// The same in blocks of at most `largest` bytes.
    pub fn in_blocks_of(
        backend: &B,
        bytes: usize,
        clearing: Clearing,
        largest: usize,
    ) -> Result<Self> {
        let count = (bytes / COPY_BLOCK).div_ceil((largest / COPY_BLOCK).max(1));
        let each = (bytes / COPY_BLOCK).checked_div(count).unwrap_or(0);
        let blocks = (0..count).map(|_| backend.block(each * COPY_BLOCK));
        let blocks: Vec<_> = blocks.collect::<Result<_>>()?;
        let pages = u32::try_from(each).map_err(Error::request)?;
        Ok(Self {
            arena: Arena::new(&vec![pages; blocks.len()]),
            blocks,
            pages,
            spare: Vec::new(),
            clearing,
            bytes,
        })
    }

    /// Bytes it was made for.
    pub const fn bytes(&self) -> usize {
        self.bytes
    }

    /// Pages `range` of the arena, as a buffer.
    fn take(&self, range: Range<u32>) -> Result<B::Buffer> {
        // A page that nothing has lies between two blocks.
        let (block, start) = (
            range.start / (self.pages + 1),
            range.start % (self.pages + 1),
        );
        let bytes = |pages: u32| pages as usize * COPY_BLOCK;
        let start = bytes(start);
        let len = bytes(range.end - range.start);
        B::take(&self.blocks[block as usize], start..start + len)
    }
}

/// What a slot is to the arena, under `rule`.
fn standing<B: Blocks, K: Keep>(slots: &Slots<B>, rule: &K, at: u32) -> Standing {
    match slots.get(at as usize) {
        Some(slot) if !Slot::is_busy(slot) => Standing::Idle(match slot.status() {
            SlotStatus::Resident(key) => rule.worth(key).max(0.0),
            SlotStatus::Free | SlotStatus::Loading(_) | SlotStatus::Failed(_) => 0.0,
        }),
        _ => Standing::Pinned,
    }
}

/// The idle slots, those worth least first, found as they are asked for. Some come again.
struct Least<'a, B: Blocks, K> {
    slots: &'a Slots<B>,
    rule: &'a K,
    by_worth: &'a mut ByWorth,
    found: &'a mut Found,
    next: usize,
}

impl<B: Blocks, K: Keep> Iterator for Least<'_, B, K> {
    type Item = u32;

    fn next(&mut self) -> Option<u32> {
        if self.next == self.found.slots.len() {
            if self.found.slots.len() < self.found.asked {
                return None;
            }
            // More, from the first again: some of those found may have gone since.
            let asked = (4 * self.found.asked).max(64);
            let (mut slots, held) =
                self.by_worth
                    .free(self.slots, self.rule, 0..self.slots.numbers(), asked);
            slots.extend(held);
            *self.found = Found { slots, asked };
            self.next = 0;
        }
        let at = self.found.slots.get(self.next)?;
        self.next += 1;
        Some(id(*at))
    }
}

impl<B: Blocks, K: Keep> Pool<B, K, ArenaSlots<B>> {
    /// Slot `at`, which nothing uses, goes, and its bytes are free. The arena has let go of it.
    fn let_go(&mut self, at: usize) {
        if let Some(slot) = self.slots.take(at)
            && let Some(key) = slot.key()
            && self.places.get(&key) == Some(&at)
        {
            self.places.remove(&key);
        }
        if let Some(by_worth) = &mut self.by_worth {
            by_worth.gone(at);
        }
        self.ready[at] = false;
        self.room.spare.push(at);
    }

    /// Slots that nothing uses and that hold no expert go.
    fn reclaim(&mut self) {
        let slots = &self.slots;
        let by_worth = self.by_worth.as_mut();
        let empty = by_worth.map(|by_worth| by_worth.empty(slots, 0..slots.numbers(), usize::MAX));
        for at in empty.unwrap_or_default() {
            self.room.arena.remove(id(at));
            self.let_go(at);
        }
    }

    /// Finds pages for slot `at`, of `len`: those of its record. The slots that left for it have gone.
    fn find(&mut self, at: usize, len: u32, found: &mut Found) -> Option<Range<u32>> {
        let wanted = (id(at), len);
        // Pages that left one by one, until it's known that they do so for something.
        let mut left = Some(0);
        loop {
            let Self {
                slots,
                rule,
                by_worth,
                room,
                ..
            } = self;
            let mut least = Least {
                slots,
                rule,
                by_worth: by_worth.as_mut()?,
                found,
                next: 0,
            };
            let gone = match room.clearing {
                Clearing::Neighbours(look) => {
                    let standing = |at| standing(slots, rule, at);
                    room.arena.place(wanted, look, least, standing)?.evicted
                }
                Clearing::Least => {
                    if room.arena.fit(wanted.0, len, Fit::Tlsf).is_some() {
                        return room.arena.range(wanted.0);
                    }
                    let idle = |&at: &u32| standing(slots, rule, at) != Standing::Pinned;
                    let gone = least.find(idle)?;
                    // So much, and it still doesn't fit: perhaps it can't.
                    if left.is_some_and(|pages| pages > 4 * len) {
                        left = None;
                        if !room.arena.can_clear(len, |at| standing(slots, rule, at)) {
                            return None;
                        }
                    }
                    if let (Some(left), Some(range)) = (&mut left, room.arena.range(gone)) {
                        *left += range.end - range.start;
                    }
                    room.arena.remove(gone);
                    vec![gone]
                }
            };
            for gone in gone {
                self.let_go(gone as usize);
            }
            if let Some(range) = self.room.arena.range(wanted.0) {
                return Some(range);
            }
        }
    }
}

impl<B: Blocks> Room<B> for ArenaSlots<B> {
    const EVEN: bool = false;
    type Picks = Found;

    /// Slots whose loads failed or were given up go first, so that nothing is put around them.
    fn picks<K: Keep>(pool: &mut Pool<B, K, Self>, _: usize) -> Found {
        pool.reclaim();
        Found::default()
    }

    /// The largest first: they are the hardest to place.
    fn order(misses: &mut [(ExpertKey, Vec<Range<usize>>)]) {
        largest_first(misses);
    }

    fn next<K: Keep>(
        found: &mut Found,
        pool: &mut Pool<B, K, Self>,
        (bytes, _): (usize, usize),
    ) -> Result<Option<usize>> {
        let at = pool.room.spare.pop().unwrap_or(pool.slots.numbers());
        let len = u32::try_from(pages(bytes)).map_err(Error::request)?;
        let Some(range) = pool.find(at, len, found) else {
            if at < pool.slots.numbers() {
                pool.room.spare.push(at);
            }
            return Ok(None);
        };

        let slot = (pool.room.take(range)).and_then(|buffer| Slot::over(id(at), buffer));
        let slot = match slot {
            Ok(slot) => slot,
            Err(error) => {
                pool.room.arena.remove(id(at));
                if at < pool.slots.numbers() {
                    pool.room.spare.push(at);
                }
                return Err(error);
            }
        };
        pool.slots.put(at, slot);
        if at == pool.ready.len() {
            pool.ready.push(false);
            pool.loads.push(0);
        }
        if let Some(by_worth) = &mut pool.by_worth {
            by_worth.given(at);
        }
        // As its block is, if all are.
        pool.ready[at] = pool.all_ready;
        Ok(Some(at))
    }

    /// The blocks, once.
    fn keep_all_ready<K>(pool: &Pool<B, K, Self>, backend: &B) {
        for block in &pool.room.blocks {
            backend.keep_block_ready(block, true);
        }
    }

    /// First those that only this request uses leave, as it may fit only without them where they are, then all that nothing uses.
    fn clear<K: Keep>(
        pool: &mut Pool<B, K, Self>,
        wanted: &BTreeMap<ExpertKey, Vec<Range<usize>>>,
        tried: usize,
    ) -> bool {
        let idle = |pool: &Pool<B, K, Self>, at: usize| {
            pool.slots.get(at).is_some_and(|slot| !Slot::is_busy(slot))
        };
        let own: Vec<usize> = (wanted.keys())
            .filter_map(|key| pool.places.get(key).copied())
            .filter(|&at| idle(pool, at))
            .collect();
        let gone = match tried {
            0 if !own.is_empty() => own,
            0 | 1 => {
                let all = pool.slots.iter().map(|(at, _)| at);
                all.filter(|&at| idle(pool, at)).collect()
            }
            _ => return false,
        };
        for &at in &gone {
            pool.room.arena.remove(id(at));
            pool.let_go(at);
        }
        !gone.is_empty()
    }

    fn size<K>(pool: &Pool<B, K, Self>, largest: usize) -> [usize; 2] {
        match pool.room.bytes {
            0 => [0, largest],
            bytes => [1, bytes],
        }
    }

    /// As many as fit in any order: at the end of each block but one, less than the largest may be left over.
    fn fits<K>(
        pool: &Pool<B, K, Self>,
        count: usize,
        bytes: impl Fn(usize) -> Result<usize>,
    ) -> Result<usize> {
        let sizes = (0..count).map(|at| Ok(pages(bytes(at)?)));
        let sizes: Vec<usize> = sizes.collect::<Result<_>>()?;
        let room = &pool.room;
        let all = room.blocks.len() * room.pages as usize;
        let largest = sizes.iter().copied().max().unwrap_or(0);
        let lost = room.blocks.len().saturating_sub(1) * largest.saturating_sub(1);
        let ends = sizes.iter().scan(0, |end, pages| {
            *end += pages;
            Some(*end)
        });
        Ok(ends.take_while(|end| end + lost <= all).count())
    }

    /// Not while there are gaps, or will be once a load that failed or was given up has gone: what is still to come may fit in none.
    fn may_stay<K: Keep>(pool: &mut Pool<B, K, Self>) -> bool {
        pool.reclaim();
        let by_worth = pool.by_worth.as_ref();
        pool.room.arena.is_gapless()
            && by_worth.is_some_and(|by_worth| {
                let serves = |key, at| pool.places.get(&key) == Some(&at);
                by_worth.lost(&pool.slots, serves).next().is_none()
            })
    }
}

#[cfg(test)]
mod tests {
    use std::{borrow::Cow, ops::Range, sync::Arc};

    use rheon_backend_cpu::Backend;
    use rheon_core::{ExpertKey, ExpertStore as _, Priority, Result, records::COPY_BLOCK};

    use super::{ArenaSlots, Clearing};
    use crate::{
        Faded, Fading, OnDemand, Reader,
        store::{Asked, GIVEN_UP, Queued},
    };

    /// Expert 0 of two pages, and 1 of six.
    struct Two;

    impl Reader for Two {
        fn size(&self) -> usize {
            6 * COPY_BLOCK
        }

        #[expect(clippy::single_range_in_vec_init, reason = "a record of one part")]
        fn parts(&self, key: ExpertKey) -> Result<Vec<Range<usize>>> {
            Ok(vec![0..[2, 6][usize::from(key.expert)] * COPY_BLOCK])
        }

        fn read(&self, key: ExpertKey, part: usize) -> Result<Cow<'_, [u8]>> {
            Ok(Cow::Owned(vec![1; self.parts(key)?[part].len()]))
        }
    }

    /// A guess that was given up has its pages until whoever gave it up lets go of it, while its expert is loaded beside it. Nothing is
    /// said to stay meanwhile: where the guess was will be a gap.
    #[test]
    fn nothing_stays_beside_a_guess_given_up() {
        let backend = Arc::new(Backend::new());
        let room = ArenaSlots::new(&*backend, 8 * COPY_BLOCK, Clearing::default()).unwrap();
        let rule = Faded::new(Fading::once(8.0)).unwrap();
        let store = OnDemand::in_arena(backend, room, Two, rule);
        store.set_stay(true);

        // The guess, as a thread that reads has given it up, and not ended it yet.
        let guess = Asked {
            layer: 0,
            ids: &[0],
            rows: 1,
            used: &[1],
            priority: Priority::Prefetch,
        };
        let (leases, mut loads) = store.shared.reserve(guess, None).unwrap();
        drop(leases);
        let queued = Queued::new(loads.pop().unwrap(), 0);
        assert_eq!(store.shared.lock().give_up(&queued.whole), GIVEN_UP);

        drop(store.request(0, &[0], Priority::Demand).unwrap());
        let stays = store.stay(0).unwrap();
        drop(queued);
        assert!(stays.is_empty());
        drop(store.request(0, &[1], Priority::Demand).unwrap());

        // Without it, both fit and stay.
        drop(store.request(0, &[0], Priority::Demand).unwrap());
        drop(store.request(0, &[1], Priority::Demand).unwrap());
        assert!(!store.stay(0).unwrap().is_empty());
    }
}
