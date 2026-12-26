//! Slots of a few sizes, so many of each for good.

use std::{collections::BTreeMap, ops::Range, vec};

use rheon_core::{Backend, DType, Error, ExpertKey, Result, Slot, SlotStatus, TensorDesc};

use super::{PlacementError, Pool, Room, largest_first};
use crate::{Keep, slots::Slots};

/// So many slots of one size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotSize {
    /// Bytes of each.
    pub bytes: usize,
    /// How many there are.
    pub slots: usize,
}

/// Slots of a few sizes, for experts whose records have few. A record goes to the smallest slot that holds it and nothing else; if there is
/// none, to that of the expert worth least among the smallest slots that hold it and of which any is idle.
#[derive(Debug)]
pub struct SizedSlots {
    /// Ever larger, their slots numbered in turn.
    sizes: Vec<Size>,
    /// Whether each slot was last given a record that a smaller one would hold: it borrows.
    wide: Vec<bool>,
}

/// The slots of one size.
#[derive(Debug)]
struct Size {
    bytes: usize,
    slots: Range<usize>,
}

impl SizedSlots {
    /// Makes the slots that `given` say on `backend`, some of them, if there are any, for records of `largest` bytes.
    /// Those of equal bytes are one.
    pub fn make<B: Backend>(
        backend: &B,
        mut given: Vec<SlotSize>,
        largest: usize,
    ) -> Result<(Slots<B>, Self)> {
        let mut each = given.iter().map(|size| size.slots);
        let all = each.try_fold(0, usize::checked_add);
        u32::try_from(all.unwrap_or(usize::MAX)).map_err(Error::request)?;

        given.retain(|size| size.slots > 0);
        given.sort_by_key(|size| size.bytes);
        given.dedup_by(|size, last| {
            let same = size.bytes == last.bytes;
            if same {
                last.slots += size.slots;
            }
            same
        });
        if given.last().is_some_and(|size| size.bytes < largest) {
            return Err(Error::request(PlacementError::Sizes { largest }));
        }

        let (mut slots, mut sizes) = (Vec::new(), Vec::new());
        for SlotSize {
            bytes,
            slots: count,
        } in given
        {
            let desc = TensorDesc::new(DType::U8, [bytes]);
            let start = slots.len();
            for at in start..start + count {
                let index = u32::try_from(at).map_err(Error::request)?;
                slots.push(Slot::new(backend, index, &desc)?);
            }
            sizes.push(Size {
                bytes,
                slots: start..slots.len(),
            });
        }
        let wide = vec![false; slots.len()];
        Ok((slots.into_iter().collect(), Self { sizes, wide }))
    }

    /// Bytes of all its slots.
    pub fn bytes(&self) -> usize {
        let bytes = |size: &Size| size.bytes * size.slots.len();
        self.sizes.iter().map(bytes).sum()
    }

    /// The smallest size that holds `bytes`: the number of sizes if none does.
    fn holding(&self, bytes: usize) -> usize {
        self.sizes.partition_point(|size| size.bytes < bytes)
    }
}

impl<B: Backend> Room<B> for SizedSlots {
    const EVEN: bool = false;
    /// Of each size, the slots found for the request, once any are looked for.
    type Picks = Vec<Option<vec::IntoIter<usize>>>;

    fn picks<K: Keep>(pool: &mut Pool<B, K, Self>, count: usize) -> Self::Picks {
        if count == 0 {
            return Vec::new();
        }
        pool.room.sizes.iter().map(|_| None).collect()
    }

    /// The largest first: they have the fewest slots to go to.
    fn order(misses: &mut [(ExpertKey, Vec<Range<usize>>)]) {
        largest_first(misses);
    }

    fn next<K: Keep>(
        picks: &mut Self::Picks,
        pool: &mut Pool<B, K, Self>,
        (bytes, left): (usize, usize),
    ) -> Result<Option<usize>> {
        let Pool {
            slots,
            rule,
            by_worth: Some(by_worth),
            room,
            ..
        } = pool
        else {
            return Ok(None);
        };
        let least = room.holding(bytes);
        let Some(first) = room.sizes.get(least) else {
            return Ok(None);
        };

        // The first by number is the smallest.
        let empty = by_worth.empty(slots, first.slots.start..slots.numbers(), 1);
        if let Some(&at) = empty.first() {
            return Ok(Some(at));
        }

        for (size, picks) in room.sizes.iter().zip(picks).skip(least) {
            let mut find = || {
                let (mut idle, held) = by_worth.free(slots, &*rule, size.slots.clone(), left);
                idle.extend(held);
                idle.into_iter()
            };
            let new = picks.is_none();
            let found = picks.get_or_insert_with(&mut find);
            let mut idle = found.find(|&at| !Slot::is_busy(&slots[at]));
            if idle.is_none() && !new {
                // Some may have been let go of since.
                *found = find();
                idle = found.next();
            }
            if idle.is_some() {
                return Ok(idle);
            }
        }
        Ok(None)
    }

    fn given<K>(pool: &mut Pool<B, K, Self>, at: usize, bytes: usize) {
        let room = &mut pool.room;
        room.wide[at] = at >= room.sizes[room.holding(bytes)].slots.end;
    }

    /// Those that only this request uses, in slots larger than they need, leave them: another that it needs may fit nowhere else.
    fn clear<K: Keep>(
        pool: &mut Pool<B, K, Self>,
        wanted: &BTreeMap<ExpertKey, Vec<Range<usize>>>,
        tried: usize,
    ) -> bool {
        if tried > 0 {
            return false;
        }
        let mut cleared = false;
        for key in wanted.keys() {
            let Some(&at) = pool.places.get(key) else {
                continue;
            };
            if pool.room.wide[at] && Slot::clear(&mut pool.slots[at]) {
                pool.places.remove(key);
                pool.room.wide[at] = false;
                if let Some(by_worth) = &mut pool.by_worth {
                    by_worth.given(at);
                }
                cleared = true;
            }
        }
        cleared
    }

    fn size<K>(pool: &Pool<B, K, Self>, largest: usize) -> [usize; 2] {
        match pool.room.bytes() {
            0 => [0, largest],
            bytes => [1, bytes],
        }
    }

    /// As many as leave none over, where those too many for a size go to the next.
    fn fits<K>(
        pool: &Pool<B, K, Self>,
        count: usize,
        bytes: impl Fn(usize) -> Result<usize>,
    ) -> Result<usize> {
        let sizes = &pool.room.sizes;
        let mut asked = vec![0; sizes.len()];
        for at in 0..count {
            if let Some(asked) = asked.get_mut(pool.room.holding(bytes(at)?)) {
                *asked += 1;
            } else {
                return Ok(at);
            }
            let over = (sizes.iter().zip(&asked)).fold(0_usize, |over, (size, asked)| {
                (over + asked).saturating_sub(size.slots.len())
            });
            if over > 0 {
                return Ok(at);
            }
        }
        Ok(count)
    }

    /// Not while any is in a slot larger than it needs, which one still to come may, or something uses a slot that will hold none.
    fn may_stay<K: Keep>(pool: &mut Pool<B, K, Self>) -> bool {
        let borrows = |at: usize| {
            let slot = &pool.slots[at];
            // A load that nothing holds any more may be about to end.
            let holds = matches!(
                slot.status(),
                SlotStatus::Loading(_) | SlotStatus::Resident(_)
            );
            holds || Slot::is_busy(slot)
        };
        let mut wide = pool.room.wide.iter().enumerate();
        if wide.any(|(at, &wide)| wide && borrows(at)) {
            return false;
        }

        let serves = |key, at| pool.places.get(&key) == Some(&at);
        let by_worth = pool.by_worth.as_ref();
        by_worth.is_some_and(|by_worth| {
            let mut lost = by_worth.lost(&pool.slots, serves);
            !lost.any(|at| Slot::is_busy(&pool.slots[at]))
        })
    }
}

#[cfg(test)]
mod tests {
    use std::{borrow::Cow, ops::Range, sync::Arc};

    use rheon_backend_cpu::Backend;
    use rheon_core::{ExpertKey, ExpertStore as _, Priority, Result};

    use super::SlotSize;
    use crate::{Faded, Fading, OnDemand, Reader, Room as _, store::SizedSlots};

    /// Experts of one byte, but 2 of four.
    struct Small;

    impl Reader for Small {
        fn size(&self) -> usize {
            4
        }

        #[expect(clippy::single_range_in_vec_init, reason = "a record of one part")]
        fn parts(&self, key: ExpertKey) -> Result<Vec<Range<usize>>> {
            Ok(vec![0..if key.expert == 2 { 4 } else { 1 }])
        }

        fn read(&self, key: ExpertKey, part: usize) -> Result<Cow<'_, [u8]>> {
            Ok(Cow::Owned(vec![1; self.parts(key)?[part].len()]))
        }
    }

    /// A slot found for a load that then can't start still counts as borrowed by the expert that it holds.
    #[test]
    fn a_slot_is_borrowed_until_it_is_given_another() {
        let size = |bytes, slots| SlotSize { bytes, slots };
        let sizes = vec![size(4, 1), size(1, 1)];
        let rule = Faded::new(Fading::once(8.0)).unwrap();
        let store = OnDemand::in_sizes(Arc::new(Backend::new()), sizes, Small, rule).unwrap();
        for expert in [0, 1] {
            drop(store.request(0, &[expert], Priority::Demand).unwrap());
        }

        let mut pool = store.shared.lock();
        let mut picks = SizedSlots::picks(&mut pool, 1);
        assert_eq!(
            SizedSlots::next(&mut picks, &mut pool, (4, 1)).unwrap(),
            Some(1)
        );
        assert!(!SizedSlots::may_stay(&mut pool));
        drop(pool);

        // Once 2 has it, nothing borrows.
        drop(store.request(0, &[2], Priority::Demand).unwrap());
        assert!(SizedSlots::may_stay(&mut store.shared.lock()));
        drop(store.request(0, &[1, 2], Priority::Demand).unwrap());
    }
}
