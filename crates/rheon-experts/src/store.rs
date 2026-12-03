//! Loading experts when they are asked for.

use std::{
    collections::BTreeMap,
    fmt,
    ops::Range,
    sync::{Arc, Mutex, MutexGuard, PoisonError},
};

use rheon_core::{
    Backend, BufferWriter as _, DType, Error, ExpertKey, ExpertStore, Fill, Lease, Priority,
    Result, Slot, SlotStatus, TensorDesc,
};

use crate::{Keep, Reader, Recent};

/// A store over a fixed number of slots that loads an expert when it is asked for, in the request that needs it.
///
/// A request pins every expert that is resident or loading, then reserves a slot for each other one: one that holds nothing, or the
/// one that the rule `K` names among those that nothing uses. It reads them after letting go of the store, so a read holds up no other
/// request. Requests for an expert that is loading get leases that wait for that load.
///
/// A failed read fails its load, not the request: whoever reads the lease sees the failure. The slot then serves no one,
/// and can be loaded again once nothing uses it.
pub struct OnDemand<B: Backend, R, K = Recent> {
    backend: Arc<B>,
    reader: R,
    slots: Mutex<Pool<B, K>>,
}

struct Pool<B: Backend, K> {
    slots: Vec<Arc<Slot<B>>>,
    /// The slot that each expert was last given.
    places: BTreeMap<ExpertKey, usize>,
    /// Whether each slot is kept ready.
    ready: Vec<bool>,
    rule: K,
}

/// A load that a request has to do: its fill, and where each part of the record goes.
struct Load<B: Backend> {
    fill: Fill<B>,
    parts: Vec<Range<usize>>,
}

/// Leases in the order asked for, and the loads they wait on that are still to be done.
type Reserved<B> = (Vec<Lease<B>>, Vec<Load<B>>);

impl<B: Backend, R: fmt::Debug, K> fmt::Debug for OnDemand<B, R, K> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OnDemand")
            .field("reader", &self.reader)
            .finish_non_exhaustive()
    }
}

impl<B: Backend, R: Reader> OnDemand<B, R> {
    /// A store with `slots` slots, each as large as `reader`'s largest record, that drops the least recently used.
    pub fn new(backend: Arc<B>, slots: u32, reader: R) -> Result<Self> {
        Self::with_rule(backend, slots, reader, Recent::default())
    }
}

impl<B: Backend, R: Reader, K: Keep> OnDemand<B, R, K> {
    /// The same, with a rule for what is kept.
    pub fn with_rule(backend: Arc<B>, slots: u32, reader: R, mut rule: K) -> Result<Self> {
        let desc = TensorDesc::new(DType::U8, [reader.size()]);
        let slots: Vec<_> = (0..slots)
            .map(|i| Slot::new(&*backend, i, &desc))
            .collect::<Result<_>>()?;
        rule.begin(slots.len(), reader.size());
        Ok(Self {
            backend,
            reader,
            slots: Mutex::new(Pool {
                ready: vec![false; slots.len()],
                places: BTreeMap::new(),
                slots,
                rule,
            }),
        })
    }

    /// Whether a slot holds `key` or is loading it.
    pub fn is_reserved(&self, key: ExpertKey) -> bool {
        self.lock().serving(key).is_some()
    }

    /// Whether the store has asked for the memory of the slot that holds `key`, or is loading it, to be kept ready.
    pub fn is_ready(&self, key: ExpertKey) -> bool {
        let slots = self.lock();
        slots.serving(key).is_some_and(|at| slots.ready[at])
    }

    /// For how many slots it has.
    pub fn ready_slots(&self) -> usize {
        self.lock().ready.iter().filter(|ready| **ready).count()
    }

    fn lock(&self) -> MutexGuard<'_, Pool<B, K>> {
        self.slots.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Pins the experts `ids` of `layer`, in that order, and returns the loads still to be done.
    fn reserve(&self, layer: u16, ids: &[u16], priority: Priority) -> Result<Reserved<B>> {
        // What can fail for an expert that doesn't exist fails before anything is reserved.
        let mut wanted = BTreeMap::new();
        for &expert in ids {
            let key = ExpertKey { layer, expert };
            wanted.insert(key, self.reader.parts(key)?);
        }
        let mut slots = self.lock();
        let reserved = self.place(&mut slots, layer, ids, wanted, priority);
        if reserved.is_err() {
            // Slots may hold what they didn't, and nothing that is loaded.
            slots.update_ready(&self.backend);
        }
        reserved
    }

    /// The same in locked slots. On failure, the loads that were started are abandoned.
    fn place(
        &self,
        slots: &mut Pool<B, K>,
        layer: u16,
        ids: &[u16],
        wanted: BTreeMap<ExpertKey, Vec<Range<usize>>>,
        priority: Priority,
    ) -> Result<Reserved<B>> {
        let mut placed = BTreeMap::new();
        let mut pins = Vec::new();
        for &key in wanted.keys() {
            if let Some(at) = slots.serving(key) {
                pins.push(Slot::lease(&slots.slots[at])?);
                placed.insert(key, at);
            }
        }
        let mut loads = Vec::new();
        for (key, parts) in wanted {
            if placed.contains_key(&key) {
                continue;
            }
            let at = slots.next_free().ok_or(Error::Pinned)?;
            let dropped = slots.slots[at].key();
            let fill = Slot::assign(&mut slots.slots[at], key, &self.backend)?;
            if let Some(dropped) = dropped.filter(|dropped| slots.places.get(dropped) == Some(&at))
            {
                slots.places.remove(&dropped);
            }
            slots.places.insert(key, at);
            placed.insert(key, at);
            loads.push(Load { fill, parts });
        }
        let leases = ids
            .iter()
            .map(|&expert| Slot::lease(&slots.slots[placed[&ExpertKey { layer, expert }]]))
            .collect::<Result<_>>()?;
        let asked: Vec<_> = placed.keys().map(|key| key.expert).collect();
        if slots.rule.used(layer, &asked, priority) || !loads.is_empty() {
            slots.update_ready(&self.backend);
        }
        Ok((leases, loads))
    }
}

/// Reads every part of a record into its slot. `parts` says where each goes.
pub fn fill<B: Backend>(
    reader: &impl Reader,
    fill: &Fill<B>,
    parts: &[Range<usize>],
) -> Result<()> {
    for (part, range) in parts.iter().enumerate() {
        let bytes = reader.read(fill.key(), part)?;
        if bytes.len() != range.len() {
            return Err(Error::Shape(format!(
                "{} bytes for part {part} of {:?}, {} long",
                bytes.len(),
                fill.key(),
                range.len()
            )));
        }
        fill.writer().write(range.start, &bytes)?;
    }
    Ok(())
}

impl<B: Backend, K: Keep> Pool<B, K> {
    /// The slot that holds `key`, or is loading it.
    fn serving(&self, key: ExpertKey) -> Option<usize> {
        let at = *self.places.get(&key)?;
        let held = match self.slots[at].status() {
            SlotStatus::Loading(held) | SlotStatus::Resident(held) => held,
            SlotStatus::Free | SlotStatus::Failed(_) => return None,
        };
        (held == key).then_some(at)
    }

    /// A slot that nothing uses: one that holds nothing, or the one whose expert the rule drops.
    fn next_free(&mut self) -> Option<usize> {
        let (mut places, mut held) = (Vec::new(), Vec::new());
        let idle = self.slots.iter().enumerate();
        for (at, slot) in idle.filter(|(_, s)| !Slot::is_busy(s)) {
            let SlotStatus::Resident(key) = slot.status() else {
                return Some(at);
            };
            places.push(at);
            held.push(key);
        }
        if held.is_empty() {
            return None;
        }
        let dropped = self.rule.next_to_drop(&held);
        // A rule that names none of them drops the first.
        places.get(dropped).or(places.first()).copied()
    }

    /// Asks for slots to be kept ready, or no longer, as the rule says of what they hold or load.
    fn update_ready(&mut self, backend: &B) {
        let mut changes = Vec::new();
        for (slot, ready) in self.slots.iter().zip(&mut self.ready) {
            let wanted = match slot.status() {
                SlotStatus::Loading(key) | SlotStatus::Resident(key) => self.rule.is_ready(key),
                SlotStatus::Free | SlotStatus::Failed(_) => false,
            };
            if wanted != *ready {
                *ready = wanted;
                changes.push((slot, wanted));
            }
        }
        if !changes.is_empty() {
            Slot::keep_ready(backend, &changes);
        }
    }
}

/// Loads of a request. If one fails, or a reader panics, slots that hold nothing for it aren't kept ready any more.
struct Loading<'a, B: Backend, R: Reader, K: Keep> {
    store: &'a OnDemand<B, R, K>,
    failed: bool,
}

impl<B: Backend, R: Reader, K: Keep> Drop for Loading<'_, B, R, K> {
    fn drop(&mut self) {
        if self.failed {
            self.store.lock().update_ready(&self.store.backend);
        }
    }
}

impl<B: Backend, R: Reader, K: Keep> ExpertStore<B> for OnDemand<B, R, K> {
    fn request(&self, layer: u16, ids: &[u16], prio: Priority) -> Result<Vec<Lease<B>>> {
        let (leases, loads) = self.reserve(layer, ids, prio)?;
        let mut loading = Loading {
            store: self,
            failed: true,
        };
        let mut failed = false;
        for load in loads {
            let outcome = fill(&self.reader, &load.fill, &load.parts);
            failed |= outcome.is_err();
            load.fill.finish(outcome);
        }
        loading.failed = failed;
        drop(loading);
        Ok(leases)
    }

    fn kept(&self, layer: u16, need: usize) -> Result<Vec<Lease<B>>> {
        let slots = self.lock();
        let key = |expert| ExpertKey { layer, expert };
        let mut meant = Vec::new();
        for (&key, &at) in slots.places.range(key(0)..=key(u16::MAX)) {
            let slot = &slots.slots[at];
            if slots.rule.stays(key) && slot.status() == SlotStatus::Resident(key) {
                meant.push(slot);
            }
        }
        let idle = |slot: &&Arc<Slot<B>>| !Slot::is_busy(slot);
        // No more than these can matter.
        let most = need.saturating_add(meant.len());
        let mut left = slots.slots.iter().filter(idle).take(most).count();
        let mut kept = Vec::new();
        for slot in meant {
            // One that is pinned already takes no room.
            if idle(&slot) {
                if left <= need {
                    continue;
                }
                left -= 1;
            }
            kept.push(Slot::lease(slot)?);
        }
        Ok(kept)
    }
}
