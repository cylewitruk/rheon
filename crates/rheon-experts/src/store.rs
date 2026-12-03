//! Loading experts when they are asked for.

use std::{
    collections::BTreeMap,
    fmt,
    ops::Range,
    sync::{Arc, Mutex, PoisonError},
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
                slots,
                rule,
            }),
        })
    }

    /// Whether a slot holds `key` or is loading it.
    pub fn is_reserved(&self, key: ExpertKey) -> bool {
        let slots = self.slots.lock().unwrap_or_else(PoisonError::into_inner);
        slots.serving(key).is_some()
    }

    /// Whether the memory of the slot that holds `key`, or is loading it, is kept ready.
    pub fn is_ready(&self, key: ExpertKey) -> bool {
        let slots = self.slots.lock().unwrap_or_else(PoisonError::into_inner);
        slots.serving(key).is_some_and(|at| slots.ready[at])
    }

    /// Pins the experts `ids` of `layer`, in that order, and returns the loads still to be done.
    fn reserve(&self, layer: u16, ids: &[u16]) -> Result<Reserved<B>> {
        // What can fail for an expert that doesn't exist fails before anything is reserved.
        let mut wanted = BTreeMap::new();
        for &expert in ids {
            let key = ExpertKey { layer, expert };
            wanted.insert(key, self.reader.parts(key)?);
        }
        let mut slots = self.slots.lock().unwrap_or_else(PoisonError::into_inner);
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
            // If there is no slot, the reservations so far are dropped: their loads are abandoned.
            let at = slots.next_free().ok_or(Error::Pinned)?;
            let fill = Slot::assign(&mut slots.slots[at], key, &self.backend)?;
            placed.insert(key, at);
            loads.push(Load { fill, parts });
        }
        let leases = ids
            .iter()
            .map(|&expert| Slot::lease(&slots.slots[placed[&ExpertKey { layer, expert }]]))
            .collect::<Result<_>>()?;
        let asked: Vec<_> = placed.keys().map(|key| key.expert).collect();
        if slots.rule.used(layer, &asked) {
            let all = 0..slots.slots.len();
            all.for_each(|at| slots.update_ready(at, &self.backend));
        } else {
            for load in &loads {
                slots.update_ready(placed[&load.fill.key()], &self.backend);
            }
        }
        Ok((leases, loads))
    }

    /// Reads every part of a record into its slot.
    fn read(&self, load: &Load<B>) -> Result<()> {
        for (part, range) in load.parts.iter().enumerate() {
            let bytes = self.reader.read(load.fill.key(), part)?;
            if bytes.len() != range.len() {
                return Err(Error::Shape(format!(
                    "{} bytes for part {part} of {:?}, {} long",
                    bytes.len(),
                    load.fill.key(),
                    range.len()
                )));
            }
            load.fill.writer().write(range.start, &bytes)?;
        }
        Ok(())
    }
}

impl<B: Backend, K: Keep> Pool<B, K> {
    /// The slot that holds `key`, or is loading it.
    fn serving(&self, key: ExpertKey) -> Option<usize> {
        let slot = Slot::serving(&self.slots, key)?;
        self.slots.iter().position(|s| Arc::ptr_eq(s, slot))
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

    /// Keeps a slot ready, or no longer, as the rule says of what it holds. It's a hint, so nothing depends on whether that works.
    fn update_ready(&mut self, at: usize, backend: &B) {
        let slot = &self.slots[at];
        let ready = slot.key().is_some_and(|key| self.rule.is_ready(key));
        if ready != self.ready[at] && slot.keep_ready(backend, ready).is_ok() {
            self.ready[at] = ready;
        }
    }
}

impl<B: Backend, R: Reader, K: Keep> ExpertStore<B> for OnDemand<B, R, K> {
    fn request(&self, layer: u16, ids: &[u16], _prio: Priority) -> Result<Vec<Lease<B>>> {
        let (leases, loads) = self.reserve(layer, ids)?;
        for load in loads {
            let outcome = self.read(&load);
            load.fill.finish(outcome);
        }
        Ok(leases)
    }
}
