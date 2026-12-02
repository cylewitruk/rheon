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

use crate::Reader;

/// A store over a fixed number of slots that loads an expert when it is asked for, in the request that needs it.
///
/// A request pins every expert that is resident or loading, then reserves a slot for each other one: a free slot, or the
/// least recently used that nothing uses. It reads them after letting go of the store, so a read holds up no other
/// request. Requests for an expert that is loading get leases that wait for that load.
///
/// A failed read fails its load, not the request: whoever reads the lease sees the failure. The slot then serves no one,
/// and can be loaded again once nothing uses it.
pub struct OnDemand<B: Backend, R> {
    backend: Arc<B>,
    reader: R,
    slots: Mutex<Pool<B>>,
}

struct Pool<B: Backend> {
    slots: Vec<Arc<Slot<B>>>,
    /// When each slot was last asked for.
    used: Vec<u64>,
    now: u64,
}

/// A load that a request has to do: its fill, and where each part of the record goes.
struct Load<B: Backend> {
    fill: Fill<B>,
    parts: Vec<Range<usize>>,
}

/// Leases in the order asked for, and the loads they wait on that are still to be done.
type Reserved<B> = (Vec<Lease<B>>, Vec<Load<B>>);

impl<B: Backend, R: fmt::Debug> fmt::Debug for OnDemand<B, R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OnDemand")
            .field("reader", &self.reader)
            .finish_non_exhaustive()
    }
}

impl<B: Backend, R: Reader> OnDemand<B, R> {
    /// A store with `slots` slots, each as large as `reader`'s largest record.
    pub fn new(backend: Arc<B>, slots: u32, reader: R) -> Result<Self> {
        let desc = TensorDesc::new(DType::U8, [reader.size()]);
        let slots: Vec<_> = (0..slots)
            .map(|i| Slot::new(&*backend, i, &desc))
            .collect::<Result<_>>()?;
        Ok(Self {
            backend,
            reader,
            slots: Mutex::new(Pool {
                used: vec![0; slots.len()],
                slots,
                now: 0,
            }),
        })
    }

    /// Whether a slot holds `key` or is loading it.
    pub fn is_reserved(&self, key: ExpertKey) -> bool {
        let slots = self.slots.lock().unwrap_or_else(PoisonError::into_inner);
        slots.serving(key).is_some()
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
        slots.now += 1;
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
            let at = slots.evictable().ok_or(Error::Pinned)?;
            let fill = Slot::assign(&mut slots.slots[at], key, &self.backend)?;
            placed.insert(key, at);
            loads.push(Load { fill, parts });
        }
        let now = slots.now;
        let leases = ids
            .iter()
            .map(|&expert| {
                let at = placed[&ExpertKey { layer, expert }];
                slots.used[at] = now;
                Slot::lease(&slots.slots[at])
            })
            .collect::<Result<_>>()?;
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

impl<B: Backend> Pool<B> {
    /// The slot that holds `key`, or is loading it.
    fn serving(&self, key: ExpertKey) -> Option<usize> {
        let slot = Slot::serving(&self.slots, key)?;
        self.slots.iter().position(|s| Arc::ptr_eq(s, slot))
    }

    /// A slot that nothing uses: one that holds nothing, or the least recently used.
    fn evictable(&self) -> Option<usize> {
        let idle = self
            .slots
            .iter()
            .enumerate()
            .filter(|(_, s)| !Slot::is_busy(s));
        idle.map(|(at, _)| at).min_by_key(|&at| {
            let holds = matches!(self.slots[at].status(), SlotStatus::Resident(_));
            (holds, self.used[at])
        })
    }
}

impl<B: Backend, R: Reader> ExpertStore<B> for OnDemand<B, R> {
    fn request(&self, layer: u16, ids: &[u16], _prio: Priority) -> Result<Vec<Lease<B>>> {
        let (leases, loads) = self.reserve(layer, ids)?;
        for load in loads {
            let outcome = self.read(&load);
            load.fill.finish(outcome);
        }
        Ok(leases)
    }
}
