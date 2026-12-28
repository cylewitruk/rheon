//! Experts that are all loaded.

use std::{collections::BTreeMap, fmt, sync::Arc};

use rheon_core::{
    Backend, DType, Error, ExpertKey, ExpertStore, Lease, Priority, Result, Slot, TensorDesc,
    capability::ResidentStore,
};

use crate::{AccessError, Reader, store::fill};

/// A store of experts that are loaded once, and stay.
pub struct Resident<B: Backend> {
    experts: BTreeMap<ExpertKey, Arc<Slot<B>>>,
}

impl<B: Backend> ResidentStore<B> for Resident<B> {}

impl<B: Backend> fmt::Debug for Resident<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Resident")
            .field("experts", &self.experts.len())
            .finish_non_exhaustive()
    }
}

impl<B: Backend> Resident<B> {
    /// Loads `experts` from `reader`. Fails if one can't be read.
    pub fn load(
        backend: &B,
        reader: &impl Reader,
        experts: impl IntoIterator<Item = ExpertKey>,
    ) -> Result<Self> {
        let mut loaded = BTreeMap::new();
        for (index, key) in (0..).zip(experts) {
            let runs = reader.runs(key)?;
            let size = runs.iter().map(|run| run.end).max().unwrap_or(0);
            let desc = TensorDesc::new(DType::U8, [size]);
            let mut slot = Slot::new(backend, index, &desc)?;
            let load = Slot::assign(&mut slot, key, backend)?;
            fill(reader, &load, &runs)?;
            load.finish(Ok(()));
            if loaded.insert(key, slot).is_some() {
                return Err(Error::request(AccessError::Duplicate { key }));
            }
        }
        Ok(Self { experts: loaded })
    }
}

impl<B: Backend> ExpertStore<B> for Resident<B> {
    fn request(&self, layer: u16, ids: &[u16], _prio: Priority) -> Result<Vec<Lease<B>>> {
        let lease = |&expert: &u16| {
            let key = ExpertKey { layer, expert };
            let slot = self.experts.get(&key);
            Slot::lease(slot.ok_or_else(|| Error::request(AccessError::Missing { key }))?)
        };
        ids.iter().map(lease).collect()
    }

    fn stay(&self, layer: u16) -> Result<Vec<Lease<B>>> {
        let key = |expert| ExpertKey { layer, expert };
        let layer = self.experts.range(key(0)..=key(u16::MAX));
        layer.map(|(_, slot)| Slot::lease(slot)).collect()
    }
}
