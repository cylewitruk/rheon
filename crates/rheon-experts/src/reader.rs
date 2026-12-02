//! Where experts' records come from.

use std::{borrow::Cow, collections::HashMap, fmt, ops::Range, sync::Arc};

use rheon_core::{
    Error, ExpertCatalog, ExpertKey, Layout, QuantFormat, RecordLayout, Result, TensorSource,
};

/// Reads the parts of experts' records.
pub trait Reader: Send + Sync {
    /// Bytes of the largest record.
    fn size(&self) -> usize;
    /// Where each part of `key`'s record is. Fails if there is no such expert.
    fn parts(&self, key: ExpertKey) -> Result<Vec<Range<usize>>>;
    /// The bytes of part `part` of `key`'s record.
    fn read(&self, key: ExpertKey, part: usize) -> Result<Cow<'_, [u8]>>;
}

/// Reads experts' tensors from a checkpoint, as a catalog names them.
pub struct SourceReader<Q: QuantFormat, T> {
    catalog: Arc<ExpertCatalog<Q>>,
    source: T,
}

impl<Q: QuantFormat, T> fmt::Debug for SourceReader<Q, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SourceReader")
            .field("catalog", &self.catalog)
            .finish_non_exhaustive()
    }
}

impl<Q: QuantFormat, T: TensorSource> SourceReader<Q, T> {
    /// Reads the experts of `catalog` from `source`.
    pub const fn new(catalog: Arc<ExpertCatalog<Q>>, source: T) -> Self {
        Self { catalog, source }
    }
}

impl<Q: QuantFormat, T: TensorSource + Send + Sync> Reader for SourceReader<Q, T> {
    fn size(&self) -> usize {
        self.catalog.size()
    }

    fn parts(&self, key: ExpertKey) -> Result<Vec<Range<usize>>> {
        self.catalog.tensors(key)?;
        let layout = self.catalog.layout(key.layer)?;
        Ok(layout.parts().map(|p| p.range.clone()).collect())
    }

    fn read(&self, key: ExpertKey, part: usize) -> Result<Cow<'_, [u8]>> {
        let missing = || Error::InvalidConfig(format!("no part {part} of {key:?}"));
        let name = self.catalog.tensors(key)?.get(part).ok_or_else(missing)?;
        let layout = self.catalog.layout(key.layer)?;
        let stored = layout.parts().nth(part).ok_or_else(missing)?;
        let tensor = self.source.require(name)?;
        if *tensor.desc() != stored.desc {
            return Err(Error::Shape(format!(
                "{name} is {:?}, not {:?}",
                tensor.desc(),
                stored.desc
            )));
        }
        Ok(Cow::Borrowed(tensor.bytes()))
    }
}

/// Records held in memory, for tests and small models.
#[derive(Clone, Debug, Default)]
pub struct MemoryReader {
    /// Where the parts of each layer's records are.
    layers: HashMap<u16, Vec<Range<usize>>>,
    records: HashMap<ExpertKey, Vec<u8>>,
}

impl MemoryReader {
    /// Reads no experts yet.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds layer `layer`, whose experts' records are `records`, by expert. Fails, adding nothing, unless each is as
    /// long as `layout` says and the layer is new.
    pub fn add<L: Layout>(
        &mut self,
        layer: u16,
        layout: &RecordLayout<L>,
        records: impl IntoIterator<Item = (u16, Vec<u8>)>,
    ) -> Result<()> {
        if self.layers.contains_key(&layer) {
            return Err(Error::InvalidConfig(format!("layer {layer} added twice")));
        }
        let records: Vec<_> = records.into_iter().collect();
        for (expert, record) in &records {
            if record.len() != layout.size() {
                return Err(Error::Shape(format!(
                    "expert {expert} of layer {layer} has {} of {} bytes",
                    record.len(),
                    layout.size()
                )));
            }
        }
        self.layers
            .insert(layer, layout.parts().map(|p| p.range.clone()).collect());
        self.records.extend(
            records
                .into_iter()
                .map(|(expert, r)| (ExpertKey { layer, expert }, r)),
        );
        Ok(())
    }
}

impl Reader for MemoryReader {
    fn size(&self) -> usize {
        self.records.values().map(Vec::len).max().unwrap_or(0)
    }

    fn parts(&self, key: ExpertKey) -> Result<Vec<Range<usize>>> {
        self.layers
            .get(&key.layer)
            .filter(|_| self.records.contains_key(&key))
            .cloned()
            .ok_or_else(|| Error::InvalidConfig(format!("no expert {key:?}")))
    }

    fn read(&self, key: ExpertKey, part: usize) -> Result<Cow<'_, [u8]>> {
        let parts = self.parts(key)?;
        parts
            .get(part)
            .and_then(|range| self.records[&key].get(range.clone()))
            .map(Cow::Borrowed)
            .ok_or_else(|| Error::InvalidConfig(format!("no part {part} of {key:?}")))
    }
}
