//! Where experts' records come from.

use std::{borrow::Cow, collections::HashMap, fmt, ops::Range, sync::Arc};

use rheon_core::{
    Error, ExpertCatalog, ExpertKey, Experts, Layout, RecordLayout, Result, TensorDesc,
    TensorSource,
};

/// Reading or placing an expert record failed.
#[derive(Debug, thiserror::Error)]
pub enum AccessError {
    /// The part does not fit its placement or the read extends beyond it.
    #[error(
        "{bytes} bytes at {at} of part {part} of {key:?}, of {held} read and {placed:?} placed"
    )]
    Bounds {
        /// Requested key.
        key: ExpertKey,
        /// Tensor part.
        part: usize,
        /// Offset in the part.
        at: usize,
        /// Byte count.
        bytes: usize,
        /// Available bytes.
        held: usize,
        /// Bytes assigned to the part.
        placed: Option<usize>,
    },
    /// The record has no such part.
    #[error("no part {part} of {key:?}")]
    Part {
        /// Requested key.
        key: ExpertKey,
        /// Tensor part.
        part: usize,
    },
    /// The tensor type or dimensions disagree with the catalog.
    #[error("{name} of {key:?} is {actual:?} of {raw:?}, expected {expected:?} of {raw_type:?}")]
    Layout {
        /// Requested key.
        key: ExpertKey,
        /// Name in the input.
        name: String,
        /// Observed value.
        actual: TensorDesc,
        /// Stored scalar name.
        raw: Option<String>,
        /// Required value.
        expected: TensorDesc,
        /// Expected scalar name.
        raw_type: Option<String>,
    },
    /// A layer was already installed.
    #[error("layer {layer} added twice")]
    DuplicateLayer {
        /// Layer index.
        layer: u16,
    },
    /// A record has the wrong byte count.
    #[error("expert {expert} of layer {layer} has {actual} of {expected} bytes")]
    Size {
        /// Expert index.
        expert: u16,
        /// Layer index.
        layer: u16,
        /// Observed value.
        actual: usize,
        /// Required value.
        expected: usize,
    },
    /// The reader does not hold this expert.
    #[error("no expert {key:?}")]
    Missing {
        /// Requested key.
        key: ExpertKey,
    },
    /// The resident set lists the same expert twice.
    #[error("{key:?} twice")]
    Duplicate {
        /// Requested key.
        key: ExpertKey,
    },
}

/// Reads the parts of experts' records.
pub trait Reader: Send + Sync {
    /// Bytes of the largest record.
    fn size(&self) -> usize;
    /// Where each part of `key`'s record is. Fails if there is no such expert.
    fn parts(&self, key: ExpertKey) -> Result<Vec<Range<usize>>>;

    /// Whether it has the expert `key`. By default, whether it says where its [parts](Self::parts) are.
    fn has(&self, key: ExpertKey) -> bool {
        self.parts(key).is_ok()
    }

    /// The bytes of part `part` of `key`'s record.
    fn read(&self, key: ExpertKey, part: usize) -> Result<Cow<'_, [u8]>>;

    /// Reads the bytes of part `part` of `key`'s record from byte `at` of it into `to`. If it fails, `to` holds anything.
    ///
    /// The default copies from [`read`](Self::read), whole parts each time, which suits records already in memory. A reader from
    /// disk reads just those bytes.
    fn read_into(&self, key: ExpertKey, part: usize, at: usize, to: &mut [u8]) -> Result<()> {
        let bytes = self.read(key, part)?;
        let len = self.parts(key)?.get(part).map(ExactSizeIterator::len);
        let piece = (len == Some(bytes.len()))
            .then(|| bytes.get(at..at.checked_add(to.len())?))
            .flatten();
        let Some(piece) = piece else {
            return Err(Error::mismatch(AccessError::Bounds {
                key,
                part,
                at,
                bytes: to.len(),
                held: bytes.len(),
                placed: len,
            }));
        };
        to.copy_from_slice(piece);
        Ok(())
    }

    /// The ranges of a slot that `key`'s record is read into, each in pieces: its parts, or ranges joining neighbouring ones.
    /// Between the parts a run joins, the slot then holds anything.
    fn runs(&self, key: ExpertKey) -> Result<Vec<Range<usize>>> {
        self.parts(key)
    }

    /// Reads the bytes of run `run` of `key`'s record from byte `at` of it into `to`, as [`read_into`](Self::read_into) does a
    /// part's. If it fails, `to` holds anything.
    fn read_run_into(&self, key: ExpertKey, run: usize, at: usize, to: &mut [u8]) -> Result<()> {
        self.read_into(key, run, at, to)
    }
}

/// Reads experts' tensors from a checkpoint, as a catalog names them. It has the experts whose records' tensors the checkpoint holds: a
/// catalog may describe others, such as a peer's.
pub struct SourceReader<X: Experts, T> {
    catalog: Arc<ExpertCatalog<X>>,
    source: T,
    /// Bytes of the largest record that it has.
    size: usize,
}

impl<X: Experts, T> fmt::Debug for SourceReader<X, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SourceReader")
            .field("catalog", &self.catalog)
            .finish_non_exhaustive()
    }
}

impl<X: Experts, T: TensorSource> SourceReader<X, T> {
    /// Reads the experts of `catalog` from `source`.
    pub fn new(catalog: Arc<ExpertCatalog<X>>, source: T) -> Self {
        let held = catalog.keys().filter(|&key| holds(&catalog, &source, key));
        let layouts = held.filter_map(|key| catalog.layout(key).ok());
        let size = layouts.map(RecordLayout::size).max().unwrap_or(0);
        Self {
            catalog,
            source,
            size,
        }
    }
}

/// Whether `source` holds every tensor of `key`'s record, as `catalog` names them.
fn holds<X: Experts>(
    catalog: &ExpertCatalog<X>,
    source: &impl TensorSource,
    key: ExpertKey,
) -> bool {
    let tensors = catalog.tensors(key);
    tensors.is_ok_and(|names| names.iter().all(|name| source.any(name).is_some()))
}

impl<X: Experts, T: TensorSource + Send + Sync> Reader for SourceReader<X, T> {
    /// The largest of the records it has; none if it has none.
    fn size(&self) -> usize {
        self.size
    }

    fn parts(&self, key: ExpertKey) -> Result<Vec<Range<usize>>> {
        let layout = self.catalog.layout(key)?;
        Ok(layout.parts().map(|p| p.range.clone()).collect())
    }

    fn has(&self, key: ExpertKey) -> bool {
        holds(&self.catalog, &self.source, key)
    }

    fn read(&self, key: ExpertKey, part: usize) -> Result<Cow<'_, [u8]>> {
        let missing = || Error::request(AccessError::Part { key, part });
        let name = self.catalog.tensors(key)?.get(part).ok_or_else(missing)?;
        let layout = self.catalog.layout(key)?;
        let stored = layout.parts().nth(part).ok_or_else(missing)?;
        let tensor = self.source.require_any(name)?;
        let raw = (self.source.tensor(name).is_none())
            .then(|| self.source.raw(name).map(|(dtype, _, _)| dtype))
            .flatten();
        let raw_type = self.catalog.raw_types(key)?.get(part).ok_or_else(missing)?;
        if *tensor.desc() != stored.desc || raw != raw_type.as_deref() {
            return Err(Error::mismatch(AccessError::Layout {
                key,
                name: name.clone(),
                actual: tensor.desc().clone(),
                raw: raw.map(str::to_owned),
                expected: stored.desc.clone(),
                raw_type: raw_type.clone(),
            }));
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
            return Err(Error::request(AccessError::DuplicateLayer { layer }));
        }
        let records: Vec<_> = records.into_iter().collect();
        for (expert, record) in &records {
            if record.len() != layout.size() {
                return Err(Error::mismatch(AccessError::Size {
                    expert: *expert,
                    layer,
                    actual: record.len(),
                    expected: layout.size(),
                }));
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

    fn has(&self, key: ExpertKey) -> bool {
        self.records.contains_key(&key)
    }

    fn parts(&self, key: ExpertKey) -> Result<Vec<Range<usize>>> {
        self.layers
            .get(&key.layer)
            .filter(|_| self.records.contains_key(&key))
            .cloned()
            .ok_or_else(|| Error::request(AccessError::Missing { key }))
    }

    fn read(&self, key: ExpertKey, part: usize) -> Result<Cow<'_, [u8]>> {
        let parts = self.parts(key)?;
        parts
            .get(part)
            .and_then(|range| self.records[&key].get(range.clone()))
            .map(Cow::Borrowed)
            .ok_or_else(|| Error::request(AccessError::Part { key, part }))
    }
}
