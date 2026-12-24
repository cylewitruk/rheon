//! Reading experts' records straight from their files on disk, past the system's cache, from one source or several.
//!
//! [`Disks`] reads from the sources added to it, each opened as what it is: a folder of safetensors files ([`Safetensors`]: a
//! checkpoint, a plain mirror, a rank's folder) or a [contiguous](contiguous) copy ([`Contiguous`]), laid out its own way. Each is
//! checked against the catalog when added. Each read goes to the source, of those holding the whole expert, with the fewest reads
//! under way, so sources on other disks add their speed; a piece whose read fails there with an I/O error is read again whole from each
//! other source holding the expert, until one serves it. Each piece is read as whole blocks where the shard allows it, straight into
//! its place or through a buffer. On Unix.

#![cfg(unix)]

#[cfg(target_os = "macos")]
use std::os::fd::AsRawFd as _;
use std::{
    borrow::Cow,
    collections::{HashMap, HashSet},
    fmt,
    fs::File,
    io, iter,
    ops::Range,
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicU64, AtomicUsize, Ordering},
    },
};

use rheon_core::{
    Error, ExpertCatalog, ExpertKey, Experts, QuantFormat as _, RecordLayout, Result, TensorDesc,
};
use rheon_experts::{AccessError, Reader, Stacks, Ways};
use rheon_weights_safetensors::{Laid, Places, value_size};

mod aligned;
pub mod contiguous;
mod sources;
mod tables;

pub use aligned::Reads;
use aligned::{Counts, Shard};
use contiguous::Manifest;
pub use sources::{Contiguous, Origin, Safetensors, Source};
pub use tables::{DiskRows, Gather, GatherError, Reading, RowReads, TableError};

/// A disk source does not describe the requested record.
#[derive(Debug, thiserror::Error)]
pub enum SourceError {
    /// A part refers to an absent file.
    #[error("no file {file} in {path:?}")]
    Shard {
        /// Shard index.
        file: usize,
        /// Source path.
        path: PathBuf,
    },
    /// A read extends beyond a part.
    #[error("{bytes} bytes at {at} of part {part} of {key:?}")]
    Bounds {
        /// Requested key.
        key: ExpertKey,
        /// Tensor part.
        part: usize,
        /// Offset within the record piece.
        at: usize,
        /// Byte count.
        bytes: usize,
    },
    /// The run or requested range is absent.
    #[error("{bytes} bytes at {at} of run {run} of {key:?}")]
    Run {
        /// Requested key.
        key: ExpertKey,
        /// Run index.
        run: usize,
        /// Offset within the record piece.
        at: usize,
        /// Byte count.
        bytes: usize,
    },
    /// A whole record has no first part.
    #[error("no part of {key:?}")]
    Empty {
        /// Requested key.
        key: ExpertKey,
    },
    /// The tensor's byte count cannot represent whole values.
    #[error("{name}, {desc:?}, isn't of whole values of {raw_type}")]
    Scalar {
        /// Name in the input.
        name: String,
        /// Tensor descriptor.
        desc: TensorDesc,
        /// Scalar name.
        raw_type: String,
    },
    /// The checkpoint holds only some tensors of an expert.
    #[error("{key:?} has only some of its tensors in {path:?}, and no {name}")]
    Incomplete {
        /// Requested key.
        key: ExpertKey,
        /// Name in the input.
        name: String,
        /// Source path.
        path: PathBuf,
    },
}

/// Reads the experts of a catalog from the sources added to it: folders of safetensors files, and contiguous copies.
pub struct Disks<X: Experts> {
    catalog: Arc<ExpertCatalog<X>>,
    /// The experts some source holds whole.
    held: HashSet<ExpertKey>,
    /// The experts read as one run: some source holds each in one.
    whole: HashSet<ExpertKey>,
    /// Whether experts a source holds in one run are read as one.
    whole_records: bool,
    /// Every way in which a source may keep experts.
    ways: Ways,
    /// The sources, in the order added.
    sources: Vec<Added>,
}

/// Where a part of a record is: its file, and its bytes there.
struct Part {
    file: usize,
    range: Range<u64>,
}

/// A source added: its files, and where each expert it holds is in them.
struct Added {
    /// Its folder.
    dir: PathBuf,
    /// Shard names indexed like the open files.
    names: Box<[String]>,
    files: Box<[Shard<File>]>,
    /// How it has the experts.
    stacks: Stacks,
    parts: HashMap<ExpertKey, Box<[Part]>>,
    /// The experts it holds in one run.
    in_one: HashSet<ExpertKey>,
    /// Reads under way.
    busy: AtomicUsize,
    /// Bytes read.
    bytes: AtomicU64,
    counts: Counts,
}

/// A physical read that failed at one source.
#[derive(Debug, thiserror::Error)]
#[error("{path:?}, {bytes} bytes at {offset}: {source}")]
pub struct FileRead {
    /// Path of the open shard.
    pub path: PathBuf,
    /// Absolute offset in the shard.
    pub offset: u64,
    /// Requested bytes.
    pub bytes: usize,
    /// Original operating system error.
    #[source]
    pub source: io::Error,
}

/// Every available source failed to serve an expert.
#[derive(Debug, thiserror::Error)]
pub struct ReadFailure {
    /// Requested expert.
    pub key: ExpertKey,
    /// First failure, also available through the error chain.
    #[source]
    pub first: FileRead,
    /// Remaining failures in retry order.
    pub others: Vec<FileRead>,
}

impl fmt::Display for ReadFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "reading {:?}: {}", self.key, self.first)?;
        for error in &self.others {
            write!(f, "; {error}")?;
        }
        Ok(())
    }
}

/// Only failed file reads are retried on another source.
enum Attempt {
    /// Another source cannot fix the request.
    Rejected(Error),
    /// Reading this shard failed.
    Failed(FileRead),
}

impl Added {
    /// Reads `to.len()` bytes from `start` of file `file` into `to`.
    fn read(&self, file: usize, start: u64, to: &mut [u8]) -> std::result::Result<(), Attempt> {
        let shard = (self.files.get(file))
            .ok_or_else(|| {
                Error::contract(SourceError::Shard {
                    file,
                    path: self.dir.clone(),
                })
            })
            .map_err(Attempt::Rejected)?;
        shard.read(start, to, &self.counts).map_err(|source| {
            Attempt::Failed(FileRead {
                path: self.dir.join(&self.names[file]),
                offset: start,
                bytes: to.len(),
                source,
            })
        })?;
        self.bytes.fetch_add(to.len() as u64, Ordering::Relaxed);
        Ok(())
    }
}

/// A source counted busy while this lives.
struct Busy<'a>(&'a Added);

impl<'a> Busy<'a> {
    fn of(source: &'a Added) -> Self {
        source.busy.fetch_add(1, Ordering::Relaxed);
        Self(source)
    }

    /// Counts `source` busy if its count is still `seen`.
    fn if_still(source: &'a Added, seen: usize) -> Option<Self> {
        (source.busy)
            .compare_exchange(seen, seen + 1, Ordering::Relaxed, Ordering::Relaxed)
            .ok()
            .map(|_| Self(source))
    }
}

impl Drop for Busy<'_> {
    fn drop(&mut self) {
        self.0.busy.fetch_sub(1, Ordering::Relaxed);
    }
}

impl<X: Experts> fmt::Debug for Disks<X> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Disks")
            .field("experts", &self.held.len())
            .field("sources", &self.sources.len())
            .finish_non_exhaustive()
    }
}

impl<X: Experts> Disks<X> {
    /// The same, reading each expert that a source holds in one run as one run ([`Reader::runs`]) if `on`; off unless told.
    #[must_use]
    pub fn whole_records(mut self, on: bool) -> Self {
        self.whole_records = on;
        self.settle();
        self
    }

    /// Works out which experts are held, and which are read as one run.
    fn settle(&mut self) {
        let (mut held, mut whole) = (HashSet::new(), HashSet::new());
        for source in &mut self.sources {
            source.in_one.clear();
            for (&key, parts) in &source.parts {
                held.insert(key);
                let layout = self.catalog.layout(key);
                let in_one = |layout: &RecordLayout<_>| {
                    in_one_run(layout.parts().map(|part| &part.range), parts)
                };
                if layout.is_ok_and(in_one) {
                    source.in_one.insert(key);
                    if self.whole_records {
                        whole.insert(key);
                    }
                }
            }
        }
        self.held = held;
        self.whole = whole;
    }

    /// The least busy of the sources holding `key` but `tried` as their counts were seen, the first added on a tie, counted busy, with
    /// its place in the order added and its parts there; none if no other source holds it.
    fn least_busy(&self, key: ExpertKey, tried: &[usize]) -> Option<(usize, Busy<'_>, &[Part])> {
        let holding = || {
            (self.sources.iter().enumerate())
                .filter(|(n, _)| !tried.contains(n))
                .filter_map(|(n, source)| Some((n, source, &**source.parts.get(&key)?)))
        };
        if let [source] = &*self.sources {
            let parts = source.parts.get(&key).filter(|_| tried.is_empty())?;
            return Some((0, Busy::of(source), parts));
        }

        // The least count seen is taken only if it is still that count, else the choice is made again: while no reads finish, threads
        // choosing at once never take the same count of one source, so they spread as the counts say.
        loop {
            let counted = holding()
                .map(|(n, source, parts)| (source.busy.load(Ordering::Relaxed), n, source, parts));
            let (seen, n, source, parts) = counted.min_by_key(|(seen, ..)| *seen)?;
            if let Some(busy) = Busy::if_still(source, seen) {
                return Some((n, busy, parts));
            }
        }
    }

    /// Retries a failed read on the least busy remaining source, breaking ties by insertion order.
    /// Returns `AccessError::Missing` if none holds the expert or `ReadFailure` if every read failed.
    /// Invalid requests fail immediately.
    fn read_from_any(
        &self,
        key: ExpertKey,
        mut read: impl FnMut(&Added, &[Part]) -> std::result::Result<(), Attempt>,
    ) -> Result<()> {
        let mut tried = Vec::new();
        let mut failure: Option<ReadFailure> = None;
        while let Some((n, busy, parts)) = self.least_busy(key, &tried) {
            match read(busy.0, parts) {
                Ok(()) => return Ok(()),
                Err(Attempt::Rejected(error)) => return Err(error),
                Err(Attempt::Failed(cause)) => {
                    busy.0.counts.failed();
                    tried.push(n);
                    if let Some(previous) = &mut failure {
                        previous.others.push(cause);
                    } else {
                        failure = Some(ReadFailure {
                            key,
                            first: cause,
                            others: Vec::new(),
                        });
                    }
                }
            }
        }

        Err(match failure {
            Some(failure) => Error::backend(failure),
            None => Error::request(AccessError::Missing { key }),
        })
    }

    /// Bytes read from each source, in the order added.
    pub fn bytes(&self) -> Vec<u64> {
        let bytes = (self.sources.iter()).map(|source| source.bytes.load(Ordering::Relaxed));
        bytes.collect()
    }

    /// Reads made, by how, and bytes asked for and read, over all sources.
    pub fn reads(&self) -> Reads {
        self.reads_by_source().into_iter().sum()
    }

    /// The same for each source, in the order added.
    pub fn reads_by_source(&self) -> Vec<Reads> {
        self.sources
            .iter()
            .map(|source| source.counts.reads())
            .collect()
    }
}

impl<X: Experts> Reader for Disks<X> {
    /// The largest record of those it holds: a catalog may describe others, such as a peer's, that this never reads.
    fn size(&self) -> usize {
        (self.held.iter())
            .filter_map(|&key| self.catalog.layout(key).ok())
            .map(RecordLayout::size)
            .max()
            .unwrap_or(0)
    }

    /// Whether some source holds all of its tensors.
    fn has(&self, key: ExpertKey) -> bool {
        self.held.contains(&key)
    }

    fn parts(&self, key: ExpertKey) -> Result<Vec<Range<usize>>> {
        if !self.has(key) {
            return Err(Error::request(AccessError::Missing { key }));
        }
        let layout = self.catalog.layout(key)?;
        Ok(layout.parts().map(|p| p.range.clone()).collect())
    }

    fn read(&self, key: ExpertKey, part: usize) -> Result<Cow<'_, [u8]>> {
        let len = (self.parts(key)?.get(part).map(ExactSizeIterator::len))
            .ok_or_else(|| Error::request(AccessError::Part { key, part }))?;
        let mut bytes = vec![0; len];
        self.read_into(key, part, 0, &mut bytes)?;
        Ok(Cow::Owned(bytes))
    }

    fn read_into(&self, key: ExpertKey, part: usize, at: usize, to: &mut [u8]) -> Result<()> {
        let len = to.len();
        self.read_from_any(key, |source, parts| {
            let Some(Part { file, range }) = parts.get(part) else {
                return Err(Attempt::Rejected(Error::request(AccessError::Part {
                    key,
                    part,
                })));
            };
            let start = (range.start.checked_add(at as u64)).filter(|start| {
                start
                    .checked_add(len as u64)
                    .is_some_and(|end| end <= range.end)
            });
            let Some(start) = start else {
                return Err(Attempt::Rejected(Error::mismatch(SourceError::Bounds {
                    key,
                    part,
                    at,
                    bytes: len,
                })));
            };
            source.read(*file, start, to)
        })
    }

    fn runs(&self, key: ExpertKey) -> Result<Vec<Range<usize>>> {
        let parts = self.parts(key)?;
        if !self.whole.contains(&key) {
            return Ok(parts);
        }
        let start = parts.iter().map(|part| part.start).min();
        let end = parts.iter().map(|part| part.end).max();
        Ok(start
            .zip(end)
            .map(|(start, end)| iter::once(start..end).collect())
            .unwrap_or(parts))
    }

    fn read_run_into(&self, key: ExpertKey, run: usize, at: usize, to: &mut [u8]) -> Result<()> {
        if !self.whole.contains(&key) {
            return self.read_into(key, run, at, to);
        }
        let whole = self.runs(key)?.into_iter().nth(run);
        let piece = whole.and_then(|whole| {
            let start = whole.start.checked_add(at)?;
            let end = start
                .checked_add(to.len())
                .filter(|&end| end <= whole.end)?;
            Some(start..end)
        });
        let Some(piece) = piece else {
            return Err(Error::mismatch(SourceError::Run {
                key,
                run,
                at,
                bytes: to.len(),
            }));
        };
        let layout = self.catalog.layout(key)?;

        // One source for the whole piece, counted busy until its last read.
        self.read_from_any(key, |source, parts| {
            // A source holding the record in one run reads the piece whole, gaps included, from where its first part lies.
            if source.in_one.contains(&key) {
                let first = (layout.parts().map(|part| part.range.start).zip(parts))
                    .min_by_key(|(slot, _)| *slot);
                let Some((slot, Part { file, range })) = first else {
                    return Err(Attempt::Rejected(Error::request(SourceError::Empty {
                        key,
                    })));
                };
                return source.read(*file, range.start + (piece.start - slot) as u64, to);
            }
            let placed = layout.parts().map(|part| &part.range).zip(parts);
            for (file, start, slot) in calls(placed, &piece) {
                source.read(
                    file,
                    start,
                    &mut to[slot.start - piece.start..slot.end - piece.start],
                )?;
            }
            Ok(())
        })
    }
}

/// The reads that bring bytes `piece` of a slot from a copy whose parts lie at `placed` (each part's range in the slot, and where it
/// is there): each part's share of the piece, joined with the one before where both lie forward in one file at the same distance
/// apart as in the slot. Each is a file, where in it the read starts, and the bytes of the slot it fills.
fn calls<'a>(
    placed: impl Iterator<Item = (&'a Range<usize>, &'a Part)>,
    piece: &Range<usize>,
) -> Vec<(usize, u64, Range<usize>)> {
    let mut calls: Vec<(usize, u64, Range<usize>)> = Vec::new();
    for (stored, Part { file, range }) in placed {
        let slot = stored.start.max(piece.start)..stored.end.min(piece.end);
        if slot.is_empty() {
            continue;
        }
        let start = range.start + (slot.start - stored.start) as u64;
        match calls.last_mut() {
            Some((at, from, joined))
                if at == file
                    && slot.start >= joined.end
                    && start.checked_sub(*from) == Some((slot.start - joined.start) as u64) =>
            {
                joined.end = slot.end;
            }
            _ => calls.push((*file, start, slot)),
        }
    }
    calls
}

/// Whether `parts`, a record's in a copy, lie in one file, each as far from the first as in the slot, where `placed` puts them.
fn in_one_run<'a>(placed: impl Iterator<Item = &'a Range<usize>>, parts: &[Part]) -> bool {
    let mut placed = placed.zip(parts).peekable();
    let Some(&(origin, first)) = placed.peek() else {
        return false;
    };
    let mut count = 0;
    let all = placed.all(|(slot, part)| {
        count += 1;
        let apart = |at: u64, from: u64| i128::from(at) - i128::from(from);
        part.file == first.file
            && apart(slot.start as u64, origin.start as u64)
                == apart(part.range.start, first.range.start)
    });
    all && count == parts.len()
}

/// Reads `file` past the system's cache from now on, where the system offers that.
#[cfg(target_os = "macos")]
fn skip_cache(file: &File) -> Result<()> {
    // SAFETY: the descriptor is the file's own and open, and the call takes no memory.
    if unsafe { libc::fcntl(file.as_raw_fd(), libc::F_NOCACHE, 1) } == -1 {
        return Err(io::Error::last_os_error().into());
    }
    Ok(())
}

#[cfg(not(target_os = "macos"))]
#[expect(clippy::unnecessary_wraps, reason = "as on macOS")]
const fn skip_cache(_: &File) -> Result<()> {
    Ok(())
}

/// Where tensor `name` is. It is a tensor of its own, or a slice of a stacked one.
fn place<'a>(places: &'a Places, stacks: &Stacks, name: &str) -> Option<Located<'a>> {
    if let Some(own) = located(places, &stacks.housed(name)) {
        return Some(own);
    }
    let slice = stacks.resolve(name, |stacked| Some(places.get(stacked)?.desc.clone()))?;
    let stacked = places.get(&slice.tensor)?;
    let start = stacked.range.start + u64::try_from(slice.range.start).ok()?;
    let end = stacked.range.start + u64::try_from(slice.range.end).ok()?;
    (end <= stacked.range.end).then_some(Located {
        file: stacked.file,
        desc: Cow::Owned(slice.desc),
        range: start..end,
        raw: None,
    })
}

/// The names of each expert's matrices in `catalog`.
fn matrices_of<X: Experts>(catalog: &ExpertCatalog<X>) -> Vec<&[String]> {
    (catalog.keys())
        .filter_map(|key| catalog.matrices(key).ok())
        .collect()
}

/// How the folder whose tensors are `places` has the experts of `catalog`, which may be in any of `ways`: as the most are whole, each
/// tensor that the catalog names there; else as it has parts of the most; else each on its own, as named.
fn found<X: Experts>(catalog: &ExpertCatalog<X>, places: &Places, ways: &Ways) -> Stacks {
    let experts: Vec<&[String]> = (catalog.keys())
        .filter_map(|key| catalog.tensors(key).ok())
        .collect();
    let whole = |way: &Stacks| {
        let there = |name: &String| place(places, way, name).is_some();
        let whole = experts.iter().filter(|expert| expert.iter().all(there));
        whole.count()
    };
    let parts = || {
        let tensors = places.tensors().map(|(name, _)| name);
        ways.find_parts(&matrices_of(catalog), tensors, X::Quant::matrix_of)
    };
    (ways.find(experts.len(), whole).or_else(parts)).unwrap_or_else(|| ways.each())
}

/// How the contiguous copy whose tensors are `places` has the experts of `catalog`, by its experts' shards alone: those `manifest` names.
fn found_in_copy<X: Experts>(
    catalog: &ExpertCatalog<X>,
    (places, manifest): (&Places, &Manifest),
    ways: &Ways,
) -> Stacks {
    let shards: HashSet<&str> = manifest.shards.iter().map(|s| s.name.as_str()).collect();
    let tensors = (places.tensors())
        .filter(|(_, file)| shards.contains(places.files()[*file].as_str()))
        .map(|(name, _)| name);
    ways.find_parts(&matrices_of(catalog), tensors, X::Quant::matrix_of)
        .unwrap_or_else(|| ways.each())
}

/// `catalog` as a folder with `stacks` has its experts, each on its own.
fn housed<'c, X: Experts>(
    catalog: &'c Arc<ExpertCatalog<X>>,
    stacks: &Stacks,
) -> Cow<'c, Arc<ExpertCatalog<X>>> {
    if stacks.home().is_none() {
        return Cow::Borrowed(catalog);
    }
    let there = catalog.renamed(|name| stacks.housed(name).into_owned());
    Cow::Owned(Arc::new(there))
}

/// Where a tensor of its own is: its file, type and shape, and bytes there; one of a type without a [`DType`](rheon_core::DType) is its
/// bytes ([`TensorDesc::of_bytes`]), and that type's name.
struct Located<'a> {
    file: usize,
    desc: Cow<'a, TensorDesc>,
    range: Range<u64>,
    raw: Option<&'a str>,
}

impl Located<'_> {
    /// Whether it is of `desc`, over as many bytes, and of `raw_type`: a catalog's type for a tensor without a
    /// [`DType`](rheon_core::DType).
    fn is(&self, desc: &TensorDesc, raw_type: Option<&str>) -> bool {
        let len = (self.range.end.checked_sub(self.range.start)).and_then(|n| n.try_into().ok());
        *self.desc == *desc
            && len.is_some_and(|n| desc.check_bytes(n).is_ok())
            && self.raw == raw_type
    }
}

/// Tensor `name` over `range` of a shard's data, such that it is [`located`] as `desc` and `raw_type`: of that type, if it has one, and
/// the shape whose bytes `desc` describes.
fn laid(name: &str, desc: &TensorDesc, raw_type: Option<&str>, range: Range<u64>) -> Result<Laid> {
    let mut laid = Laid::new(name, desc, range);
    if let Some(raw_type) = raw_type {
        match (value_size(raw_type), laid.shape.last_mut()) {
            (Some(size), Some(last)) if last.is_multiple_of(size) => *last /= size,
            _ => {
                return Err(Error::mismatch(SourceError::Scalar {
                    name: name.into(),
                    desc: desc.clone(),
                    raw_type: raw_type.into(),
                }));
            }
        }
        raw_type.clone_into(&mut laid.dtype);
    }
    Ok(laid)
}

/// Where tensor `name` of its own is.
fn located<'a>(places: &'a Places, name: &str) -> Option<Located<'a>> {
    if let Some(own) = places.get(name) {
        return Some(Located {
            file: own.file,
            desc: Cow::Borrowed(own.desc),
            range: own.range,
            raw: None,
        });
    }
    let raw = places.raw(name)?;
    let size = value_size(raw.dtype)?;
    Some(Located {
        file: raw.file,
        desc: Cow::Owned(TensorDesc::of_bytes(raw.shape, size)?),
        range: raw.range,
        raw: Some(raw.dtype),
    })
}

/// The tests' made-up checkpoint, shared with the integration tests.
#[cfg(test)]
#[path = "../tests/common/mod.rs"]
mod common;

#[cfg(test)]
mod tests {
    use std::{
        assert_matches,
        collections::BTreeMap,
        fs::{self, OpenOptions},
        io,
        ops::Range,
        os::unix::fs::FileExt as _,
        path::{Path, PathBuf},
        sync::{Arc, Barrier, atomic::Ordering},
        thread,
    };

    use rheon_core::{DType, Error, ExpertCatalog, Result, TensorDesc, TensorView};
    use rheon_experts::{Reader as _, Ways};
    use rheon_testing::cause;
    use rheon_weights_safetensors::{Laid, header, write as safetensors_write};

    use super::{
        Contiguous, Disks, Places, ReadFailure, Reads, Safetensors, Source,
        contiguous::{self, ManifestError, VerificationError, Writing},
        laid, located,
    };

    use crate::common::{Experts, TempDir, catalog, key, record, tensor};

    #[test]
    fn a_tensor_laid_out_by_its_bytes_and_type_is_the_one_located() {
        let dir = TempDir::new("laid-located");
        for (dtype, size) in [("I8", 1), ("I16", 2), ("F64", 8), ("F32", 4)] {
            let shape = vec![2, 3];
            let len = 6 * size;
            let stored = Laid {
                name: "x".into(),
                dtype: dtype.into(),
                shape,
                range: 0..len,
            };
            let mut file = header([stored.clone()], &BTreeMap::new(), 8).unwrap();
            file.extend(vec![0; usize::try_from(len).unwrap()]);
            fs::write(dir.path().join("a.safetensors"), file).unwrap();
            let places = Places::read(dir.path()).unwrap();
            let there = located(&places, "x").unwrap();
            assert_eq!(there.raw, (dtype != "F32").then_some(dtype));
            assert_eq!(laid("x", &there.desc, there.raw, 0..len).unwrap(), stored);
        }
        // Ten bytes a row aren't whole values of eight, nor of a type nobody sizes.
        let bytes = TensorDesc::new(DType::U8, [2, 10]);
        for raw_type in ["I64", "X3"] {
            let got = laid("x", &bytes, Some(raw_type), 0..20);
            assert_matches!(got, Err(Error::Mismatch(_)), "{raw_type}");
        }
    }

    /// The checkpoint in `dir`, then each of `copies`, checked as a copy of it.
    fn opened(
        catalog: Arc<ExpertCatalog<Experts>>,
        dir: &Path,
        copies: &[PathBuf],
    ) -> Result<Disks<Experts>> {
        let model = Safetensors::open(dir)?;
        let copies: Vec<Source> = (copies.iter())
            .map(|copy| Source::open(copy)?.of(&model))
            .collect::<Result<_>>()?;
        let mut disks = Disks::new(catalog).whole_records(true).with(model)?;
        for copy in copies {
            disks = disks.with(copy)?;
        }
        Ok(disks)
    }

    /// A contiguous copy of the checkpoint in `source`, of `experts` if given, in `dir`.
    fn copied(
        catalog: &Arc<ExpertCatalog<Experts>>,
        source: &Path,
        dir: &TempDir,
        experts: Option<&[u16]>,
    ) -> PathBuf {
        let dest = dir.path().join("copy");
        let writing = Writing {
            experts: experts.map(|e| e.iter().map(|&e| key(e)).collect()),
            ..Writing::default()
        };
        contiguous::write(catalog, source, &Ways::default(), &dest, &writing).unwrap();
        dest
    }

    /// Expert `expert`'s record, read part by part in pieces of 3 bytes, the copies looking as busy as `busy` says.
    fn read_busy(disks: &Disks<Experts>, busy: &[usize], expert: u16) -> Vec<u8> {
        for (copy, &busy) in disks.sources.iter().zip(busy) {
            copy.busy.store(busy, Ordering::Relaxed);
        }
        let mut slot = vec![0; disks.catalog.layout(key(expert)).unwrap().size()];
        for (part, range) in disks.parts(key(expert)).unwrap().into_iter().enumerate() {
            for (n, piece) in slot[range].chunks_mut(3).enumerate() {
                disks.read_into(key(expert), part, n * 3, piece).unwrap();
            }
        }
        slot
    }

    /// The same, only from copy `only`: the others look busy.
    fn read_from(disks: &Disks<Experts>, only: usize, expert: u16) -> Vec<u8> {
        let busy: Vec<usize> = (0..disks.sources.len())
            .map(|n| usize::from(n != only))
            .collect();
        read_busy(disks, &busy, expert)
    }

    #[test]
    fn one_experts_pieces_read_through_copies_laid_out_unlike_each_other_fill_slots_alike() {
        let (source, mirror) = (
            TempDir::checkpoint("ssd-source"),
            TempDir::checkpoint("ssd-mirror"),
        );
        let catalog = catalog();
        let beside = TempDir::new("ssd-contiguous");
        let copy = copied(&catalog, source.path(), &beside, None);
        let copies = [mirror.path().to_path_buf(), copy];
        let disks = opened(Arc::clone(&catalog), source.path(), &copies).unwrap();
        for only in 0..3 {
            for expert in 0..2u8 {
                let before = disks.bytes()[only];
                assert_eq!(
                    read_from(&disks, only, expert.into()),
                    record(&catalog, expert),
                    "{only}"
                );
                assert!(disks.bytes()[only] > before, "copy {only} read nothing");
            }
        }
    }

    #[test]
    fn copies_of_disjoint_experts_each_serve_their_own() {
        let source = TempDir::checkpoint("ssd-disjoint");
        let catalog = catalog();
        let (one, other) = (
            TempDir::new("ssd-disjoint-0"),
            TempDir::new("ssd-disjoint-1"),
        );
        let copies = [
            copied(&catalog, source.path(), &one, Some(&[0])),
            copied(&catalog, source.path(), &other, Some(&[1])),
        ];
        let disks = opened(Arc::clone(&catalog), source.path(), &copies).unwrap();
        // With the checkpoint busy, each expert comes from the one copy that holds it, though the other is the least busy.
        assert_eq!(read_busy(&disks, &[2, 1, 0], 0), record(&catalog, 0));
        assert_eq!(disks.bytes()[2], 0);
        assert_eq!(read_busy(&disks, &[2, 0, 1], 1), record(&catalog, 1));
        let bytes = disks.bytes();
        assert_eq!(bytes[0], 0);
        assert!(bytes[1] > 0 && bytes[2] > 0);
        // Each copy alone, given its manifest, holds only its experts.
        let checked = contiguous::check(&copies[0], &catalog).unwrap();
        assert_eq!(
            checked.records.keys().copied().collect::<Vec<_>>(),
            [key(0)]
        );
    }

    #[test]
    fn a_copy_unlike_its_manifest_or_of_another_checkpoint_is_refused_at_open() {
        let source = TempDir::checkpoint("ssd-refused");
        let catalog = catalog();
        let beside = TempDir::new("ssd-refused-copy");
        let copy = copied(&catalog, source.path(), &beside, None);
        // Of another checkpoint: experts 0 and 1, with expert 2's first tensor too.
        let other = TempDir::checkpoint("ssd-refused-other");
        other.put("b.safetensors", &[(1, 1, None), (2, 0, None)]);
        let got = opened(
            Arc::clone(&catalog),
            other.path(),
            std::slice::from_ref(&copy),
        );
        assert_matches!(
            cause::<VerificationError>(&got.unwrap_err()),
            VerificationError::OriginFile { .. }
        );
        // A manifest whose shard length isn't the shard's.
        let path = copy.join(contiguous::MANIFEST);
        let mut manifest = contiguous::manifest(&copy).unwrap();
        manifest.shards[0].len += 1;
        fs::write(&path, serde_json::to_vec(&manifest).unwrap()).unwrap();
        let got = opened(Arc::clone(&catalog), source.path(), &[copy]);
        assert_matches!(
            cause::<VerificationError>(&got.unwrap_err()),
            VerificationError::Shard { .. }
        );
    }

    #[test]
    fn a_payload_changed_in_place_passes_open_and_fails_verify() {
        let source = TempDir::checkpoint("ssd-payload");
        let catalog = catalog();
        let beside = TempDir::new("ssd-payload-copy");
        let copy = copied(&catalog, source.path(), &beside, None);
        let held = contiguous::check(&copy, &catalog).unwrap().records[&key(0)];
        let shard = copy.join(&contiguous::manifest(&copy).unwrap().shards[held.file].name);
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&shard)
            .unwrap();
        file.write_all_at(&[0xAB], held.start).unwrap();
        opened(
            Arc::clone(&catalog),
            source.path(),
            std::slice::from_ref(&copy),
        )
        .unwrap();
        assert_matches!(
            contiguous::verify(&copy, &catalog, source.path(), &Ways::default()),
            Err(ref error) if matches!(cause::<VerificationError>(error), VerificationError::Changed {..})
        );
        // The same of the source's: put the copy's byte back, change the checkpoint's last.
        file.write_all_at(&record(&catalog, 0)[..1], held.start)
            .unwrap();
        contiguous::verify(&copy, &catalog, source.path(), &Ways::default()).unwrap();
        let last = source.path().join("b.safetensors");
        let source_file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&last)
            .unwrap();
        let end = fs::metadata(&last).unwrap().len() - 1;
        let mut byte = [0];
        source_file.read_exact_at(&mut byte, end).unwrap();
        source_file.write_all_at(&[byte[0] ^ 0xFF], end).unwrap();
        opened(
            Arc::clone(&catalog),
            source.path(),
            std::slice::from_ref(&copy),
        )
        .unwrap();
        assert_matches!(
            contiguous::verify(&copy, &catalog, source.path(), &Ways::default()),
            Err(ref error) if matches!(cause::<VerificationError>(error), VerificationError::Changed {..})
        );
    }

    const GUARD: u8 = 0x55;
    const POISON: u8 = 0xC3;

    /// Expert `expert`'s record, read run by run in pieces of `piece` bytes, piece `n` from copy `from(n)` (the others look busy),
    /// each into a buffer with guard bytes around it. Bytes of the slot no piece reads hold 0xAA.
    fn read_runs(
        disks: &Disks<Experts>,
        expert: u16,
        piece: usize,
        from: impl Fn(usize) -> usize,
    ) -> Vec<u8> {
        let mut slot = vec![0xAA; disks.catalog.layout(key(expert)).unwrap().size()];
        let mut n = 0;
        for (run, range) in disks.runs(key(expert)).unwrap().into_iter().enumerate() {
            for at in (0..range.len()).step_by(piece) {
                for (copy, busy) in disks.sources.iter().zip(0..) {
                    copy.busy
                        .store(usize::from(busy != from(n)), Ordering::Relaxed);
                }
                let len = piece.min(range.len() - at);
                let mut guarded = vec![GUARD; len + 8];
                let read = disks.read_run_into(key(expert), run, at, &mut guarded[4..4 + len]);
                read.unwrap();
                assert_eq!([&guarded[..4], &guarded[4 + len..]], [[GUARD; 4]; 2]);
                slot[range.start + at..][..len].copy_from_slice(&guarded[4..4 + len]);
                n += 1;
            }
        }
        slot
    }

    /// Whether `slot` holds expert `expert`'s tensors where its record does.
    fn holds_tensors(
        disks: &Disks<Experts>,
        catalog: &ExpertCatalog<Experts>,
        slot: &[u8],
        expert: u8,
    ) -> bool {
        let record = record(catalog, expert);
        let parts = disks.parts(key(expert.into())).unwrap();
        parts
            .into_iter()
            .all(|range| slot[range.clone()] == record[range])
    }

    /// Calls made to each copy.
    fn calls(disks: &Disks<Experts>) -> Vec<u64> {
        let reads = disks.reads_by_source().into_iter();
        reads.map(|r| r.straight + r.buffer + r.buffered).collect()
    }

    #[test]
    fn whole_records_are_one_run_read_alike_from_a_contiguous_copy_and_a_scattered_checkpoint() {
        let source = TempDir::checkpoint("ssd-whole");
        let catalog = catalog();
        let beside = TempDir::new("ssd-whole-copy");
        let copy = copied(&catalog, source.path(), &beside, None);
        let disks = opened(Arc::clone(&catalog), source.path(), &[copy]).unwrap();
        for expert in 0..2u8 {
            let parts = disks.parts(key(expert.into())).unwrap();
            assert_eq!(parts.len(), 2);
            let whole = parts[0].start..parts[1].end;
            assert_eq!(disks.runs(key(expert.into())).unwrap(), [whole]);
            // From the copy, from the checkpoint, and from each in turn.
            for from in [|_| 1, |_| 0, |n| n % 2] {
                let slot = read_runs(&disks, expert.into(), 3, from);
                assert!(holds_tensors(&disks, &catalog, &slot, expert), "{expert}");
            }
        }
        // Expert 0's run is 20 bytes: two tensors of 6 and 4 bytes, 10 bytes apart. The copy reads each piece whole, one call each,
        // gaps included and zeros there; the checkpoint reads what a piece overlaps of each tensor, nothing for the gap.
        for (piece, from, calls_made) in [
            (3, 1, [0, 7]),
            (3, 0, [4, 0]),
            (20, 1, [0, 1]),
            (20, 0, [2, 0]),
        ] {
            let before = calls(&disks);
            let slot = read_runs(&disks, 0, piece, |_| from);
            let after = calls(&disks);
            assert_eq!(
                [after[0] - before[0], after[1] - before[1]],
                calls_made,
                "{piece} {from}"
            );
            if from == 1 {
                assert_eq!(slot[6..16], [0; 10], "{piece}");
            }
        }
        let asked = |disks: &Disks<Experts>| disks.reads_by_source()[1].asked;
        let before = asked(&disks);
        read_runs(&disks, 0, 3, |_| 1);
        assert_eq!(asked(&disks) - before, 20);
    }

    #[test]
    fn an_expert_only_a_scattered_checkpoint_holds_keeps_its_parts_as_runs() {
        let source = TempDir::checkpoint("ssd-runs");
        let catalog = catalog();
        let beside = TempDir::new("ssd-runs-copy");
        let copy = copied(&catalog, source.path(), &beside, Some(&[0]));
        let disks = opened(Arc::clone(&catalog), source.path(), &[copy]).unwrap();
        assert_eq!(disks.runs(key(0)).unwrap().len(), 1);
        assert_eq!(disks.runs(key(1)).unwrap(), disks.parts(key(1)).unwrap());
        let slot = read_runs(&disks, 1, 3, |_| 0);
        assert!(holds_tensors(&disks, &catalog, &slot, 1));
        // Off, every expert keeps its parts.
        let disks = disks.whole_records(false);
        assert_eq!(disks.runs(key(0)).unwrap(), disks.parts(key(0)).unwrap());
    }

    /// Breaks expert `expert` in source `n` after it was added: its first tensor's bytes become `POISON`, and the file holding its last
    /// tensor ends two bytes into it, so a read of the whole record writes poison and then fails.
    fn poison_and_cut(disks: &Disks<Experts>, n: usize, expert: u16) {
        let source = &disks.sources[n];
        let names = Places::open(&source.dir).unwrap().0.files().to_vec();
        let open = |file: usize| {
            let path = source.dir.join(&names[file]);
            OpenOptions::new().write(true).open(path).unwrap()
        };
        let parts = &source.parts[&key(expert)];
        let (first, last) = (&parts[0], &parts[parts.len() - 1]);

        let poison = vec![POISON; usize::try_from(first.range.end - first.range.start).unwrap()];
        open(first.file)
            .write_all_at(&poison, first.range.start)
            .unwrap();
        open(last.file).set_len(last.range.start + 2).unwrap();
    }

    /// Pieces whose read failed at each source.
    fn failed(disks: &Disks<Experts>) -> Vec<u64> {
        let reads = disks.reads_by_source().into_iter();
        reads.map(|r| r.failed).collect()
    }

    #[test]
    fn a_piece_that_fails_at_one_source_is_read_again_whole_from_the_other() {
        // A scattered checkpoint failing, read again from a contiguous copy, and the other way round.
        for broken in [0, 1] {
            let source = TempDir::checkpoint(&format!("ssd-retry-{broken}"));
            let catalog = catalog();
            let beside = TempDir::new(&format!("ssd-retry-copy-{broken}"));
            let copy = copied(&catalog, source.path(), &beside, None);
            let disks = opened(Arc::clone(&catalog), source.path(), &[copy]).unwrap();
            poison_and_cut(&disks, broken, 1);
            disks.sources[1 - broken].busy.store(1, Ordering::Relaxed);

            // Its first tensor reads, as poison: a corrupt read is no failure.
            let mut first = vec![0; tensor(1, 0).2.len()];
            disks.read_into(key(1), 0, 0, &mut first).unwrap();
            assert_eq!(first, vec![POISON; first.len()], "{broken}");

            // Expert 1's whole run, first from the broken source: its poison is written over, and nothing outside the piece.
            let whole = disks.runs(key(1)).unwrap()[0].clone();
            let mut guarded = vec![GUARD; whole.len() + 8];
            let read = disks.read_run_into(key(1), 0, 0, &mut guarded[4..4 + whole.len()]);
            read.unwrap();
            assert_eq!(
                [&guarded[..4], &guarded[4 + whole.len()..]],
                [[GUARD; 4]; 2],
                "{broken}"
            );
            let mut slot = vec![GUARD; disks.catalog.layout(key(1)).unwrap().size()];
            slot[whole].copy_from_slice(&guarded[4..guarded.len() - 4]);
            assert!(holds_tensors(&disks, &catalog, &slot, 1), "{broken}");
            assert_eq!(failed(&disks)[broken], 1);

            // Its last tensor, read as a part.
            let mut last = vec![GUARD; tensor(1, 1).2.len()];
            disks.read_into(key(1), 1, 0, &mut last).unwrap();
            assert_eq!(last, tensor(1, 1).2, "{broken}");
            assert_eq!(failed(&disks)[broken], 2);
            assert_eq!(failed(&disks)[1 - broken], 0);
        }
    }

    #[test]
    fn a_piece_that_fails_at_two_sources_is_read_from_the_third_the_least_busy_tried_first() {
        let (source, mirror) = (
            TempDir::checkpoint("ssd-third"),
            TempDir::checkpoint("ssd-third-mirror"),
        );
        let catalog = catalog();
        let beside = TempDir::new("ssd-third-copy");
        let copy = copied(&catalog, source.path(), &beside, None);
        let copies = [mirror.path().to_path_buf(), copy];
        let disks = opened(Arc::clone(&catalog), source.path(), &copies).unwrap();
        poison_and_cut(&disks, 0, 1);
        poison_and_cut(&disks, 1, 1);
        let whole = disks.runs(key(1)).unwrap()[0].clone();

        // The checkpoint fails first; the copy, less busy than the mirror, serves next. Then the mirror is less busy: it is tried, and
        // fails, before the copy.
        for (busy, failed_so_far) in [([0, 2, 1], [1, 0, 0]), ([0, 1, 2], [2, 1, 0])] {
            for (added, busy) in disks.sources.iter().zip(busy) {
                added.busy.store(busy, Ordering::Relaxed);
            }
            let before = disks.bytes()[2];

            let mut slot = vec![GUARD; disks.catalog.layout(key(1)).unwrap().size()];
            disks
                .read_run_into(key(1), 0, 0, &mut slot[whole.clone()])
                .unwrap();

            assert!(holds_tensors(&disks, &catalog, &slot, 1), "{busy:?}");
            assert_eq!(failed(&disks), failed_so_far, "{busy:?}");
            assert_eq!(disks.bytes()[2] - before, whole.len() as u64);
            let counts: Vec<usize> = (disks.sources.iter())
                .map(|added| added.busy.load(Ordering::Relaxed))
                .collect();
            assert_eq!(counts, busy);
        }
    }

    #[test]
    fn a_piece_that_fails_at_every_source_names_each_and_a_requests_own_error_is_not_retried() {
        let source = TempDir::checkpoint("ssd-every");
        let catalog = catalog();
        let beside = TempDir::new("ssd-every-copy");
        let copy = copied(&catalog, source.path(), &beside, None);
        let disks = opened(Arc::clone(&catalog), source.path(), &[copy]).unwrap();
        let alone = opened(Arc::clone(&catalog), source.path(), &[]).unwrap();
        poison_and_cut(&disks, 0, 1);
        poison_and_cut(&disks, 1, 1);

        // Each source's folder and cause.
        let whole = disks.runs(key(1)).unwrap()[0].clone();
        let mut slot = vec![0; whole.len()];
        let read = disks.read_run_into(key(1), 0, 0, &mut slot);
        let error = read.unwrap_err();
        let failure = cause::<ReadFailure>(&error);
        assert_eq!(failure.key, key(1));
        assert_eq!(failure.others.len(), 1);
        let attempts = [&failure.first, &failure.others[0]];
        for (attempt, added) in attempts.into_iter().zip(&disks.sources) {
            assert!(attempt.path.starts_with(&added.dir));
            assert_eq!(attempt.source.kind(), io::ErrorKind::UnexpectedEof);
        }
        assert_eq!(failed(&disks), [1, 1]);

        // With one source holding it, that source's own error.
        let mut last = vec![0; tensor(1, 1).2.len()];
        let read = alone.read_into(key(1), 1, 0, &mut last);
        let error = read.unwrap_err();
        let failure = cause::<ReadFailure>(&error);
        assert!(failure.others.is_empty());
        assert_eq!(failure.first.bytes, last.len());
        assert_eq!(
            failure.first.offset,
            alone.sources[0].parts[&key(1)][1].range.start
        );
        assert_eq!(
            cause::<io::Error>(&error).kind(),
            io::ErrorKind::UnexpectedEof
        );

        // A range outside its part is the request's own error: no source is counted failed.
        let mut piece = [0; 2];
        assert_matches!(
            disks.read_into(key(0), 0, 5, &mut piece),
            Err(Error::Mismatch(_))
        );
        assert_eq!(failed(&disks), [1, 1]);
    }

    #[test]
    fn a_checkpoint_whose_expert_lies_in_one_run_is_read_as_one_and_copied_with_zero_padding() {
        let source = TempDir::new("ssd-one-run");
        let (a, b) = (tensor(2, 0), tensor(2, 1));
        // Between them, bytes that fill the slot's gap: names sort so that the file holds them in this order.
        let gap = vec![0xEE; 16 - a.2.len()];
        let tensors = [
            (a.0.as_str(), TensorView::new(a.1.clone(), &a.2).unwrap()),
            (
                "e2a.zz",
                TensorView::new(TensorDesc::new(DType::U8, [gap.len()]), &gap).unwrap(),
            ),
            (b.0.as_str(), TensorView::new(b.1.clone(), &b.2).unwrap()),
        ];
        fs::write(
            source.path().join("a.safetensors"),
            safetensors_write(tensors, &BTreeMap::new()).unwrap(),
        )
        .unwrap();
        let catalog = catalog();
        let disks = opened(Arc::clone(&catalog), source.path(), &[]).unwrap();
        assert_eq!(disks.runs(key(2)).unwrap(), [Range { start: 0, end: 20 }]);
        let slot = read_runs(&disks, 2, 20, |_| 0);
        assert!(holds_tensors(&disks, &catalog, &slot, 2));
        // One call, the gap read with it.
        assert_eq!(calls(&disks), [1]);
        assert_eq!(slot[6..16], [0xEE; 10]);
        // A copy of it verifies, its padding zeros.
        let beside = TempDir::new("ssd-one-run-copy");
        let copy = copied(&catalog, source.path(), &beside, Some(&[2]));
        contiguous::verify(&copy, &catalog, source.path(), &Ways::default()).unwrap();
        let held = contiguous::check(&copy, &catalog).unwrap().records[&key(2)];
        let shard = copy.join(&contiguous::manifest(&copy).unwrap().shards[held.file].name);
        let mut padding = [0xFF; 10];
        fs::File::open(shard)
            .unwrap()
            .read_exact_at(&mut padding, held.start + 6)
            .unwrap();
        assert_eq!(padding, [0; 10]);
    }

    #[test]
    fn only_what_is_added_is_held_and_read() {
        let source = TempDir::checkpoint("ssd-only");
        let catalog = catalog();
        let beside = TempDir::new("ssd-only-copy");
        let zero = copied(&catalog, source.path(), &beside, Some(&[0]));
        let model = Safetensors::open(source.path()).unwrap();
        let disks = Disks::new(Arc::clone(&catalog))
            .whole_records(true)
            .with(Source::open(&zero).unwrap().of(&model).unwrap())
            .unwrap();
        // Expert 1 is only in the checkpoint, which isn't added.
        assert_eq!([0, 1].map(|e| disks.has(key(e))), [true, false]);
        assert_matches!(disks.runs(key(1)), Err(Error::Request(_)));
        assert_eq!(read_busy(&disks, &[0], 0), record(&catalog, 0));
        // Disjoint copies hold both together; a plain mirror reads at its own places.
        let other = TempDir::new("ssd-only-other");
        let one = copied(&catalog, source.path(), &other, Some(&[1]));
        let mirror = TempDir::checkpoint("ssd-only-mirror");
        for sources in [vec![zero.clone(), one], vec![mirror.path().to_path_buf()]] {
            let mut disks = Disks::new(Arc::clone(&catalog)).whole_records(true);
            for dir in &sources {
                disks = disks
                    .with(Source::open(dir).unwrap().of(&model).unwrap())
                    .unwrap();
            }
            for expert in 0..2u8 {
                assert_eq!(
                    read_busy(&disks, &[0, 1], expert.into()),
                    record(&catalog, expert)
                );
            }
            assert!(disks.bytes().iter().all(|&bytes| bytes > 0) || sources.len() == 1);
        }
    }

    #[test]
    fn a_mirror_sharded_otherwise_is_held_unless_checked_as_a_copy() {
        let source = TempDir::checkpoint("ssd-resharded");
        let catalog = catalog();
        // Expert 1's tensors in one file, expert 0's in another.
        let resharded = TempDir::new("ssd-resharded-mirror");
        resharded.put("x.safetensors", &[(1, 0, None), (1, 1, None)]);
        resharded.put("y.safetensors", &[(0, 0, None), (0, 1, None)]);
        let disks = Disks::new(Arc::clone(&catalog))
            .whole_records(true)
            .with(Safetensors::open(resharded.path()).unwrap())
            .unwrap();
        for expert in 0..2u8 {
            assert_eq!(
                read_busy(&disks, &[0], expert.into()),
                record(&catalog, expert)
            );
        }
        // Its shards' names are none of the checkpoint's: nothing contradicts it.
        let model = Safetensors::open(source.path()).unwrap();
        Safetensors::open(resharded.path())
            .unwrap()
            .of(&model)
            .unwrap();
        // A file named as the checkpoint's but holding something else does.
        resharded.put("a.safetensors", &[(2, 0, None)]);
        let checked = Safetensors::open(resharded.path()).unwrap().of(&model);
        assert_matches!(
            cause::<VerificationError>(&checked.unwrap_err()),
            VerificationError::OriginFile { .. }
        );
    }

    #[test]
    fn a_folder_holding_some_shards_vouches_for_those_alone() {
        let source = TempDir::checkpoint("ssd-partial");
        let catalog = catalog();
        let beside = TempDir::new("ssd-partial-copy");
        let copy = copied(&catalog, source.path(), &beside, None);
        // A rank's folder holding only the checkpoint's first shard.
        let rank = TempDir::new("ssd-partial-rank");
        fs::copy(
            source.path().join("a.safetensors"),
            rank.path().join("a.safetensors"),
        )
        .unwrap();
        let rank_model = Safetensors::open(rank.path()).unwrap();
        Contiguous::open(&copy).unwrap().of(&rank_model).unwrap();
        // A difference in the shard it lacks isn't seen; one in the shard it holds is.
        let (name, desc, bytes) = tensor(1, 1);
        let extra = [9_u8; 4];
        let tensors = [
            (name.as_str(), TensorView::new(desc, &bytes).unwrap()),
            (
                "other.weight",
                TensorView::new(TensorDesc::new(DType::U8, [4]), &extra).unwrap(),
            ),
        ];
        let changed = safetensors_write(tensors, &BTreeMap::new()).unwrap();
        fs::write(source.path().join("b.safetensors"), changed).unwrap();
        let other = TempDir::new("ssd-partial-other");
        let changed = copied(&catalog, source.path(), &other, Some(&[0]));
        Contiguous::open(&changed).unwrap().of(&rank_model).unwrap();
        rank.put("a.safetensors", &[(0, 0, None), (0, 1, None)]);
        let rank_model = Safetensors::open(rank.path()).unwrap();
        assert_matches!(
            Contiguous::open(&copy).unwrap().of(&rank_model),
            Err(ref error) if matches!(cause::<VerificationError>(error), VerificationError::OriginFile {..})
        );
    }

    #[test]
    fn threads_choosing_at_once_spread_over_the_copies_as_the_counts_say() {
        let (source, mirror) = (
            TempDir::checkpoint("ssd-spread"),
            TempDir::checkpoint("ssd-spread-mirror"),
        );
        let catalog = catalog();
        let beside = TempDir::new("ssd-spread-copy");
        let copy = copied(&catalog, source.path(), &beside, None);
        let disks = opened(catalog, source.path(), &[mirror.path().to_path_buf(), copy]).unwrap();
        let (copies, each) = (disks.sources.len(), 4);
        let start = Barrier::new(copies * each);
        let counts = || -> Vec<usize> {
            (disks.sources.iter())
                .map(|source| source.busy.load(Ordering::Relaxed))
                .collect()
        };

        // Every thread chooses at once, and hands back its count, held until the counts are read.
        let held: Vec<_> = thread::scope(|scope| {
            let choosing: Vec<_> = (0..copies * each)
                .map(|_| {
                    scope.spawn(|| {
                        start.wait();
                        disks.least_busy(key(0), &[]).map(|(_, busy, _)| busy)
                    })
                })
                .collect();
            choosing
                .into_iter()
                .map(|thread| thread.join().unwrap().unwrap())
                .collect()
        });
        assert_eq!(counts(), vec![each; copies]);

        drop(held);
        assert_eq!(counts(), vec![0; copies]);
    }

    #[test]
    fn sources_added_in_reverse_swap_the_tie_and_count_their_own() {
        let source = TempDir::checkpoint("ssd-tie");
        let catalog = catalog();
        let beside = TempDir::new("ssd-tie-copy");
        let copy = copied(&catalog, source.path(), &beside, None);
        let model = Safetensors::open(source.path()).unwrap();
        for copy_first in [false, true] {
            let (plain, contiguous) = (
                Source::from(Safetensors::open(source.path()).unwrap()),
                Source::open(&copy).unwrap().of(&model).unwrap(),
            );
            let ordered = if copy_first {
                [contiguous, plain]
            } else {
                [plain, contiguous]
            };
            let mut disks = Disks::new(Arc::clone(&catalog)).whole_records(true);
            for added in ordered {
                disks = disks.with(added).unwrap();
            }
            // Both look idle: the first added serves, and only it counts.
            assert_eq!(read_busy(&disks, &[0, 0], 0), record(&catalog, 0));
            let bytes = disks.bytes();
            assert!(bytes[0] > 0 && bytes[1] == 0, "{copy_first} {bytes:?}");
            let reads = disks.reads_by_source();
            assert!(reads[0].asked > 0 && reads[1] == Reads::default());
        }
    }

    #[test]
    fn a_manifest_naming_a_source_shard_twice_or_a_dangling_manifest_is_refused() {
        let source = TempDir::checkpoint("ssd-twice");
        let catalog = catalog();
        let beside = TempDir::new("ssd-twice-copy");
        let copy = copied(&catalog, source.path(), &beside, None);
        let path = copy.join(contiguous::MANIFEST);
        let mut manifest = contiguous::manifest(&copy).unwrap();
        let mut twice = manifest.source[0].clone();
        twice.len += 1;
        manifest.source.push(twice);
        fs::write(&path, serde_json::to_vec(&manifest).unwrap()).unwrap();
        // Refused on opening, so with `of` or without.
        assert_matches!(
            Contiguous::open(&copy),
            Err(ref error) if matches!(cause::<ManifestError>(error), ManifestError::DuplicateSource {..})
        );
        // A manifest that is a link to nothing is there: the folder is taken for a contiguous copy, and refused as its manifest
        // can't be read.
        fs::remove_file(&path).unwrap();
        std::os::unix::fs::symlink(beside.path().join("gone"), &path).unwrap();
        assert!(Source::open(&copy).is_err());
    }

    #[test]
    fn a_source_holding_tensors_in_reverse_reads_each_where_it_lies() {
        let source = TempDir::checkpoint("ssd-reverse");
        let catalog = catalog();
        let beside = TempDir::new("ssd-reverse-copy");
        let copy = copied(&catalog, source.path(), &beside, Some(&[0]));
        // Expert 0's second tensor first in the file, then its first.
        let reversed = TempDir::new("ssd-reverse-folder");
        let (a, b) = (tensor(0, 0), tensor(0, 1));
        let laid = [Laid::new(b.0, &b.1, 0..4), Laid::new(a.0, &a.1, 4..10)];
        let mut file = header(laid, &BTreeMap::new(), 8).unwrap();
        file.extend_from_slice(&b.2);
        file.extend_from_slice(&a.2);
        fs::write(reversed.path().join("a.safetensors"), file).unwrap();
        let disks = Disks::new(Arc::clone(&catalog))
            .whole_records(true)
            .with(Safetensors::open(reversed.path()).unwrap())
            .unwrap()
            .with(Contiguous::open(&copy).unwrap())
            .unwrap();
        assert_eq!(disks.runs(key(0)).unwrap().len(), 1);
        for piece in [3, 20] {
            let slot = read_runs(&disks, 0, piece, |_| 0);
            assert!(holds_tensors(&disks, &catalog, &slot, 0), "{piece}");
        }
        // One read for each tensor a piece holds: never joined backwards.
        let before = calls(&disks)[0];
        read_runs(&disks, 0, 20, |_| 0);
        assert_eq!(calls(&disks)[0] - before, 2);
    }
}
