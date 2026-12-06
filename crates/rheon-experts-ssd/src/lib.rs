//! Reading experts' records straight from a checkpoint's files, past the system's cache, from one copy of them or several.
//!
//! [`Disks`] finds each expert's tensors once, from the shards' headers, and checks them against its catalog. Each read goes to
//! the copy with the fewest reads under way, so copies on other disks add their speed to the first's. On Unix.

#![cfg(unix)]

use std::{
    borrow::Cow,
    collections::HashMap,
    fmt,
    fs::File,
    ops::Range,
    os::unix::fs::FileExt as _,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicU64, AtomicUsize, Ordering},
    },
};
#[cfg(target_os = "macos")]
use std::{io, os::fd::AsRawFd as _};

use rheon_core::{Error, ExpertCatalog, ExpertKey, Experts, Result, TensorDesc};
use rheon_experts::{Reader, Stacks};
use rheon_weights_safetensors::Places;

mod tables;

pub use tables::{Gather, Reading, TableRows};

/// Reads the experts of a catalog from a checkpoint's files, and from copies of them.
pub struct Disks<X: Experts> {
    catalog: Arc<ExpertCatalog<X>>,
    /// Each expert's parts, of those whose tensors are all there.
    places: HashMap<ExpertKey, Box<[Part]>>,
    copies: Box<[Copy]>,
}

/// Where a part of a record is: its file, and its bytes there.
struct Part {
    file: usize,
    range: Range<u64>,
}

/// One copy of the checkpoint's files.
struct Copy {
    files: Box<[File]>,
    /// Reads under way.
    busy: AtomicUsize,
    /// Bytes read.
    bytes: AtomicU64,
}

impl<X: Experts> fmt::Debug for Disks<X> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Disks")
            .field("experts", &self.places.len())
            .field("copies", &self.copies.len())
            .finish_non_exhaustive()
    }
}

impl<X: Experts> Disks<X> {
    /// Reads the experts of `catalog` that the checkpoint in `dir` holds, and the same files in each of `copies`, whose headers
    /// must be the same. Fails if a tensor there isn't as the catalog says, or an expert has only some of its tensors.
    pub fn open(catalog: Arc<ExpertCatalog<X>>, dir: &Path, copies: &[PathBuf]) -> Result<Self> {
        Self::open_stacked(catalog, dir, copies, &Stacks::default())
    }

    /// The same, where tensors that `stacks` names are slices of stacked ones.
    pub fn open_stacked(
        catalog: Arc<ExpertCatalog<X>>,
        dir: &Path,
        copies: &[PathBuf],
        stacks: &Stacks,
    ) -> Result<Self> {
        let (places, own) = Places::open(dir)?;
        let mut opened = vec![own];
        for copy in copies {
            let (other, files) = Places::open(copy)?;
            if other != places {
                return Err(Error::InvalidConfig(format!(
                    "{} isn't a copy of {}",
                    copy.display(),
                    dir.display()
                )));
            }
            opened.push(files);
        }
        let mut found = HashMap::new();
        for (layer, experts) in catalog.layers() {
            for expert in 0..experts.count() {
                let expert = u16::try_from(expert).map_err(|_| {
                    Error::InvalidConfig(format!("layer {layer} has too many experts"))
                })?;
                let key = ExpertKey { layer, expert };
                let names = catalog.tensors(key)?;
                let layout = catalog.layout(key)?;
                let mut parts = Vec::with_capacity(names.len());
                for (name, stored) in names.iter().zip(layout.parts()) {
                    let Some((file, desc, range)) = place(&places, stacks, name) else {
                        continue;
                    };
                    if *desc != stored.desc || range.end - range.start != stored.range.len() as u64
                    {
                        return Err(Error::Shape(format!(
                            "{name} is {desc:?}, not {:?}",
                            stored.desc
                        )));
                    }
                    parts.push(Part { file, range });
                }
                match parts.len() {
                    n if n == names.len() => {
                        found.insert(key, parts.into_boxed_slice());
                    }
                    0 => {}
                    _ => {
                        return Err(Error::InvalidConfig(format!(
                            "{key:?} has only some of its tensors"
                        )));
                    }
                }
            }
        }
        // The files whose headers were read: another put in a place meanwhile isn't read.
        let copy = |files: Vec<File>| -> Result<Copy> {
            files.iter().try_for_each(skip_cache)?;
            Ok(Copy {
                files: files.into_boxed_slice(),
                busy: AtomicUsize::new(0),
                bytes: AtomicU64::new(0),
            })
        };
        Ok(Self {
            catalog,
            places: found,
            copies: opened.into_iter().map(copy).collect::<Result<_>>()?,
        })
    }

    /// Whether all of `key`'s tensors are there.
    pub fn has(&self, key: ExpertKey) -> bool {
        self.places.contains_key(&key)
    }

    /// Bytes read from each copy, the checkpoint's own first.
    pub fn bytes(&self) -> Vec<u64> {
        let bytes = self
            .copies
            .iter()
            .map(|copy| copy.bytes.load(Ordering::Relaxed));
        bytes.collect()
    }

    fn part(&self, key: ExpertKey, part: usize) -> Result<&Part> {
        let parts = self.places.get(&key);
        parts
            .and_then(|parts| parts.get(part))
            .ok_or_else(|| Error::InvalidConfig(format!("no part {part} of {key:?}")))
    }
}

impl<X: Experts> Reader for Disks<X> {
    fn size(&self) -> usize {
        self.catalog.size()
    }

    fn parts(&self, key: ExpertKey) -> Result<Vec<Range<usize>>> {
        if !self.has(key) {
            return Err(Error::InvalidConfig(format!("no {key:?} here")));
        }
        let layout = self.catalog.layout(key)?;
        Ok(layout.parts().map(|p| p.range.clone()).collect())
    }

    fn read(&self, key: ExpertKey, part: usize) -> Result<Cow<'_, [u8]>> {
        let range = &self.part(key, part)?.range;
        let len = usize::try_from(range.end - range.start)
            .map_err(|_| Error::Shape(format!("part {part} of {key:?} is too large")))?;
        let mut bytes = vec![0; len];
        self.read_into(key, part, 0, &mut bytes)?;
        Ok(Cow::Owned(bytes))
    }

    fn read_into(&self, key: ExpertKey, part: usize, at: usize, to: &mut [u8]) -> Result<()> {
        let Part { file, range } = self.part(key, part)?;
        let start = (range.start.checked_add(at as u64)).filter(|start| {
            start
                .checked_add(to.len() as u64)
                .is_some_and(|end| end <= range.end)
        });
        let Some(start) = start else {
            return Err(Error::Shape(format!(
                "{} bytes at {at} of part {part} of {key:?}",
                to.len()
            )));
        };
        let copy = match &*self.copies {
            [only] => {
                only.files[*file].read_exact_at(to, start)?;
                only
            }
            copies => {
                // The first of those with the fewest reads under way, as far as the counts say: two threads may pick the same at
                // once.
                let copy = (copies.iter())
                    .min_by_key(|copy| copy.busy.load(Ordering::Relaxed))
                    .ok_or_else(|| Error::InvalidConfig("no copies".into()))?;
                copy.busy.fetch_add(1, Ordering::Relaxed);
                let read = copy.files[*file].read_exact_at(to, start);
                copy.busy.fetch_sub(1, Ordering::Relaxed);
                read?;
                copy
            }
        };
        copy.bytes.fetch_add(to.len() as u64, Ordering::Relaxed);
        Ok(())
    }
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

/// Where tensor `name` is: its file, type and shape, and bytes there. It is a tensor of its own, or a slice of a stacked one.
fn place<'a>(
    places: &'a Places,
    stacks: &Stacks,
    name: &str,
) -> Option<(usize, Cow<'a, TensorDesc>, Range<u64>)> {
    if let Some(own) = places.get(name) {
        return Some((own.file, Cow::Borrowed(own.desc), own.range));
    }
    let slice = stacks.resolve(name, |stacked| places.get(stacked).map(|p| p.desc.clone()))?;
    let stacked = places.get(&slice.tensor)?;
    let start = stacked.range.start + u64::try_from(slice.range.start).ok()?;
    let end = stacked.range.start + u64::try_from(slice.range.end).ok()?;
    (end <= stacked.range.end).then_some((stacked.file, Cow::Owned(slice.desc), start..end))
}
