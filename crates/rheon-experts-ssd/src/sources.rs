//! The sources [`Disks`] reads experts from, each opened as what it is: a folder of safetensors files, or a contiguous copy.

use std::{
    collections::{HashMap, HashSet},
    fmt,
    fs::{self, File},
    io,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicU64, AtomicUsize},
    },
};

use rheon_core::{Error, ExpertCatalog, ExpertKey, Experts, Result};
use rheon_experts::{AccessError, Stacks, Ways};
use rheon_weights_safetensors::Places;

use crate::{
    Added, Disks, Part, SourceError,
    aligned::{self, Counts, Shard},
    contiguous::{self, Manifest, Sum},
    found, found_in_copy, housed, place, skip_cache,
};

/// A folder of safetensors files: a checkpoint, a plain mirror of one, or a rank's folder holding some experts. Its places come
/// from its own headers.
pub struct Safetensors {
    dir: PathBuf,
    places: Places,
    files: Vec<File>,
    /// Its own shards, from the files it opened.
    origin: Vec<Sum>,
}

impl fmt::Debug for Safetensors {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Safetensors")
            .field("dir", &self.dir)
            .finish_non_exhaustive()
    }
}

impl Safetensors {
    /// The safetensors files in `dir`, their headers read.
    pub fn open(dir: &Path) -> Result<Self> {
        let (places, files) = Places::open(dir).map_err(Error::backend)?;
        let origin = contiguous::origin_of_files(places.files(), &files)?;
        Ok(Self {
            dir: dir.to_path_buf(),
            places,
            files,
            origin,
        })
    }

    /// The same, if its origin agrees with `reference`'s ([`contiguous::agree`]).
    pub fn of(self, reference: &impl Origin) -> Result<Self> {
        contiguous::agree(&self.origin()?, &reference.origin()?, &self.dir)?;
        Ok(self)
    }

    /// Where it is.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Its own shards as an origin, from the files it opened, with their whole-file checksums if `checksums`.
    pub fn sums(&self, checksums: bool) -> Result<Vec<Sum>> {
        let mut sums = self.origin.clone();
        if checksums {
            for (sum, file) in sums.iter_mut().zip(&self.files) {
                sum.sha256 = Some(contiguous::checksum_of(file, &self.dir.join(&sum.name))?);
            }
        }
        Ok(sums)
    }
}

/// A source whose origin, the checkpoint its weights came from, can be told.
pub trait Origin {
    /// Its origin's shards: names, lengths, header hashes, and whole-file checksums where known.
    fn origin(&self) -> Result<Vec<Sum>>;
}

impl Origin for Safetensors {
    /// Its own shards.
    fn origin(&self) -> Result<Vec<Sum>> {
        Ok(self.origin.clone())
    }
}

/// A contiguous copy of a checkpoint's experts ([`contiguous`]), checked against its manifest and the catalog when added.
pub struct Contiguous {
    dir: PathBuf,
    places: Places,
    files: Vec<File>,
    manifest: Box<Manifest>,
}

impl fmt::Debug for Contiguous {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Contiguous")
            .field("dir", &self.dir)
            .finish_non_exhaustive()
    }
}

impl Contiguous {
    /// The contiguous copy in `dir`, its manifest and headers read.
    pub fn open(dir: &Path) -> Result<Self> {
        let manifest = contiguous::manifest(dir)?;
        let (places, files) = Places::open(dir).map_err(Error::backend)?;
        Ok(Self {
            dir: dir.to_path_buf(),
            places,
            files,
            manifest: Box::new(manifest),
        })
    }

    /// The same, if its origin agrees with `reference`'s ([`contiguous::agree`]).
    pub fn of(self, reference: &impl Origin) -> Result<Self> {
        contiguous::agree(self.origin(), &reference.origin()?, &self.dir)?;
        Ok(self)
    }

    /// Where it is.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// The origin its manifest records.
    pub fn origin(&self) -> &[Sum] {
        &self.manifest.source
    }

    /// Its manifest.
    pub fn manifest(&self) -> &Manifest {
        &self.manifest
    }

    /// Its tensors' places.
    pub fn places(&self) -> &Places {
        &self.places
    }
}

impl Origin for Contiguous {
    fn origin(&self) -> Result<Vec<Sum>> {
        Ok(self.manifest.source.clone())
    }
}

impl Origin for Source {
    fn origin(&self) -> Result<Vec<Sum>> {
        match self {
            Self::Safetensors(source) => source.origin(),
            Self::Contiguous(source) => Origin::origin(source),
        }
    }
}

/// A source of either kind.
#[derive(Debug)]
pub enum Source {
    /// A folder of safetensors files.
    Safetensors(Safetensors),
    /// A contiguous copy.
    Contiguous(Contiguous),
}

impl Source {
    /// The folder `dir`: a contiguous copy if it holds a manifest, safetensors files if it holds none. A manifest that can't be
    /// looked at is an error.
    pub fn open(dir: &Path) -> Result<Self> {
        match fs::symlink_metadata(dir.join(contiguous::MANIFEST)) {
            Ok(_) => Ok(Self::Contiguous(Contiguous::open(dir)?)),
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                Ok(Self::Safetensors(Safetensors::open(dir)?))
            }
            Err(error) => Err(error.into()),
        }
    }

    /// The same, if its origin agrees with `reference`'s ([`contiguous::agree`]).
    pub fn of(self, reference: &impl Origin) -> Result<Self> {
        Ok(match self {
            Self::Safetensors(source) => Self::Safetensors(source.of(reference)?),
            Self::Contiguous(source) => Self::Contiguous(source.of(reference)?),
        })
    }
}

impl From<Safetensors> for Source {
    fn from(source: Safetensors) -> Self {
        Self::Safetensors(source)
    }
}

impl From<Contiguous> for Source {
    fn from(source: Contiguous) -> Self {
        Self::Contiguous(source)
    }
}

impl<X: Experts> Disks<X> {
    /// Reads the experts of `catalog` from no source yet: [`with`](Self::with) adds them.
    pub fn new(catalog: Arc<ExpertCatalog<X>>) -> Self {
        Self {
            catalog,
            held: HashSet::new(),
            whole: HashSet::new(),
            whole_records: false,
            ways: Ways::default(),
            sources: Vec::new(),
        }
    }

    /// The same, where each source added from now on may keep experts in any of `ways`.
    #[must_use]
    pub fn kept(mut self, ways: &Ways) -> Self {
        self.ways = ways.clone();
        self
    }

    /// The same, reading the experts `source` holds too, after the sources added before it on a tie. Fails if a tensor there isn't
    /// as the catalog says, or an expert has only some of its tensors there, or a contiguous copy isn't as its manifest says.
    pub fn with(mut self, source: impl Into<Source>) -> Result<Self> {
        let added = match source.into() {
            Source::Safetensors(source) => self.safetensors(source)?,
            Source::Contiguous(source) => self.contiguous(source)?,
        };
        self.sources.push(added);
        self.settle();
        Ok(self)
    }

    /// The experts `source` holds, at its own places.
    fn safetensors(&self, source: Safetensors) -> Result<Added> {
        let mut parts_of = HashMap::new();
        let stacks = found(&self.catalog, &source.places, &self.ways);
        for key in self.catalog.keys() {
            let names = self.catalog.tensors(key)?;
            let raw_types = self.catalog.raw_types(key)?;
            let layout = self.catalog.layout(key)?;
            let (mut parts, mut lacks) = (Vec::with_capacity(names.len()), None);
            for ((name, stored), raw_type) in names.iter().zip(layout.parts()).zip(raw_types) {
                let Some(there) = place(&source.places, &stacks, name) else {
                    lacks = lacks.or(Some(name));
                    continue;
                };
                if !there.is(&stored.desc, raw_type.as_deref()) {
                    return Err(Error::mismatch(AccessError::Layout {
                        key,
                        name: name.clone(),
                        actual: there.desc.into_owned(),
                        raw: there.raw.map(str::to_owned),
                        expected: stored.desc.clone(),
                        raw_type: raw_type.clone(),
                    }));
                }
                parts.push(Part {
                    file: there.file,
                    range: there.range,
                });
            }
            match lacks {
                None => {
                    parts_of.insert(key, parts.into_boxed_slice());
                }
                Some(_) if parts.is_empty() => {}
                Some(name) => {
                    return Err(Error::request(SourceError::Incomplete {
                        key,
                        name: name.clone(),
                        path: source.dir.clone(),
                    }));
                }
            }
        }
        added(
            (&source.dir, source.places.files()),
            source.files,
            stacks,
            parts_of,
        )
    }

    /// The experts a contiguous copy holds, checked against its manifest and the catalog.
    fn contiguous(&self, source: Contiguous) -> Result<Added> {
        let copy = (&source.places, &*source.manifest);
        let stacks = found_in_copy(&self.catalog, copy, &self.ways);
        let there = housed(&self.catalog, &stacks);
        let checked =
            contiguous::check_with(&source.dir, &source.places, *source.manifest, &there)?;
        let mut parts_of = HashMap::with_capacity(checked.records.len());
        for (&key, held) in &checked.records {
            let parts = (self.catalog.layout(key)?.parts())
                .map(|part| Part {
                    file: held.file,
                    range: held.start + part.range.start as u64..held.start + part.range.end as u64,
                })
                .collect();
            parts_of.insert(key, parts);
        }
        added(
            (&source.dir, source.places.files()),
            source.files,
            stacks,
            parts_of,
        )
    }
}

/// A source added: `files`, named `names` in `dir`, read past the system's cache, as whole blocks where [`aligned::ON`], and the
/// places of the experts it holds, kept as `stacks` say.
fn added(
    (dir, names): (&Path, &[String]),
    files: Vec<File>,
    stacks: Stacks,
    parts: HashMap<ExpertKey, Box<[Part]>>,
) -> Result<Added> {
    // The files whose headers were read: another put in a place meanwhile isn't read.
    let shards = (files.into_iter().zip(names))
        .map(|(file, name)| {
            skip_cache(&file)?;
            let direct = (aligned::ON)
                .then(|| aligned::direct(&dir.join(name), &file))
                .flatten();
            let len = file.metadata()?.len();
            Ok(Shard::new(file, direct, len))
        })
        .collect::<Result<_>>()?;
    Ok(Added {
        dir: dir.to_path_buf(),
        files: shards,
        names: names.into(),
        stacks,
        parts,
        in_one: HashSet::new(),
        busy: AtomicUsize::new(0),
        bytes: AtomicU64::new(0),
        counts: Counts::default(),
    })
}
