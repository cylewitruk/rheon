//! The sources [`Disks`] reads experts from, each opened as what it is: a folder of safetensors files, or a contiguous copy ([plan
//! 32](../../docs/plans/32-aligned-reads.md#sources-composed)).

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
use rheon_experts::Stacks;
use rheon_weights_safetensors::Places;

use crate::{
    Added, Disks, Located, Part,
    aligned::{self, Counts, Shard},
    contiguous::{self, Manifest, Sum},
    place, skip_cache,
};

/// A folder of safetensors files: a checkpoint, a plain mirror of one, or a rank's folder holding some experts. Its places come
/// from its own headers.
pub struct Safetensors {
    dir: PathBuf,
    places: Places,
    files: Vec<File>,
    stacks: Stacks,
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
        let (places, files) = Places::open(dir)?;
        let origin = contiguous::origin_of_files(places.files(), &files)?;
        Ok(Self {
            dir: dir.to_path_buf(),
            places,
            files,
            stacks: Stacks::default(),
            origin,
        })
    }

    /// The same, where tensors that `stacks` names are slices of stacked ones.
    #[must_use]
    pub fn stacked(mut self, stacks: &Stacks) -> Self {
        self.stacks = stacks.clone();
        self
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
    manifest: Manifest,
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
        let (places, files) = Places::open(dir)?;
        Ok(Self {
            dir: dir.to_path_buf(),
            places,
            files,
            manifest,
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

    /// The same, safetensors files read with `stacks`.
    #[must_use]
    pub fn stacked(self, stacks: &Stacks) -> Self {
        match self {
            Self::Safetensors(source) => Self::Safetensors(source.stacked(stacks)),
            contiguous @ Self::Contiguous(_) => contiguous,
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
            sources: Vec::new(),
        }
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
        let mut found = HashMap::new();
        for (layer, experts) in self.catalog.layers() {
            for expert in 0..experts.count() {
                let expert = u16::try_from(expert).map_err(|_| {
                    Error::InvalidConfig(format!("layer {layer} has too many experts"))
                })?;
                let key = ExpertKey { layer, expert };
                let names = self.catalog.tensors(key)?;
                let raw_types = self.catalog.raw_types(key)?;
                let layout = self.catalog.layout(key)?;
                let mut parts = Vec::with_capacity(names.len());
                for ((name, stored), raw_type) in names.iter().zip(layout.parts()).zip(raw_types) {
                    let Some(Located {
                        file,
                        desc,
                        range,
                        raw,
                    }) = place(&source.places, &source.stacks, name)
                    else {
                        continue;
                    };
                    if *desc != stored.desc
                        || range.end - range.start != stored.range.len() as u64
                        || raw != raw_type.as_deref()
                    {
                        return Err(Error::Shape(format!(
                            "{name} is {desc:?} of {raw:?}, not {:?} of {raw_type:?}",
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
                            "{key:?} has only some of its tensors in {}",
                            source.dir.display()
                        )));
                    }
                }
            }
        }
        added(&source.dir, source.places.files(), source.files, found)
    }

    /// The experts a contiguous copy holds, checked against its manifest and the catalog.
    fn contiguous(&self, source: Contiguous) -> Result<Added> {
        let checked =
            contiguous::check_with(&source.dir, &source.places, source.manifest, &self.catalog)?;
        let mut found = HashMap::with_capacity(checked.records.len());
        for (&key, held) in &checked.records {
            let parts = (self.catalog.layout(key)?.parts())
                .map(|part| Part {
                    file: held.file,
                    range: held.start + part.range.start as u64..held.start + part.range.end as u64,
                })
                .collect();
            found.insert(key, parts);
        }
        added(&source.dir, source.places.files(), source.files, found)
    }
}

/// A source added: `files`, named `names` in `dir`, read past the system's cache, as whole blocks where [`aligned::ON`], and the
/// places of the experts it holds.
fn added(
    dir: &Path,
    names: &[String],
    files: Vec<File>,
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
        files: shards,
        parts,
        in_one: HashSet::new(),
        busy: AtomicUsize::new(0),
        bytes: AtomicU64::new(0),
        counts: Counts::default(),
    })
}
