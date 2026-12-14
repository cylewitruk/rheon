//! Safetensors checkpoints, read into memory or memory-mapped.
//!
//! A safetensors file is an 8-byte little-endian header length, a JSON header naming each tensor's dtype,
//! shape and byte range within the data that follows, then the data, which the tensors cover without gaps or
//! overlaps. [`Safetensors`] validates all of that once and hands out [`TensorView`]s borrowed from its storage;
//! [`Checkpoint`] spans a model directory's shards. [`write`] produces the same format, for fixtures and
//! repacked weights, and [`Streaming`] writes it in a given order, streaming the data.
//!
//! Reading copies the file and is safe. Mapping avoids the copy but is `unsafe`, because nothing stops another
//! process from changing a mapped file. [`Places`] reads the headers alone, for readers that read the files themselves.

use std::{
    cmp::Reverse,
    collections::{BTreeMap, HashMap, btree_map},
    ffi::{OsStr, OsString},
    fmt::{self, Write as _},
    fs::{self, File},
    io::{self, Read as _},
    iter,
    marker::PhantomData,
    ops::Range,
    path::{Component, Path, PathBuf},
    process,
    sync::atomic::{AtomicU64, Ordering},
};

/// The memory a mapped file or checkpoint reads from.
pub use memmap2::Mmap;
use rheon_core::{DType, Error, Listed, Result, TensorDesc, TensorFile, TensorSource, TensorView};
use serde::{
    Deserialize, Deserializer, Serialize,
    de::{Error as _, MapAccess, Visitor, value::MapAccessDeserializer},
};
use serde_json::{Map, Value};
use sha2::{Digest as _, Sha256};

/// Header key holding free-form string metadata rather than a tensor.
const METADATA_KEY: &str = "__metadata__";

mod staging;

pub use staging::{Published, Stage, Staging, nonce, parent_and_name, rename_new, write_synced};

/// Index file naming the shard that holds each tensor.
const INDEX_FILE: &str = "model.safetensors.index.json";

/// The largest header the format allows, in bytes.
const MAX_HEADER: usize = 100_000_000;

/// One parsed safetensors file over `S`, its bytes.
#[derive(Debug)]
pub struct Safetensors<S> {
    storage: S,
    tensors: BTreeMap<String, Entry>,
    raw: BTreeMap<String, RawEntry>,
    metadata: BTreeMap<String, String>,
}

#[derive(Debug, PartialEq)]
struct Entry {
    desc: TensorDesc,
    /// Byte range within the whole file.
    range: Range<usize>,
}

/// A tensor of a type that rheon has no [`DType`] for, kept as its bytes: such as the `I64` buffers of some checkpoints.
#[derive(Debug, PartialEq)]
struct RawEntry {
    dtype: String,
    shape: Vec<usize>,
    /// Byte range within the whole file.
    range: Range<usize>,
}

/// A tensor of a type that rheon has no [`DType`] for: its type as the file names it, its shape and its bytes, which are as many as
/// they say.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Raw<'a> {
    /// Its type, as the file names it.
    pub dtype: &'a str,
    /// Its shape.
    pub shape: &'a [usize],
    /// Its bytes.
    pub bytes: &'a [u8],
}

/// Where such a tensor is: its shard, of [`Places::files`], its type and shape, and its bytes within the shard's file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RawPlace<'a> {
    /// Its shard, of [`Places::files`].
    pub file: usize,
    /// Its type, as the file names it.
    pub dtype: &'a str,
    /// Its shape.
    pub shape: &'a [usize],
    /// Its bytes within the shard's file.
    pub range: Range<u64>,
}

impl Safetensors<Vec<u8>> {
    /// Reads and parses the file at `path`.
    pub fn read(path: &Path) -> Result<Self> {
        Self::parse(fs::read(path)?).map_err(|e| in_file(path, e))
    }
}

impl Safetensors<Mmap> {
    /// Maps and parses the file at `path`.
    ///
    /// # Safety
    ///
    /// Until the returned value is dropped, nothing may change or truncate the file, in this process or any
    /// other.
    pub unsafe fn map(path: &Path) -> Result<Self> {
        let file = File::open(path)?;
        // SAFETY: the caller promises that the file doesn't change while the mapping, owned by the result, is
        // alive.
        let map = unsafe { Mmap::map(&file)? };
        Self::parse(map).map_err(|e| in_file(path, e))
    }
}

impl<S: AsRef<[u8]>> Safetensors<S> {
    /// Parses and validates the safetensors bytes in `storage`.
    pub fn parse(storage: S) -> Result<Self> {
        let bytes = storage.as_ref();
        let (header, data_start, data_len) = parse_header(bytes, bytes.len())?;
        let (tensors, raw) = entries(header.tensors, data_start, data_len)?;
        Ok(Self {
            storage,
            tensors,
            raw,
            metadata: header.metadata,
        })
    }

    /// The tensor named `name`, if present and of a type that rheon has no [`DType`] for.
    pub fn raw(&self, name: &str) -> Option<Raw<'_>> {
        let entry = self.raw.get(name)?;
        let bytes = self.storage.as_ref().get(entry.range.clone())?;
        Some(Raw {
            dtype: &entry.dtype,
            shape: &entry.shape,
            bytes,
        })
    }

    /// The tensor named `name`, if present.
    pub fn get(&self, name: &str) -> Option<TensorView<'_>> {
        let entry = self.tensors.get(name)?;
        let bytes = self.storage.as_ref().get(entry.range.clone())?;
        TensorView::new(entry.desc.clone(), bytes).ok()
    }

    /// Tensor names: those [`get`](Self::get) gives, in sorted order, then those of other types, which [`raw`](Self::raw) gives.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        Named::names(self)
    }

    /// Number of tensors, of any type.
    pub fn len(&self) -> usize {
        self.tensors.len() + self.raw.len()
    }

    /// Whether the file holds no tensors.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The header's free-form metadata.
    pub const fn metadata(&self) -> &BTreeMap<String, String> {
        &self.metadata
    }

    /// Its tensors and metadata, copied. Fails on a tensor of a type that rheon has no [`DType`] for.
    pub fn to_file(&self) -> Result<TensorFile> {
        if let Some(name) = self.raw.keys().next() {
            return Err(Error::InvalidConfig(format!(
                "tensor {name} of a type rheon has none for"
            )));
        }
        let mut file = TensorFile {
            metadata: self.metadata.clone(),
            ..TensorFile::default()
        };
        for name in self.tensors.keys() {
            let view = self
                .get(name)
                .ok_or_else(|| Error::Shape(format!("tensor {name}")))?;
            file.insert(name.clone(), view.desc().clone(), view.bytes().to_vec())?;
        }
        Ok(file)
    }
}

/// Writes `file` at `path` whole or not at all, as [`replace`] does; gives its length and sha256.
pub fn save(path: &Path, file: &TensorFile) -> Result<(u64, String)> {
    saved(path, file, Placing::Over)
}

/// Writes `file` at `path` as [`save`] does, but refuses to replace anything there, whatever name the file system takes it for.
pub fn save_new(path: &Path, file: &TensorFile) -> Result<(u64, String)> {
    saved(path, file, Placing::New)
}

/// How a written file takes its place.
#[derive(Clone, Copy, Debug)]
enum Placing {
    /// Renamed over what is there.
    Over,
    /// Renamed only where nothing is.
    New,
}

/// Writes `file` at `path`, placed as `placing` says.
fn saved(path: &Path, file: &TensorFile, placing: Placing) -> Result<(u64, String)> {
    // Laid out as `write` lays them: by descending element size, then name.
    let mut tensors: Vec<_> = file.tensors.iter().collect();
    tensors.sort_by_key(|(name, (desc, _))| (Reverse(desc.dtype.size_bytes()), name.as_str()));
    let mut end = 0;
    let laid: Vec<Laid> = (tensors.iter())
        .map(|(name, (desc, bytes))| {
            let start = end;
            end += bytes.len() as u64;
            Laid::new(name.as_str(), desc, start..end)
        })
        .collect();
    replaced(path, placing, |out| {
        let mut streaming = Streaming::new(out, &laid, &file.metadata, 8)?;
        for (_, (_, bytes)) in &tensors {
            streaming.write(bytes)?;
        }
        streaming.finish().map(drop)
    })
}

/// Writes `bytes` at `path` whole or not at all: streamed into a file of its own beside it, synced, then renamed over it, so a
/// write that fails or stops, or another of the same path, leaves a whole file there. Its directory is synced last; if that fails,
/// the new file is already in place, which the error says. Gives its length and sha256.
pub fn replace(path: &Path, bytes: &[u8]) -> Result<(u64, String)> {
    replaced(path, Placing::Over, |out| {
        Ok(io::Write::write_all(out, bytes)?)
    })
}

/// Writes at `path` what `write` writes, as [`replace`] does, hashing it, placed as `placing` says.
fn replaced(
    path: &Path,
    placing: Placing,
    write: impl FnOnce(&mut Hashing<io::BufWriter<File>>) -> Result<()>,
) -> Result<(u64, String)> {
    let name = path
        .file_name()
        .ok_or_else(|| Error::InvalidConfig(format!("{} names no file", path.display())))?;
    let dir = path
        .parent()
        .filter(|d| !d.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let (staging, out) = staged(dir, name)?;
    let written = (|| {
        let mut out = Hashing::new(io::BufWriter::new(out), true);
        write(&mut out)?;
        let len = out.len();
        let (out, sum) = out.finish();
        let out = out.into_inner().map_err(io::IntoInnerError::into_error)?;
        out.sync_all()?;
        match placing {
            Placing::Over => fs::rename(&staging, path)?,
            Placing::New => rename_new(&staging, path)?,
        }
        Ok::<_, Error>((len, sum.expect("hashed")))
    })();
    let written = match written {
        Ok(written) => written,
        Err(error) => {
            let _ = fs::remove_file(&staging);
            return Err(Error::Backend(format!(
                "writing {}: {error}",
                path.display()
            )));
        }
    };
    let synced = File::open(dir).and_then(|dir| dir.sync_all());
    synced.map_err(|error| {
        Error::Backend(format!(
            "{} is written, but its directory isn't synced: {error}",
            path.display()
        ))
    })?;
    Ok(written)
}

/// A file a manifest names: its path within its folder, with `/` between its parts, its length, and its whole-file checksum if
/// written with one.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FileSum {
    /// Its path within the folder.
    pub name: String,
    /// Its length in bytes.
    pub len: u64,
    /// The sha256 of the whole file, if written with checksums.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
}

/// A writer that counts what it writes, and hashes it if told to.
#[derive(Debug)]
pub struct Hashing<W> {
    out: W,
    len: u64,
    hash: Option<Sha256>,
}

impl<W> Hashing<W> {
    /// A writer to `out`, hashing if `hashing`.
    pub fn new(out: W, hashing: bool) -> Self {
        Self {
            out,
            len: 0,
            hash: hashing.then(Sha256::new),
        }
    }

    /// The bytes written so far.
    pub const fn len(&self) -> u64 {
        self.len
    }

    /// Whether none are.
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The writer, and the sha256 of what was written, if hashing.
    pub fn finish(self) -> (W, Option<String>) {
        (self.out, self.hash.map(|hash| hex(&hash.finalize())))
    }
}

impl<W: io::Write> io::Write for Hashing<W> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let n = self.out.write(bytes)?;
        self.len += n as u64;
        if let Some(hash) = &mut self.hash {
            hash.update(&bytes[..n]);
        }
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.out.flush()
    }
}

/// The sha256 of `bytes`, as lowercase hex.
pub fn sha256(bytes: &[u8]) -> String {
    hex(&Sha256::digest(bytes))
}

/// `bytes` as lowercase hex.
pub fn hex(bytes: &[u8]) -> String {
    bytes
        .iter()
        .fold(String::with_capacity(2 * bytes.len()), |mut out, b| {
            let _ = write!(out, "{b:02x}");
            out
        })
}

/// Saves of this process so far, so that each stages its own file.
static STAGED: AtomicU64 = AtomicU64::new(0);

/// A new file beside `name` in `dir` that no other writer has, made for this call alone.
fn staged(dir: &Path, name: &OsStr) -> Result<(PathBuf, File)> {
    loop {
        let mut staging = OsString::from(".");
        staging.push(name);
        staging.push(format!(
            ".{}.{}.partial",
            process::id(),
            STAGED.fetch_add(1, Ordering::Relaxed)
        ));
        let staging = dir.join(staging);
        match fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&staging)
        {
            Ok(file) => return Ok((staging, file)),
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
            Err(error) => {
                return Err(Error::Backend(format!(
                    "staging {}: {error}",
                    staging.display()
                )));
            }
        }
    }
}

impl<S: AsRef<[u8]>> TensorSource for Safetensors<S> {
    fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        self.get(name)
    }

    fn raw(&self, name: &str) -> Option<(&str, &[usize], &[u8])> {
        Safetensors::raw(self, name).map(|raw| (raw.dtype, raw.shape, raw.bytes))
    }
}

impl<S: AsRef<[u8]>> TensorSource for Checkpoint<S> {
    fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        self.get(name)
    }

    fn raw(&self, name: &str) -> Option<(&str, &[usize], &[u8])> {
        Checkpoint::raw(self, name).map(|raw| (raw.dtype, raw.shape, raw.bytes))
    }
}

impl<S: AsRef<[u8]>> Listed for Safetensors<S> {
    fn names(&self) -> impl Iterator<Item = &str> {
        Self::names(self)
    }

    fn metadata(&self) -> impl Iterator<Item = &BTreeMap<String, String>> {
        iter::once(&self.metadata)
    }
}

impl<S: AsRef<[u8]>> Listed for Checkpoint<S> {
    fn names(&self) -> impl Iterator<Item = &str> {
        Self::names(self)
    }

    fn metadata(&self) -> impl Iterator<Item = &BTreeMap<String, String>> {
        self.shards.iter().map(|shard| &shard.metadata)
    }
}

/// A model directory's tensors across its shards.
///
/// The shards are those named by `model.safetensors.index.json` if present, otherwise every `*.safetensors`
/// file in the directory. Opening fails if the index names a file outside the directory, if a tensor isn't in
/// the shard the index names, or if two shards hold the same name.
#[derive(Debug)]
pub struct Checkpoint<S> {
    shards: Vec<Safetensors<S>>,
    by_name: HashMap<String, usize>,
}

impl Checkpoint<Vec<u8>> {
    /// Reads every shard in `dir` into memory.
    pub fn read(dir: &Path) -> Result<Self> {
        Self::open_with(dir, Safetensors::read)
    }
}

impl Checkpoint<Mmap> {
    /// Maps every shard in `dir`.
    ///
    /// # Safety
    ///
    /// Until the returned value is dropped, nothing may change or truncate any of the shards, in this process
    /// or any other.
    pub unsafe fn map(dir: &Path) -> Result<Self> {
        // SAFETY: the caller makes the same promise for every shard.
        Self::open_with(dir, |path| unsafe { Safetensors::map(path) })
    }
}

impl<S: AsRef<[u8]>> Checkpoint<S> {
    fn open_with(dir: &Path, open: impl Fn(&Path) -> Result<Safetensors<S>>) -> Result<Self> {
        let Directory {
            shards, by_name, ..
        } = Directory::open(dir, open)?;
        Ok(Self { shards, by_name })
    }

    /// The tensor named `name`, if present.
    pub fn get(&self, name: &str) -> Option<TensorView<'_>> {
        self.shards[*self.by_name.get(name)?].get(name)
    }

    /// The tensor named `name`, if present and of a type that rheon has no [`DType`] for.
    pub fn raw(&self, name: &str) -> Option<Raw<'_>> {
        self.shards[*self.by_name.get(name)?].raw(name)
    }

    /// Tensor names, of any type, in no particular order.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.by_name.keys().map(String::as_str)
    }

    /// Number of tensors across all shards.
    pub fn len(&self) -> usize {
        self.by_name.len()
    }

    /// Whether the checkpoint holds no tensors.
    pub fn is_empty(&self) -> bool {
        self.by_name.is_empty()
    }
}

/// Where each tensor of a model directory is, read from its shards' headers alone, for readers that read the files themselves.
/// The shards, and the checks of each header and of the index, are as [`Checkpoint`]'s.
#[derive(Debug, PartialEq)]
pub struct Places(Directory<ShardPlaces>);

/// The tensors of one shard, and its length in bytes.
#[derive(Debug, PartialEq)]
struct ShardPlaces {
    len: u64,
    tensors: BTreeMap<String, Entry>,
    raw: BTreeMap<String, RawEntry>,
    metadata: BTreeMap<String, String>,
}

/// Where one tensor is.
#[derive(Clone, Debug, PartialEq)]
pub struct Place<'a> {
    /// Its shard, of [`Places::files`].
    pub file: usize,
    /// Element type and shape.
    pub desc: &'a TensorDesc,
    /// Its bytes within the shard's file.
    pub range: Range<u64>,
}

impl Places {
    /// Reads the headers of the shards in `dir`.
    pub fn read(dir: &Path) -> Result<Self> {
        Self::open(dir).map(|(places, _)| places)
    }

    /// The same, with the shards' files, open, in the order of [`files`](Self::files): those whose headers were read, for reading
    /// their tensors from.
    pub fn open(dir: &Path) -> Result<(Self, Vec<File>)> {
        let Directory {
            files,
            shards,
            by_name,
        } = Directory::open(dir, read_places)?;
        let (shards, open) = shards
            .into_iter()
            .map(|Opened(shard, file)| (shard, file))
            .unzip();
        let places = Directory {
            files,
            shards,
            by_name,
        };
        Ok((Self(places), open))
    }

    /// The shards' file names, in `dir`.
    pub fn files(&self) -> &[String] {
        &self.0.files
    }

    /// Every tensor's name, and its shard of [`files`](Self::files).
    pub fn tensors(&self) -> impl Iterator<Item = (&str, usize)> {
        (self.0.shards.iter().enumerate()).flat_map(|(file, shard)| {
            shard
                .tensors
                .keys()
                .chain(shard.raw.keys())
                .map(move |name| (name.as_str(), file))
        })
    }

    /// Where the tensor named `name` is, if present.
    pub fn get(&self, name: &str) -> Option<Place<'_>> {
        let file = *self.0.by_name.get(name)?;
        let entry = self.0.shards[file].tensors.get(name)?;
        let range = entry.range.start as u64..entry.range.end as u64;
        Some(Place {
            file,
            desc: &entry.desc,
            range,
        })
    }

    /// Shard `file`'s free-form metadata, of [`files`](Self::files).
    pub fn metadata(&self, file: usize) -> Option<&BTreeMap<String, String>> {
        self.0.shards.get(file).map(|shard| &shard.metadata)
    }

    /// Where the tensor named `name` is, if present and of a type that rheon has no [`DType`] for.
    pub fn raw(&self, name: &str) -> Option<RawPlace<'_>> {
        let file = *self.0.by_name.get(name)?;
        let entry = self.0.shards[file].raw.get(name)?;
        Some(RawPlace {
            file,
            dtype: &entry.dtype,
            shape: &entry.shape,
            range: entry.range.start as u64..entry.range.end as u64,
        })
    }
}

/// A shard's places, and its file, open.
struct Opened(ShardPlaces, File);

impl Named for Opened {
    fn names(&self) -> impl Iterator<Item = &str> {
        self.0.names()
    }
}

/// The header of the safetensors file at `path`, read alone, and the file.
fn read_places(path: &Path) -> Result<Opened> {
    let mut file = File::open(path)?;
    let len = file.metadata()?.len();
    let mut prefix = [0; 8];
    file.read_exact(&mut prefix)?;
    let header = u64::from_le_bytes(prefix);
    let fits = usize::try_from(header)
        .ok()
        .filter(|&n| n <= MAX_HEADER && 8 + header <= len);
    let header = fits.ok_or_else(|| {
        let past = "safetensors header is too large, or runs past the end of the file";
        in_file(path, Error::InvalidConfig(past.into()))
    })?;
    let mut bytes = vec![0; 8 + header];
    bytes[..8].copy_from_slice(&prefix);
    file.read_exact(&mut bytes[8..])?;
    let parsed = usize::try_from(len)
        .map_err(|_| Error::InvalidConfig("safetensors file is too large".into()))
        .and_then(|len| parse_header(&bytes, len))
        .and_then(|(header, data_start, data_len)| {
            let metadata = header.metadata;
            entries(header.tensors, data_start, data_len)
                .map(|(tensors, raw)| (tensors, raw, metadata))
        });
    let (tensors, raw, metadata) = parsed.map_err(|e| in_file(path, e))?;
    Ok(Opened(
        ShardPlaces {
            len,
            tensors,
            raw,
            metadata,
        },
        file,
    ))
}

/// The shards of a model directory, their file names, and the shard of each tensor.
#[derive(Debug, PartialEq)]
struct Directory<T> {
    files: Vec<String>,
    shards: Vec<T>,
    by_name: HashMap<String, usize>,
}

/// A shard's tensor names.
trait Named {
    fn names(&self) -> impl Iterator<Item = &str>;
}

impl<S: AsRef<[u8]>> Named for Safetensors<S> {
    fn names(&self) -> impl Iterator<Item = &str> {
        self.tensors
            .keys()
            .chain(self.raw.keys())
            .map(String::as_str)
    }
}

impl Named for ShardPlaces {
    fn names(&self) -> impl Iterator<Item = &str> {
        self.tensors
            .keys()
            .chain(self.raw.keys())
            .map(String::as_str)
    }
}

impl<T: Named> Directory<T> {
    /// Opens each shard in `dir` with `open`, and finds each tensor in one.
    fn open(dir: &Path, open: impl Fn(&Path) -> Result<T>) -> Result<Self> {
        let index_path = dir.join(INDEX_FILE);
        let index = if index_path.exists() {
            Some(read_index(&index_path)?)
        } else {
            None
        };
        let mut files: Vec<String> = match &index {
            Some(index) => index.values().cloned().collect(),
            None => shards_in(dir)?,
        };
        files.sort();
        files.dedup();

        let shards = (files.iter())
            .map(|file| open(&dir.join(file)))
            .collect::<Result<Vec<_>>>()?;
        let mut by_name: HashMap<String, usize> = HashMap::new();
        for (i, shard) in shards.iter().enumerate() {
            for name in shard.names() {
                if let Some(other) = by_name.insert(name.to_owned(), i) {
                    return Err(Error::InvalidConfig(format!(
                        "tensor {name} is in both {} and {}",
                        files[other], files[i]
                    )));
                }
            }
        }
        for (name, file) in index.iter().flatten() {
            if by_name.get(name).map(|&i| &files[i]) != Some(file) {
                return Err(Error::InvalidConfig(format!(
                    "{INDEX_FILE} puts {name} in {file}, but it isn't there"
                )));
            }
        }
        Ok(Self {
            files,
            shards,
            by_name,
        })
    }
}

/// Serializes `tensors` and `metadata` as a safetensors file. Like the format's own writer, it lays tensors out
/// by descending element size, then name, and pads the header so that the data starts 8-byte aligned. Fails on
/// a repeated name or one the format reserves.
pub fn write<'a>(
    tensors: impl IntoIterator<Item = (&'a str, TensorView<'a>)>,
    metadata: &BTreeMap<String, String>,
) -> Result<Vec<u8>> {
    let mut tensors: Vec<(&str, TensorView<'_>)> = tensors.into_iter().collect();
    tensors.sort_by_key(|(name, view)| (Reverse(view.desc().dtype.size_bytes()), *name));
    let mut end = 0;
    let laid = (tensors.iter()).map(|(name, view)| {
        let start = end;
        end += view.bytes().len() as u64;
        Laid::new(*name, view.desc(), start..end)
    });
    let mut out = header(laid, metadata, 8)?;
    for (_, view) in &tensors {
        out.extend_from_slice(view.bytes());
    }
    Ok(out)
}

/// A tensor laid out in a file's data: its name, element type and shape, and its bytes' range there.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Laid {
    /// Its name.
    pub name: String,
    /// Its element type, as the format names it: one of a [`DType`], or another the format sizes, such as `I64`.
    pub dtype: String,
    /// Its shape.
    pub shape: Vec<usize>,
    /// Its bytes, within the data.
    pub range: Range<u64>,
}

impl Laid {
    /// A tensor named `name` of `desc`, over `range`.
    pub fn new(name: impl Into<String>, desc: &TensorDesc, range: Range<u64>) -> Self {
        Self {
            name: name.into(),
            dtype: dtype_name(desc.dtype).to_owned(),
            shape: desc.shape.clone(),
            range,
        }
    }
}

/// A safetensors file's start: the header's 8-byte length and the header naming `tensors`, which must cover the data from
/// its start without gaps, in order, and `metadata`; the header padded with spaces so that the data starts at a multiple of
/// `align`, itself a multiple of 8. Fails on a repeated or reserved name, a gap or overlap, a tensor whose bytes don't match its
/// type and shape, or a header larger than the format allows.
pub fn header(
    tensors: impl IntoIterator<Item = Laid>,
    metadata: &BTreeMap<String, String>,
    align: u64,
) -> Result<Vec<u8>> {
    if align == 0 || !align.is_multiple_of(8) {
        return Err(Error::InvalidConfig(format!(
            "data aligned to {align} bytes, not a multiple of 8"
        )));
    }
    let mut header = Map::new();
    if !metadata.is_empty() {
        let metadata = metadata
            .iter()
            .map(|(k, v)| (k.clone(), Value::from(v.as_str())))
            .collect();
        header.insert(METADATA_KEY.to_owned(), Value::Object(metadata));
    }
    let mut end = 0;
    for Laid {
        name,
        dtype,
        shape,
        range,
    } in tensors
    {
        if range.start != end {
            return Err(Error::InvalidConfig(format!(
                "{name} starts at {}, not at {end}",
                range.start
            )));
        }
        let len = range
            .end
            .checked_sub(range.start)
            .and_then(|len| usize::try_from(len).ok());
        let size = value_size(&dtype)
            .ok_or_else(|| Error::InvalidConfig(format!("{name} is of an unknown type {dtype}")))?;
        let want = byte_len(size, &shape);
        if len.is_none() || want != len {
            return Err(Error::Shape(format!(
                "{name} has {len:?} bytes, not {want:?} for {dtype} {shape:?}"
            )));
        }
        end = range.end;
        let info = serde_json::json!({
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [range.start, range.end],
        });
        if name == METADATA_KEY || header.contains_key(&name) {
            return Err(Error::InvalidConfig(format!(
                "tensor name {name} is reserved or repeated"
            )));
        }
        header.insert(name, info);
    }
    let mut header = Value::Object(header).to_string().into_bytes();
    let padded = (8 + header.len() as u64)
        .checked_next_multiple_of(align)
        .map(|end| end - 8)
        .filter(|&padded| padded <= MAX_HEADER as u64)
        .ok_or_else(|| too_large(header.len() as u64))?;
    #[expect(
        clippy::cast_possible_truncation,
        reason = "at most the format's limit"
    )]
    header.resize(padded as usize, b' ');
    let mut out = Vec::with_capacity(8 + header.len());
    out.extend_from_slice(&(header.len() as u64).to_le_bytes());
    out.extend_from_slice(&header);
    Ok(out)
}

fn too_large(header: u64) -> Error {
    Error::InvalidConfig(format!(
        "header would take {header} bytes, more than the format's {MAX_HEADER}"
    ))
}

/// Writes one safetensors file in order, streaming its data: the header first, then each tensor's bytes as given.
pub struct Streaming<W> {
    out: W,
    /// Bytes of data written, and all of them.
    written: u64,
    end: u64,
    /// Whether a write failed, leaving the file's length unknown.
    failed: bool,
}

impl<W: io::Write> Streaming<W> {
    /// Starts a file of `tensors` (as [`header`] takes them) on `out`, writing its header.
    pub fn new(
        mut out: W,
        tensors: &[Laid],
        metadata: &BTreeMap<String, String>,
        align: u64,
    ) -> Result<Self> {
        let header = header(tensors.iter().cloned(), metadata, align)?;
        out.write_all(&header)?;
        Ok(Self {
            out,
            written: 0,
            end: tensors.last().map_or(0, |last| last.range.end),
            failed: false,
        })
    }

    /// Writes the next bytes of the data. Once a write fails, every later one does, and so does [`finish`](Self::finish).
    pub fn write(&mut self, bytes: &[u8]) -> Result<()> {
        if self.failed {
            return Err(Error::Backend("an earlier write failed".into()));
        }
        let written = self.written + bytes.len() as u64;
        if written > self.end {
            return Err(Error::Shape(format!(
                "{written} bytes of data, more than the {} the header names",
                self.end
            )));
        }
        if let Err(error) = self.out.write_all(bytes) {
            self.failed = true;
            return Err(error.into());
        }
        self.written = written;
        Ok(())
    }

    /// Ends the file, once all of its data is written; the writer, flushed.
    pub fn finish(mut self) -> Result<W> {
        if self.failed || self.written != self.end {
            return Err(Error::Shape(format!(
                "{} bytes of data written, of {}",
                self.written, self.end
            )));
        }
        self.out.flush()?;
        Ok(self.out)
    }
}

/// A JSON object whose keys must not repeat; `serde_json` would keep only the last of them.
struct Unique<V>(BTreeMap<String, V>);

impl<'de, V: Deserialize<'de>> Deserialize<'de> for Unique<V> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        struct UniqueVisitor<V>(PhantomData<V>);

        impl<'de, V: Deserialize<'de>> Visitor<'de> for UniqueVisitor<V> {
            type Value = Unique<V>;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("an object without repeated keys")
            }

            fn visit_map<A: MapAccess<'de>>(
                self,
                mut access: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                let mut map = BTreeMap::new();
                while let Some(key) = access.next_key::<String>()? {
                    insert_unique(&mut map, key, access.next_value()?)?;
                }
                Ok(Unique(map))
            }
        }

        deserializer.deserialize_map(UniqueVisitor(PhantomData))
    }
}

fn insert_unique<V, E: serde::de::Error>(
    map: &mut BTreeMap<String, V>,
    key: String,
    value: V,
) -> std::result::Result<(), E> {
    match map.entry(key) {
        btree_map::Entry::Vacant(entry) => {
            entry.insert(value);
            Ok(())
        }
        btree_map::Entry::Occupied(entry) => {
            Err(E::custom(format_args!("repeated key {}", entry.key())))
        }
    }
}

/// A struct that must be written as a JSON object; serde would also take its fields as an array.
struct Object<T>(T);

impl<'de, T: Deserialize<'de>> Deserialize<'de> for Object<T> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        struct ObjectVisitor<T>(PhantomData<T>);

        impl<'de, T: Deserialize<'de>> Visitor<'de> for ObjectVisitor<T> {
            type Value = Object<T>;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("an object")
            }

            fn visit_map<A: MapAccess<'de>>(
                self,
                access: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                T::deserialize(MapAccessDeserializer::new(access)).map(Object)
            }
        }

        deserializer.deserialize_map(ObjectVisitor(PhantomData))
    }
}

/// One tensor's header entry.
#[derive(Deserialize)]
struct TensorInfo {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

/// The whole header: one [`TensorInfo`] per tensor, plus the metadata.
struct Header {
    metadata: BTreeMap<String, String>,
    tensors: BTreeMap<String, TensorInfo>,
}

impl<'de> Deserialize<'de> for Header {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        struct HeaderVisitor;

        impl<'de> Visitor<'de> for HeaderVisitor {
            type Value = Header;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a safetensors header")
            }

            fn visit_map<A: MapAccess<'de>>(
                self,
                mut access: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                let (mut metadata, mut tensors) = (None, BTreeMap::new());
                // MLX writes `null` if it has none.
                while let Some(key) = access.next_key::<String>()? {
                    if key != METADATA_KEY {
                        let info = access.next_value::<Object<TensorInfo>>()?.0;
                        insert_unique(&mut tensors, key, info)?;
                    } else if metadata
                        .replace(access.next_value::<Option<Unique<String>>>()?)
                        .is_some()
                    {
                        return Err(A::Error::custom("repeated key __metadata__"));
                    }
                }
                Ok(Header {
                    metadata: metadata.flatten().map_or_else(BTreeMap::new, |m| m.0),
                    tensors,
                })
            }
        }

        deserializer.deserialize_map(HeaderVisitor)
    }
}

/// Parses the header at the start of `bytes`, of a file of `file_len` bytes. Returns it with the offset and length of the data that
/// follows.
fn parse_header(bytes: &[u8], file_len: usize) -> Result<(Header, usize, usize)> {
    let invalid = |what: &str| Error::InvalidConfig(format!("safetensors {what}"));
    let (len, rest) = bytes
        .split_first_chunk::<8>()
        .ok_or_else(|| invalid("file is shorter than its header length"))?;
    let len = usize::try_from(u64::from_le_bytes(*len))
        .ok()
        .filter(|&len| len <= MAX_HEADER)
        .ok_or_else(|| invalid("header is too large"))?;
    let past = || invalid("header runs past the end of the file");
    let header = rest.get(..len).ok_or_else(past)?;
    let data_len = file_len.checked_sub(8 + len).ok_or_else(past)?;
    if header.first() != Some(&b'{') {
        return Err(invalid("header doesn't start with {"));
    }
    let header = serde_json::from_slice(header).map_err(json)?;
    Ok((header, 8 + len, data_len))
}

/// The entries of `tensors`, checked, whose data starts at `data_start` and has `data_len` bytes: those of a [`DType`], and those of
/// another type whose values' size is known, as their bytes.
fn entries(
    tensors: BTreeMap<String, TensorInfo>,
    data_start: usize,
    data_len: usize,
) -> Result<(BTreeMap<String, Entry>, BTreeMap<String, RawEntry>)> {
    let (mut entries, mut raw) = (BTreeMap::new(), BTreeMap::new());
    for (name, info) in tensors {
        match parse_entry(&name, &info, data_start, data_len)? {
            Parsed::Tensor(entry) => entries.insert(name, entry),
            Parsed::Raw(entry) => raw
                .insert(name, entry)
                .map(|_| unreachable!("names are unique")),
        };
    }
    let ranges = entries.iter().map(|(name, e)| (e.range.clone(), name));
    let ranges = ranges.chain(raw.iter().map(|(name, e)| (e.range.clone(), name)));
    check_coverage(ranges, data_start, data_len)?;
    Ok((entries, raw))
}

/// A tensor's entry: of a [`DType`], or of another type, kept as its bytes.
enum Parsed {
    Tensor(Entry),
    Raw(RawEntry),
}

fn parse_entry(
    name: &str,
    info: &TensorInfo,
    data_start: usize,
    data_len: usize,
) -> Result<Parsed> {
    let bad = |what: String| Error::InvalidConfig(format!("tensor {name}: {what}"));
    let [start, end] = info.data_offsets;
    if start > end || end > data_len {
        return Err(bad(format!(
            "offsets {start}..{end} fall outside {data_len} bytes of data"
        )));
    }
    let range = data_start + start..data_start + end;
    let Some(dtype) = parse_dtype(&info.dtype) else {
        let size = raw_size(&info.dtype)
            .ok_or_else(|| bad(format!("unsupported dtype {}", info.dtype)))?;
        let bytes = byte_len(size, &info.shape);
        if bytes != Some(end - start) {
            return Err(bad(format!(
                "{} bytes for {:?} of {}",
                end - start,
                info.shape,
                info.dtype
            )));
        }
        return Ok(Parsed::Raw(RawEntry {
            dtype: info.dtype.clone(),
            shape: info.shape.clone(),
            range,
        }));
    };
    let desc = TensorDesc::new(dtype, info.shape.as_slice());
    if desc.checked_byte_len() != Some(end - start) {
        return Err(bad(format!("{} bytes for {desc:?}", end - start)));
    }
    Ok(Parsed::Tensor(Entry { desc, range }))
}

/// Bytes of a tensor of `shape` whose values take `size` bytes, if they can be counted. A tensor with a dimension of none has no
/// bytes, however large the others.
fn byte_len(size: usize, shape: &[usize]) -> Option<usize> {
    if shape.contains(&0) {
        return Some(0);
    }
    shape.iter().try_fold(size, |all, &n| all.checked_mul(n))
}

/// Bytes of a value of the safetensors type `name`, if the format sizes it: a [`DType`]'s, or another's.
pub fn value_size(name: &str) -> Option<usize> {
    parse_dtype(name)
        .map(DType::size_bytes)
        .or_else(|| raw_size(name))
}

/// Bytes of a value of a safetensors type that rheon has no [`DType`] for, where the format says.
fn raw_size(name: &str) -> Option<usize> {
    Some(match name {
        "BOOL" | "I8" | "F8_E4M3" | "F8_E5M2" | "F8_E8M0" => 1,
        "I16" | "U16" => 2,
        "I64" | "U64" | "F64" => 8,
        _ => return None,
    })
}

/// Checks that the tensors cover the data exactly, without gaps or overlaps.
fn check_coverage<'a>(
    tensors: impl Iterator<Item = (Range<usize>, &'a String)>,
    data_start: usize,
    data_len: usize,
) -> Result<()> {
    let mut ranges: Vec<_> = tensors
        .map(|(range, name)| (range.start, range.end, name))
        .collect();
    ranges.sort_unstable();
    let mut covered = data_start;
    for (start, end, name) in ranges {
        if start != covered {
            let what = if start < covered {
                "overlaps another tensor"
            } else {
                "follows a gap"
            };
            return Err(Error::InvalidConfig(format!("tensor {name} {what}")));
        }
        covered = end;
    }
    if covered == data_start + data_len {
        Ok(())
    } else {
        Err(Error::InvalidConfig(
            "safetensors data runs past its last tensor".into(),
        ))
    }
}

/// The `*.safetensors` files in `dir`.
fn shards_in(dir: &Path) -> Result<Vec<String>> {
    let mut files = Vec::new();
    for entry in fs::read_dir(dir)? {
        let name = entry?.file_name().to_string_lossy().into_owned();
        if Path::new(&name)
            .extension()
            .is_some_and(|e| e == "safetensors")
        {
            files.push(name);
        }
    }
    Ok(files)
}

/// Reads the index at `path`: the shard holding each tensor. A shard must be a plain file name, so an index
/// can't reach outside its directory. (The file itself may be a symlink, as in model caches.)
fn read_index(path: &Path) -> Result<BTreeMap<String, String>> {
    #[derive(Deserialize)]
    struct Index {
        weight_map: Unique<String>,
    }

    let index: Object<Index> = serde_json::from_slice(&fs::read(path)?)
        .map_err(json)
        .map_err(|e| in_file(path, e))?;
    let files = index.0.weight_map.0;
    for file in files.values() {
        if !plain_name(file) {
            return Err(Error::InvalidConfig(format!(
                "{INDEX_FILE}: {file} isn't a plain file name"
            )));
        }
    }
    Ok(files)
}

/// Whether `name` is a plain file name: one path component of its own, so it can't reach outside its folder.
pub fn plain_name(name: &str) -> bool {
    let mut parts = Path::new(name).components();
    matches!(parts.next(), Some(Component::Normal(own)) if own == name) && parts.next().is_none()
}

fn parse_dtype(name: &str) -> Option<DType> {
    Some(match name {
        "F32" => DType::F32,
        "F16" => DType::F16,
        "BF16" => DType::BF16,
        "I32" => DType::I32,
        "U32" => DType::U32,
        "U8" => DType::U8,
        _ => return None,
    })
}

const fn dtype_name(dtype: DType) -> &'static str {
    match dtype {
        DType::F32 => "F32",
        DType::F16 => "F16",
        DType::BF16 => "BF16",
        DType::I32 => "I32",
        DType::U32 => "U32",
        DType::U8 => "U8",
    }
}

#[expect(clippy::needless_pass_by_value, reason = "used as `map_err(json)`")]
fn json(err: serde_json::Error) -> Error {
    Error::InvalidConfig(format!("bad JSON: {err}"))
}

fn in_file(path: &Path, err: Error) -> Error {
    match err {
        Error::InvalidConfig(msg) => Error::InvalidConfig(format!("{}: {msg}", path.display())),
        other => other,
    }
}
