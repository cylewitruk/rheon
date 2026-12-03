//! Safetensors checkpoints, read into memory or memory-mapped.
//!
//! A safetensors file is an 8-byte little-endian header length, a JSON header naming each tensor's dtype,
//! shape and byte range within the data that follows, then the data, which the tensors cover without gaps or
//! overlaps. [`Safetensors`] validates all of that once and hands out [`TensorView`]s borrowed from its storage;
//! [`Checkpoint`] spans a model directory's shards. [`write`] produces the same format, for fixtures and
//! repacked weights.
//!
//! Reading copies the file and is safe. Mapping avoids the copy but is `unsafe`, because nothing stops another
//! process from changing a mapped file.

use std::{
    cmp::Reverse,
    collections::{BTreeMap, HashMap, btree_map},
    fmt,
    fs::{self, File},
    marker::PhantomData,
    ops::Range,
    path::{Component, Path},
};

use memmap2::Mmap;
use rheon_core::{DType, Error, Result, TensorDesc, TensorSource, TensorView};
use serde::{
    Deserialize, Deserializer,
    de::{Error as _, MapAccess, Visitor, value::MapAccessDeserializer},
};
use serde_json::{Map, Value};

/// Header key holding free-form string metadata rather than a tensor.
const METADATA_KEY: &str = "__metadata__";

/// Index file naming the shard that holds each tensor.
const INDEX_FILE: &str = "model.safetensors.index.json";

/// The largest header the format allows, in bytes.
const MAX_HEADER: usize = 100_000_000;

/// One parsed safetensors file over `S`, its bytes.
#[derive(Debug)]
pub struct Safetensors<S> {
    storage: S,
    tensors: BTreeMap<String, Entry>,
    metadata: BTreeMap<String, String>,
}

#[derive(Debug)]
struct Entry {
    desc: TensorDesc,
    /// Byte range within the whole file.
    range: Range<usize>,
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
        let (header, data_start, data_len) = parse_header(storage.as_ref())?;
        let mut tensors = BTreeMap::new();
        for (name, info) in header.tensors {
            let entry = parse_entry(&name, &info, data_start, data_len)?;
            tensors.insert(name, entry);
        }
        check_coverage(&tensors, data_start, data_len)?;
        Ok(Self {
            storage,
            tensors,
            metadata: header.metadata,
        })
    }

    /// The tensor named `name`, if present.
    pub fn get(&self, name: &str) -> Option<TensorView<'_>> {
        let entry = self.tensors.get(name)?;
        let bytes = self.storage.as_ref().get(entry.range.clone())?;
        TensorView::new(entry.desc.clone(), bytes).ok()
    }

    /// Tensor names, in sorted order.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    /// Number of tensors.
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    /// Whether the file holds no tensors.
    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    /// The header's free-form metadata.
    pub const fn metadata(&self) -> &BTreeMap<String, String> {
        &self.metadata
    }
}

impl<S: AsRef<[u8]>> TensorSource for Safetensors<S> {
    fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        self.get(name)
    }
}

impl<S: AsRef<[u8]>> TensorSource for Checkpoint<S> {
    fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        self.get(name)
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

        let mut shards = Vec::with_capacity(files.len());
        let mut by_name: HashMap<String, usize> = HashMap::new();
        for (i, file) in files.iter().enumerate() {
            let shard = open(&dir.join(file))?;
            for name in shard.names() {
                if let Some(other) = by_name.insert(name.to_owned(), i) {
                    return Err(Error::InvalidConfig(format!(
                        "tensor {name} is in both {} and {file}",
                        files[other]
                    )));
                }
            }
            shards.push(shard);
        }
        for (name, file) in index.iter().flatten() {
            if by_name.get(name).map(|&i| &files[i]) != Some(file) {
                return Err(Error::InvalidConfig(format!(
                    "{INDEX_FILE} puts {name} in {file}, but it isn't there"
                )));
            }
        }
        Ok(Self { shards, by_name })
    }

    /// The tensor named `name`, if present.
    pub fn get(&self, name: &str) -> Option<TensorView<'_>> {
        self.shards[*self.by_name.get(name)?].get(name)
    }

    /// Tensor names, in no particular order.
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

/// Serializes `tensors` and `metadata` as a safetensors file. Like the format's own writer, it lays tensors out
/// by descending element size, then name, and pads the header so that the data starts 8-byte aligned. Fails on
/// a repeated name or one the format reserves.
pub fn write<'a>(
    tensors: impl IntoIterator<Item = (&'a str, TensorView<'a>)>,
    metadata: &BTreeMap<String, String>,
) -> Result<Vec<u8>> {
    let mut tensors: Vec<(&str, TensorView<'_>)> = tensors.into_iter().collect();
    tensors.sort_by_key(|(name, view)| (Reverse(view.desc().dtype.size_bytes()), *name));
    let mut header = Map::new();
    if !metadata.is_empty() {
        let metadata = metadata
            .iter()
            .map(|(k, v)| (k.clone(), Value::from(v.as_str())))
            .collect();
        header.insert(METADATA_KEY.to_owned(), Value::Object(metadata));
    }
    let mut end = 0;
    for (name, view) in &tensors {
        let start = end;
        end += view.bytes().len();
        let info = serde_json::json!({
            "dtype": dtype_name(view.desc().dtype),
            "shape": view.desc().shape,
            "data_offsets": [start, end],
        });
        if *name == METADATA_KEY || header.insert((*name).to_owned(), info).is_some() {
            return Err(Error::InvalidConfig(format!(
                "tensor name {name} is reserved or repeated"
            )));
        }
    }
    let mut header = Value::Object(header).to_string().into_bytes();
    header.resize(header.len().next_multiple_of(8), b' ');
    if header.len() > MAX_HEADER {
        return Err(Error::InvalidConfig(format!(
            "header would take {} bytes, more than the format's {MAX_HEADER}",
            header.len()
        )));
    }
    let mut out = Vec::with_capacity(8 + header.len() + end);
    out.extend_from_slice(&(header.len() as u64).to_le_bytes());
    out.extend_from_slice(&header);
    for (_, view) in &tensors {
        out.extend_from_slice(view.bytes());
    }
    Ok(out)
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

/// Parses the header of the file `bytes`. Returns it with the offset and length of the data that follows.
fn parse_header(bytes: &[u8]) -> Result<(Header, usize, usize)> {
    let invalid = |what: &str| Error::InvalidConfig(format!("safetensors {what}"));
    let (len, rest) = bytes
        .split_first_chunk::<8>()
        .ok_or_else(|| invalid("file is shorter than its header length"))?;
    let len = usize::try_from(u64::from_le_bytes(*len))
        .ok()
        .filter(|&len| len <= MAX_HEADER)
        .ok_or_else(|| invalid("header is too large"))?;
    let (header, data) = rest
        .split_at_checked(len)
        .ok_or_else(|| invalid("header runs past the end of the file"))?;
    if header.first() != Some(&b'{') {
        return Err(invalid("header doesn't start with {"));
    }
    let header = serde_json::from_slice(header).map_err(json)?;
    Ok((header, 8 + len, data.len()))
}

fn parse_entry(name: &str, info: &TensorInfo, data_start: usize, data_len: usize) -> Result<Entry> {
    let bad = |what: String| Error::InvalidConfig(format!("tensor {name}: {what}"));
    let dtype =
        parse_dtype(&info.dtype).ok_or_else(|| bad(format!("unsupported dtype {}", info.dtype)))?;
    let [start, end] = info.data_offsets;
    if start > end || end > data_len {
        return Err(bad(format!(
            "offsets {start}..{end} fall outside {data_len} bytes of data"
        )));
    }
    let desc = TensorDesc::new(dtype, info.shape.as_slice());
    if desc.checked_byte_len() != Some(end - start) {
        return Err(bad(format!("{} bytes for {desc:?}", end - start)));
    }
    Ok(Entry {
        desc,
        range: data_start + start..data_start + end,
    })
}

/// Checks that the tensors cover the data exactly, without gaps or overlaps.
fn check_coverage(
    tensors: &BTreeMap<String, Entry>,
    data_start: usize,
    data_len: usize,
) -> Result<()> {
    let mut ranges: Vec<_> = tensors
        .iter()
        .map(|(name, e)| (e.range.start, e.range.end, name))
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
        let mut parts = Path::new(file).components();
        let plain = matches!(parts.next(), Some(Component::Normal(name)) if name == file.as_str());
        if !plain || parts.next().is_some() {
            return Err(Error::InvalidConfig(format!(
                "{INDEX_FILE}: {file} isn't a plain file name"
            )));
        }
    }
    Ok(files)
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
