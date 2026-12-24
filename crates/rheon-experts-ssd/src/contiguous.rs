//! Contiguous copies of a checkpoint's experts: still
//! safetensors, each expert's record one range starting on an [`ALIGNMENT`] boundary, laid out as a slot, beside a [`Manifest`].
//!
//! [`write`] makes one beside the checkpoint, never in place, and publishes it whole or not at all; [`check`] checks one's
//! structure from its headers; [`verify`] reads everything, the source's files and the copy's, against the manifest.

use std::{
    borrow::Cow,
    collections::{BTreeMap, BTreeSet, HashSet, btree_map::Entry},
    fs::{self, File},
    io::{self, BufWriter, Read as _},
    num::{NonZero, TryFromIntError},
    ops::Range,
    os::unix::fs::FileExt as _,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex, MutexGuard, PoisonError,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    thread,
};

use rheon_core::{
    DType, EncodedRecord, Encoding, Error, ExpertCatalog, ExpertKey, ExpertLayout, Experts,
    FromFiles, Layout, PLAIN, QuantFormat, RecordLayout, Result, TensorDesc, TensorFile,
    TensorView, encode_record,
    error::Cause,
    records::{COPY_BLOCK, RECORD_ALIGN},
};
use rheon_experts::{Reader as _, Stacked, Ways};
use rheon_weights_safetensors::{
    Hashing, Laid, Places, Stage, Staging, Streaming, hex, parent_and_name, write_synced,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};

use crate::{Disks, Located, Source, found_in_copy, housed, laid, located};

#[cfg(test)]
mod ambiguity;
mod weights;

pub use rheon_weights_safetensors::FileSum;

/// Validation of the copy at a specific path failed.
#[derive(Debug, thiserror::Error)]
#[error("{dir:?} is not a usable contiguous copy: {source}")]
pub struct InvalidCopy {
    /// Directory containing the copy.
    pub dir: PathBuf,
    /// Original validation failure.
    #[source]
    pub source: Cause,
}

/// Reading, encoding or publishing a contiguous copy failed.
#[derive(Debug, thiserror::Error)]
pub enum CopyError {
    /// The selection asks for an absent expert.
    #[error("the checkpoint doesn't hold all of {key:?}")]
    Missing {
        /// Requested expert.
        key: ExpertKey,
    },
    /// An excluded expert does not exist.
    #[error("the checkpoint doesn't hold {key:?}, which is left out")]
    Excluded {
        /// Requested expert.
        key: ExpertKey,
    },
    /// The manifest could not be serialized.
    #[error("writing the manifest: {source}")]
    Json {
        /// Original failure.
        source: serde_json::Error,
    },
    /// The requested encoding failed.
    #[error("{key:?} cannot be encoded: {source}")]
    Encoding {
        /// Requested expert.
        key: ExpertKey,
        /// Original failure.
        source: Box<Error>,
    },
    /// A writer left a shard unfinished.
    #[error("a shard wasn't written")]
    Unwritten,
    /// The two encoding passes disagreed.
    #[error("{key:?} was encoded otherwise the second time")]
    Changed {
        /// Requested expert.
        key: ExpertKey,
    },
    /// Read-back verification failed.
    #[error("{name} reads back unlike what was written")]
    ReadBack {
        /// Tensor or file name.
        name: String,
    },
    /// A tensor uses a name reserved by the file format.
    #[error("{name} takes the prefix of padding tensors, or the format's reserved name")]
    Reserved {
        /// Tensor or file name.
        name: String,
    },
    /// Tensor names must be unique.
    #[error("{name} names two tensors")]
    Duplicate {
        /// Tensor or file name.
        name: String,
    },
    /// The selection would leave the store empty.
    #[error("{path:?} holds none of the experts")]
    Empty {
        /// Affected path.
        path: PathBuf,
    },
    /// The shard ends inside a record.
    #[error("{path:?} ends before its records at {bytes} bytes")]
    Truncated {
        /// Affected path.
        path: PathBuf,
        /// Byte count.
        bytes: u64,
    },
    /// The size exceeds the address space.
    #[error("{bytes} bytes exceed the platform size: {source}")]
    Overflow {
        /// Requested byte count.
        bytes: u64,
        /// Failed size conversion.
        source: TryFromIntError,
    },
}

/// A manifest or its index is malformed.
#[derive(Debug, thiserror::Error)]
pub enum ManifestError {
    /// Reading the index failed.
    #[error("invalid index: {source}")]
    Index {
        /// Original failure.
        source: serde_json::Error,
    },
    /// Reading the manifest failed.
    #[error("invalid manifest: {source}")]
    Json {
        /// Original failure.
        source: serde_json::Error,
    },
    /// Unknown layout version.
    #[error("layout version {version} is unknown")]
    Version {
        /// Manifest version.
        version: u32,
    },
    /// The encoding list is inconsistent with the layout version.
    #[error("layout version {version} with encodings {encodings:?}")]
    Encodings {
        /// Manifest version.
        version: u32,
        /// Declared encodings.
        encodings: Vec<String>,
    },
    /// The encodings are not in canonical order.
    #[error("encodings must be unique and in order")]
    Order,
    /// No experts use the declared encodings.
    #[error("encodings declared for an empty copy")]
    Empty,
    /// Unknown codec.
    #[error("codec {codec} is unknown")]
    Codec {
        /// Encoding name.
        codec: String,
    },
    /// An origin file occurs twice.
    #[error("the manifest names {name} twice")]
    DuplicateSource {
        /// Tensor or file name.
        name: String,
    },
    /// An expert occurs twice.
    #[error("the manifest declares an expert twice")]
    DuplicateExpert,
    /// Only part of the copy has checksums.
    #[error("the manifest holds some checksums, not all")]
    Checksums,
    /// Record alignment is invalid.
    #[error("alignment {alignment} is unusable")]
    Alignment {
        /// Record alignment in bytes.
        alignment: u64,
    },
    /// The format does not support a listed encoding.
    #[error("invalid encoding {name}: {source}")]
    Encoding {
        /// Tensor or file name.
        name: String,
        /// Original failure.
        source: Box<Error>,
    },
}

/// The source, record layout or bytes disagree with a contiguous copy.
#[derive(Debug, thiserror::Error)]
pub enum VerificationError {
    /// The layout matched but the contents differed.
    #[error("{key:?}'s {name} has changed")]
    MatrixChanged {
        /// Requested expert.
        key: ExpertKey,
        /// Tensor or file name.
        name: String,
    },
    /// No listed layout matches the tensor descriptors.
    #[error("{key:?}'s {name} is held neither as the source has it nor in an encoding it names")]
    MatrixLayout {
        /// Requested expert.
        key: ExpertKey,
        /// Tensor or file name.
        name: String,
    },
    /// An expert does not fit a contiguous slot.
    #[error("{key:?} is not whole and laid out as a slot")]
    Layout {
        /// Requested expert.
        key: ExpertKey,
    },
    /// A record is in a non-expert shard.
    #[error("an expert record is outside the experts' shards")]
    RecordShard,
    /// Actual and declared encodings differ.
    #[error("record encodings differ from the manifest")]
    Encodings,
    /// Actual and declared experts differ.
    #[error("the experts declared differ from the experts present")]
    Experts,
    /// Sources disagree about a common shard.
    #[error("the origin's {name} isn't the one the other names")]
    OriginFile {
        /// Tensor or file name.
        name: String,
    },
    /// The original checksums are unavailable.
    #[error("no checksums of the origin, copy from the origin itself to have them")]
    OriginChecksums,
    /// A path cannot be stored in the manifest.
    #[error("{path:?} is not a manifest file name")]
    FileName {
        /// Affected path.
        path: PathBuf,
    },
    /// Shard file names differ.
    #[error("the shards differ from the manifest")]
    Shards,
    /// The index does not describe the stored tensors.
    #[error("the index differs from the shard headers")]
    Index,
    /// A shard header or size differs.
    #[error("{name} differs from the manifest")]
    Shard {
        /// Tensor or file name.
        name: String,
    },
    /// A tensor does not belong to a declared record.
    #[error("{file} holds {name}, no record's part")]
    Unclaimed {
        /// Tensor or file name.
        name: String,
        /// Shard index.
        file: String,
    },
    /// A shard file is absent.
    #[error("{name} is missing")]
    Missing {
        /// Tensor or file name.
        name: String,
    },
    /// The file does not match its recorded contents.
    #[error("{name} has changed")]
    Changed {
        /// Tensor or file name.
        name: String,
    },
    /// The copy describes a different source.
    #[error("the source differs from the copy's origin")]
    Origin,
    /// The original checkpoint changed.
    #[error("the checkpoint's {name} has changed")]
    Checkpoint {
        /// Tensor or file name.
        name: String,
    },
    /// The operation requires the whole model.
    #[error("the copy holds the model's experts alone")]
    ExpertsOnly,
    /// The catalog does not describe every expert.
    #[error("the copy holds experts outside the catalog")]
    Catalog,
}

/// The remaining model weights or files disagree with the copy.
#[derive(Debug, thiserror::Error)]
pub enum WeightsError {
    /// A tensor name collides with padding.
    #[error("tensor {name} uses the padding prefix")]
    Padding {
        /// Tensor or file name.
        name: String,
    },
    /// Two shard headers disagree.
    #[error("shard metadata disagree on {name}")]
    Metadata {
        /// Tensor or file name.
        name: String,
    },
    /// The model configuration is malformed.
    #[error("invalid config.json: {source}")]
    Config {
        /// Original failure.
        source: serde_json::Error,
    },
    /// The original folder does not match.
    #[error("the source differs from the folder the copy was migrated from")]
    Migration,
    /// A tensor was placed outside its shard set.
    #[error("other weights' shards hold {name}")]
    Unexpected {
        /// Tensor or file name.
        name: String,
    },
    /// The set of tensors differs.
    #[error("other weights have changed")]
    Weights,
    /// The set of model files differs.
    #[error("the file list has changed")]
    Files,
}

/// The manifest's file name, beside the copy's shards.
pub const MANIFEST: &str = "rheon-copy.json";
/// Where each record starts: a multiple of the copy format's block ([`COPY_BLOCK`]).
pub const ALIGNMENT: u64 = COPY_BLOCK as u64;
/// The layout version of a copy whose records are as its source's catalog lays them out.
const VERSION: u32 = 1;
/// The layout version of a copy whose records are in an encoding of their own ([`Manifest::encodings`]).
const ENCODED: u32 = 2;
/// No compression.
const CODEC: &str = "none";
/// The name safetensors reserves for metadata.
const METADATA: &str = "__metadata__";
/// The prefix of padding tensors' names.
const PADDING: &str = "__rheon_padding__.";
/// The file in a staging folder that proves this tool made it, holding its token.
const OWNER: &str = ".rheon-copy";
/// The index file safetensors readers look for.
const INDEX: &str = "model.safetensors.index.json";
/// Bytes read at a time when hashing a whole file.
const CHUNK: usize = 8 << 20;

/// What a contiguous copy says about itself.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    /// The layout version.
    pub version: u32,
    /// Where records start: a multiple of this, in their files.
    pub alignment: u64,
    /// How records are encoded.
    pub codec: String,
    /// The experts it holds, each whole, as `[layer, expert]`.
    pub experts: Vec<[u16; 2]>,
    /// The encodings its records' matrices are stored in, other than their format's own ([`Layout::encoding`]): none at version 1,
    /// some at version 2.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub encodings: Vec<String>,
    /// Its shards.
    pub shards: Vec<Sum>,
    /// Each record's checksum, over its canonical bytes: as `RecordLayout::pack` lays it out, gaps zeroed; none if written without
    /// checksums.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub records: Vec<RecordSum>,
    /// The checkpoint it was copied from: its shards.
    pub source: Vec<Sum>,
    /// With the model's other weights and files, what they are and where they came from.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<Model>,
}

/// A migration's model: the folder migrated, and its other weights and files as written.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Model {
    /// The folder migrated: its shards.
    pub input: Vec<Sum>,
    /// The shards of the model's other weights.
    pub weights: Vec<Sum>,
    /// The model's other files.
    pub files: Vec<FileSum>,
}

/// A file's identity.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Sum {
    /// Its name, in its folder.
    pub name: String,
    /// Its length in bytes.
    pub len: u64,
    /// The sha256 of its JSON header, padding included.
    pub header: String,
    /// The sha256 of the whole file, if written with checksums.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
}

impl Manifest {
    /// Whether it holds checksums: every file's and every record's.
    pub fn checksummed(&self) -> bool {
        !self.records.is_empty() || self.sums().any(Option::is_some)
    }

    /// Every file's whole-file checksum it may hold: its shards', its origin's, and its model's.
    fn sums(&self) -> impl Iterator<Item = &Option<String>> {
        let model = self.model.iter();
        let shards = (self.shards.iter().chain(&self.source)).chain(
            model
                .clone()
                .flat_map(|model| model.weights.iter().chain(&model.input)),
        );
        (shards.map(|shard| &shard.sha256))
            .chain(model.flat_map(|model| model.files.iter().map(|file| &file.sha256)))
    }

    /// Its shards: the experts', then the model's other weights'.
    fn all_shards(&self) -> impl Iterator<Item = &Sum> {
        (self.shards.iter()).chain(self.model.iter().flat_map(|model| &model.weights))
    }
}

/// A record's checksum.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RecordSum {
    /// Its layer.
    pub layer: u16,
    /// Its expert.
    pub expert: u16,
    /// The sha256 of its canonical bytes.
    pub sha256: String,
}

/// How to write a copy.
#[derive(Clone, Debug)]
pub struct Writing {
    /// The experts to copy, each whole; all the checkpoint holds if none.
    pub experts: Option<Vec<ExpertKey>>,
    /// The most bytes of records a shard holds, unless one record is larger.
    pub shard_bytes: u64,
    /// Told where the writing is, as it goes.
    pub progress: Option<fn(Progress)>,
    /// Whether the manifest holds checksums, of every file and record, each shard read back against them. They cost hashing every
    /// byte several times.
    pub checksums: bool,
    /// Shards written at once, each by a thread of its own.
    pub threads: usize,
    /// Experts left out of those `experts` names, or of all the source holds.
    pub exclude: Vec<ExpertKey>,
    /// Whether the model's other weights and files go too, making the copy a model folder.
    pub weights: bool,
    /// The encoding that [`write`] stores records in, by the name the format gives it ([`QuantFormat::encoding`]); none keeps every
    /// matrix as the source has it. [`write_with`] takes its own.
    pub encoding: Option<String>,
}

impl Default for Writing {
    fn default() -> Self {
        Self {
            experts: None,
            shard_bytes: 4 << 30,
            progress: None,
            checksums: false,
            threads: thread::available_parallelism().map_or(1, NonZero::get),
            exclude: Vec::new(),
            weights: false,
            encoding: None,
        }
    }
}

/// Writes a contiguous copy of the experts of `catalog` that the checkpoint in `source` holds, in one of `ways`, to `dest`, which must not
/// exist, each in the encoding `writing` names, or as the catalog lays it out; its manifest. See [`write_with`].
pub fn write<X: Experts>(
    catalog: &Arc<ExpertCatalog<X>>,
    source: &Path,
    ways: &Ways,
    dest: &Path,
    writing: &Writing,
) -> Result<Manifest>
where
    X::Quant: FromFiles,
{
    let encoding = X::Quant::encoding(writing.encoding.as_deref().unwrap_or(PLAIN))?;
    write_with(catalog, source, ways, dest, writing, &encoding)
}

/// Writes a contiguous copy as [`write`] does, each record's matrices in `encoding`, which a first pass over the experts' records
/// lays out before any shard is: a matrix it can't store fails the copy, naming its expert. `encoding` is used whatever `writing`
/// names.
///
/// One writer at a time works on a destination: it holds a lock file beside it for the whole run. It writes into a staging
/// folder of its own beside it, named in the lock file before it is made, several shards at once as `writing` says, with checksums
/// reading every shard back against them, writes the manifest last and syncs everything, then publishes the folder with one rename
/// that refuses to replace anything. A failure it
/// handles removes the staging folder; one left by a writer that died is removed by the next, which finds it named there.
pub fn write_with<X: Experts, E: Encoding<X::Quant>>(
    catalog: &Arc<ExpertCatalog<X>>,
    source: &Path,
    ways: &Ways,
    dest: &Path,
    writing: &Writing,
    encoding: &E,
) -> Result<Manifest>
where
    X::Quant: FromFiles,
{
    let (parent, name) = parent_and_name(dest).map_err(Error::backend)?;
    let lock = parent.join(format!(".{name}.lock"));
    let prefix = format!(".{name}.staging.");
    let stage = Stage {
        lock: &lock,
        prefix: &prefix,
        owner: OWNER,
    };
    let staging = Staging::begin(&stage, dest, &[source], || {
        progress(writing, Progress::Naming);
    })
    .map_err(Error::backend)?;
    progress(writing, Progress::Staged);
    let manifest = fill(catalog, source, ways, staging.path(), writing, encoding)?;
    progress(writing, Progress::Publishing);
    let published = staging.publish().map_err(Error::backend)?;
    progress(writing, Progress::Published);
    published.finish().map_err(Error::backend)?;
    Ok(manifest)
}

/// Where a copy's writing is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Progress {
    /// A staging folder named in the lock file, about to be made.
    Naming,
    /// Its staging folder made.
    Staged,
    /// So many records of all are written to their shards, not yet synced.
    Copied {
        /// Written.
        records: usize,
        /// All.
        of: usize,
    },
    /// Every shard written, read back and checked if with checksums, the manifest written, everything synced.
    Checked,
    /// About to publish.
    Publishing,
    /// Published, and its folder synced.
    Published,
}

fn progress(writing: &Writing, at: Progress) {
    if let Some(progress) = writing.progress {
        progress(at);
    }
}

/// Writes the copy into `staging`, checks it, and syncs it.
fn fill<X: Experts, E: Encoding<X::Quant>>(
    catalog: &Arc<ExpertCatalog<X>>,
    source: &Path,
    ways: &Ways,
    staging: &Path,
    writing: &Writing,
    encoding: &E,
) -> Result<Manifest>
where
    X::Quant: FromFiles,
{
    let from = Source::open(source)?;
    let origin = origin_to_record(&from, writing.checksums)?;
    let disks = Disks::new(Arc::clone(catalog)).kept(ways).with(from)?;
    let stacks = &disks.sources[0].stacks;
    let experts: Vec<ExpertKey> = match &writing.experts {
        Some(chosen) => {
            let chosen: BTreeSet<ExpertKey> = chosen.iter().copied().collect();
            if let Some(key) = chosen.iter().find(|&&key| !disks.has(key)) {
                return Err(Error::request(CopyError::Missing { key: *key }));
            }
            chosen.into_iter().collect()
        }
        None => catalog.keys().filter(|&key| disks.has(key)).collect(),
    };
    if let Some(key) = writing.exclude.iter().find(|&&key| !disks.has(key)) {
        return Err(Error::request(CopyError::Excluded { key: *key }));
    }
    let left_out: BTreeSet<ExpertKey> = writing.exclude.iter().copied().collect();
    let experts: Vec<ExpertKey> = experts
        .into_iter()
        .filter(|key| !left_out.contains(key))
        .collect();
    // The copy's own catalog: its records as the encoding lays them out; beside the model's other weights, named as they are.
    let record = |key| encoded_record(catalog, &disks, key, encoding);
    let named = if writing.weights {
        housed(catalog, stacks)
    } else {
        Cow::Borrowed(catalog)
    };
    let encoded = (!encoding.keeps())
        .then(|| encoded(&named, &experts, &record, writing.threads))
        .transpose()?;
    let out = encoded.as_ref().unwrap_or(&named);
    let shards = lay_out(out, &experts, writing.shard_bytes)?;
    let count = shards.len();
    let name = |n: usize| format!("experts-{:05}-of-{count:05}.safetensors", n + 1);
    let metadata = metadata_of(out, &experts, (source, ways), writing.weights)?;
    let shared = Writer {
        catalog,
        out,
        encoding,
        disks: &disks,
        staging,
        writing,
        metadata: &metadata,
        copied: Mutex::new(0),
        of: experts.len(),
        stop: AtomicBool::new(false),
    };
    let (mut sums, mut records) = (Vec::with_capacity(count), Vec::with_capacity(experts.len()));
    for (sum, mut summed) in shared.all(&shards, &name)? {
        sums.push(sum);
        records.append(&mut summed);
    }
    let mut index = BTreeMap::new();
    for (n, shard) in shards.iter().enumerate() {
        for laid in &shard.tensors {
            index.insert(laid.name.clone(), name(n));
        }
    }
    let mut model = None;
    if writing.weights {
        let parts = (&**catalog, ways);
        let (written, others) = weights::write(parts, source, staging, &metadata, writing)?;
        index.extend(others);
        model = Some(written);
    }
    let index = serde_json::json!({ "metadata": {}, "weight_map": index });
    write_synced(&staging.join(INDEX), index.to_string().as_bytes()).map_err(Error::backend)?;
    let encodings = encodings(out, &experts)?;
    let manifest = Manifest {
        version: if encodings.is_empty() {
            VERSION
        } else {
            ENCODED
        },
        alignment: ALIGNMENT,
        codec: CODEC.into(),
        experts: experts.iter().map(|key| [key.layer, key.expert]).collect(),
        encodings,
        shards: sums,
        records,
        source: origin,
        model,
    };
    let json = serde_json::to_vec_pretty(&manifest)
        .map_err(|e| Error::backend(CopyError::Json { source: e }))?;
    write_synced(&staging.join(MANIFEST), &json).map_err(Error::backend)?;
    File::open(staging)?.sync_all()?;
    progress(writing, Progress::Checked);
    Ok(manifest)
}

/// The metadata of each shard of a copy of `experts`, as `out` has them, of the folder `source` that keeps them in one of `ways`: all
/// that their format says of them; or with the model's other `weights`, the source's, with what the copy's files don't say of them.
fn metadata_of<X: Experts>(
    out: &ExpertCatalog<X>,
    experts: &[ExpertKey],
    (source, ways): (&Path, &Ways),
    weights: bool,
) -> Result<BTreeMap<String, String>>
where
    X::Quant: FromFiles,
{
    let written = matrices(out, experts)?;
    if !weights {
        return Ok(X::Quant::metadata(written));
    }
    let mut metadata = weights::metadata_of(source)?;
    let said = weights::format_of::<X::Quant>(source, &metadata)?;
    // The source's settings may go by the names of any stacks.
    let called = Stacked {
        source: None::<TensorFile>,
        stacks: ways.each(),
    };
    metadata.extend(said.unsaid(&called, written));
    Ok(metadata)
}

/// The matrices of `experts` of `catalog`, with their layouts.
fn matrices<'c, X: Experts>(
    catalog: &'c ExpertCatalog<X>,
    experts: &[ExpertKey],
) -> Result<Vec<(&'c str, &'c ExpertLayout<X>)>> {
    let mut matrices = Vec::new();
    for &key in experts {
        let layouts = catalog.layout(key)?.matrices().iter();
        matrices.extend(
            (catalog.matrices(key)?.iter().zip(layouts))
                .map(|(name, matrix)| (name.as_str(), &matrix.layout)),
        );
    }
    Ok(matrices)
}

/// The encodings, other than their format's own, that `experts` of `catalog` are stored in, in order.
fn encodings<X: Experts>(catalog: &ExpertCatalog<X>, experts: &[ExpertKey]) -> Result<Vec<String>> {
    let mut all = BTreeSet::new();
    for &key in experts {
        all.extend(catalog.layout(key)?.encodings());
    }
    Ok(all.into_iter().map(String::from).collect())
}

/// `catalog` with `experts` laid out as `encoding` stores them, from their records read from `disks`, by `threads` threads.
fn encoded<X: Experts>(
    catalog: &ExpertCatalog<X>,
    experts: &[ExpertKey],
    record: &(impl Fn(ExpertKey) -> Result<EncodedRecord<ExpertLayout<X>>> + Sync),
    threads: usize,
) -> Result<ExpertCatalog<X>> {
    let (next, layouts, failed) = (
        AtomicUsize::new(0),
        Mutex::new(BTreeMap::new()),
        Mutex::new(None),
    );
    let fail = |error: Error| {
        lock(&failed).get_or_insert(error);
    };
    thread::scope(|scope| {
        for _ in 0..threads.max(1).min(experts.len()) {
            let spawned = thread::Builder::new().spawn_scoped(scope, || {
                while let Some(&key) = experts.get(next.fetch_add(1, Ordering::Relaxed)) {
                    if lock(&failed).is_some() {
                        return;
                    }
                    match record(key) {
                        Ok((layout, _)) => drop(lock(&layouts).insert(key, layout)),
                        Err(error) => return fail(error),
                    }
                }
            });
            if let Err(error) = spawned {
                fail(error.into());
                break;
            }
        }
    });
    if let Some(error) = failed.into_inner().unwrap_or_else(PoisonError::into_inner) {
        return Err(error);
    }
    let mut layouts = layouts.into_inner().unwrap_or_else(PoisonError::into_inner);
    catalog.encoded(|key| layouts.remove(&key))
}

/// Expert `key`'s record, read from `disks`, in `encoding`: its layout and bytes. A failure names the expert.
fn encoded_record<X: Experts, E: Encoding<X::Quant>>(
    catalog: &ExpertCatalog<X>,
    disks: &Disks<X>,
    key: ExpertKey,
    encoding: &E,
) -> Result<EncodedRecord<ExpertLayout<X>>> {
    let record = canonical(catalog, disks, key)?;
    let layout = catalog.layout(key)?;
    let encoded = encode_record(layout, &record, encoding).map_err(|error| {
        Error::request(CopyError::Encoding {
            key,
            source: Box::new(error),
        })
    })?;
    Ok(encoded.unwrap_or_else(|| (layout.clone(), record)))
}

/// How verify knows what each record of a copy should be.
enum Expected<'e, E> {
    /// As this encoding gives the source's records, exactly.
    Replayed(&'e E),
    /// Each matrix as the copy shows it was written: kept, or in one of these encodings.
    Inferred(&'e [E]),
}

/// For each matrix of a record, whether it is kept, or in which of the encodings: as verify found it.
type Choices = Vec<Option<usize>>;

/// The copy's tensors: where each is, its shards' files, open, and the encodings its manifest names.
struct Copied<'p> {
    dir: &'p Path,
    places: &'p Places,
    files: &'p [File],
    encodings: &'p [String],
}

impl Copied<'_> {
    /// Whether the copy holds tensors of `names`, whatever they are.
    fn names(&self, names: &[String]) -> bool {
        names
            .iter()
            .all(|name| located(self.places, name).is_some())
    }

    /// Where the copy holds tensors `names` laid out as one matrix whose parts `descs` and `raw_types` describe: each of its descriptor
    /// and type, in one file, in that order, as far after the first as a record puts it. None if it doesn't, or if the matrix's
    /// `encoding` isn't one the manifest names.
    fn laid_out(
        &self,
        names: &[String],
        (descs, raw_types): (&[TensorDesc], &[Option<String>]),
        encoding: Option<&str>,
    ) -> Option<Vec<Located<'_>>> {
        if names.len() != descs.len()
            || encoding.is_some_and(|e| !self.encodings.iter().any(|n| n == e))
        {
            return None;
        }
        let (mut first, mut offset, mut places) = (None, 0, Vec::with_capacity(names.len()));
        for ((name, desc), raw_type) in names.iter().zip(descs).zip(raw_types) {
            let place = located(self.places, name)?;
            let len = desc.checked_byte_len()?;
            let (file, start) = *first.get_or_insert((place.file, place.range.start));
            let at = start.checked_add(u64::try_from(offset).ok()?)?;
            if !place.is(desc, raw_type.as_deref())
                || place.file != file
                || place.range != (at..at + len as u64)
            {
                return None;
            }
            offset = (offset + len).next_multiple_of(RECORD_ALIGN);
            places.push(place);
        }
        Some(places)
    }

    /// The bytes at `place`.
    fn read(&self, place: &Located<'_>) -> Result<Vec<u8>> {
        let mut bytes = vec![0; platform_size(place.range.end - place.range.start)?];
        self.files[place.file].read_exact_at(&mut bytes, place.range.start)?;
        Ok(bytes)
    }
}

/// A way the copy's headers say a matrix may be held: kept or in an encoding, its layout, where its tensors are, and their bytes if
/// they aren't the source's.
type Way<'p, L> = (Option<usize>, L, Vec<Located<'p>>, Option<Vec<Vec<u8>>>);

/// How expert `key`'s matrices are held in the copy, of the ways keeping them and `encodings` give the source's, which `catalog`
/// lays out. The ways whose layout the copy's headers hold in full are the candidates; if more than one is, the copy's bytes, read
/// once, decide. The record's layout in the copy, and the choices. Fails for a matrix the copy holds in none of them.
fn inferred<X: Experts, E: Encoding<X::Quant>>(
    catalog: &ExpertCatalog<X>,
    disks: &Disks<X>,
    key: ExpertKey,
    copy: &Copied<'_>,
    encodings: &[E],
) -> Result<(RecordLayout<ExpertLayout<X>>, Choices)> {
    let layout = catalog.layout(key)?;
    let (tensors, raw_types, mut at) = (catalog.tensors(key)?, catalog.raw_types(key)?, 0);
    // Read only to encode: with no encoding but keeping, a record is checked by its headers here, its bytes later.
    let record = (encodings.iter().any(|e| !e.keeps()))
        .then(|| canonical(catalog, disks, key))
        .transpose()?;
    let (mut matrices, mut choices) = (Vec::new(), Vec::new());
    for (matrix, name) in layout.matrices().iter().zip(catalog.matrices(key)?) {
        let parts = at..at + matrix.parts.len();
        at = parts.end;
        let own = tensors.get(parts.clone()).unwrap_or_default();
        let raw = raw_types.get(parts).unwrap_or_default();
        let descs: Vec<TensorDesc> = matrix.parts.iter().map(|p| p.desc.clone()).collect();
        let mut ways: Vec<Way<'_, ExpertLayout<X>>> = Vec::new();
        if let Some(places) = copy.laid_out(own, (&descs, raw), matrix.layout.encoding()) {
            ways.push((None, matrix.layout.clone(), places, None));
        }
        // Whether the copy holds the tensors of some way the matrix may be, by their names alone.
        let mut shortlisted = copy.names(own);
        let views = match &record {
            Some(record) => (matrix.parts.iter())
                .map(|part| TensorView::new(part.desc.clone(), &record[part.range.clone()]))
                .collect::<Result<Vec<_>>>()?,
            None => Vec::new(),
        };
        if record.is_some() {
            let shape = [matrix.rows, matrix.cols];
            for (n, encoding) in encodings.iter().enumerate().filter(|(_, e)| !e.keeps()) {
                let Ok(Some((encoded, parts))) = encoding.encode(&matrix.layout, shape, &views)
                else {
                    continue;
                };
                let names = X::Quant::part_names(&encoded, name);
                shortlisted |= copy.names(&names);
                let descs = encoded.parts(matrix.rows, matrix.cols)?;
                let raw = if encoded == matrix.layout {
                    raw.to_vec()
                } else {
                    vec![None; descs.len()]
                };
                if let Some(places) = copy.laid_out(&names, (&descs, &raw), encoded.encoding()) {
                    ways.push((Some(n), encoded, places, Some(parts)));
                }
            }
        }
        let chosen = if ways.len() > 1 {
            // The copy's bytes decide, each place read once; then, of the ways they leave, one whose tensors, by name, no other's
            // hold and more: so that every tensor of the copy's is accounted for, empty ones at a shared place too.
            let mut held: BTreeMap<(usize, u64, u64), Vec<u8>> = BTreeMap::new();
            let mut matching = Vec::new();
            for (choice, layout, places, parts) in ways {
                let mut same = true;
                for (part, place) in places.iter().enumerate() {
                    let at = (place.file, place.range.start, place.range.end);
                    let got = match held.entry(at) {
                        Entry::Occupied(got) => got.into_mut(),
                        Entry::Vacant(at) => at.insert(copy.read(place)?),
                    };
                    let want = match &parts {
                        Some(parts) => parts[part].as_slice(),
                        None => views[part].bytes(),
                    };
                    same &= got.as_slice() == want;
                }
                if same {
                    let tensors: BTreeSet<String> =
                        X::Quant::part_names(&layout, name).into_iter().collect();
                    matching.push((choice, layout, tensors));
                }
            }
            let fewer = |of: &BTreeSet<_>| {
                (matching.iter()).any(|(.., other)| other.len() > of.len() && of.is_subset(other))
            };
            let most = matching.iter().position(|(.., tensors)| !fewer(tensors));
            most.map(|at| matching.swap_remove(at))
                .map(|(choice, layout, _)| (choice, layout))
        } else {
            ways.pop().map(|(choice, layout, ..)| (choice, layout))
        };
        let Some((choice, held)) = chosen else {
            let name = name.to_owned();
            let why = if shortlisted {
                VerificationError::MatrixChanged { key, name }
            } else {
                VerificationError::MatrixLayout { key, name }
            };
            return Err(refused(copy.dir, why));
        };
        matrices.push((matrix.rows, matrix.cols, held));
        choices.push(choice);
    }
    Ok((RecordLayout::new(matrices)?, choices))
}

/// Expert `key`'s record as `choices` say the copy holds it, and its layout: the source's, which `catalog` lays out, with matrix `i`
/// kept, or in encoding `choices[i]` of `encodings`.
fn chosen_record<X: Experts, E: Encoding<X::Quant>>(
    catalog: &ExpertCatalog<X>,
    disks: &Disks<X>,
    key: ExpertKey,
    choices: &[Option<usize>],
    encodings: &[E],
) -> Result<EncodedRecord<ExpertLayout<X>>> {
    let record = canonical(catalog, disks, key)?;
    let layout = catalog.layout(key)?;
    if choices.iter().all(Option::is_none) {
        return Ok((layout.clone(), record));
    }
    let (mut matrices, mut parts) = (Vec::new(), Vec::new());
    for (matrix, choice) in layout.matrices().iter().zip(choices) {
        let views = (matrix.parts.iter())
            .map(|part| TensorView::new(part.desc.clone(), &record[part.range.clone()]))
            .collect::<Result<Vec<_>>>()?;
        let encoded = match choice.and_then(|n| encodings.get(n)) {
            Some(encoding) => {
                encoding.encode(&matrix.layout, [matrix.rows, matrix.cols], &views)?
            }
            None => None,
        };
        if let Some((layout, bytes)) = encoded {
            matrices.push((matrix.rows, matrix.cols, layout));
            parts.extend(bytes);
        } else {
            matrices.push((matrix.rows, matrix.cols, matrix.layout.clone()));
            parts.extend(views.iter().map(|view| view.bytes().to_vec()));
        }
    }
    let out = RecordLayout::new(matrices)?;
    let bytes = out.pack(parts.iter().map(Vec::as_slice))?;
    Ok((out, bytes))
}

/// What the threads writing a copy's shards share.
struct Writer<'a, X: Experts, E> {
    /// The source's catalog, which its records are read by.
    catalog: &'a ExpertCatalog<X>,
    /// The copy's, which they are written by.
    out: &'a ExpertCatalog<X>,
    encoding: &'a E,
    disks: &'a Disks<X>,
    staging: &'a Path,
    writing: &'a Writing,
    /// What every shard's header says of the model besides its tensors.
    metadata: &'a BTreeMap<String, String>,
    /// Records written, of all; held while telling `writing.progress`, so that it hears counts in order.
    copied: Mutex<usize>,
    of: usize,
    /// Set by the first thread that fails.
    stop: AtomicBool,
}

impl<X: Experts, E: Encoding<X::Quant>> Writer<'_, X, E> {
    /// Writes `shards`, shard `n` as `name(n)`, on the threads `Writing::threads` says: each takes the next shard, and the first
    /// failure stops the others before their next record.
    fn all(
        &self,
        shards: &[Shard],
        name: &(impl Fn(usize) -> String + Sync),
    ) -> Result<Vec<(Sum, Vec<RecordSum>)>> {
        let count = shards.len();
        let (next, written) = (AtomicUsize::new(0), Mutex::new(vec![None; count]));
        let failed = Mutex::new(None);
        let fail = |error: Error| {
            if !self.stop.swap(true, Ordering::Relaxed) {
                *lock(&failed) = Some(error);
            }
        };
        thread::scope(|scope| {
            for _ in 0..self.writing.threads.max(1).min(count) {
                let spawned = thread::Builder::new().spawn_scoped(scope, || {
                    loop {
                        let n = next.fetch_add(1, Ordering::Relaxed);
                        if n >= count || self.stop.load(Ordering::Relaxed) {
                            return;
                        }
                        match self.shard(&shards[n], &name(n)) {
                            Ok(Some(done)) => lock(&written)[n] = Some(done),
                            Ok(None) => return,
                            Err(error) => return fail(error),
                        }
                    }
                });
                // A thread the system refuses stops the others; those started are joined as the scope ends.
                if let Err(error) = spawned {
                    fail(error.into());
                    break;
                }
            }
        });
        if let Some(error) = failed.into_inner().unwrap_or_else(PoisonError::into_inner) {
            return Err(error);
        }
        let written = written.into_inner().unwrap_or_else(PoisonError::into_inner);
        (written.into_iter())
            .map(|done| done.ok_or_else(|| Error::contract(CopyError::Unwritten)))
            .collect()
    }

    /// Expert `key`'s record as the copy lays it out.
    fn record(&self, key: ExpertKey) -> Result<Vec<u8>> {
        if self.encoding.keeps() {
            return canonical(self.catalog, self.disks, key);
        }
        let (layout, record) = encoded_record(self.catalog, self.disks, key, self.encoding)?;
        if layout != *self.out.layout(key)? {
            return Err(Error::contract(CopyError::Changed { key }));
        }
        Ok(record)
    }

    /// Writes `shard` as `name` in the staging folder and syncs it, reading it back against its checksums if asked for: its
    /// identity and its records' checksums; none if another thread failed first.
    fn shard(&self, shard: &Shard, name: &str) -> Result<Option<(Sum, Vec<RecordSum>)>> {
        let checksums = self.writing.checksums;
        let path = self.staging.join(name);
        let mut file = Streaming::new(
            Hashing::new(BufWriter::new(File::create(&path)?), checksums),
            &shard.tensors,
            self.metadata,
            ALIGNMENT,
        )
        .map_err(Error::backend)?;
        let mut written = Vec::with_capacity(shard.records.len());
        for (i, (key, range)) in shard.records.iter().enumerate() {
            if self.stop.load(Ordering::Relaxed) {
                return Ok(None);
            }
            let record = self.record(*key)?;
            file.write(&record).map_err(Error::backend)?;
            if checksums {
                written.push(hex(&Sha256::digest(&record)));
            }
            let next = (shard.records.get(i + 1)).map_or(range.end, |(_, next)| next.start);
            file.write(&vec![0; platform_size(next - range.end)?])
                .map_err(Error::backend)?;
            let mut copied = lock(&self.copied);
            *copied += 1;
            progress(
                self.writing,
                Progress::Copied {
                    records: *copied,
                    of: self.of,
                },
            );
            drop(copied);
        }
        let (writer, sha256) = file.finish().map_err(Error::backend)?.finish();
        writer
            .into_inner()
            .map_err(io::IntoInnerError::into_error)?
            .sync_all()?;
        // With checksums, read back: the whole file, and each record, against what was written.
        let len = match &sha256 {
            Some(sha256) => {
                let (len, read_sha256, read_records) =
                    hash_file(&path, &shard.data_ranges(&path)?)?;
                if read_sha256 != *sha256 || read_records != written {
                    return Err(Error::backend(CopyError::ReadBack {
                        name: name.to_owned(),
                    }));
                }
                len
            }
            None => fs::metadata(&path)?.len(),
        };
        let sum = Sum {
            name: name.into(),
            len,
            header: header_sum(&path)?,
            sha256,
        };
        let records = (shard.records.iter().zip(written))
            .map(|((key, _), sha256)| RecordSum {
                layer: key.layer,
                expert: key.expert,
                sha256,
            })
            .collect();
        Ok(Some((sum, records)))
    }
}

/// `mutex`'s value, whether or not a thread panicked holding it.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// One shard of a copy: its tensors, padding included, and its records' ranges in its data.
struct Shard {
    tensors: Vec<Laid>,
    records: Vec<(ExpertKey, Range<u64>)>,
}

impl Shard {
    /// Its records' ranges in its file, whose data starts after the header.
    fn data_ranges(&self, path: &Path) -> Result<Vec<Range<u64>>> {
        let start = data_start(path)?;
        Ok((self.records.iter())
            .map(|(_, range)| start + range.start..start + range.end)
            .collect())
    }
}

/// The experts' records laid out in shards: each record at an [`ALIGNMENT`] boundary of its shard's data, its tensors at their
/// places in its layout, every gap a padding tensor; a new shard once `shard_bytes` would be passed.
fn lay_out<X: Experts>(
    catalog: &ExpertCatalog<X>,
    experts: &[ExpertKey],
    shard_bytes: u64,
) -> Result<Vec<Shard>> {
    // Every name of the catalog, chosen or not: none may take the padding's prefix, and none may repeat.
    let mut names = BTreeSet::new();
    for key in catalog.keys() {
        for name in catalog.tensors(key)? {
            if name.starts_with(PADDING) || name == METADATA {
                return Err(Error::request(CopyError::Reserved { name: name.clone() }));
            }
            if !names.insert(name.as_str()) {
                return Err(Error::request(CopyError::Duplicate { name: name.clone() }));
            }
        }
    }
    let mut shards: Vec<Shard> = Vec::new();
    let mut end: u64 = 0;
    for &key in experts {
        let layout = catalog.layout(key)?;
        let size = layout.size() as u64;
        let start = end.next_multiple_of(ALIGNMENT);
        let fits = (shards.last())
            .is_some_and(|shard| start + size <= shard_bytes || shard.records.is_empty());
        if !fits {
            shards.push(Shard {
                tensors: Vec::new(),
                records: Vec::new(),
            });
            end = 0;
        }
        let number = shards.len() - 1;
        let shard = shards.last_mut().expect("one at least");
        let start = end.next_multiple_of(ALIGNMENT);
        pad(&mut shard.tensors, number, end..start);
        let tensors = catalog.tensors(key)?.iter().zip(catalog.raw_types(key)?);
        for ((name, raw_type), part) in tensors.zip(layout.parts()) {
            let place = start + part.range.start as u64..start + part.range.end as u64;
            let at = shard.tensors.last().map_or(0, |last| last.range.end);
            pad(&mut shard.tensors, number, at..place.start);
            let tensor = laid(name, &part.desc, raw_type.as_deref(), place)?;
            shard.tensors.push(tensor);
        }
        let at = shard.tensors.last().map_or(start, |last| last.range.end);
        pad(&mut shard.tensors, number, at..start + size);
        shard.records.push((key, start..start + size));
        end = start + size;
    }
    Ok(shards)
}

/// A padding tensor over `range` of shard `shard`, if it isn't empty.
fn pad(tensors: &mut Vec<Laid>, shard: usize, range: Range<u64>) {
    if range.is_empty() {
        return;
    }
    let len = usize::try_from(range.end - range.start).expect("a gap within a shard");
    let name = format!("{PADDING}{shard}.{}", range.start);
    tensors.push(Laid::new(name, &TensorDesc::new(DType::U8, [len]), range));
}

/// Expert `key`'s record as `RecordLayout::pack` lays it out, gaps zeroed, read from `disks`.
fn canonical<X: Experts>(
    catalog: &ExpertCatalog<X>,
    disks: &Disks<X>,
    key: ExpertKey,
) -> Result<Vec<u8>> {
    let layout = catalog.layout(key)?;
    let mut record = vec![0; layout.size()];
    for (part, place) in layout.parts().enumerate() {
        disks.read_into(key, part, 0, &mut record[place.range.clone()])?;
    }
    Ok(record)
}

/// A copy, checked: its manifest, and where each expert's record is.
#[derive(Clone, Debug)]
pub struct Checked {
    /// Its manifest.
    pub manifest: Manifest,
    /// Each expert's record.
    pub records: BTreeMap<ExpertKey, Held>,
}

/// Where a record is in a copy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Held {
    /// Its shard, of the copy's [`Places::files`].
    pub file: usize,
    /// Where it starts in that file.
    pub start: u64,
}

/// Checks the copy in `dir` from its headers, against `catalog`: its manifest is whole, of a known version and codec; each
/// shard's length and header hash match it; the experts it declares are exactly those its shards hold, each whole and as
/// the catalog says, at an aligned start, and its records are those experts'. It reads no payload.
pub fn check<X: Experts>(dir: &Path, catalog: &ExpertCatalog<X>) -> Result<Checked> {
    check_with(
        dir,
        &Places::read(dir).map_err(Error::backend)?,
        manifest(dir)?,
        catalog,
    )
}

/// The same, with the copy's headers read already as `places`.
pub fn check_with<X: Experts>(
    dir: &Path,
    places: &Places,
    manifest: Manifest,
    catalog: &ExpertCatalog<X>,
) -> Result<Checked> {
    validate(dir, &manifest)?;
    check_shards(dir, places, &manifest)?;
    let mut held = BTreeMap::new();
    for key in catalog.keys() {
        let names = catalog.tensors(key)?;
        let layout = catalog.layout(key)?;
        let raw_types = catalog.raw_types(key)?;
        // One of a type without a `DType` where the catalog's has one isn't the expert's.
        let found: Vec<_> = (names.iter().zip(raw_types))
            .filter_map(|(name, raw_type)| {
                located(places, name).filter(|there| there.raw.is_none() || raw_type.is_some())
            })
            .collect();
        if found.is_empty() {
            continue;
        }
        // Its record's start: the first part's place less that part's offset in the layout; each part at the record's start plus its
        // offset, in one shard.
        let record = found[0].range.start.checked_sub(first_offset(layout));
        let laid = found.len() == names.len()
            && record.is_some_and(|record| {
                let parts = layout.parts().zip(raw_types);
                found.iter().zip(parts).all(|(place, (part, raw_type))| {
                    place.file == found[0].file
                        && place.is(&part.desc, raw_type.as_deref())
                        && record.checked_add(part.range.start as u64) == Some(place.range.start)
                })
            });
        let aligned = record.is_some_and(|record| record.is_multiple_of(manifest.alignment));
        if !(laid && aligned) {
            return Err(refused(dir, VerificationError::Layout { key }));
        }
        let held_at = Held {
            file: found[0].file,
            start: record.unwrap_or_default(),
        };
        held.insert(key, held_at);
    }
    // Records live in the experts' shards, and the other weights' shards hold no expert's tensor and no padding.
    let experts_shards: BTreeSet<&str> = manifest.shards.iter().map(|s| s.name.as_str()).collect();
    if (held.values()).any(|held| !experts_shards.contains(places.files()[held.file].as_str())) {
        return Err(refused(dir, VerificationError::RecordShard));
    }
    if let Some(model) = &manifest.model {
        weights::check(dir, catalog, places, model)?;
    }
    // Its records' encodings are those its manifest names.
    let held_keys: Vec<ExpertKey> = held.keys().copied().collect();
    if !held_keys.is_empty() && encodings(catalog, &held_keys)? != manifest.encodings {
        return Err(refused(dir, VerificationError::Encodings));
    }
    // A declared expert the catalog doesn't name, such as a layer that guesses an engine leaves off, is the copy's, not read.
    let named: BTreeSet<ExpertKey> = catalog.keys().collect();
    let declared: BTreeSet<ExpertKey> = (manifest.experts.iter())
        .map(|&[layer, expert]| ExpertKey { layer, expert })
        .filter(|key| named.contains(key))
        .collect();
    if held.keys().copied().collect::<BTreeSet<_>>() != declared {
        return Err(refused(dir, VerificationError::Experts));
    }
    Ok(Checked {
        manifest,
        records: held,
    })
}

/// The names of the tensors of experts `keys` in `catalog`.
fn expert_names<X: Experts>(
    catalog: &ExpertCatalog<X>,
    keys: impl IntoIterator<Item = ExpertKey>,
) -> Result<BTreeSet<String>> {
    let mut names = BTreeSet::new();
    for key in keys {
        names.extend(catalog.tensors(key)?.iter().cloned());
    }
    Ok(names)
}

/// Refuses origins `ours` and `theirs` if a shard both name differs between them: in length, header hash, or whole-file checksum
/// where both know one. Origins that name different shards, or none in common, agree.
pub fn agree(ours: &[Sum], theirs: &[Sum], dir: &Path) -> Result<()> {
    for our in ours {
        let Some(their) = theirs.iter().find(|their| their.name == our.name) else {
            continue;
        };
        let sums = our.sha256.as_ref().zip(their.sha256.as_ref());
        if our.len != their.len || our.header != their.header || sums.is_some_and(|(a, b)| a != b) {
            return Err(refused(
                dir,
                VerificationError::OriginFile {
                    name: our.name.clone(),
                },
            ));
        }
    }
    Ok(())
}

/// The origin a copy of `from` records: a safetensors folder's own shards, or the origin a contiguous copy records. With
/// `checksums`, every shard's whole-file checksum: read from the origin itself, or taken from a copy that holds them all.
fn origin_to_record(from: &Source, checksums: bool) -> Result<Vec<Sum>> {
    match from {
        Source::Safetensors(plain) => plain.sums(checksums),
        Source::Contiguous(copy) => {
            let mut origin = copy.origin().to_vec();
            if checksums && origin.iter().any(|sum| sum.sha256.is_none()) {
                return Err(refused(copy.dir(), VerificationError::OriginChecksums));
            }
            if !checksums {
                for sum in &mut origin {
                    sum.sha256 = None;
                }
            }
            Ok(origin)
        }
    }
}

/// Checks the shards in `dir`, whose headers are `places`, against `manifest`: those on disk, in the index and in the manifest are
/// the same, the index names each tensor's shard as the headers do, and each shard's length and header hash are the manifest's.
fn check_shards(dir: &Path, places: &Places, manifest: &Manifest) -> Result<()> {
    let names: BTreeSet<&str> = places.files().iter().map(String::as_str).collect();
    let all = || manifest.all_shards();
    let listed: BTreeSet<&str> = all().map(|s| s.name.as_str()).collect();
    let mut on_disk = BTreeSet::new();
    for entry in fs::read_dir(dir)? {
        let path = entry?.path();
        if path
            .extension()
            .is_some_and(|extension| extension == "safetensors")
        {
            let name = (path.file_name().and_then(|name| name.to_str()))
                .ok_or_else(|| refused(dir, VerificationError::FileName { path: path.clone() }))?;
            on_disk.insert(name.to_owned());
        }
    }
    if names != listed
        || listed.len() != all().count()
        || !on_disk
            .iter()
            .map(String::as_str)
            .eq(listed.iter().copied())
    {
        return Err(refused(dir, VerificationError::Shards));
    }
    let index: Index = serde_json::from_slice(&fs::read(dir.join(INDEX))?)
        .map_err(|e| refused(dir, ManifestError::Index { source: e }))?;
    let headers: BTreeMap<&str, &str> = (places.tensors())
        .map(|(name, file)| (name, places.files()[file].as_str()))
        .collect();
    if !index
        .weight_map
        .iter()
        .map(|(t, f)| (t.as_str(), f.as_str()))
        .eq(headers)
    {
        return Err(refused(dir, VerificationError::Index));
    }
    for shard in all() {
        let path = dir.join(&shard.name);
        if fs::metadata(&path)?.len() != shard.len || header_sum(&path)? != shard.header {
            return Err(refused(
                dir,
                VerificationError::Shard {
                    name: shard.name.clone(),
                },
            ));
        }
    }
    Ok(())
}

/// An index file: each tensor's shard.
#[derive(Deserialize)]
struct Index {
    weight_map: BTreeMap<String, String>,
}

/// The offset of a layout's first part: zero for every layout today.
fn first_offset<L: Layout>(layout: &RecordLayout<L>) -> u64 {
    layout
        .parts()
        .next()
        .map_or(0, |part| part.range.start as u64)
}

/// Reads the manifest in `dir`, refusing one of an unknown version or codec.
pub fn manifest(dir: &Path) -> Result<Manifest> {
    #[derive(Deserialize)]
    struct Version {
        version: u32,
    }
    let bytes = fs::read(dir.join(MANIFEST))?;
    let json = |e: serde_json::Error| refused(dir, ManifestError::Json { source: e });
    let Version { version } = serde_json::from_slice(&bytes).map_err(json)?;
    if ![VERSION, ENCODED].contains(&version) {
        return Err(refused(dir, ManifestError::Version { version }));
    }
    let manifest: Manifest = serde_json::from_slice(&bytes).map_err(json)?;
    validate(dir, &manifest)?;
    Ok(manifest)
}

/// Checks a manifest, of the copy in `dir`, as [`manifest`] does once it has read it.
fn validate(dir: &Path, manifest: &Manifest) -> Result<()> {
    let encoded = !manifest.encodings.is_empty();
    match manifest.version {
        VERSION if !encoded => {}
        ENCODED if encoded => {}
        VERSION | ENCODED => {
            return Err(refused(
                dir,
                ManifestError::Encodings {
                    version: manifest.version,
                    encodings: manifest.encodings.clone(),
                },
            ));
        }
        version => {
            return Err(refused(dir, ManifestError::Version { version }));
        }
    }
    if !manifest.encodings.is_sorted_by(|a, b| a < b) {
        return Err(refused(dir, ManifestError::Order));
    }
    if manifest.experts.is_empty() && encoded {
        return Err(refused(dir, ManifestError::Empty));
    }
    if manifest.codec != CODEC {
        return Err(refused(
            dir,
            ManifestError::Codec {
                codec: manifest.codec.clone(),
            },
        ));
    }
    let mut sources = BTreeSet::new();
    if let Some(twice) = (manifest.source.iter()).find(|shard| !sources.insert(shard.name.as_str()))
    {
        return Err(refused(
            dir,
            ManifestError::DuplicateSource {
                name: twice.name.clone(),
            },
        ));
    }
    let declared: BTreeSet<[u16; 2]> = manifest.experts.iter().copied().collect();
    if declared.len() != manifest.experts.len() {
        return Err(refused(dir, ManifestError::DuplicateExpert));
    }
    if manifest.checksummed() {
        let mut files = manifest.sums();
        let summed: BTreeSet<[u16; 2]> = (manifest.records.iter())
            .map(|record| [record.layer, record.expert])
            .collect();
        let records = summed == declared && manifest.records.len() == summed.len();
        if !records || !files.all(Option::is_some) {
            return Err(refused(dir, ManifestError::Checksums));
        }
    }
    if manifest.alignment == 0 || !manifest.alignment.is_multiple_of(8) {
        return Err(refused(
            dir,
            ManifestError::Alignment {
                alignment: manifest.alignment,
            },
        ));
    }
    Ok(())
}

/// Checks every copied record: the copy in `dir` is [`check`]ed; the source in `source`, which keeps them in one of `ways`, must be the
/// one its manifest names; each record must equal its canonical bytes read from the source, and the bytes between records must be zeros. A copy written with checksums must also match them all, the source's and its own. Without
/// checksums, a change to a tensor of the source that wasn't copied, or the same change to both, isn't seen.
///
/// Each matrix is checked as the copy shows it was written: kept, or in one of the encodings its manifest lists, by the names its
/// format gives them: whichever's tensors the copy holds, by their names, layout, descriptors and bytes. A manifest that lists none
/// keeps every matrix, and one that lists a name its format hasn't is refused. A matrix in none of them is refused.
pub fn verify<X: Experts>(
    dir: &Path,
    catalog: &Arc<ExpertCatalog<X>>,
    source: &Path,
    ways: &Ways,
) -> Result<Manifest> {
    verify_among(dir, catalog, source, ways, &listed::<X>(dir)?)
}

/// The same, each matrix kept or in one of `encodings`: whichever's tensors the copy holds, by their names, descriptors and bytes.
fn verify_among<X: Experts, E: Encoding<X::Quant>>(
    dir: &Path,
    catalog: &Arc<ExpertCatalog<X>>,
    source: &Path,
    ways: &Ways,
    encodings: &[E],
) -> Result<Manifest> {
    verify_in(dir, catalog, source, ways, &Expected::Inferred(encodings))
}

/// The encodings the manifest of the copy in `dir` lists, as format `X::Quant` names them.
fn listed<X: Experts>(dir: &Path) -> Result<Vec<<X::Quant as QuantFormat>::Encoding>> {
    (manifest(dir)?.encodings.iter())
        .map(|name| {
            X::Quant::encoding(name).map_err(|e| {
                refused(
                    dir,
                    ManifestError::Encoding {
                        name: name.clone(),
                        source: Box::new(e),
                    },
                )
            })
        })
        .collect()
}

/// The same for a copy written in `encoding` ([`write_with`]), such as one the format has no name for: its records' layouts, and each
/// record, are exactly those that encoding gives the source's records, which `catalog` lays out. A copy that can't hold its own
/// catalog, such as one of some experts alone, is checked so too.
pub fn verify_with<X: Experts, E: Encoding<X::Quant>>(
    dir: &Path,
    catalog: &Arc<ExpertCatalog<X>>,
    source: &Path,
    ways: &Ways,
    encoding: &E,
) -> Result<Manifest> {
    verify_in(dir, catalog, source, ways, &Expected::Replayed(encoding))
}

/// The same, each record as `expected` says.
fn verify_in<X: Experts, E: Encoding<X::Quant>>(
    dir: &Path,
    catalog: &Arc<ExpertCatalog<X>>,
    source: &Path,
    ways: &Ways,
    expected: &Expected<'_, E>,
) -> Result<Manifest> {
    let declared = manifest(dir)?;
    let from = Source::open(source)?;
    same_origin(dir, &declared, &from)?;
    let disks = Disks::new(Arc::clone(catalog)).kept(ways).with(from)?;
    // The copy's catalog: the experts it declares, of those `catalog` names, as the encoding lays them out.
    let named: BTreeSet<ExpertKey> = catalog.keys().collect();
    let experts: Vec<ExpertKey> = (declared.experts.iter())
        .map(|&[layer, expert]| ExpertKey { layer, expert })
        .filter(|key| named.contains(key))
        .collect();
    let threads = thread::available_parallelism().map_or(1, NonZero::get);
    let (places, files) = Places::open(dir).map_err(Error::backend)?;
    // As the copy names them, which may keep them elsewhere than the source.
    let there = housed(catalog, &found_in_copy(catalog, (&places, &declared), ways));
    let (own, catalog) = (catalog, &*there);
    let copy = Copied {
        dir,
        places: &places,
        files: &files,
        encodings: &declared.encodings,
    };
    // Each record's layout in the copy; and, inferred, how each matrix is held.
    let choices = Mutex::new(BTreeMap::new());
    let layout = |key| match expected {
        Expected::Replayed(encoding) if encoding.keeps() => {
            Ok((catalog.layout(key)?.clone(), Vec::new()))
        }
        Expected::Replayed(encoding) => encoded_record(catalog, &disks, key, *encoding),
        Expected::Inferred(encodings) => {
            let (layout, chosen) = inferred(catalog, &disks, key, &copy, encodings)?;
            lock(&choices).insert(key, chosen);
            Ok((layout, Vec::new()))
        }
    };
    let out = encoded(catalog, &experts, &layout, threads)?;
    let choices = choices.into_inner().unwrap_or_else(PoisonError::into_inner);
    let record = |key: ExpertKey| match expected {
        Expected::Replayed(encoding) => encoded_record(catalog, &disks, key, *encoding),
        Expected::Inferred(encodings) => {
            let chosen = choices.get(&key).map_or(&[][..], Vec::as_slice);
            chosen_record(catalog, &disks, key, chosen, encodings)
        }
    };
    let out = &out;
    let Checked {
        manifest,
        records: held,
    } = check_with(dir, &places, declared, out)?;
    // Every expert it declares must be one `catalog` names and it holds.
    if manifest.experts.len() != held.len() {
        return Err(refused(dir, VerificationError::Experts));
    }
    compare_shards(dir, &manifest, (&places, &held), out, &record)?;
    if let Some(model) = &manifest.model {
        weights::verify(dir, (own, ways), source, model)?;
    }
    Ok(manifest)
}

/// Compares each shard of the copy in `dir`, which `manifest` describes and `places` and `held` place: each tensor in it padding or a
/// part of a record that `out` lays out, each record against what `record` says it is, the bytes between them zeros, and, written
/// with checksums, the shard's and its records'.
fn compare_shards<X: Experts>(
    dir: &Path,
    manifest: &Manifest,
    (places, held): (&Places, &BTreeMap<ExpertKey, Held>),
    out: &ExpertCatalog<X>,
    record: &impl Fn(ExpertKey) -> Result<EncodedRecord<ExpertLayout<X>>>,
) -> Result<()> {
    let records: BTreeMap<ExpertKey, &str> = (manifest.records.iter())
        .map(|r| {
            let key = ExpertKey {
                layer: r.layer,
                expert: r.expert,
            };
            (key, r.sha256.as_str())
        })
        .collect();
    let files = places.files();
    let claimed = expert_names(out, held.keys().copied())?;
    let experts_shards: BTreeSet<&str> = manifest.shards.iter().map(|s| s.name.as_str()).collect();
    let unclaimed = (places.tensors()).find(|(name, file)| {
        experts_shards.contains(files[*file].as_str())
            && !name.starts_with(PADDING)
            && !claimed.contains(*name)
    });
    if let Some((name, file)) = unclaimed {
        return Err(refused(
            dir,
            VerificationError::Unclaimed {
                name: name.into(),
                file: files[file].clone(),
            },
        ));
    }
    let mut chunk = vec![0; CHUNK];
    for shard in &manifest.shards {
        let path = dir.join(&shard.name);
        let n = (files.iter().position(|file| *file == shard.name)).ok_or_else(|| {
            refused(
                dir,
                VerificationError::Missing {
                    name: shard.name.clone(),
                },
            )
        })?;
        let mut here: Vec<(u64, ExpertKey)> = (held.iter())
            .filter(|(_, held)| held.file == n)
            .map(|(&key, held)| (held.start, key))
            .collect();
        here.sort_unstable();
        let changed = || {
            refused(
                dir,
                VerificationError::Changed {
                    name: shard.name.clone(),
                },
            )
        };
        // Each record against the source's, the bytes around them zeros.
        let file = File::open(&path)?;
        let mut at = data_start(&path)?;
        for &(start, key) in &here {
            let (layout, record) = record(key)?;
            if layout != *out.layout(key)? {
                return Err(changed());
            }
            let end = start + record.len() as u64;
            if start < at || end > shard.len {
                return Err(changed());
            }
            if !zeros(&file, at..start, &mut chunk)? || !holds(&file, start, &record)? {
                return Err(changed());
            }
            at = end;
        }
        if !zeros(&file, at..shard.len, &mut chunk)? {
            return Err(changed());
        }
        let Some(summed) = &shard.sha256 else {
            continue;
        };
        let ranges = (here.iter())
            .map(|&(start, key)| Ok(start..start + out.layout(key)?.size() as u64))
            .collect::<Result<Vec<_>>>()?;
        let (len, sha256, sums) = hash_file(&path, &ranges)?;
        let expected = here.iter().map(|(_, key)| records.get(key).copied());
        if len != shard.len
            || sha256 != *summed
            || !sums.iter().map(|s| Some(s.as_str())).eq(expected)
        {
            return Err(changed());
        }
    }
    Ok(())
}

/// Refuses `from` unless its origin is that of the copy in `dir`, which `declared` describes, shard for shard; its whole-file
/// checksums are read only from the origin itself.
fn same_origin(dir: &Path, declared: &Manifest, from: &Source) -> Result<()> {
    let theirs = match from {
        Source::Safetensors(plain) => plain.sums(declared.checksummed())?,
        Source::Contiguous(copy) => copy.origin().to_vec(),
    };
    let names = |sums: &[Sum]| {
        sums.iter()
            .map(|sum| sum.name.clone())
            .collect::<BTreeSet<_>>()
    };
    if names(&theirs) != names(&declared.source) {
        return Err(refused(dir, VerificationError::Origin));
    }
    for listed in &declared.source {
        let their = theirs.iter().find(|sum| sum.name == listed.name);
        let same = their.is_some_and(|their| {
            their.len == listed.len
                && their.header == listed.header
                && (listed.sha256.is_none() || their.sha256 == listed.sha256)
        });
        if !same {
            return Err(refused(
                dir,
                VerificationError::Checkpoint {
                    name: listed.name.clone(),
                },
            ));
        }
    }
    Ok(())
}

/// The same, refusing a copy that isn't a whole model folder (one migrated without the model's other weights and files), or one
/// whose recorded input isn't `source`: its shards' names, lengths, header hashes and recorded checksums.
pub fn verify_model<X: Experts>(
    dir: &Path,
    catalog: &Arc<ExpertCatalog<X>>,
    source: &Path,
    ways: &Ways,
) -> Result<Manifest> {
    let Some(model) = manifest(dir)?.model else {
        return Err(not_a_model(dir));
    };
    weights::input(dir, source, &model)?;
    verify(dir, catalog, source, ways)
}

/// The same for a copy written in `encoding`, as [`verify_with`] checks one.
pub fn verify_model_with<X: Experts, E: Encoding<X::Quant>>(
    dir: &Path,
    catalog: &Arc<ExpertCatalog<X>>,
    source: &Path,
    ways: &Ways,
    encoding: &E,
) -> Result<Manifest> {
    let Some(model) = manifest(dir)?.model else {
        return Err(not_a_model(dir));
    };
    weights::input(dir, source, &model)?;
    verify_with(dir, catalog, source, ways, encoding)
}

/// Refuses the copy in `dir`, which holds the model's experts alone.
fn not_a_model(dir: &Path) -> Error {
    refused(dir, VerificationError::ExpertsOnly)
}

/// The experts of `catalog` that the folder in `dir` holds, which keeps them in one of `ways`: such as a
/// rank's current folder, for a migration of its share. A copy holds those its manifest names, in whichever encoding, which must be
/// those whose matrices its experts' shards hold. Fails if it holds none, or a copy names one the catalog hasn't.
pub fn experts_of<X: Experts>(
    catalog: &Arc<ExpertCatalog<X>>,
    dir: &Path,
    ways: &Ways,
) -> Result<Vec<ExpertKey>> {
    let held: Vec<ExpertKey> = match Source::open(dir)? {
        Source::Contiguous(copy) => {
            let (places, manifest) = (copy.places(), copy.manifest());
            check_shards(dir, places, manifest)?;
            let named: BTreeSet<[u16; 2]> = manifest.experts.iter().copied().collect();
            let declared: Vec<ExpertKey> = (catalog.keys())
                .filter(|key| named.contains(&[key.layer, key.expert]))
                .collect();
            if declared.len() != named.len() {
                return Err(refused(dir, VerificationError::Catalog));
            }

            // The experts whose matrices its experts' shards hold, as named there, whatever their tensors.
            let shards: HashSet<&str> = manifest.shards.iter().map(|s| s.name.as_str()).collect();
            let matrices: HashSet<&str> = (places.tensors())
                .filter(|(_, file)| shards.contains(places.files()[*file].as_str()))
                .filter_map(|(name, _)| X::Quant::matrix_of(name))
                .collect();
            let there = housed(catalog, &found_in_copy(catalog, (places, manifest), ways));
            let whole = |key: &ExpertKey| {
                (there.matrices(*key))
                    .is_ok_and(|names| names.iter().all(|name| matrices.contains(name.as_str())))
            };
            if !catalog.keys().filter(whole).eq(declared.iter().copied()) {
                return Err(refused(dir, VerificationError::Experts));
            }
            declared
        }
        source @ Source::Safetensors(_) => {
            let disks = Disks::new(Arc::clone(catalog)).kept(ways).with(source)?;
            catalog.keys().filter(|&key| disks.has(key)).collect()
        }
    };
    if held.is_empty() {
        return Err(Error::request(CopyError::Empty {
            path: dir.to_path_buf(),
        }));
    }
    Ok(held)
}

/// Whether `file` holds `bytes` at `start`.
fn holds(file: &File, start: u64, bytes: &[u8]) -> Result<bool> {
    let mut read = vec![0; bytes.len()];
    match file.read_exact_at(&mut read, start) {
        Ok(()) => Ok(read == bytes),
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => Ok(false),
        Err(e) => Err(e.into()),
    }
}

/// Whether `file`'s bytes over `range` are all zeros, read into `chunk` a piece at a time.
fn zeros(file: &File, range: Range<u64>, chunk: &mut [u8]) -> Result<bool> {
    let mut at = range.start;
    while at < range.end {
        let len = usize::try_from(range.end - at).map_or(chunk.len(), |left| left.min(chunk.len()));
        let read = &mut chunk[..len];
        match file.read_exact_at(read, at) {
            Ok(()) if read.iter().all(|&byte| byte == 0) => at += len as u64,
            Ok(()) => return Ok(false),
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(false),
            Err(e) => return Err(e.into()),
        }
    }
    Ok(true)
}

/// The sha256 of a safetensors file's JSON header, padding included.
fn header_sum(path: &Path) -> Result<String> {
    header_sum_of(&File::open(path)?)
}

/// The same, of a file open already.
fn header_sum_of(file: &File) -> Result<String> {
    let mut len = [0; 8];
    file.read_exact_at(&mut len, 0)?;
    let len = platform_size(u64::from_le_bytes(len))?;
    let mut header = vec![0; len];
    file.read_exact_at(&mut header, 8)?;
    Ok(hex(&Sha256::digest(&header)))
}

/// The whole-file checksum of `file`, open already, at `path`.
pub fn checksum_of(file: &File, path: &Path) -> Result<String> {
    let (_, sha256, _) = hash_open(file, path, &[])?;
    Ok(sha256)
}

/// The origin of the safetensors `files`, open already and named `names`: each one's name, length and header hash.
pub fn origin_of_files(names: &[String], files: &[File]) -> Result<Vec<Sum>> {
    (names.iter().zip(files))
        .map(|(name, file)| {
            Ok(Sum {
                name: name.clone(),
                len: file.metadata()?.len(),
                header: header_sum_of(file)?,
                sha256: None,
            })
        })
        .collect()
}

/// Where a safetensors file's data starts.
fn data_start(path: &Path) -> Result<u64> {
    let mut len = [0; 8];
    File::open(path)?.read_exact(&mut len)?;
    Ok(8 + u64::from_le_bytes(len))
}

/// Reads the file at `path` once, in order: its length, its sha256, and that of each of `ranges`, which must be in order and
/// apart.
fn hash_file(path: &Path, ranges: &[Range<u64>]) -> Result<(u64, String, Vec<String>)> {
    hash_open(&File::open(path)?, path, ranges)
}

/// The same, of a file open already, read from its start at offsets of its own, so that its descriptor's position is never used.
fn hash_open(
    file: &File,
    path: &Path,
    ranges: &[Range<u64>],
) -> Result<(u64, String, Vec<String>)> {
    let mut whole = Sha256::new();
    let mut parts: Vec<Sha256> = ranges.iter().map(|_| Sha256::new()).collect();
    let mut chunk = vec![0; CHUNK];
    let mut at = 0u64;
    loop {
        let n = match file.read_at(&mut chunk, at) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e.into()),
        };
        let bytes = &chunk[..n];
        whole.update(bytes);
        let here = at..at + n as u64;
        for (range, part) in ranges.iter().zip(&mut parts) {
            let (from, to) = (range.start.max(here.start), range.end.min(here.end));
            if from < to {
                #[expect(clippy::cast_possible_truncation, reason = "within the chunk")]
                part.update(&bytes[(from - at) as usize..(to - at) as usize]);
            }
        }
        at += n as u64;
    }
    if ranges.last().is_some_and(|last| last.end > at) {
        return Err(Error::mismatch(CopyError::Truncated {
            path: path.to_path_buf(),
            bytes: at,
        }));
    }
    let parts = parts
        .into_iter()
        .map(|part| hex(&part.finalize()))
        .collect();
    Ok((at, hex(&whole.finalize()), parts))
}

/// Attaches the directory to an invalid manifest or failed verification.
fn refused(dir: &Path, cause: impl std::error::Error + Send + Sync + 'static) -> Error {
    Error::request(InvalidCopy {
        dir: dir.into(),
        source: Cause::new(cause),
    })
}

/// Converts a file length or offset difference to an addressable byte count.
fn platform_size(bytes: u64) -> Result<usize> {
    usize::try_from(bytes).map_err(|source| Error::mismatch(CopyError::Overflow { bytes, source }))
}
