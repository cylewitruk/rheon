//! Errors reading, validating and publishing safetensors files.

use std::{ffi::NulError, io, path::PathBuf};

/// A safetensors operation.
pub type Result<T> = std::result::Result<T, Error>;

/// A checkpoint operation failed.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// An underlying stream failed.
    #[error("{0}")]
    Io(#[from] io::Error),
    /// A file could not be read or decoded.
    #[error("{path:?}: {source}")]
    File {
        /// Path of the affected file or directory.
        path: PathBuf,
        /// Original failure.
        source: Box<Error>,
    },
    /// A file could not be written.
    #[error("writing {path:?}: {source}")]
    Write {
        /// Path of the affected file or directory.
        path: PathBuf,
        /// Original failure.
        source: Box<Error>,
    },
    /// The file header is invalid.
    #[error("{0}")]
    Header(#[from] HeaderError),
    /// A tensor does not fit the file.
    #[error("{0}")]
    Tensor(#[from] TensorError),
    /// The checkpoint index and its shards disagree.
    #[error("{0}")]
    Index(#[from] IndexError),
    /// A file or directory could not be published.
    #[error("{0}")]
    Publish(#[from] PublishError),
    /// The streamed payload does not match its header.
    #[error("{0}")]
    Stream(#[from] StreamError),
}

/// A malformed or unrepresentable file header.
#[derive(Debug, thiserror::Error)]
pub enum HeaderError {
    /// JSON parsing failed.
    #[error("bad JSON: {0}")]
    Json(#[source] serde_json::Error),
    /// The header length field is truncated.
    #[error("safetensors file is shorter than its header length")]
    Short,
    /// The declared header exceeds the format limit.
    #[error("header would take {0} bytes, more than the format's limit")]
    TooLarge(u64),
    /// The file ends inside the header.
    #[error("safetensors header runs past the end of the file")]
    PastEnd,
    /// A header must begin with an object.
    #[error("safetensors header doesn't start with {{")]
    Start,
    /// File length exceeds the address space.
    #[error("safetensors file is too large")]
    FileSize(#[source] std::num::TryFromIntError),
    /// The requested alignment is invalid.
    #[error("data aligned to {0} bytes, not a multiple of 8")]
    Alignment(u64),
    /// A name is reserved or repeated.
    #[error("tensor name {0} is reserved or repeated")]
    Name(String),
    /// There are bytes after the last tensor.
    #[error("safetensors data runs past its last tensor")]
    TrailingData,
}

/// A named tensor is missing or malformed.
#[derive(Debug, thiserror::Error)]
pub enum TensorError {
    /// An expected tensor is absent.
    #[error("missing tensor {0}")]
    Missing(String),
    /// The native tensor file cannot hold this encoding.
    #[error("tensor {0} of a type rheon has none for")]
    Raw(String),
    /// The native tensor store refused the tensor.
    #[error("tensor {name}: {source}")]
    Insert {
        /// Tensor name.
        name: String,
        /// Tensor store failure.
        source: rheon_core::Error,
    },
    /// The file uses an unsupported element type.
    #[error("tensor {name}: unsupported dtype {dtype}")]
    Dtype {
        /// Tensor name.
        name: String,
        /// On-disk element type.
        dtype: String,
    },
    /// The byte offsets are outside the payload.
    #[error("tensor {name}: offsets {start}..{end} fall outside {bytes} bytes of data")]
    Range {
        /// Tensor name.
        name: String,
        /// Start offset.
        start: usize,
        /// End offset.
        end: usize,
        /// Payload length.
        bytes: usize,
    },
    /// The byte length disagrees with the shape or cannot be represented.
    #[error("tensor {name}: {} bytes for {shape:?} of {dtype}, expected {}", byte_count(*.bytes), byte_count(*.expected))]
    Dimensions {
        /// Tensor name.
        name: String,
        /// On-disk element type.
        dtype: String,
        /// Declared dimensions.
        shape: Vec<usize>,
        /// Actual length, if representable.
        bytes: Option<usize>,
        /// Required length, if representable.
        expected: Option<usize>,
    },
    /// The next tensor does not follow its predecessor.
    #[error("{name} starts at {start}, not at {end}")]
    Start {
        /// Tensor name.
        name: String,
        /// Supplied start.
        start: u64,
        /// Expected start.
        end: u64,
    },
    /// A tensor overlaps its predecessor.
    #[error("tensor {0} overlaps another tensor")]
    Overlap(String),
    /// There is a gap in the payload.
    #[error("tensor {0} follows a gap")]
    Gap(String),
}

/// Invalid checkpoint shard mapping.
#[derive(Debug, thiserror::Error)]
pub enum IndexError {
    /// The index is malformed.
    #[error("bad JSON: {0}")]
    Json(#[source] serde_json::Error),
    /// Multiple shards contain a tensor.
    #[error("tensor {name} is in both {first} and {second}")]
    Duplicate {
        /// Tensor name.
        name: String,
        /// First shard.
        first: String,
        /// Second shard.
        second: String,
    },
    /// A shard lacks a tensor from its index.
    #[error("model.safetensors.index.json puts {name} in {file}, but it isn't there")]
    Missing {
        /// Tensor name.
        name: String,
        /// Expected shard.
        file: String,
    },
    /// An index entry is not a file name.
    #[error("model.safetensors.index.json: {0} isn't a plain file name")]
    Shard(String),
}

/// A streaming write cannot complete.
#[derive(Debug, thiserror::Error)]
pub enum StreamError {
    /// An earlier write failed.
    #[error("an earlier write failed")]
    Failed,
    /// A write would exceed the announced size.
    #[error("{written} bytes of data, more than the {expected} the header names")]
    Excess {
        /// Resulting size.
        written: u64,
        /// Declared size.
        expected: u64,
    },
    /// A stream ended short.
    #[error("{written} bytes of data written, of {expected}")]
    Incomplete {
        /// Written bytes.
        written: u64,
        /// Declared size.
        expected: u64,
    },
}

/// Staging and publication failures.
#[derive(Debug, thiserror::Error)]
pub enum PublishError {
    /// The path does not name a file.
    #[error("{0:?} names no file")]
    FileName(PathBuf),
    /// The path does not name a directory.
    #[error("{0:?} names no folder")]
    DirectoryName(PathBuf),
    /// The OS cannot represent this path.
    #[error("{0}")]
    Path(#[source] NulError),
    /// The staging lock belongs to another tool.
    #[error("the lock file for {0:?} isn't this tool's")]
    Foreign(PathBuf),
    /// The destination already exists.
    #[error("{0:?} exists already")]
    Exists(PathBuf),
    /// The source is inside a stale staging directory.
    #[error("the checkpoint {0:?} is in a staging folder left behind")]
    Inside(PathBuf),
    /// The platform lacks exclusive rename.
    #[error("no rename that refuses to replace {0:?} here")]
    Unsupported(PathBuf),
    /// Could not create a staging file.
    #[error("staging {path:?}: {source}")]
    Stage {
        /// Path of the affected file or directory.
        path: PathBuf,
        /// Underlying I/O failure.
        source: io::Error,
    },
    /// The rename succeeded but the directory sync failed.
    #[error("{path:?} is published, but syncing its folder failed: {source}")]
    Sync {
        /// Path of the affected file or directory.
        path: PathBuf,
        /// Underlying I/O failure.
        source: io::Error,
    },
    /// Clearing the staging record failed after publication.
    #[error("{path:?} is published, but clearing its lock file record failed: {source}")]
    Clear {
        /// Path of the affected file or directory.
        path: PathBuf,
        /// Original failure.
        source: Box<Error>,
    },
}

/// A byte count from the file or a computation that overflowed.
fn byte_count(bytes: Option<usize>) -> String {
    bytes.map_or_else(|| "unrepresentable".into(), |n| n.to_string())
}
