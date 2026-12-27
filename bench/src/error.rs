//! Failures generating benchmark inputs, executing a sample or checking the output.

#[cfg(target_os = "macos")]
use crate::IndexArm;
use crate::{Sizes, Stored, copies, latent, projection, read, weighted};
#[cfg(target_os = "macos")]
use rheon_backend_metal::Form;
use rheon_core::DType;
use std::{io, path::PathBuf};

/// An operation of a benchmark program.
pub type Result<T, E = Error> = std::result::Result<T, E>;

/// A failure of a benchmark program.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// Invalid case or tensors.
    #[error("{0}")]
    Case(#[from] CaseError),
    /// Invalid table layout.
    #[error("{0}")]
    Table(#[from] TableError),
    /// Execution or verification failed.
    #[error("{0}")]
    Run(#[from] RunError),
    /// Engine execution failed.
    #[error("{0}")]
    Component(#[from] rheon_core::Error),
    /// A weights file failed.
    #[error("{0}")]
    Weights(#[from] rheon_weights_safetensors::Error),
    /// The benchmark protocol failed.
    #[error("{0}")]
    Harness(#[from] rheon_bench::Error),
    /// Stream I/O failed.
    #[error("{0}")]
    Io(#[from] io::Error),
    /// The case or inputs could not be decoded.
    #[error("{0}")]
    Json(#[from] serde_json::Error),
    /// Keeping the device awake failed.
    #[error("the GPU wasn't kept awake: {0}")]
    Awake(#[source] std::sync::Arc<rheon_core::Error>),
    /// Quantization parameters are invalid.
    #[error("{0}")]
    Quantization(#[from] rheon_quant_mlx::ParamsError),
}

/// Invalid parameters or inputs for a benchmark case.
#[derive(Debug, thiserror::Error)]
pub enum CaseError {
    /// The benchmark engine handles a different case kind.
    #[error("this engine runs {0}, not {1}")]
    Engine(&'static str, String),
    /// An arithmetic choice the engine does not implement.
    #[error("no {0}")]
    Arithmetic(String),
    /// Grouped products require packed storage.
    #[cfg(target_os = "macos")]
    #[error("grouped products in form {0:?}")]
    Grouped(Form),
    /// Tree reads do not support block weighting.
    #[error("weights in blocks, as a tree")]
    Tree,
    /// The selected index implementation cannot run this operation.
    #[cfg(target_os = "macos")]
    #[error("{0:?} of {1:?}")]
    Piece(IndexArm, weighted::Piece),
    /// Input folder is missing.
    #[error("no inputs")]
    Inputs,
    /// Sample count is missing.
    #[error("no number of samples")]
    Samples,
    /// Unknown case kind.
    #[error("no kind {0}")]
    Kind(String),
    /// An input is missing.
    #[error("no {0} in the inputs")]
    Tensor(String),
    /// Unsupported element type.
    #[error("values of type {0:?}")]
    Type(DType),
    /// Parameter shapes disagree.
    #[error("expert {0} is not as the case says")]
    Expert(u32),
    /// Incorrect pick dimensions.
    #[error("picks that aren't by sample, row and place")]
    Picks,
    /// Invalid activation limit.
    #[error("no limit of {0:?}")]
    Clamp(Option<f32>),
    /// Unsupported weight layout.
    #[error("{0:?} cannot be stored as {1:?}")]
    Storage(Sizes, Stored),
    /// Invalid pick count.
    #[error("no picks of {0:?}")]
    Routing(Sizes),
    /// Invalid verification limit.
    #[error("{0} isn't a limit")]
    Limit(f64),
    /// Invalid projected tensor dimensions.
    #[error("dense projection of {0:?}")]
    Projection(Box<projection::Case>),
    /// Invalid copy layout.
    #[error("row copies of {0:?}")]
    Copies(Box<copies::Case>),
    /// Invalid latent layer.
    #[error("a latent layer of {0:?}")]
    Latent(Box<latent::Case>),
    /// Invalid read layout.
    #[error("a read of {0:?}")]
    Read(Box<read::Case>),
    /// Invalid weighted index.
    #[error("a weighted index of {0:?}")]
    Weighted(Box<weighted::Case>),
    /// Index exceeds the encoding.
    #[error("place {0} past u32")]
    Place(usize),
    /// Held rows occupy all available space.
    #[error("no room behind the held rows")]
    Held,
    /// Index missing.
    #[error("a layer without an index")]
    Index,
    /// Step lacks rows.
    #[error("a step of no rows")]
    Empty,
    /// Invalid batching.
    #[error("a step of several rows of several sequences")]
    Batch,
    /// Stream count missing.
    #[error("no streams")]
    Streams,
    /// Unsupported mix.
    #[error("a gated mix")]
    Gated,
    /// The selected launches cannot be timed separately.
    #[error("these launches must be timed together")]
    Timing,
}

/// A benchmark could not produce or verify a sample.
#[derive(Debug, thiserror::Error)]
pub enum RunError {
    /// An expert index cannot be represented.
    #[error("expert ID out of range: {0}")]
    Expert(#[from] std::num::TryFromIntError),
    /// The timed part performed an unexpected read.
    #[error("a load while timing")]
    Load,
    /// The engine has no prepared case.
    #[error("not ready")]
    NotReady,
    /// Output no longer available.
    #[error("sample {0} wasn't the last")]
    Stale(usize),
    /// Unknown sample.
    #[error("no sample {0}")]
    Sample(usize),
    /// Reader disconnected.
    #[error("a reader is gone")]
    Reader,
    /// A required output was missing.
    #[error("no {1} in output {0}")]
    Missing(usize, String),
    /// No finite output.
    #[error("sample {0} has no finite answer")]
    NonFinite(usize),
    /// Output length differs from expected.
    #[error("{0} values for {1}")]
    Count(usize, usize),
    /// Output file has no parent.
    #[error("{0:?} isn't kept")]
    Kept(PathBuf),
    /// Unknown engine directory.
    #[error("{0:?} isn't an engine's")]
    Owner(PathBuf),
}

/// A table file or its layout is invalid.
#[derive(Debug, thiserror::Error)]
pub enum TableError {
    /// Header length invalid.
    #[error("{0:?}: a header of {1} bytes")]
    Header(PathBuf, u64),
    /// Tensor storage is inconsistent.
    #[error("{path:?}: {name}, {shape:?} of {dtype}, is at {offsets:?}")]
    Range {
        /// Tensor file.
        path: PathBuf,
        /// Tensor name.
        name: String,
        /// Dimensions.
        shape: Box<[usize]>,
        /// Element type.
        dtype: Box<str>,
        /// Start and end offsets.
        offsets: [u64; 2],
    },
    /// Length does not fit in memory.
    #[error("{0} bytes past usize")]
    Size(u64),
    /// Unsupported tensor type.
    #[error("a tensor of {0}")]
    Type(String),
    /// Missing tensor.
    #[error("no {1} in {0:?}")]
    Missing(PathBuf, String),
    /// Shard dimensions or type differ.
    #[error("shard {0} is {1} {2:?}, unlike shard 0")]
    Shard(usize, String, Vec<usize>),
    /// Wrong rank.
    #[error("expected shards of 2 dimensions")]
    Dimensions,
    /// The rows have no elements.
    #[error("shards of rows of no values")]
    Width,
    /// Not a row of indices.
    #[error("{0} is {1:?} of {2}, not a row of I64")]
    Row(String, Vec<usize>, String),
    /// An offset or size is invalid.
    #[error("{0} has an invalid index")]
    Index(String),
    /// Sizes and offsets differ in length.
    #[error("tables at {0:?} of {1:?} rows")]
    Lengths(Vec<usize>, Vec<usize>),
    /// Table exceeds capacity.
    #[error("a table at {0:?} of {1} rows")]
    Bounds((usize, usize), usize),
}
