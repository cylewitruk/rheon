//! DeepSeek-V4.1's attention: a window of recent rows read beside compressed entries that an index picks.
//!
//! Every layer keeps its own window: each row's `RMSNorm(wkv · x)`, its last channels turned at the row's place, then all of it rounded
//! to FP8 in blocks; one head that is both the key and the value of every query head. Some layers read the window alone. The others
//! read entries too, each the gated pool of a group of rows, or at a ratio of one a row's `RMSNorm(wkv · x)` with no gate, and each
//! such layer takes one of these parts, as [`Config`](crate::Config) reads them from the checkpoint's settings:
//!
//! | A layer | Writes | Reads of earlier layers |
//! | ---- | ---- | ---- |
//! | That is a source | Entries and their index keys, and picks of them | |
//! | With an index alone | Picks | The last source's entries and keys |
//! | Without either | | The last source's entries, and the last index's picks |
//!
//! One layer with an index may also keep candidate blocks of entries, which the indices after it pick inside. Entries and keys are
//! states that layers share; picks and candidates are values of the step.
//!
//! A row reads its window, then its picked entries, in one softmax with a sink. The slots of each are its picks' width, whatever
//! the row holds, its picks first. The authors' code lays them out by how it was run: a prompt's window is as wide as the prompt
//! if that is shorter, and a decoded row whose window isn't full lists its empty slots first. So until a window is full, a pick
//! may be weighed in another block of 64 than theirs, and its weight round otherwise.

mod index;
mod mixer;
mod output;
mod write;

pub use index::{
    CandidateParams, IndexError, IndexOps, IndexParams, IndexWeights, Picked, candidates, picks,
};
pub use mixer::{
    AttentionError, Candidates, Sparse, SparseOps, SparseParams, SparseState, SparseWeights,
};
pub use output::{Groups, OutputParams, OutputWeights, output};
pub use write::{
    SourceWeights, WindowWeights, WriteError, WriteOps, WriteParams, compress_pooled,
    compress_rows, fp4_entries, fp4_keys, fp8_rows, window,
};
