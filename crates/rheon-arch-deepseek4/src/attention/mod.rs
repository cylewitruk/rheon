//! DeepSeek-V4.1's attention: a window of recent rows read beside compressed entries that an index picks.

mod index;
mod mixer;
mod output;
mod write;

pub use index::{CandidateParams, IndexOps, IndexParams, IndexWeights, Picked, candidates, picks};
pub use mixer::{Candidates, Sparse, SparseOps, SparseParams, SparseState, SparseWeights};
pub use output::{Groups, OutputParams, OutputWeights, output};
pub use write::{
    SourceWeights, WindowWeights, WriteOps, WriteParams, compress_pooled, compress_rows,
    fp4_entries, fp4_keys, fp8_rows, window,
};
