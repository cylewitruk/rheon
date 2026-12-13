//! DeepSeek-V4.1 on the decoder: its settings, the names of its tensors, its token map and n-grams, and its choices.

#![forbid(unsafe_code)]

mod attention;
mod config;
mod model;
mod ngrams;
mod numpy;
mod tokens;

pub use attention::{
    CandidateParams, Candidates, Groups, IndexOps, IndexParams, IndexWeights, OutputParams,
    OutputWeights, Picked, SourceWeights, Sparse, SparseOps, SparseParams, SparseState,
    SparseWeights, WindowWeights, WriteOps, WriteParams, candidates, compress_pooled,
    compress_rows, fp4_entries, fp4_keys, fp8_rows, output, picks, window,
};
pub use config::{Config, ExpertSettings, Layer, NGramSettings, Rotation};
pub use model::{
    DeepSeek, DeepSeek4, DeepSeekOps, Experts, HostRouter, Route, attention, catalog, expert_names,
    hyper, load, routers, uses,
};
pub use ngrams::{NGrams, NGramsParams, NGramsWeights};
pub use tokens::{HashSettings, hash, token_map};
