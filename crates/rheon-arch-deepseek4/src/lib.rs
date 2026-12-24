//! DeepSeek-V4.1 on the decoder: its settings, its model, which is its spec of them ([`spec`]), its own pieces, and its token map.
//!
//! What is right is the authors' code, `inference/model.py`, `engram.py` and `kernel.py` of
//! `deepseek-ai/DeepSeek-V4.1-Flash-1017` at `08c8657f02291e11b6f6b63e0e16014f8e748518`, which the fixtures run. It is the text
//! model alone: not the checkpoint's vision encoder, nor its layers that guess a block of tokens.
//!
//! A layer is an attention of its own ([`Sparse`]), then routed experts whose picks weigh their activations and one shared
//! expert, added in one `f32` sum; the n-gram parts ([`NGrams`]) come before some layers, between sublayers. Several streams join
//! them by the previous sublayer's `pre` ([`hyper`]), and the head's logits are `f32`. On Unix, [`family`] is the model for the
//! builder.

#![forbid(unsafe_code)]

mod attention;
mod config;
#[cfg(unix)]
pub mod family;
mod ngrams;
mod numpy;
mod spec;
#[cfg(any(test, feature = "testing"))]
pub mod testing;
mod tokens;

pub use attention::{
    AttentionError, CandidateParams, Candidates, Groups, IndexError, IndexOps, IndexParams,
    IndexWeights, OutputParams, OutputWeights, Picked, SourceWeights, Sparse, SparseOps,
    SparseParams, SparseState, SparseWeights, WindowWeights, WriteError, WriteOps, WriteParams,
    candidates, compress_pooled, compress_rows, fp4_entries, fp4_keys, fp8_rows, output, picks,
    window,
};
pub use config::{Config, ConfigError, ExpertSettings, Layer, NGramSettings, Rotation};
pub use ngrams::{NGramError, NGrams, NGramsParams, NGramsWeights};
pub use spec::{
    CANDIDATES, DeepSeek, DeepSeekChoices, DeepSeekOps, Experts, HOME, NGramsSpec, Route,
    SparseSpec, SparseWidths, SpecError, catalog, entries_name, hyper, picks_name, records, spec,
};
pub use tokens::{HashSettings, TokenMapError, hash, token_map};
