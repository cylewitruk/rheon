//! Qwen4: layers of gated delta attention, and every fourth of attention over the rows an index picks, between four streams mixed by
//! weights of their own; n-gram embeddings before some layers; routed experts and a shared one (`qwen4_moe`, `qwen4_exp`), or a dense
//! feed-forward layer (`qwen4`). Each is a spec of `rheon-decoder`'s pieces ([`spec`]), one function of its config for both. The model
//! names no backend and no weight format; on Unix, [`family`] is its models for rheon's builder, with experts and dense.

#![forbid(unsafe_code)]

pub mod chat;
mod config;
#[cfg(unix)]
pub mod family;
mod hash;
mod model;
mod spec;
#[cfg(any(test, feature = "testing"))]
pub mod testing;

pub use config::{Config, ConfigError, FeedKind, LayerKind, NGramSettings};
pub use hash::{HashError, hash};
pub use model::{IndexedAttention, TokenMixer, of_guess, stacks};
pub use rheon_arch_qwen35::{Experts, names, stacks as mlx_stacks};
pub use spec::{
    DenseChoices, Follows, Qwen4, Qwen4Choices, Qwen4Plain, Route, SpecError, WithExperts, catalog,
    records, spec,
};
