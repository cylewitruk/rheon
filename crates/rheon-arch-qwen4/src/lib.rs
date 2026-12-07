//! Qwen4: layers of gated delta attention, and every fourth of attention over the rows an index picks, between four streams mixed by
//! weights of their own; n-gram embeddings before some layers; routed experts and a shared one (`qwen4_moe`, `qwen4_exp`), or a dense
//! feed-forward layer (`qwen4`). A `Decoder` of `rheon-decoder`. The model names no backend and no weight format.

#![forbid(unsafe_code)]

#[cfg(feature = "chat")]
pub mod chat;
mod config;
mod hash;
mod model;

#[cfg(unix)]
pub use config::TablesOnDisk;
pub use config::{Config, FeedKind, LayerKind, NGramSettings};
pub use hash::hash;
pub use model::{
    IndexedAttention, Mixer, Qwen4, Qwen4Dense, Qwen4Moe, Qwen4Ops, Qwen4Plain, catalog,
    expert_names, load, load_dense, load_routed, routers, stacks, stored,
};
pub use rheon_arch_qwen35::{Experts, names, stacks as mlx_stacks};
