//! Qwen3.5 with experts: layers of gated delta attention, and every fourth of attention over all rows, each followed by routed experts
//! and a shared one. A spec of `rheon-decoder`'s pieces ([`spec`]), built by [`load`], or, on Unix, by the builder ([`family`]). The model names
//! no backend and no weight format.

#![forbid(unsafe_code)]

pub mod chat;
mod config;
#[cfg(unix)]
pub mod family;
mod model;
mod spec;

pub use config::{Config, ConfigError, LayerKind};
pub use model::{
    EmbeddingError, Experts, FullAttention, Route, TokenMixer, delta, names, shared, stacks,
};
pub use spec::{Qwen35, Qwen35Choices, catalog, experts, load, routes, spec};
