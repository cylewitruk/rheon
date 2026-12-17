//! Qwen3.5 with experts: layers of gated delta attention, and every fourth of attention over all rows, each followed by routed experts
//! and a shared one. A spec of `rheon-decoder`'s pieces ([`spec`]), built by [`load`], or by the builder ([`family`]). The model names
//! no backend and no weight format.

#![forbid(unsafe_code)]

pub mod chat;
mod config;
pub mod family;
mod model;
mod spec;

pub use config::{Config, LayerKind};
pub use model::{
    Experts, FullAttention, Mixer, Route, delta, expert_names_of, names, route_of, router, shared,
    stacks,
};
pub use spec::{Qwen35, Qwen35Choices, catalog, load, spec};
