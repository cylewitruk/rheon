//! Qwen3.5 with experts: layers of gated delta attention, and every fourth of attention over all rows, each followed by routed experts
//! and a shared one. A `Decoder` of `rheon-decoder`. The model names no backend and no weight format.

#![forbid(unsafe_code)]

#[cfg(feature = "chat")]
pub mod chat;
mod config;
mod model;

pub use config::{Config, LayerKind};
pub use model::{
    Experts, FullAttention, Qwen35, Qwen35Model, Route, Shared, catalog, catalog_of, delta,
    delta_layer, expert, expert_names_of, gated_attention, load, names, route_of, router,
    router_values, shared, stacks, stored,
};
