//! GLM-5: hyper-connected layers of delta or sparse latent attention, then a dense layer or a mixture of experts.
//!
//! Every layer has two sublayers, each with its own hyper-connection: `2 · layer` is attention, `2 · layer + 1` is the
//! feed-forward layer or the experts. The model names no backend and no weight format; on Unix, [`family`] is the model for
//! rheon's builder.

#![forbid(unsafe_code)]

pub mod chat;
mod choices;
mod config;
#[cfg(unix)]
pub mod family;
mod glm;
pub mod mixers;
mod model;
pub mod spec;
#[cfg(any(test, feature = "testing"))]
pub mod testing;

pub use choices::Choices;
pub use config::{AttentionKind, Config, ConfigError, FeedForwardKind};
pub use glm::{Glm, Kept, LayerState, LayoutError, State, StateCheckpoint, StateParams};
pub use mixers::{DeltaSpec, LatentSpec};
pub use model::{
    Checkpoint, Glm5, Glm5Ops, GlmExperts, GlmRoute, GlmRouted, HOME, HostRouter, LoadError, Parts,
    Preset, catalog, expert_names, load, load_routed, routers,
};
pub use rheon_layers::moe::{RouteBoundary, RoutedBlock};
