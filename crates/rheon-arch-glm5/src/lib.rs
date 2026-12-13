//! GLM-5: hyper-connected layers of delta or sparse latent attention, then a dense layer or a mixture of experts.
//!
//! Every layer has two sublayers, each with its own hyper-connection: `2 · layer` is attention, `2 · layer + 1` is the
//! feed-forward layer or the experts. The model names no backend and no weight format; on Unix, [`family`] is the model as a family
//! of rheon's builder, with weights in MLX's affine format.

#![forbid(unsafe_code)]

pub mod chat;
mod config;
#[cfg(unix)]
pub mod family;
mod limits;
mod model;
mod state;
#[cfg(any(test, feature = "testing"))]
pub mod testing;

pub use config::{AttentionKind, Config, FeedForwardKind};
pub use limits::{Choices, Coverage, ExpertLimits, ProductLimits};
pub use model::{
    Glm5, Glm5Terms, GlmExperts, GlmRoute, HostRouter, Parts, Preset, catalog, expert_names,
    routers,
};
pub use rheon_layers::moe::{RouteBoundary, RoutedBlock};
pub use state::{Decided, LatentView, LayerView, State, StateCheckpoint, WaitingView};
