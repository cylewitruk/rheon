//! rheon: a modular, statically dispatched LLM inference engine.
//!
//! [`rheon_core`] is re-exported at the root, and the engine's pieces as modules: [`layers`], [`decoder`], [`mixers`], [`states`],
//! [`elsewhere`],
//! [`experts_store`], [`experts_ssd`], [`predict`], [`parallel_expert`], [`safetensors`], [`sched_single`],
//! [`sample`], [`transport`], [`tokens`] and [`chat`]. [`ranks`] puts a rank together from them, alone or over links, and [`timed`]
//! times an engine's decoding. The builder ([`Engine`], [`builder`]) puts them together for a model, and `migrate` copies a model's
//! folder; both on Unix. A family is a crate of its own that depends on this one and implements the builder's contracts for its
//! models ([`family`]); `builder::detect` tells which of a list of models a folder is. In [`cluster`] hosts describe
//! themselves, their devices, one of which an engine is built on, and what they are connected to; nothing builds an engine over several yet.
//!
//! A feature is named for the crate it brings:
//!
//! | Feature | Module | Crate |
//! | ---- | ---- | ---- |
//! | `backend-cpu` | [`cpu`] | `rheon-backend-cpu`, whose `Cpu` drives a host's cores |
//! | `backend-metal` | [`metal`] (macOS) | `rheon-backend-metal`, whose `Metal` drives the GPU |
//! | `backend-cuda` | [`cuda`] | `rheon-backend-cuda`, whose `Cuda` drives a GPU |
//! | `backend-vulkan` | `vulkan` (Linux) | `rheon-backend-vulkan`, whose `Vulkan` drives a GPU for inference and affine expert serving |
//! | `quant-mlx` | [`quant_mlx`] | `rheon-quant-mlx`, on each backend that is there |
//! | `quant-fp` | [`quant_fp`] | `rheon-quant-fp`, on each backend that is there |
//! | `testing` | `testing` (Unix) | A made-up family that belongs to none, for tests of what builds and runs any model, on any backend |

#![forbid(unsafe_code)]

pub use rheon_core::*;

#[cfg(unix)]
pub mod builder;
#[cfg(unix)]
pub mod migrate;
pub mod ranks;
#[cfg(all(unix, any(test, feature = "testing")))]
pub mod testing;
pub mod timed;
#[cfg(unix)]
pub use builder::{Engine, family};

#[cfg(feature = "backend-cpu")]
pub use rheon_backend_cpu as cpu;
#[cfg(feature = "backend-cuda")]
pub use rheon_backend_cuda as cuda;
#[cfg(all(feature = "backend-metal", target_os = "macos"))]
pub use rheon_backend_metal as metal;
#[cfg(all(feature = "backend-vulkan", target_os = "linux"))]
pub use rheon_backend_vulkan as vulkan;
pub use rheon_chat as chat;
pub use rheon_cluster as cluster;
pub use rheon_decoder as decoder;
pub use rheon_elsewhere as elsewhere;
pub use rheon_experts as experts_store;
pub use rheon_experts_ssd as experts_ssd;
pub use rheon_layers as layers;
pub use rheon_mixers as mixers;
pub use rheon_parallel_expert as parallel_expert;
pub use rheon_predict as predict;
#[cfg(feature = "quant-fp")]
pub use rheon_quant_fp as quant_fp;
#[cfg(feature = "quant-mlx")]
pub use rheon_quant_mlx as quant_mlx;
pub use rheon_sample as sample;
pub use rheon_sched_single as sched_single;
pub use rheon_states as states;
pub use rheon_tokens as tokens;
#[cfg(feature = "training")]
pub use rheon_train as train;
#[cfg(feature = "training")]
pub use rheon_train_experts as train_experts;
pub use rheon_transport as transport;
pub use rheon_weights_safetensors as safetensors;
