//! rheon: a modular, statically dispatched LLM inference engine.
//!
//! [`rheon_core`] is re-exported at the root, and the engine's pieces as modules: [`layers`], [`decoder`], [`mixers`], [`states`],
//! [`experts_store`], [`experts_ssd`], [`settings`], [`safetensors`], [`sched_single`], [`sample`], [`transport`], [`tokens`] and
//! [`chat`]. [`ranks`] puts a rank together from them, alone or over links, and [`timed`] times an engine's decoding. The builder
//! ([`Engine`], [`builder`]) puts them together for a family, which implements its contracts ([`family`]), and `migrate` copies a
//! model's folder; both on Unix.
//!
//! A feature is named for the crate it brings:
//!
//! | Feature | Module | Crate |
//! | ---- | ---- | ---- |
//! | `backend-cpu` | [`cpu`] | `rheon-backend-cpu`, prepared by the builder |
//! | `backend-metal` | [`metal`], `builder::metal` (macOS) | `rheon-backend-metal`, prepared by the builder |
//! | `backend-cuda` | [`cuda`] | `rheon-backend-cuda`, prepared by the builder |
//! | `quant-mlx` | [`quant_mlx`] | `rheon-quant-mlx`, on each backend that is there |
//! | `quant-fp` | [`quant_fp`] | `rheon-quant-fp`, on each backend that is there |
//! | `transport-apple-rdma` | [`transport_jaccl`], `builder::metal::connect` (macOS) | `rheon-transport-jaccl`: the link between Apple hosts over Thunderbolt RDMA, for ranks on Metal; brings `backend-metal` |
//! | `glm5` | [`glm5`], `builder::glm5` with `quant-mlx` | `rheon-arch-glm5` and its adapter |
//! | `llama` | [`llama`], `builder::llama` | `rheon-arch-llama` and its adapter |
//! | `qwen4` | [`qwen4`], `builder::qwen4` with `quant-mlx` | `rheon-arch-qwen4` and its adapters |
//! | `deepseek4` | [`deepseek4`], `builder::deepseek4` | `rheon-arch-deepseek4` and its adapter; brings `quant-fp` |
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

#[cfg(feature = "deepseek4")]
pub use rheon_arch_deepseek4 as deepseek4;
#[cfg(feature = "glm5")]
pub use rheon_arch_glm5 as glm5;
#[cfg(feature = "llama")]
pub use rheon_arch_llama as llama;
#[cfg(feature = "qwen4")]
pub use rheon_arch_qwen4 as qwen4;
#[cfg(feature = "backend-cpu")]
pub use rheon_backend_cpu as cpu;
#[cfg(feature = "backend-cuda")]
pub use rheon_backend_cuda as cuda;
#[cfg(all(feature = "backend-metal", target_os = "macos"))]
pub use rheon_backend_metal as metal;
pub use rheon_chat as chat;
pub use rheon_decoder as decoder;
pub use rheon_experts as experts_store;
pub use rheon_experts_ssd as experts_ssd;
pub use rheon_layers as layers;
pub use rheon_mixers as mixers;
#[cfg(feature = "quant-fp")]
pub use rheon_quant_fp as quant_fp;
#[cfg(feature = "quant-mlx")]
pub use rheon_quant_mlx as quant_mlx;
pub use rheon_sample as sample;
pub use rheon_sched_single as sched_single;
pub use rheon_settings as settings;
pub use rheon_states as states;
pub use rheon_tokens as tokens;
pub use rheon_transport as transport;
#[cfg(feature = "transport-apple-rdma")]
pub use rheon_transport_jaccl as transport_jaccl;
pub use rheon_weights_safetensors as safetensors;
