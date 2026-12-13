//! rheon: a modular, statically dispatched LLM inference engine.
//!
//! [`rheon_core`] is re-exported at the root. Other crates are behind cargo features:
//!
//! | Feature | Module | Crate |
//! | ---- | ---- | ---- |
//! | `cpu` | [`cpu`] | `rheon-backend-cpu` |
//! | `metal` | [`metal`] (macOS) | `rheon-backend-metal` |
//! | `glm5` | [`glm5`] | `rheon-arch-glm5` |
//! | `llama` | [`llama`] | `rheon-arch-llama` |
//! | `qwen4` | [`qwen4`] | `rheon-arch-qwen4` |
//! | `deepseek4` | [`deepseek4`] | `rheon-arch-deepseek4` |
//! | `decoder` | [`decoder`] | `rheon-decoder` |
//! | `mixers` | [`mixers`] | `rheon-mixers` |
//! | `layers` | [`layers`] | `rheon-layers` |
//! | `experts` | [`experts_store`] | `rheon-experts` |
//! | `quant-mlx` | [`quant_mlx`] | `rheon-quant-mlx` |
//! | `quant-fp` | [`quant_fp`] | `rheon-quant-fp` |
//! | `settings` | [`settings`] | `rheon-settings` |
//! | `safetensors` | [`safetensors`] | `rheon-weights-safetensors` |
//! | `ready` | [`ready`], [`transport`] | Ready-made engines, over `rheon-sched-single` and `rheon-parallel-expert`; `rheon-transport`'s links, those in one process among them |
//! | `builder` | `Engine`, `ready::{builder, family}` (Unix) | The builder, and each enabled family's adapter (`ready::{deepseek4, glm5, llama, qwen4}`) |
//! | `builder` and `metal` | `ready::metal` (macOS) | The builder on Metal; with `ready-metal`, the link between hosts over Thunderbolt |
//! | `builder` and `chat` | `ready::text` (Unix) | Text through the builder: each family's chat format (`with_text`) or tokenizer (`with_tokenizer`) |
//! | `ready-glm5` | `ready::glm5` (macOS) | The first target: GLM-5.3-Flash on Metal, alone or on two hosts |
//! | `ready-qwen4` | `ready::qwen4` (macOS) | Qwen4 on Metal, its experts and n-gram tables read from disk, alone or on two hosts |
//! | `migrate` | `migrate` (Unix) | Migrations of a model's folder to contiguous copies, with any backend: their settings and verify |
//! | `states` | [`states`] | `rheon-states` |

#![forbid(unsafe_code)]

pub use rheon_core::*;

#[cfg(all(feature = "migrate", unix))]
pub mod migrate;
#[cfg(feature = "ready")]
pub mod ready;
#[cfg(all(feature = "builder", unix))]
pub use ready::builder::Engine;
#[cfg(all(feature = "builder", unix))]
pub use ready::family;
#[cfg(feature = "chat")]
pub use rheon_chat as chat;
#[cfg(any(feature = "chat", feature = "ready"))]
pub use rheon_sample as sample;
#[cfg(feature = "ready")]
pub use rheon_sched_single as sched_single;
#[cfg(feature = "chat")]
pub use rheon_tokens as tokens;
#[cfg(feature = "ready")]
pub use rheon_transport as transport;
#[cfg(feature = "ready-metal")]
pub use rheon_transport_jaccl as transport_jaccl;
#[cfg(feature = "safetensors")]
pub use rheon_weights_safetensors as safetensors;

#[cfg(feature = "deepseek4")]
pub use rheon_arch_deepseek4 as deepseek4;
#[cfg(feature = "glm5")]
pub use rheon_arch_glm5 as glm5;
#[cfg(feature = "llama")]
pub use rheon_arch_llama as llama;
#[cfg(feature = "qwen4")]
pub use rheon_arch_qwen4 as qwen4;
#[cfg(feature = "cpu")]
pub use rheon_backend_cpu as cpu;
#[cfg(all(feature = "metal", target_os = "macos"))]
pub use rheon_backend_metal as metal;
#[cfg(feature = "decoder")]
pub use rheon_decoder as decoder;
#[cfg(feature = "experts")]
pub use rheon_experts as experts_store;
#[cfg(feature = "migrate")]
pub use rheon_experts_ssd as experts_ssd;
#[cfg(feature = "layers")]
pub use rheon_layers as layers;
#[cfg(feature = "mixers")]
pub use rheon_mixers as mixers;
#[cfg(feature = "quant-fp")]
pub use rheon_quant_fp as quant_fp;
#[cfg(feature = "quant-mlx")]
pub use rheon_quant_mlx as quant_mlx;
#[cfg(feature = "settings")]
pub use rheon_settings as settings;
#[cfg(feature = "states")]
pub use rheon_states as states;
