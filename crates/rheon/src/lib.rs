//! rheon: a modular, statically dispatched LLM inference engine.
//!
//! [`rheon_core`] is re-exported at the root. Other crates are behind cargo features:
//!
//! | Feature | Module | Crate |
//! | ---- | ---- | ---- |
//! | `plan` | [`plan`] | `rheon-plan` |
//! | `cpu` | [`cpu`] | `rheon-backend-cpu` |
//! | `metal` | [`metal`] (macOS) | `rheon-backend-metal` |
//! | `glm5` | [`glm5`] | `rheon-arch-glm5` |
//! | `llama` | [`llama`] | `rheon-arch-llama` |
//! | `qwen4` | [`qwen4`] | `rheon-arch-qwen4` |
//! | `deepseek4` | [`deepseek4`] | `rheon-arch-deepseek4` |
//! | `decoder` | [`decoder`] | `rheon-decoder` |
//! | `mixers` | [`mixers`] | `rheon-mixers` |
//! | `attn` | [`attn`] | `rheon-layers-attn` |
//! | `base` | [`base`] | `rheon-layers-base` |
//! | `embed` | [`embed`] | `rheon-layers-embed` |
//! | `experts` | [`experts_store`] | `rheon-experts` |
//! | `ffn` | [`ffn`] | `rheon-layers-ffn` |
//! | `moe` | [`moe`] | `rheon-layers-moe` |
//! | `quant-mlx` | [`quant_mlx`] | `rheon-quant-mlx` |
//! | `quant-fp` | [`quant_fp`] | `rheon-quant-fp` |
//! | `residual` | [`residual`] | `rheon-layers-residual` |
//! | `settings` | [`settings`] | `rheon-settings` |
//! | `safetensors` | [`safetensors`] | `rheon-weights-safetensors` |
//! | `ready` | [`ready`] | Ready-made engines, over `rheon-sched-single` and `rheon-parallel-expert` |
//! | `builder` | `Engine`, `ready::{builder, family}` (Unix) | The builder, and each enabled family's adapter (`ready::{deepseek4, glm5, llama, qwen4}`) |
//! | `builder` and `metal` | `ready::metal` (macOS) | The builder on Metal; with `ready-metal`, the link between hosts over Thunderbolt |
//! | `builder` and `chat` | `ready::text` (Unix) | Text through the builder: each family's chat format (`with_text`) or tokenizer (`with_tokenizer`) |
//! | `ready-glm5` | `ready::glm5` (macOS) | The first target: GLM-5.3-Flash on Metal, alone or on two hosts |
//! | `ready-qwen4` | `ready::qwen4` (macOS) | Qwen4 on Metal, its experts and n-gram tables read from disk, alone or on two hosts |
//! | `inproc` | [`transport_inproc`] | Links between ranks in one process |
//! | `migrate` | `migrate` (Unix) | Migrations of a model's folder to contiguous copies, with any backend: their settings and verify |
//! | `states` | [`states`] | `rheon-states` |
//! | `ssm` | [`ssm`] | `rheon-layers-ssm` |
//!
//! A feature for a crate of op families also turns on the enabled backends' kernels for it.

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
#[cfg(feature = "inproc")]
pub use rheon_transport_inproc as transport_inproc;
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
#[cfg(feature = "attn")]
pub use rheon_layers_attn as attn;
#[cfg(feature = "base")]
pub use rheon_layers_base as base;
#[cfg(feature = "embed")]
pub use rheon_layers_embed as embed;
#[cfg(feature = "ffn")]
pub use rheon_layers_ffn as ffn;
#[cfg(feature = "moe")]
pub use rheon_layers_moe as moe;
#[cfg(feature = "residual")]
pub use rheon_layers_residual as residual;
#[cfg(feature = "ssm")]
pub use rheon_layers_ssm as ssm;
#[cfg(feature = "mixers")]
pub use rheon_mixers as mixers;
#[cfg(feature = "plan")]
pub use rheon_plan as plan;
#[cfg(feature = "quant-fp")]
pub use rheon_quant_fp as quant_fp;
#[cfg(feature = "quant-mlx")]
pub use rheon_quant_mlx as quant_mlx;
#[cfg(feature = "settings")]
pub use rheon_settings as settings;
#[cfg(feature = "states")]
pub use rheon_states as states;
