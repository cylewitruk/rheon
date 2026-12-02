//! rheon: a modular, statically dispatched LLM inference engine.
//!
//! [`rheon_core`] is re-exported at the root. Other crates are behind cargo features:
//!
//! | Feature | Module | Crate |
//! | ---- | ---- | ---- |
//! | `plan` | [`plan`] | `rheon-plan` |
//! | `cpu` | [`cpu`] | `rheon-backend-cpu` |
//! | `moe` | [`moe`] | `rheon-layers-moe`, and the enabled backends' kernels for it |

#![forbid(unsafe_code)]

pub use rheon_core::*;

#[cfg(feature = "cpu")]
pub use rheon_backend_cpu as cpu;
#[cfg(feature = "moe")]
pub use rheon_layers_moe as moe;
#[cfg(feature = "plan")]
pub use rheon_plan as plan;
