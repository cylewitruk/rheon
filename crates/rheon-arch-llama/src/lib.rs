//! Llama, as in its authors' public code; and, on Unix, as a model of rheon's builder ([`family`]).

#![forbid(unsafe_code)]

mod config;
#[cfg(unix)]
pub mod family;
mod spec;

pub use config::{Config, ConfigError};
pub use spec::{Llama, LlamaChoices, spec};
