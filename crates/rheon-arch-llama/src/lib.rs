//! Llama, as in its authors' public code; and, on Unix, as a family of rheon's builder ([`family`]).

#![forbid(unsafe_code)]

mod config;
#[cfg(unix)]
pub mod family;
mod model;

pub use config::Config;
pub use model::{Llama, LlamaModel, load};
