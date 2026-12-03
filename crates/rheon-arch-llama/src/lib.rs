//! Llama, as in its authors' public code.

#![forbid(unsafe_code)]

mod config;
mod model;

pub use config::Config;
pub use model::{Llama, LlamaModel, load};
