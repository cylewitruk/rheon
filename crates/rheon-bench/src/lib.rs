//! Times parts of models on any engine that takes part, checks them, and compares them.
//!
//! An engine is a program of its own, which answers the [`protocol`]'s messages. In Rust, it implements [`Engine`] and calls
//! [`serve`]. The driver ([`drive`]) knows no engine, model or GPU.

#![forbid(unsafe_code)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    reason = "times and counts are far below 2^52, and places in a list aren't negative"
)]

mod driver;
mod engine;
mod error;
mod host;
mod process;
pub mod protocol;
mod report;
mod settings;
pub mod stats;

pub use driver::{Options, drive};
pub use engine::{Engine, Times, serve};
pub use error::{ConfigError, Error, Invocation, ProcessError, ProtocolError, Result, RunError};
pub use process::stop;
pub use report::{Ratio, VERSION, ratios, report};
pub use settings::{
    CaseSettings, EngineSettings, HostSettings, KindSettings, RunSettings, Settings,
};
