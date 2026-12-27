//! Parts of models as benchmarks: what a case says, its inputs, the exact answers, and rheon's engines.
//!
//! The kind `routed-experts` is one layer's experts. Inputs are two files. `weights.safetensors` has each projection's tensors, stacked over the experts. `trace.safetensors` has
//! each sample's picks and their weights, and the rows, which repeat.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "sizes of layers"
)]

mod check;
pub mod copies;
mod engine;
mod error;
mod files;
#[cfg(target_os = "macos")]
mod flags;
pub mod fp;
mod inputs;
pub mod latent;
pub mod mix;
mod parts;
pub mod projection;
pub mod read;
pub mod reads;
pub mod scan;
mod single;
pub mod table;
pub mod weighted;

use serde::Deserialize;

pub use check::check;
pub use engine::{BenchProducts, RheonExperts, Timed};
pub use error::{CaseError, Error, Result, RunError, TableError};
pub use files::{Stacked, Trace};
#[cfg(target_os = "macos")]
pub use flags::{Flags, end_awake};
pub use inputs::generate;
pub use single::RheonRows;
#[cfg(target_os = "macos")]
pub use single::{Grouping, IndexArm, RheonFp, RheonIndex, RheonMix, RheonRead, RheonScan};

/// The name of this kind of cases.
pub const KIND: &str = "routed-experts";

/// The projections, in the order of a record.
pub const PARTS: [&str; 3] = ["gate", "up", "down"];

/// What a case says.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Case {
    /// How large everything is.
    pub sizes: Sizes,
    /// The expert's formula: `swiglu-1`.
    pub formula: String,
    /// The limit of its activation's inputs.
    pub clamp: Option<f32>,
    /// The type of rows: `bf16` or `f32`.
    pub activations: Float,
    /// How weights are stored.
    pub weights: Stored,
    /// Whether weights are rounded before they are used: `stored` or `rounded`.
    pub weight_rounding: String,
    /// How a row's outputs are added up: `by-id-1`.
    pub combine: String,
    /// Which experts are picked.
    pub picks: Picks,
    /// Decides all values.
    pub seed: u64,
}

/// Sizes of a layer, and of a call.
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Sizes {
    /// Width of a row.
    pub hidden: usize,
    /// Width between an expert's projections.
    pub inner: usize,
    /// Experts of the layer.
    pub experts: usize,
    /// Picks of a row.
    pub top: usize,
    /// Rows of a call.
    pub rows: usize,
}

/// How weights are stored.
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Stored {
    /// Bits per value: 4 or 8.
    pub bits: u8,
    /// Values per scale.
    pub group: usize,
    /// The scales' type.
    pub scales: Float,
}

/// A type of numbers.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Float {
    /// `bf16`.
    Bf16,
    /// `f32`.
    F32,
}

/// Which experts are picked.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Picks {
    /// Any, all alike.
    Any,
    /// Mostly the same few.
    Few,
}

impl Sizes {
    /// Rows and columns of projection `part`.
    pub const fn shape(&self, part: usize) -> [usize; 2] {
        if part == 2 {
            [self.hidden, self.inner]
        } else {
            [self.inner, self.hidden]
        }
    }
}
