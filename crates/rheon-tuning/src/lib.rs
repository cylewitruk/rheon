//! What a program's settings say of an engine's parts, a section each, and the parts tuned so; and the [presets] measured for models.
//!
//! A program reads its sections here, and gives the builder what they come to. What a section leaves out has its part's default.

#![forbid(unsafe_code)]

use rheon::budget::bytes;
use serde::{Deserialize, Serialize};

#[cfg(feature = "backend-cuda")]
pub mod cuda;
#[cfg(all(feature = "transport-jaccl", unix))]
pub mod link;
#[cfg(all(feature = "backend-metal", target_os = "macos"))]
pub mod metal;
pub mod presets;
#[cfg(all(feature = "backend-vulkan", target_os = "linux"))]
pub mod vulkan;

/// Memory, written in MiB: as much as can be addressed, so that a section that asks for more is refused by name.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(try_from = "usize", into = "usize")]
pub struct Mib(usize);

impl Mib {
    /// In bytes.
    pub const fn bytes(self) -> usize {
        self.0
    }
}

impl TryFrom<usize> for Mib {
    type Error = rheon::Error;

    fn try_from(mib: usize) -> rheon::Result<Self> {
        bytes(mib, 1 << 20).map(Self)
    }
}

impl From<Mib> for usize {
    fn from(memory: Mib) -> Self {
        memory.0 >> 20
    }
}
