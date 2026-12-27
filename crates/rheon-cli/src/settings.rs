//! The sections of the program's settings files, and the engine parts that each one configures.
//!
//! Each section's type has a method that returns the configured part. An option that a file doesn't set keeps the part's default.
//! [`presets`](crate::presets) has the settings measured for each model.

use rheon::budget::bytes;
pub use rheon_settings::{Error, Layers, Result, Section, Settings};
use serde::{Deserialize, Serialize};

pub mod agreement;
pub mod cluster;
#[cfg(feature = "backend-cuda")]
pub mod cuda;
pub mod engine;
pub mod glm5;
pub mod guesses;
pub mod link;
#[cfg(target_os = "macos")]
pub mod metal;
pub mod migrate;
pub mod placement;
pub mod qwen4;
pub mod said;
pub mod store;
pub mod tables;
#[cfg(all(feature = "backend-vulkan", target_os = "linux"))]
pub mod vulkan;

/// Memory, written in units of `UNIT` bytes: as much as can be addressed, so that a section that asks for more is refused by name.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(try_from = "usize", into = "usize")]
pub struct Memory<const UNIT: usize>(usize);

/// Memory, written in MiB.
pub type Mib = Memory<{ 1 << 20 }>;
/// Memory, written in KiB.
pub type Kib = Memory<{ 1 << 10 }>;

impl<const UNIT: usize> Memory<UNIT> {
    /// In bytes.
    pub const fn bytes(self) -> usize {
        self.0 * UNIT
    }
}

impl<const UNIT: usize> TryFrom<usize> for Memory<UNIT> {
    type Error = rheon::Error;

    fn try_from(units: usize) -> rheon::Result<Self> {
        bytes(units, UNIT)?;
        Ok(Self(units))
    }
}

impl<const UNIT: usize> From<Memory<UNIT>> for usize {
    fn from(memory: Memory<UNIT>) -> Self {
        memory.0
    }
}

#[cfg(test)]
mod testing {
    use super::{Layers, Result, Settings};

    /// What `reads` reads of the settings that `changes` say, all of which it has to.
    #[track_caller]
    pub fn read<T>(changes: &[&str], reads: impl FnOnce(&mut Settings) -> Result<T>) -> T {
        let layers =
            (changes.iter()).try_fold(Layers::new(), |layers, change| layers.change(change));
        let mut settings = layers.unwrap().settings().unwrap();
        let read = reads(&mut settings).unwrap();
        assert_eq!(settings.unread(), [""; 0]);
        read
    }
}
