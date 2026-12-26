//! What a program's settings say of an engine's parts, a section each, and the parts tuned so; and the [presets] measured for models.
//!
//! A program reads its sections here, and gives the builder what they come to. What a section leaves out has its part's default.

#![forbid(unsafe_code)]

use rheon::budget::bytes;
pub use rheon_settings as settings;
use serde::{Deserialize, Serialize};

#[cfg(unix)]
pub mod agreement;
#[cfg(feature = "backend-cuda")]
pub mod cuda;
#[cfg(unix)]
pub mod engine;
#[cfg(all(feature = "arch-glm5", unix))]
pub mod glm5;
#[cfg(unix)]
pub mod guesses;
#[cfg(all(feature = "transport-jaccl", unix))]
pub mod link;
#[cfg(all(feature = "backend-metal", target_os = "macos"))]
pub mod metal;
#[cfg(unix)]
pub mod migrate;
#[cfg(unix)]
pub mod placement;
pub mod presets;
#[cfg(all(feature = "arch-qwen4", unix))]
pub mod qwen4;
#[cfg(unix)]
pub mod store;
#[cfg(unix)]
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

#[cfg(all(test, unix))]
mod testing {
    use rheon_settings::{Layers, Result, Settings};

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
