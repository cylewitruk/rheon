//! The made-up DeepSeek-V4.1 with its experts and n-gram tables read from disk, as the checkpoint stores them, on the CPU: the bytes
//! of the model with every expert resident and its tables in memory.

#![cfg(unix)]

use crate::common;
use rheon_backend_cpu::Backend;
use rheon_core::Profile;

#[test]
fn experts_and_tables_from_disk_are_the_resident_ones() {
    for profile in [Profile::Replay, Profile::Native] {
        common::disk::from_disk_is_resident(&Backend::new(), profile);
    }
}
