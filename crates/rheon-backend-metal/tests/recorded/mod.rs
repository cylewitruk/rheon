//! This crate's recorded bytes, and the kind of GPU that made those a GPU made.
#![allow(dead_code, reason = "each test uses a part of it")]

use objc2_metal::{MTLCreateSystemDefaultDevice, MTLDevice as _};
use rheon_testing::{fixtures, recorded::Recorded};

fn recorded() -> Recorded {
    Recorded::new(fixtures!().path("recorded"))
}

/// The GPU's architecture, as Metal names it.
fn architecture() -> String {
    let device = MTLCreateSystemDefaultDevice().expect("a Metal device");
    device.architecture().name().to_string()
}

/// Checks `bytes` against those recorded as `name`.
pub fn check(name: &str, bytes: &[u8]) {
    recorded().check(name, bytes);
}

/// Whether this is the kind of GPU that the recorded bytes come from.
pub fn on_recorded_gpu() -> bool {
    recorded().on_recorded_gpu(&architecture())
}

/// As [`check`], for bytes the GPU made: checked only on the kind of GPU they were recorded on.
pub fn check_gpu(name: &str, bytes: &[u8]) {
    recorded().check_gpu(&architecture(), name, bytes);
}
