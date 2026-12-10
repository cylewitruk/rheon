//! Bytes recorded before a change that must keep them.
#![allow(dead_code, reason = "each test uses a part of it")]

use std::{env, fs, path::PathBuf};

use objc2_metal::{MTLCreateSystemDefaultDevice, MTLDevice as _};

/// Set to record bytes instead of checking them.
const RECORD: &str = "RHEON_RECORD";

/// Where recorded bytes are.
fn folder() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/recorded")
}

/// Checks `bytes` against those recorded as `name`, or records them if [`RECORD`] is set.
pub fn check(name: &str, bytes: &[u8]) {
    let path = folder().join(format!("{name}.bin"));
    if env::var_os(RECORD).is_some() {
        fs::create_dir_all(folder()).unwrap();
        fs::write(&path, bytes).unwrap();
        return;
    }
    let want = fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let first = want.iter().zip(bytes).position(|(w, g)| w != g);
    assert!(
        want == bytes,
        "{name}: {} bytes, not the {} recorded; first differs at {first:?}",
        bytes.len(),
        want.len()
    );
}

/// The GPU's architecture, as Metal names it.
fn architecture() -> String {
    let device = MTLCreateSystemDefaultDevice().expect("a Metal device");
    device.architecture().name().to_string()
}

/// Whether this is the kind of GPU that `gpu.txt` names.
pub fn on_recorded_gpu() -> bool {
    let recorded = fs::read_to_string(folder().join("gpu.txt"));
    recorded.is_ok_and(|recorded| recorded.trim() == architecture())
}

/// As [`check`], for bytes the GPU made, which other kinds of GPU round otherwise: checked only on the kind they were recorded on,
/// named in `gpu.txt` beside them.
pub fn check_gpu(name: &str, bytes: &[u8]) {
    let path = folder().join("gpu.txt");
    if env::var_os(RECORD).is_some() {
        fs::create_dir_all(folder()).unwrap();
        fs::write(&path, architecture()).unwrap();
    } else {
        let recorded =
            fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        if recorded.trim() != architecture() {
            return;
        }
    }
    check(name, bytes);
}
