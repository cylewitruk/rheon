//! Bytes recorded before a change that must keep them.

use std::{env, fs, path::PathBuf};

/// Set to record bytes instead of checking them.
const RECORD: &str = "RHEON_RECORD";

/// Checks `bytes` against those recorded as `name`, or records them if [`RECORD`] is set.
pub fn check(name: &str, bytes: &[u8]) {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/recorded")
        .join(format!("{name}.bin"));
    if env::var_os(RECORD).is_some() {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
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
