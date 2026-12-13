//! Bytes recorded before a change that must keep them.

use std::{env, fs, path::PathBuf};

/// Set to record bytes instead of checking them.
const RECORD: &str = "RHEON_RECORD";

/// A folder of recorded bytes, and beside them the kind of GPU that made those a GPU made, in `gpu.txt`.
#[derive(Clone, Debug)]
pub struct Recorded {
    folder: PathBuf,
}

impl Recorded {
    /// The bytes recorded in `folder`.
    pub fn new(folder: impl Into<PathBuf>) -> Self {
        Self {
            folder: folder.into(),
        }
    }

    /// Checks `bytes` against those recorded as `name`, or records them if `RHEON_RECORD` is set.
    pub fn check(&self, name: &str, bytes: &[u8]) {
        let path = self.folder.join(format!("{name}.bin"));
        if env::var_os(RECORD).is_some() {
            fs::create_dir_all(&self.folder).unwrap();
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

    /// Whether `gpu`, a kind of GPU as its backend names it, is the kind that `gpu.txt` names.
    pub fn on_recorded_gpu(&self, gpu: &str) -> bool {
        let recorded = fs::read_to_string(self.folder.join("gpu.txt"));
        recorded.is_ok_and(|recorded| recorded.trim() == gpu)
    }

    /// As [`check`](Self::check), for bytes that a GPU of kind `gpu` made, which other kinds round otherwise: checked only on the
    /// kind they were recorded on, named in `gpu.txt` beside them.
    pub fn check_gpu(&self, gpu: &str, name: &str, bytes: &[u8]) {
        let path = self.folder.join("gpu.txt");
        if env::var_os(RECORD).is_some() {
            fs::create_dir_all(&self.folder).unwrap();
            fs::write(&path, gpu).unwrap();
        } else {
            let recorded =
                fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            if recorded.trim() != gpu {
                return;
            }
        }
        self.check(name, bytes);
    }
}
