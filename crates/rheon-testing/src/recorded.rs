//! Bytes recorded before a change that must keep them.

use std::{env, fs, path::PathBuf};

use rheon_weights_safetensors::Safetensors;

/// Set to record bytes instead of checking them.
const RECORD: &str = "RHEON_RECORD";

/// Whether bytes are recorded rather than checked: `RHEON_RECORD` is set.
fn recording() -> bool {
    env::var_os(RECORD).is_some()
}

/// The recorded bytes of the crate that calls it, in its fixtures' `recorded` folder.
#[macro_export]
macro_rules! recorded {
    () => {
        $crate::recorded::Recorded::new($crate::fixtures!().path("recorded"))
    };
}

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
        self.checked(recording(), name, bytes);
    }

    /// As [`check`](Self::check), where `same` checks `bytes` against those recorded, its second argument.
    pub fn check_with(&self, name: &str, bytes: &[u8], same: impl FnOnce(&[u8], &[u8])) {
        self.checked_with(recording(), name, bytes, same);
    }

    /// As [`check`](Self::check), for a safetensors file, whose tensors are compared by name ([`same_tensors`]).
    pub fn check_tensors(&self, name: &str, bytes: &[u8]) {
        self.check_with(name, bytes, |got, want| {
            same_tensors(name, got, want, |tensor, _, _| {
                panic!("{name}: {tensor} isn't the bytes recorded");
            });
        });
    }

    /// Whether `gpu`, a kind of GPU as its backend names it, is the kind that `gpu.txt` names.
    pub fn on_recorded_gpu(&self, gpu: &str) -> bool {
        let recorded = fs::read_to_string(self.folder.join("gpu.txt"));
        recorded.is_ok_and(|recorded| recorded.trim() == gpu)
    }

    /// As [`check`](Self::check), for bytes that a GPU of kind `gpu` made, which other kinds round otherwise: checked only on the
    /// kind they were recorded on, named in `gpu.txt` beside them. On another, the check is skipped, and says so on standard error.
    pub fn check_gpu(&self, gpu: &str, name: &str, bytes: &[u8]) {
        let same = |got: &[u8], want: &[u8]| same_bytes(name, got, want);
        if let Some(skipped) = self.gpu_checked(recording(), gpu, name, bytes, same) {
            eprintln!("{skipped}");
        }
    }

    /// As [`check_gpu`](Self::check_gpu), for a safetensors file, whose tensors are compared by name ([`same_tensors`]).
    pub fn check_gpu_tensors(&self, gpu: &str, name: &str, bytes: &[u8]) {
        let same = |got: &[u8], want: &[u8]| {
            same_tensors(name, got, want, |tensor, _, _| {
                panic!("{name}: {tensor} isn't the bytes recorded");
            });
        };
        if let Some(skipped) = self.gpu_checked(recording(), gpu, name, bytes, same) {
            eprintln!("{skipped}");
        }
    }

    /// Checks `bytes` against those recorded as `name`, also if `RHEON_RECORD` is set: for another way to the bytes that a check records.
    pub fn compare(&self, name: &str, bytes: &[u8]) {
        self.checked(false, name, bytes);
    }

    /// As [`compare`](Self::compare), for bytes that a GPU of kind `gpu` made, as [`check_gpu`](Self::check_gpu) checks them.
    pub fn compare_gpu(&self, gpu: &str, name: &str, bytes: &[u8]) {
        let same = |got: &[u8], want: &[u8]| same_bytes(name, got, want);
        if let Some(skipped) = self.gpu_checked(false, gpu, name, bytes, same) {
            eprintln!("{skipped}");
        }
    }

    /// [`check`](Self::check), recording if `record`.
    fn checked(&self, record: bool, name: &str, bytes: &[u8]) {
        self.checked_with(record, name, bytes, |got, want| same_bytes(name, got, want));
    }

    /// [`check_with`](Self::check_with), recording if `record`.
    fn checked_with(
        &self,
        record: bool,
        name: &str,
        bytes: &[u8],
        same: impl FnOnce(&[u8], &[u8]),
    ) {
        let path = self.folder.join(format!("{name}.bin"));
        if record {
            fs::create_dir_all(&self.folder).unwrap();
            fs::write(&path, bytes).unwrap();
            return;
        }
        let want = fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        same(bytes, &want);
    }

    /// [`check_gpu`](Self::check_gpu), recording if `record`; says why it checked nothing, if it didn't.
    fn gpu_checked(
        &self,
        record: bool,
        gpu: &str,
        name: &str,
        bytes: &[u8],
        same: impl FnOnce(&[u8], &[u8]),
    ) -> Option<String> {
        let path = self.folder.join("gpu.txt");
        if record {
            fs::create_dir_all(&self.folder).unwrap();
            fs::write(&path, gpu).unwrap();
        } else {
            let recorded =
                fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            let recorded = recorded.trim();
            if recorded != gpu {
                return Some(format!(
                    "skipped: the bytes recorded as {name}, made on {recorded}, as this GPU is {gpu}"
                ));
            }
        }
        self.checked_with(record, name, bytes, same);
        None
    }
}

/// Checks `got` against `want`, the bytes recorded as `name`.
fn same_bytes(name: &str, got: &[u8], want: &[u8]) {
    let first = want.iter().zip(got).position(|(w, g)| w != g);
    assert!(
        want == got,
        "{name}: {} bytes, not the {} recorded; first differs at {first:?}",
        got.len(),
        want.len()
    );
}

/// Checks the tensors of safetensors file `got` against those of `want`, recorded as `name`, by name, whatever order their headers list
/// them in: the same names, types and shapes, and the same bytes, unless `differ` accepts a tensor's, given its name and both bytes.
pub fn same_tensors(
    name: &str,
    got: &[u8],
    want: &[u8],
    mut differ: impl FnMut(&str, &[u8], &[u8]),
) {
    let [got, want] = [got, want].map(|bytes| Safetensors::parse(bytes).unwrap());
    let names = |file: &Safetensors<&[u8]>| {
        let mut names: Vec<String> = file.names().map(String::from).collect();
        names.sort();
        names
    };
    assert_eq!(names(&got), names(&want), "{name}: the tensors");
    for tensor in names(&got) {
        let [got, want] = [&got, &want].map(|file| file.get(&tensor).unwrap());
        assert_eq!(got.desc(), want.desc(), "{name}: {tensor}");
        if got.bytes() != want.bytes() {
            differ(&tensor, got.bytes(), want.bytes());
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{fs, panic};

    use super::{Recorded, same_bytes};
    use crate::folder::Folder;

    /// A folder holding `[1, 2, 3]` recorded as `fixture-42` on a GPU of kind `gpu-a`.
    fn recorded() -> (Folder, Recorded) {
        let folder = Folder::new("recorded");
        fs::write(folder.path().join("gpu.txt"), "gpu-a\n").unwrap();
        fs::write(folder.path().join("fixture-42.bin"), [1, 2, 3]).unwrap();
        let recorded = Recorded::new(folder.path());
        (folder, recorded)
    }

    #[test]
    fn bytes_are_checked_on_the_kind_of_gpu_that_recorded_them() {
        let (_folder, recorded) = recorded();
        assert_eq!(
            recorded.gpu_checked(false, "gpu-a", "fixture-42", &[1, 2, 3], |got, want| {
                same_bytes("fixture-42", got, want);
            }),
            None
        );
        let other = panic::catch_unwind(|| {
            recorded.gpu_checked(false, "gpu-a", "fixture-42", &[1, 2, 4], |got, want| {
                same_bytes("fixture-42", got, want);
            })
        });
        assert!(other.is_err(), "other bytes passed");
    }

    #[test]
    fn on_another_kind_of_gpu_the_check_is_skipped_and_says_so() {
        let (_folder, recorded) = recorded();
        let skipped = recorded
            .gpu_checked(false, "gpu-b", "fixture-42", &[1, 2, 4], |_, _| ())
            .unwrap();
        for named in ["fixture-42", "gpu-a", "gpu-b"] {
            assert!(skipped.contains(named), "{skipped}: {named}");
        }
    }
}
