//! The prompt sets in `bench/prompts`.

use std::{
    fs,
    path::{Path, PathBuf},
};

/// The prompts of set `set`: each one's name, its text, and the ids kept beside it for `family`.
pub fn set(set: &str, family: &str) -> Vec<(String, String, Vec<u32>)> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../bench/prompts")
        .join(set);
    let mut prompts: Vec<PathBuf> = (fs::read_dir(&dir).unwrap())
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "txt"))
        .collect();
    prompts.sort();
    (prompts.into_iter())
        .map(|path| {
            let name = path.file_stem().unwrap().to_string_lossy().into_owned();
            let text = fs::read_to_string(&path).unwrap();
            let kept = fs::read_to_string(dir.join(format!("{name}.{family}.tok"))).unwrap();
            let ids = kept
                .split_whitespace()
                .map(|id| id.parse().unwrap())
                .collect();
            (name, text, ids)
        })
        .collect()
}
