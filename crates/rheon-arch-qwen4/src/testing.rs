//! The made-up Qwen4 of `rheon-arch-qwen4`'s fixtures, as a checkpoint's folder.

#![allow(
    clippy::missing_panics_doc,
    reason = "a helper panics where its test would"
)]

use std::{collections::BTreeMap, fs};

use rheon_weights_safetensors::write;

use rheon_testing::{fixtures, folder::Folder};

/// The one with experts and a layer that guesses.
pub fn folder() -> Folder {
    folder_of("moe", |_| false)
}

/// The one of `kind` (`moe` or `dense`), but for the tensors `drop` names.
pub fn folder_of(kind: &str, drop: impl Fn(&str) -> bool) -> Folder {
    let folder = Folder::new(kind);
    let fixtures = fixtures!();
    let config = fixtures.path(&format!("{kind}.json"));
    fs::copy(config, folder.0.join("config.json")).unwrap();
    let file = fixtures.file(kind);
    let kept = (file.names())
        .filter(|name| !drop(name))
        .map(|name| (name, file.get(name).unwrap()));
    let bytes = write(kept, &BTreeMap::new()).unwrap();
    fs::write(folder.0.join("model.safetensors"), bytes).unwrap();
    folder
}
