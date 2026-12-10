//! Made-up models' folders, for the tests of the builder and the ready-made engines.

#![allow(dead_code, reason = "each test uses a part of it")]

use std::{
    collections::BTreeMap,
    env, fs,
    path::{Path, PathBuf},
    process,
    sync::atomic::{AtomicUsize, Ordering},
};

use rheon::{
    DType, TensorDesc, TensorView,
    safetensors::{Safetensors, write},
};

#[path = "../../../rheon-arch-glm5/tests/made/mod.rs"]
mod made;

/// A model's folder in the system's temporary folder, removed when dropped.
pub struct Folder(pub PathBuf);

impl Folder {
    pub fn new(name: &str) -> Self {
        static MADE: AtomicUsize = AtomicUsize::new(0);
        let at = MADE.fetch_add(1, Ordering::Relaxed);
        let dir = env::temp_dir().join(format!("rheon-test-{}-{at}-{name}", process::id()));
        drop(fs::remove_dir_all(&dir));
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        drop(fs::remove_dir_all(&self.0));
    }
}

/// The file `name` of crate `krate`'s fixtures.
pub fn fixture(krate: &str, name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join(krate)
        .join("tests/fixtures")
        .join(name)
}

/// The made-up Qwen4 with experts and a layer that guesses, as a checkpoint's folder.
pub fn qwen4_folder() -> Folder {
    qwen4_folder_of("moe", |_| false)
}

/// The made-up Qwen4 `kind` (`moe` or `dense`), as a checkpoint's folder, but for the tensors `drop` names.
pub fn qwen4_folder_of(kind: &str, drop: impl Fn(&str) -> bool) -> Folder {
    let folder = Folder::new(kind);
    let config = fixture("rheon-arch-qwen4", &format!("{kind}.json"));
    fs::copy(config, folder.0.join("config.json")).unwrap();
    let file =
        Safetensors::read(&fixture("rheon-arch-qwen4", &format!("{kind}.safetensors"))).unwrap();
    let kept = (file.names())
        .filter(|name| !drop(name))
        .map(|name| (name, file.get(name).unwrap()));
    let bytes = write(kept, &BTreeMap::new()).unwrap();
    fs::write(folder.0.join("model.safetensors"), bytes).unwrap();
    folder
}

/// The made-up GLM-5, its weights rounded to `bf16`, unquantized, as a checkpoint's folder.
pub fn glm5_folder() -> Folder {
    glm5_folder_of(made::VOCAB)
}

/// [`glm5_folder`], with `vocab` ids.
pub fn glm5_folder_of(vocab: usize) -> Folder {
    let folder = Folder::new("glm5");
    let mut document: serde_json::Value = serde_json::from_str(&made::document()).unwrap();
    document["text_config"]["vocab_size"] = vocab.into();
    let mut weights = made::Weights::new();
    for name in ["model.language_model.embed_tokens.weight", "lm_head.weight"] {
        weights.add(name, &[vocab, made::HIDDEN]);
    }
    // A block that quantizes nothing: every matrix, by its tensors' names without the last part, isn't.
    let mut quantization = serde_json::json!({"bits": 4, "group_size": 32});
    for name in weights.0.keys() {
        let matrix = name
            .rsplit_once('.')
            .map_or(name.as_str(), |(matrix, _)| matrix);
        quantization[matrix] = false.into();
    }
    document["quantization"] = quantization;
    fs::write(folder.0.join("config.json"), document.to_string()).unwrap();
    let rounded: BTreeMap<&str, (TensorDesc, Vec<u8>)> = (weights.0.iter())
        .map(|(name, (desc, bytes))| {
            let floats = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| f32::from_le_bytes(b));
            // The top half of a value rounded to `bf16` is its bits.
            let bf16 = floats
                .flat_map(|f| DType::BF16.round(f).to_bits().to_le_bytes()[2..].to_vec())
                .collect();
            let desc = TensorDesc::new(DType::BF16, desc.shape.clone());
            (name.as_str(), (desc, bf16))
        })
        .collect();
    let views = (rounded.iter())
        .map(|(name, (desc, bytes))| (*name, TensorView::new(desc.clone(), bytes).unwrap()));
    let file = write(views, &BTreeMap::new()).unwrap();
    fs::write(folder.0.join("model.safetensors"), file).unwrap();
    folder
}

/// The file `name` of the text tests' fixtures: a tokenizer written for them, shaped as GLM-5's, and what transformers makes of it.
pub fn text_fixture(name: &str) -> PathBuf {
    // From the crate that includes this, whichever it is.
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../rheon/tests/fixtures/text")
        .join(name)
}

/// Every text file of [`glm5_text_folder`].
pub const TEXT_FILES: [&str; 4] = [
    "tokenizer.json",
    "tokenizer_config.json",
    "generation_config.json",
    "chat_template.jinja",
];

/// The made-up GLM-5 with the text fixtures' vocabulary, and those of [`TEXT_FILES`] that `files` names beside it: GLM-5's template,
/// the others from [`text_fixture`].
pub fn glm5_text_folder(files: &[&str]) -> Folder {
    let expected: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(text_fixture("text.json")).unwrap()).unwrap();
    let vocab = expected["vocab"].as_u64().unwrap();
    let made = glm5_folder_of(usize::try_from(vocab).unwrap());
    for &name in files {
        let from = if name == "chat_template.jinja" {
            fixture("rheon-arch-glm5", "chat/chat_template.jinja")
        } else {
            text_fixture(name)
        };
        fs::copy(from, made.0.join(name)).unwrap();
    }
    made
}
