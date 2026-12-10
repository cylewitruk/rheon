//! The ready-made engines on made-up folders: each pick, and its log probabilities, held to the bytes recorded before the engines
//! moved onto the builder, which builds them now. Every store's room gives a family's same bytes.

#![cfg(all(target_os = "macos", feature = "ready-qwen4", feature = "ready-glm5"))]

use std::{
    collections::BTreeMap,
    env, fs,
    path::{Path, PathBuf},
    process,
    sync::atomic::{AtomicUsize, Ordering},
};

use rheon::{
    DType, Engine, Result, TensorDesc, TensorView,
    family::{Family as _, Folder as ModelFolder},
    metal,
    ready::{glm5::Glm5, qwen4::Qwen4},
    safetensors::{Checkpoint, write},
    sample::{Chooser, Limit, TokenEngine},
    sched_single,
};

#[path = "../../rheon-arch-glm5/tests/made/mod.rs"]
mod made;
#[path = "../../rheon-backend-metal/tests/recorded/mod.rs"]
mod recorded;

/// The prompt every run reads.
const PROMPT: [u32; 10] = [1, 7, 3, 2, 8, 4, 6, 1, 3, 5];
/// Tokens decoded after it, at most.
const NEW: usize = 24;
/// The most likely tokens reported with each pick.
const TOP: u8 = 4;

/// A model's folder in the system's temporary folder, removed when dropped.
struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Self {
        static MADE: AtomicUsize = AtomicUsize::new(0);
        let at = MADE.fetch_add(1, Ordering::Relaxed);
        let dir = env::temp_dir().join(format!("rheon-ready-{}-{at}-{name}", process::id()));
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

/// The made-up Qwen4 with experts and a layer that guesses, as a checkpoint's folder.
fn qwen4_folder() -> Folder {
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../rheon-arch-qwen4/tests/fixtures");
    let folder = Folder::new("qwen4");
    fs::copy(fixtures.join("moe.json"), folder.0.join("config.json")).unwrap();
    fs::copy(
        fixtures.join("moe.safetensors"),
        folder.0.join("model.safetensors"),
    )
    .unwrap();
    folder
}

/// The made-up GLM-5, its weights rounded to `bf16`, unquantized, as a checkpoint's folder.
fn glm5_folder() -> Folder {
    let folder = Folder::new("glm5");
    let mut document: serde_json::Value = serde_json::from_str(&made::document()).unwrap();
    let weights = made::Weights::new();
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

/// The picks of a greedy run of `engine` over [`PROMPT`], then, after a reset, those of a run reporting log probabilities: each pick's
/// token, then the second run's log probabilities, as bytes.
fn picks<E: TokenEngine>(engine: &mut E, reset: impl Fn(&mut E) -> Result<()>) -> Vec<u8> {
    let logprobs = Chooser {
        logprobs: Some(TOP),
        ..Chooser::greedy()
    };
    let mut bytes = Vec::new();
    for (at, chooser) in [Chooser::greedy(), logprobs].iter().enumerate() {
        if at > 0 {
            reset(engine).unwrap();
        }
        engine.read(&PROMPT, chooser, &Limit::None).unwrap();
        for _ in 0..NEW {
            let pick = engine.decode(chooser, &Limit::None).unwrap();
            bytes.extend(pick.token.to_le_bytes());
            if let Some(logprobs) = &pick.logprobs {
                bytes.extend(logprobs.chosen.to_bits().to_le_bytes());
                for likely in &logprobs.top {
                    bytes.extend(likely.token.to_le_bytes());
                    bytes.extend(likely.logprob.to_bits().to_le_bytes());
                }
            }
            if engine.ends().contains(&pick.token) {
                break;
            }
        }
    }
    bytes
}

/// Qwen4 alone, with its tuning and each of `changes`.
fn qwen4_alone(changes: &[&str]) -> Vec<u8> {
    let folder = qwen4_folder();
    let tensors = Checkpoint::read(&folder.0).unwrap();
    // Room for every expert, its layers' and the layer that guesses'.
    let mut layers = Qwen4::layers()
        .change("store.gib=1")
        .unwrap()
        .change("store.slots=40")
        .unwrap();
    for change in changes {
        layers = layers.change(change).unwrap();
    }
    let settings = Qwen4::settings(layers).unwrap().settings;
    let mut ready = Engine::builder()
        .with_backend(metal::Backend::new().unwrap())
        .with_model::<Qwen4, _>(ModelFolder::new(&folder.0, &tensors))
        .with_settings(settings)
        .build()
        .unwrap();
    let got = picks(ready.engine(), sched_single::Engine::reset);
    ready.finish(Ok(())).unwrap();
    got
}

/// GLM-5 alone, with the reference's tuning, without its extra layer, and each of `changes`.
fn glm5_alone(changes: &[&str]) -> Vec<u8> {
    let folder = glm5_folder();
    let tensors = Checkpoint::read(&folder.0).unwrap();
    // Room for every expert.
    let mut layers = Glm5::layers()
        .change("store.gib=1")
        .unwrap()
        .change("store.slots=15")
        .unwrap();
    for change in ["model.drafts=false"].iter().chain(changes) {
        layers = layers.change(change).unwrap();
    }
    let settings = Glm5::settings(layers).unwrap().settings;
    let mut ready = Engine::builder()
        .with_backend(metal::Backend::new().unwrap())
        .with_model::<Glm5, _>(ModelFolder::new(&folder.0, &tensors))
        .with_settings(settings)
        .build()
        .unwrap();
    let got = picks(ready.engine(), sched_single::Engine::reset);
    ready.finish(Ok(())).unwrap();
    got
}

/// Every expert held for good, and preloaded.
#[test]
fn qwen4_alone_with_every_expert() {
    recorded::check_gpu("qwen4_alone_metal", &qwen4_alone(&[]));
}

/// Room for a few experts, which land, and guesses of those of the next layers.
#[test]
fn qwen4_alone_with_room_for_a_few() {
    let changes = ["store.slots=12", "load.stay=false", "guesses.ahead=[4, 2]"];
    recorded::check_gpu("qwen4_alone_metal", &qwen4_alone(&changes));
}

/// Every expert, and guesses of those of the next layers.
#[test]
fn glm5_alone_with_every_expert() {
    recorded::check_gpu("glm5_alone_metal", &glm5_alone(&[]));
}

/// Room for a few experts.
#[test]
fn glm5_alone_with_room_for_a_few() {
    let changes = ["store.slots=4"];
    recorded::check_gpu("glm5_alone_metal", &glm5_alone(&changes));
}
