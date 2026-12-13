//! Llama through the builder on the CPU: a made-up folder through it gives the bytes of its engine made by hand; a folder of
//! experts is refused; its settings read from its preset alone.

#![cfg(unix)]

use std::{collections::BTreeMap, fs, sync::Arc};

use rheon::{
    Backend as _, Dense, Engine,
    cpu::Backend,
    family::{Family as _, Folder},
    safetensors::{Checkpoint, Safetensors, write},
    sample::checkpoint_ends,
    sched_single::{self, Settings as EngineSettings},
    testing::picks,
};
use rheon_arch_llama::{family::Llama, load};
use rheon_testing::{fixtures, folder::Folder as Made};

/// The prompt every run reads.
const PROMPT: [u32; 10] = [1, 7, 3, 2, 8, 4, 6, 1, 3, 5];
/// Tokens decoded after it, at most.
const NEW: usize = 12;

/// The made-up Llama of the `plain_f32` fixture, as a checkpoint's folder.
fn llama_folder() -> Made {
    let made = Made::new("llama");
    let file = Safetensors::read(&fixtures!().path("model_plain_f32.safetensors")).unwrap();
    fs::write(made.0.join("config.json"), &file.metadata()["config"]).unwrap();
    let weights =
        (file.names()).filter_map(|name| Some((name.strip_prefix("w.")?, file.get(name).unwrap())));
    let bytes = write(weights, &BTreeMap::new()).unwrap();
    fs::write(made.0.join("model.safetensors"), bytes).unwrap();
    made
}

#[test]
fn a_llama_through_the_builder_is_the_llama_made_by_hand() {
    let made = llama_folder();
    let tensors = Checkpoint::read(&made.0).unwrap();
    let mut built = Engine::builder()
        .with_backend(Backend::new())
        .with_model::<Llama, _>(Folder::new(&made.0, &tensors))
        .build()
        .unwrap();
    let config = serde_json::from_str(&fs::read_to_string(made.0.join("config.json")).unwrap());
    let backend = Arc::new(Backend::new());
    let model = load(Arc::clone(&backend), config.unwrap(), &Dense, &tensors).unwrap();
    let (config, state) = (model.config().clone(), model.state().unwrap());
    let queue = backend.new_queue().unwrap();
    // The engine's settings as the builder makes them of the preset's `engine` section, with the checkpoint's ends.
    let settings = EngineSettings {
        chunk: 512,
        picks_on_device: false,
        points: 8,
        ends: checkpoint_ends(&made.0).unwrap(),
    };
    let mut by_hand =
        sched_single::Engine::new(backend, model, config, state, queue, (), settings, ()).unwrap();
    let want = picks(&mut by_hand, &PROMPT, NEW);
    assert!(want.len() > 4 * 40, "{} bytes", want.len());
    assert_eq!(picks(built.engine(), &PROMPT, NEW), want);
    built.finish(Ok(())).unwrap();
}

/// A family without a host's room has none to read, and builds with its preset.
#[test]
fn settings_read_as_the_familys_root_says() {
    Llama::settings(Llama::layers()).unwrap();
}

#[test]
fn a_folder_of_experts_is_refused_by_a_family_that_reads_none() {
    let made = llama_folder();
    let tensors = Checkpoint::read(&made.0).unwrap();
    let folder = Folder {
        experts: Some((made.0.as_path(), &tensors)),
        ..Folder::new(&made.0, &tensors)
    };
    let got = Engine::builder()
        .with_backend(Backend::new())
        .with_model::<Llama, _>(folder)
        .build();
    let error = got.err().expect("refused").to_string();
    assert!(
        error.contains("llama reads no folder of experts"),
        "{error}"
    );
}
