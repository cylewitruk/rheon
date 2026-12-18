//! DeepSeek-V4.1's own checkpoint through the builder on Metal, its tables read from disk: each step's output, every row's logits,
//! written to a file to compare two revisions' bitwise. It reads the first 32 ids of the reference set's long prompt: 16 as the
//! prompt, then the others one a step.
//!
//! `DEEPSEEK_V41_CHECKPOINT` is the checkpoint's folder, `DEEPSEEK_V41_SETTINGS` a host's settings layered over the tuning (the
//! store's `store.gib` and `store.sources`), and `DEEPSEEK_V41_CAPTURE` the file written, which must not be there yet.

#![cfg(all(target_os = "macos", feature = "deepseek4", feature = "backend-metal"))]

use std::{env, iter, path::PathBuf};

use rheon::{
    DType, Drive as _, Engine, Sequence, TensorDesc, TensorFile,
    builder::deepseek4::{DeepSeek4, TUNING},
    family::Tensors,
    metal,
    quant_fp::BlockFloat,
    safetensors::{Checkpoint, save_new},
    settings::Layers,
};
use rheon_testing::{prompts, steps};

/// Ids read: the prompt, then each after it, one a step.
const IDS: usize = 32;

/// Ids of the prompt.
const PROMPT: usize = 16;

/// The path that environment variable `name` names.
fn path(name: &str) -> PathBuf {
    env::var_os(name).map_or_else(|| panic!("{name}: unset"), PathBuf::from)
}

/// The first [`IDS`] ids of the reference set's long prompt, as kept for the family.
fn ids() -> Vec<u32> {
    let reference = prompts::set("reference", "deepseek");
    let (_, _, ids) = (reference.into_iter())
        .find(|(name, ..)| name == "02-long")
        .unwrap();
    ids[..IDS].to_vec()
}

#[test]
#[ignore = "needs DeepSeek-V4.1's checkpoint"]
fn logits_of_each_step_are_written() {
    let (folder, host) = (
        path("DEEPSEEK_V41_CHECKPOINT"),
        path("DEEPSEEK_V41_SETTINGS"),
    );
    let out = path("DEEPSEEK_V41_CAPTURE");
    // SAFETY: nothing changes the checkpoint's files while the test runs; it writes only `out`, as a new file.
    let tensors = unsafe { Checkpoint::map(&folder) }.unwrap();

    // The tuning, then the host's own, then the tables on disk, whatever those say.
    let layers = Layers::new()
        .toml(TUNING)
        .file(&host)
        .change("tables.on_disk=true")
        .unwrap();
    let backend = metal::Backend::new().unwrap();
    let mut ready = Engine::for_model::<DeepSeek4>()
        .with_tensors(Tensors::new(&folder, &tensors).stored_as::<BlockFloat>())
        .using_backend(backend.clone())
        .with_settings(layers.settings().unwrap())
        .build()
        .unwrap();

    // The prompt, then an id a step, each step's every row scored.
    let ids = ids();
    let model = ready.engine().model();
    let mut sequence = Sequence::new(model.state().unwrap());
    let steps_read = iter::once(0..PROMPT).chain((PROMPT..IDS).map(|at| at..at + 1));
    let scored: Vec<Vec<f32>> = (steps_read.map(|read| {
        steps::step(
            &backend,
            (model, model.config()),
            &mut sequence,
            &ids[read],
            None,
        )
    }))
    .collect();

    // 17 steps: the prompt's 16 rows, then a row a step, each a vocabulary's logits wide.
    let (_, vocab) = model.scores();
    assert_eq!(scored.len(), 1 + IDS - PROMPT, "steps");
    assert_eq!(scored[0].len(), PROMPT * vocab, "the prompt's scores");
    for (step, scores) in scored.iter().enumerate().skip(1) {
        assert_eq!(scores.len(), vocab, "step {step}'s scores");
    }

    let mut logits = TensorFile::default();
    for (step, scores) in scored.iter().enumerate() {
        let bytes: Vec<u8> = scores.iter().flat_map(|v| v.to_le_bytes()).collect();
        let desc = TensorDesc::new(DType::F32, [scores.len() / vocab, vocab]);
        (logits.insert(format!("steps.{step}.logits"), desc, bytes)).unwrap();
    }

    // A new file, never one that is there, so as not to write over another revision's.
    save_new(&out, &logits).unwrap();
    ready.finish(Ok(())).unwrap();
}
