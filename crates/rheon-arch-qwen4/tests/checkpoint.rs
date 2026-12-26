//! Qwen4-35B-A3B's own checkpoint through the builder on Metal, its tables read from disk and its layer that guesses on: each step's
//! scores, of a fixed prompt and the tokens decoded after it, written to a file, to compare two revisions' bitwise. A prompt's step
//! scores the trunk's head alone; each decoded token's, both heads.
//!
//! `RHEON_QWEN4_CHECKPOINT` is the checkpoint's folder, `RHEON_QWEN4_SETTINGS` a host's settings layered over the tuning (the store's
//! `store.gib` and `store.sources`), and `RHEON_QWEN4_CAPTURE` the file written.

#![cfg(target_os = "macos")]

use std::{env, iter, path::PathBuf};

use rheon::{
    DType, Engine, TensorDesc, TensorFile, family::Tensors, quant_mlx::Affine,
    safetensors::Checkpoint, testing::driven_by,
};
use rheon_arch_qwen4::family::Qwen4_35B_A3B;
use rheon_core::Sequence;
use rheon_testing::steps;
use rheon_tuning::{
    engine, guesses,
    metal::Tuning,
    presets::{QWEN4, QWEN4_ON_METAL},
    qwen4,
    settings::Layers,
    store, tables,
};
use rheon_weights_safetensors::save_new;

/// The prompt, then the tokens decoded after it, one a step.
const TOKENS: [u32; 24] = [
    151_644, 872, 198, 3_838, 374, 279, 6_722, 315, 9_625, 30, 151_645, 198, 151_644, 77_091, 198,
    785, 6_722, 315, 9_625, 374, 12_095, 13, 1_084, 374,
];

/// Tokens of the prompt.
const PROMPT: usize = 15;

/// The path that environment variable `name` names.
fn path(name: &str) -> PathBuf {
    env::var_os(name).map_or_else(|| panic!("{name}: unset"), PathBuf::from)
}

#[test]
#[ignore = "needs the checkpoint"]
fn scores_of_each_step_are_written() {
    let (folder, host) = (path("RHEON_QWEN4_CHECKPOINT"), path("RHEON_QWEN4_SETTINGS"));
    let out = path("RHEON_QWEN4_CAPTURE");
    // SAFETY: nothing changes the checkpoint's files while the test runs; it writes only `out`, as a new file.
    let tensors = unsafe { Checkpoint::map(&folder) }.unwrap();

    // The tuning, then the host's own, then the layer that guesses on and the tables on disk, whatever those say.
    let layers = Layers::new()
        .toml(QWEN4)
        .toml(QWEN4_ON_METAL)
        .file(&host)
        .change("model.guessing=true")
        .unwrap()
        .change("tables.on_disk=true")
        .unwrap();
    let mut settings = layers.settings().unwrap();
    let gpu = driven_by(settings.section::<Tuning>().unwrap().driver());
    let cache = store::Tuning::read(&mut settings).unwrap().cache();
    let guesser = settings.section::<guesses::Tuning>().unwrap().guesser();
    let options = settings.section::<qwen4::Tuning>().unwrap().options();
    let tables = settings.section::<tables::Tuning>().unwrap().tables();
    let builder = Engine::for_model::<Qwen4_35B_A3B>()
        .with_tensors(Tensors::new(&folder, &tensors).stored_as::<Affine>())
        .on(&gpu)
        .with_options(|_| options)
        .with_tables(tables)
        .with_experts(|experts| experts.cached_in(cache).guessed_by(guesser));
    let builder = settings.section::<engine::Tuning>().unwrap().tune(builder);
    let mut ready = builder.build().unwrap();

    // The prompt, then a token a step, each told the token after its rows.
    let engine = ready.engine();
    let (backend, model) = (engine.backend(), engine.model());
    let config = model.config();
    let mut parts = 0..u16::try_from(config.resolved().layout().len()).unwrap();
    let from_host = parts.any(|part| config.rows_from_host(part));
    assert!(config.resolved().draft().is_some() && from_host);
    let mut sequence = Sequence::new(model.state().unwrap());
    let steps_read = iter::once(0..PROMPT).chain((PROMPT..TOKENS.len() - 1).map(|at| at..at + 1));
    let mut scores = TensorFile::default();
    for (step, read) in steps_read.enumerate() {
        let next = TOKENS[read.end];
        let heads = steps::step(
            backend,
            (model, config),
            &mut sequence,
            &TOKENS[read],
            Some(next),
        );
        let bytes: Vec<u8> = heads.iter().flat_map(|v| v.to_le_bytes()).collect();
        let desc = TensorDesc::new(DType::F32, [heads.len()]);
        (scores.insert(format!("steps.{step}.heads"), desc, bytes)).unwrap();
    }

    // A new file, never one that is there, so as not to write over the checkpoint's.
    save_new(&out, &scores).unwrap();
    ready.finish(Ok(())).unwrap();
}
