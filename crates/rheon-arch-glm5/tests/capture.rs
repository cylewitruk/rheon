//! GLM-5.3-Flash's own checkpoint through the builder on Metal, as the rank that routes of two over the link between hosts: each step's
//! output, every row's logits and, as it guesses, its guess's, written to a file to compare two revisions' bitwise. It reads the
//! first 32 ids of the mixed set's `01-math`: 16 as the prompt, then the others one a step, each step's experts run where the ranks'
//! placement puts them.
//!
//! `GLM5_FLASH` is the routing rank's model folder; `GLM5_SETTINGS`, if set, a host's settings layered over the reference's tuning;
//! `GLM5_SET`, if set, `path=value` changes after them, separated by white space; and `GLM5_CAPTURE` the file written, which must not
//! be there yet. The link is JACCL's environment's (`JACCL_RANK`, `JACCL_IBV_DEVICES`, `JACCL_COORDINATOR`), and the other host serves
//! the experts with `rheon run --role helper` of the same revision. [The capture's record](../docs/the-capture.md) says what made a
//! file and its digest.

#![cfg(target_os = "macos")]

use std::{
    env,
    ffi::OsString,
    iter,
    path::{Path, PathBuf},
};

use rheon::{
    DType, Drive as _, Engine, Sequence, TensorDesc, TensorFile,
    builder::LinkedExperts,
    family::Tensors,
    quant_mlx::Affine,
    safetensors::{Checkpoint, save_new},
    testing::driven_by,
};
use rheon_arch_glm5::family::Glm5;
use rheon_testing::{prompts, steps};
use rheon_transport_jaccl::builder::ThunderboltRdma;
use rheon_tuning::{
    agreement, engine, glm5, guesses, link, metal, placement,
    presets::{GLM5_FLASH, GLM5_FLASH_ON_METAL},
    settings::Layers,
    store,
};

/// Ids read: the prompt, then each after it, one a step.
const IDS: usize = 32;

/// Ids of the prompt.
const PROMPT: usize = 16;

/// The path that environment variable `name` names.
fn path(name: &str) -> PathBuf {
    env::var_os(name).map_or_else(|| panic!("{name}: unset"), PathBuf::from)
}

/// The first [`IDS`] ids of the mixed set's `01-math`, as kept for the family, and the one after them.
fn ids() -> Vec<u32> {
    let mixed = prompts::set("mixed", "glm5");
    let (_, _, ids) = (mixed.into_iter())
        .find(|(name, ..)| name == "01-math")
        .unwrap();
    ids[..=IDS].to_vec()
}

/// The reference's tuning, then the host's settings and changes, if given.
fn layers() -> Layers {
    let mut layers = Layers::new().toml(GLM5_FLASH).toml(GLM5_FLASH_ON_METAL);
    if let Some(host) = env::var_os("GLM5_SETTINGS") {
        layers = layers.file(Path::new(&host));
    }
    let changes = env::var_os("GLM5_SET").map(OsString::into_string);
    for change in changes
        .unwrap_or(Ok(String::new()))
        .unwrap()
        .split_whitespace()
    {
        layers = layers.change(change).unwrap();
    }
    layers
}

#[test]
#[ignore = "needs GLM-5.3-Flash's checkpoint, and a host serving its experts over the link"]
fn logits_of_each_step_are_written() {
    let (folder, out) = (path("GLM5_FLASH"), path("GLM5_CAPTURE"));
    // SAFETY: nothing changes the checkpoint's files while the test runs; it writes only `out`, as a new file.
    let tensors = unsafe { Checkpoint::map(&folder) }.unwrap();

    let mut settings = layers().settings().unwrap();
    let gpu = driven_by(settings.section::<metal::Tuning>().unwrap().driver());
    let slots = settings.section::<link::Tuning>().unwrap().slots();
    let link = ThunderboltRdma::from_env().with_slots(slots);
    let cache = store::Tuning::read(&mut settings).unwrap().cache();
    let lookahead = settings.section::<guesses::Tuning>().unwrap().guesser();
    let placed = settings.section::<placement::Tuning>().unwrap();
    let linked = LinkedExperts::over(link).placed_by(placed);
    let options = settings.section::<glm5::Tuning>().unwrap().options();
    let builder = Engine::for_model::<Glm5>()
        .with_tensors(Tensors::new(&folder, &tensors).stored_as::<Affine>())
        .on(&gpu)
        .with_options(|_| options)
        .with_experts(|experts| {
            (experts.cached_in(cache).guessed_by(lookahead)).provided_by(linked)
        });
    let builder = settings.section::<engine::Tuning>().unwrap().tune(builder);
    let builder = settings
        .section::<agreement::Tuning>()
        .unwrap()
        .tune(builder);
    let mut ready = builder.build().unwrap();

    // The prompt, then an id a step, each step's every row scored, its plan rewritten by the passes that run experts over ranks; a
    // model that guesses is given the id after each step's.
    let ids = ids();
    let engine = ready.engine();
    let (backend, model, passes) = (engine.backend(), engine.model(), engine.passes());
    let guesses = model.config().resolved().draft().is_some();
    let mut sequence = Sequence::new(model.state().unwrap());
    let steps_read = iter::once(0..PROMPT).chain((PROMPT..IDS).map(|at| at..at + 1));
    let scored: Vec<Vec<f32>> = (steps_read.map(|read| {
        let next = guesses.then(|| ids[read.end]);
        steps::step_passed_before(
            backend,
            (model, model.config()),
            passes,
            &mut sequence,
            &ids[read],
            next,
        )
    }))
    .collect();

    // 17 steps: the prompt's 16 rows, then a row a step and, of a model that guesses, its guess's; each a vocabulary's logits wide.
    let (_, vocab) = model.scores();
    let decoded = 1 + usize::from(guesses);
    assert_eq!(scored.len(), 1 + IDS - PROMPT, "steps");
    assert_eq!(scored[0].len(), PROMPT * vocab, "the prompt's scores");
    for (step, scores) in scored.iter().enumerate().skip(1) {
        assert_eq!(scores.len(), decoded * vocab, "step {step}'s scores");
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
