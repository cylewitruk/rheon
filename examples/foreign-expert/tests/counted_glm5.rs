//! GLM-5 through the builder, its experts run by this crate's `Counted`, a choice alike its own: the tokens and log probabilities of
//! its own choices, and `Counted` runs its blocks. Apart from Qwen4's test of `Counted`, as both read the process's count.

#![cfg(unix)]

use std::path::Path;

use foreign_expert::Counted;
use rheon::{
    Engine,
    builder::store::{EqualSlots, OnDemand},
    family::Tensors,
    layers::moe::Fused,
    quant_mlx::Affine,
    safetensors::Checkpoint,
    settings::{Layers, Settings},
    testing::{cores, picks},
};
use rheon_arch_glm5::{
    family::{Glm5, REFERENCE},
    spec::Glm5Choices,
    testing::folder,
};

/// The prompt every run reads.
const PROMPT: [u32; 10] = [1, 7, 3, 2, 8, 4, 6, 1, 3, 5];
/// Tokens decoded after it, at most.
const NEW: usize = 12;

/// GLM-5's reference tuning, its layer that guesses off.
fn settings() -> Settings {
    let layers = Layers::new().toml(REFERENCE);
    let layers = layers.change("model.drafts=false").unwrap();
    layers.settings().unwrap()
}

/// Room for every expert, all loaded first and held for good.
fn held() -> EqualSlots {
    EqualSlots::with_slots(20)
        .loaded_by(OnDemand::new().with_preload())
        .with_experts_staying()
}

/// What GLM-5 of choices `$model` of the folder `$dir` picks through the builder, with their log probabilities, as bytes.
macro_rules! glm5 {
    ($model:ty, $dir:expr) => {{
        let dir: &Path = $dir;
        let tensors = Checkpoint::read(dir).unwrap();
        let mut ready = Engine::for_model::<$model>()
            .with_tensors(Tensors::new(dir, &tensors).stored_as::<Affine>())
            .on(&cores())
            .with_settings(settings())
            .with_experts(|experts| experts.cached_in(held()))
            .build()
            .unwrap();
        let got = picks(ready.engine(), &PROMPT, NEW);
        ready.finish(Ok(got)).unwrap()
    }};
}

#[test]
fn a_runner_of_ones_own_runs_glm5_as_its_own_choices_do() {
    let made = folder();

    // GLM-5's choices but for its runner, this crate's, which runs blocks of experts through the builder.
    let before = Counted::blocks();
    let mine = glm5!(Glm5<Glm5Choices<Fused, Counted>>, &made.0);
    assert!(Counted::blocks() > before, "no block ran through `Counted`");
    assert_eq!(mine, glm5!(Glm5, &made.0));
}
