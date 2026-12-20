//! Qwen4 through the builder, its experts run by this crate's `Counted`: the tokens and log probabilities of the same choices made by
//! hand of its spec, of the preset's runner and of one that reads every route on the host, as each is exact.

#![cfg(unix)]

use std::{fs, path::Path, sync::Arc};

use foreign_expert::Counted;
use rheon::{
    Engine,
    cpu::Backend,
    experts_store::Stacked,
    family::{Family as _, Model as _, Tensors},
    layers::moe::OnHost,
    quant_mlx::Affine,
    safetensors::Checkpoint,
    settings::{Layers, Settings},
    testing::picks,
};
use rheon_arch_qwen4::{
    Config, Qwen4Choices, Route,
    family::{Qwen4Family, Qwen4Moe, TUNING},
    names, spec, stacks,
    testing::folder,
};

/// The prompt every run reads.
const PROMPT: [u32; 10] = [1, 7, 3, 2, 8, 4, 6, 1, 3, 5];
/// Tokens decoded after it, at most.
const NEW: usize = 12;

/// Qwen4's choices, its experts run by [`Counted`] as the preset runs them.
type Mine = Qwen4Choices<Route, Counted>;

/// Qwen4's tuning with room for every expert, which then stays, and its layer that guesses on.
fn settings() -> Settings {
    let changes = ["store.gib=1", "store.slots=40", "model.guessing=true"];
    let mut layers = Layers::new().toml(TUNING);
    for change in changes {
        layers = layers.change(change).unwrap();
    }
    layers.settings().unwrap()
}

/// What model `$model` of the folder `$dir` picks through the builder, with their log probabilities, as bytes.
macro_rules! built {
    ($model:ty, $dir:expr) => {{
        let dir: &Path = $dir;
        let tensors = Checkpoint::read(dir).unwrap();
        let mut ready = Engine::for_model::<$model>()
            .with_tensors(Tensors::new(dir, &tensors).stored_as::<Affine>())
            .using_backend(Backend::new())
            .with_settings(settings())
            .build()
            .unwrap();
        let got = picks(ready.engine(), &PROMPT, NEW);
        ready.finish(Ok(got)).unwrap()
    }};
}

/// What the model of choices [`Mine`] picks made by hand: composed in code of Qwen4's spec of those choices, of the folder `dir`.
fn by_hand(dir: &Path) -> Vec<u8> {
    let read: Config =
        serde_json::from_str(&fs::read_to_string(dir.join("config.json")).unwrap()).unwrap();
    let options = <Qwen4Moe<Mine>>::options(&mut settings()).unwrap();
    let running = Qwen4Family::running(read, &options);
    let tensors = Arc::new(Checkpoint::read(dir).unwrap());
    let stacked = Stacked {
        source: &*tensors,
        stacks: stacks(),
    };
    let home = names::<Affine>(&stacked).unwrap();
    let spec = spec::<Mine>(&running, home).unwrap();

    let mut ready = Engine::composed(spec)
        .with_tensors(Tensors::new(dir, &tensors).stored_as::<Affine>())
        .using_backend(Backend::new())
        .with_settings(settings())
        .build()
        .unwrap();
    let got = picks(ready.engine(), &PROMPT, NEW);
    ready.finish(Ok(got)).unwrap()
}

#[test]
fn a_runner_of_ones_own_through_the_builder_says_what_every_exact_runner_does() {
    let made = folder();

    // Through the builder, the runner of this crate's runs blocks of experts: the count rises over its own run alone.
    let before = Counted::blocks();
    let mine = built!(Qwen4Moe<Mine>, &made.0);
    assert!(Counted::blocks() > before, "no block ran through `Counted`");

    // The same choices made by hand, the preset's runner, and one that reads every route on the host.
    assert_eq!(mine, by_hand(&made.0));
    assert_eq!(mine, built!(Qwen4Moe, &made.0));
    assert_eq!(mine, built!(Qwen4Moe<Qwen4Choices<Route, OnHost>>, &made.0));
}
