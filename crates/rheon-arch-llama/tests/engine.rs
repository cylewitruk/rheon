//! The engine's suites over a tiny Llama, whose plans score every row of a chunk: the plain engine, and a backward of each trained
//! stage of a prompt.

use std::{path::Path, sync::Arc};

use rheon_arch_llama::{self as llama, Config, Llama};
use rheon_backend_cpu::Backend;
use rheon_core::{Dense, Drive as _, TensorSource, TensorView};
use rheon_decoder::spec;
use rheon_parallel_expert::{backward_suite, testing::Trained};
use rheon_sched_single::{
    scheduler_suite,
    testing::{Loaded, Subject},
};
use rheon_weights_safetensors::Safetensors;

type Model = Llama<Backend, Dense>;

/// The fixture's weights, named without their prefix.
struct Weights(Safetensors<Vec<u8>>);

impl TensorSource for Weights {
    fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        self.0.get(&format!("w.{name}"))
    }
}

/// The `plain_f32` fixture.
fn fixture() -> Safetensors<Vec<u8>> {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/model_plain_f32.safetensors");
    Safetensors::read(&path).unwrap()
}

/// The tiny model's config.
fn config(file: &Safetensors<Vec<u8>>) -> Config {
    serde_json::from_str(&file.metadata()["config"]).unwrap()
}

/// The tiny model.
struct Tiny;

impl Subject for Tiny {
    type Backend = Backend;
    type Model = Model;

    fn model(&self) -> Loaded<Backend, Model> {
        let file = fixture();
        let resolved = llama::spec(&config(&file)).unwrap().resolve().unwrap();
        let model = spec::build(resolved, Arc::new(Backend::new()), &Dense, &Weights(file));
        let model = model.unwrap();
        let (config, state) = (Arc::clone(model.config()), model.state().unwrap());
        Loaded {
            backend: Arc::new(Backend::new()),
            model,
            config,
            state,
        }
    }

    /// Its first step's tokens.
    fn prompt(&self) -> Vec<u32> {
        let tokens = fixture().get("0.tokens").unwrap().bytes().to_vec();
        let (words, _) = tokens.as_chunks();
        words.iter().map(|&t| u32::from_le_bytes(t)).collect()
    }

    fn vocab(&self) -> u32 {
        u32::try_from(config(&fixture()).vocab).unwrap()
    }
}

#[test]
fn the_fixture_scores_every_row() {
    assert!(!Tiny.model().model.scoring().last_only);
}

impl Trained for Tiny {
    const EXPERTS: bool = false;
    const DRAFTS: bool = false;
}

scheduler_suite!(Tiny);
backward_suite!(Tiny);
