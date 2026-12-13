//! The plain engine over a tiny Llama, whose plans score every row of a chunk: choices on the device are the host's.

use std::{path::Path, sync::Arc};

use rheon_arch_llama::{Config, Llama, load};
use rheon_backend_cpu::Backend;
use rheon_core::{
    Backend as _, Dense, Drive as _, ParamUse, TensorSource, TensorView,
    ir::{Block, PlanCtx, Seeds, StepShape, backward},
};
use rheon_layers::base::OnDevice;
use rheon_sample::{Chooser, Limit, Mode, Penalties, Sampling, TokenEngine};
use rheon_sched_single::{Engine, Settings};
use rheon_weights_safetensors::Safetensors;

type Model = Llama<Backend, Dense>;

/// The fixture's weights, named without their prefix.
struct Weights(Safetensors<Vec<u8>>);

impl TensorSource for Weights {
    fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        self.0.get(&format!("w.{name}"))
    }
}

/// The tiny model of the `plain_f32` fixture, and its first step's tokens.
fn model() -> (Model, Vec<u32>) {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/model_plain_f32.safetensors");
    let file = Safetensors::read(&path).unwrap();
    let config: Config = serde_json::from_str(&file.metadata()["config"]).unwrap();
    let tokens = file.get("0.tokens").unwrap();
    let tokens = tokens
        .bytes()
        .as_chunks()
        .0
        .iter()
        .map(|&t| u32::from_le_bytes(t))
        .collect();
    let model = load(Arc::new(Backend::new()), config, &Dense, &Weights(file)).unwrap();
    (model, tokens)
}

/// An engine over the model, reading prompts in chunks of 2, with no token that ends a reply.
fn engine() -> (
    Engine<Backend, Model, (), <Backend as rheon_core::Backend>::Queue>,
    Vec<u32>,
) {
    let (model, tokens) = model();
    let (config, state) = (model.config().clone(), model.state().unwrap());
    let settings = Settings {
        chunk: 2,
        ends: Some(Vec::new()),
        ..Settings::default()
    };
    let queue = Backend::new().new_queue().unwrap();
    let engine = Engine::new(
        Arc::new(Backend::new()),
        model,
        config,
        state,
        queue,
        (),
        settings,
        (),
    )
    .unwrap();
    (engine, tokens)
}

fn reply(engine: &mut impl TokenEngine, prompt: &[u32], chooser: &Chooser, n: usize) -> Vec<u32> {
    engine.read(prompt, chooser, &Limit::None).unwrap();
    (0..n)
        .map(|_| engine.decode(chooser, &Limit::None).unwrap().token)
        .collect()
}

#[test]
fn choices_on_the_device_are_the_host_s_with_every_row_scored() {
    let (host, prompt) = engine();
    assert!(
        !host.model().scoring().last_only,
        "the fixture scores every row"
    );
    assert!(prompt.len() > 2, "a prompt of several chunks");
    let sampled = Chooser {
        mode: Mode::Sampled(Sampling {
            temperature: 0.9,
            top_k: Some(5),
            top_p: 0.95,
            min_p: 0.0,
            seed: 3,
        }),
        reply_from: prompt.len(),
        ..Chooser::greedy()
    };
    let penalized = Chooser {
        penalties: Penalties {
            frequency: 0.5,
            presence: 0.5,
        },
        ..sampled.clone()
    };
    for chooser in [&sampled, &penalized] {
        let want = reply(&mut engine().0, &prompt, chooser, 6);
        let mut device = engine().0.choosing(OnDevice);
        assert_eq!(reply(&mut device, &prompt, chooser, 6), want, "{chooser:?}");
        // The prompt's last chunk and five rounds: none of the chunks before it.
        assert_eq!(device.device_choices(), [6, 0], "{chooser:?}");
    }
}

#[test]
fn every_trained_stage_of_a_prompt_has_a_backward() {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/model_plain_f32.safetensors");
    let file = Safetensors::read(&path).unwrap();
    let config: Config = serde_json::from_str(&file.metadata()["config"]).unwrap();
    let backend = Backend::new();
    let shape = StepShape::Prefill { tokens: 4 };
    let mut plan = <Model as rheon_core::Architecture<Backend>>::plan(
        &config,
        shape,
        &mut PlanCtx::new(&backend),
    )
    .unwrap();
    let uses: Vec<_> = plan
        .stages()
        .iter()
        .enumerate()
        .filter_map(|(at, s)| match s.block {
            Block::Attention { sublayer, .. } | Block::FeedForward { sublayer, .. } => {
                Some((at, sublayer))
            }
            _ => None,
        })
        .collect();
    for &(at, sublayer) in &uses {
        plan.train(at, [ParamUse::Part(sublayer)]).unwrap();
    }
    let head = plan
        .stages()
        .iter()
        .find(|s| s.block == Block::Head)
        .unwrap();
    let seeds = Seeds {
        values: head.outputs.clone(),
        ..Seeds::default()
    };
    let derived = backward(&plan, &seeds).unwrap();
    for (at, _) in uses {
        let origin = plan.stages()[at].origin;
        let has_back = derived
            .plan
            .stages()
            .iter()
            .any(|s| matches!(s.block, Block::Back(_)) && s.origin == origin);
        assert!(has_back, "stage {at} ({:?})", plan.stages()[at].block);
    }
    // Nothing below the first trained stage, the embedding, has a backward.
    assert!(
        !derived
            .plan
            .stages()
            .iter()
            .any(|s| matches!(&s.block, Block::Back(back) if back.of == Block::Embed))
    );
}
