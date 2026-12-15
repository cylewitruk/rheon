//! The engine's suite over a tiny Llama, whose plans score every row of a chunk; and a backward of each trained stage of a prompt.

use std::{path::Path, sync::Arc};

use rheon_arch_llama::{Config, Llama, load};
use rheon_backend_cpu::Backend;
use rheon_core::{
    Dense, ParamUse, TensorSource, TensorView,
    ir::{Block, PlanCtx, Seeds, StepShape, backward},
};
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

/// The tiny model.
struct Tiny;

impl Subject for Tiny {
    type Backend = Backend;
    type Model = Model;

    fn model(&self) -> Loaded<Backend, Model> {
        let (model, _) = model();
        let (config, state) = (model.config().clone(), model.state().unwrap());
        Loaded {
            backend: Arc::new(Backend::new()),
            model,
            config,
            state,
        }
    }

    fn prompt(&self) -> Vec<u32> {
        model().1
    }
}

scheduler_suite!(Tiny);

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
