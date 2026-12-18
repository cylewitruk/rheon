//! What the tests of made-up Qwen4s share: their fixtures, and a step of one.

#![allow(dead_code, reason = "each test uses some of it")]

use std::{fmt::Debug, fs, path::Path, sync::Arc};

use rheon_arch_qwen4::{Config, Experts, FeedKind, Qwen4, Qwen4Ops, Qwen4Plain, catalog, load};
use rheon_backend_cpu::{Backend, Buffer};
use rheon_core::{
    Backend as _, Commit, Completion as _, Dense, Draft, Drive, ExpertCatalog, ExpertKey,
    QuantFormat, ReadBack, Sequence, Step, TensorSource as _, TensorView,
    ir::{Bindings, Block, Bound, PlanCtx, Scored, StepShape},
    lower::Arch,
};
use rheon_experts::{Resident, SourceReader};
use rheon_layers::{
    base::Add,
    embed::{NGramIds, StreamGate},
    moe::{MoeBlock, RouteSteps, Swiglu},
    residual::{Plain as PlainResidual, Residual},
    ssm::ShortConv,
};
use rheon_weights_safetensors::Safetensors;
use serde_json::Value;

/// What the models ask of a backend in `Q`, which the tests read from.
pub trait Runs<Q: QuantFormat>:
    Debug
    + Add
    + MoeBlock<Swiglu, Q>
    + NGramIds
    + Qwen4Ops<Q>
    + ReadBack
    + Residual<PlainResidual>
    + RouteSteps
    + ShortConv
    + StreamGate
{
}

impl<B, Q: QuantFormat> Runs<Q> for B where
    B: Debug
        + Add
        + MoeBlock<Swiglu, Q>
        + NGramIds
        + Qwen4Ops<Q>
        + ReadBack
        + Residual<PlainResidual>
        + RouteSteps
        + ShortConv
        + StreamGate
{
}

pub type Moe = Qwen4<Backend, Dense, Resident<Backend>>;

pub type Plain = Qwen4Plain<Backend, Dense>;

pub type Source = Arc<Safetensors<Vec<u8>>>;

pub fn fixture(name: &str) -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

pub fn source(kind: &str) -> Source {
    Arc::new(Safetensors::read(&fixture(&format!("{kind}.safetensors"))).unwrap())
}

pub fn document(kind: &str) -> Value {
    serde_json::from_str(&fs::read_to_string(fixture(&format!("{kind}.json"))).unwrap()).unwrap()
}

pub fn config(kind: &str) -> Config {
    serde_json::from_value(document(kind)).unwrap()
}

/// The model with experts of `config`, every expert loaded.
pub fn moe(source: &Source, config: &Config) -> Moe {
    loaded(source, config).unwrap()
}

/// The same, or why it can't load.
pub fn loaded(source: &Source, config: &Config) -> rheon_core::Result<Moe> {
    let (backend, catalog, store) = every_expert(source, config)?;
    load(backend, config, &Dense, source, catalog, store)
}

/// A backend, a catalog of experts, and a store that holds them.
pub type Held = (
    Arc<Backend>,
    Arc<ExpertCatalog<Experts<Dense>>>,
    Resident<Backend>,
);

/// A catalog of experts, and a store on `B` that holds them.
pub type Stored<B> = (Arc<ExpertCatalog<Experts<Dense>>>, Resident<B>);

/// A backend, and every expert of `config` in a store.
pub fn every_expert(source: &Source, config: &Config) -> rheon_core::Result<Held> {
    let backend = Arc::new(Backend::new());
    let (catalog, store) = resident(&*backend, config, source)?;
    Ok((backend, catalog, store))
}

/// A catalog of every expert of `config`, and a store on `backend` that holds them: the layer that guesses' a layer after the layers'.
pub fn resident<B: rheon_core::Backend>(
    backend: &B,
    config: &Config,
    source: &Source,
) -> rheon_core::Result<Stored<B>> {
    let catalog = Arc::new(catalog(config, &Dense, source)?);
    let reader = SourceReader::new(Arc::clone(&catalog), Arc::clone(source));
    let FeedKind::Experts { experts, .. } = config.feed else {
        panic!("experts")
    };
    let layers = config.layers.len() + usize::from(config.guessing);
    let keys = (0..layers).flat_map(|layer| {
        (0..experts).map(move |e| ExpertKey {
            layer: u16::try_from(layer).unwrap(),
            expert: u16::try_from(e).unwrap(),
        })
    });
    let store = Resident::load(backend, &reader, keys)?;
    Ok((catalog, store))
}

/// The scores of `tokens` of `sequence`, read as one step of shape `shape`, the rows `scored` says if it is a prompt chunk, cut after
/// each router; its first `accepted` rows kept.
pub fn run<A: Drive<Backend, Config = Config>>(
    model: (&A, &Config),
    sequence: &mut Sequence<A::State, Backend>,
    tokens: &[u32],
    step: (StepShape, Scored, usize),
) -> (Vec<f32>, Commit) {
    let ran = guessing(model, sequence, tokens, step, Asked::default());
    (ran.scores, ran.commit.unwrap())
}

/// What a step gives.
pub struct Ran {
    /// The scores of the rows it scores.
    pub scores: Vec<f32>,
    /// Those of its guess, if it guesses.
    pub guess: Vec<f32>,
    pub commit: rheon_core::Result<Commit>,
}

/// What a step of the layer that guesses is told.
#[derive(Clone, Copy, Default)]
pub struct Asked<'a> {
    /// Unless the step is a prompt chunk: its first `kept` rows are decided kept, after which `next` is read, `(kept, next)`.
    pub next: Option<(usize, u32)>,
    /// The tokens after the rows, in place of the model's.
    pub after: Option<&'a [u32]>,
    /// Whether its rows are staged checked, as a check's are.
    pub checked: bool,
}

/// As [`run`], and the guess of the token after the next, if the model guesses, as `asked` says.
pub fn guessing<A: Drive<Backend, Config = Config>>(
    (model, config): (&A, &Config),
    sequence: &mut Sequence<A::State, Backend>,
    tokens: &[u32],
    (shape, scored, accepted): (StepShape, Scored, usize),
    asked: Asked<'_>,
) -> Ran {
    let backend = Backend::new();
    let plan = A::plan(config, shape, &mut PlanCtx::new(&backend).scoring(scored)).unwrap();
    let after = model
        .draft(&plan, false)
        .map(|draft| match (draft, asked.after) {
            (Draft::Known { after } | Draft::Decided { after, .. }, Some(given)) => {
                (after, Ok(given.to_vec()))
            }
            (Draft::Known { after }, None) => (after, model.known_after(sequence.state(), tokens)),
            (Draft::Decided { after, .. }, None) => {
                let (kept, next) = asked.next.expect("the token after the rows kept");
                let after_rows = model.decided_after(sequence.state(), tokens, kept, next);
                (after, after_rows)
            }
        });
    let (cuts, lands) = model.cuts(&plan);
    let queue = Backend::new().new_queue().unwrap();
    let mut step = Step::new(&queue);
    if asked.checked || matches!(shape, StepShape::Verify { .. }) {
        step.stage_checked(sequence, tokens.len()).unwrap();
    } else {
        step.stage(sequence, tokens.len()).unwrap();
    }
    let mut values = Bindings::new(&plan);
    let bytes = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
    values
        .bind(plan.inputs()[0], Bound::Buffer(Buffer::from_bytes(bytes)))
        .unwrap();
    if let Some((at, after)) = after {
        let bytes = after
            .unwrap()
            .iter()
            .flat_map(|t| t.to_le_bytes())
            .collect();
        values
            .bind(at, Bound::Buffer(Buffer::from_bytes(bytes)))
            .unwrap();
    }
    let mut lands = lands.iter();
    step.encode_segmented(
        &queue,
        &plan,
        &Arch(model),
        &mut values,
        &[&*sequence],
        &cuts,
        |at, values| model.land(at, lands.next().unwrap(), values),
    )
    .unwrap();
    let done = step.submit(&queue).unwrap();
    done.done().wait_host().unwrap();
    let commit = done
        .finish(&mut [sequence], &[accepted])
        .map(|commits| commits[0]);
    let (t, _) = model.scores();
    let mut heads = (plan.stages().iter())
        .filter(|stage| stage.block == Block::Head)
        .map(|stage| {
            let bytes = values.buffer(stage.outputs[0]).unwrap().to_bytes();
            let desc = rheon_core::TensorDesc::new(t, [bytes.len() / t.size_bytes()]);
            TensorView::new(desc, &bytes).unwrap().to_f32s().unwrap()
        });
    // The trunk's head, if the step scores anything, then the guess's.
    let trunk = match (shape, scored) {
        (StepShape::Prefill { .. }, Scored::Nothing) => None,
        _ => heads.next(),
    };
    Ran {
        scores: trunk.unwrap_or_default(),
        guess: heads.next().unwrap_or_default(),
        commit,
    }
}

pub fn tokens(source: &Source) -> Vec<u32> {
    let tokens = source.require("tokens").unwrap();
    tokens
        .bytes()
        .as_chunks()
        .0
        .iter()
        .map(|&t| u32::from_le_bytes(t))
        .collect()
}

pub fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// How far `got` is from `want`, relative to the larger of a value and one. Both are numbers.
pub fn off(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    assert!(got.iter().chain(want).all(|v| v.is_finite()));
    let far = got
        .iter()
        .zip(want)
        .map(|(g, w)| (g - w).abs() / w.abs().max(1.0));
    far.fold(0.0_f32, f32::max)
}

/// The settings with experts, its layer that guesses on.
pub fn guessing_config() -> Config {
    let mut config = config("moe");
    config.guessing = true;
    config
}
