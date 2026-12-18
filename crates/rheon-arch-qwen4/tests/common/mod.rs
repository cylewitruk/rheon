//! What the tests of made-up Qwen4s share: their fixtures, and a step of one.

#![allow(dead_code, reason = "each test uses some of it")]

use std::{convert::Infallible, fmt::Debug, fs, path::Path, sync::Arc};

use rheon_arch_qwen4::{
    Config, DenseChoices, Experts, FeedKind, Follows, Qwen4Choices, Qwen4Plain, catalog, names,
    spec,
};
use rheon_arch_qwen35::Route as Parted;
use rheon_backend_cpu::{Backend, Buffer, Queue};
use rheon_core::{
    Backend as _, Commit, Completion as _, Dense, Draft, Drive, ExpertCatalog, ExpertKey,
    ExpertStore, QuantFormat, ReadBack, Result, Sequence, Step, TensorSource, TensorView,
    ir::{Bindings, Block, Bound, PlanCtx, Scored, StepPlan, StepShape},
    lower::Arch,
};
use rheon_decoder::spec::{
    Built, Describe, InMemory, OfScoresSpec, OpenTables, Resolved, RouteOn, RouteSpec, build_shared,
};
use rheon_experts::{Resident, SourceReader};
use rheon_layers::{
    attn::{AttendPicked, ExpandBlocks, PickBest, PoolKeys, RectifiedScores, Rotate},
    base::{Add, BiasedLinear, CopyRows, Elementwise, Embedding, RmsNormOnce},
    embed::{NGramIds, StreamGate},
    ffn::FeedForward,
    moe::{MakeRouted, MoeBlock, MoeCombine, OnHost, RouteSteps, Swiglu},
    residual::{GatedStreams, Residual},
    ssm::{GatedDelta, ShortConv},
};
use rheon_weights_safetensors::Safetensors;
use serde_json::Value;

/// What the models ask of a backend in `Q`, which the tests read from.
pub trait Runs<Q: QuantFormat>:
    Debug
    + Add
    + AttendPicked
    + BiasedLinear<Q>
    + CopyRows
    + Elementwise
    + Embedding<Q>
    + ExpandBlocks
    + FeedForward<Q>
    + GatedDelta<Q>
    + MoeBlock<Swiglu, Q>
    + MoeCombine
    + NGramIds
    + PickBest
    + PoolKeys
    + ReadBack
    + RectifiedScores
    + Residual<GatedStreams>
    + RmsNormOnce
    + Rotate
    + RouteSteps
    + ShortConv
    + StreamGate
{
}

impl<B, Q: QuantFormat> Runs<Q> for B where
    B: Debug
        + Add
        + AttendPicked
        + BiasedLinear<Q>
        + CopyRows
        + Elementwise
        + Embedding<Q>
        + ExpandBlocks
        + FeedForward<Q>
        + GatedDelta<Q>
        + MoeBlock<Swiglu, Q>
        + MoeCombine
        + NGramIds
        + PickBest
        + PoolKeys
        + ReadBack
        + RectifiedScores
        + Residual<GatedStreams>
        + RmsNormOnce
        + Rotate
        + RouteSteps
        + ShortConv
        + StreamGate
{
}

/// The choices of the model with experts that the tests run: routed on the host as the authors' code does.
pub type Routing = Qwen4Choices<Parted, OnHost>;

/// The model with experts on `B` with weights in format `Q`, routed by `R` and run as `W` says, its experts of store `S`, its tables in
/// memory or of rows `H` that the host gathers.
pub type RoutedBy<R, W, B, Q, S, H> = Built<Qwen4Choices<R, W>, B, Q, S, H>;

/// The model with experts on `B`, every expert resident, its tables in memory or of rows `H` that the host gathers.
pub type Moe<B = Backend, H = Infallible> = Built<Routing, B, Dense, Resident<B>, H>;

/// The dense model on `B`.
pub type Plain<B = Backend> = Qwen4Plain<B, Dense>;

pub type Source = Arc<Safetensors<Vec<u8>>>;

/// The model with experts of `config` on `backend`, routed by `R` and run as `W` says, as its spec says: its tensors read from `source`
/// in `format`, its experts those of `held`, a catalog and a store, its tables' rows those `open` opens, else in memory.
pub fn routed<R, W, B, Q, S, O>(
    backend: Arc<B>,
    config: &Config,
    (format, source): (&Q, &impl TensorSource),
    held: (Arc<ExpertCatalog<Experts<Q>>>, S),
    open: &O,
) -> Result<RoutedBy<R, W, B, Q, S, O::Rows>>
where
    R: Describe<Description = RouteSpec<OfScoresSpec>>
        + RouteOn<B, Params: Send + Sync, Weights: Send + Sync>,
    W: MakeRouted<B, Experts<Q>, R>,
    B: Runs<Q>,
    Q: QuantFormat,
    S: ExpertStore<B> + Send + Sync + 'static,
    O: OpenTables,
{
    let resolved = resolved::<Qwen4Choices<R, W>, Q>(config, format, source)?;
    build_shared(Arc::new(resolved), backend, format, source, held, open)
}

/// The spec of choices `C` of `config`, resolved, its rows' type as `source` stores its embedding in `format`.
pub fn resolved<C: Follows, Q: QuantFormat>(
    config: &Config,
    format: &Q,
    source: &impl TensorSource,
) -> Result<Resolved<C>> {
    let resolved = spec::<C>(config, names::<Q>(source)?)?.resolve()?;
    resolved.typed(format, source)
}

/// The model with experts of `config` on `backend`, every expert resident, its tables' rows those `open` opens, else in memory.
pub fn moe_with<B: Runs<Dense>, O: OpenTables>(
    backend: &Arc<B>,
    config: &Config,
    source: &Source,
    open: &O,
) -> Result<Moe<B, O::Rows>> {
    let held = resident(&**backend, config, source)?;
    let tensors = (&Dense, &**source);
    routed::<Parted, OnHost, _, _, _, _>(Arc::clone(backend), config, tensors, held, open)
}

/// The same, its tables in memory.
pub fn moe_on<B: Runs<Dense>>(backend: &Arc<B>, config: &Config, source: &Source) -> Moe<B> {
    moe_with(backend, config, source, &InMemory).unwrap()
}

/// The dense model of `config` on `backend`, its tensors read from `source`, or why it can't load.
pub fn dense_on<B: Runs<Dense>>(
    backend: &Arc<B>,
    config: &Config,
    source: &impl TensorSource,
) -> Result<Plain<B>> {
    let resolved = Arc::new(resolved::<DenseChoices, _>(config, &Dense, source)?);
    build_shared(resolved, Arc::clone(backend), &Dense, source, (), &InMemory)
}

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
pub fn loaded(source: &Source, config: &Config) -> Result<Moe> {
    moe_with(&Arc::new(Backend::new()), config, source, &InMemory)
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
pub fn every_expert(source: &Source, config: &Config) -> Result<Held> {
    let backend = Arc::new(Backend::new());
    let (catalog, store) = resident(&*backend, config, source)?;
    Ok((backend, catalog, store))
}

/// A catalog of every expert of `config`, and a store on `backend` that holds them: the layer that guesses' a layer after the layers'.
pub fn resident<B: rheon_core::Backend>(
    backend: &B,
    config: &Config,
    source: &Source,
) -> Result<Stored<B>> {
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
pub fn run<A: Drive<Backend>>(
    model: (&A, &A::Config),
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
    pub commit: Result<Commit>,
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

/// A step of `tokens` staged on `sequence` and encoded, as [`encode`] makes it.
pub struct Encoded<A: Drive<Backend>> {
    /// Its plan.
    pub plan: StepPlan<Backend>,
    /// The queue it was encoded to.
    pub queue: Queue,
    /// The step, to submit.
    pub step: Step<A::State, Backend>,
    /// Its bindings, which hold its scores once it has run.
    pub values: Bindings<Backend>,
}

/// Stages a step of `tokens` on `sequence` and encodes it, its layer that guesses told what `asked` says; or why encoding failed, the
/// step dropped.
pub fn encode<A: Drive<Backend>>(
    (model, config): (&A, &A::Config),
    sequence: &mut Sequence<A::State, Backend>,
    tokens: &[u32],
    (shape, scored): (StepShape, Scored),
    asked: Asked<'_>,
) -> Result<Encoded<A>> {
    let backend = Backend::new();
    let plan = A::plan(config, shape, &mut PlanCtx::new(&backend).scoring(scored))?;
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
    let queue = backend.new_queue()?;
    let mut step = Step::new(&queue);
    if asked.checked || matches!(shape, StepShape::Verify { .. }) {
        step.stage_checked(sequence, tokens.len())?;
    } else {
        step.stage(sequence, tokens.len())?;
    }

    let mut values = Bindings::new(&plan);
    let bytes = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
    values.bind(plan.inputs()[0], Bound::Buffer(Buffer::from_bytes(bytes)))?;
    if let Some((at, after)) = after {
        let bytes = after?.iter().flat_map(|t| t.to_le_bytes()).collect();
        values.bind(at, Bound::Buffer(Buffer::from_bytes(bytes)))?;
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
    )?;
    Ok(Encoded {
        plan,
        queue,
        step,
        values,
    })
}

/// As [`run`], and the guess of the token after the next, if the model guesses, as `asked` says.
pub fn guessing<A: Drive<Backend>>(
    (model, config): (&A, &A::Config),
    sequence: &mut Sequence<A::State, Backend>,
    tokens: &[u32],
    (shape, scored, accepted): (StepShape, Scored, usize),
    asked: Asked<'_>,
) -> Ran {
    let Encoded {
        plan,
        queue,
        step,
        values,
    } = encode((model, config), sequence, tokens, (shape, scored), asked).unwrap();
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
