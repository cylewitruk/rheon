//! The tiny GLM-5 loaded on a backend that `Default` makes, unquantized, with a store that evicts; and steps of it.

use std::sync::Arc;

use crate::{Config, Coverage, Glm5, Parts, Preset, State};
use rheon_core::{
    Architecture, Backend, Commit, Cut, DType, Dense, ExpertCatalog, Profile, ReadBack, Result,
    Sequence, Step, TensorFile,
    ir::{Bindings, Block, Bound, PlanCtx, Scored, StepPlan, StepShape},
    lower::{Arch, Lower},
};
use rheon_experts::{OnDemand, Recording, SourceReader};
use rheon_layers_base::{ExactTerm, Linear, NoTerm, Picker, load};
use rheon_layers_moe::{MoeRouter, OnHost};

use super::{EXPERTS, document, weights};

/// A backend the model loads on. Each helper makes its own with `Default`, so any instance must do for another's buffers, as the
/// CPU's do. One that has to be handed over, as a device's, has the model of [`steps`](super::steps).
pub trait Loads: Linear<Dense> + MoeRouter + Default {}

impl<B: Linear<Dense> + MoeRouter + Default> Loads for B {}

/// The model's routed experts.
pub type Routed = <Preset<Dense> as Parts>::Experts;
/// A store that loads them as they are asked for, from memory.
pub type Store<B> = OnDemand<B, SourceReader<Routed, TensorFile>>;
/// The model with terms `T`.
pub type Termed<B, T> = Glm5<B, Preset<Dense>, Store<B>, OnHost, T>;
/// The model.
pub type Model<B> = Termed<B, NoTerm>;
/// One of the model's sequences.
pub type Seq<B> = Sequence<State<B>, B>;

/// A prompt.
pub const TOKENS: [u32; 9] = [3, 1, 4, 1, 5, 9, 2, 6, 10];

/// The model's settings, its activations of type `t`.
pub fn config(t: DType) -> Config {
    serde_json::from_str::<Config>(&document())
        .unwrap()
        .with_dtype(t)
}

/// The same, with a layer that guesses further ahead.
pub fn drafting(t: DType) -> Config {
    let document = document().replace(
        "\"num_hidden_layers\": 3",
        "\"num_hidden_layers\": 3, \"num_nextn_predict_layers\": 1",
    );
    serde_json::from_str::<Config>(&document)
        .unwrap()
        .with_dtype(t)
}

/// The catalog of the model's routed experts.
pub fn catalog() -> Arc<ExpertCatalog<Routed>> {
    catalog_of(&config(DType::F32))
}

/// The same, for `config`.
pub fn catalog_of(config: &Config) -> Arc<ExpertCatalog<Routed>> {
    Arc::new(crate::catalog(config, &Dense, &weights()).unwrap())
}

/// How many experts a store holds: one layer's and a half, so some are evicted.
pub const SLOTS: u32 = EXPERTS as u32 * 3 / 2;

/// A store with room for [`SLOTS`] experts.
pub fn experts<B: Backend + Default>() -> Store<B> {
    store(catalog(), weights(), SLOTS)
}

/// A store of `catalog`'s experts in `weights`, with room for `slots`.
fn store<B: Backend + Default>(
    catalog: Arc<ExpertCatalog<Routed>>,
    weights: TensorFile,
    slots: u32,
) -> Store<B> {
    let reader = SourceReader::new(catalog, weights);
    OnDemand::new(Arc::new(B::default()), slots, reader).unwrap()
}

/// The model, its activations of type `t`.
pub fn model<B>(t: DType) -> Model<B>
where
    B: Loads,
{
    model_of(config(t))
}

/// The model, of `config`.
pub fn model_of<B>(config: Config) -> Model<B>
where
    B: Loads,
{
    let catalog = catalog_of(&config);
    let (dense, weights) = (Dense, weights());
    let experts = store(Arc::clone(&catalog), weights.clone(), SLOTS);
    let coverage = Coverage::default();
    let backend = Arc::new(B::default());
    Glm5::load(
        backend, config, &dense, &weights, catalog, experts, &coverage,
    )
    .unwrap()
}

/// A model whose layer 3 guesses further ahead, with guessing on. In the native profile, how steps are cut changes nothing.
pub fn guessing_model<B>() -> Model<B>
where
    B: Loads,
{
    guessing_model_of(&weights())
}

/// The same, of `weights`.
pub fn guessing_model_of<B>(weights: &TensorFile) -> Model<B>
where
    B: Loads,
{
    guessing_model_holding(weights, SLOTS)
}

/// The same, its store holding `slots` experts at once.
pub fn guessing_model_holding<B>(weights: &TensorFile, slots: u32) -> Model<B>
where
    B: Loads,
{
    guessing_model_recorded(weights, slots, None)
}

/// The same, its store noting its loads in `recording`, if given.
pub fn guessing_model_recorded<B>(
    weights: &TensorFile,
    slots: u32,
    recording: Option<Arc<Recording>>,
) -> Model<B>
where
    B: Loads,
{
    let config = drafting(DType::F32).with_profile(Profile::Native);
    let catalog = catalog_of(&config);
    let mut store = store(Arc::clone(&catalog), weights.clone(), slots);
    if let Some(recording) = recording {
        store = store.with_recording(recording);
    }
    let coverage = Coverage::default();
    let backend = Arc::new(B::default());
    let model = Glm5::load(backend, config, &Dense, weights, catalog, store, &coverage);
    model
        .unwrap()
        .with_drafts(&Dense, weights, &coverage)
        .unwrap()
}

/// The plan of a step of `shape`, every row scored.
pub fn plan<B, T>(model: &Termed<B, T>, shape: StepShape) -> StepPlan<B>
where
    B: Loads,
    T: ExactTerm<B>,
    Termed<B, T>: Architecture<B, Config = Config>,
{
    plan_scoring(model, shape, Scored::Every)
}

/// The plan of a step of `shape`, the rows that `scored` says scored.
pub fn plan_scoring<B, T>(model: &Termed<B, T>, shape: StepShape, scored: Scored) -> StepPlan<B>
where
    B: Loads,
    T: ExactTerm<B>,
    Termed<B, T>: Architecture<B, Config = Config>,
{
    let backend = B::default();
    let mut cx = PlanCtx::new(&backend).scoring(scored);
    Termed::<B, T>::plan(model.config(), shape, &mut cx).unwrap()
}

/// Runs a step of `tokens`, which holds `each[i]` tokens for sequence `i`. Returns the logits' bytes, and how the step kept its
/// first `accepted` tokens.
pub fn step<B>(
    model: &Model<B>,
    shape: StepShape,
    tokens: &[u32],
    sequences: &mut [&mut Seq<B>],
    each: &[usize],
    accepted: &[usize],
) -> Result<(Vec<u8>, Vec<Commit>)>
where
    B: Loads + ReadBack,
    Model<B>: Architecture<B, Config = Config, State = State<B>>,
    for<'a> Picker<'a, B>: Lower<B, State<B>>,
{
    let plan = plan(model, shape);
    step_of(model, &plan, tokens, sequences, (each, accepted))
}

/// The same, of `plan`.
pub fn step_of<B>(
    model: &Model<B>,
    plan: &StepPlan<B>,
    tokens: &[u32],
    sequences: &mut [&mut Seq<B>],
    (each, accepted): (&[usize], &[usize]),
) -> Result<(Vec<u8>, Vec<Commit>)>
where
    B: Loads + ReadBack,
    Model<B>: Architecture<B, Config = Config, State = State<B>>,
    for<'a> Picker<'a, B>: Lower<B, State<B>>,
{
    let shape = plan.shape();
    let backend = B::default();
    let queue = backend.new_queue()?;
    let mut values = Bindings::new(plan);
    values.bind(
        plan.inputs()[0],
        Bound::Buffer(load::u32s(&backend, tokens)?),
    )?;
    let mut step = Step::new(&queue);
    for (sequence, &tokens) in sequences.iter_mut().zip(each) {
        // A check's rows may be kept in part.
        if matches!(shape, StepShape::Verify { .. }) {
            step.stage_checked(sequence, tokens)?;
        } else {
            step.stage(sequence, tokens)?;
        }
    }
    let boundaries = Model::<B>::boundaries(plan);
    let stages: Vec<_> = boundaries.iter().map(|b| Cut::Land(b.stage)).collect();
    let mut routes = boundaries.iter();
    let members: Vec<&Seq<B>> = sequences.iter().map(|s| &**s).collect();
    let picker = Picker {
        backend: &backend,
        dtype: model.config().dtype,
        width: model.config().vocab,
    };
    step.encode_segmented(
        &queue,
        plan,
        &(Arch(model), picker),
        &mut values,
        &members,
        &stages,
        |done, values| {
            let route = routes.next().expect("a boundary per route");
            model.land(done, route, values)
        },
    )?;
    drop(members);
    let commits = step.submit(&queue)?.finish(sequences, accepted)?;
    // A plan without a head scores nothing; one that picks gives its best tokens.
    let best = plan.stages().iter().find(|s| s.block == Block::Best);
    let head = best.or_else(|| plan.stages().iter().find(|s| s.block == Block::Head));
    let read = |buffer| backend.read_back(buffer);
    let logits = head.map(|head| values.buffer(head.outputs[0]).and_then(read));
    Ok((logits.transpose()?.unwrap_or_default(), commits))
}

/// Decodes `tokens` one by one, and returns all their logits.
pub fn decode<B>(model: &Model<B>, sequence: &mut Seq<B>, tokens: &[u32]) -> Vec<u8>
where
    B: Loads + ReadBack,
    Model<B>: Architecture<B, Config = Config, State = State<B>>,
    for<'a> Picker<'a, B>: Lower<B, State<B>>,
{
    tokens
        .iter()
        .flat_map(|&token| {
            let shape = StepShape::Decode { sequences: 1 };
            step(model, shape, &[token], &mut [&mut *sequence], &[1], &[1])
                .unwrap()
                .0
        })
        .collect()
}

/// A sequence of `model` that holds nothing yet.
pub fn sequence<B, T>(model: &Termed<B, T>) -> Seq<B>
where
    B: Loads,
    T: ExactTerm<B>,
{
    Sequence::new(model.state().unwrap())
}
