//! The tiny GLM-5 built of its spec on a backend that `Default` makes, unquantized, with a store that evicts ([`hand`] keeps the
//! model of its hand loader); and steps of either.

use std::sync::Arc;

use crate::{
    Config, Glm5Ops, Kept, State,
    mixers::latent_cache,
    spec::{self, Glm5Choices, Route},
};
use rheon_core::{
    Backend, Commit, DType, Dense, Error, ExpertCatalog, Profile, ReadBack, Result, Sequence, Set,
    Step, TensorFile,
    ir::{Bindings, Block, Bound, PlanCtx, Scored, StepPlan, StepShape, ValueId},
    lower::{Arch, Lower},
};
use rheon_decoder::{
    Decoder, DraftJoin, Ends, Feed, Gated, Loaded, Model as Layout, Routed as Part, StateOf,
    TokenPart, Work, spec::Described,
};
use rheon_experts::{OnDemand, Recording, SourceReader};
use rheon_layers::{
    attn::{Chunk, LatentState},
    base::{CopyRows, NoTerm, Picker, load},
    ffn::SwigluParams,
    moe::{MoeBlock, MoeRouter, OnHost, Own, RouteSteps, Swiglu},
    ssm::DeltaState,
};
use rheon_mixers::{Or, TokenMixer, delta_state};
use rheon_states::{Held, Place};

use super::{Decoded, EXPERTS, built, document, weights};

/// Wrong state variant in a fixture.
#[derive(Debug, thiserror::Error)]
pub enum StateError {
    /// The fixture expected delta state.
    #[error("latent attention's state")]
    Latent,
    /// The fixture expected latent state.
    #[error("delta attention's state")]
    Delta,
}

/// A backend the model loads on, routed by either of its routes. Each helper makes its own with `Default`, so any instance must do
/// for another's buffers, as the CPU's do. One that has to be handed over, as a device's, has the model of [`steps`](super::steps).
pub trait Loads:
    Glm5Ops<Dense> + MoeBlock<Swiglu, Dense> + MoeRouter + RouteSteps + ReadBack + Default
{
}

impl<B> Loads for B where
    B: Glm5Ops<Dense> + MoeBlock<Swiglu, Dense> + MoeRouter + RouteSteps + ReadBack + Default
{
}

/// The model's routed experts.
pub type Routed = Set<Swiglu, Dense, Own>;
/// A store that loads them as they are asked for, from memory.
pub type Store<B> = OnDemand<B, SourceReader<Routed, TensorFile>>;
/// The model with terms `T`.
pub type Termed<B, T> =
    Decoder<Described<Glm5Choices, Dense>, B, Part<B, Routed, Route, Store<B>, OnHost>, T>;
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

/// The catalog of the model's routed experts, as its spec's records name them.
pub fn catalog() -> Arc<ExpertCatalog<Routed>> {
    catalog_of(&config(DType::F32))
}

/// The same, for `config`.
pub fn catalog_of(config: &Config) -> Arc<ExpertCatalog<Routed>> {
    Arc::new(spec::catalog(config, &Dense, &weights()).unwrap())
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
pub fn model<B: Loads>(t: DType) -> Model<B> {
    model_of(&config(t))
}

/// The model, of `config`.
pub fn model_of<B: Loads>(config: &Config) -> Model<B> {
    let weights = weights();
    model_holding(
        config,
        &weights,
        store(catalog_of(config), weights.clone(), SLOTS),
    )
}

/// The model of `config`, its tensors in `weights`, its experts held by `store`, of its own catalog.
fn model_holding<B: Loads>(config: &Config, weights: &TensorFile, store: Store<B>) -> Model<B> {
    let catalog = Arc::new(spec::catalog(config, &Dense, weights).unwrap());
    let backend = Arc::new(B::default());
    built::<Route, OnHost, _, _, _>(backend, config, (&Dense, weights), (catalog, store)).unwrap()
}

/// A model whose layer 3 guesses further ahead, with guessing on. In the native profile, how steps are cut changes nothing.
pub fn guessing_model<B: Loads>() -> Model<B> {
    guessing_model_of(&weights())
}

/// The same, of `weights`.
pub fn guessing_model_of<B: Loads>(weights: &TensorFile) -> Model<B> {
    guessing_model_holding(weights, SLOTS)
}

/// The same, its store holding `slots` experts at once.
pub fn guessing_model_holding<B: Loads>(weights: &TensorFile, slots: u32) -> Model<B> {
    guessing_model_recorded(weights, slots, None)
}

/// The same, its store noting its loads in `recording`, if given.
pub fn guessing_model_recorded<B: Loads>(
    weights: &TensorFile,
    slots: u32,
    recording: Option<Arc<Recording>>,
) -> Model<B> {
    let config = guessing_config();
    let mut store = store(catalog_of(&config), weights.clone(), slots);
    if let Some(recording) = recording {
        store = store.with_recording(recording);
    }
    model_holding(&config, weights, store)
}

/// The settings of [`guessing_model`]: with a layer that guesses, guessing, in the native profile.
pub fn guessing_config() -> Config {
    Config {
        guessing: true,
        ..drafting(DType::F32).with_profile(Profile::Native)
    }
}

/// The same models, loaded by the hand loader.
pub mod hand {
    use std::sync::Arc;

    use rheon_core::{DType, Dense, ExpertCatalog, Result, TensorFile};
    use rheon_layers::{base::NoTerm, moe::OnHost};

    use super::{Loads, Routed, SLOTS, Store, config, guessing_config, store};
    use crate::{Checkpoint, Config, Glm5, Preset, testing::weights};

    /// The model with terms `T`.
    pub type Termed<B, T> = Glm5<B, Preset<Dense>, Store<B>, OnHost, T>;
    /// The model.
    pub type Model<B> = Termed<B, NoTerm>;

    /// The catalog of the model's routed experts for `config`, as the hand loader names them.
    pub fn catalog_of(config: &Config) -> Arc<ExpertCatalog<Routed>> {
        Arc::new(crate::catalog(config, &Dense, &weights()).unwrap())
    }

    /// The model, its activations of type `t`.
    pub fn model<B: Loads>(t: DType) -> Model<B> {
        model_of(config(t))
    }

    /// The model, of `config`.
    pub fn model_of<B: Loads>(config: Config) -> Model<B> {
        let catalog = catalog_of(&config);
        let (dense, weights) = (Dense, weights());
        let experts = store(Arc::clone(&catalog), weights.clone(), SLOTS);
        let source = Checkpoint {
            format: &dense,
            tensors: &weights,
        };
        crate::load(Arc::new(B::default()), config, source, (catalog, experts)).unwrap()
    }

    /// The model of `config` with guessing on, its own layers from the made-up weights and its layer that guesses from `drafts`.
    pub fn guessing_with<B: Loads>(mut config: Config, drafts: &TensorFile) -> Result<Model<B>> {
        config.guessing = true;
        let weights = weights();
        let catalog = Arc::new(crate::catalog(&config, &Dense, &weights)?);
        let store = store(Arc::clone(&catalog), weights.clone(), SLOTS);
        let checkpoint = |tensors| Checkpoint {
            format: &Dense,
            tensors,
        };
        let sources = (checkpoint(&weights), checkpoint(drafts));
        let routed = |_: &B, _: &ExpertCatalog<Routed>, _: &Store<B>| Ok(OnHost);
        crate::load_routed(
            Arc::new(B::default()),
            config,
            sources,
            (catalog, store),
            routed,
        )
    }

    /// A model whose layer 3 guesses further ahead, with guessing on.
    pub fn guessing_model<B: Loads>() -> Model<B> {
        let config = guessing_config();
        let catalog = catalog_of(&config);
        let weights = weights();
        let experts = store(Arc::clone(&catalog), weights.clone(), SLOTS);
        let source = Checkpoint {
            format: &Dense,
            tensors: &weights,
        };
        crate::load(Arc::new(B::default()), config, source, (catalog, experts)).unwrap()
    }
}

/// The plan of a step of `shape` of `model`, built of its spec or by hand, every row scored.
pub fn plan<B: Loads, A: Decoded<B>>(model: &A, shape: StepShape) -> StepPlan<B> {
    plan_scoring(model, shape, Scored::Every)
}

/// The plan of a step of `shape`, the rows that `scored` says scored.
pub fn plan_scoring<B: Loads, A: Decoded<B>>(
    model: &A,
    shape: StepShape,
    scored: Scored,
) -> StepPlan<B> {
    let backend = B::default();
    let mut cx = PlanCtx::new(&backend).scoring(scored);
    A::plan(model.settings(), shape, &mut cx).unwrap()
}

/// Runs a step of `tokens`, which holds `each[i]` tokens for sequence `i`. Returns the logits' bytes, and how the step kept its
/// first `accepted` tokens.
pub fn step<B, A>(
    model: &A,
    shape: StepShape,
    tokens: &[u32],
    sequences: &mut [&mut Seq<B>],
    each: &[usize],
    accepted: &[usize],
) -> Result<(Vec<u8>, Vec<Commit>)>
where
    B: Loads,
    A: Decoded<B>,
    for<'a> Picker<'a, B>: Lower<B, State<B>>,
{
    let plan = plan(model, shape);
    step_of(model, &plan, tokens, sequences, (each, accepted))
}

/// The same, of `plan`.
pub fn step_of<B, A>(
    model: &A,
    plan: &StepPlan<B>,
    tokens: &[u32],
    sequences: &mut [&mut Seq<B>],
    (each, accepted): (&[usize], &[usize]),
) -> Result<(Vec<u8>, Vec<Commit>)>
where
    B: Loads,
    A: Decoded<B>,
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
    let (cuts, landings) = model.cuts(plan);
    let mut landings = landings.iter();
    let members: Vec<&Seq<B>> = sequences.iter().map(|s| &**s).collect();
    let (dtype, width) = model.scores();
    let picker = Picker {
        backend: &backend,
        dtype,
        width,
    };
    step.encode_segmented(
        &queue,
        plan,
        &(Arch(model), picker),
        &mut values,
        &members,
        &cuts,
        |done, values| {
            let landing = landings.next().expect("a landing per cut");
            model.land(done, landing, values)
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
pub fn decode<B, A>(model: &A, sequence: &mut Seq<B>, tokens: &[u32]) -> Vec<u8>
where
    B: Loads,
    A: Decoded<B>,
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
pub fn sequence<B: Loads>(model: &impl Decoded<B>) -> Seq<B> {
    Sequence::new(model.empty().unwrap())
}

/// Delta attention's state of a sequence, of the model's states, as the stage that writes it holds it.
pub fn delta_of<B: Backend>(held: Held<'_, B, Kept>) -> Result<DeltaState<'_, B>> {
    match held.inner()?.split() {
        Or::First(held) => delta_state(held),
        Or::Second(_) => Err(Error::contract(StateError::Latent)),
    }
}

/// Latent attention's caches of a sequence, of the model's states, as [`latent_cache`] gives them.
pub fn latent_of<'a, B: CopyRows>(
    held: Held<'a, B, Kept>,
    to: (&B, &mut B::Batch),
    chunks: impl FnOnce(Place) -> Vec<Chunk>,
) -> Result<LatentState<'a, B>> {
    match held.inner()?.split() {
        Or::Second(held) => latent_cache(held, to, chunks),
        Or::First(_) => Err(Error::contract(StateError::Delta)),
    }
}

/// The settings of the dense layer or shared experts of layer `layer` of a model loaded as `loaded`, built of its spec or by hand, of
/// its own or its layer that guesses, if it has either.
pub fn feed_forward<M, B>(loaded: &Loaded<M, B>, layer: u16) -> Option<SwigluParams>
where
    M: Layout<Feed = Gated>,
    B: Backend,
    M::TokenMixer: TokenMixer<B, M::Quant>,
    Gated: Feed<B, M::Quant, Params = SwigluParams>,
    M::Tokens: TokenPart<B, M::Quant, StateOf<M, B>>,
    M::Ends: Ends<B, M::Quant>,
    M::Join: DraftJoin<B, M::Quant>,
{
    let at = usize::from(layer) * 2 + 1;
    let draft = (at.checked_sub(loaded.parts.len()))
        .and_then(|own| loaded.draft.as_ref()?.parts.get(own))
        .map(|part| &part.work);
    let work = loaded.parts.get(at).map(|part| &part.work).or(draft)?;
    match work {
        Work::Feed((params, _)) | Work::Experts(_, Some((params, _))) => Some(*params),
        _ => None,
    }
}

/// Where the layer that guesses begins in `plan`, if it does, and the tokens after its rows.
pub fn draft_input<B: Backend>(plan: &StepPlan<B>) -> Option<(usize, ValueId)> {
    let mut stages = plan.stages().iter().enumerate();
    stages.find_map(|(at, stage)| {
        (stage.block == Block::DraftInput).then(|| Some((at, *stage.inputs.get(1)?)))?
    })
}
