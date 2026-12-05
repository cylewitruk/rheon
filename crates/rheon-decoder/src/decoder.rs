use std::{mem, sync::Arc};

use rheon_core::{
    Activations, Architecture, Backend, DType, DeviceBuffer as _, Drive, Error, ExpertCatalog,
    Queue, RecordArithmetic, Result, Scoring, TensorDesc,
    ir::{
        Bindings, Block, Bound, Lane, PlanCtx, Scored, Stage, StateUse, StepPlan, StepShape,
        ValueId, ValueKind,
    },
    lower::LowerCx,
    sequence::{Boundary, Cut},
};
use rheon_layers_moe::RouteBoundary;
use rheon_layers_residual::{Residual, ResidualKind, Streams as _};
use rheon_mixers::Mixer;
use rheon_states::{State, States};

use crate::{Ends, ExpertPart, Feed, Layout, Model, NoExperts, Work};

/// What a model keeps of a sequence.
pub type StateOf<M, B> = <<M as Model>::Mixer as Mixer<B, <M as Model>::Quant>>::State;

type MixerParams<M, B> = <<M as Model>::Mixer as Mixer<B, <M as Model>::Quant>>::Params;
type MixerWeights<M, B> = <<M as Model>::Mixer as Mixer<B, <M as Model>::Quant>>::Weights;
type FeedParams<M, B> = <<M as Model>::Feed as Feed<B, <M as Model>::Quant>>::Params;
type FeedWeights<M, B> = <<M as Model>::Feed as Feed<B, <M as Model>::Quant>>::Weights;
type EndParams<M, B> = <<M as Model>::Ends as Ends<B, <M as Model>::Quant>>::Params;
type EndWeights<M, B> = <<M as Model>::Ends as Ends<B, <M as Model>::Quant>>::Weights;

/// Settings and weights of what a part does.
pub type WorkOf<M, B> =
    Work<(StateUse, MixerParams<M, B>, MixerWeights<M, B>), (FeedParams<M, B>, FeedWeights<M, B>)>;

/// A part of a model.
pub struct Part<M: Model, B: Backend>
where
    M::Mixer: Mixer<B, M::Quant>,
    M::Feed: Feed<B, M::Quant>,
{
    /// What it does.
    pub work: WorkOf<M, B>,
    /// Weights of how it joins the stream.
    pub shortcut: <M::Shortcut as ResidualKind>::Weights<B>,
}

/// A model's settings and weights, loaded.
pub struct Loaded<M: Model, B: Backend>
where
    M::Mixer: Mixer<B, M::Quant>,
    M::Feed: Feed<B, M::Quant>,
    M::Ends: Ends<B, M::Quant>,
{
    /// The states that it keeps of a sequence.
    pub states: Vec<<StateOf<M, B> as State<B>>::Params>,
    /// Its parts, as its layout has them.
    pub parts: Vec<Part<M, B>>,
    /// Settings of how parts join the stream.
    pub shortcut: <M::Shortcut as ResidualKind>::Params,
    /// Weight of the last norm, `f32`.
    pub norm: B::Buffer,
    /// The ends.
    pub ends: (EndParams<M, B>, EndWeights<M, B>),
}

/// A decoder with the choices of `M`, and routed experts `E` if it has any.
pub struct Decoder<M: Model, B: Backend, E = NoExperts>
where
    M::Mixer: Mixer<B, M::Quant>,
    M::Feed: Feed<B, M::Quant>,
    M::Ends: Ends<B, M::Quant>,
{
    backend: Arc<B>,
    config: M::Config,
    /// Its place in memory identifies the model.
    states: Arc<[<StateOf<M, B> as State<B>>::Params]>,
    loaded: Loaded<M, B>,
    experts: E,
}

impl<M: Model, B: Backend> Decoder<M, B>
where
    M::Mixer: Mixer<B, M::Quant>,
    M::Feed: Feed<B, M::Quant>,
    M::Ends: Ends<B, M::Quant>,
{
    /// A model with settings `config`, whose layout the parts of `loaded` must be, without experts.
    pub fn new(backend: Arc<B>, config: M::Config, loaded: Loaded<M, B>) -> Result<Self> {
        Self::with_experts(backend, config, loaded, NoExperts)
    }
}

impl<M: Model, B: Backend, E: ExpertPart<B, M::Quant>> Decoder<M, B, E>
where
    M::Mixer: Mixer<B, M::Quant>,
    M::Feed: Feed<B, M::Quant>,
    M::Ends: Ends<B, M::Quant>,
{
    /// A model with settings `config`, whose layout the parts of `loaded` must be, and routed experts `experts`, which must have those
    /// of each layer whose parts have experts.
    pub fn with_experts(
        backend: Arc<B>,
        config: M::Config,
        mut loaded: Loaded<M, B>,
        experts: E,
    ) -> Result<Self> {
        let layout = M::layout(&config)?;
        let parts = loaded.parts.iter().map(|part| match &part.work {
            Work::Mixer((used, ..)) => Work::Mixer(*used),
            Work::Feed(_) => Work::Feed(()),
            Work::Experts(layer, feed) => Work::Experts(*layer, feed.as_ref().map(|_| ())),
        });
        if !parts.eq(layout.iter().copied()) {
            return Err(Error::InvalidConfig(
                "a model's parts aren't those of its settings".into(),
            ));
        }
        let states = mem::take(&mut loaded.states);
        // Any shape has the same states.
        let shape = StepShape::Decode { sequences: 1 };
        let plan = plan::<B>(&layout, shape, E::TOKENS, Scored::Every)?;
        plan.validate()?;
        let written = |state| u16::try_from(state).is_ok_and(|s| plan.writer(s).is_some());
        if let Some(state) = (0..states.len()).find(|&state| !written(state)) {
            return Err(Error::InvalidConfig(format!(
                "no part writes state {state}"
            )));
        }
        let rows = Activations {
            dtype: loaded.shortcut.dtype(),
            width: loaded.shortcut.hidden(),
        };
        for part in &loaded.parts {
            if let Work::Experts(layer, _) = &part.work {
                experts.check(*layer, rows)?;
            }
            if let Work::Mixer((used, params, weights)) = &part.work {
                let state = states.get(usize::from(used.state));
                let state = state.ok_or_else(|| {
                    Error::InvalidConfig(format!("state {} of {}", used.state, states.len()))
                })?;
                M::Mixer::check(params, weights, state, used.effect)?;
            }
        }
        Ok(Self {
            backend,
            config,
            states: states.into(),
            loaded,
            experts,
        })
    }

    /// The model's routed experts.
    pub const fn experts(&self) -> &E {
        &self.experts
    }

    /// The model's settings.
    pub const fn config(&self) -> &M::Config {
        &self.config
    }

    /// The model's parts and ends.
    pub const fn loaded(&self) -> &Loaded<M, B> {
        &self.loaded
    }

    /// The states of an empty sequence.
    pub fn state(&self) -> Result<States<B, StateOf<M, B>>> {
        States::new(Arc::clone(&self.backend), Arc::clone(&self.states))
    }

    fn part(&self, at: u16) -> Result<&Part<M, B>> {
        self.loaded
            .parts
            .get(usize::from(at))
            .ok_or_else(|| Error::InvalidConfig(format!("no part {at}")))
    }
}

impl<M: Model, B, E: ExpertPart<B, M::Quant>> Architecture<B> for Decoder<M, B, E>
where
    B: Residual<M::Shortcut>,
    M::Mixer: Mixer<B, M::Quant>,
    M::Feed: Feed<B, M::Quant>,
    M::Ends: Ends<B, M::Quant>,
{
    type Config = M::Config;
    type State = States<B, StateOf<M, B>>;
    type Experts = E::Set;

    fn experts(&self) -> Option<&ExpertCatalog<E::Set>> {
        self.experts.catalog()
    }

    fn plan(config: &M::Config, shape: StepShape, cx: &mut PlanCtx<'_, B>) -> Result<StepPlan<B>> {
        if cx.picked() {
            return Err(Error::Unsupported("plans that pick the best tokens"));
        }
        plan(&M::layout(config)?, shape, E::TOKENS, cx.scored())
    }

    fn owns(&self, block: &Block) -> bool {
        let own = matches!(
            block,
            Block::Embed
                | Block::ResidualEnter { .. }
                | Block::ResidualStep { .. }
                | Block::ResidualExit
                | Block::ResidualMerge { norm: 0 }
                | Block::Attention { .. }
                | Block::FeedForward { .. }
                | Block::LastRows
                | Block::Head
        );
        own || self.experts.owns(block)
    }

    fn states(&self, block: &Block) -> Vec<StateUse> {
        let Block::Attention { sublayer } = block else {
            return Vec::new();
        };
        match self.part(*sublayer).map(|part| &part.work) {
            Ok(Work::Mixer((used, ..))) => vec![*used],
            _ => Vec::new(),
        }
    }

    fn lower(&self, stage: &Stage, cx: &mut LowerCx<'_, B, Self::State>) -> Result<()> {
        if !cx
            .sequences
            .iter()
            .all(|s| Arc::ptr_eq(s.model(), &self.states))
        {
            return Err(Error::InvalidConfig("a sequence of another model".into()));
        }
        let (b, rows) = (&*self.backend, cx.sequences.tokens());
        let (ends, shortcut) = (&self.loaded.ends, &self.loaded.shortcut);
        let row = shortcut.rows(rows);
        match &stage.block {
            Block::Embed => {
                let mut embedded = b.alloc(&row)?;
                let tokens = cx.values.buffer(stage.inputs[0])?;
                M::Ends::embed(b, cx.batch, &ends.0, &ends.1, tokens, &mut embedded)?;
                let mut streams = b.alloc(&shortcut.streams(rows))?;
                b.start(cx.batch, shortcut, &embedded, &mut streams)?;
                cx.values.bind(stage.outputs[0], Bound::Buffer(streams))
            }
            Block::Attention { sublayer } => {
                let Work::Mixer((used, params, weights)) = &self.part(*sublayer)?.work else {
                    return Err(other_kind(*sublayer));
                };
                let mut out = b.alloc(&row)?;
                let (shape, x) = (cx.shape(), cx.values.buffer(stage.inputs[0])?);
                let mut states = cx.sequences.held(used.state)?;
                M::Mixer::encode(
                    b,
                    cx.batch,
                    params,
                    weights,
                    shape,
                    x,
                    &mut states,
                    &mut out,
                )?;
                cx.values.bind(stage.outputs[0], Bound::Buffer(out))
            }
            Block::FeedForward {
                sublayer,
                arithmetic,
            } => {
                let (Work::Feed((params, weights)) | Work::Experts(_, Some((params, weights)))) =
                    &self.part(*sublayer)?.work
                else {
                    return Err(other_kind(*sublayer));
                };
                let mut out = b.alloc(&row)?;
                let x = cx.values.buffer(stage.inputs[0])?;
                M::Feed::encode(b, cx.batch, params, weights, arithmetic, x, &mut out)?;
                cx.values.bind(stage.outputs[0], Bound::Buffer(out))
            }
            block if self.experts.owns(block) => self.experts.lower(b, &row, stage, cx),
            Block::LastRows => {
                let x = cx.values.buffer(stage.inputs[0])?;
                let width = shortcut.hidden() * shortcut.dtype().size_bytes();
                let last = |at: usize| {
                    let last = at.checked_sub(1);
                    last.ok_or_else(|| Error::Shape("no last row of no rows".into()))
                };
                let mut sequences = cx.sequences.iter();
                let mut out = b.alloc_unset(&shortcut.rows(sequences.len()))?;
                if sequences.len() == 1 {
                    M::Ends::pick(b, cx.batch, x, (width, &[last(rows)?]), &mut out)?;
                } else {
                    let mut at = 0_usize;
                    let ends = sequences.by_ref().map(|sequence| {
                        at += sequence.tokens();
                        last(at)
                    });
                    let ends = ends.collect::<Result<Vec<_>>>()?;
                    M::Ends::pick(b, cx.batch, x, (width, &ends), &mut out)?;
                }
                cx.values.bind(stage.outputs[0], Bound::Buffer(out))
            }
            Block::Head => {
                let x = cx.values.buffer(stage.inputs[0])?;
                let read =
                    TensorDesc::count_rows(shortcut.dtype(), shortcut.hidden(), x.byte_len())?;
                let mut scores = b.alloc(&M::Ends::scores(&ends.0, read))?;
                M::Ends::score(b, cx.batch, &ends.0, &ends.1, x, &mut scores)?;
                cx.values.bind(stage.outputs[0], Bound::Buffer(scores))
            }
            _ => self.residual(rows, stage, cx),
        }
    }
}

impl<M: Model, B, E: ExpertPart<B, M::Quant>> Decoder<M, B, E>
where
    B: Residual<M::Shortcut>,
    M::Mixer: Mixer<B, M::Quant>,
    M::Feed: Feed<B, M::Quant>,
    M::Ends: Ends<B, M::Quant>,
{
    fn residual(
        &self,
        rows: usize,
        stage: &Stage,
        cx: &mut LowerCx<'_, B, States<B, StateOf<M, B>>>,
    ) -> Result<()> {
        let (b, shortcut) = (&*self.backend, &self.loaded.shortcut);
        let (input, output) = (&stage.inputs, &stage.outputs);
        let row = shortcut.rows(rows);
        match stage.block {
            Block::ResidualEnter { sublayer } => {
                let weights = &self.part(sublayer)?.shortcut;
                let mut entered = b.alloc(&row)?;
                let streams = cx.values.buffer(input[0])?;
                let mix = b.enter(cx.batch, shortcut, weights, streams, &mut entered)?;
                cx.values.bind(output[0], Bound::Buffer(entered))?;
                cx.values.bind(output[1], Bound::Mix(mix))
            }
            Block::ResidualStep { next } => {
                let weights = &self.part(next)?.shortcut;
                let mut streams = b.alloc(&shortcut.streams(rows))?;
                let mut entered = b.alloc(&row)?;
                let v = &*cx.values;
                let mix = b.step(
                    cx.batch,
                    shortcut,
                    weights,
                    v.buffer(input[0])?,
                    v.buffer(input[1])?,
                    v.mix(input[2])?,
                    &mut streams,
                    &mut entered,
                )?;
                cx.values.bind(output[0], Bound::Buffer(streams))?;
                cx.values.bind(output[1], Bound::Buffer(entered))?;
                cx.values.bind(output[2], Bound::Mix(mix))
            }
            Block::ResidualExit => {
                let mut streams = b.alloc(&shortcut.streams(rows))?;
                let v = &*cx.values;
                let (old, out) = (v.buffer(input[0])?, v.buffer(input[1])?);
                b.exit(cx.batch, shortcut, old, out, v.mix(input[2])?, &mut streams)?;
                cx.values.bind(output[0], Bound::Buffer(streams))
            }
            Block::ResidualMerge { .. } => {
                let mut merged = b.alloc(&row)?;
                let streams = cx.values.buffer(input[0])?;
                let norm = &self.loaded.norm;
                b.merge(cx.batch, shortcut, norm, streams, &mut merged)?;
                cx.values.bind(output[0], Bound::Buffer(merged))
            }
            _ => Err(Error::Unsupported(stage.block.name())),
        }
    }
}

/// Its steps are cut after each router whose route lands on the host.
impl<M: Model, B, E: ExpertPart<B, M::Quant>> Drive<B> for Decoder<M, B, E>
where
    B: Residual<M::Shortcut>,
    M::Mixer: Mixer<B, M::Quant>,
    M::Feed: Feed<B, M::Quant>,
    M::Ends: Ends<B, M::Quant>,
{
    type Landing = RouteBoundary;

    fn ends(&self) -> &[u32] {
        M::ends(&self.config)
    }

    fn scoring(&self) -> Scoring {
        let shortcut = &self.loaded.shortcut;
        let width = shortcut.hidden() * shortcut.dtype().size_bytes();
        Scoring {
            last_only: M::Ends::picks(&self.backend, width),
            picks: false,
        }
    }

    fn scores(&self) -> (DType, usize) {
        let scores = M::Ends::scores(&self.loaded.ends.0, 1);
        (scores.dtype, scores.shape.last().copied().unwrap_or(0))
    }

    fn cuts(&self, plan: &StepPlan<B>) -> (Vec<Cut>, Vec<RouteBoundary>) {
        self.experts.cuts(&self.backend, plan)
    }

    fn land<Q: Queue<B>>(
        &self,
        at: &mut Boundary<'_, B, Q>,
        landing: &RouteBoundary,
        values: &mut Bindings<B>,
    ) -> Result<()> {
        self.experts.land(&self.backend, at, landing, values)
    }
}

fn other_kind(part: u16) -> Error {
    Error::InvalidConfig(format!("part {part} is of another kind"))
}

/// The plan of a model that is made of `layout`, whose routers read the rows' tokens if `tokens`. A prompt chunk scores the rows that
/// `scored` says; other steps score every row.
fn plan<B: Backend>(
    layout: &Layout,
    shape: StepShape,
    tokens: bool,
    scored: Scored,
) -> Result<StepPlan<B>> {
    let mut plan = StepPlan::new(shape);
    let input = plan.input(ValueKind::Tokens);
    let [mut streams] = push(&mut plan, Block::Embed, &[input], &[]);
    // The part before: its output and mix.
    let mut pending: Option<(ValueId, ValueId)> = None;
    for (at, work) in layout.iter().enumerate() {
        let part = u16::try_from(at).map_err(|_| Error::InvalidConfig("too many parts".into()))?;
        let (entered, mix);
        match pending {
            None => {
                let enter = Block::ResidualEnter { sublayer: part };
                [entered, mix] = push(&mut plan, enter, &[streams], &[]);
            }
            Some((output, before)) => {
                let step = Block::ResidualStep { next: part };
                [streams, entered, mix] = push(&mut plan, step, &[streams, output, before], &[]);
            }
        }
        let feed = |plan: &mut StepPlan<B>| {
            let block = Block::FeedForward {
                sublayer: part,
                arithmetic: RecordArithmetic::default(),
            };
            push::<B, 1>(plan, block, &[entered], &[])[0]
        };
        let output = match work {
            Work::Mixer(used) => {
                let block = Block::Attention { sublayer: part };
                push::<B, 1>(&mut plan, block, &[entered], &[*used])[0]
            }
            Work::Feed(()) => feed(&mut plan),
            Work::Experts(layer, shared) => {
                let reads = [entered, input];
                let reads = if tokens { &reads[..] } else { &reads[..1] };
                let picks = Block::Router {
                    layer: *layer,
                    tokens,
                };
                let [route] = push(&mut plan, picks, reads, &[]);
                let moe = Block::Moe {
                    layer: *layer,
                    arithmetic: RecordArithmetic::default(),
                };
                let [experts] = push(&mut plan, moe, &[entered, route], &[]);
                if shared.is_some() {
                    let beside = feed(&mut plan);
                    push::<B, 1>(&mut plan, Block::Add, &[experts, beside], &[])[0]
                } else {
                    experts
                }
            }
        };
        pending = Some((output, mix));
    }
    if let Some((output, mix)) = pending {
        [streams] = push(&mut plan, Block::ResidualExit, &[streams, output, mix], &[]);
    }
    let [row] = push(&mut plan, Block::ResidualMerge { norm: 0 }, &[streams], &[]);
    let read = match (shape, scored) {
        (StepShape::Prefill { .. }, Scored::Nothing) => {
            // Nothing after each state's last writer is read.
            plan.drop_unread();
            return Ok(plan);
        }
        // A chunk of one row is its last.
        (StepShape::Prefill { tokens }, Scored::Last) if tokens > 1 => {
            push::<B, 1>(&mut plan, Block::LastRows, &[row], &[])[0]
        }
        _ => row,
    };
    let [_scores] = push(&mut plan, Block::Head, &[read], &[]);
    Ok(plan)
}

/// Appends `block` with fresh outputs.
fn push<B: Backend, const N: usize>(
    plan: &mut StepPlan<B>,
    block: Block,
    inputs: &[ValueId],
    states: &[StateUse],
) -> [ValueId; N] {
    let kinds = block.signature().outputs;
    let outputs: Vec<_> = kinds.into_iter().map(|kind| plan.value(kind)).collect();
    plan.push_stateful(block, Lane::Gpu, inputs, outputs.as_slice(), states);
    outputs.try_into().expect("the block's outputs")
}
