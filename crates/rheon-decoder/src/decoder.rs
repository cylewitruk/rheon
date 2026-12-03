use std::{mem, sync::Arc};

use rheon_core::{
    Architecture, Backend, Error, NoExpert, RecordArithmetic, Result, Set,
    ir::{Block, Bound, Lane, PlanCtx, Stage, StateUse, StepPlan, StepShape, ValueId, ValueKind},
    lower::LowerCx,
};
use rheon_layers_residual::{Residual, ResidualKind, Streams as _};
use rheon_mixers::Mixer;
use rheon_states::{State, States};

use crate::{Ends, Feed, Layout, Model, Work};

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

/// A decoder with the choices of `M`.
pub struct Decoder<M: Model, B: Backend>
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
}

impl<M: Model, B: Backend> Decoder<M, B>
where
    M::Mixer: Mixer<B, M::Quant>,
    M::Feed: Feed<B, M::Quant>,
    M::Ends: Ends<B, M::Quant>,
{
    /// A model with settings `config`, whose layout the parts of `loaded` must be.
    pub fn new(backend: Arc<B>, config: M::Config, mut loaded: Loaded<M, B>) -> Result<Self> {
        let layout = M::layout(&config)?;
        let parts = loaded.parts.iter().map(|part| match &part.work {
            Work::Mixer((used, ..)) => Work::Mixer(*used),
            Work::Feed(_) => Work::Feed(()),
        });
        if !parts.eq(layout.iter().copied()) {
            return Err(Error::InvalidConfig(
                "a model's parts aren't those of its settings".into(),
            ));
        }
        let states = mem::take(&mut loaded.states);
        // Any shape has the same states.
        let plan = plan::<B>(&layout, StepShape::Decode { sequences: 1 })?;
        plan.validate()?;
        let written = |state| u16::try_from(state).is_ok_and(|s| plan.writer(s).is_some());
        if let Some(state) = (0..states.len()).find(|&state| !written(state)) {
            return Err(Error::InvalidConfig(format!(
                "no part writes state {state}"
            )));
        }
        for part in &loaded.parts {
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
        })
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

impl<M: Model, B> Architecture<B> for Decoder<M, B>
where
    B: Residual<M::Shortcut>,
    M::Mixer: Mixer<B, M::Quant>,
    M::Feed: Feed<B, M::Quant>,
    M::Ends: Ends<B, M::Quant>,
{
    type Config = M::Config;
    type State = States<B, StateOf<M, B>>;
    type Experts = Set<NoExpert, M::Quant, ()>;

    fn plan(config: &M::Config, shape: StepShape, _: &mut PlanCtx<'_, B>) -> Result<StepPlan<B>> {
        plan(&M::layout(config)?, shape)
    }

    fn owns(&self, block: &Block) -> bool {
        matches!(
            block,
            Block::Embed
                | Block::ResidualEnter { .. }
                | Block::ResidualStep { .. }
                | Block::ResidualExit
                | Block::ResidualMerge { norm: 0 }
                | Block::Attention { .. }
                | Block::FeedForward { .. }
                | Block::Head
        )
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
                let Work::Feed((params, weights)) = &self.part(*sublayer)?.work else {
                    return Err(other_kind(*sublayer));
                };
                let mut out = b.alloc(&row)?;
                let x = cx.values.buffer(stage.inputs[0])?;
                M::Feed::encode(b, cx.batch, params, weights, arithmetic, x, &mut out)?;
                cx.values.bind(stage.outputs[0], Bound::Buffer(out))
            }
            Block::Head => {
                let mut scores = b.alloc(&M::Ends::scores(&ends.0, rows))?;
                let x = cx.values.buffer(stage.inputs[0])?;
                M::Ends::score(b, cx.batch, &ends.0, &ends.1, x, &mut scores)?;
                cx.values.bind(stage.outputs[0], Bound::Buffer(scores))
            }
            _ => self.residual(rows, stage, cx),
        }
    }
}

impl<M: Model, B> Decoder<M, B>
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

fn other_kind(part: u16) -> Error {
    Error::InvalidConfig(format!("part {part} is of another kind"))
}

/// The plan of a model that is made of `layout`.
fn plan<B: Backend>(layout: &Layout, shape: StepShape) -> Result<StepPlan<B>> {
    let mut plan = StepPlan::new(shape);
    let tokens = plan.input(ValueKind::Tokens);
    let [mut streams] = push(&mut plan, Block::Embed, &[tokens], &[]);
    // The part before: its output and mix.
    let mut pending: Option<(ValueId, ValueId)> = None;
    for (at, work) in layout.iter().enumerate() {
        let part = u16::try_from(at).map_err(|_| Error::InvalidConfig("too many parts".into()))?;
        let (input, mix);
        match pending {
            None => {
                let enter = Block::ResidualEnter { sublayer: part };
                [input, mix] = push(&mut plan, enter, &[streams], &[]);
            }
            Some((output, before)) => {
                let step = Block::ResidualStep { next: part };
                [streams, input, mix] = push(&mut plan, step, &[streams, output, before], &[]);
            }
        }
        let [output] = match work {
            Work::Mixer(used) => {
                let block = Block::Attention { sublayer: part };
                push(&mut plan, block, &[input], &[*used])
            }
            Work::Feed(()) => {
                let block = Block::FeedForward {
                    sublayer: part,
                    arithmetic: RecordArithmetic::default(),
                };
                push(&mut plan, block, &[input], &[])
            }
        };
        pending = Some((output, mix));
    }
    if let Some((output, mix)) = pending {
        [streams] = push(&mut plan, Block::ResidualExit, &[streams, output, mix], &[]);
    }
    let [row] = push(&mut plan, Block::ResidualMerge { norm: 0 }, &[streams], &[]);
    let [_scores] = push(&mut plan, Block::Head, &[row], &[]);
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
