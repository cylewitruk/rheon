//! Block-level step IR.
//!
//! Architectures emit it, plan passes rewrite it and backends lower it once per shape. Stages name the
//! values they read and write, and which states of a sequence, so dependencies (and what may overlap) follow
//! from def-use. The IR is an `enum` interpreted by `match`, never a trait object.

use std::marker::PhantomData;

use crate::{Backend, Error, Lease, Picks, RecordArithmetic, Result, Routing};

/// The shape a plan is built for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StepShape {
    /// A prompt chunk of `tokens` for one sequence.
    Prefill {
        /// Tokens in the chunk.
        tokens: usize,
    },
    /// One token for each of `sequences` sequences.
    Decode {
        /// Sequences in the batch.
        sequences: usize,
    },
    /// Speculative verification of `draft` tokens for one sequence.
    Verify {
        /// Draft tokens checked.
        draft: usize,
    },
}

/// Where a stage runs. Lanes are joined by completions, never by host waits.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Lane {
    /// GPU command queue.
    Gpu,
    /// Expert I/O pool.
    Io,
    /// Network transport.
    Nic,
    /// Host CPU.
    Cpu,
}

/// A value flowing between stages.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ValueId(u32);

/// What a value holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ValueKind {
    /// Token ids.
    Tokens,
    /// Hidden states, the streams of a residual, or logits.
    Activation,
    /// What a residual computes before a sublayer and needs to write the sublayer's output back.
    Mix,
    /// Router output: expert ids and weights per pick.
    Route,
    /// A subset of picks, e.g. those one rank owns.
    Picks,
    /// Expert outputs per pick, before combination.
    Partial,
}

/// A coarse block of work.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Block {
    /// Token embedding.
    Embed,
    /// Reads the streams into a sublayer's normalized input, and its mix.
    ResidualEnter {
        /// Sublayer entered.
        sublayer: u16,
    },
    /// Writes a sublayer's output back to the streams with its mix, then enters the next sublayer.
    ResidualStep {
        /// Sublayer entered.
        next: u16,
    },
    /// Writes a sublayer's output back to the streams with its mix.
    ResidualExit,
    /// Merges the streams and normalizes them into the row an output head reads.
    ResidualMerge {
        /// The architecture's index of the norm.
        norm: u16,
    },
    /// Attention (or a recurrent mixer in its place) for the step's tokens.
    Attention {
        /// Sublayer index.
        sublayer: u16,
    },
    /// Dense feed-forward: a layer without experts, or the shared experts beside routed ones.
    FeedForward {
        /// Sublayer index.
        sublayer: u16,
        /// Weights its products use, in the order of an expert's record.
        arithmetic: RecordArithmetic,
    },
    /// Adds two activations, first operand first.
    Add,
    /// MoE router: activation to route.
    Router {
        /// Layer index.
        layer: u16,
        /// Whether it reads the rows' tokens as well.
        tokens: bool,
    },
    /// Routed experts and combine, on one rank.
    Moe {
        /// Layer index.
        layer: u16,
        /// Weights the experts' products use. Chosen for the whole step, so a pass that splits the block copies it.
        arithmetic: RecordArithmetic,
    },
    /// Splits a route into `parts` sets of picks (local first, then one per peer).
    Dispatch {
        /// Layer index.
        layer: u16,
        /// Number of pick sets.
        parts: u16,
    },
    /// This rank's experts, producing per-pick outputs.
    MoeLocal {
        /// Layer index.
        layer: u16,
        /// As in the block it was split from.
        arithmetic: RecordArithmetic,
    },
    /// Sends picks to a peer and receives its per-pick outputs.
    Exchange {
        /// Layer index.
        layer: u16,
        /// Peer rank.
        peer: u16,
        /// As in the block it was split from.
        arithmetic: RecordArithmetic,
    },
    /// Restores `parts` sets of per-pick outputs to pick order and combines them.
    Combine {
        /// Layer index.
        layer: u16,
        /// Number of (picks, outputs) pairs.
        parts: u16,
    },
    /// Routed experts, then the shared experts' output added, fused on one rank.
    MoeShared {
        /// Layer index.
        layer: u16,
        /// Weights the routed experts' products use.
        routed: RecordArithmetic,
        /// Weights the shared experts' products use. The two can differ.
        shared: RecordArithmetic,
    },
    /// Joins a final row with the next token's embedding, as a draft's input.
    DraftInput,
    /// LM head: a final row to logits.
    Head,
}

impl Block {
    /// The block's name, for errors.
    pub const fn name(&self) -> &'static str {
        match self {
            Self::Embed => "embed",
            Self::ResidualEnter { .. } => "residual-enter",
            Self::ResidualStep { .. } => "residual-step",
            Self::ResidualExit => "residual-exit",
            Self::ResidualMerge { .. } => "residual-merge",
            Self::Attention { .. } => "attention",
            Self::FeedForward { .. } => "feed-forward",
            Self::Add => "add",
            Self::Router { .. } => "router",
            Self::Moe { .. } => "moe",
            Self::Dispatch { .. } => "dispatch",
            Self::MoeLocal { .. } => "moe-local",
            Self::Exchange { .. } => "exchange",
            Self::Combine { .. } => "combine",
            Self::MoeShared { .. } => "moe-shared",
            Self::DraftInput => "draft-input",
            Self::Head => "head",
        }
    }

    /// Kinds of the values the block reads and writes, in operand order.
    pub fn signature(&self) -> Signature {
        use ValueKind::{Activation, Mix, Partial, Picks, Route, Tokens};
        let (inputs, outputs) = match *self {
            Self::Embed => (vec![Tokens], vec![Activation]),
            Self::ResidualEnter { .. } => (vec![Activation], vec![Activation, Mix]),
            Self::ResidualStep { .. } => (
                vec![Activation, Activation, Mix],
                vec![Activation, Activation, Mix],
            ),
            Self::ResidualExit => (vec![Activation, Activation, Mix], vec![Activation]),
            Self::Attention { .. }
            | Self::FeedForward { .. }
            | Self::ResidualMerge { .. }
            | Self::Head => (vec![Activation], vec![Activation]),
            Self::Add | Self::DraftInput => (vec![Activation, Activation], vec![Activation]),
            Self::Router { tokens: false, .. } => (vec![Activation], vec![Route]),
            Self::Router { tokens: true, .. } => (vec![Activation, Tokens], vec![Route]),
            Self::Moe { .. } | Self::MoeShared { .. } => {
                (vec![Activation, Route], vec![Activation])
            }
            Self::Dispatch { parts, .. } => (vec![Route], vec![Picks; usize::from(parts)]),
            Self::MoeLocal { .. } | Self::Exchange { .. } => {
                (vec![Activation, Picks], vec![Partial])
            }
            Self::Combine { parts, .. } => {
                let mut inputs = vec![Route];
                for _ in 0..parts {
                    inputs.extend([Picks, Partial]);
                }
                (inputs, vec![Activation])
            }
        };
        Signature { inputs, outputs }
    }
}

/// Operand and result kinds of a block.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Signature {
    /// Kinds read, in order.
    pub inputs: Vec<ValueKind>,
    /// Kinds written, in order.
    pub outputs: Vec<ValueKind>,
}

/// What a stage does with a state of each sequence.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Effect {
    /// Makes the step's part of it. It may read that, and what is kept.
    Writes,
    /// Reads what is kept, and the step's part, after the stage that writes it.
    ReadsStep,
    /// Reads only what is kept.
    ReadsKept,
}

/// A state that a stage uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StateUse {
    /// The state's number in its model.
    pub state: u16,
    /// What the stage does with it.
    pub effect: Effect,
}

/// A block bound to a lane, with the values and states it reads and writes.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Stage {
    /// The work.
    pub block: Block,
    /// Where it runs.
    pub lane: Lane,
    /// Values read.
    pub inputs: Vec<ValueId>,
    /// Values written. Each value is written by exactly one stage.
    pub outputs: Vec<ValueId>,
    /// States used. A pass that rewrites the stage gives each to the one new stage that has that effect.
    pub states: Vec<StateUse>,
}

/// The stages of one step, for backend `B`, in a valid execution order.
#[derive(Debug)]
pub struct StepPlan<B: Backend> {
    shape: StepShape,
    values: Vec<ValueKind>,
    inputs: Vec<ValueId>,
    stages: Vec<Stage>,
    backend: PhantomData<fn() -> B>,
}

impl<B: Backend> StepPlan<B> {
    /// Creates an empty plan for `shape`.
    pub fn new(shape: StepShape) -> Self {
        Self {
            shape,
            values: Vec::new(),
            inputs: Vec::new(),
            stages: Vec::new(),
            backend: PhantomData,
        }
    }

    /// The shape the plan is built for.
    pub const fn shape(&self) -> StepShape {
        self.shape
    }

    /// Declares a value supplied from outside the plan.
    pub fn input(&mut self, kind: ValueKind) -> ValueId {
        let id = self.value(kind);
        self.inputs.push(id);
        id
    }

    /// Declares a value to be written by a stage.
    ///
    /// # Panics
    ///
    /// If the plan already has 2^32 values.
    pub fn value(&mut self, kind: ValueKind) -> ValueId {
        let id = ValueId(u32::try_from(self.values.len()).expect("fewer than 2^32 values"));
        self.values.push(kind);
        id
    }

    /// What `value` holds.
    pub fn kind(&self, value: ValueId) -> Option<ValueKind> {
        self.values.get(value.0 as usize).copied()
    }

    /// Appends a stage and returns its index.
    pub fn push(
        &mut self,
        block: Block,
        lane: Lane,
        inputs: impl Into<Vec<ValueId>>,
        outputs: impl Into<Vec<ValueId>>,
    ) -> usize {
        self.push_stateful(block, lane, inputs, outputs, [])
    }

    /// Appends a stage that uses states, and returns its index.
    pub fn push_stateful(
        &mut self,
        block: Block,
        lane: Lane,
        inputs: impl Into<Vec<ValueId>>,
        outputs: impl Into<Vec<ValueId>>,
        states: impl Into<Vec<StateUse>>,
    ) -> usize {
        self.stages.push(Stage {
            block,
            lane,
            inputs: inputs.into(),
            outputs: outputs.into(),
            states: states.into(),
        });
        self.stages.len() - 1
    }

    /// The stages, in execution order.
    pub fn stages(&self) -> &[Stage] {
        &self.stages
    }

    /// The stages, for rewriting by plan passes. Run [`validate`](Self::validate) afterwards.
    pub fn stages_mut(&mut self) -> &mut Vec<Stage> {
        &mut self.stages
    }

    /// Index of the stage that writes `value`; `None` for plan inputs.
    pub fn producer(&self, value: ValueId) -> Option<usize> {
        self.stages.iter().position(|s| s.outputs.contains(&value))
    }

    /// Index of the stage that writes the step's part of `state`, if one does.
    pub fn writer(&self, state: u16) -> Option<usize> {
        let writes = StateUse {
            state,
            effect: Effect::Writes,
        };
        self.stages.iter().position(|s| s.states.contains(&writes))
    }

    /// Whether stage `stage` transitively reads anything stage `other` writes, of values or states.
    pub fn depends_on(&self, stage: usize, other: usize) -> bool {
        let mut pending = vec![stage];
        let mut seen = vec![false; self.stages.len()];
        while let Some(at) = pending.pop() {
            let Stage { inputs, states, .. } = &self.stages[at];
            let read = states.iter().filter(|u| u.effect == Effect::ReadsStep);
            let writers = read.filter_map(|u| self.writer(u.state));
            let producers = inputs.iter().filter_map(|&input| self.producer(input));
            for before in producers.chain(writers) {
                if before == other {
                    return true;
                }
                if !seen[before] {
                    seen[before] = true;
                    pending.push(before);
                }
            }
        }
        false
    }

    /// Number of declared values.
    pub const fn value_count(&self) -> usize {
        self.values.len()
    }

    /// Values supplied from outside the plan.
    pub fn inputs(&self) -> &[ValueId] {
        &self.inputs
    }

    /// Checks that every stage's operands match its block's [`Signature`], that every value is written
    /// once, and that every stage reads only plan inputs or values written by earlier stages. The same for the step's part of
    /// each state, and a stage uses a state in one way.
    pub fn validate(&self) -> Result<()> {
        let mut defined = vec![false; self.values.len()];
        for &input in &self.inputs {
            defined[input.0 as usize] = true;
        }
        let mut states = Vec::new();
        for (at, stage) in self.stages.iter().enumerate() {
            for (n, used) in stage.states.iter().enumerate() {
                if stage.states[..n].iter().any(|u| u.state == used.state) {
                    return Err(invalid(at, stage, "uses a state twice"));
                }
                let written = states.contains(&used.state);
                match used.effect {
                    Effect::Writes if written => {
                        return Err(invalid(at, stage, "writes a state already written"));
                    }
                    Effect::Writes => states.push(used.state),
                    Effect::ReadsStep if !written => {
                        return Err(invalid(at, stage, "reads a state no earlier stage writes"));
                    }
                    Effect::ReadsStep | Effect::ReadsKept => {}
                }
            }
            let sig = stage.block.signature();
            let kinds =
                |values: &[ValueId]| values.iter().map(|&v| self.kind(v)).collect::<Vec<_>>();
            let expected = |want: &[ValueKind]| want.iter().copied().map(Some).collect::<Vec<_>>();
            if kinds(&stage.inputs) != expected(&sig.inputs)
                || kinds(&stage.outputs) != expected(&sig.outputs)
            {
                return Err(invalid(
                    at,
                    stage,
                    "has operands that don't match its signature",
                ));
            }
            for value in &stage.inputs {
                if !defined.get(value.0 as usize).copied().unwrap_or(false) {
                    return Err(invalid(at, stage, "reads a value no earlier stage writes"));
                }
            }
            for value in &stage.outputs {
                match defined.get_mut(value.0 as usize) {
                    Some(slot @ false) => *slot = true,
                    Some(true) => return Err(invalid(at, stage, "writes a value already written")),
                    None => return Err(invalid(at, stage, "writes an undeclared value")),
                }
            }
        }
        Ok(())
    }
}

fn invalid(at: usize, stage: &Stage, what: &str) -> Error {
    Error::InvalidConfig(format!("plan stage {at} ({:?}) {what}", stage.block))
}

/// A residual's mix.
#[derive(Debug)]
pub enum Mix<B: Backend> {
    /// A plain residual's: there is nothing to keep.
    Unit,
    /// Device memory, e.g. the write-back weights and stream mixing matrix of a hyper-connection.
    Buffers(Vec<B::Buffer>),
}

/// A value bound for lowering.
#[derive(Debug)]
pub enum Bound<B: Backend> {
    /// Device memory: activations, per-pick outputs.
    Buffer(B::Buffer),
    /// A residual's mix.
    Mix(Mix<B>),
    /// A route that is in device memory, as the router wrote it.
    DeviceRoute(B::Buffer),
    /// A route known on the host.
    Route(Routing),
    /// A subset of a route's picks.
    Picks(Picks),
    /// A part of a block that started early, until the block's output takes its place.
    Early(Early<B>),
}

/// The part of a block of experts that started before its route was known on the host.
#[derive(Debug)]
pub struct Early<B: Backend> {
    /// Each pick's output, by row and then place. Those of experts that aren't listed hold anything.
    pub outputs: B::Buffer,
    /// For each expert, whether it's listed.
    pub listed: Vec<bool>,
    /// The listed experts' leases, so that none is dropped, and loaded again, before the block has asked for all.
    pub pins: Vec<Lease<B>>,
    /// The work that writes the outputs.
    pub done: B::Completion,
}

/// Values bound while lowering one plan, indexed by [`ValueId`]. Shared by every lowerer.
#[derive(Debug)]
pub struct Bindings<B: Backend> {
    values: Vec<Option<Bound<B>>>,
}

impl<B: Backend> Bindings<B> {
    /// An empty table for `plan`'s values.
    pub fn new(plan: &StepPlan<B>) -> Self {
        Self {
            values: (0..plan.value_count()).map(|_| None).collect(),
        }
    }

    /// Binds `value`, replacing any earlier binding.
    pub fn bind(&mut self, value: ValueId, bound: Bound<B>) -> Result<()> {
        let slot = self
            .values
            .get_mut(value.0 as usize)
            .ok_or_else(|| unbound(value, "is not declared"))?;
        *slot = Some(bound);
        Ok(())
    }

    /// Removes and returns `value`'s binding, e.g. to pass an output buffer as `&mut`.
    pub fn take(&mut self, value: ValueId) -> Result<Bound<B>> {
        self.values
            .get_mut(value.0 as usize)
            .and_then(Option::take)
            .ok_or_else(|| unbound(value, "is not bound"))
    }

    /// Removes and returns `value`'s buffer.
    pub fn take_buffer(&mut self, value: ValueId) -> Result<B::Buffer> {
        match self.take(value)? {
            Bound::Buffer(buffer) => Ok(buffer),
            other => {
                self.bind(value, other)?;
                Err(unbound(value, "is not a buffer"))
            }
        }
    }

    /// `value`'s buffer.
    pub fn buffer(&self, value: ValueId) -> Result<&B::Buffer> {
        match self.get(value)? {
            Bound::Buffer(buffer) => Ok(buffer),
            _ => Err(unbound(value, "is not a buffer")),
        }
    }

    /// `value`'s mix.
    pub fn mix(&self, value: ValueId) -> Result<&Mix<B>> {
        match self.get(value)? {
            Bound::Mix(mix) => Ok(mix),
            _ => Err(unbound(value, "is not a mix")),
        }
    }

    /// `value`'s route in device memory.
    pub fn device_route(&self, value: ValueId) -> Result<&B::Buffer> {
        match self.get(value)? {
            Bound::DeviceRoute(route) => Ok(route),
            _ => Err(unbound(value, "is not a route on the device")),
        }
    }

    /// `value`'s route.
    pub fn route(&self, value: ValueId) -> Result<&Routing> {
        match self.get(value)? {
            Bound::Route(route) => Ok(route),
            _ => Err(unbound(value, "is not a route")),
        }
    }

    /// `value`'s picks.
    pub fn picks(&self, value: ValueId) -> Result<&Picks> {
        match self.get(value)? {
            Bound::Picks(picks) => Ok(picks),
            _ => Err(unbound(value, "is not a pick set")),
        }
    }

    /// Drops all that started early, and with it the leases. Steps do so when they have been encoded, or have failed to be.
    pub fn drop_early(&mut self) {
        for slot in &mut self.values {
            if matches!(slot, Some(Bound::Early(_))) {
                *slot = None;
            }
        }
    }

    /// Removes and returns what started early for `value`, if something did.
    pub fn take_early(&mut self, value: ValueId) -> Option<Early<B>> {
        let slot = self.values.get_mut(value.0 as usize)?;
        match slot.take() {
            Some(Bound::Early(early)) => Some(early),
            other => {
                *slot = other;
                None
            }
        }
    }

    fn get(&self, value: ValueId) -> Result<&Bound<B>> {
        self.values
            .get(value.0 as usize)
            .and_then(Option::as_ref)
            .ok_or_else(|| unbound(value, "is not bound"))
    }
}

fn unbound(value: ValueId, what: &str) -> Error {
    Error::InvalidConfig(format!("value {} {what}", value.0))
}

/// Context available to an architecture while it builds its plan.
#[derive(Debug)]
pub struct PlanCtx<'b, B: Backend> {
    backend: &'b B,
}

impl<'b, B: Backend> PlanCtx<'b, B> {
    /// Creates a context over `backend`.
    pub const fn new(backend: &'b B) -> Self {
        Self { backend }
    }

    /// The backend the plan targets.
    pub const fn backend(&self) -> &'b B {
        self.backend
    }
}
