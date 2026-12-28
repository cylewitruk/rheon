//! Block-level step IR.
//!
//! Architectures emit it, plan passes rewrite it and backends lower it once per shape. Stages name the
//! values they read and write, and which states of a sequence, so dependencies (and what may overlap) follow
//! from def-use. The IR is an `enum` interpreted by `match`, never a trait object.

mod backward;

pub use backward::{
    Back, BackError, Backward, BackwardError, Fragment, FragmentError, FragmentInput,
    FragmentOutput, FragmentStage, GradientUse, Grads, Operands, Seeds, Wiring, backward,
    between_chunks, part_cuts,
};

use std::{collections::HashSet, marker::PhantomData, num::NonZeroUsize};

use crate::{
    Activations, Backend, Error, Lease, ParamUse, Picks, RecordArithmetic, Result, Routing,
};

/// A malformed stage in a step plan.
#[derive(Debug, thiserror::Error)]
pub enum StageError {
    /// The backward declaration is invalid.
    #[error("{0}")]
    Backward(#[source] BackError),
    /// A backward carries state effects belonging to its forward.
    #[error("is a backward with a forward's states")]
    ForwardState,
    /// The writer already consumed the state gradient.
    #[error("adds to a state's gradient after its writer read it")]
    LateGradient {
        /// State identifier.
        state: u16,
    },
    /// Gradient marks do not match the signature.
    #[error("declares grads that don't match its signature: {0}")]
    Grads(#[source] Error),
    /// A state occurs twice.
    #[error("uses a state twice")]
    RepeatedState {
        /// State identifier.
        state: u16,
    },
    /// Two stages write the same state.
    #[error("writes a state already written")]
    WrittenState {
        /// State identifier.
        state: u16,
    },
    /// A state is read before it is written.
    #[error("reads a state no earlier stage writes")]
    UnwrittenState {
        /// State identifier.
        state: u16,
    },
    /// Operand kinds disagree with the block signature.
    #[error("has operands that don't match its signature")]
    Operands {
        /// Required kinds.
        expected: Signature,
        /// Supplied input kinds.
        inputs: Vec<Option<ValueKind>>,
        /// Supplied output kinds.
        outputs: Vec<Option<ValueKind>>,
    },
    /// A value is read before it is written.
    #[error("reads a value no earlier stage writes")]
    UnwrittenValue {
        /// Value being read.
        value: ValueId,
    },
    /// Two stages write the same value.
    #[error("writes a value already written")]
    WrittenValue {
        /// Value being written.
        value: ValueId,
    },
    /// An output does not belong to the plan.
    #[error("writes an undeclared value")]
    UndeclaredValue {
        /// Output identifier.
        value: ValueId,
    },
}

/// Invalid stages and bindings in a step plan.
#[derive(Debug, thiserror::Error)]
pub enum PlanError {
    /// The requested stage is absent.
    #[error("no stage {at} of {count}")]
    StageIndex {
        /// Stage index.
        at: usize,
        /// Number of entries.
        count: usize,
    },
    /// A stage violates the plan contract.
    #[error("plan stage {at} ({block}) {source}")]
    Stage {
        /// Stage index.
        at: usize,
        /// Block name.
        block: &'static str,
        /// Original failure.
        source: StageError,
    },
    /// A value is unavailable or has the wrong kind.
    #[error("value {value:?} {source}")]
    Binding {
        /// Supplied value.
        value: ValueId,
        /// Original failure.
        source: BindingError,
    },
}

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
    /// A check of guessed tokens for one sequence: the held token, then `draft` guesses, a row each.
    Verify {
        /// Guesses checked, after the held token.
        draft: usize,
    },
}

/// Which rows of a prompt chunk the head scores. Other steps score every row.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Scored {
    /// Every row.
    #[default]
    Every,
    /// The last row of each sequence: the one that the next token follows.
    Last,
    /// None: a chunk that another follows.
    Nothing,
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
    /// One number per pick of a route, in its pick order: the gradient of the route's weights.
    Weights,
    /// What a part passes to later parts of the step beside its rows, such as per-row picks or masks.
    Passed,
}

/// How many values of the step a stage reads and writes beside its rows, each [`ValueKind::Passed`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Passing {
    /// Read, as earlier stages wrote them.
    pub reads: usize,
    /// Written, for later stages.
    pub writes: usize,
}

impl Passing {
    /// None either way.
    pub const NONE: Self = Self {
        reads: 0,
        writes: 0,
    };
}

impl ValueKind {
    /// The kind of a value's gradient, if it has one. Tokens and pick sets have none.
    pub const fn gradient(self) -> Option<Self> {
        match self {
            Self::Activation => Some(Self::Activation),
            Self::Mix => Some(Self::Mix),
            Self::Partial => Some(Self::Partial),
            Self::Route => Some(Self::Weights),
            Self::Tokens | Self::Picks | Self::Weights | Self::Passed => None,
        }
    }
}

/// The rows that a layer's router read, as a rank's own experts of the layer are shown them for a guesser.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Observed {
    /// None: no guesser is shown them.
    #[default]
    No,
    /// The experts' own rows, of this type: no other operand.
    X(Activations),
    /// Rows apart from the experts', of this type: a last operand.
    Apart(Activations),
}

impl Observed {
    /// Their type, if they are shown.
    pub const fn rows(self) -> Option<Activations> {
        match self {
            Self::No => None,
            Self::X(rows) | Self::Apart(rows) => Some(rows),
        }
    }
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
        /// Whether it also reads the mix of the sublayer before, written back already: a second input.
        previous: bool,
    },
    /// Writes a sublayer's output back to the streams with its mix, then enters the next sublayer.
    ResidualStep {
        /// Sublayer entered.
        next: u16,
    },
    /// Writes a sublayer's output back to the streams with its mix.
    ResidualExit {
        /// Sublayer left.
        sublayer: u16,
    },
    /// Merges the streams and normalizes them into the row an output head reads.
    ResidualMerge {
        /// The architecture's index of the norm.
        norm: u16,
        /// Whether it also reads the last sublayer's mix: a second input.
        previous: bool,
    },
    /// Attention (or a recurrent mixer in its place) for the step's tokens: its rows, then the values it reads, in; its rows, then the
    /// values it writes, out.
    Attention {
        /// Sublayer index.
        sublayer: u16,
        /// The values of the step it reads and writes beside its rows.
        passing: Passing,
    },
    /// Adds to the streams what a part makes of the step's tokens and a state of its own: streams and tokens in, streams out.
    TokenStreams {
        /// Sublayer index.
        sublayer: u16,
    },
    /// The ids by which such a part reads rows of its tables, of the step's tokens and its kept state, which it reads only: tokens in,
    /// ids out. The host reads them, and gives the rows to [`TokenRows`](Self::TokenRows).
    TokenIds {
        /// Sublayer index.
        sublayer: u16,
    },
    /// As [`TokenStreams`](Self::TokenStreams), with the rows of its tables that the host gathered: streams, tokens and rows in, streams
    /// out.
    TokenRows {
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
        /// The type of the rows it reads, where its model says: what a guesser of them is shown.
        rows: Option<Activations>,
    },
    /// Routed experts and combine, on one rank.
    Moe {
        /// Layer index.
        layer: u16,
        /// Weights the experts' products use. Chosen for the whole step, so a pass that splits the block copies it.
        arithmetic: RecordArithmetic,
        /// Whether the shared expert's output is a term of the experts' sum, before it rounds: a last input.
        shared: bool,
    },
    /// Splits a route into `parts` sets of picks (local first, then one per target).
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
        /// The rows the layer's router read, which its guesser is shown.
        observed: Observed,
    },
    /// Has another target run picks, whose per-pick outputs come back.
    Exchange {
        /// Layer index.
        layer: u16,
        /// The target, by its number.
        target: u16,
        /// As in the block it was split from.
        arithmetic: RecordArithmetic,
    },
    /// Restores `parts` sets of per-pick outputs to pick order and combines them.
    Combine {
        /// Layer index.
        layer: u16,
        /// Number of (picks, outputs) pairs.
        parts: u16,
        /// As [`Moe`](Self::Moe)'s: the shared expert's output a last input.
        shared: bool,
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
    /// Joins final rows with the embeddings of the tokens after them, as a draft's input.
    DraftInput,
    /// The last row of each sequence: of the streams, and of a mix if `mix`, a second input and output.
    LastRows {
        /// Whether it also picks a mix's rows.
        mix: bool,
    },
    /// LM head: a final row to logits.
    Head,
    /// Each row's best token from its scores, on the device ([`best_token`](crate::best_token)).
    Best,
    /// The last row's pick from its scores, chosen on the device with the step's chooser: the id, then a status.
    Choose,
    /// Statistics of each row against its targets, which an objective turns into seeds: scores (or rows) and targets in, statistics
    /// out.
    Stats {
        /// What the targets are: tokens, or rows.
        targets: ValueKind,
    },
    /// The head and [`Stats`](Self::Stats) as one stage, so that no row of scores need be held whole: final rows and targets in,
    /// statistics out.
    HeadStats {
        /// What the targets are: tokens, or rows.
        targets: ValueKind,
        /// Rows of each block it scores at once, the last one shorter; none for the whole chunk.
        block: Option<NonZeroUsize>,
    },
    /// The sum of a value's gradients from its several readers, in its inputs' order.
    GradSum {
        /// The kind of the gradients.
        kind: ValueKind,
        /// How many are added.
        parts: u16,
    },
    /// The backward of a stage: what it reads and writes is in [`Back`].
    Back(Box<Back>),
}

impl Block {
    /// The block's name, for errors.
    pub const fn name(&self) -> &'static str {
        match self {
            Self::Embed => "embed",
            Self::ResidualEnter { .. } => "residual-enter",
            Self::ResidualStep { .. } => "residual-step",
            Self::ResidualExit { .. } => "residual-exit",
            Self::ResidualMerge { .. } => "residual-merge",
            Self::Attention { .. } => "attention",
            Self::FeedForward { .. } => "feed-forward",
            Self::Add => "add",
            Self::TokenStreams { .. } => "token-streams",
            Self::TokenIds { .. } => "token-ids",
            Self::TokenRows { .. } => "token-rows",
            Self::Router { .. } => "router",
            Self::Moe { .. } => "moe",
            Self::Dispatch { .. } => "dispatch",
            Self::MoeLocal { .. } => "moe-local",
            Self::Exchange { .. } => "exchange",
            Self::Combine { .. } => "combine",
            Self::MoeShared { .. } => "moe-shared",
            Self::DraftInput => "draft-input",
            Self::LastRows { .. } => "last-rows",
            Self::Head => "head",
            Self::Best => "best",
            Self::Choose => "choose",
            Self::Stats { .. } => "stats",
            Self::HeadStats { .. } => "head-stats",
            Self::GradSum { .. } => "grad-sum",
            Self::Back(_) => "back",
        }
    }

    /// Kinds of the values the block reads and writes, in operand order.
    pub fn signature(&self) -> Signature {
        use ValueKind::{Activation, Mix, Partial, Passed, Picks, Route, Tokens};
        let (inputs, outputs) = match *self {
            Self::Embed => (vec![Tokens], vec![Activation]),
            Self::ResidualEnter { previous, .. } => {
                (and_mix(vec![Activation], previous), vec![Activation, Mix])
            }
            Self::ResidualStep { .. } => (
                vec![Activation, Activation, Mix],
                vec![Activation, Activation, Mix],
            ),
            Self::ResidualExit { .. } => (vec![Activation, Activation, Mix], vec![Activation]),
            Self::Attention { passing, .. } => {
                let reads = vec![Passed; passing.reads];
                let writes = vec![Passed; passing.writes];
                (
                    [Activation].into_iter().chain(reads).collect(),
                    [Activation].into_iter().chain(writes).collect(),
                )
            }
            Self::ResidualMerge { previous, .. } => {
                (and_mix(vec![Activation], previous), vec![Activation])
            }
            Self::LastRows { mix } => (
                and_mix(vec![Activation], mix),
                and_mix(vec![Activation], mix),
            ),
            Self::FeedForward { .. } | Self::Head => (vec![Activation], vec![Activation]),
            Self::Add => (vec![Activation, Activation], vec![Activation]),
            Self::Best | Self::Choose => (vec![Activation], vec![Tokens]),
            Self::TokenStreams { .. } | Self::DraftInput => {
                (vec![Activation, Tokens], vec![Activation])
            }
            Self::TokenIds { .. } => (vec![Tokens], vec![Tokens]),
            Self::TokenRows { .. } => (vec![Activation, Tokens, Activation], vec![Activation]),
            Self::Router { tokens: false, .. } => (vec![Activation], vec![Route]),
            Self::Router { tokens: true, .. } => (vec![Activation, Tokens], vec![Route]),
            Self::Moe { shared, .. } => (
                [Activation, Route]
                    .into_iter()
                    .chain(shared.then_some(Activation))
                    .collect(),
                vec![Activation],
            ),
            Self::MoeShared { .. } => (vec![Activation, Route], vec![Activation]),
            Self::Dispatch { parts, .. } => (vec![Route], vec![Picks; usize::from(parts)]),
            Self::MoeLocal {
                observed: Observed::Apart(_),
                ..
            } => (vec![Activation, Picks, Activation], vec![Partial]),
            Self::MoeLocal { .. } | Self::Exchange { .. } => {
                (vec![Activation, Picks], vec![Partial])
            }
            Self::Combine { parts, shared, .. } => {
                let mut inputs = vec![Route];
                for _ in 0..parts {
                    inputs.extend([Picks, Partial]);
                }
                inputs.extend(shared.then_some(Activation));
                (inputs, vec![Activation])
            }
            Self::Stats { targets } | Self::HeadStats { targets, .. } => {
                (vec![Activation, targets], vec![Activation])
            }
            Self::GradSum { kind, parts } => (vec![kind; usize::from(parts)], vec![kind]),
            Self::Back(ref back) => return back.signature(),
        };
        Signature { inputs, outputs }
    }

    /// What this block's backward needs, by default: which inputs have a gradient, and which forward values it reads. A planner may
    /// declare other [`Grads`] for a stage, as its choices make it need.
    pub fn grads(&self) -> Grads {
        let n = self.signature();
        let all = |count: usize| vec![true; count];
        let none = |count: usize| vec![false; count];
        let (differentiable, reads_inputs, reads_outputs) = match *self {
            // A trained table's rows take their gradients by the tokens' ids.
            Self::Embed => (none(1), all(1), none(1)),
            Self::TokenIds { .. }
            | Self::Best
            | Self::Choose
            | Self::Dispatch { .. }
            | Self::GradSum { .. }
            | Self::Back(_) => (
                none(n.inputs.len()),
                none(n.inputs.len()),
                none(n.outputs.len()),
            ),
            Self::ResidualEnter { .. } => {
                let inputs = n.inputs.len();
                (all(inputs), all(inputs), vec![false, true])
            }
            Self::ResidualStep { .. } => (all(3), all(3), vec![false, false, true]),
            Self::ResidualExit { .. } => (all(3), all(3), none(1)),
            // The values a mixer passes have no gradient.
            Self::Attention { passing, .. } => {
                let inputs = 1 + passing.reads;
                let mut differentiable = none(inputs);
                differentiable[0] = true;
                (differentiable, all(inputs), none(1 + passing.writes))
            }
            Self::FeedForward { .. } | Self::Head => (all(1), all(1), none(1)),
            Self::LastRows { .. } => {
                let inputs = n.inputs.len();
                (all(inputs), none(inputs), none(n.outputs.len()))
            }
            Self::Add => (all(2), none(2), none(1)),
            Self::TokenRows { .. } => (vec![true, false, false], all(3), none(1)),
            Self::Router { tokens, .. } => {
                let inputs = 1 + usize::from(tokens);
                let mut differentiable = none(inputs);
                differentiable[0] = true;
                (differentiable, all(inputs), all(1))
            }
            Self::ResidualMerge { .. } | Self::Moe { .. } | Self::MoeShared { .. } => {
                let inputs = n.inputs.len();
                (all(inputs), all(inputs), none(1))
            }
            Self::Combine { parts, shared, .. } => {
                let mut differentiable = vec![true];
                for _ in 0..parts {
                    differentiable.extend([false, true]);
                }
                differentiable.extend(shared.then_some(true));
                let inputs = differentiable.len();
                (differentiable, all(inputs), none(1))
            }
            // The router's rows, beside the experts', are only shown to a guesser: no gradient, and the backward doesn't read them.
            Self::MoeLocal {
                observed: Observed::Apart(_),
                ..
            } => (vec![true, false, false], vec![true, true, false], none(1)),
            Self::TokenStreams { .. }
            | Self::DraftInput
            | Self::MoeLocal { .. }
            | Self::Exchange { .. }
            | Self::Stats { .. }
            | Self::HeadStats { .. } => (vec![true, false], all(2), none(1)),
        };
        Grads {
            differentiable,
            reads_inputs,
            reads_outputs,
            again: false,
        }
    }

    /// Whether a backward plan may run it [again](Grads::again): it reads and writes values alone, on the device.
    const fn runs_again(&self) -> bool {
        matches!(self, Self::ResidualEnter { .. })
    }
}

/// `kinds`, then a [`ValueKind::Mix`] if `mix`.
fn and_mix(mut kinds: Vec<ValueKind>, mix: bool) -> Vec<ValueKind> {
    if mix {
        kinds.push(ValueKind::Mix);
    }
    kinds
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
    /// Its place in the plan before passes rewrote it, which a backward's sums follow. A pass gives the stages it puts in a block's
    /// place that block's.
    pub origin: u32,
    /// Trainable parameters it reads and adds gradients to.
    pub params: Vec<ParamUse>,
    /// What its backward needs.
    pub grads: Grads,
}

impl Stage {
    /// A stage of `block` at place `origin`, using no trainable parameters, with its block's [`Grads`].
    pub fn new(
        block: Block,
        lane: Lane,
        inputs: Vec<ValueId>,
        outputs: Vec<ValueId>,
        states: Vec<StateUse>,
        origin: u32,
    ) -> Self {
        let grads = block.grads();
        Self {
            block,
            lane,
            inputs,
            outputs,
            states,
            origin,
            params: Vec::new(),
            grads,
        }
    }
}

/// The stages of one step, for backend `B`, in a valid execution order.
#[derive(Debug)]
pub struct StepPlan<B: Backend> {
    shape: StepShape,
    values: Vec<ValueKind>,
    inputs: Vec<ValueId>,
    stages: Vec<Stage>,
    fragments: Vec<Fragment>,
    training: bool,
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
            fragments: Vec::new(),
            training: false,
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

    /// Appends a stage that uses states, and returns its index. Its place is its index.
    ///
    /// # Panics
    ///
    /// If the plan already has 2^32 stages.
    pub fn push_stateful(
        &mut self,
        block: Block,
        lane: Lane,
        inputs: impl Into<Vec<ValueId>>,
        outputs: impl Into<Vec<ValueId>>,
        states: impl Into<Vec<StateUse>>,
    ) -> usize {
        let origin = u32::try_from(self.stages.len()).expect("fewer than 2^32 stages");
        self.stages.push(Stage::new(
            block,
            lane,
            inputs.into(),
            outputs.into(),
            states.into(),
            origin,
        ));
        self.stages.len() - 1
    }

    /// Declares that stage `at` reads and adds gradients to `params`.
    pub fn train(&mut self, at: usize, params: impl Into<Vec<ParamUse>>) -> Result<()> {
        let stage = self.stage_mut(at)?;
        stage.params = params.into();
        Ok(())
    }

    /// Declares what stage `at`'s backward needs, in place of its block's default.
    pub fn declare(&mut self, at: usize, grads: Grads) -> Result<()> {
        let stage = self.stage_mut(at)?;
        grads.check(&stage.block.signature())?;
        stage.grads = grads;
        Ok(())
    }

    /// Adds the backward of stages a pass put in place of a block.
    pub fn add_fragment(&mut self, fragment: Fragment) {
        self.fragments.push(fragment);
    }

    /// The backwards that passes declared.
    pub fn fragments(&self) -> &[Fragment] {
        &self.fragments
    }

    fn stage_mut(&mut self, at: usize) -> Result<&mut Stage> {
        let count = self.stages.len();
        self.stages
            .get_mut(at)
            .ok_or_else(|| Error::contract(PlanError::StageIndex { at, count }))
    }

    /// The stages, in execution order.
    pub fn stages(&self) -> &[Stage] {
        &self.stages
    }

    /// The stages, for rewriting by plan passes. Run [`validate`](Self::validate) afterwards.
    pub fn stages_mut(&mut self) -> &mut Vec<Stage> {
        &mut self.stages
    }

    /// Drops the stages that use no state and whose outputs no later stage reads, from the end of a plan whose outputs nobody wants.
    pub fn drop_unread(&mut self) {
        let mut read = HashSet::new();
        let mut kept = Vec::with_capacity(self.stages.len());
        for stage in self.stages.drain(..).rev() {
            let used = !stage.states.is_empty()
                || adds(&stage)
                || stage.outputs.iter().any(|v| read.contains(v));
            if used {
                read.extend(stage.inputs.iter().copied());
                kept.push(stage);
            }
        }
        kept.reverse();
        self.stages = kept;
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
            let effects = (0..at).filter(|&before| self.after_effects_of(at, before));
            for before in producers.chain(writers).chain(effects) {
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

    /// Whether backward stage `at` must follow stage `before` for their effects: it reads a state's gradient that `before` added to,
    /// or both add to one state's gradient or to one set of parameters, which sums in plan order.
    fn after_effects_of(&self, at: usize, before: usize) -> bool {
        let (Block::Back(this), Block::Back(that)) =
            (&self.stages[at].block, &self.stages[before].block)
        else {
            return false;
        };
        let by_state = this.states.iter().any(|mine| {
            that.states.iter().any(|theirs| {
                mine.state == theirs.state
                    && (((mine.reads || mine.adds_step) && theirs.adds_step)
                        || (mine.adds_kept && theirs.adds_kept))
            })
        });
        let mine = &self.stages[at].params;
        by_state
            || self.stages[before]
                .params
                .iter()
                .any(|used| mine.contains(used))
    }

    /// Declares that the plan is a training forward, also one that uses no trainable parameter itself (its states' kept parts lie
    /// below an earlier chunk's). A planner declares it, and the parameters its stages use, as it plans, before passes.
    pub fn for_training(&mut self) {
        self.training = true;
    }

    /// Whether the plan is a training forward: declared so, or a stage uses a trainable parameter.
    pub fn trains(&self) -> bool {
        self.training || self.stages.iter().any(|stage| !stage.params.is_empty())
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
        let mut read_gradients = Vec::new();
        for (at, stage) in self.stages.iter().enumerate() {
            let invalid = |source| {
                Error::contract(PlanError::Stage {
                    at,
                    block: stage.block.name(),
                    source,
                })
            };
            if let Block::Back(back) = &stage.block {
                back.check().map_err(|e| invalid(StageError::Backward(e)))?;
                if !stage.states.is_empty() {
                    return Err(invalid(StageError::ForwardState));
                }
                for used in &back.states {
                    if used.adds_step && read_gradients.contains(&used.state) {
                        return Err(invalid(StageError::LateGradient { state: used.state }));
                    }
                    if used.reads {
                        read_gradients.push(used.state);
                    }
                }
            }
            let sig = stage.block.signature();
            stage
                .grads
                .check(&sig)
                .map_err(|e| invalid(StageError::Grads(e)))?;
            for (n, used) in stage.states.iter().enumerate() {
                if stage.states[..n].iter().any(|u| u.state == used.state) {
                    return Err(invalid(StageError::RepeatedState { state: used.state }));
                }
                let written = states.contains(&used.state);
                match used.effect {
                    Effect::Writes if written => {
                        return Err(invalid(StageError::WrittenState { state: used.state }));
                    }
                    Effect::Writes => states.push(used.state),
                    Effect::ReadsStep if !written => {
                        return Err(invalid(StageError::UnwrittenState { state: used.state }));
                    }
                    Effect::ReadsStep | Effect::ReadsKept => {}
                }
            }
            let fits = |values: &[ValueId], expected: &[ValueKind]| {
                values
                    .iter()
                    .map(|&id| self.kind(id))
                    .eq(expected.iter().copied().map(Some))
            };
            if !fits(&stage.inputs, &sig.inputs) || !fits(&stage.outputs, &sig.outputs) {
                let kinds = |values: &[ValueId]| values.iter().map(|&id| self.kind(id)).collect();
                return Err(invalid(StageError::Operands {
                    expected: sig,
                    inputs: kinds(&stage.inputs),
                    outputs: kinds(&stage.outputs),
                }));
            }
            for value in &stage.inputs {
                if !defined.get(value.0 as usize).copied().unwrap_or(false) {
                    return Err(invalid(StageError::UnwrittenValue { value: *value }));
                }
            }
            for value in &stage.outputs {
                match defined.get_mut(value.0 as usize) {
                    Some(slot @ false) => *slot = true,
                    Some(true) => {
                        return Err(invalid(StageError::WrittenValue { value: *value }));
                    }
                    None => {
                        return Err(invalid(StageError::UndeclaredValue { value: *value }));
                    }
                }
            }
        }
        Ok(())
    }
}

/// Whether `stage` is a backward that adds to trainable parameters or to a state's gradient: an effect that keeps it, read or not.
fn adds(stage: &Stage) -> bool {
    matches!(&stage.block, Block::Back(back)
        if !stage.params.is_empty() || back.states.iter().any(|u| u.adds_step || u.adds_kept))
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

/// Values bound while lowering one plan, indexed by [`ValueId`]. Shared by every lowerer. A value is dropped when the stage after the
/// last one that reads it is lowered, or [taken](Self::take_read) by that one: what the host looks at has to be
/// [kept](Self::keep). One that no stage reads stays.
#[derive(Debug)]
pub struct Bindings<B: Backend> {
    values: Vec<Option<Bound<B>>>,
    /// The last stage that reads each value. A value kept by the caller outlives every stage.
    last: Vec<Option<usize>>,
}

impl<B: Backend> Bindings<B> {
    /// An empty table for `plan`'s values. The plan must be as it will be encoded.
    pub fn new(plan: &StepPlan<B>) -> Self {
        let mut last = vec![None; plan.value_count()];
        for (at, stage) in plan.stages().iter().enumerate() {
            for value in &stage.inputs {
                if let Some(last) = last.get_mut(value.0 as usize) {
                    *last = Some(at);
                }
            }
        }
        Self {
            values: (0..plan.value_count()).map(|_| None).collect(),
            last,
        }
    }

    /// Keeps `value` after the last stage that reads it, to be looked at.
    pub fn keep(&mut self, value: ValueId) {
        if let Some(last) = self.last.get_mut(value.0 as usize) {
            *last = Some(usize::MAX);
        }
    }

    /// Whether a stage reads `value` or the caller keeps it.
    pub fn needs(&self, value: ValueId) -> bool {
        self.last.get(value.0 as usize).is_some_and(Option::is_some)
    }

    /// Drops what `stage`, the plan's stage `at`, was the last to read.
    pub fn drop_read(&mut self, at: usize, stage: &Stage) {
        for value in &stage.inputs {
            let value = value.0 as usize;
            if self.last.get(value) == Some(&Some(at)) {
                self.values[value] = None;
            }
        }
    }

    /// Binds `value`, replacing any earlier binding.
    pub fn bind(&mut self, value: ValueId, bound: Bound<B>) -> Result<()> {
        let slot = self
            .values
            .get_mut(value.0 as usize)
            .ok_or_else(|| unbound(value, BindingError::Undeclared))?;
        *slot = Some(bound);
        Ok(())
    }

    /// Removes and returns `value`'s binding, e.g. to pass an output buffer as `&mut`.
    pub fn take(&mut self, value: ValueId) -> Result<Bound<B>> {
        self.values
            .get_mut(value.0 as usize)
            .and_then(Option::take)
            .ok_or_else(|| unbound(value, BindingError::Absent))
    }

    /// `value`'s buffer.
    pub fn buffer(&self, value: ValueId) -> Result<&B::Buffer> {
        match self.get(value)? {
            Bound::Buffer(buffer) => Ok(buffer),
            _ => Err(unbound(value, BindingError::Buffer)),
        }
    }

    /// Removes and returns `value`'s buffer, to pass it as `&mut`.
    pub fn take_buffer(&mut self, value: ValueId) -> Result<B::Buffer> {
        match self.take(value)? {
            Bound::Buffer(buffer) => Ok(buffer),
            _ => Err(unbound(value, BindingError::Buffer)),
        }
    }

    /// Removes and returns `value`'s buffer, to go on in, if stage `at` is the last that reads it: none if a later one does, or it is
    /// [kept](Self::keep), as one that the host looks at after the stage has to be.
    pub fn take_read(&mut self, at: usize, value: ValueId) -> Result<Option<B::Buffer>> {
        if self.last.get(value.0 as usize) != Some(&Some(at)) {
            return Ok(None);
        }
        self.take_buffer(value).map(Some)
    }

    /// `value`'s mix.
    pub fn mix(&self, value: ValueId) -> Result<&Mix<B>> {
        match self.get(value)? {
            Bound::Mix(mix) => Ok(mix),
            _ => Err(unbound(value, BindingError::Mix)),
        }
    }

    /// `value`'s route in device memory.
    pub fn device_route(&self, value: ValueId) -> Result<&B::Buffer> {
        match self.get(value)? {
            Bound::DeviceRoute(route) => Ok(route),
            _ => Err(unbound(value, BindingError::DeviceRoute)),
        }
    }

    /// `value`'s route.
    pub fn route(&self, value: ValueId) -> Result<&Routing> {
        match self.get(value)? {
            Bound::Route(route) => Ok(route),
            _ => Err(unbound(value, BindingError::Route)),
        }
    }

    /// `value`'s picks.
    pub fn picks(&self, value: ValueId) -> Result<&Picks> {
        match self.get(value)? {
            Bound::Picks(picks) => Ok(picks),
            _ => Err(unbound(value, BindingError::Picks)),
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
            .ok_or_else(|| unbound(value, BindingError::Absent))
    }
}

/// A binding missing or incompatible with its use.
#[derive(Debug, thiserror::Error)]
pub enum BindingError {
    /// The value is not declared.
    #[error("is not declared")]
    Undeclared,
    /// The value is not bound.
    #[error("is not bound")]
    Absent,
    /// The value is not a buffer.
    #[error("is not a buffer")]
    Buffer,
    /// The value is not a mix.
    #[error("is not a mix")]
    Mix,
    /// The value is not a route on the device.
    #[error("is not a route on the device")]
    DeviceRoute,
    /// The value is not a route.
    #[error("is not a route")]
    Route,
    /// The value is not a pick set.
    #[error("is not a pick set")]
    Picks,
}

/// Identify the binding that broke the contract.
fn unbound(value: ValueId, source: BindingError) -> Error {
    Error::contract(PlanError::Binding { value, source })
}

/// What a training plan is asked for, as its model resolved it: the parameters that train, by where the plan uses them, and the
/// rows of each block its head's statistics take, none for the whole chunk.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Training {
    /// The parameters that train.
    pub uses: Vec<ParamUse>,
    /// The rows of each block of the head's statistics.
    pub head: Option<NonZeroUsize>,
}

/// Context available to an architecture while it builds its plan.
#[derive(Debug)]
pub struct PlanCtx<'b, B: Backend> {
    backend: &'b B,
    scored: Scored,
    picked: bool,
    training: Option<Training>,
}

impl<'b, B: Backend> PlanCtx<'b, B> {
    /// Creates a context over `backend`, for plans that score every row.
    pub const fn new(backend: &'b B) -> Self {
        Self {
            backend,
            scored: Scored::Every,
            picked: false,
            training: None,
        }
    }

    /// The same, for a training plan of what `training` asks: statistics in place of scores, and the backward's parameters.
    #[must_use]
    pub fn training(mut self, training: Training) -> Self {
        self.training = Some(training);
        self
    }

    /// What a training plan is asked for, if it is one.
    pub const fn trained(&self) -> Option<&Training> {
        self.training.as_ref()
    }

    /// The same, for plans that give each scored row's best token instead of its scores, if `picked`.
    #[must_use]
    pub const fn picking(mut self, picked: bool) -> Self {
        self.picked = picked;
        self
    }

    /// Whether the plan gives each scored row's best token instead of its scores.
    pub const fn picked(&self) -> bool {
        self.picked
    }

    /// The same, for plans whose prompt chunks score the rows `scored` says.
    #[must_use]
    pub const fn scoring(mut self, scored: Scored) -> Self {
        self.scored = scored;
        self
    }

    /// Which rows of a prompt chunk the head scores.
    pub const fn scored(&self) -> Scored {
        self.scored
    }

    /// The backend the plan targets.
    pub const fn backend(&self) -> &'b B {
        self.backend
    }
}
