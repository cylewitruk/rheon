//! Lowering a step plan into backend batches.
//!
//! Each block is lowered by the crate that owns it: an architecture lowers its own blocks (through
//! [`Arch`]), and a plan pass lowers the blocks it inserts. Lowerers compose statically as tuples, tried in
//! order, and share one [`Bindings`](crate::ir::Bindings) table, so values flow between them by
//! [`ValueId`](crate::ir::ValueId).

use std::{
    collections::{BTreeMap, BTreeSet, btree_map},
    ops::Range,
};

use crate::{
    Architecture, Backend, BatchId, Error, ParamKey, Result, SequenceState,
    capability::{Stats, Trains},
    ir::{Bindings, Block, Effect, Stage, StateUse, StepPlan, StepShape},
    params::Lent,
    sequence::{StepSequence, StepSequences},
};

/// A stage cannot be lowered with the supplied captures, states or implementation.
#[derive(Debug, thiserror::Error)]
pub enum LowerError {
    /// A router's derivative was already captured.
    #[error("duplicate route capture at stage {at}")]
    Route {
        /// Stage index.
        at: usize,
    },
    /// No backward requested the capture.
    #[error("a capture of {key} at stage {at}, which no backward reads")]
    Capture {
        /// Requested key.
        key: ParamKey,
        /// Stage index.
        at: usize,
    },
    /// The stage already captured this parameter.
    #[error("{key} captured twice at stage {at}")]
    Duplicate {
        /// Requested key.
        key: ParamKey,
        /// Stage index.
        at: usize,
    },
    /// Another step's forward already kept into the captures.
    #[error("captures of another step's forward")]
    Forward,
    /// The requested state is not used.
    #[error("a stage doesn't use state {id}")]
    State {
        /// Identifier.
        id: u16,
    },
    /// The backward does not read the requested state.
    #[error("a backward stage doesn't read state {id}")]
    Gradient {
        /// Identifier.
        id: u16,
    },
    /// No lowerer owns the block.
    #[error("{block}")]
    Unowned {
        /// Block name.
        block: &'static str,
    },
    /// The block and its owner disagree about state use.
    #[error("plan stage {at} ({block}) uses states {used:?} and not {states:?}")]
    States {
        /// Stage index.
        at: usize,
        /// Block name.
        block: &'static str,
        /// Used.
        used: Vec<StateUse>,
        /// States.
        states: Vec<StateUse>,
    },
    /// The requested stages are outside the plan.
    #[error("stage range {range:?} outside the plan of {count} stages")]
    Range {
        /// Requested range.
        range: Range<usize>,
        /// Number of entries.
        count: usize,
    },
}

/// What a lowerer works with.
pub struct LowerCx<'a, B: Backend, S: SequenceState> {
    shape: StepShape,
    /// Values bound so far.
    pub values: &'a mut Bindings<B>,
    /// The batch being encoded. Lowerers encode into it and must not replace it; the step checks.
    pub batch: &'a mut B::Batch,
    /// Sequences in the step.
    pub sequences: StageSequences<'a, B, S>,
    /// The place in its plan of the stage being lowered.
    pub at: usize,
    /// What a training step's forward keeps for its backward: none in any other step.
    pub captures: Option<&'a mut Captures<B>>,
}

/// What a training step's forward keeps for its backward, beside the values of its plans: each buffer by its forward stage's place
/// in the plan the step runs and a trained record's key. It wants only what the backward reads: the trained keys a stage's
/// lowering names, of stages whose backward the backward plan runs.
pub struct Captures<B: Backend> {
    stages: BTreeSet<usize>,
    keys: BTreeSet<ParamKey>,
    kept: BTreeMap<usize, BTreeMap<ParamKey, B::Buffer>>,
    routes: BTreeMap<usize, B::Buffer>,
    listed: BTreeSet<usize>,
    puts: usize,
    takes: usize,
    /// The step whose forward alone kept into it, and its sequences, if one did.
    forward: Option<(BatchId, usize)>,
}

impl<B: Backend> Captures<B> {
    /// What `backward`, the backward plan of a step that trains `keys`, reads.
    pub fn new(backward: &StepPlan<B>, keys: &[ParamKey]) -> Self {
        let stages = (backward.stages().iter())
            .filter_map(|stage| match &stage.block {
                Block::Back(back) => back.forward,
                _ => None,
            })
            .collect();
        Self {
            stages,
            keys: keys.iter().cloned().collect(),
            kept: BTreeMap::new(),
            routes: BTreeMap::new(),
            listed: BTreeSet::new(),
            puts: 0,
            takes: 0,
            forward: None,
        }
    }

    /// Notes `forward`, of `sequences` sequences, as the step whose forward alone keeps into it, for its backward, a step of its
    /// own. Fails if another step's did.
    pub fn kept_by(&mut self, forward: BatchId, sequences: usize) -> Result<()> {
        let noted = (forward, sequences);
        if self.forward.is_some_and(|other| other != noted) {
            return Err(Error::contract(LowerError::Forward));
        }
        self.forward = Some(noted);
        Ok(())
    }

    /// The step whose forward alone kept into it, and its sequences, if one did.
    pub const fn forward(&self) -> Option<(BatchId, usize)> {
        self.forward
    }

    /// The keys wanted of the stage at `at`.
    pub fn wanted(&self, at: usize) -> impl Iterator<Item = &ParamKey> {
        let wanted = self.stages.contains(&at).then_some(&self.keys);
        wanted.into_iter().flatten()
    }

    /// Whether the forward stage at `at` has a backward.
    pub fn reads_stage(&self, at: usize) -> bool {
        self.stages.contains(&at)
    }

    /// Keeps a router's derivative at the stage that made its route.
    pub fn put_route(&mut self, at: usize, buffer: B::Buffer) -> Result<()> {
        match self.routes.entry(at) {
            btree_map::Entry::Occupied(_) => Err(Error::contract(LowerError::Route { at })),
            btree_map::Entry::Vacant(entry) => {
                entry.insert(buffer);
                Ok(())
            }
        }
    }

    /// Takes the saved derivative of the forward route at `at`.
    pub fn take_route(&mut self, at: usize) -> Option<B::Buffer> {
        self.routes.remove(&at)
    }

    /// Notes that a routed block ran from a device route.
    pub fn note_listed(&mut self, at: usize) {
        if self.reads_stage(at) {
            self.listed.insert(at);
        }
    }

    /// Whether the routed forward block at this stage ran from a device route.
    pub fn was_listed(&self, at: usize) -> bool {
        self.listed.contains(&at)
    }

    /// Keeps `buffer` for the stage at `at` and `key`. Fails if it isn't wanted, or something is kept there.
    pub fn put(&mut self, at: usize, key: ParamKey, buffer: B::Buffer) -> Result<()> {
        if !self.stages.contains(&at) || !self.keys.contains(&key) {
            return Err(Error::contract(LowerError::Capture { key, at }));
        }
        match self.kept.entry(at).or_default().entry(key) {
            btree_map::Entry::Occupied(entry) => Err(Error::contract(LowerError::Duplicate {
                key: entry.key().clone(),
                at,
            })),
            btree_map::Entry::Vacant(entry) => {
                entry.insert(buffer);
                self.puts += 1;
                Ok(())
            }
        }
    }

    /// What is kept for the stage at `at`, by key, taken.
    pub fn take(&mut self, at: usize) -> BTreeMap<ParamKey, B::Buffer> {
        let own = self.kept.remove(&at).unwrap_or_default();
        self.takes += own.len();
        own
    }

    /// How many buffers were kept, and how many taken.
    pub const fn counts(&self) -> [usize; 2] {
        [self.puts, self.takes]
    }
}

/// The sequences of a step, as far as the stage that is lowered may use them.
pub struct StageSequences<'a, B: Backend, S: SequenceState> {
    uses: Vec<StateUse>,
    /// A backward stage's: what its forward block used, read only.
    reads: Vec<StateUse>,
    all: &'a mut StepSequences<'a, S, B>,
}

impl<'a, B: Backend, S: SequenceState> StageSequences<'a, B, S> {
    /// Tokens of all sequences: the rows of the step.
    pub fn tokens(&self) -> usize {
        self.all.tokens()
    }

    /// The sequences.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = &StepSequence<'a, S, B>> {
        self.all.iter()
    }

    /// State `id` of each sequence, which the stage must use.
    pub fn held(&mut self, id: u16) -> Result<Vec<S::Held<'_>>> {
        let used = self.uses.iter().find(|used| used.state == id);
        let used = used.ok_or_else(|| Error::contract(LowerError::State { id }))?;
        self.all.held(*used)
    }

    /// States `ids` of each sequence, which the stage must use: one list a state, in `ids`' order, of one held state a sequence.
    pub fn held_each(&mut self, ids: &[u16]) -> Result<Vec<Vec<S::Held<'_>>>> {
        let used = (ids.iter())
            .map(|&id| {
                let used = self.uses.iter().find(|used| used.state == id);
                used.copied()
                    .ok_or_else(|| Error::contract(LowerError::State { id }))
            })
            .collect::<Result<Vec<_>>>()?;
        let mut each: Vec<Vec<S::Held<'_>>> = ids.iter().map(|_| Vec::new()).collect();
        for sequence in self.all.held_each(&used)? {
            for (state, held) in each.iter_mut().zip(sequence) {
                state.push(held);
            }
        }
        Ok(each)
    }

    /// State `id` of each sequence as the forward's step left it, which a backward stage reads: the step's part where its forward
    /// block wrote or read it, none where it read only what was kept.
    pub fn read(&mut self, id: u16) -> Result<Vec<S::Held<'_>>> {
        let used = self.reads.iter().find(|used| used.state == id);
        let used = used.ok_or_else(|| Error::contract(LowerError::Gradient { id }))?;
        let effect = match used.effect {
            Effect::Writes | Effect::ReadsStep => Effect::ReadsStep,
            Effect::ReadsKept => Effect::ReadsKept,
        };
        self.all.held(StateUse { effect, ..*used })
    }
}

impl<B: Backend, S: SequenceState> LowerCx<'_, B, S> {
    /// What the step does. Arithmetic may depend on it, but not on how many sequences share the step.
    pub const fn shape(&self) -> StepShape {
        self.shape
    }
}

/// Encodes the stages it owns.
#[diagnostic::on_unimplemented(
    message = "`{Self}` can't lower blocks for sequence state `{S}` on this backend",
    label = "this doesn't implement `Lower<{B}, {S}>`"
)]
pub trait Lower<B: Backend, S: SequenceState> {
    /// Whether this lowerer encodes `block`. Checked for every stage before anything is encoded.
    fn owns(&self, block: &Block) -> bool;
    /// Whether `plan` was made with this lowerer's settings. Checked before anything is encoded.
    fn accepts(&self, plan: &StepPlan<B>) -> Result<()> {
        let _ = plan;
        Ok(())
    }
    /// States that `block`, which this lowerer [owns](Self::owns), uses. Compared with the plan's before anything is encoded.
    fn states(&self, block: &Block) -> Vec<StateUse> {
        let _ = block;
        Vec::new()
    }
    /// Encodes `stage`. Only called for a block this lowerer [owns](Self::owns).
    fn lower(&self, stage: &Stage, cx: &mut LowerCx<'_, B, S>) -> Result<()>;
}

impl<B: Backend, S: SequenceState> Lower<B, S> for () {
    fn owns(&self, _block: &Block) -> bool {
        false
    }

    fn lower(&self, stage: &Stage, _cx: &mut LowerCx<'_, B, S>) -> Result<()> {
        Err(Error::capability(LowerError::Unowned {
            block: stage.block.name(),
        }))
    }
}

impl<B: Backend, S: SequenceState, L: Lower<B, S> + ?Sized> Lower<B, S> for &L {
    fn owns(&self, block: &Block) -> bool {
        (**self).owns(block)
    }

    fn accepts(&self, plan: &StepPlan<B>) -> Result<()> {
        (**self).accepts(plan)
    }

    fn states(&self, block: &Block) -> Vec<StateUse> {
        (**self).states(block)
    }

    fn lower(&self, stage: &Stage, cx: &mut LowerCx<'_, B, S>) -> Result<()> {
        (**self).lower(stage, cx)
    }
}

/// An architecture as a lowerer of its own blocks.
pub struct Arch<'a, A>(pub &'a A);

impl<B: Backend, A: Architecture<B>> Lower<B, A::State> for Arch<'_, A> {
    fn owns(&self, block: &Block) -> bool {
        self.0.owns(block)
    }

    fn accepts(&self, plan: &StepPlan<B>) -> Result<()> {
        self.0.accepts(plan)
    }

    fn states(&self, block: &Block) -> Vec<StateUse> {
        self.0.states(block)
    }

    fn lower(&self, stage: &Stage, cx: &mut LowerCx<'_, B, A::State>) -> Result<()> {
        self.0.lower(stage, cx)
    }
}

/// An architecture as a lowerer of its forward stages that a backward plan runs [again](crate::ir::Grads::again). It doesn't check
/// the plan as a forward's, and what a stage keeps for a backward it keeps no second time.
pub struct ArchAgain<'a, A>(pub &'a A);

impl<B: Backend, A: Architecture<B>> Lower<B, A::State> for ArchAgain<'_, A> {
    fn owns(&self, block: &Block) -> bool {
        self.0.owns(block)
    }

    fn states(&self, block: &Block) -> Vec<StateUse> {
        self.0.states(block)
    }

    fn lower(&self, stage: &Stage, cx: &mut LowerCx<'_, B, A::State>) -> Result<()> {
        let captures = cx.captures.take();
        let lowered = self.0.lower(stage, cx);
        cx.captures = captures;
        lowered
    }
}

/// An architecture as a lowerer of its statistics stages.
pub struct ArchStats<'a, A>(pub &'a A);

impl<B: Backend, A: Stats<B>> Lower<B, A::State> for ArchStats<'_, A> {
    fn owns(&self, block: &Block) -> bool {
        self.0.owns_stats(block)
    }

    fn lower(&self, stage: &Stage, cx: &mut LowerCx<'_, B, A::State>) -> Result<()> {
        self.0.lower_stats(stage, cx)
    }
}

/// An architecture as a lowerer of its stages' backwards, adding its parameters' gradients to those the second lends.
pub struct ArchBack<'a, A, L>(pub &'a A, pub &'a L);

impl<B: Backend, A: Trains<B>, L: Lent<A::Grads, A::Written, A::KeptGrad>> Lower<B, A::State>
    for ArchBack<'_, A, L>
{
    fn owns(&self, block: &Block) -> bool {
        matches!(block, Block::Back(back) if self.0.owns_back(back))
    }

    /// Those its forward block uses, which it reads.
    fn states(&self, block: &Block) -> Vec<StateUse> {
        match block {
            Block::Back(back) => self.0.states(&back.of),
            _ => Vec::new(),
        }
    }

    fn lower(&self, stage: &Stage, cx: &mut LowerCx<'_, B, A::State>) -> Result<()> {
        self.0.lower_back(stage, self.1, cx)
    }
}

macro_rules! impl_lower_tuple {
    ($($l:ident),+) => {
        impl<B: Backend, S: SequenceState, $($l: Lower<B, S>),+> Lower<B, S> for ($($l,)+) {
            #[allow(non_snake_case)]
            fn owns(&self, block: &Block) -> bool {
                let ($($l,)+) = self;
                $($l.owns(block))||+
            }

            #[allow(non_snake_case)]
            fn accepts(&self, plan: &StepPlan<B>) -> Result<()> {
                let ($($l,)+) = self;
                $($l.accepts(plan)?;)+
                Ok(())
            }

            /// Those of the first lowerer that owns the block.
            #[allow(non_snake_case)]
            fn states(&self, block: &Block) -> Vec<StateUse> {
                let ($($l,)+) = self;
                $(if $l.owns(block) {
                    return $l.states(block);
                })+
                Vec::new()
            }

            /// Dispatches to the first lowerer that owns the stage's block, the same decision
            /// [`check`] makes.
            #[allow(non_snake_case)]
            fn lower(&self, stage: &Stage, cx: &mut LowerCx<'_, B, S>) -> Result<()> {
                let ($($l,)+) = self;
                $(if $l.owns(&stage.block) {
                    return $l.lower(stage, cx);
                })+
                Err(Error::capability(LowerError::Unowned { block: stage.block.name() }))
            }
        }
    };
}

impl_lower_tuple!(L1);
impl_lower_tuple!(L1, L2);
impl_lower_tuple!(L1, L2, L3);
impl_lower_tuple!(L1, L2, L3, L4);
impl_lower_tuple!(L1, L2, L3, L4, L5);
impl_lower_tuple!(L1, L2, L3, L4, L5, L6);
impl_lower_tuple!(L1, L2, L3, L4, L5, L6, L7);
impl_lower_tuple!(L1, L2, L3, L4, L5, L6, L7, L8);

/// Validates `plan` and checks that `lowerers` accept it, own every stage's block and know the states it uses, without encoding
/// anything.
pub fn check<B: Backend, S: SequenceState>(
    plan: &StepPlan<B>,
    lowerers: &impl Lower<B, S>,
) -> Result<()> {
    plan.validate()?;
    for (at, stage) in plan.stages().iter().enumerate() {
        if !lowerers.owns(&stage.block) {
            return Err(Error::capability(LowerError::Unowned {
                block: stage.block.name(),
            }));
        }
        let states = lowerers.states(&stage.block);
        // A backward's are what its forward block used, which it reads.
        let used = match &stage.block {
            Block::Back(back) => &back.reads,
            _ => &stage.states,
        };
        if *used != states {
            return Err(Error::contract(LowerError::States {
                at,
                block: stage.block.name(),
                used: used.clone(),
                states,
            }));
        }
    }
    lowerers.accepts(plan)
}

/// Encodes stages `stages` of `plan` with `lowerers` for `sequences`, each by the lowerer that owns its block. Call
/// [`check`] on the plan first.
pub fn encode<'a, B: Backend, S: SequenceState>(
    plan: &StepPlan<B>,
    stages: Range<usize>,
    lowerers: &impl Lower<B, S>,
    values: &'a mut Bindings<B>,
    batch: &'a mut B::Batch,
    (sequences, captures): (&'a mut StepSequences<'a, S, B>, Option<&'a mut Captures<B>>),
) -> Result<()> {
    let first = stages.start;
    let Some(stages) = plan.stages().get(stages.clone()) else {
        return Err(Error::contract(LowerError::Range {
            range: stages,
            count: plan.stages().len(),
        }));
    };
    let cx = &mut LowerCx {
        shape: plan.shape(),
        values,
        batch,
        sequences: StageSequences {
            uses: Vec::new(),
            reads: Vec::new(),
            all: sequences,
        },
        at: first,
        captures,
    };
    for (at, stage) in (first..).zip(stages) {
        cx.at = at;
        // Not before: the host may look at what the last one before a cut read.
        if let Some(before) = at.checked_sub(1) {
            cx.values.drop_read(before, &plan.stages()[before]);
        }
        if !lowerers.owns(&stage.block) {
            return Err(Error::capability(LowerError::Unowned {
                block: stage.block.name(),
            }));
        }
        cx.sequences.uses.clone_from(&stage.states);
        match &stage.block {
            Block::Back(back) => cx.sequences.reads.clone_from(&back.reads),
            _ => cx.sequences.reads.clear(),
        }
        lowerers.lower(stage, cx)?;
    }
    Ok(())
}
