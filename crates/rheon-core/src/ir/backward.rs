//! Backward plans, derived from forward ones.
//!
//! Each forward stage declares what its backward needs ([`Grads`]); a pass that puts stages in a block's place declares their backward
//! as a [`Fragment`]. [`backward`] derives the rest: which stages a gradient reaches from the seeds, which of them lie below a
//! trainable parameter, the order of every sum, and the forward values to keep.

use std::collections::{BTreeSet, HashMap, HashSet};

use crate::{Backend, Cut, Error, ParamUse, Result};

use super::{Block, Effect, Lane, Signature, Stage, StateUse, StepPlan, ValueId, ValueKind};

/// A backward block is incompatible with its forward.
#[derive(Debug, thiserror::Error)]
pub enum BackError {
    /// A backward block cannot itself be differentiated.
    #[error("is the backward of a backward")]
    Nested,
    /// The same state gradient is used twice.
    #[error("uses a state's gradient twice")]
    Duplicate {
        /// State identifier.
        state: u16,
    },
    /// The requested gradients do not match the forward block.
    #[error("has marks that don't fit its forward block")]
    Marks,
}

/// A declared backward fragment does not fit its forward plan.
#[derive(Debug, thiserror::Error)]
pub enum FragmentError {
    /// A covered value has no producer.
    #[error("a fragment covers value {value}, which no stage writes")]
    Unwritten {
        /// Supplied value.
        value: u32,
    },
    /// Two fragments claim a stage.
    #[error("two fragments cover plan stage {at} ({block})")]
    Overlap {
        /// Stage index.
        at: usize,
        /// Block name.
        block: &'static str,
    },
    /// The fragment is out of date.
    #[error(
        "a fragment's stages use parameters {declared:?}, and the stages it covers {current:?}: it is out of date"
    )]
    Parameters {
        /// Declared.
        declared: Vec<ParamUse>,
        /// Current.
        current: Vec<ParamUse>,
    },
    /// A fragment requires a gradient.
    #[error("a fragment reads no gradient")]
    NoGradient,
    /// Only one output gradient is supported.
    #[error("a fragment reads the gradients of two values")]
    SeveralGradients,
    /// The backward declaration is invalid.
    #[error("fragment stage {stage}: {source}")]
    Backward {
        /// Index in the fragment.
        stage: usize,
        /// Original failure.
        source: BackError,
    },
    /// Covered stages must have one origin.
    #[error("a fragment of place {expected} covers plan stage {at} of place {actual}")]
    Origin {
        /// Stage index.
        at: usize,
        /// Required value.
        expected: u32,
        /// Observed value.
        actual: u32,
    },
    /// A fragment covers a stateful stage.
    #[error("a fragment covers plan stage {at}, which uses a state")]
    Stateful {
        /// Stage index.
        at: usize,
    },
    /// Another stage reads a private value.
    #[error("a fragment covers value {value}, which plan stage {at} reads")]
    OutsideRead {
        /// Stage index.
        at: usize,
        /// Supplied value.
        value: u32,
    },
    /// A reader must follow the producer.
    #[error("a fragment covers value {value}, which plan stage {at}, not of a later place, reads")]
    EarlyRead {
        /// Stage index.
        at: usize,
        /// Supplied value.
        value: u32,
    },
    /// The fragment contains a forward stage.
    #[error("fragment stage {stage} ({block}) isn't a backward")]
    Forward {
        /// Index in the fragment.
        stage: usize,
        /// Block name.
        block: &'static str,
    },
    /// Fragment stages require explicit operands.
    #[error("fragment stage {stage} ({block}) isn't a declared backward")]
    Undeclared {
        /// Index in the fragment.
        stage: usize,
        /// Forward block name.
        block: &'static str,
    },
    /// Fragments do not use state gradients.
    #[error("fragment stage {stage} ({block}) uses a state's gradient")]
    GradientState {
        /// Index in the fragment.
        stage: usize,
        /// Forward block name.
        block: &'static str,
    },
    /// Operand counts disagree with the signature.
    #[error(
        "fragment stage {stage} ({block}) has {inputs} inputs and {outputs} outputs, expected {expected:?}"
    )]
    Signature {
        /// Index in the fragment.
        stage: usize,
        /// Forward block name.
        block: &'static str,
        /// Input count.
        inputs: usize,
        /// Output count.
        outputs: usize,
        /// Required value.
        expected: Signature,
    },
    /// The gradient is for a value outside the fragment.
    #[error("a fragment reads the gradient of value {value}, which no stage it covers writes")]
    ExternalGradient {
        /// Supplied value.
        value: u32,
    },
    /// The plan cannot supply a saved value.
    #[error("a fragment keeps value {value}, which the plan neither takes nor writes")]
    Saved {
        /// Supplied value.
        value: u32,
    },
    /// The input is absent or has the wrong kind.
    #[error("a fragment reads {input:?} as a {want:?}, which it isn't, or isn't yet")]
    Input {
        /// Input.
        input: FragmentInput,
        /// Required value.
        want: ValueKind,
        /// Observed value.
        actual: Option<ValueKind>,
    },
    /// A contribution must be for an external input.
    #[error(
        "a fragment contributes to value {value}, which no stage it covers reads from outside with a gradient"
    )]
    Boundary {
        /// Supplied value.
        value: u32,
    },
    /// A contribution has the wrong kind.
    #[error("a fragment contributes a {want:?} to the gradient of value {value}")]
    Kind {
        /// Supplied value.
        value: u32,
        /// Required value.
        want: ValueKind,
    },
    /// A fragment defines the same local twice.
    #[error("a fragment writes its value {value} a second time")]
    Local {
        /// Supplied value.
        value: u32,
    },
}

/// Invalid gradients, wiring or dependency order in a backward plan.
#[derive(Debug, thiserror::Error)]
pub enum BackwardError {
    /// Gradient masks must agree with the block signature.
    #[error(
        "grads of {differentiable} and {reads} flags for {inputs} inputs and {reads_outputs} for {outputs} outputs"
    )]
    Marks {
        /// Differentiable.
        differentiable: usize,
        /// Reads.
        reads: usize,
        /// Input count.
        inputs: usize,
        /// Output count.
        outputs: usize,
        /// Reads outputs.
        reads_outputs: usize,
    },
    /// A declared backward has no derived wiring.
    #[error("the wiring of a declared backward")]
    Declared,
    /// Backward operands do not match the wiring.
    #[error("a backward of {block} with {inputs} inputs and {outputs} outputs")]
    Wiring {
        /// Block name.
        block: &'static str,
        /// Input count.
        inputs: usize,
        /// Output count.
        outputs: usize,
    },
    /// The plan does not produce or accept this seed.
    #[error("seed {seed} is neither taken nor written by the plan")]
    Absent {
        /// Seed.
        seed: u32,
    },
    /// The seed cannot receive a gradient.
    #[error("seed {seed} has no gradient")]
    NoGradient {
        /// Seed.
        seed: u32,
    },
    /// The seed is internal to a fragment.
    #[error("seed {seed} is a value a fragment covers inside it")]
    Interior {
        /// Seed.
        seed: u32,
    },
    /// The seed was supplied twice.
    #[error("seed {seed} given twice")]
    Repeated {
        /// Seed.
        seed: u32,
    },
    /// The producer follows its consumer in origin order.
    #[error(
        "plan stage {at} ({block}) of place {origin} reads what stage {before} of place {producer} writes"
    )]
    Order {
        /// Stage index.
        at: usize,
        /// Block name.
        block: &'static str,
        /// Origin.
        origin: u32,
        /// Before.
        before: usize,
        /// Producer.
        producer: u32,
    },
    /// The stage can't run again in a backward plan.
    #[error(
        "plan stage {at} ({block}) can't run again: it uses a state or a parameter, or more than the device"
    )]
    Again {
        /// Stage index.
        at: usize,
        /// Block name.
        block: &'static str,
    },
    /// The value is not declared.
    #[error("value {value} isn't declared")]
    Undeclared {
        /// Supplied value.
        value: u32,
    },
    /// The contribution count cannot be represented.
    #[error("too many contributions to one gradient")]
    Contributions,
    /// The target has no gradient.
    #[error("value {value} has no gradient to contribute to")]
    NoContribution {
        /// Supplied value.
        value: u32,
    },
    /// A contribution arrived after the sum was read.
    #[error("a contribution to value {value}'s gradient after its sum was read")]
    LateContribution {
        /// Supplied value.
        value: u32,
    },
}

/// What a stage's backward needs: which of its inputs have a gradient, and which forward values it reads.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Grads {
    /// For each input, whether it has a gradient. One whose kind has none never does.
    pub differentiable: Vec<bool>,
    /// For each input, whether the backward reads it.
    pub reads_inputs: Vec<bool>,
    /// For each output, whether the backward reads it.
    pub reads_outputs: Vec<bool>,
    /// Whether the backward plan runs the stage again, before the first stage that reads what it writes, rather than have that kept.
    /// What it reads is kept then. Only for a stage that uses no state and no trainable parameter.
    pub again: bool,
}

impl Grads {
    /// Fails unless there is one flag per operand of `signature`.
    pub fn check(&self, signature: &Signature) -> Result<()> {
        let inputs = signature.inputs.len();
        if self.differentiable.len() == inputs
            && self.reads_inputs.len() == inputs
            && self.reads_outputs.len() == signature.outputs.len()
        {
            Ok(())
        } else {
            Err(Error::contract(BackwardError::Marks {
                differentiable: self.differentiable.len(),
                reads: self.reads_inputs.len(),
                inputs,
                outputs: signature.outputs.len(),
                reads_outputs: self.reads_outputs.len(),
            }))
        }
    }
}

/// What a backward stage does with the gradient of a state of each sequence. A forward stage that writes the step's part of a state
/// reads its gradient, which every stage that read that part has added to before; any stage that read the kept part adds to its
/// gradient, which the chunk before reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GradientUse {
    /// The state's number in its model.
    pub state: u16,
    /// Whether it reads the gradient of the step's part: its forward stage wrote it.
    pub reads: bool,
    /// Whether it adds to the gradient of the step's part: its forward stage read it.
    pub adds_step: bool,
    /// Whether it adds to the gradient of the kept part: its forward stage read it, and an earlier chunk's parameters lie below it.
    pub adds_kept: bool,
}

/// The backward of a stage.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Back {
    /// The forward block. Never itself a backward.
    pub of: Block,
    /// What it reads and writes.
    pub operands: Operands,
    /// The gradients of states it uses. Its stage's own [`states`](Stage::states) are empty: those are a forward's.
    pub states: Vec<GradientUse>,
    /// The states its forward block used, which it reads as the forward's step left them and never writes: its lowering's
    /// [read-only view](crate::lower::StageSequences::read).
    pub reads: Vec<StateUse>,
    /// Its forward stage's place in the plan it was derived from, after every pass; none for a declared backward.
    pub forward: Option<usize>,
}

/// Where a derived backward stage's operands are, by what each is of its forward stage.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Wiring {
    /// The gradient of each forward output, where it reads one.
    pub gradients: Vec<Option<ValueId>>,
    /// Each forward input, where it reads it.
    pub inputs: Vec<Option<ValueId>>,
    /// Each forward output, where it reads it.
    pub outputs: Vec<Option<ValueId>>,
    /// Its contribution to the gradient of each forward input, where it gives one.
    pub contributions: Vec<Option<ValueId>>,
}

impl Back {
    /// Where its stage's operands, `inputs` and `outputs`, are, as [`Operands::Derived`] orders them. Fails for a declared
    /// backward, or operands of other counts than it says.
    pub fn wiring(&self, inputs: &[ValueId], outputs: &[ValueId]) -> Result<Wiring> {
        let Operands::Derived {
            received,
            emitted,
            inputs: reads_inputs,
            outputs: reads_outputs,
        } = &self.operands
        else {
            return Err(Error::capability(BackwardError::Declared));
        };
        let mut read = inputs.iter().copied();
        let mut take = |marks: &[bool]| -> Vec<Option<ValueId>> {
            marks
                .iter()
                .map(|&m| if m { read.next() } else { None })
                .collect()
        };
        let gradients = take(received);
        let inputs_read = take(reads_inputs);
        let outputs_read = take(reads_outputs);
        let mut written = outputs.iter().copied();
        let contributions: Vec<_> = (emitted.iter())
            .map(|&m| if m { written.next() } else { None })
            .collect();
        let counted = |marks: &[bool], got: &[Option<ValueId>]| {
            marks.iter().filter(|&&m| m).count() == got.iter().flatten().count()
        };
        let whole = counted(received, &gradients)
            && counted(reads_inputs, &inputs_read)
            && counted(reads_outputs, &outputs_read)
            && counted(emitted, &contributions)
            && read.next().is_none()
            && written.next().is_none();
        if !whole {
            return Err(Error::contract(BackwardError::Wiring {
                block: self.of.name(),
                inputs: inputs.len(),
                outputs: outputs.len(),
            }));
        }
        Ok(Wiring {
            gradients,
            inputs: inputs_read,
            outputs: outputs_read,
            contributions,
        })
    }
}

/// What a backward stage reads and writes.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Operands {
    /// As [`backward`] derived them from the forward stage. It reads the gradients of the outputs `received` marks, then the
    /// inputs and the outputs its forward stage's [`Grads`] say it reads; it writes the gradients of the inputs `emitted` marks.
    Derived {
        /// For each forward output, whether its gradient is read.
        received: Vec<bool>,
        /// For each forward input, whether its gradient is written.
        emitted: Vec<bool>,
        /// For each forward input, whether it is read.
        inputs: Vec<bool>,
        /// For each forward output, whether it is read.
        outputs: Vec<bool>,
    },
    /// As a pass's [`Fragment`] declares them.
    Declared(Signature),
}

impl Back {
    /// Kinds of the values it reads and writes, in operand order.
    pub fn signature(&self) -> Signature {
        match &self.operands {
            Operands::Declared(signature) => signature.clone(),
            Operands::Derived {
                received,
                emitted,
                inputs,
                outputs,
            } => {
                let forward = self.of.signature();
                let pick = |kinds: &[ValueKind], marks: &[bool], gradient: bool| {
                    let kinds = kinds.iter().zip(marks).filter(|(_, mark)| **mark);
                    let kinds = kinds.map(|(kind, _)| {
                        if gradient {
                            kind.gradient()
                        } else {
                            Some(*kind)
                        }
                    });
                    kinds.collect::<Option<Vec<_>>>()
                };
                // `check` refuses marks on kinds without gradients; here they'd only be dropped.
                let read = [
                    pick(&forward.outputs, received, true),
                    pick(&forward.inputs, inputs, false),
                    pick(&forward.outputs, outputs, false),
                ];
                Signature {
                    inputs: read.into_iter().flatten().flatten().collect(),
                    outputs: pick(&forward.inputs, emitted, true).unwrap_or_default(),
                }
            }
        }
    }

    /// Fails for the backward of a backward, for marks that don't fit the forward block, and for a state used twice.
    pub fn check(&self) -> Result<(), BackError> {
        if matches!(self.of, Block::Back(_)) {
            return Err(BackError::Nested);
        }
        for (n, used) in self.states.iter().enumerate() {
            if self.states[..n].iter().any(|u| u.state == used.state) {
                return Err(BackError::Duplicate { state: used.state });
            }
        }
        let Operands::Derived {
            received,
            emitted,
            inputs,
            outputs,
        } = &self.operands
        else {
            return Ok(());
        };
        let forward = self.of.signature();
        let fits = |kinds: &[ValueKind], marks: &[bool], gradient: bool| {
            marks.len() == kinds.len()
                && (!gradient
                    || kinds
                        .iter()
                        .zip(marks)
                        .all(|(k, m)| !m || k.gradient().is_some()))
        };
        if fits(&forward.outputs, received, true)
            && fits(&forward.inputs, emitted, true)
            && fits(&forward.inputs, inputs, false)
            && fits(&forward.outputs, outputs, false)
        {
            Ok(())
        } else {
            Err(BackError::Marks)
        }
    }
}

/// Where a backward starts, and what lies below a parameter before the chunk.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Seeds {
    /// Forward values whose gradients are given: an objective's seeds of statistics. Each at most once.
    pub values: Vec<ValueId>,
    /// States the chunk leaves, whose step's part has a gradient the next chunk's backward gives.
    pub states: Vec<u16>,
    /// States whose kept part an earlier chunk's parameters lie below, so that the stages that read it lie below them too.
    pub kept: Vec<u16>,
}

impl Seeds {
    /// Where the backward of a chunk of a sequence starts, of `plan`, the chunk's: `values`; the states of `between` (as
    /// [`between_chunks`] gives them) it writes, which a later chunk's backward gives, unless it is the `last`; and, `after` an
    /// earlier chunk, those of them it uses, whose kept part an earlier chunk wrote.
    pub fn chunk<B: Backend>(
        plan: &StepPlan<B>,
        values: Vec<ValueId>,
        between: &[u16],
        (after, last): (bool, bool),
    ) -> Self {
        let used = |writes: bool| {
            let all = plan.stages().iter().flat_map(|stage| stage.states.iter());
            let states: BTreeSet<u16> = all
                .filter(|used| !writes || used.effect == Effect::Writes)
                .map(|used| used.state)
                .filter(|state| between.contains(state))
                .collect();
            states.into_iter().collect()
        };
        Self {
            values,
            states: if last { Vec::new() } else { used(true) },
            kept: if after { used(false) } else { Vec::new() },
        }
    }
}

/// The states whose gradient passes from a chunk of a sequence to the chunk before, of the chunks' `plans`, in order: those a
/// stage of any of them below a trainable parameter writes, also below the kept parts of these. Fails on a plan that isn't
/// [valid](StepPlan::validate).
pub fn between_chunks<B: Backend>(plans: &[&StepPlan<B>]) -> Result<Vec<u16>> {
    for plan in plans {
        plan.validate()?;
    }
    let mut between = Vec::new();
    loop {
        let reached = plans
            .iter()
            .flat_map(|plan| below_parameters(plan, &between).states);
        let next: Vec<u16> = reached.collect::<BTreeSet<u16>>().into_iter().collect();
        if next == between {
            return Ok(between);
        }
        between = next;
    }
}

/// What a fragment's stage reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FragmentInput {
    /// The gradient of a forward value, all of its contributions summed.
    Gradient(ValueId),
    /// A forward value, kept for backward or made again.
    Saved(ValueId),
    /// A value an earlier stage of the fragment wrote.
    Local(u32),
}

/// What a fragment's stage writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FragmentOutput {
    /// A contribution to a forward value's gradient, in the fragment's place.
    Contribution(ValueId),
    /// A value for a later stage of the fragment. Each is written once.
    Local(u32),
}

/// A stage of a [`Fragment`]. Its block is a [`Block::Back`] with [declared](Operands::Declared) operands.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct FragmentStage {
    /// The work.
    pub block: Block,
    /// Where it runs.
    pub lane: Lane,
    /// What it reads, in operand order.
    pub inputs: Vec<FragmentInput>,
    /// What it writes, in operand order.
    pub outputs: Vec<FragmentOutput>,
    /// Trainable parameters it reads and adds gradients to.
    pub params: Vec<ParamUse>,
}

/// The backward of the stages a pass put in a block's place, declared by the pass: its stages and the edges between them, from the
/// replaced block's output gradient to its input gradients.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Fragment {
    /// The forward stages it is the backward of, each named by a value it writes. A value is written by one stage, and stays so
    /// whatever else is declared of the stage.
    pub covers: Vec<ValueId>,
    /// The place of the block the stages replaced: its contributions' place.
    pub origin: u32,
    /// Its stages, in order.
    pub stages: Vec<FragmentStage>,
}

/// A backward plan, and how its values relate to the forward plan's.
#[derive(Debug)]
pub struct Backward<B: Backend> {
    /// The plan.
    pub plan: StepPlan<B>,
    /// Inputs of the plan that take the seeds: a forward value, and the input that takes its gradient.
    pub seeds: Vec<(ValueId, ValueId)>,
    /// Inputs of the plan that take kept forward values: a forward value, and the input that takes it. Not those that a stage
    /// run [again](Grads::again) makes.
    pub saved: Vec<(ValueId, ValueId)>,
    /// The gradient of each forward value that has one, all its contributions summed: a forward value, and the plan's value.
    pub gradients: Vec<(ValueId, ValueId)>,
}

/// Contributions to one forward value's gradient: the place of each contributor, and the value it wrote.
type Contributions = Vec<(u32, ValueId)>;

/// The place of an objective's seed: before every stage, in backward's visiting order.
const SEEDED: u32 = u32::MAX;

/// Derives the backward of `forward` from `seeds`.
///
/// A stage has a backward if a gradient reaches it from the seeds and it lies below a trainable parameter: it uses one, or reads,
/// through an input with a gradient or a state, what such a stage wrote, or the kept part of a state in [`Seeds::kept`]. Its
/// backward writes the gradients of its differentiable inputs that lie below one too. A value several stages read gets a gradient
/// from each, summed by a [`Block::GradSum`] in the order backward visits its readers in the plan before passes rewrote it: by their
/// [origins](Stage::origin), latest first, a seed before all. A forward value that a backward reads is kept, or made
/// [again](Grads::again).
pub fn backward<B: Backend>(forward: &StepPlan<B>, seeds: &Seeds) -> Result<Backward<B>> {
    forward.validate()?;
    let stages = forward.stages();
    let again = run_again(stages)?;
    let Covered { covered, outputs } = cover(forward)?;
    let trained = below_parameters(forward, &seeds.kept);

    let order = visiting_order(forward)?;
    let Reached {
        seeded,
        stages: stage_reached,
    } = reach(forward, seeds, &covered, &outputs, &trained, &order)?;

    // The plan, in backward's visiting order: a fragment where the stages it covers are.
    let mut built = Builder {
        plan: StepPlan::new(forward.shape()),
        forward,
        seeds: HashMap::new(),
        saved: HashMap::new(),
        again,
        made: HashMap::new(),
        contributions: HashMap::new(),
        gradients: HashMap::new(),
        read_absent: HashSet::new(),
        states: seeds.states.iter().copied().collect(),
    };
    for (seed, gradient) in seeded {
        let input = built.plan.input(gradient);
        built.seeds.insert(seed, input);
        built
            .contributions
            .entry(seed)
            .or_default()
            .push((SEEDED, input));
    }
    let mut fragment_built = vec![false; forward.fragments().len()];
    for &at in &order {
        if !stage_reached[at] {
            continue;
        }
        match covered[at] {
            Some(f) if !std::mem::replace(&mut fragment_built[f], true) => {
                built.fragment(&forward.fragments()[f], outputs[f], &trained)?;
            }
            Some(_) => {}
            None => built.stage((at, &stages[at]), forward, &trained, &seeds.kept)?,
        }
    }
    // Gradients of values no stage of the plan wrote (its inputs) are the plan's results too.
    let mut outstanding: Vec<_> = built.contributions.keys().copied().collect();
    outstanding.sort_unstable();
    for value in outstanding {
        built.gradient(value)?;
    }
    let Builder {
        plan,
        seeds,
        saved,
        gradients,
        ..
    } = built;
    plan.validate()?;
    let sorted = |map: HashMap<ValueId, ValueId>| {
        let mut pairs: Vec<_> = map.into_iter().collect();
        pairs.sort_unstable();
        pairs
    };
    Ok(Backward {
        plan,
        seeds: sorted(seeds),
        saved: sorted(saved),
        gradients: sorted(gradients),
    })
}

/// The stage that makes each value of `stages` that a backward plan makes [again](Grads::again). Fails for one that can't run again.
fn run_again(stages: &[Stage]) -> Result<HashMap<ValueId, usize>> {
    let mut again = HashMap::new();
    for (at, stage) in stages.iter().enumerate().filter(|(_, s)| s.grads.again) {
        if !(stage.block.runs_again() && stage.states.is_empty() && stage.params.is_empty()) {
            return Err(Error::contract(BackwardError::Again {
                at,
                block: stage.block.name(),
            }));
        }
        again.extend(stage.outputs.iter().map(|&value| (value, at)));
    }
    Ok(again)
}

/// Where `plan`, a training plan `forward` or its backward, passes from the work of one part to another's, as cuts that the host takes
/// no part in: a part begins with its [`Block::ResidualEnter`] in `forward`, the model's end with its [`Block::ResidualMerge`], and
/// what comes before the first goes with it. In a backward, sums and stages run [again](Grads::again) go with the
/// [`Block::Back`] after them, or with the last. Where a plan is cut changes what is in memory at once, and no value.
pub fn part_cuts<B: Backend>(forward: &StepPlan<B>, plan: &StepPlan<B>) -> Vec<Cut> {
    let begins = |block: &Block| {
        matches!(
            block,
            Block::ResidualEnter { .. } | Block::ResidualMerge { .. }
        )
    };
    let mut starts: Vec<u32> = (forward.stages().iter())
        .filter(|stage| begins(&stage.block))
        .map(|stage| stage.origin)
        .collect();
    starts.sort_unstable();
    let part = |origin: u32| starts.partition_point(|&start| start <= origin).max(1);

    let is_back = |stage: &Stage| matches!(stage.block, Block::Back(_));
    let backward = plan.stages().iter().any(is_back);
    // The stages that say which part they are of.
    let mut telling = (plan.stages().iter().enumerate())
        .filter(|(_, stage)| !backward || is_back(stage))
        .map(|(at, stage)| (at, part(stage.origin)));

    let mut cuts = Vec::new();
    let Some(mut last) = telling.next() else {
        return cuts;
    };
    for (at, own) in telling {
        if own != last.1 {
            cuts.push(Cut::Submit(last.0 + 1));
        }
        last = (at, own);
    }
    cuts
}

/// What a gradient reaches, from the seeds back.
struct Reached {
    /// Each seed, and its gradient's kind.
    seeded: Vec<(ValueId, ValueKind)>,
    /// Stages reached.
    stages: Vec<bool>,
}

fn reach<B: Backend>(
    forward: &StepPlan<B>,
    seeds: &Seeds,
    covered: &[Option<usize>],
    outputs: &[ValueId],
    trained: &Trained,
    order: &[usize],
) -> Result<Reached> {
    let stages = forward.stages();
    let mut reached = vec![false; forward.value_count()];
    let mut seeded = Vec::with_capacity(seeds.values.len());
    for &seed in &seeds.values {
        if !forward.inputs().contains(&seed) && forward.producer(seed).is_none() {
            return Err(Error::contract(BackwardError::Absent { seed: seed.0 }));
        }
        let gradient = kind_of(forward, seed)?
            .gradient()
            .ok_or_else(|| Error::contract(BackwardError::NoGradient { seed: seed.0 }))?;
        if let Some(f) = forward.producer(seed).and_then(|at| covered[at])
            && outputs[f] != seed
        {
            return Err(Error::contract(BackwardError::Interior { seed: seed.0 }));
        }
        if std::mem::replace(&mut reached[seed.0 as usize], true) {
            return Err(Error::contract(BackwardError::Repeated { seed: seed.0 }));
        }
        seeded.push((seed, gradient));
    }
    let mut reached_states: HashSet<u16> = seeds.states.iter().copied().collect();
    let mut fragment_reached = vec![false; forward.fragments().len()];
    let mut stage_reached = vec![false; stages.len()];
    for &at in order {
        let stage = &stages[at];
        let by_value = stage.outputs.iter().any(|v| reached[v.0 as usize]);
        let by_state = stage
            .states
            .iter()
            .any(|u| u.effect == Effect::Writes && reached_states.contains(&u.state));
        let by_fragment = covered[at].is_some_and(|f| fragment_reached[f]);
        if !(by_value || by_state || by_fragment) || !trained.stages[at] {
            continue;
        }
        stage_reached[at] = true;
        if let Some(f) = covered[at] {
            if !std::mem::replace(&mut fragment_reached[f], true) {
                for stage in &forward.fragments()[f].stages {
                    for output in &stage.outputs {
                        if let FragmentOutput::Contribution(v) = output {
                            reached[v.0 as usize] |= trained.values[v.0 as usize];
                        }
                    }
                }
            }
        } else {
            for (n, &input) in stage.inputs.iter().enumerate() {
                if emits(stage, n, forward, trained)? {
                    reached[input.0 as usize] = true;
                }
            }
        }
        for used in &stage.states {
            if used.effect == Effect::ReadsStep && trained.states.contains(&used.state) {
                reached_states.insert(used.state);
            }
        }
    }

    Ok(Reached {
        seeded,
        stages: stage_reached,
    })
}

/// Whether `stage`'s backward writes the gradient of its input `n`.
fn emits<B: Backend>(
    stage: &Stage,
    n: usize,
    forward: &StepPlan<B>,
    trained: &Trained,
) -> Result<bool> {
    let input = stage.inputs[n];
    Ok(stage.grads.differentiable[n]
        && kind_of(forward, input)?.gradient().is_some()
        && trained.values[input.0 as usize])
}

/// The order in which backward visits `forward`'s stages: latest place first, and of one place, latest stage first. In the plan
/// before passes a stage reads only what stages of earlier places wrote, and a pass gives what it puts in a block's place that
/// block's place, so it is an order every gradient's dependencies keep, whatever passes moved; sums made in it follow it. Fails
/// where a stage reads what a stage of a later place writes, as no pass that keeps places makes.
fn visiting_order<B: Backend>(forward: &StepPlan<B>) -> Result<Vec<usize>> {
    let stages = forward.stages();
    for (at, stage) in stages.iter().enumerate() {
        let writes_state = |state: u16| forward.writer(state);
        let read_states = stage
            .states
            .iter()
            .filter(|u| u.effect == Effect::ReadsStep)
            .filter_map(|u| writes_state(u.state));
        let producers = stage.inputs.iter().filter_map(|&v| forward.producer(v));
        for before in producers.chain(read_states) {
            if stages[before].origin > stage.origin {
                return Err(Error::contract(BackwardError::Order {
                    at,
                    block: stage.block.name(),
                    origin: stage.origin,
                    before,
                    producer: stages[before].origin,
                }));
            }
        }
    }
    let mut order: Vec<_> = (0..stages.len()).collect();
    order.sort_by_key(|&at| std::cmp::Reverse((stages[at].origin, at)));
    Ok(order)
}

/// Where a plan's fragments go.
struct Covered {
    /// For each stage, the fragment that covers it, if one does.
    covered: Vec<Option<usize>>,
    /// For each fragment, the covered value whose gradient it runs on.
    outputs: Vec<ValueId>,
}

/// Where `forward`'s fragments go. Fails for a fragment that doesn't fit the plan.
fn cover<B: Backend>(forward: &StepPlan<B>) -> Result<Covered> {
    let stages = forward.stages();
    let mut covered = vec![None; stages.len()];
    let mut outputs = Vec::with_capacity(forward.fragments().len());
    for (f, fragment) in forward.fragments().iter().enumerate() {
        for &value in &fragment.covers {
            let at = forward
                .producer(value)
                .ok_or_else(|| Error::contract(FragmentError::Unwritten { value: value.0 }))?;
            match covered[at] {
                Some(other) if other != f => {
                    return Err(Error::contract(FragmentError::Overlap {
                        at,
                        block: stages[at].block.name(),
                    }));
                }
                _ => covered[at] = Some(f),
            }
        }
        let mine: Vec<_> = (0..stages.len())
            .filter(|&at| covered[at] == Some(f))
            .collect();
        outputs.push(check_fragment(forward, fragment, &mine)?);
    }
    Ok(Covered { covered, outputs })
}

/// Fails unless the stages a fragment covers (`covers`, by index) are stateless, of its place, and use the parameters its stages
/// say, and only stages of later places read what they write, of it only `output`.
fn check_covers<B: Backend>(
    forward: &StepPlan<B>,
    fragment: &Fragment,
    covers: &[usize],
    output: ValueId,
) -> Result<()> {
    let stages = forward.stages();
    let mut declared: Vec<ParamUse> = fragment
        .stages
        .iter()
        .flat_map(|s| s.params.iter().copied())
        .collect();
    let mut current: Vec<ParamUse> = covers
        .iter()
        .flat_map(|&at| stages[at].params.iter().copied())
        .collect();
    for set in [&mut declared, &mut current] {
        set.sort_unstable();
        set.dedup();
    }
    if declared != current {
        return Err(Error::contract(FragmentError::Parameters {
            declared,
            current,
        }));
    }
    if let Some(&at) = covers
        .iter()
        .find(|&&at| stages[at].origin != fragment.origin)
    {
        return Err(Error::contract(FragmentError::Origin {
            at,
            expected: fragment.origin,
            actual: stages[at].origin,
        }));
    }
    if let Some(&at) = covers.iter().find(|&&at| !stages[at].states.is_empty()) {
        return Err(Error::contract(FragmentError::Stateful { at }));
    }
    // The block it replaced wrote one value, which stages of later places read.
    let written: Vec<ValueId> = covers
        .iter()
        .flat_map(|&at| stages[at].outputs.iter().copied())
        .collect();
    for (at, stage) in stages
        .iter()
        .enumerate()
        .filter(|(at, _)| !covers.contains(at))
    {
        for value in stage.inputs.iter().filter(|v| written.contains(v)) {
            if *value != output {
                return Err(Error::contract(FragmentError::OutsideRead {
                    at,
                    value: value.0,
                }));
            }
            if stage.origin <= fragment.origin {
                return Err(Error::contract(FragmentError::EarlyRead {
                    at,
                    value: value.0,
                }));
            }
        }
    }
    Ok(())
}

/// The value whose gradient `fragment` runs on: the only one whose gradient it reads.
fn fragment_output(fragment: &Fragment) -> Result<ValueId> {
    let mut read =
        fragment
            .stages
            .iter()
            .flat_map(|s| &s.inputs)
            .filter_map(|input| match *input {
                FragmentInput::Gradient(value) => Some(value),
                _ => None,
            });
    let output = read
        .next()
        .ok_or_else(|| Error::contract(FragmentError::NoGradient))?;
    if read.any(|value| value != output) {
        return Err(Error::contract(FragmentError::SeveralGradients));
    }
    Ok(output)
}

/// Validates the backward declaration and arity of one fragment stage.
fn fragment_signature(index: usize, stage: &FragmentStage) -> Result<&Signature> {
    let Block::Back(back) = &stage.block else {
        return Err(Error::contract(FragmentError::Forward {
            stage: index,
            block: stage.block.name(),
        }));
    };
    let Operands::Declared(signature) = &back.operands else {
        return Err(Error::contract(FragmentError::Undeclared {
            stage: index,
            block: back.of.name(),
        }));
    };
    back.check().map_err(|e| {
        Error::contract(FragmentError::Backward {
            stage: index,
            source: e,
        })
    })?;
    if !back.states.is_empty() {
        return Err(Error::contract(FragmentError::GradientState {
            stage: index,
            block: back.of.name(),
        }));
    }
    if signature.inputs.len() != stage.inputs.len()
        || signature.outputs.len() != stage.outputs.len()
    {
        return Err(Error::contract(FragmentError::Signature {
            stage: index,
            block: back.of.name(),
            inputs: stage.inputs.len(),
            outputs: stage.outputs.len(),
            expected: signature.clone(),
        }));
    }
    Ok(signature)
}

/// Fails unless each stage of `fragment` is a declared backward whose operands fit its signature and the plan: forward values
/// declared, of the kinds it reads and writes; a gradient read of a value a covered stage writes; a kept value one the plan has;
/// locals written once, before they are read. And it fits the stages it covers (`covers`, by index), as [`check_covers`] says.
/// Returns the covered value whose gradient it runs on: the only one whose gradient it reads.
fn check_fragment<B: Backend>(
    forward: &StepPlan<B>,
    fragment: &Fragment,
    covers: &[usize],
) -> Result<ValueId> {
    let stages = forward.stages();
    let output = fragment_output(fragment)?;
    check_covers(forward, fragment, covers, output)?;
    let has =
        |value: ValueId| forward.inputs().contains(&value) || forward.producer(value).is_some();
    // What the covered stages read from outside them: what the fragment may contribute to.
    let boundary = |value: ValueId| {
        let outside = forward
            .producer(value)
            .is_none_or(|at| !covers.contains(&at));
        let differentiable = covers.iter().any(|&at| {
            let stage = &stages[at];
            let reads = stage.inputs.iter().zip(&stage.grads.differentiable);
            reads.into_iter().any(|(&v, &d)| v == value && d)
        });
        outside && differentiable
    };
    let mut locals: HashMap<u32, ValueKind> = HashMap::new();
    for (index, stage) in fragment.stages.iter().enumerate() {
        let signature = fragment_signature(index, stage)?;
        for (input, &want) in stage.inputs.iter().zip(&signature.inputs) {
            let got = match *input {
                FragmentInput::Gradient(value) => {
                    let covered = forward
                        .producer(value)
                        .is_some_and(|at| covers.contains(&at));
                    if !covered {
                        return Err(Error::contract(FragmentError::ExternalGradient {
                            value: value.0,
                        }));
                    }
                    kind_of(forward, value)?.gradient()
                }
                FragmentInput::Saved(value) => {
                    if !has(value) {
                        return Err(Error::contract(FragmentError::Saved { value: value.0 }));
                    }
                    Some(kind_of(forward, value)?)
                }
                FragmentInput::Local(n) => locals.get(&n).copied(),
            };
            if got != Some(want) {
                return Err(Error::contract(FragmentError::Input {
                    input: *input,
                    want,
                    actual: got,
                }));
            }
        }
        for (output, &want) in stage.outputs.iter().zip(&signature.outputs) {
            match *output {
                FragmentOutput::Contribution(value) => {
                    if !boundary(value) {
                        return Err(Error::contract(FragmentError::Boundary { value: value.0 }));
                    }
                    if kind_of(forward, value)?.gradient() != Some(want) {
                        return Err(Error::contract(FragmentError::Kind {
                            value: value.0,
                            want,
                        }));
                    }
                }
                FragmentOutput::Local(n) => {
                    if locals.insert(n, want).is_some() {
                        return Err(Error::contract(FragmentError::Local { value: n }));
                    }
                }
            }
        }
    }
    Ok(output)
}

/// What lies below a trainable parameter.
struct Trained {
    /// Stages that use one, or read what such a stage wrote.
    stages: Vec<bool>,
    /// Values such stages wrote.
    values: Vec<bool>,
    /// States such stages wrote the step's part of.
    states: HashSet<u16>,
}

/// What lies below a trainable parameter, following inputs with gradients, the step's parts of states, and the kept parts of
/// states in `kept`.
fn below_parameters<B: Backend>(forward: &StepPlan<B>, kept: &[u16]) -> Trained {
    let stages = forward.stages();
    let mut trained = Trained {
        stages: vec![false; stages.len()],
        values: vec![false; forward.value_count()],
        states: HashSet::new(),
    };
    for (at, stage) in stages.iter().enumerate() {
        let by_input = stage.inputs.iter().enumerate().any(|(n, v)| {
            stage.grads.differentiable[n]
                && forward.kind(*v).and_then(ValueKind::gradient).is_some()
                && trained.values[v.0 as usize]
        });
        let by_state = stage.states.iter().any(|u| {
            (u.effect == Effect::ReadsStep && trained.states.contains(&u.state))
                || kept.contains(&u.state)
        });
        if !stage.params.is_empty() || by_input || by_state {
            trained.stages[at] = true;
            for v in &stage.outputs {
                trained.values[v.0 as usize] = true;
            }
            for used in &stage.states {
                if used.effect == Effect::Writes {
                    trained.states.insert(used.state);
                }
            }
        }
    }
    trained
}

struct Builder<'f, B: Backend> {
    plan: StepPlan<B>,
    forward: &'f StepPlan<B>,
    seeds: HashMap<ValueId, ValueId>,
    /// Kept forward values, and the inputs that take them.
    saved: HashMap<ValueId, ValueId>,
    /// The forward stages that run again, by the values they write.
    again: HashMap<ValueId, usize>,
    /// Forward values made again, and the plan's.
    made: HashMap<ValueId, ValueId>,
    contributions: HashMap<ValueId, Contributions>,
    gradients: HashMap<ValueId, ValueId>,
    /// Values whose gradient was read while it had none.
    read_absent: HashSet<ValueId>,
    /// States whose step's part has a gradient: seeded, or added to by a reader.
    states: HashSet<u16>,
}

/// What `plan`'s value `value` holds.
fn kind_of<B: Backend>(plan: &StepPlan<B>, value: ValueId) -> Result<ValueKind> {
    plan.kind(value)
        .ok_or_else(|| Error::contract(BackwardError::Undeclared { value: value.0 }))
}

impl<B: Backend> Builder<'_, B> {
    /// The plan's input that takes forward value `value`, kept.
    fn saved(&mut self, value: ValueId) -> Result<ValueId> {
        if let Some(&input) = self.saved.get(&value) {
            return Ok(input);
        }
        let input = self.plan.input(kind_of(self.forward, value)?);
        self.saved.insert(value, input);
        Ok(input)
    }

    /// The plan's value that holds forward value `value`: made again, by its stage put in here, or kept.
    fn read(&mut self, value: ValueId) -> Result<ValueId> {
        if let Some(&made) = self.made.get(&value) {
            return Ok(made);
        }
        let Some(&at) = self.again.get(&value) else {
            return self.saved(value);
        };

        let stage = &self.forward.stages()[at];
        let inputs = (stage.inputs.iter())
            .map(|&input| self.saved(input))
            .collect::<Result<Vec<_>>>()?;
        let mut outputs = Vec::with_capacity(stage.outputs.len());
        for &output in &stage.outputs {
            let made = self.plan.value(kind_of(self.forward, output)?);
            self.made.insert(output, made);
            outputs.push(made);
        }
        let own = (self.plan).push(stage.block.clone(), stage.lane, inputs, outputs);
        self.plan.stages_mut()[own].origin = stage.origin;
        Ok(self.made[&value])
    }

    /// The gradient of forward value `value`, if it has one: its one contribution, or their sum, latest place first.
    fn gradient(&mut self, value: ValueId) -> Result<Option<ValueId>> {
        if let Some(&gradient) = self.gradients.get(&value) {
            return Ok(Some(gradient));
        }
        let Some(mut parts) = self.contributions.remove(&value) else {
            self.read_absent.insert(value);
            return Ok(None);
        };
        // Stable: contributions of one place keep the order they were made in.
        parts.sort_by_key(|&(origin, _)| std::cmp::Reverse(origin));
        let gradient = if let [(_, only)] = parts[..] {
            only
        } else {
            // A contribution is declared with its gradient's kind.
            let kind = kind_of(&self.plan, parts[0].1)?;
            let count = u16::try_from(parts.len())
                .map_err(|_| Error::contract(BackwardError::Contributions))?;
            let sum = self.plan.value(kind);
            let inputs: Vec<_> = parts.iter().map(|&(_, v)| v).collect();
            let at = self.plan.push(
                Block::GradSum { kind, parts: count },
                Lane::Gpu,
                inputs,
                [sum],
            );
            self.plan.stages_mut()[at].origin = parts[0].0;
            sum
        };
        self.gradients.insert(value, gradient);
        Ok(Some(gradient))
    }

    fn contribute(&mut self, value: ValueId, origin: u32) -> Result<ValueId> {
        let kind = kind_of(self.forward, value)?
            .gradient()
            .ok_or_else(|| Error::contract(BackwardError::NoContribution { value: value.0 }))?;
        if self.gradients.contains_key(&value) || self.read_absent.contains(&value) {
            return Err(Error::contract(BackwardError::LateContribution {
                value: value.0,
            }));
        }
        let part = self.plan.value(kind);
        self.contributions
            .entry(value)
            .or_default()
            .push((origin, part));
        Ok(part)
    }

    /// The derived backward of `stage`.
    fn stage(
        &mut self,
        (at, stage): (usize, &Stage),
        forward: &StepPlan<B>,
        trained: &Trained,
        kept: &[u16],
    ) -> Result<()> {
        let mut inputs = Vec::new();
        let mut received = Vec::with_capacity(stage.outputs.len());
        for &output in &stage.outputs {
            let gradient = if kind_of(forward, output)?.gradient().is_some() {
                self.gradient(output)?
            } else {
                None
            };
            received.push(gradient.is_some());
            inputs.extend(gradient);
        }
        let states: Vec<_> = stage
            .states
            .iter()
            .map(|used| GradientUse {
                state: used.state,
                reads: used.effect == Effect::Writes && self.states.contains(&used.state),
                adds_step: used.effect == Effect::ReadsStep && trained.states.contains(&used.state),
                adds_kept: kept.contains(&used.state),
            })
            .filter(|used| used.reads || used.adds_step || used.adds_kept)
            .collect();
        // A gradient that reached it may have come to nothing (a fragment that didn't run, or a reader of a state that added
        // nothing): with none of its outputs' or its states' gradients, its backward would give only zeros.
        if !received.contains(&true) && !states.iter().any(|u| u.reads) {
            return Ok(());
        }
        self.states
            .extend(states.iter().filter(|u| u.adds_step).map(|u| u.state));
        for (n, &input) in stage.inputs.iter().enumerate() {
            if stage.grads.reads_inputs[n] {
                inputs.push(self.read(input)?);
            }
        }
        for (n, &output) in stage.outputs.iter().enumerate() {
            if stage.grads.reads_outputs[n] {
                inputs.push(self.read(output)?);
            }
        }
        let mut outputs = Vec::new();
        let mut emitted = Vec::with_capacity(stage.inputs.len());
        for (n, &input) in stage.inputs.iter().enumerate() {
            let emit = emits(stage, n, forward, trained)?;
            emitted.push(emit);
            if emit {
                outputs.push(self.contribute(input, stage.origin)?);
            }
        }
        let back = Back {
            of: stage.block.clone(),
            operands: Operands::Derived {
                received,
                emitted,
                inputs: stage.grads.reads_inputs.clone(),
                outputs: stage.grads.reads_outputs.clone(),
            },
            states,
            reads: stage.states.clone(),
            forward: Some(at),
        };
        let at = self
            .plan
            .push(Block::Back(Box::new(back)), stage.lane, inputs, outputs);
        let made = &mut self.plan.stages_mut()[at];
        made.origin = stage.origin;
        made.params.clone_from(&stage.params);
        Ok(())
    }

    /// The stages of `fragment`, its contributions in its place, if the gradient of `output`, which it runs on, isn't absent.
    fn fragment(&mut self, fragment: &Fragment, output: ValueId, trained: &Trained) -> Result<()> {
        // A backward is linear in the gradients it reads: with none, it gives only zeros.
        let Some(gradient) = self.gradient(output)? else {
            return Ok(());
        };
        let mut locals: HashMap<u32, ValueId> = HashMap::new();
        for stage in &fragment.stages {
            let signature = stage.block.signature();
            let mut inputs = Vec::with_capacity(stage.inputs.len());
            for input in &stage.inputs {
                inputs.push(match *input {
                    // `check_fragment` saw that it is `output`'s.
                    FragmentInput::Gradient(_) => gradient,
                    FragmentInput::Saved(value) => self.read(value)?,
                    // `check_fragment` saw it written before.
                    FragmentInput::Local(n) => locals[&n],
                });
            }
            let mut outputs = Vec::with_capacity(stage.outputs.len());
            for (output, &kind) in stage.outputs.iter().zip(&signature.outputs) {
                outputs.push(match *output {
                    FragmentOutput::Contribution(value) if trained.values[value.0 as usize] => {
                        self.contribute(value, fragment.origin)?
                    }
                    // Nothing below a parameter wrote it: what is written goes unread.
                    FragmentOutput::Contribution(_) => self.plan.value(kind),
                    FragmentOutput::Local(n) => {
                        let value = self.plan.value(kind);
                        locals.insert(n, value);
                        value
                    }
                });
            }
            let at = self
                .plan
                .push(stage.block.clone(), stage.lane, inputs, outputs);
            let made = &mut self.plan.stages_mut()[at];
            made.origin = fragment.origin;
            made.params.clone_from(&stage.params);
        }
        Ok(())
    }
}
