//! Backward plans, derived from forward ones.
//!
//! Each forward stage declares what its backward needs ([`Grads`]); a pass that puts stages in a block's place declares their backward
//! as a [`Fragment`]. [`backward`] derives the rest: which stages a gradient reaches from the seeds, which of them lie below a
//! trainable parameter, the order of every sum, and the forward values to keep.

use std::collections::{HashMap, HashSet};

use crate::{Backend, Error, Result};

use super::{Block, Effect, Lane, Signature, Stage, StateUse, StepPlan, ValueId, ValueKind};

/// What a stage's backward needs: which of its inputs have a gradient, and which forward values it reads.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Grads {
    /// For each input, whether it has a gradient. One whose kind has none never does.
    pub differentiable: Vec<bool>,
    /// For each input, whether the backward reads it.
    pub reads_inputs: Vec<bool>,
    /// For each output, whether the backward reads it.
    pub reads_outputs: Vec<bool>,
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
            Err(Error::InvalidConfig(format!(
                "grads of {} and {} flags for {inputs} inputs and {} outputs",
                self.differentiable.len(),
                self.reads_inputs.len(),
                signature.outputs.len()
            )))
        }
    }
}

/// The backward of a stage.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Back {
    /// The forward block. Never itself a backward.
    pub of: Block,
    /// What it reads and writes.
    pub operands: Operands,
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

    /// Fails for the backward of a backward, and for marks that don't fit the forward block.
    pub fn check(&self) -> std::result::Result<(), String> {
        if matches!(self.of, Block::Back(_)) {
            return Err("is the backward of a backward".into());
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
            Err("has marks that don't fit its forward block".into())
        }
    }
}

/// Where a backward starts: values whose gradients are given (an objective's seeds of statistics), and states whose gradients the
/// next chunk's backward gives.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Seeds {
    /// Forward values whose gradients are given.
    pub values: Vec<ValueId>,
    /// States the chunk leaves, whose gradients are given.
    pub states: Vec<u16>,
}

/// What a fragment's stage reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FragmentInput {
    /// The gradient of a forward value, all of its contributions summed.
    Gradient(ValueId),
    /// A forward value, kept for backward.
    Saved(ValueId),
    /// A value an earlier stage of the fragment wrote.
    Local(u16),
}

/// What a fragment's stage writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FragmentOutput {
    /// A contribution to a forward value's gradient, in the place of the fragment's origin.
    Contribution(ValueId),
    /// A value for a later stage of the fragment.
    Local(u16),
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
    /// States it uses.
    pub states: Vec<StateUse>,
}

/// The backward of the stages a pass put in a block's place, declared by the pass: its stages and the edges between them, from the
/// replaced block's output gradient to its input gradients.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Fragment {
    /// The forward stages it is the backward of.
    pub covers: Vec<Stage>,
    /// Its stages, in order.
    pub stages: Vec<FragmentStage>,
}

/// A backward plan, and how its inputs relate to the forward plan's values.
#[derive(Debug)]
pub struct Backward<B: Backend> {
    /// The plan.
    pub plan: StepPlan<B>,
    /// Inputs of the plan that take the seeds: a forward value, and the input that takes its gradient.
    pub seeds: Vec<(ValueId, ValueId)>,
    /// Inputs of the plan that take kept forward values: a forward value, and the input that takes it.
    pub saved: Vec<(ValueId, ValueId)>,
}

/// Contributions to one forward value's gradient: the place of each contributor, and the value it wrote.
type Contributions = Vec<(u32, ValueId)>;

/// Derives the backward of `forward` from `seeds`.
///
/// A stage has a backward if a gradient reaches it from the seeds and it lies below a trainable parameter: it uses one, or reads a
/// value or the step's part of a state that a stage below one wrote. Its backward writes the gradients of its differentiable
/// inputs that lie below one too. A value several stages read gets a gradient from each, summed by a [`Block::GradSum`] in the order
/// backward visits its readers in the plan before passes rewrote it: by their [origins](Stage::origin), latest first.
pub fn backward<B: Backend>(forward: &StepPlan<B>, seeds: &Seeds) -> Result<Backward<B>> {
    forward.validate()?;
    let stages = forward.stages();
    let kind = |value: ValueId| kind_of(forward, value);
    let covered = cover(forward)?;
    let trained = below_parameters(forward);

    // What a gradient reaches, from the seeds back.
    let mut reached = vec![false; forward.value_count()];
    let mut seed_kinds = Vec::with_capacity(seeds.values.len());
    for &seed in &seeds.values {
        let gradient = kind(seed)?
            .gradient()
            .ok_or_else(|| Error::InvalidConfig(format!("seed {} has no gradient", seed.0)))?;
        seed_kinds.push((seed, gradient));
        reached[seed.0 as usize] = true;
    }
    let mut reached_states: HashSet<u16> = seeds.states.iter().copied().collect();
    let mut fragment_reached = vec![false; forward.fragments().len()];
    let mut stage_reached = vec![false; stages.len()];
    for (at, stage) in stages.iter().enumerate().rev() {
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
            if !fragment_reached[f] {
                fragment_reached[f] = true;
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
                if stage.grads.differentiable[n]
                    && kind(input)?.gradient().is_some()
                    && trained.values[input.0 as usize]
                {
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

    // The plan, in reverse.
    let mut built = Builder {
        plan: StepPlan::new(forward.shape()),
        forward,
        seeds: HashMap::new(),
        saved: HashMap::new(),
        contributions: HashMap::new(),
        gradients: HashMap::new(),
    };
    for (seed, gradient) in seed_kinds {
        let input = built.plan.input(gradient);
        built.seeds.insert(seed, input);
        built.gradients.insert(seed, input);
    }
    let mut fragment_built = vec![false; forward.fragments().len()];
    for (at, stage) in stages.iter().enumerate().rev() {
        if !stage_reached[at] {
            continue;
        }
        match covered[at] {
            Some(f) if fragment_built[f] => {}
            Some(f) => {
                fragment_built[f] = true;
                built.fragment(&forward.fragments()[f], stage.origin, &trained)?;
            }
            None => built.stage(stage, &trained)?,
        }
    }
    let Builder {
        plan, seeds, saved, ..
    } = built;
    plan.validate()?;
    let mut seeds: Vec<_> = seeds.into_iter().collect();
    let mut saved: Vec<_> = saved.into_iter().collect();
    seeds.sort_unstable();
    saved.sort_unstable();
    Ok(Backward { plan, seeds, saved })
}

/// For each stage, the fragment that covers it, if one does.
fn cover<B: Backend>(forward: &StepPlan<B>) -> Result<Vec<Option<usize>>> {
    let stages = forward.stages();
    let mut covered = vec![None; stages.len()];
    for (f, fragment) in forward.fragments().iter().enumerate() {
        for stage in &fragment.covers {
            let at = stages.iter().position(|s| s == stage).ok_or_else(|| {
                Error::InvalidConfig(format!(
                    "a fragment covers a stage ({:?}) that isn't in the plan",
                    stage.block
                ))
            })?;
            if covered[at].replace(f).is_some() {
                return Err(Error::InvalidConfig(format!(
                    "two fragments cover plan stage {at} ({:?})",
                    stage.block
                )));
            }
        }
        for stage in &fragment.stages {
            if !matches!(&stage.block, Block::Back(back) if matches!(back.operands, Operands::Declared(_)))
            {
                return Err(Error::InvalidConfig(format!(
                    "a fragment's stage ({:?}) isn't a declared backward",
                    stage.block
                )));
            }
        }
    }
    Ok(covered)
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

fn below_parameters<B: Backend>(forward: &StepPlan<B>) -> Trained {
    let stages = forward.stages();
    let mut trained = Trained {
        stages: vec![false; stages.len()],
        values: vec![false; forward.value_count()],
        states: HashSet::new(),
    };
    for (at, stage) in stages.iter().enumerate() {
        let below = !stage.params.is_empty()
            || stage.inputs.iter().any(|v| trained.values[v.0 as usize])
            || stage
                .states
                .iter()
                .any(|u| u.effect == Effect::ReadsStep && trained.states.contains(&u.state));
        if below {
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
    saved: HashMap<ValueId, ValueId>,
    contributions: HashMap<ValueId, Contributions>,
    gradients: HashMap<ValueId, ValueId>,
}

/// What `plan`'s value `value` holds.
fn kind_of<B: Backend>(plan: &StepPlan<B>, value: ValueId) -> Result<ValueKind> {
    plan.kind(value)
        .ok_or_else(|| Error::InvalidConfig(format!("value {} isn't declared", value.0)))
}

impl<B: Backend> Builder<'_, B> {
    fn kind(&self, value: ValueId) -> Result<ValueKind> {
        kind_of(self.forward, value)
    }

    /// The plan's input that takes forward value `value`, kept.
    fn saved(&mut self, value: ValueId) -> Result<ValueId> {
        if let Some(&input) = self.saved.get(&value) {
            return Ok(input);
        }
        let input = self.plan.input(self.kind(value)?);
        self.saved.insert(value, input);
        Ok(input)
    }

    /// The gradient of forward value `value`, if it has one: its one contribution, or their sum, latest origin first.
    fn gradient(&mut self, value: ValueId) -> Result<Option<ValueId>> {
        if let Some(&gradient) = self.gradients.get(&value) {
            return Ok(Some(gradient));
        }
        let Some(mut parts) = self.contributions.remove(&value) else {
            return Ok(None);
        };
        // Stable: contributions of one origin keep the order they were made in.
        parts.sort_by_key(|&(origin, _)| std::cmp::Reverse(origin));
        let gradient = if let [(_, only)] = parts[..] {
            only
        } else {
            // A contribution is declared with its gradient's kind.
            let kind = kind_of(&self.plan, parts[0].1)?;
            let count = u16::try_from(parts.len()).map_err(|_| {
                Error::InvalidConfig("too many contributions to one gradient".into())
            })?;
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
        let kind = self.kind(value)?.gradient().ok_or_else(|| {
            Error::InvalidConfig(format!(
                "value {} has no gradient to contribute to",
                value.0
            ))
        })?;
        let part = self.plan.value(kind);
        self.contributions
            .entry(value)
            .or_default()
            .push((origin, part));
        Ok(part)
    }

    /// The derived backward of `stage`.
    fn stage(&mut self, stage: &Stage, trained: &Trained) -> Result<()> {
        let forward = stage.block.signature();
        let mut inputs = Vec::new();
        let mut received = Vec::with_capacity(stage.outputs.len());
        for &output in &stage.outputs {
            let gradient = if self.kind(output)?.gradient().is_some() {
                self.gradient(output)?
            } else {
                None
            };
            received.push(gradient.is_some());
            inputs.extend(gradient);
        }
        for (n, &input) in stage.inputs.iter().enumerate() {
            if stage.grads.reads_inputs[n] {
                inputs.push(self.saved(input)?);
            }
        }
        for (n, &output) in stage.outputs.iter().enumerate() {
            if stage.grads.reads_outputs[n] {
                inputs.push(self.saved(output)?);
            }
        }
        let mut outputs = Vec::new();
        let mut emitted = Vec::with_capacity(stage.inputs.len());
        for (n, &input) in stage.inputs.iter().enumerate() {
            let emit = stage.grads.differentiable[n]
                && forward.inputs[n].gradient().is_some()
                && trained.values[input.0 as usize];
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
        };
        let at = self.plan.push_stateful(
            Block::Back(Box::new(back)),
            stage.lane,
            inputs,
            outputs,
            stage.states.clone(),
        );
        let made = &mut self.plan.stages_mut()[at];
        made.origin = stage.origin;
        made.params.clone_from(&stage.params);
        Ok(())
    }

    /// The stages of `fragment`, its contributions in the place `origin`.
    fn fragment(&mut self, fragment: &Fragment, origin: u32, trained: &Trained) -> Result<()> {
        let mut locals: HashMap<u16, ValueId> = HashMap::new();
        let mut params = Vec::new();
        for used in fragment.covers.iter().flat_map(|s| &s.params) {
            if !params.contains(used) {
                params.push(*used);
            }
        }
        for stage in &fragment.stages {
            let signature = stage.block.signature();
            if signature.inputs.len() != stage.inputs.len()
                || signature.outputs.len() != stage.outputs.len()
            {
                return Err(Error::InvalidConfig(format!(
                    "a fragment's stage ({:?}) has operands that don't match its signature",
                    stage.block
                )));
            }
            let mut inputs = Vec::with_capacity(stage.inputs.len());
            for input in &stage.inputs {
                inputs.push(match *input {
                    FragmentInput::Gradient(value) => self.gradient(value)?.ok_or_else(|| {
                        Error::InvalidConfig(format!(
                            "a fragment reads the gradient of value {}, which has none",
                            value.0
                        ))
                    })?,
                    FragmentInput::Saved(value) => self.saved(value)?,
                    FragmentInput::Local(n) => *locals.get(&n).ok_or_else(|| {
                        Error::InvalidConfig(format!(
                            "a fragment reads its value {n} before it is written"
                        ))
                    })?,
                });
            }
            let mut outputs = Vec::with_capacity(stage.outputs.len());
            for (output, &kind) in stage.outputs.iter().zip(&signature.outputs) {
                outputs.push(match *output {
                    FragmentOutput::Contribution(value) if trained.values[value.0 as usize] => {
                        let part = self.contribute(value, origin)?;
                        if self.plan.kind(part) != Some(kind) {
                            return Err(Error::InvalidConfig(format!(
                                "a fragment contributes a {kind:?} to the gradient of value {}",
                                value.0
                            )));
                        }
                        part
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
            let at = self.plan.push_stateful(
                stage.block.clone(),
                stage.lane,
                inputs,
                outputs,
                stage.states.clone(),
            );
            let made = &mut self.plan.stages_mut()[at];
            made.origin = origin;
            made.params.clone_from(&params);
        }
        Ok(())
    }
}
