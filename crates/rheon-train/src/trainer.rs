//! The trainer: updates of a model's trained records, one sequence at a time.

use std::{
    collections::BTreeMap,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use rheon_core::{
    Architecture, Backend, Completion as _, Error, ParamKey, Queue, ReadBack, Result, Sequence,
    Step,
    capability::Trains,
    ir::{self, Bindings, Block, Bound, PlanCtx, Seeds, StepPlan, StepShape, ValueId},
    lower::{Arch, ArchBack, ArchStats, Captures},
};
use rheon_layers::base::{AddGradient, CopyRows, load};

use crate::{Example, Folds, Objective, ObjectiveError, Optimizer, Sums, add_partial};

mod saving;

pub use saving::{CheckpointError, OWNER, STATE, StateError, TERMS};

/// The training plan or its backward is incomplete.
#[derive(Debug, thiserror::Error)]
pub enum TrainerError {
    /// The backward does not accept the statistics seed.
    #[error("a backward that takes no seeds")]
    NoSeed,
    /// No gradient was produced for a trained record.
    #[error("no gradient of {key} in the update")]
    MissingGradient {
        /// Requested key.
        key: ParamKey,
    },
    /// The plan omitted its head statistics.
    #[error("a training plan without statistics")]
    NoStatistics,
}

/// A model's trainer: its backend, queue and model, the records that train and what its optimizer keeps of each, its objective and
/// optimizer, and how many updates it has published.
///
/// Its backward update needs a model that trains on its backend:
///
/// ```compile_fail
/// # use rheon_backend_cpu::Backend;
/// # use rheon_core::{Architecture, Queue};
/// # use rheon_train::{Adam, CrossEntropy, Example, Trainer};
/// fn update<A: Architecture<Backend>, Q: Queue<Backend>>(trainer: &mut Trainer<Backend, A, Q, CrossEntropy, Adam>) {
///     let _ = trainer.update(&[]);
/// }
/// ```
pub struct Trainer<B: Backend, A: Architecture<B>, Q, O, P: Optimizer<B>> {
    backend: Arc<B>,
    queue: Q,
    model: A,
    config: A::Config,
    keys: Vec<ParamKey>,
    objective: O,
    optimizer: P,
    states: BTreeMap<ParamKey, P::State>,
    count: u32,
    captured: [AtomicUsize; 2],
    kept: bool,
}

impl<B, A, Q, O, P> Trainer<B, A, Q, O, P>
where
    B: Backend,
    A: Architecture<B>,
    Q: Queue<B>,
    P: Optimizer<B>,
{
    /// A trainer of `model`, of `config`, on `backend` and `queue`, of the records `keys` names, by `objective` and `optimizer`.
    pub fn new(
        (backend, queue): (Arc<B>, Q),
        (model, config): (A, A::Config),
        keys: Vec<ParamKey>,
        (objective, optimizer): (O, P),
    ) -> Self {
        Self {
            backend,
            queue,
            model,
            config,
            keys,
            objective,
            optimizer,
            states: BTreeMap::new(),
            count: 0,
            captured: [AtomicUsize::new(0), AtomicUsize::new(0)],
            kept: true,
        }
    }

    /// The same, its forwards keeping what their terms' backwards read only if `kept`: by default they do.
    #[must_use]
    pub const fn keeping(mut self, kept: bool) -> Self {
        self.kept = kept;
        self
    }

    /// The model, as the last update published it.
    pub const fn model(&self) -> &A {
        &self.model
    }

    /// The updates published.
    pub const fn count(&self) -> u32 {
        self.count
    }

    /// How many buffers its forwards kept for their backwards so far, and how many those took.
    pub fn captured(&self) -> [usize; 2] {
        self.captured
            .each_ref()
            .map(|count| count.load(Ordering::Relaxed))
    }
}

impl<B, A, Q, O, P> Trainer<B, A, Q, O, P>
where
    B: Backend + AddGradient + CopyRows + ReadBack,
    A: Trains<B>,
    Q: Queue<B>,
    O: Objective,
    P: Optimizer<B>,
{
    /// Runs one update of `update`'s sequences, in order: [their gradients](Self::gradients), then the optimizer's step of every
    /// trained record, published together with its state, the count and a new version of the model. Gives the update's mean loss
    /// over the rows that count, or none if it had nothing to learn and changed nothing. A failure leaves the model, the optimizer's
    /// state and the count as they were.
    pub fn update(&mut self, update: &[Example]) -> Result<Option<f32>> {
        let Some(gradients) = self.gradients(update)? else {
            return Ok(None);
        };
        self.step(&gradients.sums)?;
        Ok(Some(gradients.loss))
    }

    /// The gradients of `update`'s sequences, in order: each one's forward and backward, its partials added to the update's sums,
    /// the first written, each next added; and its mean loss over the rows that count. None if it has nothing to learn.
    pub fn gradients(&self, update: &[Example]) -> Result<Option<Gradients<B>>> {
        let Some(seeds) = self.objective.seeds(update)? else {
            return Ok(None);
        };
        // Every sequence's seeds, before anything runs.
        if seeds.len() != update.len() {
            return Err(Error::mismatch(ObjectiveError::Sequences {
                actual: seeds.len(),
                expected: update.len(),
            }));
        }
        for (sequence, (example, values)) in update.iter().zip(&seeds).enumerate() {
            let expected = 2 * example.tokens.len();
            if values.len() != expected {
                return Err(Error::mismatch(ObjectiveError::Seeds {
                    sequence,
                    actual: values.len(),
                    expected,
                }));
            }
        }

        let mut sums: BTreeMap<ParamKey, Option<Vec<B::Buffer>>> = BTreeMap::new();
        let mut stats = Vec::with_capacity(update.len());
        for (example, seeds) in update.iter().zip(&seeds) {
            stats.push(self.sequence(example, seeds, &mut sums)?);
        }
        let loss = self.objective.loss(update, &stats);
        let sums = sums
            .into_iter()
            .filter_map(|(key, sum)| Some((key, sum?)))
            .collect();
        Ok(Some(Gradients { loss, sums }))
    }

    /// One sequence's step of its forward and backward, its partials added to `sums`; gives its statistics.
    fn sequence(
        &self,
        example: &Example,
        seeds: &[f32],
        sums: &mut BTreeMap<ParamKey, Option<Vec<B::Buffer>>>,
    ) -> Result<Vec<f32>> {
        // A custom objective may supply seeds without validating the example.
        example.check()?;
        let (b, model) = (&*self.backend, &self.model);
        let rows = example.tokens.len();
        let training = model.uses(&self.keys, rows)?;
        let shape = StepShape::Prefill { tokens: rows };
        let mut ctx = PlanCtx::new(b).training(training);
        let plan = A::plan(&self.config, shape, &mut ctx)?;
        let (statistics, targets) = head_stats(&plan)?;
        let seeding = Seeds {
            values: vec![statistics],
            ..Seeds::default()
        };
        let backward = ir::backward(&plan, &seeding)?;
        let seed = (backward.seeds.iter())
            .find(|(of, _)| *of == statistics)
            .map(|&(_, input)| input)
            .ok_or_else(|| Error::contract(TrainerError::NoSeed))?;
        let mut grads = BTreeMap::new();
        for key in &self.keys {
            grads.insert(key.clone(), model.grads(key)?);
        }
        let folds = Folds::new(grads);
        let mut sequence = Sequence::new(model.state()?);
        let mut step = Step::new(&self.queue);
        step.stage(&mut sequence, rows)?;
        let mut values = Bindings::new(&plan);
        values.bind(
            plan.inputs()[0],
            Bound::Buffer(load::u32s(b, &example.tokens)?),
        )?;
        values.bind(targets, Bound::Buffer(load::u32s(b, &example.targets)?))?;
        values.keep(statistics);
        for &(saved, _) in &backward.saved {
            values.keep(saved);
        }
        let mut back_values = Bindings::new(&backward.plan);
        back_values.bind(seed, Bound::Buffer(load::f32s(b, seeds)?))?;
        let forward = (&plan, &(Arch(model), ArchStats(model)), &mut values);
        let back_lowerers = (ArchBack(model, &folds), Sums(b));
        let back = (&backward.plan, &back_lowerers, &mut back_values);
        // Under `Kept`, every value the backward reads is the forward's own, and what the forward's terms keep for it.
        let moved = |forward: &mut Bindings<B>, back: &mut Bindings<B>| {
            for &(saved, input) in &backward.saved {
                back.bind(input, forward.take(saved)?)?;
            }
            Ok(())
        };
        let kept: &[ParamKey] = if self.kept { &self.keys } else { &[] };
        let mut captures = Captures::new(&backward.plan, kept);
        step.encode_training(forward, back, (&[&sequence], &mut captures), moved)?;
        let [puts, takes] = captures.counts();
        self.captured[0].fetch_add(puts, Ordering::Relaxed);
        self.captured[1].fetch_add(takes, Ordering::Relaxed);
        // The step's batch finishes each partial and adds it to the update's sums, in data order.
        let batch = step.batch_mut()?;
        for (key, grads) in folds.into_grads()? {
            let partial = model.finish(batch, grads)?;
            let sum = sums.entry(key).or_default();
            add_partial(b, batch, sum, &A::gradients(&partial))?;
        }
        step.submit(&self.queue)?.discard()?;
        read_f32s(b, values.buffer(statistics)?)
    }

    /// The optimizer's step of every trained record from `sums`, published together once it has succeeded.
    fn step(&mut self, sums: &BTreeMap<ParamKey, Vec<B::Buffer>>) -> Result<()> {
        let (b, model) = (&*self.backend, &self.model);
        let number = self.count + 1;
        let mut batch = self.queue.batch();
        let (mut records, mut states) = (Vec::new(), Vec::new());
        for key in &self.keys {
            let params = model.params(key)?;
            let sum = sums.get(key).ok_or_else(|| {
                Error::contract(TrainerError::MissingGradient { key: key.clone() })
            })?;
            let gradients: Vec<&B::Buffer> = sum.iter().collect();
            let first;
            let state = if let Some(state) = self.states.get(key) {
                state
            } else {
                first = self.optimizer.state(b, &params)?;
                &first
            };
            let (next, state) =
                self.optimizer
                    .step(b, &mut batch, (number, state), &params, &gradients)?;
            records.push((key.clone(), model.rebuilt(key, next)?));
            states.push((key.clone(), state));
        }
        self.queue.commit(batch).wait_host()?;
        self.model.publish(records)?;
        self.states.extend(states);
        self.count = number;
        Ok(())
    }
}

/// An update's gradients: its mean loss over the rows that count, and each trained record's sum of partials, `f32`, in the order of
/// its parameters.
#[derive(Debug)]
pub struct Gradients<B: Backend> {
    /// The mean loss.
    pub loss: f32,
    /// Each record's.
    pub sums: BTreeMap<ParamKey, Vec<B::Buffer>>,
}

/// Where `plan`'s head statistics are written, and the targets they read.
fn head_stats<B: Backend>(plan: &StepPlan<B>) -> Result<(ValueId, ValueId)> {
    let stats = plan
        .stages()
        .iter()
        .find(|s| matches!(s.block, Block::HeadStats { .. }));
    let stats = stats.ok_or_else(|| Error::contract(TrainerError::NoStatistics))?;
    Ok((stats.outputs[0], stats.inputs[1]))
}

/// `buffer`'s `f32`s.
fn read_f32s<B: ReadBack>(backend: &B, buffer: &B::Buffer) -> Result<Vec<f32>> {
    let bytes = backend.read_back(buffer)?;
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|v| f32::from_le_bytes(*v))
        .collect())
}
