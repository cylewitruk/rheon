//! The trainer: updates of a model's trained records, one sequence at a time.

use std::{
    collections::BTreeMap,
    num::NonZeroUsize,
    sync::{
        Arc,
        atomic::{AtomicU64, AtomicUsize, Ordering},
    },
};

use rheon_core::{
    Architecture, Backend, Completion as _, Error, ParamKey, Queue, ReadBack, Result,
    capability::Trains,
    ir::{Block, StepPlan, ValueId},
    lower::Lower,
    pass::{Takes, TrainAttempt, TrainsPass},
};
use rheon_layers::base::{AddGradient, CopyRows};

use crate::{Example, Objective, ObjectiveError, Optimizer};

mod chunks;
mod saving;

pub use saving::{CheckpointError, OWNER, OwnerRestore, RestoresOwners, STATE, StateError, TERMS};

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
    /// A chunk's backward has no forward left to read.
    #[error("a chunk's backward without its forward")]
    NoForward,
    /// The plan omitted its head statistics.
    #[error("a training plan without statistics")]
    NoStatistics,
    /// The optimizer's update number cannot advance.
    #[error("no update number after {0}")]
    UpdateCount(u32),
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
pub struct Trainer<B: Backend, A: Architecture<B>, Q, O, P: Optimizer<B>, R = ()> {
    backend: Arc<B>,
    queue: Q,
    model: A,
    config: A::Config,
    keys: Vec<ParamKey>,
    objective: O,
    optimizer: P,
    passes: R,
    states: BTreeMap<ParamKey, P::State>,
    count: u32,
    captured: [AtomicUsize; 2],
    kept: bool,
    chunk: Option<NonZeroUsize>,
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
            passes: (),
            states: BTreeMap::new(),
            count: 0,
            captured: [AtomicUsize::new(0), AtomicUsize::new(0)],
            kept: true,
            chunk: None,
        }
    }
}

impl<B, A, Q, O, P, R> Trainer<B, A, Q, O, P, R>
where
    B: Backend,
    A: Architecture<B>,
    Q: Queue<B>,
    P: Optimizer<B>,
{
    /// Composes plan passes into the trainer's forward and backward steps.
    ///
    /// ```compile_fail,E0599
    /// use rheon_backend_cpu::Backend;
    /// use rheon_core::{Queue, capability::Trains, pass::Pass};
    /// use rheon_train::{Adam, CrossEntropy, Trainer};
    ///
    /// fn update<A: Trains<Backend>, Q: Queue<Backend>, R: Pass<Backend>>(
    ///     trainer: Trainer<Backend, A, Q, CrossEntropy, Adam>, pass: R,
    /// ) {
    ///     let _ = trainer.with_passes(pass).update(&[]);
    /// }
    /// ```
    #[must_use]
    pub fn with_passes<S>(self, passes: S) -> Trainer<B, A, Q, O, P, S> {
        let Self {
            backend,
            queue,
            model,
            config,
            keys,
            objective,
            optimizer,
            passes: _,
            states,
            count,
            captured,
            kept,
            chunk,
        } = self;
        Trainer {
            backend,
            queue,
            model,
            config,
            keys,
            objective,
            optimizer,
            passes,
            states,
            count,
            captured,
            kept,
            chunk,
        }
    }

    /// The same, each sequence in chunks of at most `rows` rows, each chunk a step of its own: by default a sequence is one chunk.
    #[must_use]
    pub const fn chunks(mut self, rows: NonZeroUsize) -> Self {
        self.chunk = Some(rows);
        self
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

    /// The trainer's plan passes.
    pub const fn passes(&self) -> &R {
        &self.passes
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

impl<B, A, Q, O, P, R> Trainer<B, A, Q, O, P, R>
where
    B: Backend + AddGradient + CopyRows + ReadBack,
    A: Trains<B>,
    Q: Queue<B>,
    O: Objective,
    P: Optimizer<B>,
    R: TrainsPass<B> + 'static,
    for<'a> R::Lower<'a, A::Experts>: Lower<B, A::State> + Takes<A::Experts>,
    for<'a> R::LowerBack<'a, A::Experts>: Lower<B, A::State> + Takes<A::Experts>,
{
    /// Runs one update of `update`'s sequences, in order: [their gradients](Self::gradients), then the optimizer's step of every
    /// trained record, published together with its state, the count and a new version of the model. Gives the update's mean loss
    /// over the rows that count, or none if it had nothing to learn and changed nothing. A failure leaves the model, the optimizer's
    /// state and the count as they were.
    pub fn update(&mut self, update: &[Example]) -> Result<Option<f32>> {
        let Some(seeds) = self.objective.seeds(update)? else {
            return Ok(None);
        };
        let attempt = self.attempt();
        let outcome = (|| {
            self.passes.begin_attempt(attempt)?;
            let gradients = self.compute_gradients(update, &seeds)?;
            self.step(attempt, &gradients.sums)?;
            self.passes.publish_attempt(attempt);
            Ok(Some(gradients.loss))
        })();
        if outcome.is_err() {
            self.passes.discard_attempt(attempt);
        }
        outcome
    }

    /// The gradients of `update`'s sequences, in order, and its mean loss. Parameter owners keep
    /// their sums private to the attempt, and discard them when this preview ends.
    pub fn gradients(&self, update: &[Example]) -> Result<Option<Gradients<B>>> {
        let Some(seeds) = self.objective.seeds(update)? else {
            return Ok(None);
        };
        let attempt = self.attempt();
        let outcome = self
            .passes
            .begin_attempt(attempt)
            .and_then(|()| self.compute_gradients(update, &seeds));
        self.passes.discard_attempt(attempt);
        outcome.map(Some)
    }

    /// An attempt identity distinct across trainers in this process.
    fn attempt(&self) -> TrainAttempt {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        TrainAttempt {
            id: NEXT.fetch_add(1, Ordering::Relaxed),
            base: self.count,
        }
    }

    /// Runs the forward and backward sequence walk in an open attempt.
    fn compute_gradients(&self, update: &[Example], seeds: &[Vec<f32>]) -> Result<Gradients<B>> {
        // Every sequence's seeds, before anything runs.
        if seeds.len() != update.len() {
            return Err(Error::mismatch(ObjectiveError::Sequences {
                actual: seeds.len(),
                expected: update.len(),
            }));
        }
        for (sequence, (example, values)) in update.iter().zip(seeds).enumerate() {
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
        for (example, seeds) in update.iter().zip(seeds) {
            example.check()?;
            stats.push(chunks::sequence(self, (example, seeds), &mut sums)?);
        }
        let loss = self.objective.loss(update, &stats);
        let sums: BTreeMap<_, _> = sums
            .into_iter()
            .filter_map(|(key, sum)| Some((key, sum?)))
            .collect();

        // A chunk's backward may reach only some of the records; the update's reach all.
        if let Some(key) = self.keys.iter().find(|&key| !sums.contains_key(key)) {
            return Err(Error::contract(TrainerError::MissingGradient {
                key: key.clone(),
            }));
        }
        Ok(Gradients { loss, sums })
    }

    /// The optimizer's step of every trained record from `sums`, published together once it has succeeded.
    fn step(
        &mut self,
        attempt: TrainAttempt,
        sums: &BTreeMap<ParamKey, Vec<B::Buffer>>,
    ) -> Result<()> {
        let (b, model) = (&*self.backend, &self.model);
        let number = self
            .count
            .checked_add(1)
            .ok_or_else(|| Error::request(TrainerError::UpdateCount(self.count)))?;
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
        self.passes.prepare_attempt(attempt)?;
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
