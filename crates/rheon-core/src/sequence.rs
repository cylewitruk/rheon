//! The submission boundary around sequence state.
//!
//! State changes only through a [`Step`]: one batch and the sequences it advances.
//!
//! 1. [`Step::stage`] reserves a step for a sequence. A sequence has at most one step outstanding, so its
//!    steps publish in order.
//! 2. [`Step::encode`] lowers a plan into the step's own batch. Lowering sees each sequence's committed
//!    state read-only, plus its staged step.
//! 3. [`Step::submit`] commits that batch. The staged steps can't be separated from it.
//! 4. [`Submitted::finish`] waits for the batch. Only success publishes, for every sequence at once;
//!    failure discards them all.
//!
//! Nothing blocks on cancellation. Dropping a [`Submitted`] whose batch hasn't resolved hands each step to
//! its sequence's retirement list, and the sequence stays busy until the batch resolves. Dropping a
//! [`Step`] before submission discards its steps; its batch was never committed.

use std::{
    fmt,
    sync::{
        Arc, Mutex, PoisonError,
        atomic::{AtomicBool, Ordering},
    },
};

use crate::{
    Backend, Batch as _, BatchId, Commit, Completion as _, Error, Queue, Result, SequenceState,
    ir::{Bindings, StepPlan, StepShape},
    lower::{self, Lower, LowerCx},
};

/// Shared between a sequence and its outstanding step.
struct Inner<S: SequenceState, B: Backend> {
    staged: AtomicBool,
    /// Steps whose batch was abandoned unresolved, kept until it resolves.
    retiring: Mutex<Vec<(B::Completion, S::Pending)>>,
}

/// A sequence's state with its submission boundary enforced.
pub struct Sequence<S: SequenceState, B: Backend> {
    state: S,
    inner: Arc<Inner<S, B>>,
}

impl<S: SequenceState + fmt::Debug, B: Backend> fmt::Debug for Sequence<S, B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Sequence")
            .field("state", &self.state)
            .field("busy", &self.is_busy())
            .finish_non_exhaustive()
    }
}

impl<S: SequenceState, B: Backend> Sequence<S, B> {
    /// Wraps `state`.
    pub fn new(state: S) -> Self {
        Self {
            state,
            inner: Arc::new(Inner {
                staged: AtomicBool::new(false),
                retiring: Mutex::default(),
            }),
        }
    }

    /// The committed state.
    pub const fn state(&self) -> &S {
        &self.state
    }

    /// Tokens committed so far.
    pub fn position(&self) -> usize {
        self.state.position()
    }

    /// Whether a step is staged, submitted, or retiring behind an unresolved batch.
    pub fn is_busy(&self) -> bool {
        if self.inner.staged.load(Ordering::Acquire) {
            return true;
        }
        let mut retiring = self
            .inner
            .retiring
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        retiring.retain(|(done, _)| done.poll().is_none());
        !retiring.is_empty()
    }

    /// Snapshots the committed state.
    pub fn checkpoint(&self) -> S::Checkpoint {
        self.state.checkpoint()
    }

    /// Returns to `checkpoint`. While the sequence [is busy](Self::is_busy), refuses and hands
    /// `checkpoint` back.
    pub fn restore(&mut self, checkpoint: S::Checkpoint) -> std::result::Result<(), S::Checkpoint> {
        if self.is_busy() {
            return Err(checkpoint);
        }
        self.state.restore(checkpoint);
        Ok(())
    }

    fn owns(&self, staged: &Staged<S, B>) -> bool {
        Arc::ptr_eq(&self.inner, &staged.guard.0)
    }
}

/// One sequence's staged step inside a [`Step`]: reserved positions and the pages it writes.
pub struct Staged<S: SequenceState, B: Backend> {
    step: S::Pending,
    tokens: usize,
    // Declared last: the sequence is released only after the step (and its pages) has dropped.
    guard: Release<S, B>,
}

/// Clears a sequence's staged flag when dropped.
struct Release<S: SequenceState, B: Backend>(Arc<Inner<S, B>>);

impl<S: SequenceState, B: Backend> Drop for Release<S, B> {
    fn drop(&mut self) {
        self.0.staged.store(false, Ordering::Release);
    }
}

impl<S: SequenceState, B: Backend> Staged<S, B> {
    /// The step's uncommitted work, for lowering.
    pub const fn step(&self) -> &S::Pending {
        &self.step
    }

    /// Tokens in the step.
    pub const fn tokens(&self) -> usize {
        self.tokens
    }
}

impl<S: SequenceState, B: Backend> fmt::Debug for Staged<S, B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Staged")
            .field("tokens", &self.tokens)
            .finish_non_exhaustive()
    }
}

/// One sequence taking part in a step: its committed state (read-only) and its staged step.
pub struct StepSequence<'a, S: SequenceState, B: Backend> {
    /// Committed state.
    pub state: &'a S,
    /// The step being encoded.
    pub staged: &'a Staged<S, B>,
}

/// A batch being encoded and the sequences it advances.
///
/// Membership is frozen once a plan is encoded, and a failed encode poisons the step, so it can only be
/// dropped. The batch is checked by id at submission, so one swapped out through [`batch_mut`](Self::batch_mut)
/// or [`LowerCx::batch`] is refused.
pub struct Step<S: SequenceState, B: Backend> {
    batch: B::Batch,
    id: BatchId,
    state: StepState,
    staged: Vec<Staged<S, B>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StepState {
    Staging,
    Encoded,
    Poisoned,
}

impl<S: SequenceState, B: Backend> fmt::Debug for Step<S, B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Step")
            .field("staged", &self.staged)
            .finish_non_exhaustive()
    }
}

impl<S: SequenceState, B: Backend> Step<S, B> {
    /// A step encoding into a new batch from `queue`.
    pub fn new<Q: Queue<B>>(queue: &Q) -> Self {
        let batch = queue.batch();
        Self {
            id: batch.id(),
            batch,
            state: StepState::Staging,
            staged: Vec::new(),
        }
    }

    /// The batch, for encoding work outside a plan.
    pub const fn batch_mut(&mut self) -> &mut B::Batch {
        &mut self.batch
    }

    /// Reserves a step of `tokens` tokens for `sequence`. Fails with [`Error::Pinned`] while the sequence
    /// [is busy](Sequence::is_busy), and with [`Error::InvalidConfig`] once a plan has been encoded.
    pub fn stage(&mut self, sequence: &mut Sequence<S, B>, tokens: usize) -> Result<()> {
        if self.state != StepState::Staging {
            return Err(Error::InvalidConfig(
                "step membership is frozen once encoded".into(),
            ));
        }
        if sequence.is_busy() || sequence.inner.staged.swap(true, Ordering::AcqRel) {
            return Err(Error::Pinned);
        }
        let guard = Release(Arc::clone(&sequence.inner));
        let step = sequence.state.stage(tokens)?;
        self.staged.push(Staged {
            step,
            tokens,
            guard,
        });
        Ok(())
    }

    /// Lowers `plan` into this step's batch, once. `sequences` are the staged sequences, in staging order,
    /// and must match the plan's [`StepShape`]. If lowering fails partway, the step is poisoned.
    pub fn encode(
        &mut self,
        plan: &StepPlan<B>,
        lowerers: &impl Lower<B, S>,
        values: &mut Bindings<B>,
        sequences: &[&Sequence<S, B>],
    ) -> Result<()> {
        if self.state != StepState::Staging {
            return Err(Error::InvalidConfig("step already encoded".into()));
        }
        check_members(&self.staged, sequences.iter().copied())?;
        check_shape(plan.shape(), &self.staged)?;
        self.state = StepState::Poisoned;
        let members: Vec<_> = sequences
            .iter()
            .zip(&self.staged)
            .map(|(seq, staged)| StepSequence {
                state: &seq.state,
                staged,
            })
            .collect();
        lower::encode(
            plan,
            lowerers,
            &mut LowerCx {
                values,
                batch: &mut self.batch,
                sequences: &members,
            },
        )?;
        self.state = StepState::Encoded;
        Ok(())
    }

    /// Commits the batch. The staged steps stay bound to its completion. Fails, without committing, if the
    /// step is poisoned or its batch was swapped out; the staged steps are then discarded.
    pub fn submit<Q: Queue<B>>(self, queue: &Q) -> Result<Submitted<S, B>> {
        let Self {
            batch,
            id,
            state,
            staged,
        } = self;
        if state == StepState::Poisoned {
            return Err(Error::InvalidConfig("step failed to encode".into()));
        }
        if batch.id() != id {
            return Err(Error::InvalidConfig("step's batch was replaced".into()));
        }
        Ok(Submitted {
            done: queue.commit(batch),
            staged,
        })
    }
}

/// Checks staged token counts against `shape`.
fn check_shape<S: SequenceState, B: Backend>(
    shape: StepShape,
    staged: &[Staged<S, B>],
) -> Result<()> {
    let fits = match shape {
        StepShape::Decode { sequences } => {
            staged.len() == sequences && staged.iter().all(|s| s.tokens == 1)
        }
        StepShape::Prefill { tokens } => matches!(staged, [s] if s.tokens == tokens),
        StepShape::Verify { draft } => matches!(staged, [s] if s.tokens == draft),
    };
    if fits {
        Ok(())
    } else {
        Err(Error::Shape(format!(
            "staged steps {:?} don't fit {shape:?}",
            staged.iter().map(Staged::tokens).collect::<Vec<_>>()
        )))
    }
}

fn check_members<'s, S: SequenceState + 's, B: Backend>(
    staged: &[Staged<S, B>],
    sequences: impl ExactSizeIterator<Item = &'s Sequence<S, B>>,
) -> Result<()> {
    if sequences.len() != staged.len() {
        return Err(Error::InvalidConfig(format!(
            "{} sequences for {} staged steps",
            sequences.len(),
            staged.len()
        )));
    }
    if sequences.zip(staged).all(|(seq, staged)| seq.owns(staged)) {
        Ok(())
    } else {
        Err(Error::InvalidConfig(
            "sequences don't match the staged steps".into(),
        ))
    }
}

/// A committed step. Dropping it unfinished never blocks: steps whose batch hasn't resolved retire to
/// their sequences.
pub struct Submitted<S: SequenceState, B: Backend> {
    done: B::Completion,
    staged: Vec<Staged<S, B>>,
}

impl<S: SequenceState, B: Backend> fmt::Debug for Submitted<S, B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Submitted")
            .field("done", &self.done)
            .field("staged", &self.staged)
            .finish()
    }
}

impl<S: SequenceState, B: Backend> Drop for Submitted<S, B> {
    fn drop(&mut self) {
        let resolved = self.done.poll().is_some();
        for Staged { step, guard, .. } in self.staged.drain(..) {
            if resolved {
                drop(step);
            } else {
                guard
                    .0
                    .retiring
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .push((self.done.clone(), step));
            }
            drop(guard);
        }
    }
}

impl<S: SequenceState, B: Backend> Submitted<S, B> {
    /// The batch's completion.
    pub const fn done(&self) -> &B::Completion {
        &self.done
    }

    /// Waits for the batch. On success, publishes each sequence's first `accepted[i]` tokens and returns
    /// how each was committed. On failure, discards every step and returns the failure; committed state
    /// is unchanged. `sequences` and `accepted` follow staging order.
    pub fn finish(
        mut self,
        sequences: &mut [&mut Sequence<S, B>],
        accepted: &[usize],
    ) -> Result<Vec<Commit>> {
        let outcome = self.done.wait_host();
        check_members(&self.staged, sequences.iter().map(|s| &**s))?;
        if accepted.len() != self.staged.len() {
            return Err(Error::InvalidConfig(format!(
                "{} accepted counts for {} steps",
                accepted.len(),
                self.staged.len()
            )));
        }
        if let Some((s, &n)) = self
            .staged
            .iter()
            .zip(accepted)
            .find(|(s, n)| **n > s.tokens)
        {
            return Err(Error::Shape(format!(
                "{n} accepted of a {}-token step",
                s.tokens
            )));
        }
        outcome?;
        let mut commits = Vec::with_capacity(accepted.len());
        for ((Staged { step, guard, .. }, seq), &n) in self
            .staged
            .drain(..)
            .zip(sequences.iter_mut())
            .zip(accepted)
        {
            commits.push(seq.state.publish(step, n));
            drop(guard);
        }
        Ok(commits)
    }
}
