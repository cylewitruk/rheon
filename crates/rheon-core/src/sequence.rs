//! The submission boundary around sequence state.
//!
//! State changes only through a [`Step`]: its batches and the sequences it advances.
//!
//! 1. [`Step::stage`] reserves a step for a sequence. A sequence has at most one step outstanding, so its
//!    steps publish in order.
//! 2. [`Step::encode`] lowers a plan into the step's batch. Lowering sees each sequence's committed state
//!    read-only, plus its staged step. [`Step::encode_segmented`] instead commits the plan in segments; at
//!    each boundary the host can wait on the segment (for example to read a route) before the rest is
//!    encoded, in a batch that waits on it.
//! 3. [`Step::submit`] commits the last batch. The staged steps can't be separated from the step's batches.
//! 4. [`Submitted::finish`] waits for every segment. Only success of all of them publishes, for every
//!    sequence at once; any failure discards them all.
//!
//! Nothing blocks on cancellation. Dropping a [`Submitted`], or a [`Step`] that has committed segments,
//! while any of them is unresolved hands each step to its sequence's retirement list, and the sequence
//! stays busy until they resolve. Dropping a [`Step`] that committed nothing discards its steps.

use std::{
    fmt, mem,
    num::NonZeroUsize,
    ops::Range,
    sync::{
        Arc, Mutex, PoisonError,
        atomic::{AtomicBool, Ordering},
    },
};

use crate::{
    Backend, Batch as _, BatchId, BufferId, Commit, Completion, Error, Faults, FreezeStep, Queue,
    QueueId, Resource, Result, SequenceState,
    ir::{Bindings, Effect, StateUse, StepPlan, StepShape},
    lower::{self, Captures, Lower},
};

/// Invalid staging, encoding or publication of a sequence step.
#[derive(Debug, thiserror::Error)]
pub enum StepError {
    /// The step has no recording batch.
    #[error("step has no batch")]
    NoBatch,
    /// Membership cannot change after encoding begins.
    #[error("step membership is frozen once encoding starts")]
    Frozen,
    /// The step has already been encoded.
    #[error("step already encoded")]
    Encoded,
    /// Encoding previously failed.
    #[error("step failed to encode")]
    Poisoned,
    /// Cuts must be ordered and inside the plan.
    #[error("{cuts:?} don't split a {len}-stage plan")]
    Cuts {
        /// Proposed segment boundaries.
        cuts: Vec<Cut>,
        /// Requested length.
        len: usize,
    },
    /// The plan was rejected.
    #[error("step's plan was rejected")]
    Rejected,
    /// The queue changed across segments.
    #[error(
        "a segment in another queue than the one it follows: {actual:?}, expected {expected:?}"
    )]
    Queue {
        /// Required value.
        expected: QueueId,
        /// Observed value.
        actual: QueueId,
    },
    /// The early recorder replaced its batch.
    #[error("early batch was replaced: {actual:?}, expected {expected:?}")]
    EarlyBatch {
        /// Required value.
        expected: BatchId,
        /// Observed value.
        actual: BatchId,
    },
    /// The recorder replaced the step batch.
    #[error("step's batch was replaced: {actual:?}, expected {expected:?}")]
    Batch {
        /// Required value.
        expected: BatchId,
        /// Observed value.
        actual: BatchId,
    },
    /// The staged lengths differ from the plan.
    #[error("staged steps {tokens:?} don't fit {shape:?}")]
    Shape {
        /// Tokens in the step.
        tokens: Vec<usize>,
        /// Requested shape.
        shape: StepShape,
    },
    /// The plan and sequence disagree on state use.
    #[error("a plan that writes {count} states, and uses state {top:?}, of {states}")]
    States {
        /// Number of entries.
        count: usize,
        /// Highest referenced state index.
        top: Option<usize>,
        /// Available state count.
        states: usize,
    },
    /// A sequence must be supplied for every step.
    #[error("{actual} sequences for {expected} staged steps")]
    Sequences {
        /// Observed value.
        actual: usize,
        /// Required value.
        expected: usize,
    },
    /// A sequence does not own the corresponding step.
    #[error("sequences don't match the staged steps")]
    Membership,
    /// A sequence had already decided a different prefix.
    #[error("another count of tokens than the step decided: {accepted} for sequence {index}")]
    Decision {
        /// Requested index.
        index: usize,
        /// Tokens accepted.
        accepted: usize,
    },
    /// Staged storage changed before publication.
    #[error(
        "a step's buffers were exchanged for others: sequence {index}, {expected:?} became {actual:?}"
    )]
    Buffers {
        /// Requested index.
        index: usize,
        /// Required value.
        expected: Vec<BufferId>,
        /// Observed value.
        actual: Vec<BufferId>,
    },
    /// The caller must name one accepted count per sequence.
    #[error("{actual} accepted counts for {expected} steps")]
    Counts {
        /// Observed value.
        actual: usize,
        /// Required value.
        expected: usize,
    },
    /// The accepted prefix exceeds the step.
    #[error("sequence {index} accepted {accepted} of a {tokens}-token step")]
    Accepted {
        /// Sequence in staging order.
        index: usize,
        /// Tokens accepted.
        accepted: usize,
        /// Tokens in the step.
        tokens: usize,
    },
    /// A stateful step must write before publication.
    #[error("accepted tokens of a step that wrote no states: {accepted} for sequence {index}")]
    Unwritten {
        /// Requested index.
        index: usize,
        /// Tokens accepted.
        accepted: usize,
    },
    /// A frozen step belongs to another model's states.
    #[error("a frozen step of another sequence state")]
    FrozenState,
    /// A backward's sequences must be its forward's frozen steps, in that step's order.
    #[error("a backward over a step other than its forward's")]
    NotItsForward,
    /// The forward was not encoded to be kept for a backward.
    #[error("a step that froze nothing for its backward")]
    NothingFrozen,
}

/// Shared between a sequence and its outstanding step.
struct Inner<S: SequenceState, B: Backend> {
    faults: Faults,
    staged: AtomicBool,
    /// Steps abandoned while some of their batches were unresolved, kept until all of them resolve.
    retiring: Mutex<Vec<Retired<S, B>>>,
}

/// A step kept alive behind the batches that may still use its pages.
struct Retired<S: SequenceState, B: Backend> {
    pending: Vec<B::Completion>,
    _step: S::Pending,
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

/// A refused restore always returns the caller's checkpoint.
#[derive(Debug, thiserror::Error)]
pub enum RestoreError<C> {
    /// A staged or retiring step still owns the sequence.
    #[error("sequence is busy")]
    Busy(C),
    /// The state rejected this checkpoint.
    #[error("incompatible checkpoint")]
    Incompatible(C),
}

impl<S: SequenceState, B: Backend> Sequence<S, B> {
    /// Wraps `state`.
    pub fn new(state: S) -> Self {
        Self {
            state,
            inner: Arc::new(Inner {
                faults: Faults::default(),
                staged: AtomicBool::new(false),
                retiring: Mutex::default(),
            }),
        }
    }

    /// Faults observed by this sequence and its retired work.
    pub fn faults(&self) -> &Faults {
        &self.inner.faults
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
        retiring.retain(|r| r.pending.iter().any(|c| c.poll().is_none()));
        !retiring.is_empty()
    }

    /// Snapshots the committed state.
    pub fn checkpoint(&self) -> S::Checkpoint {
        self.state.checkpoint()
    }

    /// Returns to `checkpoint`. While the sequence [is busy](Self::is_busy), or if `checkpoint` doesn't fit its
    /// state, refuses and hands `checkpoint` back.
    pub fn restore(
        &mut self,
        checkpoint: S::Checkpoint,
    ) -> Result<(), RestoreError<S::Checkpoint>> {
        if self.is_busy() {
            return Err(RestoreError::Busy(checkpoint));
        }
        self.state
            .restore(checkpoint)
            .map_err(RestoreError::Incompatible)
    }

    fn owns(&self, staged: &Staged<S, B>) -> bool {
        Arc::ptr_eq(&self.inner, &staged.guard.0)
    }
}

/// One sequence's staged step inside a [`Step`]: reserved positions and the pages it writes.
pub struct Staged<S: SequenceState, B: Backend> {
    step: S::Pending,
    /// The step's buffers.
    ids: Vec<BufferId>,
    tokens: usize,
    /// Where its frozen step is from, if it was [staged frozen](Step::stage_frozen).
    frozen: Option<FrozenFrom>,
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

/// One sequence taking part in a step: what is committed (read-only) and its staged step, reached one state at a
/// time.
pub struct StepSequence<'a, S: SequenceState, B: Backend> {
    state: &'a S,
    staged: &'a mut Staged<S, B>,
}

impl<S: SequenceState, B: Backend> StepSequence<'_, S, B> {
    /// What the sequence belongs to.
    pub fn model(&self) -> &S::Model {
        self.state.model()
    }

    /// Tokens committed before the step.
    pub fn position(&self) -> usize {
        self.state.position()
    }

    /// Tokens in the step.
    pub const fn tokens(&self) -> usize {
        self.staged.tokens
    }

    fn held(&mut self, used: StateUse) -> Result<S::Held<'_>> {
        self.state.held(&mut self.staged.step, used)
    }

    fn held_each(&mut self, used: &[StateUse]) -> Result<Vec<S::Held<'_>>> {
        self.state.held_each(&mut self.staged.step, used)
    }
}

/// The sequences of a step, in batch order, which lowering can't change.
pub struct StepSequences<'a, S: SequenceState, B: Backend>(Vec<StepSequence<'a, S, B>>);

impl<'a, S: SequenceState, B: Backend> StepSequences<'a, S, B> {
    /// Tokens of all sequences: the rows of the step.
    pub fn tokens(&self) -> usize {
        self.iter().map(StepSequence::tokens).sum()
    }

    /// The sequences.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = &StepSequence<'a, S, B>> {
        self.0.iter()
    }

    /// State `used` of each sequence. Lowerers reach it through [`StageSequences`](lower::StageSequences).
    pub fn held(&mut self, used: StateUse) -> Result<Vec<S::Held<'_>>> {
        self.0.iter_mut().map(|s| s.held(used)).collect()
    }

    /// States `used` of each sequence, one list a sequence, in `used`'s order. Lowerers reach them through
    /// [`StageSequences`](lower::StageSequences).
    pub fn held_each(&mut self, used: &[StateUse]) -> Result<Vec<Vec<S::Held<'_>>>> {
        self.0.iter_mut().map(|s| s.held_each(used)).collect()
    }
}

/// The batches being encoded and the sequences they advance.
///
/// Membership is frozen once encoding starts, and a failed encode poisons the step, so it can only be
/// dropped. Every batch is checked by id when it is committed, so one swapped out through
/// [`batch_mut`](Self::batch_mut) or [`LowerCx::batch`] is refused. (A batch smuggled out that way and
/// committed elsewhere publishes nothing; the pages it touches stay protected by the
/// [`in_use`](crate::DeviceBuffer::in_use) rule.)
pub struct Step<S: SequenceState, B: Backend> {
    /// The batch being encoded. `None` only while a segment is being committed, before its continuation
    /// opens, so a backend with a single batch slot is never asked for a second one.
    batch: Option<B::Batch>,
    id: BatchId,
    /// The first batch's, which identifies the step.
    began: BatchId,
    state: StepState,
    staged: Vec<Staged<S, B>>,
    /// Completions of the segments committed so far.
    segments: Vec<B::Completion>,
    /// How many of them, from the first, are known to have succeeded, or are waited for by what follows.
    waited: usize,
    /// The queue that the others are in, if what follows goes by its order.
    bound: Option<QueueId>,
    /// The most that may be.
    most_ahead: usize,
    /// Whether a plan that writes states was encoded.
    writes: bool,
    /// Each staged sequence's state as the step began and its step frozen, if the forward kept them for a backward.
    frozen: Vec<FrozenStep<S>>,
}

/// One sequence's state as a step began, and its step frozen as the step's readers saw it ([`FreezeStep`]).
pub struct FrozenStep<S: SequenceState> {
    start: S::Checkpoint,
    step: S::Pending,
    tokens: usize,
    from: FrozenFrom,
}

/// Where a frozen step is from: the forward step that froze it, and its place among that step's sequences.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FrozenFrom {
    forward: BatchId,
    member: usize,
}

impl<S: SequenceState> fmt::Debug for FrozenStep<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FrozenStep")
            .field("tokens", &self.tokens)
            .finish_non_exhaustive()
    }
}

/// What a published forward step's backward reads of its sequences: each one's state as the step began and its step as the step's
/// readers saw it, whatever publication then did. From [`Submitted::forwarded`]; a backward step [stages](Step::stage_frozen) them.
#[derive(Debug)]
pub struct Forwarded<S: SequenceState> {
    sequences: Vec<FrozenStep<S>>,
}

impl<S: SequenceState> Forwarded<S> {
    /// Each sequence's, in staging order.
    pub fn into_sequences(self) -> Vec<FrozenStep<S>> {
        self.sequences
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StepState {
    /// Nothing encoded yet.
    Staging,
    /// A plan was rejected before anything was encoded. Encoding may be retried; submission is refused.
    Rejected,
    /// The whole plan is encoded.
    Encoded,
    /// Encoding failed after it started.
    Poisoned,
}

/// How many segments may follow each other without the host, unless a step says otherwise: enough to keep a device busy.
const MOST_AHEAD: usize = 3;

/// Where a step ends a segment, by the stage that the next one begins with.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Cut {
    /// The host takes part. What follows waits on the segment, so it never runs before, or after the failure of,
    /// the work it follows.
    Land(usize),
    /// The next segment follows at once, in the queue's order. It runs also if this one fails, on whatever it left
    /// behind. So it may write only what nobody sees unless the step is published: the step's own buffers.
    Submit(usize),
}

impl Cut {
    /// Orders and combines overlapping cuts, preserving a host landing at a shared boundary.
    pub fn ordered(mut cuts: Vec<Self>) -> Vec<Self> {
        cuts.sort_by_key(|cut| (cut.stage(), matches!(cut, Self::Submit(_))));
        cuts.dedup_by_key(|cut| cut.stage());
        cuts
    }

    /// The stage that the next segment begins with.
    pub const fn stage(self) -> usize {
        match self {
            Self::Land(stage) | Self::Submit(stage) => stage,
        }
    }
}

impl<S: SequenceState, B: Backend> fmt::Debug for Step<S, B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Step")
            .field("staged", &self.staged)
            .field("segments", &self.segments.len())
            .finish_non_exhaustive()
    }
}

impl<S: SequenceState, B: Backend> Drop for Step<S, B> {
    fn drop(&mut self) {
        retire(&mut self.staged, &self.segments);
    }
}

impl<S: SequenceState, B: Backend> Step<S, B> {
    /// A step encoding into a new batch from `queue`.
    pub fn new<Q: Queue<B>>(queue: &Q) -> Self {
        let batch = queue.batch();
        Self {
            id: batch.id(),
            began: batch.id(),
            batch: Some(batch),
            state: StepState::Staging,
            staged: Vec::new(),
            segments: Vec::new(),
            waited: 0,
            bound: None,
            most_ahead: MOST_AHEAD,
            writes: false,
            frozen: Vec::new(),
        }
    }

    /// How many segments that follow each other by a [`Cut::Submit`] may be under way, with the one that's recorded: 3, unless this says
    /// otherwise. [Early](Boundary::early) work counts, and what follows a [`Cut::Land`] doesn't. Each keeps its scratch memory. The host waits for the oldest before it records another, so nothing that they wait for may
    /// need this thread.
    pub const fn run_ahead(&mut self, most: NonZeroUsize) {
        self.most_ahead = most.get();
    }

    /// The batch, for encoding work outside a plan. Replacing it makes encoding and submission fail. Fails
    /// only on a step poisoned at a segment boundary (a failed segment commit, or an `at_boundary` callback
    /// that returned an error), which has no batch left.
    pub fn batch_mut(&mut self) -> Result<&mut B::Batch> {
        self.batch
            .as_mut()
            .ok_or_else(|| Error::contract(StepError::NoBatch))
    }

    /// Reserves a step of `tokens` tokens for `sequence`. Fails with [`Error::Pinned`] while the sequence
    /// [is busy](Sequence::is_busy), and with [`Error::Contract`] once encoding has started.
    pub fn stage(&mut self, sequence: &mut Sequence<S, B>, tokens: usize) -> Result<()> {
        self.stage_as(sequence, tokens, false)
    }

    /// Stages, for `sequence`, the frozen step of a [forwarded](Submitted::forwarded) one, `frozen`, on its state as that step began:
    /// for the step's backward, which reads it as the forward's readers did. Fails as [`stage`](Self::stage) does, and if `frozen`
    /// is of another model's state; then `sequence` is as it was.
    pub fn stage_frozen(
        &mut self,
        sequence: &mut Sequence<S, B>,
        frozen: FrozenStep<S>,
    ) -> Result<()> {
        if !matches!(self.state, StepState::Staging | StepState::Rejected) {
            return Err(Error::contract(StepError::Frozen));
        }
        let FrozenStep {
            start,
            step,
            tokens,
            from,
        } = frozen;

        sequence.restore(start).map_err(|refused| match refused {
            RestoreError::Busy(_) => Error::Pinned(Resource::Sequence),
            RestoreError::Incompatible(_) => Error::contract(StepError::FrozenState),
        })?;
        if sequence.inner.staged.swap(true, Ordering::AcqRel) {
            return Err(Error::Pinned(Resource::Sequence));
        }
        let guard = Release(Arc::clone(&sequence.inner));
        self.staged.push(Staged {
            ids: S::buffers(&step),
            step,
            tokens,
            frozen: Some(from),
            guard,
        });
        Ok(())
    }

    /// The same for a step whose rows are checked, of which any first part may be [kept](SequenceState::stage_checked).
    pub fn stage_checked(&mut self, sequence: &mut Sequence<S, B>, tokens: usize) -> Result<()> {
        self.stage_as(sequence, tokens, true)
    }

    fn stage_as(
        &mut self,
        sequence: &mut Sequence<S, B>,
        tokens: usize,
        checked: bool,
    ) -> Result<()> {
        if !matches!(self.state, StepState::Staging | StepState::Rejected) {
            return Err(Error::contract(StepError::Frozen));
        }
        if sequence.is_busy() || sequence.inner.staged.swap(true, Ordering::AcqRel) {
            return Err(Error::Pinned(Resource::Sequence));
        }
        let guard = Release(Arc::clone(&sequence.inner));
        let step = if checked {
            sequence.state.stage_checked(tokens)
        } else {
            sequence.state.stage(tokens)
        };
        let step = match step {
            Ok(step) => step,
            Err(error) => {
                drop(guard);
                return Err(error);
            }
        };
        self.staged.push(Staged {
            ids: S::buffers(&step),
            step,
            tokens,
            frozen: None,
            guard,
        });
        Ok(())
    }

    /// Lowers all of `plan` into the step's batch, once. `sequences` are the staged sequences, in staging
    /// order, and must match the plan's [`StepShape`].
    ///
    /// The plan is first validated and checked against `lowerers`; if that fails, nothing is encoded, the
    /// error is returned and encoding may be retried, but the step can't be submitted until it succeeds.
    /// If lowering fails partway, the step is poisoned.
    pub fn encode(
        &mut self,
        plan: &StepPlan<B>,
        lowerers: &impl Lower<B, S>,
        values: &mut Bindings<B>,
        sequences: &[&Sequence<S, B>],
    ) -> Result<()> {
        self.preflight(plan, lowerers, sequences, &[])?;
        self.state = StepState::Poisoned;
        self.lower_stages(
            plan,
            0..plan.stages().len(),
            lowerers,
            values,
            (sequences, None),
        )?;
        self.state = StepState::Encoded;
        self.writes = written(plan).next().is_some();
        Ok(())
    }

    /// Lowers a training step's `forward` plan, once, in segments as [`encode_segmented`](Self::encode_segmented) does, committed to
    /// `queue` at `cuts`, at which the host does nothing, with `captures`, what its lowerers keep for the backward's; then, in the last segment, freezes each
    /// sequence's step as its readers saw it, and notes its state
    /// as the step began, for the step's backward to read once it is [forwarded](Submitted::forwarded). If freezing fails, the step is
    /// poisoned.
    pub fn encode_kept<Q: Queue<B>>(
        &mut self,
        (queue, cuts): (&Q, &[Cut]),
        (forward, lowerers, values): (&StepPlan<B>, &impl Lower<B, S>, &mut Bindings<B>),
        (sequences, captures): (&[&Sequence<S, B>], &mut Captures<B>),
    ) -> Result<()>
    where
        S: FreezeStep<B>,
    {
        self.encode_kept_with(
            (queue, cuts),
            (forward, lowerers, values),
            (sequences, captures),
            |_, _, _, _| Ok(()),
        )
    }

    /// As [`encode_kept`](Self::encode_kept), with host work at each landing.
    pub fn encode_kept_with<Q: Queue<B>>(
        &mut self,
        (queue, cuts): (&Q, &[Cut]),
        (forward, lowerers, values): (&StepPlan<B>, &impl Lower<B, S>, &mut Bindings<B>),
        (sequences, captures): (&[&Sequence<S, B>], &mut Captures<B>),
        mut land: impl FnMut(
            usize,
            &mut Boundary<'_, B, Q>,
            &mut Bindings<B>,
            &mut Captures<B>,
        ) -> Result<()>,
    ) -> Result<()>
    where
        S: FreezeStep<B>,
    {
        self.preflight(forward, lowerers, sequences, cuts)?;
        captures.kept_by(self.began, sequences.len())?;
        let kept = (sequences, Some(captures));
        values.drop_early();
        let encoded = self.encode_cuts(
            queue,
            forward,
            lowerers,
            values,
            kept,
            cuts,
            |stage, at, values, captures| {
                land(
                    stage,
                    at,
                    values,
                    captures.ok_or_else(|| Error::contract(StepError::NotItsForward))?,
                )
            },
        );
        values.drop_early();
        encoded?;

        let batch = own_batch::<B>(&mut self.batch, self.id)?;
        let mut frozen = Vec::with_capacity(sequences.len());
        for (member, (sequence, staged)) in sequences.iter().zip(&self.staged).enumerate() {
            frozen.push(FrozenStep {
                start: sequence.checkpoint(),
                step: sequence.state.freeze(&staged.step, batch)?,
                tokens: staged.tokens,
                from: FrozenFrom {
                    forward: self.began,
                    member,
                },
            });
        }
        self.frozen = frozen;
        self.state = StepState::Encoded;
        self.writes = written(forward).next().is_some();
        Ok(())
    }

    /// Lowers a training step's `backward` plan, once, in segments as [`encode_kept`](Self::encode_kept) does, with `captures`: over sequences
    /// staged with [`stage_frozen`](Self::stage_frozen), which its stages read as the forward's did. Checked, and poisoned on failure,
    /// as [`encode_segmented`](Self::encode_segmented); refused unless its sequences are the
    /// frozen steps of the forward that kept into `captures`, in that
    /// step's order.
    pub fn encode_back<Q: Queue<B>>(
        &mut self,
        (queue, cuts): (&Q, &[Cut]),
        (backward, lowerers, values): (&StepPlan<B>, &impl Lower<B, S>, &mut Bindings<B>),
        (sequences, captures): (&[&Sequence<S, B>], &mut Captures<B>),
    ) -> Result<()> {
        // Each of its forward's frozen steps, in that step's order.
        let ordered = captures.forward().is_some_and(|(forward, members)| {
            self.staged.len() == members
                && (self.staged.iter().enumerate()).all(|(member, staged)| {
                    staged
                        .frozen
                        .is_some_and(|from| from.forward == forward && from.member == member)
                })
        });
        if !ordered {
            return Err(Error::contract(StepError::NotItsForward));
        }
        self.preflight(backward, lowerers, sequences, cuts)?;
        let kept = (sequences, Some(captures));
        self.encode_cuts(
            queue,
            backward,
            lowerers,
            values,
            kept,
            cuts,
            |_, at, _, _| at.wait(),
        )?;
        self.state = StepState::Encoded;
        self.writes = written(backward).next().is_some();
        Ok(())
    }

    /// Lowers all of `plan` in segments, committing to `queue` at each of `cuts`, whose stages (strictly
    /// increasing, inside the plan) begin the next segment. After a [`Cut::Land`], `at_boundary` gets the
    /// [`Boundary`] and the bindings: the host may start work early, wait for the segment, read results (a route) and bind
    /// values for the rest. Publication waits for every segment, and for none of them to have failed.
    /// Preflight and failures behave as in [`encode`](Self::encode); a failure after the first commit
    /// poisons the step, whose committed segments then keep the staged pages alive until they resolve.
    ///
    /// After a [`Cut::Submit`] or [early](Boundary::early) work, the rest has to go to the same queue, also the last segment, which [`submit`](Self::submit) commits.
    #[expect(
        clippy::too_many_arguments,
        reason = "one call keeps plan, lowerers and bindings together"
    )]
    pub fn encode_segmented<Q: Queue<B>>(
        &mut self,
        queue: &Q,
        plan: &StepPlan<B>,
        lowerers: &impl Lower<B, S>,
        values: &mut Bindings<B>,
        sequences: &[&Sequence<S, B>],
        cuts: &[Cut],
        mut at_boundary: impl FnMut(&mut Boundary<'_, B, Q>, &mut Bindings<B>) -> Result<()>,
    ) -> Result<()> {
        self.preflight(plan, lowerers, sequences, cuts)?;
        // Nothing of an earlier step is taken for this one's, and nothing of this one stays behind.
        values.drop_early();
        let all = (sequences, None);
        let encoded = self.encode_cuts(
            queue,
            plan,
            lowerers,
            values,
            all,
            cuts,
            |_, at, values, _| at_boundary(at, values),
        );
        values.drop_early();
        encoded?;
        self.state = StepState::Encoded;
        self.writes = written(plan).next().is_some();
        Ok(())
    }

    /// Lowers all of `plan` in segments, with `captures` where a training step has them. The step stays poisoned: whoever calls it
    /// says when it is encoded.
    #[expect(clippy::too_many_arguments, reason = "those of one call")]
    fn encode_cuts<Q: Queue<B>>(
        &mut self,
        queue: &Q,
        plan: &StepPlan<B>,
        lowerers: &impl Lower<B, S>,
        values: &mut Bindings<B>,
        (sequences, mut captures): (&[&Sequence<S, B>], Option<&mut Captures<B>>),
        cuts: &[Cut],
        mut at_boundary: impl FnMut(
            usize,
            &mut Boundary<'_, B, Q>,
            &mut Bindings<B>,
            Option<&mut Captures<B>>,
        ) -> Result<()>,
    ) -> Result<()> {
        self.state = StepState::Poisoned;
        let mut start = 0;
        for &cut in cuts {
            let end = cut.stage();
            self.wait_ahead(self.most_ahead - 1)?;
            let kept = captures.as_deref_mut();
            self.lower_stages(plan, start..end, lowerers, values, (sequences, kept))?;
            let done = self.commit_segment(queue)?;
            match cut {
                Cut::Land(_) => {
                    let at = self.segments.len() - 1;
                    // No batch is open while the host works at the boundary, so it can use the queue itself.
                    let mut boundary = Boundary {
                        queue,
                        segments: &mut self.segments,
                        waited: &mut self.waited,
                        most: self.most_ahead,
                        at,
                    };
                    at_boundary(end, &mut boundary, values, captures.as_deref_mut())?;
                    // The segment may have succeeded on what one before it left behind.
                    self.wait_for(at)?;
                    self.continue_after(queue, Some(&done));
                    self.waited = self.waited.max(at + 1);
                    self.bound = (self.segments.len() > at + 1).then(|| queue.id());
                }
                Cut::Submit(_) => {
                    self.continue_after(queue, None);
                    self.bound = Some(queue.id());
                }
            }
            start = end;
        }
        self.wait_ahead(self.most_ahead - 1)?;
        self.lower_stages(
            plan,
            start..plan.stages().len(),
            lowerers,
            values,
            (sequences, captures),
        )
    }

    /// Checks everything that can be checked before encoding. Leaves the step retryable but unsubmittable
    /// on failure.
    fn preflight(
        &mut self,
        plan: &StepPlan<B>,
        lowerers: &impl Lower<B, S>,
        sequences: &[&Sequence<S, B>],
        cuts: &[Cut],
    ) -> Result<()> {
        match self.state {
            StepState::Staging | StepState::Rejected => {}
            StepState::Encoded => return Err(Error::contract(StepError::Encoded)),
            StepState::Poisoned => {
                return Err(Error::contract(StepError::Poisoned));
            }
        }
        let len = plan.stages().len();
        let outcome = check_members(&self.staged, sequences.iter().copied())
            .and_then(|()| check_shape(plan.shape(), &self.staged))
            .and_then(|()| lower::check(plan, lowerers))
            .and_then(|()| check_used(plan, sequences))
            .and_then(|()| {
                let mut stages = cuts.iter().map(|cut| cut.stage());
                let inside = stages.clone().all(|stage| 0 < stage && stage < len);
                let mut last = 0;
                let increasing = stages.all(|stage| mem::replace(&mut last, stage) < stage);
                if increasing && inside {
                    Ok(())
                } else {
                    Err(Error::request(StepError::Cuts {
                        cuts: cuts.to_vec(),
                        len,
                    }))
                }
            });
        if outcome.is_err() {
            self.state = StepState::Rejected;
        }
        outcome
    }

    /// Lowers `stages` of `plan` into the current batch, refusing a batch that isn't the step's own, before
    /// and after lowering.
    fn lower_stages(
        &mut self,
        plan: &StepPlan<B>,
        stages: Range<usize>,
        lowerers: &impl Lower<B, S>,
        values: &mut Bindings<B>,
        (sequences, captures): (&[&Sequence<S, B>], Option<&mut Captures<B>>),
    ) -> Result<()> {
        let mut members = StepSequences(
            sequences
                .iter()
                .zip(&mut self.staged)
                .map(|(seq, staged)| StepSequence {
                    state: &seq.state,
                    staged,
                })
                .collect(),
        );
        let batch = own_batch::<B>(&mut self.batch, self.id)?;
        lower::encode(
            plan,
            stages,
            lowerers,
            values,
            batch,
            (&mut members, captures),
        )?;
        own_batch::<B>(&mut self.batch, self.id).map(|_| ())
    }

    /// Commits the current batch as a segment. The step has no batch until [`continue_after`] opens one.
    ///
    /// [`continue_after`]: Self::continue_after
    fn commit_segment<Q: Queue<B>>(&mut self, queue: &Q) -> Result<B::Completion> {
        let batch = self.take_batch()?;
        let done = queue.commit(batch);
        self.segments.push(done.clone());
        Ok(done)
    }

    /// Waits until all but the last `most` segments have succeeded.
    fn wait_ahead(&mut self, most: usize) -> Result<()> {
        self.wait_for(self.segments.len().saturating_sub(most))
    }

    /// Waits until the first `count` segments have succeeded.
    fn wait_for(&mut self, count: usize) -> Result<()> {
        wait_for(&self.segments, &mut self.waited, count)
    }

    /// Opens the batch that continues the step, waiting on segment `done` if there is one.
    fn continue_after<Q: Queue<B>>(&mut self, queue: &Q, done: Option<&B::Completion>) {
        let mut next = queue.batch();
        if let Some(done) = done {
            next.wait(done);
        }
        self.id = next.id();
        self.batch = Some(next);
    }

    /// Completions of the segments committed so far. One may succeed though one before it has failed.
    pub fn completions(&self) -> impl Iterator<Item = &B::Completion> {
        self.segments.iter()
    }

    /// Commits the last batch. The staged steps stay bound to the step's completions. Fails, without
    /// committing, if a plan was rejected or failed to encode, or the batch was swapped out; the staged steps
    /// are then discarded, or retired behind segments already committed.
    pub fn submit<Q: Queue<B>>(mut self, queue: &Q) -> Result<Submitted<S, B>> {
        match self.state {
            StepState::Rejected => {
                return Err(Error::contract(StepError::Rejected));
            }
            StepState::Poisoned => {
                return Err(Error::contract(StepError::Poisoned));
            }
            StepState::Staging | StepState::Encoded => {}
        }
        if let Some(expected) = self.bound
            && expected != queue.id()
        {
            return Err(Error::contract(StepError::Queue {
                expected,
                actual: queue.id(),
            }));
        }
        let batch = self.take_batch()?;
        // Commit before taking the earlier segments: if committing unwinds, dropping the step still
        // retires the staged pages behind them.
        let done = queue.commit(batch);
        Ok(Submitted {
            segments: mem::take(&mut self.segments),
            writes: self.writes,
            done,
            staged: mem::take(&mut self.staged),
            frozen: mem::take(&mut self.frozen),
        })
    }

    /// Takes the current batch for committing. Fails if it isn't the step's own.
    fn take_batch(&mut self) -> Result<B::Batch> {
        own_batch::<B>(&mut self.batch, self.id)?;
        self.batch
            .take()
            .ok_or_else(|| Error::contract(StepError::NoBatch))
    }
}

/// Waits until the first `count` of `segments` have succeeded. `waited` of them are known to have.
fn wait_for<C: Completion>(segments: &[C], waited: &mut usize, count: usize) -> Result<()> {
    while *waited < count {
        segments[*waited].wait_host()?;
        *waited += 1;
    }
    Ok(())
}

/// Where the host takes part in a step, at a [`Cut::Land`]: a segment has been committed, and the next one isn't open.
pub struct Boundary<'a, B: Backend, Q> {
    queue: &'a Q,
    segments: &'a mut Vec<B::Completion>,
    waited: &'a mut usize,
    most: usize,
    /// The segment.
    at: usize,
}

impl<B: Backend, Q> fmt::Debug for Boundary<'_, B, Q> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Boundary")
            .field("segment", &self.at)
            .finish_non_exhaustive()
    }
}

impl<B: Backend, Q: Queue<B>> Boundary<'_, B, Q> {
    /// Whether the segment, and all before it, have succeeded, if that is known.
    pub fn poll(&self) -> Option<Result<()>> {
        let mut all = self.segments[..=self.at].iter().map(Completion::poll);
        all.find(|done| !matches!(done, Some(Ok(()))))
            .unwrap_or(Some(Ok(())))
    }

    /// Waits until the segment, and all before it, have succeeded.
    pub fn wait(&mut self) -> Result<()> {
        wait_for(self.segments, self.waited, self.at + 1)
    }

    /// Commits what `record` records, as a segment of the step that follows in the queue's order, and that nothing waits for. It counts
    /// among those that [may be under way](Step::run_ahead). It may write only what nobody sees unless the step is published.
    pub fn early(
        &mut self,
        record: impl FnOnce(&mut B::Batch) -> Result<()>,
    ) -> Result<B::Completion> {
        let count = (self.segments.len() + 1).saturating_sub(self.most);
        wait_for(self.segments, self.waited, count)?;
        let mut batch = self.queue.batch();
        let id = batch.id();
        record(&mut batch)?;
        if batch.id() != id {
            return Err(Error::contract(StepError::EarlyBatch {
                expected: id,
                actual: batch.id(),
            }));
        }
        let done = self.queue.commit(batch);
        self.segments.push(done.clone());
        Ok(done)
    }
}

/// The step's batch, if it is still the one with `id`.
fn own_batch<B: Backend>(batch: &mut Option<B::Batch>, id: BatchId) -> Result<&mut B::Batch> {
    let batch = batch
        .as_mut()
        .ok_or_else(|| Error::contract(StepError::NoBatch))?;
    let actual = batch.id();
    if actual != id {
        return Err(Error::contract(StepError::Batch {
            expected: id,
            actual,
        }));
    }
    Ok(batch)
}

/// [Encodes](lower::encode) a plan that uses no sequences, outside a step. Call [`lower::check`] on it first.
pub fn encode_stateless<B: Backend, S: SequenceState>(
    plan: &StepPlan<B>,
    stages: Range<usize>,
    lowerers: &impl Lower<B, S>,
    values: &mut Bindings<B>,
    batch: &mut B::Batch,
) -> Result<()> {
    lower::encode(
        plan,
        stages,
        lowerers,
        values,
        batch,
        (&mut StepSequences(Vec::new()), None),
    )
}

/// Discards `staged`, or hands each step to its sequence's retirement list while any of `pending` is
/// unresolved.
fn retire<S: SequenceState, B: Backend>(staged: &mut Vec<Staged<S, B>>, pending: &[B::Completion]) {
    // Registration covers both sides of the race with resolution. Do it before
    // filtering ready handles or releasing any sequence's staging guard.
    for staged in staged.iter() {
        for completion in pending {
            completion.report_fault_to(&staged.guard.0.faults);
        }
    }
    let unresolved: Vec<_> = pending
        .iter()
        .filter(|c| c.poll().is_none())
        .cloned()
        .collect();
    for Staged { step, guard, .. } in staged.drain(..) {
        if unresolved.is_empty() {
            drop(step);
        } else {
            guard
                .0
                .retiring
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(Retired {
                    pending: unresolved.clone(),
                    _step: step,
                });
        }
        drop(guard);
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
        StepShape::Verify { draft } => {
            matches!(staged, [s] if draft.checked_add(1) == Some(s.tokens))
        }
    };
    if fits {
        Ok(())
    } else {
        Err(Error::mismatch(StepError::Shape {
            tokens: staged.iter().map(Staged::tokens).collect(),
            shape,
        }))
    }
}

/// States that `plan` writes.
fn written<B: Backend>(plan: &StepPlan<B>) -> impl Iterator<Item = u16> {
    let used = plan.stages().iter().flat_map(|s| &s.states);
    let used = used.filter(|used| used.effect == Effect::Writes);
    used.map(|used| used.state)
}

/// Checks that `plan` uses only states of each sequence, and writes all of them or none.
fn check_used<S: SequenceState, B: Backend>(
    plan: &StepPlan<B>,
    sequences: &[&Sequence<S, B>],
) -> Result<()> {
    let used = plan.stages().iter().flat_map(|s| &s.states);
    let top = used.map(|used| usize::from(used.state)).max();
    let count = written(plan).count();
    for sequence in sequences {
        let states = sequence.state.states();
        if top.is_some_and(|top| top >= states) || (count > 0 && count != states) {
            return Err(Error::contract(StepError::States { count, top, states }));
        }
    }
    Ok(())
}

fn check_members<'s, S: SequenceState + 's, B: Backend>(
    staged: &[Staged<S, B>],
    sequences: impl ExactSizeIterator<Item = &'s Sequence<S, B>>,
) -> Result<()> {
    if sequences.len() != staged.len() {
        return Err(Error::contract(StepError::Sequences {
            actual: sequences.len(),
            expected: staged.len(),
        }));
    }
    if sequences.zip(staged).all(|(seq, staged)| seq.owns(staged)) {
        Ok(())
    } else {
        Err(Error::contract(StepError::Membership))
    }
}

/// A committed step. Dropping it unfinished never blocks: steps whose batches haven't all resolved retire
/// to their sequences.
pub struct Submitted<S: SequenceState, B: Backend> {
    /// Completions of the segments committed before the last batch.
    segments: Vec<B::Completion>,
    /// Whether the plan writes states.
    writes: bool,
    done: B::Completion,
    staged: Vec<Staged<S, B>>,
    /// What [`encode_kept`](Step::encode_kept) froze.
    frozen: Vec<FrozenStep<S>>,
}

impl<S: SequenceState, B: Backend> fmt::Debug for Submitted<S, B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Submitted")
            .field("segments", &self.segments)
            .field("done", &self.done)
            .field("staged", &self.staged)
            .finish_non_exhaustive()
    }
}

impl<S: SequenceState, B: Backend> Drop for Submitted<S, B> {
    fn drop(&mut self) {
        let pending: Vec<_> = self.completions().cloned().collect();
        retire(&mut self.staged, &pending);
    }
}

impl<S: SequenceState, B: Backend> Submitted<S, B> {
    /// Waits for every segment, and publishes nothing: the staged steps are dropped, and their sequences are as they were. Gives the
    /// first failure, if any.
    pub fn discard(self) -> Result<()> {
        self.wait()
    }

    /// Drain every segment, retaining a later fault alongside the first failure.
    fn wait(&self) -> Result<()> {
        let mut outcome = Ok(());
        for done in self.completions() {
            if let Err(error) = done.wait_host() {
                outcome = Err(match outcome {
                    Ok(()) => error,
                    Err(first) => Error::followed_by(first, error),
                });
            }
        }
        outcome
    }

    /// [Finishes](Self::finish) a step that [`encode_kept`](Step::encode_kept) encoded, every row accepted, and gives what its backward
    /// reads of its sequences, frozen before publication: each one's state as the step began, and its step as its readers saw it. Fails
    /// as `finish` does, then publishing nothing, and for a step that froze nothing.
    pub fn forwarded(mut self, sequences: &mut [&mut Sequence<S, B>]) -> Result<Forwarded<S>> {
        if self.frozen.len() != self.staged.len() {
            return Err(Error::contract(StepError::NothingFrozen));
        }
        let frozen = mem::take(&mut self.frozen);
        let accepted: Vec<usize> = self.staged.iter().map(|s| s.tokens).collect();
        self.finish(sequences, &accepted)?;
        Ok(Forwarded { sequences: frozen })
    }

    /// The last batch's completion.
    pub const fn done(&self) -> &B::Completion {
        &self.done
    }

    /// Completions of every segment, the last batch last.
    pub fn completions(&self) -> impl Iterator<Item = &B::Completion> {
        self.segments.iter().chain([&self.done])
    }

    /// Waits for every segment. On success of all, publishes each sequence's first `accepted[i]` tokens and
    /// returns how each was committed. On any failure, discards every step and returns the first failure;
    /// committed state is unchanged. Fails with [`Error::Pinned`] if a step isn't
    /// [settled](SequenceState::settled), and with [`Error::Contract`] if one accepts tokens though no plan wrote its states, or
    /// another count than it [decided](SequenceState::accepts). `sequences` and `accepted` follow staging order.
    pub fn finish(
        mut self,
        sequences: &mut [&mut Sequence<S, B>],
        accepted: &[usize],
    ) -> Result<Vec<Commit>> {
        let outcome = self.wait();
        if let Err(validation) = self.validate(sequences, accepted) {
            return Err(match outcome {
                Ok(()) => validation,
                Err(error) => validation.followed_by(error),
            });
        }
        outcome?;
        for (index, (s, &n)) in self.staged.iter().zip(accepted).enumerate() {
            if !S::accepts(&s.step, n) {
                return Err(Error::contract(StepError::Decision { index, accepted: n }));
            }
        }
        let mut steps = self.staged.iter().zip(accepted);
        if let Some(index) = steps.position(|(s, &n)| !S::settled(&s.step, n)) {
            return Err(Error::Pinned(Resource::Staged(index)));
        }
        for (index, s) in self.staged.iter().enumerate() {
            let actual = S::buffers(&s.step);
            if actual != s.ids {
                return Err(Error::contract(StepError::Buffers {
                    index,
                    expected: s.ids.clone(),
                    actual,
                }));
            }
        }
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

    /// Validate membership and counts without publishing any staged state.
    fn validate(&self, sequences: &[&mut Sequence<S, B>], accepted: &[usize]) -> Result<()> {
        check_members(&self.staged, sequences.iter().map(|s| &**s))?;
        if accepted.len() != self.staged.len() {
            return Err(Error::contract(StepError::Counts {
                actual: accepted.len(),
                expected: self.staged.len(),
            }));
        }
        if let Some((index, (s, &n))) = self
            .staged
            .iter()
            .zip(accepted)
            .enumerate()
            .find(|(_, (s, n))| **n > s.tokens)
        {
            return Err(Error::mismatch(StepError::Accepted {
                index,
                accepted: n,
                tokens: s.tokens,
            }));
        }
        if !self.writes {
            for (index, (s, &n)) in sequences.iter().zip(accepted).enumerate() {
                if n > 0 && s.state.states() > 0 {
                    return Err(Error::contract(StepError::Unwritten { index, accepted: n }));
                }
            }
        }
        Ok(())
    }
}
