//! Sequence submission boundary: a step's state is bound to the batch that encodes it, publishes only when
//! that batch succeeds, never blocks on cancellation, and runs one at a time per sequence.

use std::{
    assert_matches,
    cell::{Cell, RefCell},
    error::Error as _,
    io,
    num::NonZeroUsize,
    panic::{self, AssertUnwindSafe},
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering as AtomicOrdering},
    },
    thread,
    time::Duration,
};

use rheon_backend_cpu::{Backend, Batch, Buffer, Completion, Queue};
use rheon_core::{
    Backend as _, Batch as _, Commit, Completion as _, Cut, Error, FreezeStep, Queue as _, QueueId,
    RestoreError, Result, SequenceState, Signal as _, Step,
    ir::{
        Bindings, Block, Bound, Early, Lane, Stage, StateUse, StepPlan, StepShape, ValueId,
        ValueKind,
    },
    lower::{Captures, Lower, LowerCx, LowerError},
    sequence::{self, StepError},
};
use rheon_testing::cause;

use rheon_layers::base::{
    ProductError,
    load::{self, LoadError},
};

type Sequence = rheon_core::Sequence<Kv, Backend>;

/// Failure produced by this test fixture.
#[derive(Debug, thiserror::Error)]
enum FixtureError {
    /// Batch verification failed.
    #[error("verify failed")]
    Verify,
    /// The fixture refused to lower the operation.
    #[error("lowering failed")]
    Lower,
    /// The fixture refused to freeze a step.
    #[error("freezing failed")]
    Freeze,
    /// The first operation failed.
    #[error("first")]
    First,
    /// The first dependency failed.
    #[error("early")]
    Early,
    /// Reading a route failed.
    #[error("route read failed")]
    Route,
}

/// A KV cache whose steps hold their pages; `live_pages` counts pages not yet freed.
#[derive(Debug, Default)]
struct Kv {
    position: usize,
    live_pages: Arc<()>,
    recurrent: bool,
    /// Its steps can't be frozen.
    unfrozen: bool,
}

#[derive(Debug)]
struct Page(#[expect(dead_code, reason = "held for its drop")] Arc<()>);

impl SequenceState for Kv {
    type Checkpoint = usize;
    type Pending = (usize, Vec<Page>);
    type Model = ();
    type Held<'a> = &'a [Page];

    fn position(&self) -> usize {
        self.position
    }

    fn model(&self) -> &() {
        &()
    }

    fn checkpoint(&self) -> usize {
        self.position
    }

    fn restore(&mut self, checkpoint: usize) -> Result<(), usize> {
        self.position = checkpoint;
        Ok(())
    }

    fn stage(&mut self, tokens: usize) -> Result<Self::Pending> {
        let pages = (0..tokens)
            .map(|_| Page(Arc::clone(&self.live_pages)))
            .collect();
        Ok((tokens, pages))
    }

    fn held<'a>(&'a self, step: &'a mut Self::Pending, _: StateUse) -> Result<&'a [Page]> {
        Ok(&step.1)
    }

    fn publish(&mut self, (tokens, _pages): Self::Pending, accepted: usize) -> Commit {
        if self.recurrent && accepted < tokens {
            return Commit::Replay;
        }
        self.position += accepted;
        Commit::Truncated
    }
}

impl FreezeStep<Backend> for Kv {
    fn freeze(&self, step: &Self::Pending, _: &mut Batch) -> Result<Self::Pending> {
        if self.unfrozen {
            return Err(Error::backend(FixtureError::Freeze));
        }
        let pages = (step.1.iter())
            .map(|_| Page(Arc::clone(&self.live_pages)))
            .collect();
        Ok((step.0, pages))
    }
}

fn pages(seq: &Sequence) -> usize {
    Arc::strong_count(&seq.state().live_pages) - 1
}

fn queue() -> Queue {
    Backend::new().new_queue().unwrap()
}

/// A step over `seq` whose batch waits on the returned signal.
fn gated(
    queue: &Queue,
    seq: &mut Sequence,
    tokens: usize,
) -> (rheon_backend_cpu::Signal, Step<Kv, Backend>) {
    let (signal, gate) = Backend::new().host_completion().unwrap();
    let mut step = Step::new(queue);
    step.batch_mut().unwrap().wait(&gate);
    step.stage(seq, tokens).unwrap();
    (signal, step)
}

#[test]
fn success_publishes_the_accepted_prefix() {
    let queue = queue();
    let mut seq = Sequence::new(Kv::default());
    let mut step = Step::new(&queue);
    step.stage(&mut seq, 4).unwrap();
    let submitted = step.submit(&queue).unwrap();
    assert_eq!(seq.position(), 0);
    assert_eq!(
        submitted.finish(&mut [&mut seq], &[3]).unwrap(),
        [Commit::Truncated]
    );
    assert_eq!((seq.position(), seq.is_busy(), pages(&seq)), (3, false, 0));
}

#[test]
fn one_batch_publishes_every_sequence_it_advances() {
    let queue = queue();
    let (mut a, mut b) = (Sequence::new(Kv::default()), Sequence::new(Kv::default()));
    let mut step = Step::new(&queue);
    step.stage(&mut a, 2).unwrap();
    step.stage(&mut b, 3).unwrap();
    step.submit(&queue)
        .unwrap()
        .finish(&mut [&mut a, &mut b], &[2, 1])
        .unwrap();
    assert_eq!((a.position(), b.position()), (2, 1));
    assert!(!a.is_busy() && !b.is_busy());
}

#[test]
fn failed_batch_publishes_no_sequence() {
    let queue = queue();
    let (mut a, mut b) = (Sequence::new(Kv::default()), Sequence::new(Kv::default()));
    let (signal, mut step) = gated(&queue, &mut a, 2);
    step.stage(&mut b, 2).unwrap();
    let submitted = step.submit(&queue).unwrap();
    signal.complete(Err(Error::backend(FixtureError::Verify)));
    assert_matches!(
        submitted.finish(&mut [&mut a, &mut b], &[2, 2]),
        Err(Error::Upstream(_))
    );
    for seq in [&a, &b] {
        assert_eq!((seq.position(), seq.is_busy(), pages(seq)), (0, false, 0));
    }
}

#[test]
fn cancelling_does_not_block_and_keeps_pages_until_the_batch_resolves() {
    let queue = queue();
    let mut seq = Sequence::new(Kv::default());
    let (signal, mut step) = gated(&queue, &mut seq, 2);
    let mut out = Buffer::from_f32s(&[0.0]);
    step.batch_mut()
        .unwrap()
        .write_f32s(&mut out, vec![1.0])
        .unwrap();
    let submitted = step.submit(&queue).unwrap();
    let done = submitted.done().clone();

    // This thread holds the signal the batch waits on; dropping must return without waiting for it.
    drop(submitted);
    assert!(seq.is_busy());
    assert_eq!(pages(&seq), 2);
    assert_matches!(seq.restore(0), Err(RestoreError::Busy(0)));
    assert_matches!(Step::new(&queue).stage(&mut seq, 1), Err(Error::Pinned(_)));

    signal.complete(Ok(()));
    done.wait_host().unwrap();
    assert_eq!(out.to_f32s(), [1.0]);
    assert_eq!((seq.position(), seq.is_busy(), pages(&seq)), (0, false, 0));
}

#[test]
fn unsubmitted_step_is_discarded_when_dropped() {
    let queue = queue();
    let mut seq = Sequence::new(Kv::default());
    let mut step = Step::new(&queue);
    step.stage(&mut seq, 2).unwrap();
    assert_eq!(pages(&seq), 2);
    drop(step);
    assert_eq!((seq.position(), seq.is_busy(), pages(&seq)), (0, false, 0));
}

#[test]
fn one_step_at_a_time() {
    let queue = queue();
    let mut seq = Sequence::new(Kv::default());
    let mut step = Step::new(&queue);
    step.stage(&mut seq, 1).unwrap();
    assert_matches!(step.stage(&mut seq, 1), Err(Error::Pinned(_)));
    let submitted = step.submit(&queue).unwrap();
    assert_matches!(Step::new(&queue).stage(&mut seq, 1), Err(Error::Pinned(_)));
    submitted.finish(&mut [&mut seq], &[1]).unwrap();
    Step::new(&queue).stage(&mut seq, 1).unwrap();
}

#[test]
fn refused_restore_returns_the_checkpoint() {
    let queue = queue();
    let mut seq = Sequence::new(Kv::default());
    let checkpoint = seq.checkpoint();
    let mut step = Step::new(&queue);
    step.stage(&mut seq, 1).unwrap();
    let RestoreError::Busy(checkpoint) = seq.restore(checkpoint).unwrap_err() else {
        panic!("staged sequence should be busy")
    };
    step.submit(&queue)
        .unwrap()
        .finish(&mut [&mut seq], &[1])
        .unwrap();
    assert_eq!(seq.position(), 1);
    seq.restore(checkpoint).unwrap();
    assert_eq!(seq.position(), 0);
}

#[test]
fn recurrent_partial_accept_asks_for_replay() {
    let queue = queue();
    let mut seq = Sequence::new(Kv {
        recurrent: true,
        ..Kv::default()
    });
    let mut step = Step::new(&queue);
    step.stage(&mut seq, 3).unwrap();
    assert_eq!(
        step.submit(&queue)
            .unwrap()
            .finish(&mut [&mut seq], &[1])
            .unwrap(),
        [Commit::Replay]
    );
    assert_eq!(seq.position(), 0);
}

#[test]
fn mismatched_sequences_or_counts_are_rejected() {
    let queue = queue();
    let (mut a, mut b) = (Sequence::new(Kv::default()), Sequence::new(Kv::default()));

    let mut step = Step::new(&queue);
    step.stage(&mut a, 1).unwrap();
    assert_matches!(
        step.submit(&queue).unwrap().finish(&mut [&mut b], &[1]),
        Err(Error::Contract(_))
    );

    let mut step = Step::new(&queue);
    step.stage(&mut a, 1).unwrap();
    assert_matches!(
        step.submit(&queue).unwrap().finish(&mut [&mut a], &[]),
        Err(Error::Contract(cause)) if matches!(cause.source().and_then(|e| e.downcast_ref()),
            Some(StepError::Counts { actual: 0, expected: 1 }))
    );

    let mut step = Step::new(&queue);
    step.stage(&mut a, 1).unwrap();
    step.stage(&mut b, 1).unwrap();
    assert_matches!(
        step.submit(&queue).unwrap().finish(&mut [&mut a, &mut b], &[1, 2]),
        Err(Error::Mismatch(cause)) if matches!(cause.source().and_then(|e| e.downcast_ref()), Some(StepError::Accepted { index: 1, accepted: 2, tokens: 1 }))
    );
    assert_eq!(a.position(), 0);
    assert!(!a.is_busy() && !b.is_busy());
}

/// Lowers `Embed` stages: records a write into the batch, then fails if `fail` is set.
struct Recorder {
    fail: bool,
}

impl Lower<Backend, Kv> for Recorder {
    fn owns(&self, block: &Block) -> bool {
        *block == Block::Embed
    }

    fn lower(&self, _stage: &Stage, cx: &mut LowerCx<'_, Backend, Kv>) -> Result<()> {
        let mut out = Buffer::from_f32s(&[0.0]);
        cx.batch.write_f32s(&mut out, vec![1.0])?;
        if self.fail {
            return Err(Error::backend(FixtureError::Lower));
        }
        Ok(())
    }
}

/// A decode plan for `sequences` sequences with two embed stages.
fn plan(sequences: usize) -> StepPlan<Backend> {
    plan_with(sequences, 2)
}

/// A decode plan for `sequences` sequences with `stages` embed stages.
fn plan_with(sequences: usize, stages: usize) -> StepPlan<Backend> {
    let mut plan = StepPlan::new(StepShape::Decode { sequences });
    for _ in 0..stages {
        let tokens = plan.input(ValueKind::Tokens);
        let h = plan.value(ValueKind::Activation);
        plan.push(Block::Embed, Lane::Gpu, [tokens], [h]);
    }
    plan
}

/// Binds each stage's output, and notes which of some values are bound at each stage.
struct Noting {
    values: Vec<ValueId>,
    seen: RefCell<Vec<Vec<bool>>>,
}

impl Lower<Backend, Kv> for Noting {
    fn owns(&self, block: &Block) -> bool {
        *block == Block::Embed
    }

    fn lower(&self, stage: &Stage, cx: &mut LowerCx<'_, Backend, Kv>) -> Result<()> {
        let bound = self
            .values
            .iter()
            .map(|value| cx.values.buffer(*value).is_ok());
        self.seen.borrow_mut().push(bound.collect());
        let out = Bound::Buffer(Buffer::from_f32s(&[0.0]));
        cx.values.bind(stage.outputs[0], out)
    }
}

/// A value that its last reader doesn't take goes when the stage after its last reader is lowered: the host still
/// sees it at a cut between the two.
#[test]
fn values_are_dropped_after_their_last_reader() {
    let queue = queue();
    let mut plan = StepPlan::new(StepShape::Decode { sequences: 1 });
    let [first, second, third] = [(); 3].map(|()| plan.input(ValueKind::Tokens));
    let outs = [first, second, first].map(|tokens| {
        let out = plan.value(ValueKind::Activation);
        plan.push(Block::Embed, Lane::Gpu, [tokens], [out]);
        out
    });
    for (kept, cut) in [(None, None), (Some(second), None), (None, Some(2))] {
        let mut values = Bindings::new(&plan);
        for input in [first, second, third] {
            let buffer = Buffer::from_f32s(&[0.0]);
            values.bind(input, Bound::Buffer(buffer)).unwrap();
        }
        if let Some(kept) = kept {
            values.keep(kept);
        }
        let mut seq = Sequence::new(Kv::default());
        let mut step = Step::new(&queue);
        step.stage(&mut seq, 1).unwrap();
        let lowerer = Noting {
            values: [[first, second, third], outs].concat(),
            seen: RefCell::default(),
        };
        let cuts: Vec<_> = cut.into_iter().map(Cut::Land).collect();
        let seen = |_: &mut sequence::Boundary<'_, _, _>, values: &mut Bindings<Backend>| {
            assert!(values.buffer(second).is_ok());
            Ok(())
        };
        let seqs = [&seq];
        step.encode_segmented(&queue, &plan, &lowerer, &mut values, &seqs, &cuts, seen)
            .unwrap();
        // The third input has no reader, and neither has an output: they stay.
        let held = kept.is_some();
        let want = [
            [true, true, true, false, false, false],
            [true, true, true, true, false, false],
            [true, held, true, true, true, false],
        ];
        assert_eq!(*lowerer.seen.borrow(), want);
        assert!(outs.iter().all(|out| values.buffer(*out).is_ok()));
        assert!(values.buffer(third).is_ok());
        step.submit(&queue)
            .unwrap()
            .finish(&mut [&mut seq], &[1])
            .unwrap();
    }
}

fn encode(
    step: &mut Step<Kv, Backend>,
    seqs: &[&Sequence],
    sequences: usize,
    fail: bool,
) -> Result<()> {
    let plan = plan(sequences);
    step.encode(&plan, &Recorder { fail }, &mut Bindings::new(&plan), seqs)
}

#[test]
fn swapped_out_batch_is_refused_and_nothing_publishes() {
    let queue = queue();
    let mut seq = Sequence::new(Kv::default());
    let mut step = Step::new(&queue);
    step.stage(&mut seq, 1).unwrap();
    encode(&mut step, &[&seq], 1, false).unwrap();
    let real = std::mem::replace(step.batch_mut().unwrap(), queue.batch());
    assert_matches!(step.submit(&queue), Err(Error::Contract(_)));
    drop(real);
    assert_eq!((seq.position(), seq.is_busy(), pages(&seq)), (0, false, 0));
}

#[test]
fn membership_is_frozen_once_encoded() {
    let queue = queue();
    let (mut a, mut b) = (Sequence::new(Kv::default()), Sequence::new(Kv::default()));
    let mut step = Step::new(&queue);
    step.stage(&mut a, 1).unwrap();
    encode(&mut step, &[&a], 1, false).unwrap();
    assert_matches!(step.stage(&mut b, 1), Err(Error::Contract(_)));
    assert_matches!(encode(&mut step, &[&a], 1, false), Err(Error::Contract(_)));
    assert!(!b.is_busy());
    step.submit(&queue)
        .unwrap()
        .finish(&mut [&mut a], &[1])
        .unwrap();
}

/// A check of more guesses than there can be rows matches no staged step.
#[test]
fn checks_of_too_many_guesses_fit_no_step() {
    let queue = queue();
    let mut seq = Sequence::new(Kv::default());
    let mut plan = StepPlan::new(StepShape::Verify { draft: usize::MAX });
    let tokens = plan.input(ValueKind::Tokens);
    let h = plan.value(ValueKind::Activation);
    plan.push(Block::Embed, Lane::Gpu, [tokens], [h]);
    let mut step = Step::new(&queue);
    step.stage_checked(&mut seq, 0).unwrap();
    let recorder = Recorder { fail: false };
    let encoded = step.encode(&plan, &recorder, &mut Bindings::new(&plan), &[&seq]);
    assert_matches!(encoded, Err(Error::Mismatch(_)));
}

#[test]
fn staged_tokens_must_fit_the_plan_shape() {
    let queue = queue();
    let (mut a, mut b) = (Sequence::new(Kv::default()), Sequence::new(Kv::default()));
    let mut step = Step::new(&queue);
    step.stage(&mut a, 2).unwrap();
    assert_matches!(encode(&mut step, &[&a], 1, false), Err(Error::Mismatch(_)));

    let mut step = Step::new(&queue);
    step.stage(&mut b, 1).unwrap();
    assert_matches!(encode(&mut step, &[&b], 2, false), Err(Error::Mismatch(_)));
}

#[test]
fn failed_encode_poisons_the_step() {
    let queue = queue();
    let mut seq = Sequence::new(Kv::default());
    let mut step = Step::new(&queue);
    step.stage(&mut seq, 1).unwrap();
    assert_matches!(
        encode(&mut step, &[&seq], 1, true),
        Err(Error::Operation(_))
    );
    assert_matches!(step.submit(&queue), Err(Error::Contract(_)));
    assert_eq!((seq.position(), seq.is_busy(), pages(&seq)), (0, false, 0));
}

#[test]
fn missing_lowerer_is_found_before_anything_is_encoded() {
    let queue = queue();
    let mut seq = Sequence::new(Kv::default());
    let mut step = Step::new(&queue);
    step.stage(&mut seq, 1).unwrap();
    let plan = plan(1);
    assert_matches!(
        step.encode(&plan, &(), &mut Bindings::new(&plan), &[&seq]),
        Err(Error::Capability(cause)) if matches!(cause.source().and_then(|e| e.downcast_ref()), Some(LowerError::Unowned {block:"embed"}))
    );
    // Nothing was encoded, so the step isn't poisoned.
    encode(&mut step, &[&seq], 1, false).unwrap();
    step.submit(&queue)
        .unwrap()
        .finish(&mut [&mut seq], &[1])
        .unwrap();
}

/// Lowers `Embed` stages like [`Recorder`], making the `n`th stage it lowers wait on `gates[n]` first.
struct Gates {
    gates: Vec<Completion>,
    next: Cell<usize>,
}

impl Gates {
    fn new(gates: impl IntoIterator<Item = Completion>) -> Self {
        Self {
            gates: gates.into_iter().collect(),
            next: Cell::new(0),
        }
    }
}

impl Lower<Backend, Kv> for Gates {
    fn owns(&self, block: &Block) -> bool {
        *block == Block::Embed
    }

    fn lower(&self, stage: &Stage, cx: &mut LowerCx<'_, Backend, Kv>) -> Result<()> {
        let n = self.next.replace(self.next.get() + 1);
        if let Some(gate) = self.gates.get(n) {
            cx.batch.wait(gate);
        }
        Recorder { fail: false }.lower(stage, cx)
    }
}

/// A host completion, with its signal.
fn gate() -> (rheon_backend_cpu::Signal, Completion) {
    Backend::new().host_completion().unwrap()
}

/// Encodes `plan` for `seq` (one token) in segments at `boundaries`, the stages gated as `lowerer` says,
/// returning the step and each committed segment's completion.
fn segmented<Q: rheon_core::Queue<Backend>>(
    queue: &Q,
    seq: &mut Sequence,
    plan: &StepPlan<Backend>,
    lowerer: &Gates,
    boundaries: &[usize],
) -> (Step<Kv, Backend>, Vec<Completion>) {
    let cuts: Vec<_> = boundaries.iter().map(|&stage| Cut::Land(stage)).collect();
    let mut step = Step::new(queue);
    step.stage(seq, 1).unwrap();
    step.encode_segmented(
        queue,
        plan,
        lowerer,
        &mut Bindings::new(plan),
        &[&*seq],
        &cuts,
        |_, _| Ok(()),
    )
    .unwrap();
    let segments = step.completions().cloned().collect();
    (step, segments)
}

/// Encodes `plan` for `seq` with a cut that nothing waits at before its second stage.
fn submitted(
    queue: &rheon_backend_cpu::Queue,
    seq: &mut Sequence,
    plan: &StepPlan<Backend>,
    lowerer: &Gates,
) -> Step<Kv, Backend> {
    let mut step = Step::new(queue);
    step.stage(seq, 1).unwrap();
    step.encode_segmented(
        queue,
        plan,
        lowerer,
        &mut Bindings::new(plan),
        &[&*seq],
        &[Cut::Submit(1)],
        |_, _| panic!("nobody lands here"),
    )
    .unwrap();
    step
}

/// The whole step is recorded while its first segment still waits. It publishes once all have ended.
#[test]
fn a_step_that_goes_on_is_recorded_before_its_first_segment_ends() {
    let queue = queue();
    let mut seq = Sequence::new(Kv::default());
    let plan = plan(1);
    let (signal, gate) = gate();
    let step = submitted(&queue, &mut seq, &plan, &Gates::new([gate]));
    let running = step.submit(&queue).unwrap();
    signal.complete(Ok(()));
    running.finish(&mut [&mut seq], &[1]).unwrap();
    assert_eq!((seq.position(), pages(&seq)), (1, 0));
}

/// The first segment fails. The second one runs, and succeeds, all the same. Nothing is published, and the next step works.
#[test]
fn a_step_that_goes_on_fails_if_any_segment_does() {
    let queue = queue();
    let mut seq = Sequence::new(Kv::default());
    let plan = plan(1);
    let (signal, gate) = gate();
    let step = submitted(&queue, &mut seq, &plan, &Gates::new([gate]));
    signal.complete(Err(Error::backend(FixtureError::First)));
    let running = step.submit(&queue).unwrap();
    assert_matches!(
        running.finish(&mut [&mut seq], &[1]),
        Err(Error::Upstream(_))
    );
    assert_eq!((seq.position(), seq.is_busy(), pages(&seq)), (0, false, 0));
    let mut step = Step::new(&queue);
    step.stage(&mut seq, 1).unwrap();
    encode(&mut step, &[&seq], 1, false).unwrap();
    let running = step.submit(&queue).unwrap();
    running.finish(&mut [&mut seq], &[1]).unwrap();
    assert_eq!(seq.position(), 1);
}

/// The first error can return while the final segment still owns the pages.
#[test]
fn retired_work_reports_permanent_loss_without_a_retry() {
    for lost in [false, true] {
        let queue = queue();
        let mut seq = Sequence::new(Kv::default());
        let health = seq.faults().health().clone();
        let (first, a) = gate();
        let (last, b) = gate();
        let step = submitted(&queue, &mut seq, &plan(1), &Gates::new([a, b]));
        let running = step.submit(&queue).unwrap();
        let done = running.done().clone();
        first.complete(Err(Error::Unassigned(0)));

        let error = running
            .completions()
            .next()
            .unwrap()
            .wait_host()
            .unwrap_err();
        assert_matches!(error.primary(), Error::Unassigned(0));
        drop(running);
        assert_matches!(seq.restore(0), Err(RestoreError::Busy(0)));
        assert!(seq.is_busy());
        assert!(pages(&seq) > 0);
        health.check().unwrap();

        last.complete(if lost {
            Err(Error::link_lost(io::Error::other("link")))
        } else {
            Ok(())
        });
        let result = done.wait_host();
        assert_eq!(result.is_err(), lost);
        assert_eq!(health.fault().is_some(), lost);
        assert!(!seq.is_busy());
        assert_eq!((seq.position(), pages(&seq)), (0, 0));
    }
}

/// Both ways to drain a submission retain the fault even if validation also fails.
#[test]
fn finishing_and_discarding_keep_the_later_fault() {
    for accepted in [None, Some(1), Some(2)] {
        let queue = queue();
        let mut seq = Sequence::new(Kv::default());
        let (first, a) = gate();
        let (last, b) = gate();
        let step = submitted(&queue, &mut seq, &plan(1), &Gates::new([a, b]));
        let running = step.submit(&queue).unwrap();
        first.complete(Err(Error::Unassigned(0)));
        last.complete(Err(Error::WorkerLost));

        let error = match accepted {
            None => running.discard().unwrap_err(),
            Some(n) => running.finish(&mut [&mut seq], &[n]).unwrap_err(),
        };
        if accepted == Some(2) {
            assert_matches!(error.primary(), Error::Mismatch(_));
        } else {
            assert_matches!(error.primary(), Error::Unassigned(0));
        }
        assert_matches!(error.fault(), Some(Error::WorkerLost));
        assert_matches!(seq.faults().health().check(), Err(Error::Faulted(_)));
        assert_eq!((seq.position(), pages(&seq)), (0, 0));
    }
}

/// Work that starts early runs behind its segment, while the host waits for that one alone. The step holds it, and waits for it.
#[test]
fn early_work_is_part_of_its_step() {
    for fails in [false, true] {
        let queue = queue();
        let mut seq = Sequence::new(Kv::default());
        let plan = plan(1);
        let (signal, gate) = gate();
        let mut step = Step::new(&queue);
        step.stage(&mut seq, 1).unwrap();
        step.encode_segmented(
            &queue,
            &plan,
            &Recorder { fail: false },
            &mut Bindings::new(&plan),
            &[&seq],
            &[Cut::Land(1)],
            |at, _| {
                let early = at.early(|batch| {
                    batch.wait(&gate);
                    Ok(())
                })?;
                at.wait()?;
                assert!(early.poll().is_none());
                Ok(())
            },
        )
        .unwrap();
        // What follows goes by the queue's order.
        let running = step.submit(&queue).unwrap();
        assert_eq!(running.completions().count(), 3);
        signal.complete(if fails {
            Err(Error::backend(FixtureError::Early))
        } else {
            Ok(())
        });
        let done = running.finish(&mut [&mut seq], &[1]);
        assert_eq!(done.is_err(), fails);
        assert_eq!(
            (seq.position(), seq.is_busy()),
            (usize::from(!fails), false)
        );
    }
}

/// Nothing lands after early work that failed. A step whose early work can't be recorded is of no use.
#[test]
fn early_work_that_fails_stops_the_step() {
    for recorded in [true, false] {
        let queue = queue();
        let mut seq = Sequence::new(Kv::default());
        let plan = plan_with(1, 3);
        let mut step = Step::new(&queue);
        step.stage(&mut seq, 1).unwrap();
        let mut landed = 0;
        let outcome = step.encode_segmented(
            &queue,
            &plan,
            &Recorder { fail: false },
            &mut Bindings::new(&plan),
            &[&seq],
            &[Cut::Land(1), Cut::Land(2)],
            |at, _| {
                if landed == 0 {
                    let (signal, gate) = gate();
                    signal.complete(Err(Error::backend(FixtureError::Early)));
                    at.early(|batch| {
                        batch.wait(&gate);
                        if recorded {
                            Ok(())
                        } else {
                            Err(Error::Unassigned(0))
                        }
                    })?;
                }
                at.wait()?;
                landed += 1;
                Ok(())
            },
        );
        assert!(outcome.is_err());
        assert_eq!(landed, usize::from(recorded));
        assert_matches!(step.submit(&queue), Err(Error::Contract(_)));
        while seq.is_busy() {
            thread::yield_now();
        }
        assert_eq!((seq.position(), pages(&seq)), (0, 0));
    }
}

/// Bindings keep nothing that started early, whether the step could be encoded or not.
#[test]
fn bindings_keep_nothing_that_started_early() {
    for fails in [true, false] {
        let queue = queue();
        let mut seq = Sequence::new(Kv::default());
        let plan = plan(1);
        let mut values = Bindings::new(&plan);
        let output = plan.stages()[1].outputs[0];
        let mut step = Step::new(&queue);
        step.stage(&mut seq, 1).unwrap();
        let outcome = step.encode_segmented(
            &queue,
            &plan,
            &Recorder { fail: false },
            &mut values,
            &[&seq],
            &[Cut::Land(1)],
            |at, values| {
                let early = Early {
                    outputs: Buffer::from_f32s(&[0.0]),
                    listed: Vec::new(),
                    pins: Vec::new(),
                    done: at.early(|_| Ok(()))?,
                };
                values.bind(output, Bound::Early(early))?;
                if fails {
                    Err(Error::Unassigned(0))
                } else {
                    Ok(())
                }
            },
        );
        assert_eq!(outcome.is_err(), fails);
        assert!(values.take_early(output).is_none());
    }
}

/// A boundary says that a segment has succeeded only if all before it have.
#[test]
fn a_boundary_sees_what_failed_before() {
    let queue = queue();
    let mut seq = Sequence::new(Kv::default());
    let plan = plan_with(1, 3);
    let (signal, failed) = gate();
    signal.complete(Err(Error::backend(FixtureError::First)));
    let mut step = Step::new(&queue);
    step.stage(&mut seq, 1).unwrap();
    let outcome = step.encode_segmented(
        &queue,
        &plan,
        &Gates::new([failed]),
        &mut Bindings::new(&plan),
        &[&seq],
        &[Cut::Submit(1), Cut::Land(2)],
        |at, _| {
            while at.poll().is_none() {
                thread::yield_now();
            }
            assert_matches!(at.poll(), Some(Err(_)));
            Ok(())
        },
    );
    // Also if the callback does nothing about it.
    assert_matches!(outcome, Err(Error::Upstream(_)));
}

/// It counts among the segments that may be under way: with room for one, the host waits for what came before.
#[test]
fn early_work_counts_as_under_way() {
    let queue = queue();
    let mut seq = Sequence::new(Kv::default());
    let plan = plan(1);
    let mut step = Step::new(&queue);
    step.run_ahead(NonZeroUsize::MIN);
    step.stage(&mut seq, 1).unwrap();
    step.encode_segmented(
        &queue,
        &plan,
        &Recorder { fail: false },
        &mut Bindings::new(&plan),
        &[&seq],
        &[Cut::Land(1)],
        |at, _| {
            at.early(|_| Ok(()))?;
            assert_matches!(at.poll(), Some(Ok(())));
            Ok(())
        },
    )
    .unwrap();
    let running = step.submit(&queue).unwrap();
    running.finish(&mut [&mut seq], &[1]).unwrap();
}

/// What goes on without a wait depends on the queue's order.
#[test]
fn a_step_that_goes_on_stays_in_its_queue() {
    let (first, second) = (queue(), queue());
    let mut seq = Sequence::new(Kv::default());
    let plan = plan(1);
    let (signal, gate) = gate();
    let step = submitted(&first, &mut seq, &plan, &Gates::new([gate]));
    assert_matches!(step.submit(&second), Err(Error::Contract(_)));
    signal.complete(Ok(()));
    while seq.is_busy() {
        thread::yield_now();
    }
    assert_eq!((seq.position(), pages(&seq)), (0, 0));
}

/// The host sees nothing of a segment that succeeds after one that fails.
#[test]
fn nobody_lands_after_a_segment_that_failed() {
    let queue = queue();
    let mut seq = Sequence::new(Kv::default());
    let plan = plan_with(1, 3);
    let (signal, failed) = gate();
    signal.complete(Err(Error::backend(FixtureError::First)));
    let (second, waits) = gate();
    let mut step = Step::new(&queue);
    step.stage(&mut seq, 1).unwrap();
    let outcome = step.encode_segmented(
        &queue,
        &plan,
        &Gates::new([failed, waits]),
        &mut Bindings::new(&plan),
        &[&seq],
        &[Cut::Submit(1), Cut::Land(2)],
        |at, _| {
            at.wait()?;
            panic!("nobody lands")
        },
    );
    assert_matches!(outcome, Err(Error::Upstream(_)));
    assert_matches!(step.submit(&queue), Err(Error::Contract(_)));
    // The second one is still under way.
    assert!(seq.is_busy());
    second.complete(Ok(()));
    while seq.is_busy() {
        thread::yield_now();
    }
    assert_eq!((seq.position(), pages(&seq)), (0, 0));
}

/// The host waits for the oldest segment once as many are under way as may be.
#[test]
fn a_step_goes_on_only_so_far_ahead() {
    for (most, ends) in [(1, 3), (2, 2), (3, 1), (4, 0)] {
        let queue = queue();
        let mut seq = Sequence::new(Kv::default());
        let plan = plan_with(1, 4);
        let (signals, gates): (Vec<_>, Vec<_>) = (0..4).map(|_| gate()).unzip();
        let resolved = AtomicUsize::new(0);
        thread::scope(|scope| {
            scope.spawn(|| {
                for signal in signals {
                    thread::sleep(Duration::from_millis(20));
                    resolved.fetch_add(1, AtomicOrdering::SeqCst);
                    signal.complete(Ok(()));
                }
            });
            let mut step = Step::new(&queue);
            step.run_ahead(NonZeroUsize::new(most).unwrap());
            step.stage(&mut seq, 1).unwrap();
            step.encode_segmented(
                &queue,
                &plan,
                &Gates::new(gates),
                &mut Bindings::new(&plan),
                &[&seq],
                &[1, 2, 3].map(Cut::Submit),
                |_, _| panic!("nobody lands here"),
            )
            .unwrap();
            assert!(resolved.load(AtomicOrdering::SeqCst) >= ends, "{most}");
            let running = step.submit(&queue).unwrap();
            running.finish(&mut [&mut seq], &[1]).unwrap();
        });
    }
}

/// What was committed keeps the step's pages, also if the step is dropped.
#[test]
fn a_dropped_step_that_goes_on_stays_busy_until_its_segments_end() {
    let queue = queue();
    let mut seq = Sequence::new(Kv::default());
    let plan = plan(1);
    let (signal, gate) = gate();
    drop(submitted(&queue, &mut seq, &plan, &Gates::new([gate])));
    assert!(seq.is_busy());
    signal.complete(Ok(()));
    while seq.is_busy() {
        thread::yield_now();
    }
    assert_eq!((seq.position(), pages(&seq)), (0, 0));
}

#[test]
fn segments_publish_only_after_the_last_one() {
    let queue = queue();
    let mut seq = Sequence::new(Kv::default());
    let (signal, gate) = gate();
    let plan = plan(1);
    let (step, segments) = segmented(&queue, &mut seq, &plan, &Gates::new([gate]), &[1]);
    assert_eq!(segments.len(), 1);
    assert!(segments[0].poll().is_none());

    let submitted = step.submit(&queue).unwrap();
    assert_eq!(submitted.completions().count(), 2);
    assert_eq!(seq.position(), 0);

    signal.complete(Ok(()));
    assert_eq!(
        submitted.finish(&mut [&mut seq], &[1]).unwrap(),
        [Commit::Truncated]
    );
    assert_eq!((seq.position(), seq.is_busy(), pages(&seq)), (1, false, 0));
}

#[test]
fn continuation_never_runs_after_a_failed_segment_even_on_another_queue() {
    let (first, second) = (queue(), queue());
    let mut seq = Sequence::new(Kv::default());
    let (signal, gate) = gate();
    let plan = plan(1);
    let (mut step, _) = segmented(&first, &mut seq, &plan, &Gates::new([gate]), &[1]);
    let mut sentinel = Buffer::from_f32s(&[0.0]);
    step.batch_mut()
        .unwrap()
        .write_f32s(&mut sentinel, vec![1.0])
        .unwrap();
    let submitted = step.submit(&second).unwrap();

    signal.complete(Err(Error::backend(FixtureError::Route)));
    assert_matches!(
        submitted.finish(&mut [&mut seq], &[1]),
        Err(Error::Upstream(_))
    );
    assert_eq!(sentinel.to_f32s(), [0.0]);
    assert_eq!((seq.position(), seq.is_busy(), pages(&seq)), (0, false, 0));
}

#[test]
fn step_dropped_between_segments_keeps_pages_until_every_segment_resolves() {
    let queue = queue();
    let mut seq = Sequence::new(Kv::default());
    let ((first_signal, first_gate), (second_signal, second_gate)) = (gate(), gate());
    let plan = plan_with(1, 3);
    let lowerer = Gates::new([first_gate, second_gate]);
    let (step, segments) = segmented(&queue, &mut seq, &plan, &lowerer, &[1, 2]);
    assert_eq!(segments.len(), 2);

    // Cancelled between segments: dropping must not wait for the committed ones.
    drop(step);
    assert!(seq.is_busy());
    assert_matches!(Step::new(&queue).stage(&mut seq, 1), Err(Error::Pinned(_)));

    first_signal.complete(Ok(()));
    segments[0].wait_host().unwrap();
    assert!(seq.is_busy());
    assert_eq!(pages(&seq), 1);

    second_signal.complete(Ok(()));
    segments[1].wait_host().unwrap();
    assert_eq!((seq.position(), seq.is_busy(), pages(&seq)), (0, false, 0));
}

#[test]
fn rejected_plan_can_be_retried_but_not_submitted() {
    let queue = queue();
    let mut seq = Sequence::new(Kv::default());
    let plan = plan(1);

    let mut step = Step::new(&queue);
    step.stage(&mut seq, 1).unwrap();
    assert_matches!(
        step.encode(&plan, &(), &mut Bindings::new(&plan), &[&seq]),
        Err(Error::Capability(cause)) if matches!(cause.source().and_then(|e| e.downcast_ref()), Some(LowerError::Unowned {block:"embed"}))
    );
    assert_matches!(step.submit(&queue), Err(Error::Contract(_)));
    assert_eq!((seq.position(), seq.is_busy(), pages(&seq)), (0, false, 0));

    let mut step = Step::new(&queue);
    step.stage(&mut seq, 1).unwrap();
    for cuts in [
        &[Cut::Land(0)][..],
        &[Cut::Submit(2)],
        &[Cut::Land(1), Cut::Submit(1)],
    ] {
        assert_matches!(
            step.encode_segmented(
                &queue,
                &plan,
                &Recorder { fail: false },
                &mut Bindings::new(&plan),
                &[&seq],
                cuts,
                |_, _| Ok(()),
            ),
            Err(Error::Request(_))
        );
    }
    encode(&mut step, &[&seq], 1, false).unwrap();
    step.submit(&queue)
        .unwrap()
        .finish(&mut [&mut seq], &[1])
        .unwrap();
}

/// Owns nothing; lowering anything is a bug.
struct NotMine;

impl Lower<Backend, Kv> for NotMine {
    fn owns(&self, _block: &Block) -> bool {
        false
    }

    fn lower(&self, _stage: &Stage, _cx: &mut LowerCx<'_, Backend, Kv>) -> Result<()> {
        unreachable!("only owners are asked to lower")
    }
}

#[test]
fn only_the_owner_lowers_a_stage() {
    let queue = queue();
    let mut seq = Sequence::new(Kv::default());
    let plan = plan(1);
    let mut step = Step::new(&queue);
    step.stage(&mut seq, 1).unwrap();
    step.encode(
        &plan,
        &(NotMine, Recorder { fail: false }),
        &mut Bindings::new(&plan),
        &[&seq],
    )
    .unwrap();
    step.submit(&queue)
        .unwrap()
        .finish(&mut [&mut seq], &[1])
        .unwrap();
}

/// An owner that refuses its first stage. Asking it again is a dispatch bug.
struct Refusing(Cell<Option<Error>>);

impl Lower<Backend, Kv> for Refusing {
    fn owns(&self, block: &Block) -> bool {
        *block == Block::Embed
    }

    fn lower(&self, _: &Stage, _: &mut LowerCx<'_, Backend, Kv>) -> Result<()> {
        Err(self.0.take().unwrap())
    }
}

/// Ownership is final, even when the owner lacks the requested capability.
#[test]
fn a_refusal_never_selects_a_second_owner() {
    let queue = queue();
    let plan = plan(1);
    let mut seq = Sequence::new(Kv::default());
    let mut refused = |error| {
        let first = Refusing(Cell::new(Some(error)));
        let second = Noting {
            values: Vec::new(),
            seen: RefCell::default(),
        };
        let mut step = Step::new(&queue);
        step.stage(&mut seq, 1).unwrap();

        let error = step
            .encode(
                &plan,
                &(NotMine, first, &second),
                &mut Bindings::new(&plan),
                &[&seq],
            )
            .unwrap_err();
        assert!(second.seen.borrow().is_empty());
        error
    };

    let unsupported = Error::capability(ProductError::WideOutputs);
    let error = refused(unsupported);
    assert_matches!(error, Error::Capability(_));
    assert_matches!(cause::<ProductError>(&error), ProductError::WideOutputs);

    let mismatch = load::check_matrix("tokens", [2, 4], [4, 2]).unwrap_err();
    let error = refused(mismatch);
    assert_matches!(error, Error::Mismatch(_));
    assert_matches!(
        cause::<LoadError>(&error),
        LoadError::Matrix { name, got: [2, 4], want: [4, 2] } if name == "tokens"
    );

    let fault = Error::device_lost(io::Error::other("disconnected")).at_layer(7);
    let error = Arc::new(refused(fault));
    assert_matches!(error.primary(), Error::DeviceLost(_));
    assert_matches!(
        error.shared_fault().as_deref(),
        Some(Error::Layer { layer: 7, .. })
    );
    assert_eq!(seq.position(), 0);
}

/// A queue whose commits panic after the first `allowed`.
struct PanicsOnCommit {
    inner: Queue,
    allowed: usize,
    commits: AtomicUsize,
}

impl rheon_core::Queue<Backend> for PanicsOnCommit {
    fn id(&self) -> QueueId {
        self.inner.id()
    }

    fn batch(&self) -> rheon_backend_cpu::Batch {
        self.inner.batch()
    }

    fn commit(&self, batch: rheon_backend_cpu::Batch) -> Completion {
        assert!(
            self.commits.fetch_add(1, AtomicOrdering::Relaxed) < self.allowed,
            "commit failed"
        );
        self.inner.commit(batch)
    }
}

#[test]
fn a_final_commit_that_panics_keeps_pages_behind_earlier_segments() {
    let queue = PanicsOnCommit {
        inner: queue(),
        allowed: 1,
        commits: AtomicUsize::new(0),
    };
    let mut seq = Sequence::new(Kv::default());
    let (signal, gate) = gate();
    let plan = plan(1);
    let (step, segments) = segmented(&queue, &mut seq, &plan, &Gates::new([gate]), &[1]);

    let submitted = panic::catch_unwind(AssertUnwindSafe(|| step.submit(&queue)));
    assert!(submitted.is_err());
    assert!(seq.is_busy());
    assert_eq!(pages(&seq), 1);

    signal.complete(Ok(()));
    segments[0].wait_host().unwrap();
    assert_eq!((seq.position(), seq.is_busy(), pages(&seq)), (0, false, 0));
}

#[test]
fn encoding_into_a_swapped_batch_is_refused_even_if_swapped_back() {
    let queue = queue();
    let mut seq = Sequence::new(Kv::default());
    let mut step = Step::new(&queue);
    step.stage(&mut seq, 1).unwrap();
    let original = std::mem::replace(step.batch_mut().unwrap(), queue.batch());
    assert_matches!(
        encode(&mut step, &[&seq], 1, false),
        Err(Error::Contract(_))
    );
    // Restoring the empty original doesn't make the step submittable: nothing was encoded into it.
    *step.batch_mut().unwrap() = original;
    assert_matches!(step.submit(&queue), Err(Error::Contract(_)));
    assert_eq!((seq.position(), seq.is_busy(), pages(&seq)), (0, false, 0));
}

/// A queue with a single batch slot: asking for a batch while one is open would block, so it panics.
struct OneSlot {
    inner: Queue,
    open: AtomicUsize,
}

impl rheon_core::Queue<Backend> for OneSlot {
    fn id(&self) -> QueueId {
        self.inner.id()
    }

    fn batch(&self) -> rheon_backend_cpu::Batch {
        assert_eq!(
            self.open.fetch_add(1, AtomicOrdering::Relaxed),
            0,
            "a second open batch would block"
        );
        self.inner.batch()
    }

    fn commit(&self, batch: rheon_backend_cpu::Batch) -> Completion {
        self.open.fetch_sub(1, AtomicOrdering::Relaxed);
        self.inner.commit(batch)
    }
}

#[test]
fn a_step_never_holds_two_open_batches() {
    let queue = OneSlot {
        inner: queue(),
        open: AtomicUsize::new(0),
    };
    let mut seq = Sequence::new(Kv::default());
    let plan = plan_with(1, 3);
    let mut step = Step::new(&queue);
    step.stage(&mut seq, 1).unwrap();
    step.encode_segmented(
        &queue,
        &plan,
        &Recorder { fail: false },
        &mut Bindings::new(&plan),
        &[&seq],
        &[Cut::Land(1), Cut::Submit(2)],
        // The host uses the queue itself at each boundary, as an expert upload would.
        |_, _| queue.commit(queue.batch()).wait_host(),
    )
    .unwrap();
    step.submit(&queue)
        .unwrap()
        .finish(&mut [&mut seq], &[1])
        .unwrap();
    assert_eq!(seq.position(), 1);
}

/// Records the shape it lowers for, and that there are no sequences.
struct Stateless<'a>(&'a Cell<Option<StepShape>>);

impl Lower<Backend, ()> for Stateless<'_> {
    fn owns(&self, _: &Block) -> bool {
        true
    }

    fn lower(&self, _: &Stage, cx: &mut LowerCx<'_, Backend, ()>) -> Result<()> {
        assert_eq!(cx.sequences.tokens(), 0);
        assert!(cx.sequences.held(0).is_err());
        self.0.set(Some(cx.shape()));
        Ok(())
    }
}

#[test]
fn a_plan_without_sequences_lowers_outside_a_step() {
    let plan = plan(1);
    let seen = Cell::new(None);
    let mut batch = queue().batch();
    let stages = 0..plan.stages().len();
    sequence::encode_stateless(
        &plan,
        stages,
        &Stateless(&seen),
        &mut Bindings::new(&plan),
        &mut batch,
    )
    .unwrap();
    assert_eq!(seen.get(), Some(StepShape::Decode { sequences: 1 }));
}

/// Encodes `plan`, of two stages, as a training step's forward for `seq` (one token), cut between them.
fn kept(
    queue: &Queue,
    seq: &mut Sequence,
    plan: &StepPlan<Backend>,
    lowerer: &impl Lower<Backend, Kv>,
) -> (Step<Kv, Backend>, Result<()>) {
    let mut step = Step::new(queue);
    step.stage(seq, 1).unwrap();
    let encoded = step.encode_kept(
        (queue, &[Cut::Submit(1)]),
        (plan, lowerer, &mut Bindings::new(plan)),
        (&[&*seq], &mut Captures::new(plan, &[])),
    );
    (step, encoded)
}

/// A forward cut in segments is one step: it freezes once, and publishes once every segment has ended.
#[test]
fn a_training_forward_in_segments_freezes_and_publishes_once() {
    let queue = queue();
    let mut seq = Sequence::new(Kv::default());
    let plan = plan(1);
    let (signal, gate) = gate();
    let (step, encoded) = kept(&queue, &mut seq, &plan, &Gates::new([gate]));
    encoded.unwrap();
    assert_eq!(step.completions().count(), 1);
    let running = step.submit(&queue).unwrap();
    signal.complete(Ok(()));
    let frozen = running.forwarded(&mut [&mut seq]).unwrap().into_sequences();
    // The frozen step's page is all that is left.
    assert_eq!((seq.position(), frozen.len(), pages(&seq)), (1, 1, 1));
    drop(frozen);
    assert_eq!(pages(&seq), 0);
}

/// What fails after a segment was committed, a freeze or a stage's encoding, leaves a step that can't be submitted and a sequence as
/// it was, which the next step advances.
#[test]
fn a_training_forward_refused_after_a_committed_segment_cant_be_submitted() {
    /// Refuses the second stage it lowers.
    struct Second(Cell<usize>);
    impl Lower<Backend, Kv> for Second {
        fn owns(&self, block: &Block) -> bool {
            *block == Block::Embed
        }

        fn lower(&self, stage: &Stage, cx: &mut LowerCx<'_, Backend, Kv>) -> Result<()> {
            let fail = self.0.replace(self.0.get() + 1) == 1;
            Recorder { fail }.lower(stage, cx)
        }
    }

    let queue = queue();
    let plan = plan(1);
    for unfrozen in [true, false] {
        let mut seq = Sequence::new(Kv {
            unfrozen,
            ..Kv::default()
        });
        let (step, encoded) = if unfrozen {
            kept(&queue, &mut seq, &plan, &Recorder { fail: false })
        } else {
            kept(&queue, &mut seq, &plan, &Second(Cell::new(0)))
        };
        assert_matches!(encoded, Err(Error::Operation(_)));
        let segments: Vec<Completion> = step.completions().cloned().collect();
        assert_eq!(segments.len(), 1);
        let refused = step.submit(&queue).unwrap_err();
        assert_matches!(cause::<StepError>(&refused), StepError::Poisoned);

        segments[0].wait_host().unwrap();
        assert_eq!((seq.position(), seq.is_busy(), pages(&seq)), (0, false, 0));
        let mut step = Step::new(&queue);
        step.stage(&mut seq, 1).unwrap();
        (step.submit(&queue).unwrap())
            .finish(&mut [&mut seq], &[1])
            .unwrap();
        assert_eq!(seq.position(), 1);
    }
}
