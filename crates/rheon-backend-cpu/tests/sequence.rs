//! Sequence submission boundary: a step's state is bound to the batch that encodes it, publishes only when
//! that batch succeeds, never blocks on cancellation, and runs one at a time per sequence.

use std::{assert_matches, sync::Arc};

use rheon_backend_cpu::{Backend, Buffer, Queue};
use rheon_core::{
    Backend as _, Batch as _, Commit, Completion as _, Error, Queue as _, Result, SequenceState,
    Signal as _, Step,
    ir::{Bindings, Block, Lane, Stage, StepPlan, StepShape, ValueKind},
    lower::{Lower, LowerCx},
};

type Sequence = rheon_core::Sequence<Kv, Backend>;

/// A KV cache whose steps hold their pages; `live_pages` counts pages not yet freed.
#[derive(Debug, Default)]
struct Kv {
    position: usize,
    live_pages: Arc<()>,
    recurrent: bool,
}

#[derive(Debug)]
struct Page(#[expect(dead_code, reason = "held for its drop")] Arc<()>);

impl SequenceState for Kv {
    type Checkpoint = usize;
    type Pending = (usize, Vec<Page>);

    fn position(&self) -> usize {
        self.position
    }

    fn checkpoint(&self) -> usize {
        self.position
    }

    fn restore(&mut self, checkpoint: usize) {
        self.position = checkpoint;
    }

    fn stage(&mut self, tokens: usize) -> Result<Self::Pending> {
        let pages = (0..tokens)
            .map(|_| Page(Arc::clone(&self.live_pages)))
            .collect();
        Ok((tokens, pages))
    }

    fn publish(&mut self, (tokens, _pages): Self::Pending, accepted: usize) -> Commit {
        if self.recurrent && accepted < tokens {
            return Commit::Replay;
        }
        self.position += accepted;
        Commit::Truncated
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
    step.batch_mut().wait(&gate);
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
    signal.complete(Err(Error::Backend("verify failed".into())));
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
    step.batch_mut().write_f32s(&mut out, vec![1.0]).unwrap();
    let submitted = step.submit(&queue).unwrap();
    let done = submitted.done().clone();

    // This thread holds the signal the batch waits on; dropping must return without waiting for it.
    drop(submitted);
    assert!(seq.is_busy());
    assert_eq!(pages(&seq), 2);
    assert_matches!(seq.restore(0), Err(0));
    assert_matches!(Step::new(&queue).stage(&mut seq, 1), Err(Error::Pinned));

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
    assert_matches!(step.stage(&mut seq, 1), Err(Error::Pinned));
    let submitted = step.submit(&queue).unwrap();
    assert_matches!(Step::new(&queue).stage(&mut seq, 1), Err(Error::Pinned));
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
    let checkpoint = seq.restore(checkpoint).unwrap_err();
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
        Err(Error::InvalidConfig(_))
    );

    let mut step = Step::new(&queue);
    step.stage(&mut a, 1).unwrap();
    assert_matches!(
        step.submit(&queue).unwrap().finish(&mut [&mut a], &[2]),
        Err(Error::Shape(_))
    );
    assert_eq!(a.position(), 0);
    assert!(!a.is_busy() && !b.is_busy());
}

/// Lowers `Embed` stages: records a write into the batch, then fails if `fail` is set.
struct Recorder {
    fail: bool,
}

impl Lower<Backend, Kv> for Recorder {
    fn lower(&self, stage: &Stage, cx: &mut LowerCx<'_, Backend, Kv>) -> Result<bool> {
        if stage.block != Block::Embed {
            return Ok(false);
        }
        let mut out = Buffer::from_f32s(&[0.0]);
        cx.batch.write_f32s(&mut out, vec![1.0])?;
        if self.fail {
            return Err(Error::Backend("lowering failed".into()));
        }
        Ok(true)
    }
}

/// A decode plan for `sequences` sequences with two embed stages.
fn plan(sequences: usize) -> StepPlan<Backend> {
    let mut plan = StepPlan::new(StepShape::Decode { sequences });
    for _ in 0..2 {
        let tokens = plan.input(ValueKind::Tokens);
        let h = plan.value(ValueKind::Activation);
        plan.push(Block::Embed, Lane::Gpu, [tokens], [h]);
    }
    plan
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
    let real = std::mem::replace(step.batch_mut(), queue.batch());
    assert_matches!(step.submit(&queue), Err(Error::InvalidConfig(_)));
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
    assert_matches!(step.stage(&mut b, 1), Err(Error::InvalidConfig(_)));
    assert_matches!(
        encode(&mut step, &[&a], 1, false),
        Err(Error::InvalidConfig(_))
    );
    assert!(!b.is_busy());
    step.submit(&queue)
        .unwrap()
        .finish(&mut [&mut a], &[1])
        .unwrap();
}

#[test]
fn staged_tokens_must_fit_the_plan_shape() {
    let queue = queue();
    let (mut a, mut b) = (Sequence::new(Kv::default()), Sequence::new(Kv::default()));
    let mut step = Step::new(&queue);
    step.stage(&mut a, 2).unwrap();
    assert_matches!(encode(&mut step, &[&a], 1, false), Err(Error::Shape(_)));

    let mut step = Step::new(&queue);
    step.stage(&mut b, 1).unwrap();
    assert_matches!(encode(&mut step, &[&b], 2, false), Err(Error::Shape(_)));
}

#[test]
fn failed_encode_poisons_the_step() {
    let queue = queue();
    let mut seq = Sequence::new(Kv::default());
    let mut step = Step::new(&queue);
    step.stage(&mut seq, 1).unwrap();
    assert_matches!(encode(&mut step, &[&seq], 1, true), Err(Error::Backend(_)));
    assert_matches!(step.submit(&queue), Err(Error::InvalidConfig(_)));
    assert_eq!((seq.position(), seq.is_busy(), pages(&seq)), (0, false, 0));
}
