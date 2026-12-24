//! Steps that fail while a provider has shares under way, at each stage of a layer, or as it breaks what the pass asks of it: the failure
//! names the target, and the next step's bytes are as if it hadn't been.

use std::{
    assert_matches,
    collections::BTreeMap,
    mem,
    sync::{
        Arc, Mutex, PoisonError,
        atomic::{AtomicU16, Ordering},
    },
    time::Instant,
};

use rheon_core::{Activations, Backend, DType, Error, PickId, Result, Routing, TensorDesc};
use rheon_layers::moe::{PickRows, Sum};
use rheon_sample::{Chooser, Limit, TokenEngine};
use rheon_sched_single::testing::prompt;
use rheon_testing::cause;

use super::{How, Links, Over, Routed, answered, engine_over, placed, plain, serving};
use crate::{
    Acknowledged, Exchange, Linked, Placed, Placement, Provides, Share, SplitError, Underway,
};

/// Where a step is made to fail.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum At {
    /// As a layer's second share is sent, the first under way.
    Sending,
    /// As a share's work on the model's device is recorded.
    Here,
    /// As a share's rows are received.
    Receiving,
    /// As rows that landed are combined.
    Combining,
    /// As a layer's second share lands beside the first, which a provider mustn't do.
    LandingTwice,
    /// As a share's rows are received, fewer than its picks.
    Short,
}

/// A step made to fail.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("a step made to fail: {0:?}")]
pub struct Failed(pub At);

/// Where the next step fails, once.
#[derive(Clone, Default)]
struct Next(Arc<Mutex<Option<At>>>, Arc<AtomicU16>);

impl Next {
    fn set(&self, at: At) {
        *self.0.lock().unwrap() = Some(at);
    }

    /// The target whose share it failed at.
    fn target(&self) -> u16 {
        self.1.load(Ordering::Relaxed)
    }

    /// Fails if this, of `target`'s share, is where the step is to.
    fn reaches(&self, at: At, target: u16) -> Result<()> {
        let mut next = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if *next != Some(at) {
            return Ok(());
        }
        *next = None;
        self.1.store(target, Ordering::Relaxed);
        Err(Error::backend(Failed(at)))
    }
}

/// A provider that does as `P` does, but for the step made to fail.
struct Failing<P> {
    inner: P,
    next: Next,
    /// The step and layer of the last share that was sent.
    last: Mutex<(u64, u16)>,
}

impl<P> Failing<P> {
    /// Fails if `share` is its layer's second, and is to.
    fn sending<B: Backend>(&self, share: &Share<'_, B>) -> Result<()> {
        let this = (share.step, share.layer);
        let mut last = self.last.lock().unwrap_or_else(PoisonError::into_inner);
        if mem::replace(&mut *last, this) == this {
            self.next.reaches(At::Sending, share.target)?;
        }
        Ok(())
    }
}

struct FailingShare<U> {
    inner: U,
    target: u16,
    next: Next,
}

struct FailingRows<R> {
    inner: R,
    target: u16,
    next: Next,
}

impl<B: Backend, P: Provides<B>> Provides<B> for Failing<P> {
    type Underway<'a> = FailingShare<P::Underway<'a>>;
    type Landed = FailingRows<P::Landed>;

    fn placed(&self, placement: &Placement) -> Result<BTreeMap<u16, Acknowledged>> {
        self.inner.placed(placement)
    }

    fn land(&self, share: &Share<'_, B>, first: bool) -> Result<Option<Self::Landed>> {
        // One that doesn't land is sent next, and counted then.
        let lands = first || self.next.reaches(At::LandingTwice, share.target).is_err();
        let landed = self.inner.land(share, lands)?;
        if landed.is_some() {
            self.sending(share)?;
        }
        Ok(landed.map(|inner| FailingRows {
            inner,
            target: share.target,
            next: self.next.clone(),
        }))
    }

    fn send(&self, share: &Share<'_, B>, rows: &mut B::Buffer) -> Result<Self::Underway<'_>> {
        self.sending(share)?;
        Ok(FailingShare {
            inner: self.inner.send(share, rows)?,
            target: share.target,
            next: self.next.clone(),
        })
    }

    fn stop(&self, until: Option<Instant>) -> Result<()> {
        self.inner.stop(until)
    }

    fn abort(&self, why: &str) {
        self.inner.abort(why);
    }

    fn finish(self, until: Option<Instant>) -> Result<()> {
        self.inner.finish(until)
    }
}

impl<B: Backend, U: Underway<B>> Underway<B> for FailingShare<U> {
    fn run_here(
        &mut self,
        share: &Share<'_, B>,
        batch: &mut B::Batch,
        rows: &mut B::Buffer,
    ) -> Result<()> {
        self.next.reaches(At::Here, self.target)?;
        self.inner.run_here(share, batch, rows)
    }

    fn receive(self, backend: &B, batch: &mut B::Batch, rows: &mut B::Buffer) -> Result<()> {
        self.next.reaches(At::Receiving, self.target)?;
        self.inner.receive(backend, batch, rows)?;
        if self.next.reaches(At::Short, self.target).is_err() {
            *rows = backend.alloc_unset(&TensorDesc::new(DType::U8, [1]))?;
        }
        Ok(())
    }
}

impl<B: Backend, R: Placed<B>> Placed<B> for FailingRows<R> {
    fn combine(
        &self,
        backend: &B,
        batch: &mut B::Batch,
        activations: &Activations,
        route: &Routing,
        parts: &[PickRows<'_, B>],
        picks: &[PickId],
        sum: Sum<'_, B>,
        out: &mut B::Buffer,
    ) -> Result<()> {
        self.next.reaches(At::Combining, self.target)?;
        (self.inner).combine(backend, batch, activations, route, parts, picks, sum, out)
    }
}

/// What `engine` picks of the subject's prompt and after it, with the log probabilities of each and of the likeliest, as bytes.
fn said<S: Routed>(subject: &S, engine: &mut impl TokenEngine) -> Vec<u8> {
    let chooser = Chooser {
        logprobs: Some(8),
        ..Chooser::greedy()
    };
    engine
        .read(&prompt(subject), &chooser, &Limit::None)
        .unwrap();
    let mut bytes = Vec::new();
    for _ in 0..4 {
        let pick = engine.decode(&chooser, &Limit::None).unwrap();
        let told = pick.logprobs.unwrap();
        bytes.extend(pick.token.to_le_bytes());
        bytes.extend(told.chosen.to_le_bytes());
        for likely in told.top {
            bytes.extend(likely.token.to_le_bytes());
            bytes.extend(likely.logprob.to_le_bytes());
        }
    }
    bytes
}

/// A read that fails at each of `stages` says why, naming the target, and keeps nothing; the same read after it gives the single rank's
/// tokens and log probabilities, its replies coming back as `M` says. Every rank ends once it is told to.
pub fn fails_at<S, K, M>(over: &Over<S, K>, stages: &[At])
where
    S: Routed,
    K: Links<S::Backend>,
    M: Exchange<S::Backend, Arc<K::Link>>,
{
    let Over(subject, _) = over;
    let want = said(subject, &mut plain(subject));
    let placement = placed(subject, |key| key.expert % 3);
    for &at in stages {
        let how = (3, &placement, How::default());
        let (links, servers) = serving::<S, K, ()>(over, how, |_, _| None);
        let kept = links.iter().map(|(&rank, link)| (rank, Arc::clone(link)));
        let next = Next::default();
        let provider = Failing {
            inner: Linked::<_, _, M>::exchanging(kept.collect()),
            next: next.clone(),
            last: Mutex::default(),
        };
        let mut engine = engine_over::<S, _>(subject.shared(), &placement, provider);

        next.set(at);
        let (greedy, tokens) = (Chooser::greedy(), prompt(subject));
        let read = TokenEngine::read(&mut engine, &tokens, &greedy, &Limit::None);
        let failed = read.expect_err("a step made to fail");
        let target = format!("rank {}: ", next.target());
        assert!(failed.to_string().contains(&target), "{at:?}: {failed}");
        match at {
            At::LandingTwice => assert_matches!(cause(&failed), SplitError::Landed { .. }),
            At::Short => assert_matches!(cause(&failed), SplitError::Rows { got: 1, .. }),
            _ => assert_eq!(cause::<Failed>(&failed), &Failed(at)),
        }

        assert_eq!(engine.tokens(), [] as [u32; 0], "{at:?}");
        assert_eq!(said(subject, &mut engine), want, "{at:?}");

        drop(engine);
        answered(&links, servers);
    }
}
