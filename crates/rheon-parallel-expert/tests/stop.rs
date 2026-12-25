//! Stopping the pass tells every rank, even after one link fails.

use std::{
    assert_matches,
    collections::BTreeMap,
    sync::Arc,
    time::{Duration, Instant},
};

use rheon_backend_cpu::Backend;
use rheon_core::{Dense, Error, Result, Set};
use rheon_layers::moe::{Own, Swiglu};
use rheon_parallel_expert::{ExpertParallel, Linked, Placement, Provides, StillUsed, give_up};
use rheon_testing::cause;
use rheon_transport::{
    Requests, Serves as _, TransportError,
    inproc::{self, Requester},
};

/// Failure produced by this test fixture.
#[derive(Debug, thiserror::Error)]
enum FixtureError {
    /// The test link failed.
    #[error("broken")]
    Broken,
}

/// A link whose every call fails, or one that works.
enum Link {
    Broken,
    Working(Requester),
}

impl Requests for Link {
    type Ticket = <Requester as Requests>::Ticket;

    fn submit(
        &self,
        tag: u64,
        request: &[u8],
        reply: usize,
        until: Option<Instant>,
    ) -> Result<Self::Ticket> {
        match self {
            Self::Broken => Err(Error::backend(FixtureError::Broken)),
            Self::Working(link) => link.submit(tag, request, reply, until),
        }
    }

    fn wait(&self, ticket: Self::Ticket, into: &mut [u8], until: Option<Instant>) -> Result<usize> {
        match self {
            Self::Broken => Err(Error::backend(FixtureError::Broken)),
            Self::Working(link) => link.wait(ticket, into, until),
        }
    }

    fn stop(&self, until: Option<Instant>) -> Result<()> {
        match self {
            Self::Broken => Err(Error::backend(FixtureError::Broken)),
            Self::Working(link) => link.stop(until),
        }
    }

    fn abort(&self, why: &str) {
        if let Self::Working(link) = self {
            link.abort(why);
        }
    }

    fn lost(&self) -> Option<Error> {
        match self {
            Self::Broken => Some(Error::backend(FixtureError::Broken)),
            Self::Working(link) => link.lost(),
        }
    }
}

#[test]
fn stopping_tells_every_rank_after_one_fails() {
    let (requester, server) = inproc::link();
    let links = BTreeMap::from([(1, Link::Broken), (2, Link::Working(requester))]);
    let backend = Arc::new(Backend::new());
    let pass: ExpertParallel<Backend, Set<Swiglu, Dense, Own>, Linked<Backend, Link>, ()> =
        ExpertParallel::new(
            backend,
            Placement::default(),
            Arc::new(Linked::new(links)),
            (),
        );
    assert_matches!(pass.provider().stop(None), Err(Error::Operation(_)));
    let soon = Instant::now() + Duration::from_secs(5);
    assert_matches!(server.next(Some(soon)), Ok(None));
}

/// A link that something still uses when its provider is to end is given up at the deadline, not waited for beyond it, and the others are
/// closed.
#[test]
fn a_link_still_used_is_given_up_at_the_deadline() {
    let (first, held) = inproc::link();
    let (second, other) = inproc::link();
    let links = BTreeMap::from([(1, Link::Working(first)), (2, Link::Working(second))]);
    let provider: Linked<Backend, Link> = Linked::new(links);
    let mut used = provider.links();
    used.remove(&2);

    let begun = Instant::now();
    let ended = Provides::<Backend>::finish(provider, Some(begun + Duration::from_millis(50)));
    assert!(begun.elapsed() < Duration::from_secs(5));
    let failed = ended.unwrap_err();
    assert_matches!(failed, Error::Transport(TransportError::DeadlineLost(_)));
    assert_eq!(cause::<StillUsed>(&failed), &StillUsed);

    // The other rank's link is gone; the one still used isn't.
    let soon = || Some(Instant::now() + Duration::from_millis(50));
    assert!(other.next(soon()).is_ok_and(|next| next.is_none()));
    assert_matches!(held.next(soon()), Err(_));
    drop(used);
}

/// Giving a provider up ends in the time it is given, though something still uses it.
#[test]
fn a_provider_still_used_is_given_up_in_time() {
    let (requester, server) = inproc::link();
    let links = BTreeMap::from([(1, Link::Working(requester))]);
    let provider: Arc<Linked<Backend, Link>> = Arc::new(Linked::new(links));
    let used = Arc::clone(&provider);

    let begun = Instant::now();
    give_up::<Backend, _>(provider, "on purpose", Duration::from_millis(50));
    assert!(begun.elapsed() < Duration::from_secs(5));

    // The other end was told all the same.
    let next = server.next(Some(Instant::now() + Duration::from_secs(5)));
    let why = next.map(drop).unwrap_err();
    assert!(
        why.is_lost() && why.to_string().contains("on purpose"),
        "{why}"
    );
    drop(used);
}
