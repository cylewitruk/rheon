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
use rheon_parallel_expert::{ExpertParallel, Placement};
use rheon_transport::{
    Requests, Serves as _,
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
}

#[test]
fn stopping_tells_every_rank_after_one_fails() {
    let (requester, server) = inproc::link();
    let links = BTreeMap::from([(1, Link::Broken), (2, Link::Working(requester))]);
    let backend = Arc::new(Backend::new());
    let pass: ExpertParallel<Backend, Set<Swiglu, Dense, Own>, Link, ()> =
        ExpertParallel::new(backend, Placement::default(), links, ());
    assert_matches!(pass.stop(None), Err(Error::Operation(_)));
    let soon = Instant::now() + Duration::from_secs(5);
    assert_matches!(server.next(Some(soon)), Ok(None));
}
