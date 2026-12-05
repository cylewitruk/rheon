//! A link between two ranks: one sends requests and waits for their replies, the other serves them.
//!
//! The first form copies bytes on both sides. A link with registered memory, whose requests and replies need no copies, adds to it.

#![forbid(unsafe_code)]

use std::{sync::Arc, time::Instant};

use rheon_core::Result;

/// The end of a link that sends requests.
pub trait Requests: Send + Sync {
    /// A request that was sent, whose reply is still to come.
    type Ticket: Send + 'static;

    /// Sends `request`, tagged `tag`, whose reply has `reply` bytes, by `until` if given. Every ticket is waited for once.
    fn submit(
        &self,
        tag: u64,
        request: &[u8],
        reply: usize,
        until: Option<Instant>,
    ) -> Result<Self::Ticket>;

    /// Copies the reply to `ticket` into `into`, by `until` if given, and returns its length. A reply longer than `into` fails, as
    /// does a request that the peer couldn't answer, and one on a link that failed or stopped.
    fn wait(&self, ticket: Self::Ticket, into: &mut [u8], until: Option<Instant>) -> Result<usize>;

    /// Tells the peer that no more requests come.
    fn stop(&self) -> Result<()>;
}

/// A request that was received.
pub trait Request: Send {
    /// Its tag.
    fn tag(&self) -> u64;

    /// Its bytes.
    fn bytes(&self) -> &[u8];
}

/// The end of a link that serves requests.
pub trait Serves: Send {
    /// A request, until it is answered.
    type Request: Request;

    /// The next request, by `until` if given; `None` once the peer has stopped.
    fn next(&self, until: Option<Instant>) -> Result<Option<Self::Request>>;

    /// Answers `request` with `reply`. A request that is dropped unanswered fails at the peer.
    fn reply(&self, request: Self::Request, reply: &[u8]) -> Result<()>;

    /// Answers `request` with a failure: the peer's wait for it fails with `why`.
    fn fail(&self, request: Self::Request, why: &str) -> Result<()>;
}

impl<R: Requests + ?Sized> Requests for Arc<R> {
    type Ticket = R::Ticket;

    fn submit(
        &self,
        tag: u64,
        request: &[u8],
        reply: usize,
        until: Option<Instant>,
    ) -> Result<Self::Ticket> {
        (**self).submit(tag, request, reply, until)
    }

    fn wait(&self, ticket: Self::Ticket, into: &mut [u8], until: Option<Instant>) -> Result<usize> {
        (**self).wait(ticket, into, until)
    }

    fn stop(&self) -> Result<()> {
        (**self).stop()
    }
}
