//! A link between two ranks: one sends requests and waits for their replies, the other serves them.
//!
//! The first form copies bytes on both sides. A link with registered memory adds to it: requests sent from where they were packed,
//! replies that land in pinned memory where the device reads them ([`Lands`]), and requests read where they landed
//! ([`ServesInPlace`]).
//!
//! Ranks that all take part in the same operation are a [`Group`] instead. [`inproc`] has a link, and a group, in one process.

#![forbid(unsafe_code)]

mod group;
pub mod inproc;
#[cfg(any(test, feature = "testing"))]
pub mod testing;

use std::{
    ops::Range,
    sync::Arc,
    thread,
    time::{Duration, Instant},
};

pub use group::{Group, SumType};
pub use rheon_core::TransportError;
use rheon_core::{DeviceBuffer, Error, Frozen, Landed, Pins, Result};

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

    /// Tells the peer that no more requests come, by `until` if given, else by the link's own patience: those sent before are still
    /// served, and one submitted after fails at once, as a link that is [stopped](TransportError::Stopped). Stopping again does nothing.
    fn stop(&self, until: Option<Instant>) -> Result<()>;

    /// Ends the link at once, for `why`: whatever waits on it, at either end, for a reply, a request or room, fails soon as on a link that
    /// is [lost](TransportError::is_lost), and nothing more is sent or taken. So does everything that shares its fate, such as the other
    /// links of a set, on every rank. For a rank that has failed, before it cleans up, so that nobody waits for it.
    ///
    /// Each end keeps the first reason that it hears of, and the other is told this one if the transport can. A reply that was there
    /// already may still be waited for. Aborting again, or a link that is lost, does nothing.
    fn abort(&self, why: &str);

    /// Why the link is lost, if it is, without waiting for anything: it was aborted at either end, a deadline that it can't outlive passed,
    /// or its peer went without a word. One that has stopped, and that its peer then let go of, isn't lost.
    fn lost(&self) -> Option<Error>;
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

    /// Ends the link at once, for `why`, as [`Requests::abort`] does: for a rank that serves and has failed.
    fn abort(&self, why: &str);

    /// Why the link is lost, if it is, without waiting for anything, as [`Requests::lost`] says it.
    fn lost(&self) -> Option<Error>;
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

    fn stop(&self, until: Option<Instant>) -> Result<()> {
        (**self).stop(until)
    }

    fn abort(&self, why: &str) {
        (**self).abort(why);
    }

    fn lost(&self) -> Option<Error> {
        (**self).lost()
    }
}

/// What `held` holds, once nothing else holds it, waiting until `until` if given, else for as long as that takes; `held` back if it was
/// still held then. For a link that is closed once the threads that use it let go of it.
pub fn once_free<T>(mut held: Arc<T>, until: Option<Instant>) -> std::result::Result<T, Arc<T>> {
    loop {
        match Arc::try_unwrap(held) {
            Ok(owned) => return Ok(owned),
            Err(shared) if until.is_some_and(|until| Instant::now() >= until) => {
                return Err(shared);
            }
            Err(shared) => {
                held = shared;
                thread::sleep(Duration::from_millis(1));
            }
        }
    }
}

/// Write access to a backend's buffer.
pub type Writer<B> = <<B as rheon_core::Backend>::Buffer as DeviceBuffer>::Writer;

/// The bytes of a request whose reply lands, of its reply, and of a value of the reply.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Lengths {
    /// The request's.
    pub request: usize,
    /// Its reply's.
    pub reply: usize,
    /// A value's of the reply, which the place counts in.
    pub value: usize,
}

/// A request on its way whose reply lands, and where it lands: what [`Lands::submit_landing`] gives.
pub type Sending<B, L> = (<L as Lands<B>>::Landing, Landed<B, <L as Lands<B>>::Hold>);

/// The end of a link that asks, whose replies can land in pinned memory of `B`'s, its arena, where the device reads them.
pub trait Lands<B: Pins>: Requests {
    /// A request on its way whose reply lands in the arena: its ticket, its reply's length, and where to say where it landed.
    type Landing: Send + 'static;
    /// Keeps a reply where it landed while a clone lives: kept by the batch that reads it.
    type Hold: Clone + Send + Sync + 'static;

    /// Whether a request and its reply of `lengths` could land, room aside.
    fn fits(&self, lengths: Lengths) -> bool;

    /// Sends a request tagged `tag` whose reply is to land in the arena, by `until` if given: `pack` writes the request's bytes where
    /// they are sent from. Returns it, and what a placed combine reads once the reply is in. `None`, sending nothing, if the request
    /// or its reply doesn't fit, or the arena or the memory requests are sent from has no room: the caller copies instead.
    fn submit_landing(
        &self,
        tag: u64,
        lengths: Lengths,
        pack: impl FnOnce(&mut [u8]) -> Result<()>,
        until: Option<Instant>,
    ) -> Result<Option<Sending<B, Self>>>;

    /// Waits for `landing`'s reply by `until` if given, checks it, keeps it where it landed and says where, calls `landed`, then lets
    /// what reads it go on. Fails, without calling it, and fails what reads it, if the reply isn't the length asked for, didn't land in the
    /// arena, or is a failure, each with what `failed` makes of the error; the request isn't sent again.
    fn wait_landed(
        &self,
        landing: Self::Landing,
        until: Option<Instant>,
        landed: impl FnOnce(),
        failed: impl FnOnce(Error) -> Error,
    ) -> Result<()>;
}

/// The end of a link that serves, whose requests land in pinned memory of `B`'s, where the device can read them.
pub trait ServesInPlace<B: Pins>: Serves {
    /// Bytes `range` of `request` where they landed, as a buffer that only reads them, which keeps them there as long as it, or
    /// work recorded on it, lives, also once the request is answered; `None` if they didn't land in pinned memory, or don't start and
    /// end on whole words.
    fn in_place(&self, request: &Self::Request, range: Range<usize>) -> Option<Frozen<B::Buffer>>;
}

impl<B: Pins, R: Lands<B> + ?Sized> Lands<B> for Arc<R> {
    type Landing = R::Landing;
    type Hold = R::Hold;

    fn fits(&self, lengths: Lengths) -> bool {
        (**self).fits(lengths)
    }

    fn submit_landing(
        &self,
        tag: u64,
        lengths: Lengths,
        pack: impl FnOnce(&mut [u8]) -> Result<()>,
        until: Option<Instant>,
    ) -> Result<Option<Sending<B, Self>>> {
        (**self).submit_landing(tag, lengths, pack, until)
    }

    fn wait_landed(
        &self,
        landing: Self::Landing,
        until: Option<Instant>,
        landed: impl FnOnce(),
        failed: impl FnOnce(Error) -> Error,
    ) -> Result<()> {
        (**self).wait_landed(landing, until, landed, failed)
    }
}
