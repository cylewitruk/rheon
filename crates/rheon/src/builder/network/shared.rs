//! One link between two hosts that several share: on the host that asks, each has [one of its users](Among), and on the host that serves, each
//! service has [its own end](Mine) of what [`Shares`] takes from the link.
//!
//! Whom a request is for is in the upper 16 bits of its tag, as the number that this has on the link, from 0. The other 48 are the request's own.
//! So a link that one alone uses, whose number is 0, carries what it would if it weren't shared.
//!
//! Such a link is used by several threads at once, none of which may keep another from going on: one that waits for room to send or for a
//! reply, or takes the next request, doesn't hold what another needs to claim a reply, or to give one.

use std::{
    fmt,
    marker::PhantomData,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc::{self, Receiver, RecvTimeoutError, SendError, Sender},
    },
    thread,
    time::{Duration, Instant},
};

use rheon_core::{Activations, Backend, Error, PickId, Result, Routing, error::Cause};
use rheon_layers::moe::{PickRows, Sum};
use rheon_parallel_expert::{Copied, Exchange};
use rheon_transport::{Lengths, Request, Requests, Serves, TransportError, once_free};
use serde_json::Value;

use super::LinkError;
use crate::builder::link::{Requesting, ServingLink};

/// Bits of a tag that are the request's own.
const OWN_BITS: u32 = 48;
/// Those bits.
const OWN: u64 = (1 << OWN_BITS) - 1;

/// `tag`, of a request for whoever has `number`. Fails if it needs more bits than are a request's own.
fn numbered(number: u16, tag: u64) -> Result<u64> {
    if tag > OWN {
        return Err(Error::mismatch(LinkError::Tag(tag)));
    }
    Ok(u64::from(number) << OWN_BITS | tag)
}

/// Whom the request tagged `tag` is for.
const fn number_of(tag: u64) -> u16 {
    (tag >> OWN_BITS) as u16
}

/// A link that several ask over.
#[derive(Debug)]
struct Used<L> {
    link: L,
    /// How many there were at first.
    users: usize,
    /// How many of them haven't stopped.
    asking: AtomicUsize,
}

/// One of those that ask over one link, each something else at the link's other end. It is a link of its own to whoever has it, but that they
/// share its room, and its loss: aborting it ends it for all. It is stopped once each of them has, and closed as the last is. If some have stopped
/// by then and others went without, that stops it first; if nobody has, it is only closed, as any link.
#[derive(Debug)]
pub struct Among<L> {
    used: Arc<Used<L>>,
    number: u16,
    stopped: AtomicBool,
}

impl<L> Among<L> {
    /// `link` for each of `users`, numbered in this order. Fails if there are more than have numbers.
    pub fn each(link: L, users: usize) -> Result<Vec<Self>> {
        let numbers = (0..=u16::MAX).take(users);
        if numbers.len() < users {
            return Err(Error::request(LinkError::Users(users)));
        }
        let used = Arc::new(Used {
            link,
            users,
            asking: AtomicUsize::new(users),
        });
        let each = numbers.map(|number| Self {
            used: Arc::clone(&used),
            number,
            stopped: AtomicBool::new(false),
        });
        Ok(each.collect())
    }

    /// `tag` as the link has it. Fails once this one has stopped.
    fn tagged(&self, tag: u64) -> Result<u64> {
        if self.stopped.load(Ordering::Acquire) {
            return Err(TransportError::Stopped.into());
        }
        numbered(self.number, tag)
    }
}

impl<L: Requests> Requests for Among<L> {
    type Ticket = L::Ticket;

    fn submit(
        &self,
        tag: u64,
        request: &[u8],
        reply: usize,
        until: Option<Instant>,
    ) -> Result<L::Ticket> {
        let tag = self.tagged(tag)?;
        self.used.link.submit(tag, request, reply, until)
    }

    fn wait(&self, ticket: L::Ticket, into: &mut [u8], until: Option<Instant>) -> Result<usize> {
        self.used.link.wait(ticket, into, until)
    }

    /// Returns at once unless all the others have stopped.
    fn stop(&self, until: Option<Instant>) -> Result<()> {
        let is_first = !self.stopped.swap(true, Ordering::AcqRel);
        let is_last = is_first && self.used.asking.fetch_sub(1, Ordering::AcqRel) == 1;
        if is_last {
            return self.used.link.stop(until);
        }
        Ok(())
    }

    fn abort(&self, why: &str) {
        self.used.link.abort(why);
    }

    fn lost(&self) -> Option<Error> {
        self.used.link.lost()
    }
}

impl<B: Backend, L: Requesting<B>> Requesting<B> for Among<L> {
    type Exchange = Numbered<L::Exchange>;
    type Counts = L::Counts;

    /// The link's, whoever asked.
    fn counts(&self) -> Option<Arc<L::Counts>> {
        self.used.link.counts()
    }

    fn report(counts: &L::Counts) -> Value {
        L::report(counts)
    }

    /// Returns at once unless all the others have let go.
    fn close(self, until: Option<Instant>) -> Result<()> {
        let Some(used) = Arc::into_inner(self.used) else {
            return Ok(());
        };
        let asking = used.asking.into_inner();
        // Some have stopped, and the rest went without a word.
        let stopped = if (1..used.users).contains(&asking) {
            used.link.stop(until)
        } else {
            Ok(())
        };
        stopped.and(used.link.close(until))
    }
}

/// How [one of those that share a link](Among) exchanges: as the link itself does, `X`.
#[derive(Clone, Copy, Debug)]
pub struct Numbered<X>(PhantomData<X>);

impl<B, L, X> Exchange<B, Among<L>> for Numbered<X>
where
    B: Backend,
    L: Requests,
    X: Exchange<B, L>,
{
    const LANDS: bool = X::LANDS;
    type Landing = X::Landing;
    type Landed = X::Landed;

    fn fits(link: &Among<L>, lengths: Lengths) -> bool {
        X::fits(&link.used.link, lengths)
    }

    fn submit(
        link: &Among<L>,
        tag: u64,
        lengths: Lengths,
        pack: impl FnOnce(&mut [u8]) -> Result<()>,
        until: Option<Instant>,
    ) -> Result<Option<(X::Landing, X::Landed)>> {
        let tag = link.tagged(tag)?;
        X::submit(&link.used.link, tag, lengths, pack, until)
    }

    fn wait(
        link: &Among<L>,
        landing: X::Landing,
        until: Option<Instant>,
        landed: impl FnOnce(),
        failed: impl FnOnce(Error) -> Error,
    ) -> Result<()> {
        X::wait(&link.used.link, landing, until, landed, failed)
    }

    fn combine(
        backend: &B,
        batch: &mut B::Batch,
        activations: &Activations,
        route: &Routing,
        parts: &[PickRows<'_, B>],
        picks: &[PickId],
        landed: &X::Landed,
        sum: Sum<'_, B>,
        out: &mut B::Buffer,
    ) -> Result<()> {
        X::combine(
            backend,
            batch,
            activations,
            route,
            parts,
            picks,
            landed,
            sum,
            out,
        )
    }
}

/// A link that several services answer over.
struct Served<L> {
    link: L,
    report: fn(&L) -> Value,
    /// Whether every request was taken, and no more come.
    ended: AtomicBool,
}

/// A link that several services answer over, and what takes requests from it: each goes to the service that it is for, which answers it over
/// the link itself. One that is for nobody fails alone.
pub struct Shares<L: Serves> {
    served: Arc<Served<L>>,
    close: fn(L, Option<Instant>) -> Result<()>,
    /// Those of each service, by its number. They have no bound: no more is in them than the link lets be under way.
    requests: Vec<Sender<L::Request>>,
}

impl<L: Serves> Shares<L> {
    /// `link`, connected for the backend `B`, for no service yet.
    pub fn over<B: Backend>(link: L) -> Self
    where
        L: ServingLink<B>,
    {
        Self {
            served: Arc::new(Served {
                link,
                report: L::report,
                ended: AtomicBool::new(false),
            }),
            close: L::close,
            requests: Vec::new(),
        }
    }

    /// The link's end of one more service, which has the next number. It is called `called` where it ends the link.
    pub fn service(&mut self, called: impl fmt::Display) -> Mine<L> {
        let (sends, requests) = mpsc::channel();
        self.requests.push(sends);
        Mine {
            served: Arc::clone(&self.served),
            called: called.to_string(),
            requests,
        }
    }

    /// Takes requests, and gives each to its service, until the other host stops: then each service hears so once it has had all of its own. If this
    /// fails, they still wait: whoever knows why says so, then ends the link ([`abort`](Self::abort)) and lets go of this.
    pub fn take(&mut self) -> Result<()> {
        self.hand_over()?;
        self.served.ended.store(true, Ordering::Release);
        self.requests.clear();
        Ok(())
    }

    fn hand_over(&self) -> Result<()> {
        let link = &self.served.link;
        while let Some(request) = link.next(None)? {
            let number = number_of(request.tag());
            let left = match self.requests.get(usize::from(number)) {
                Some(service) => service.send(request).err().map(|SendError(left)| left),
                None => Some(request),
            };
            if let Some(request) = left {
                link.fail(request, &LinkError::Nobody(number).to_string())?;
            }
        }
        Ok(())
    }

    /// Ends the link at once, for `why`, for every service.
    pub fn abort(&self, why: &str) {
        self.served.link.abort(why);
    }

    /// Closes the link `within` a time that begins once every service has let go of its end, however long that takes.
    pub fn close(self, within: Duration) -> Result<()> {
        let Self {
            served,
            close,
            requests,
        } = self;
        drop(requests);
        match once_free(served, None) {
            Ok(served) => close(served.link, Some(Instant::now() + within)),
            Err(_) => unreachable!("it is waited for without a deadline"),
        }
    }
}

/// A service's end of a link that others answer over too: only what is for this one comes, and it is copied from the link, on any backend.
/// Closing it only lets go of it; one that goes as its thread panics ends the link.
pub struct Mine<L: Serves> {
    // Before the link, which closes once every service has let go of it: what is left is dropped by then.
    requests: Receiver<L::Request>,
    served: Arc<Served<L>>,
    called: String,
}

/// A request to one of several services, whose tag is what whoever asked gave it.
#[derive(Debug)]
pub struct Own<R>(R);

impl<R: Request> Request for Own<R> {
    fn tag(&self) -> u64 {
        self.0.tag() & OWN
    }

    fn bytes(&self) -> &[u8] {
        self.0.bytes()
    }
}

impl<L: Serves + Sync> Serves for Mine<L> {
    type Request = Own<L::Request>;

    fn next(&self, until: Option<Instant>) -> Result<Option<Own<L::Request>>> {
        let next = match until {
            None => (self.requests.recv()).map_err(|_| RecvTimeoutError::Disconnected),
            Some(until) => {
                let left = until.saturating_duration_since(Instant::now());
                self.requests.recv_timeout(left)
            }
        };
        // What was still to be answered on a link that is lost is dropped.
        if let Some(lost) = self.lost() {
            return Err(lost);
        }
        match next {
            Ok(request) => Ok(Some(Own(request))),
            Err(late @ RecvTimeoutError::Timeout) => {
                Err(TransportError::Deadline(Cause::new(late)).into())
            }
            Err(RecvTimeoutError::Disconnected) if self.served.ended.load(Ordering::Acquire) => {
                Ok(None)
            }
            Err(RecvTimeoutError::Disconnected) => Err(Error::WorkerLost),
        }
    }

    fn reply(&self, Own(request): Own<L::Request>, reply: &[u8]) -> Result<()> {
        self.served.link.reply(request, reply)
    }

    fn fail(&self, Own(request): Own<L::Request>, why: &str) -> Result<()> {
        self.served.link.fail(request, why)
    }

    fn abort(&self, why: &str) {
        self.served.link.abort(&format!("{}: {why}", self.called));
    }

    fn lost(&self) -> Option<Error> {
        self.served.link.lost()
    }
}

impl<B: Backend, L: Serves + Sync> ServingLink<B> for Mine<L> {
    type Reads = Copied;

    fn in_place(&self) -> u64 {
        0
    }

    /// The link's, whichever service it was for.
    fn report(&self) -> Value {
        (self.served.report)(&self.served.link)
    }

    fn close(self, _: Option<Instant>) -> Result<()> {
        Ok(())
    }
}

impl<L: Serves> Drop for Mine<L> {
    fn drop(&mut self) {
        if thread::panicking() {
            self.served
                .link
                .abort(&format!("{}: it panicked", self.called));
        }
    }
}

#[cfg(all(test, feature = "backend-cpu"))]
mod tests;
