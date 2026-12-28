//! The links that networks give, as an engine and a worker use them: of [either of two kinds](Either), each exchanging as its own does, and
//! [held to the largest message](Limited) that their network carries.

use std::{marker::PhantomData, ops::Range, sync::Arc, time::Instant};

use rheon_core::{Activations, Backend, Error, Frozen, PickId, Result, Routing};
use rheon_layers::moe::{PickRows, Sum};
use rheon_parallel_expert::{Exchange, Reads};
use rheon_transport::{Lengths, Request, Requests, Serves};
use serde_json::Value;

use super::{Among, Either};
use crate::builder::link::{MakeLink, MakeRequesting, MakeServing, Requesting, ServingLink};

/// A link that isn't used as it can be.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum LinkError {
    /// A message is larger than the network carries. It wasn't sent.
    #[error("a message of {bytes} bytes, where network {network} carries {largest} at most")]
    TooLarge {
        /// The network.
        network: String,
        /// The message's bytes: a request's, or those of a reply, asked for or given.
        bytes: usize,
        /// The most that it carries.
        largest: u64,
    },
    /// A request, or what waits for its reply, is another link's.
    #[error("a request of another link's")]
    Another,
    /// A request's tag has no room for whom it is for. It wasn't sent.
    #[error("a request tagged {0:#x}, of which 48 bits are its own")]
    Tag(u64),
    /// More would ask over one link than there are numbers for.
    #[error("{0} to ask over one link, which has numbers for 65536")]
    Users(usize),
    /// A request on a shared link is for none of those that answer over it, or for one that has gone.
    #[error("nobody has number {0} on this link")]
    Nobody(u16),
}

/// That something is of another link than it is given to.
fn another<T>() -> Result<T> {
    Err(Error::contract(LinkError::Another))
}

/// A link of a network, which refuses a message larger than the network carries before it is sent, at either end: a request, one that asks for
/// such a reply, or a reply. Only that request fails.
#[derive(Clone, Debug)]
pub struct Limited<L> {
    link: L,
    network: Arc<str>,
    largest: Option<u64>,
}

impl<L> Limited<L> {
    /// `link`, of the network `network`, which carries messages of `largest` bytes at most, or any if that isn't given.
    pub fn new(link: L, network: &str, largest: Option<u64>) -> Self {
        Self {
            link,
            network: network.into(),
            largest,
        }
    }

    /// The link.
    pub const fn link(&self) -> &L {
        &self.link
    }

    /// The network that it is of.
    pub fn network(&self) -> &str {
        &self.network
    }

    /// The link, held to nothing.
    pub fn into_link(self) -> L {
        self.link
    }

    /// The link for each of `users` that ask over it, each held as it is, numbered in this order. Fails if there are more than have numbers.
    pub fn shared_by(self, users: usize) -> Result<Vec<Limited<Among<L>>>> {
        let Self {
            link,
            network,
            largest,
        } = self;
        let of_each = |link| Limited {
            link,
            network: Arc::clone(&network),
            largest,
        };
        Ok((Among::each(link, users)?.into_iter())
            .map(of_each)
            .collect())
    }

    /// Fails if a message of any of `lengths` is larger than the network carries.
    pub fn carries(&self, lengths: impl IntoIterator<Item = usize>) -> Result<()> {
        let Some(largest) = self.largest else {
            return Ok(());
        };
        let mut lengths = lengths.into_iter();
        match lengths.find(|&bytes| bytes as u64 > largest) {
            None => Ok(()),
            Some(bytes) => Err(Error::request(LinkError::TooLarge {
                network: self.network.to_string(),
                bytes,
                largest,
            })),
        }
    }
}

impl<L: Requests> Requests for Limited<L> {
    type Ticket = L::Ticket;

    fn submit(
        &self,
        tag: u64,
        request: &[u8],
        reply: usize,
        until: Option<Instant>,
    ) -> Result<L::Ticket> {
        self.carries([request.len(), reply])?;
        self.link.submit(tag, request, reply, until)
    }

    fn wait(&self, ticket: L::Ticket, into: &mut [u8], until: Option<Instant>) -> Result<usize> {
        self.link.wait(ticket, into, until)
    }

    fn stop(&self, until: Option<Instant>) -> Result<()> {
        self.link.stop(until)
    }

    fn abort(&self, why: &str) {
        self.link.abort(why);
    }

    fn lost(&self) -> Option<Error> {
        self.link.lost()
    }
}

/// A reply that is too large fails its request, at the end that asked. Why one fails is cut to what the network carries.
impl<L: Serves> Serves for Limited<L> {
    type Request = L::Request;

    fn next(&self, until: Option<Instant>) -> Result<Option<L::Request>> {
        self.link.next(until)
    }

    fn reply(&self, request: L::Request, reply: &[u8]) -> Result<()> {
        match self.carries([reply.len()]) {
            Ok(()) => self.link.reply(request, reply),
            Err(error) => self.fail(request, &error.to_string()),
        }
    }

    fn fail(&self, request: L::Request, why: &str) -> Result<()> {
        let largest = self.largest.and_then(|largest| largest.try_into().ok());
        let why = &why[..why.floor_char_boundary(largest.unwrap_or(why.len()))];
        self.link.fail(request, why)
    }

    fn abort(&self, why: &str) {
        self.link.abort(why);
    }

    fn lost(&self) -> Option<Error> {
        self.link.lost()
    }
}

/// How a [`Limited`] link exchanges: as the link itself does, `X`. What is too large doesn't land, and is refused as it would be copied.
#[derive(Clone, Copy, Debug)]
pub struct WithinLimit<X>(PhantomData<X>);

impl<B, L, X> Exchange<B, Limited<L>> for WithinLimit<X>
where
    B: Backend,
    L: Requests,
    X: Exchange<B, L>,
{
    const LANDS: bool = X::LANDS;
    type Landing = X::Landing;
    type Landed = X::Landed;

    fn fits(link: &Limited<L>, lengths: Lengths) -> bool {
        link.carries([lengths.request, lengths.reply]).is_ok() && X::fits(&link.link, lengths)
    }

    fn submit(
        link: &Limited<L>,
        tag: u64,
        lengths: Lengths,
        pack: impl FnOnce(&mut [u8]) -> Result<()>,
        until: Option<Instant>,
    ) -> Result<Option<(X::Landing, X::Landed)>> {
        if link.carries([lengths.request, lengths.reply]).is_err() {
            return Ok(None);
        }
        X::submit(&link.link, tag, lengths, pack, until)
    }

    fn wait(
        link: &Limited<L>,
        landing: X::Landing,
        until: Option<Instant>,
        landed: impl FnOnce(),
        failed: impl FnOnce(Error) -> Error,
    ) -> Result<()> {
        X::wait(&link.link, landing, until, landed, failed)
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

impl<B: Backend, L: Serves, X: Reads<B, L>> Reads<B, Limited<L>> for WithinLimit<X> {
    fn in_place(
        link: &Limited<L>,
        request: &L::Request,
        range: Range<usize>,
    ) -> Option<Frozen<B::Buffer>> {
        X::in_place(&link.link, request, range)
    }
}

impl<B: Backend, L: Requesting<B>> Requesting<B> for Limited<L> {
    type Exchange = WithinLimit<L::Exchange>;
    type Counts = L::Counts;

    fn counts(&self) -> Option<Arc<L::Counts>> {
        self.link.counts()
    }

    fn report(counts: &L::Counts) -> Value {
        L::report(counts)
    }

    fn close(self, until: Option<Instant>) -> Result<()> {
        self.link.close(until)
    }
}

impl<B: Backend, L: ServingLink<B>> ServingLink<B> for Limited<L> {
    type Reads = WithinLimit<L::Reads>;

    fn in_place(&self) -> u64 {
        self.link.in_place()
    }

    fn report(&self) -> Value {
        self.link.report()
    }

    fn close(self, until: Option<Instant>) -> Result<()> {
        self.link.close(until)
    }
}

impl<L> MakeLink for Limited<L> {}

/// It is made already.
impl<B: Backend, L: Requesting<B>> MakeRequesting<B> for Limited<L> {
    type Link = Self;

    fn requesting(self, _: &Arc<B>) -> Result<Self> {
        Ok(self)
    }
}

/// It is made already.
impl<B: Backend, L: ServingLink<B>> MakeServing<B> for Limited<L> {
    type Link = Self;

    fn serving(self, _: &Arc<B>) -> Result<Self> {
        Ok(self)
    }
}

impl<L: Requests, M: Requests> Requests for Either<L, M> {
    type Ticket = Either<L::Ticket, M::Ticket>;

    fn submit(
        &self,
        tag: u64,
        request: &[u8],
        reply: usize,
        until: Option<Instant>,
    ) -> Result<Self::Ticket> {
        match self {
            Self::First(link) => link.submit(tag, request, reply, until).map(Either::First),
            Self::Second(link) => link.submit(tag, request, reply, until).map(Either::Second),
        }
    }

    fn wait(&self, ticket: Self::Ticket, into: &mut [u8], until: Option<Instant>) -> Result<usize> {
        match (self, ticket) {
            (Self::First(link), Either::First(ticket)) => link.wait(ticket, into, until),
            (Self::Second(link), Either::Second(ticket)) => link.wait(ticket, into, until),
            _ => another(),
        }
    }

    fn stop(&self, until: Option<Instant>) -> Result<()> {
        match self {
            Self::First(link) => link.stop(until),
            Self::Second(link) => link.stop(until),
        }
    }

    fn abort(&self, why: &str) {
        match self {
            Self::First(link) => link.abort(why),
            Self::Second(link) => link.abort(why),
        }
    }

    fn lost(&self) -> Option<Error> {
        match self {
            Self::First(link) => link.lost(),
            Self::Second(link) => link.lost(),
        }
    }
}

impl<R: Request, S: Request> Request for Either<R, S> {
    fn tag(&self) -> u64 {
        match self {
            Self::First(request) => request.tag(),
            Self::Second(request) => request.tag(),
        }
    }

    fn bytes(&self) -> &[u8] {
        match self {
            Self::First(request) => request.bytes(),
            Self::Second(request) => request.bytes(),
        }
    }
}

impl<L: Serves, M: Serves> Serves for Either<L, M> {
    type Request = Either<L::Request, M::Request>;

    fn next(&self, until: Option<Instant>) -> Result<Option<Self::Request>> {
        Ok(match self {
            Self::First(link) => link.next(until)?.map(Either::First),
            Self::Second(link) => link.next(until)?.map(Either::Second),
        })
    }

    fn reply(&self, request: Self::Request, reply: &[u8]) -> Result<()> {
        match (self, request) {
            (Self::First(link), Either::First(request)) => link.reply(request, reply),
            (Self::Second(link), Either::Second(request)) => link.reply(request, reply),
            _ => another(),
        }
    }

    fn fail(&self, request: Self::Request, why: &str) -> Result<()> {
        match (self, request) {
            (Self::First(link), Either::First(request)) => link.fail(request, why),
            (Self::Second(link), Either::Second(request)) => link.fail(request, why),
            _ => another(),
        }
    }

    fn abort(&self, why: &str) {
        match self {
            Self::First(link) => link.abort(why),
            Self::Second(link) => link.abort(why),
        }
    }

    fn lost(&self) -> Option<Error> {
        match self {
            Self::First(link) => link.lost(),
            Self::Second(link) => link.lost(),
        }
    }
}

/// How links of [either of two kinds](Either) exchange: each as its own kind does, `X` or `Y`. Replies may land on one and be copied on the other
/// in one engine.
#[derive(Clone, Copy, Debug)]
pub struct AsItsKind<X, Y>(PhantomData<(X, Y)>);

impl<B, L, M, X, Y> Exchange<B, Either<L, M>> for AsItsKind<X, Y>
where
    B: Backend,
    L: Requests,
    M: Requests,
    X: Exchange<B, L>,
    Y: Exchange<B, M>,
{
    const LANDS: bool = X::LANDS || Y::LANDS;
    type Landing = Either<X::Landing, Y::Landing>;
    type Landed = Either<X::Landed, Y::Landed>;

    fn fits(link: &Either<L, M>, lengths: Lengths) -> bool {
        match link {
            Either::First(link) => X::fits(link, lengths),
            Either::Second(link) => Y::fits(link, lengths),
        }
    }

    fn submit(
        link: &Either<L, M>,
        tag: u64,
        lengths: Lengths,
        pack: impl FnOnce(&mut [u8]) -> Result<()>,
        until: Option<Instant>,
    ) -> Result<Option<(Self::Landing, Self::Landed)>> {
        Ok(match link {
            Either::First(link) => {
                let sent = X::submit(link, tag, lengths, pack, until)?;
                sent.map(|(landing, landed)| (Either::First(landing), Either::First(landed)))
            }
            Either::Second(link) => {
                let sent = Y::submit(link, tag, lengths, pack, until)?;
                sent.map(|(landing, landed)| (Either::Second(landing), Either::Second(landed)))
            }
        })
    }

    fn wait(
        link: &Either<L, M>,
        landing: Self::Landing,
        until: Option<Instant>,
        landed: impl FnOnce(),
        failed: impl FnOnce(Error) -> Error,
    ) -> Result<()> {
        match (link, landing) {
            (Either::First(link), Either::First(landing)) => {
                X::wait(link, landing, until, landed, failed)
            }
            (Either::Second(link), Either::Second(landing)) => {
                Y::wait(link, landing, until, landed, failed)
            }
            _ => another(),
        }
    }

    fn combine(
        backend: &B,
        batch: &mut B::Batch,
        activations: &Activations,
        route: &Routing,
        parts: &[PickRows<'_, B>],
        picks: &[PickId],
        landed: &Self::Landed,
        sum: Sum<'_, B>,
        out: &mut B::Buffer,
    ) -> Result<()> {
        match landed {
            Either::First(landed) => X::combine(
                backend,
                batch,
                activations,
                route,
                parts,
                picks,
                landed,
                sum,
                out,
            ),
            Either::Second(landed) => Y::combine(
                backend,
                batch,
                activations,
                route,
                parts,
                picks,
                landed,
                sum,
                out,
            ),
        }
    }
}

impl<B, L, M, X, Y> Reads<B, Either<L, M>> for AsItsKind<X, Y>
where
    B: Backend,
    L: Serves,
    M: Serves,
    X: Reads<B, L>,
    Y: Reads<B, M>,
{
    fn in_place(
        link: &Either<L, M>,
        request: &Either<L::Request, M::Request>,
        range: Range<usize>,
    ) -> Option<Frozen<B::Buffer>> {
        match (link, request) {
            (Either::First(link), Either::First(request)) => X::in_place(link, request, range),
            (Either::Second(link), Either::Second(request)) => Y::in_place(link, request, range),
            _ => None,
        }
    }
}

impl<B: Backend, L: Requesting<B>, M: Requesting<B>> Requesting<B> for Either<L, M> {
    type Exchange = AsItsKind<L::Exchange, M::Exchange>;
    type Counts = Either<Arc<L::Counts>, Arc<M::Counts>>;

    fn counts(&self) -> Option<Arc<Self::Counts>> {
        let counts = match self {
            Self::First(link) => Either::First(link.counts()?),
            Self::Second(link) => Either::Second(link.counts()?),
        };
        Some(Arc::new(counts))
    }

    fn report(counts: &Self::Counts) -> Value {
        match counts {
            Either::First(counts) => L::report(counts),
            Either::Second(counts) => M::report(counts),
        }
    }

    fn close(self, until: Option<Instant>) -> Result<()> {
        match self {
            Self::First(link) => link.close(until),
            Self::Second(link) => link.close(until),
        }
    }
}

impl<B: Backend, L: ServingLink<B>, M: ServingLink<B>> ServingLink<B> for Either<L, M> {
    type Reads = AsItsKind<L::Reads, M::Reads>;

    fn in_place(&self) -> u64 {
        match self {
            Self::First(link) => link.in_place(),
            Self::Second(link) => link.in_place(),
        }
    }

    fn report(&self) -> Value {
        match self {
            Self::First(link) => link.report(),
            Self::Second(link) => link.report(),
        }
    }

    fn close(self, until: Option<Instant>) -> Result<()> {
        match self {
            Self::First(link) => link.close(until),
            Self::Second(link) => link.close(until),
        }
    }
}
