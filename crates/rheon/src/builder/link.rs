//! Links between ranks, as the builder makes and uses them: what asks, [`Requesting`], and what serves, [`ServingLink`], each made by a
//! value that a transport gives, [`MakeRequesting`] and [`MakeServing`]. The two ends of [`inproc`]'s link make themselves. A rank that
//! routes has a link to each other rank: it takes one such value, or a list of them ([`MakeLinks`]).

use std::{sync::Arc, time::Instant};

use rheon_core::{Backend, Error, Result};
use rheon_parallel_expert::{Copied, Exchange, Reads};
use rheon_settings::Sections;
use rheon_transport::{Requests, Serves, inproc};
use serde_json::Value;

/// A value that makes one link, at either end.
pub trait MakeLink: Sized {
    /// What it reads of the settings.
    type Settings: Sections;
}

/// What makes the links of a rank that routes: what makes one, or an array or a [`Vec`] of such, all of one type.
#[diagnostic::on_unimplemented(
    message = "`{Self}` doesn't make links to other ranks",
    label = "given to `LinkedExperts::over`",
    note = "it takes a transport's value, which implements `rheon::builder::link::MakeLink`, or an array or a `Vec` of them"
)]
pub trait MakeLinks {
    /// What makes each.
    type Each: MakeLink;

    /// What makes each, in the order of the ranks they lead to, from 1.
    fn each(self) -> Vec<Self::Each>;
}

impl<L: MakeLink> MakeLinks for L {
    type Each = L;

    fn each(self) -> Vec<L> {
        vec![self]
    }
}

impl<L: MakeLink, const N: usize> MakeLinks for [L; N] {
    type Each = L;

    fn each(self) -> Vec<L> {
        self.into()
    }
}

impl<L: MakeLink> MakeLinks for Vec<L> {
    type Each = L;

    fn each(self) -> Self {
        self
    }
}

/// What makes the link of a rank that routes on backend `B`, once the backend is prepared, whose memory replies may land in.
#[diagnostic::on_unimplemented(
    message = "`{Self}` doesn't make a link that a rank on the backend `{B}` routes over",
    label = "given to `LinkedExperts::over`",
    note = "a transport's value implements `rheon::builder::link::MakeRequesting` for the backends it can land replies on"
)]
pub trait MakeRequesting<B: Backend>: MakeLink {
    /// The link.
    type Link: Requesting<B>;

    /// Connects it.
    fn requesting(self, backend: &Arc<B>, settings: &Self::Settings) -> Result<Self::Link>;
}

/// What makes the link of a rank that serves experts on backend `B`, once the backend is prepared, whose memory requests may land in.
#[diagnostic::on_unimplemented(
    message = "`{Self}` doesn't make a link that a rank on the backend `{B}` serves over",
    label = "given to a worker's `run_over`",
    note = "a transport's value implements `rheon::builder::link::MakeServing` for the backends it can land requests on"
)]
pub trait MakeServing<B: Backend>: MakeLink {
    /// The link.
    type Link: ServingLink<B>;

    /// Connects it.
    fn serving(self, backend: &Arc<B>, settings: &Self::Settings) -> Result<Self::Link>;
}

/// A link of the rank that routes, as the builder uses it.
pub trait Requesting<B: Backend>: Requests + Send + Sync + Sized + 'static {
    /// How the replies come back.
    type Exchange: Exchange<B, Self>;
    /// What it counts of its exchanges.
    type Counts: Send + Sync + 'static;

    /// Its counts, if it keeps any.
    fn counts(&self) -> Option<Arc<Self::Counts>>;

    /// `counts`, for a report.
    fn report(counts: &Self::Counts) -> Value {
        let _ = counts;
        Value::Null
    }

    /// Closes it, once nothing else holds it, by `until` if given.
    fn close(self, until: Option<Instant>) -> Result<()>;
}

/// A link of a rank that serves experts, as the builder uses it.
pub trait ServingLink<B: Backend>: Serves + Sized {
    /// How requests are read.
    type Reads: Reads<B, Self>;

    /// Requests read where they landed, so far.
    fn in_place(&self) -> u64;

    /// What it reports of itself; nothing by default.
    fn report(&self) -> Value {
        Value::Null
    }

    /// Closes it, by `until` if given.
    fn close(self, until: Option<Instant>) -> Result<()>;
}

/// No link, at either end: one rank alone. Nothing makes one.
pub enum Unlinked {}

impl Requests for Unlinked {
    type Ticket = ();

    fn submit(&self, _: u64, _: &[u8], _: usize, _: Option<Instant>) -> Result<()> {
        match *self {}
    }

    fn wait(&self, (): (), _: &mut [u8], _: Option<Instant>) -> Result<usize> {
        match *self {}
    }

    fn stop(&self, _: Option<Instant>) -> Result<()> {
        match *self {}
    }

    fn abort(&self, _: &str) {
        match *self {}
    }

    fn lost(&self) -> Option<Error> {
        match *self {}
    }
}

impl<B: Backend> Requesting<B> for Unlinked {
    type Exchange = Copied;
    type Counts = ();

    fn counts(&self) -> Option<Arc<()>> {
        match *self {}
    }

    fn close(self, _: Option<Instant>) -> Result<()> {
        match self {}
    }
}

impl Serves for Unlinked {
    type Request = inproc::Incoming;

    fn next(&self, _: Option<Instant>) -> Result<Option<inproc::Incoming>> {
        match *self {}
    }

    fn reply(&self, _: inproc::Incoming, _: &[u8]) -> Result<()> {
        match *self {}
    }

    fn fail(&self, _: inproc::Incoming, _: &str) -> Result<()> {
        match *self {}
    }

    fn abort(&self, _: &str) {
        match *self {}
    }

    fn lost(&self) -> Option<Error> {
        match *self {}
    }
}

impl<B: Backend> ServingLink<B> for Unlinked {
    type Reads = Copied;

    fn in_place(&self) -> u64 {
        match *self {}
    }

    fn close(self, _: Option<Instant>) -> Result<()> {
        match self {}
    }
}

impl MakeLink for Unlinked {
    type Settings = ();
}

impl<B: Backend> MakeRequesting<B> for Unlinked {
    type Link = Self;

    fn requesting(self, _: &Arc<B>, (): &()) -> Result<Self> {
        match self {}
    }
}

impl<B: Backend> MakeServing<B> for Unlinked {
    type Link = Self;

    fn serving(self, _: &Arc<B>, (): &()) -> Result<Self> {
        match self {}
    }
}

/// A link to a rank in the same process: replies are copied.
impl<B: Backend> Requesting<B> for inproc::Requester {
    type Exchange = Copied;
    type Counts = ();

    fn counts(&self) -> Option<Arc<()>> {
        None
    }

    fn close(self, _: Option<Instant>) -> Result<()> {
        Ok(())
    }
}

/// The serving end of a link in the same process: requests are copied.
impl<B: Backend> ServingLink<B> for inproc::Server {
    type Reads = Copied;

    fn in_place(&self) -> u64 {
        0
    }

    fn close(self, _: Option<Instant>) -> Result<()> {
        Ok(())
    }
}

impl MakeLink for inproc::Requester {
    type Settings = ();
}

impl MakeLink for inproc::Server {
    type Settings = ();
}

/// It is made already.
impl<B: Backend> MakeRequesting<B> for inproc::Requester {
    type Link = Self;

    fn requesting(self, _: &Arc<B>, (): &()) -> Result<Self> {
        Ok(self)
    }
}

/// It is made already.
impl<B: Backend> MakeServing<B> for inproc::Server {
    type Link = Self;

    fn serving(self, _: &Arc<B>, (): &()) -> Result<Self> {
        Ok(self)
    }
}
