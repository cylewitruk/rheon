//! Experts that other ranks run, asked over links: [`Linked`].

use std::{
    collections::BTreeMap,
    sync::{
        Arc, Mutex, PoisonError,
        atomic::{AtomicU64, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant},
};

use rheon_core::{
    Activations, Backend, Batch as _, BufferWriter as _, DeviceBuffer as _, Error, PickId,
    ReadBack, Result, Routing, Signal as _,
};
use rheon_layers::moe::{PickRows, Sum};
use rheon_transport::{Lengths, Requests};

use crate::{
    Acknowledged, ExchangeError, Mark, Marks, Placement, Sent,
    landing::{Copied, Exchange},
    of_rank,
    provider::{Placed, Provides, Share, Underway, when_free},
    request::{pack, pack_into, packed_len},
    tell,
};

/// How long a rank waits for another's reply.
const PATIENCE: Duration = Duration::from_secs(60);

/// What a rank was doing when a reply failed, for its error.
const RECEIVING: &str = "receive expert replies";

/// A reply to wait for: copied, or landing where the device reads it.
enum Job<B: Backend, L: Requests, M: Exchange<B, L>> {
    /// Where to write it, and what to tell then.
    Copied {
        ticket: L::Ticket,
        writer: <B::Buffer as rheon_core::DeviceBuffer>::Writer,
        signal: B::Signal,
    },
    Landed(M::Landing),
}

/// An exchange whose reply is waited for.
struct Waiting<B: Backend, L: Requests, M: Exchange<B, L>> {
    job: Job<B, L, M>,
    sent: Sent,
    /// The reply's bytes.
    reply: usize,
    until: Instant,
    marks: Arc<Marks>,
}

/// Another rank: its link, and the thread that waits for its replies.
struct Peer<B: Backend, L: Requests, M: Exchange<B, L>> {
    link: Arc<L>,
    waiting: Mutex<mpsc::Sender<Waiting<B, L, M>>>,
}

/// What closes a link.
type Close<L> = fn(L, Option<Instant>) -> Result<()>;

/// Experts that other ranks run, each target being the rank that its number's link leads to. `M` says how replies come back: copied
/// ([`Copied`]), or landing where the device reads them ([`Landing`](crate::Landing)).
pub struct Linked<B: Backend, L: Requests, M: Exchange<B, L> = Copied> {
    peers: BTreeMap<u16, Peer<B, L, M>>,
    /// Exchanges that could have landed, but were copied as another peer's reply of the layer landed.
    policy: Arc<AtomicU64>,
    close: Close<L>,
}

impl<B: Backend, L: Requests + 'static> Linked<B, L> {
    /// Over `links`, by the number of the rank that each leads to, whose replies are copied.
    pub fn new(links: BTreeMap<u16, L>) -> Self {
        Self::exchanging(links)
    }
}

impl<B: Backend, L: Requests + 'static, M: Exchange<B, L>> Linked<B, L, M> {
    /// As [`new`](Linked::new), its replies coming back as `M` says.
    pub fn exchanging(links: BTreeMap<u16, L>) -> Self {
        let peers = links.into_iter().map(|(rank, link)| {
            let link = Arc::new(link);
            let (waiting, jobs) = mpsc::channel();
            let of = Arc::clone(&link);
            thread::spawn(move || {
                for job in jobs {
                    receive(&*of, job);
                }
            });
            let waiting = Mutex::new(waiting);
            (rank, Peer { link, waiting })
        });
        Self {
            peers: peers.collect(),
            policy: Arc::default(),
            close: |_, _| Ok(()),
        }
    }

    /// The same, closing each link with `close` as it ends, rather than dropping it.
    #[must_use]
    pub fn closing(self, close: Close<L>) -> Self {
        Self { close, ..self }
    }

    /// The links, by the number of the rank that each leads to.
    pub fn links(&self) -> BTreeMap<u16, Arc<L>> {
        let links = (self.peers.iter()).map(|(&rank, peer)| (rank, Arc::clone(&peer.link)));
        links.collect()
    }

    /// Exchanges that could have landed, but were copied as another peer's reply of the same layer landed: one lands a combine. It
    /// counts on while they go on.
    pub fn copied_by_policy(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.policy)
    }
}

/// Takes one reply of `link`'s peer: writes it where the step reads it, or lets it land, and lets the step go on. Every reply is
/// claimed, also one whose step went away.
fn receive<B: Backend, L: Requests, M: Exchange<B, L>>(link: &L, waiting: Waiting<B, L, M>) {
    let Waiting {
        job,
        sent,
        reply,
        until,
        marks,
    } = waiting;
    let (ticket, writer, signal) = match job {
        Job::Copied {
            ticket,
            writer,
            signal,
        } => (ticket, writer, signal),
        Job::Landed(landing) => {
            // The combine waits for the reply to land, which is marked first; a failure fails it.
            let landed = || marks.answered(sent, reply, true);
            let failed = |error| of_rank(usize::from(sent.peer), RECEIVING, error);
            drop(M::wait(link, landing, Some(until), landed, failed));
            return;
        }
    };

    // Straight into the rows the step reads.
    let mut ticket = Some(ticket);
    let outcome = writer.write_with(0, reply, |into| {
        let ticket = ticket.take().ok_or(Error::contract(ExchangeError::Claim))?;
        let got = link.wait(ticket, into, Some(until))?;
        if got == into.len() {
            Ok(())
        } else {
            let len = into.len();
            Err(Error::mismatch(ExchangeError::Reply { got, len }))
        }
    });
    // Every ticket is claimed, even one whose rows couldn't be written.
    if let Some(ticket) = ticket {
        drop(link.wait(ticket, &mut vec![0; reply], Some(until)));
    }

    // Marked before the step goes on, so that a step that ended has all its answers.
    let whole = outcome.is_ok();
    if whole {
        marks.answered(sent, reply, false);
    }
    let signalling = Instant::now();
    signal.complete(outcome.map_err(|error| of_rank(usize::from(sent.peer), RECEIVING, error)));
    if whole {
        marks.add(Mark::Signal, sent.rows, signalling);
    }
}

impl<B: Backend, L: Requests, M: Exchange<B, L>> Linked<B, L, M> {
    /// The peer that `share` is for.
    fn peer(&self, share: &Share<'_, B>) -> Result<&Peer<B, L, M>> {
        let peer = share.target;
        (self.peers.get(&peer)).ok_or_else(|| Error::contract(ExchangeError::Link { peer }))
    }
}

impl<B: Backend, L: Requests, M: Exchange<B, L>> Peer<B, L, M> {
    /// Has the thread wait for the reply to `share`'s request of `request` bytes, which has just been sent.
    fn wait(
        &self,
        share: &Share<'_, B>,
        (request, reply): (usize, usize),
        until: Instant,
        job: Job<B, L, M>,
    ) -> Result<()> {
        let rows = share.picks.rows;
        let at = share.marks.add(Mark::Pack, rows, share.begun);
        let sent = Sent {
            step: share.step,
            layer: share.layer,
            peer: share.placed,
            rows,
            request,
            at,
        };
        let waiting = Waiting {
            job,
            sent,
            reply,
            until,
            marks: Arc::clone(share.marks),
        };
        (self.waiting.lock().unwrap_or_else(PoisonError::into_inner))
            .send(waiting)
            .map_err(|_| of_rank(usize::from(share.placed), RECEIVING, Error::WorkerLost))
    }
}

/// Where a rank's reply lands, over links `L`.
pub struct Landing<B: Backend, L: Requests, M: Exchange<B, L>>(M::Landed);

impl<B: Backend, L: Requests + 'static, M: Exchange<B, L>> Placed<B> for Landing<B, L, M> {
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
        M::combine(
            backend,
            batch,
            activations,
            route,
            parts,
            picks,
            &self.0,
            sum,
            out,
        )
    }
}

/// A request whose reply is copied into the step's rows, once `0` has completed.
pub struct Asked<B: Backend>(B::Completion);

impl<B: Backend> Underway<B> for Asked<B> {
    fn receive(self, _: &B, batch: &mut B::Batch, _: &mut B::Buffer) -> Result<()> {
        batch.wait(&self.0);
        Ok(())
    }
}

impl<B, L, M> Provides<B> for Linked<B, L, M>
where
    B: Backend + ReadBack,
    L: Requests + 'static,
    M: Exchange<B, L>,
{
    type Underway<'a> = Asked<B>;
    type Landed = Landing<B, L, M>;

    fn placed(&self, placement: &Placement) -> Result<BTreeMap<u16, Acknowledged>> {
        tell(&self.links(), placement)
    }

    fn land(&self, share: &Share<'_, B>, first: bool) -> Result<Option<Self::Landed>> {
        if !M::LANDS {
            return Ok(None);
        }
        let peer = self.peer(share)?;
        let (layer, picks) = (share.layer, share.picks);
        let request = packed_len(share.arithmetic, picks.picks.len(), share.x.byte_len())
            .ok_or_else(|| Error::mismatch(ExchangeError::Length))?;
        let reply = share.activations.rows(picks.picks.len()).byte_len();
        let lengths = Lengths {
            request,
            reply,
            value: share.activations.dtype.size_bytes(),
        };
        // Before the rows are read, which a copied exchange does itself.
        if !M::fits(&peer.link, lengths) {
            return Ok(None);
        }
        if !first {
            self.policy.fetch_add(1, Ordering::Relaxed);
            return Ok(None);
        }

        let until = Instant::now() + PATIENCE;
        let submitted = share.backend.read_with(share.x, |x| {
            let pack = |into: &mut [u8]| {
                pack_into(into, layer, share.arithmetic, picks, x)
                    .ok_or_else(|| Error::contract(ExchangeError::Packing))
            };
            M::submit(&peer.link, u64::from(layer), lengths, pack, Some(until))
        })??;
        let Some((landing, landed)) = submitted else {
            return Ok(None);
        };
        peer.wait(share, (request, reply), until, Job::Landed(landing))?;
        Ok(Some(Landing(landed)))
    }

    fn send(&self, share: &Share<'_, B>, rows: &mut B::Buffer) -> Result<Asked<B>> {
        let peer = self.peer(share)?;
        let pack = |x: &[u8]| pack(share.layer, share.arithmetic, share.picks, x);
        let request = (share.backend.read_with(share.x, pack)?)
            .ok_or_else(|| Error::mismatch(ExchangeError::Length))?;
        let reply = rows.byte_len();
        let (signal, completion) = share.backend.host_completion()?;
        let writer = rows.writer();
        let until = Instant::now() + PATIENCE;
        let ticket = (peer.link).submit(u64::from(share.layer), &request, reply, Some(until))?;
        let job = Job::Copied {
            ticket,
            writer,
            signal,
        };
        peer.wait(share, (request.len(), reply), until, job)?;
        Ok(Asked(completion))
    }

    fn stop(&self, until: Option<Instant>) -> Result<()> {
        let stopped = self.peers.values().map(|peer| peer.link.stop(until));
        stopped.fold(Ok(()), Result::and)
    }

    fn abort(&self, why: &str) {
        for peer in self.peers.values() {
            peer.link.abort(why);
        }
    }

    /// Closes each link once the thread that waits for its replies has let go of it: every one is tried, and the first failure returned.
    fn finish(self, until: Option<Instant>) -> Result<()> {
        // Every thread is let go of first, so that all of them end at the same time.
        let links: Vec<_> = (self.peers.into_values()).map(|peer| peer.link).collect();
        let closed = links.into_iter().map(|link| {
            let link = when_free(link, until, Requests::abort)?;
            (self.close)(link, until)
        });
        closed.fold(Ok(()), Result::and)
    }
}
