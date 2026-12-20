//! A link between two ranks on two hosts, over `jaccl-rs` channels: one for everything, and one with small slots for the requests
//! of decoded rows and their replies, if it is asked for. Both are set up in the same order on both hosts.
//!
//! Requests and replies are copied once each way: into a channel's send slots, and out of its receive slots. A link without copies
//! on its small channel ([`Link::connect_zero_copy`]) sends its requests from registered memory, its replies land in pinned memory
//! where the device reads them, and the end that serves reads its requests where they landed. On Unix, as `jaccl-rs` is.

#![cfg(unix)]
// Only where memory is given to jaccl-rs and parts of it are cut (`zero`).
#![deny(unsafe_code)]

pub mod builder;
#[allow(
    unsafe_code,
    reason = "memory given to jaccl-rs, and parts of it as buffers"
)]
mod zero;

use std::{
    mem,
    sync::{Arc, Mutex, PoisonError, RwLock, RwLockReadGuard},
    thread,
    time::{Duration, Instant},
};

use jaccl_rs::{Backend, Channel, ChannelOptions, Link as JacclLink, RequestId};
pub use jaccl_rs::{Config, RdmaBackend, RdmaLink};
use rheon_core::{Error, Pins, Result};
use rheon_transport::{Requests, Serves};
pub use zero::{ARENA_SLOTS, Copies, Counts, InSlot, Landing, Mode, On, ReplyHold, Zero};

/// Bytes of a frame, which slots are made of.
const FRAME: usize = 4096;
/// Bytes of a channel's header in each slot.
const SLOT_HEADER: usize = 64;
/// Receive slots of each channel: 31 slots of up to 33 frames fit the provider's 1,023 frames of posted receives.
const SLOTS: usize = 31;
/// The largest message either end receives.
const LARGEST: usize = 256 << 20;
/// How long a send may wait for room.
const PATIENCE: Duration = Duration::from_secs(60);
/// The tag of the one-way message that says no more requests come on its channel. Requests' own tags are any.
const STOP: u64 = 0;
/// The tags of a reply with an answer, and of one that says why a request failed.
const ANSWERED: u64 = 0;
const FAILED: u64 = 1;

/// How a link's channels are cut into slots, in frames of 4 KiB.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Slots {
    /// Each slot of the channel for everything, both ways.
    pub large: usize,
    /// The small channel's slots for requests and for replies, if there is one.
    pub small: Option<[usize; 2]>,
}

/// The small channel, and the most of a request and of a reply that one of its slots holds.
struct Small<L: JacclLink> {
    channel: Channel<L>,
    request: usize,
    reply: usize,
}

struct Channels<L: JacclLink> {
    large: Channel<L>,
    small: Option<Small<L>>,
}

impl<L: JacclLink> Channels<L> {
    /// Each channel; the large one first.
    fn all(&self) -> impl Iterator<Item = &Channel<L>> {
        [&self.large]
            .into_iter()
            .chain(self.small.as_ref().map(|small| &small.channel))
    }

    /// How many there are.
    const fn count(&self) -> usize {
        1 + self.small.is_some() as usize
    }

    /// `error`, as [`Error::Lost`] after stopping every channel if one of them has stopped: a ticket on the other then fails rather
    /// than waits, and the link can't be used again.
    fn fault(&self, error: jaccl_rs::Error) -> Error {
        if self.all().any(|channel| channel.check().is_err()) {
            for channel in self.all() {
                channel
                    .abort_handle()
                    .abort("the other channel of the link stopped");
            }
            return Error::Lost(error.to_string());
        }
        failed(error)
    }

    /// Stops every channel, so that every wait on them ends, for `reason`.
    fn abort(&self, reason: &str) {
        for channel in self.all() {
            channel.abort_handle().abort(reason);
        }
    }

    fn get(&self, small: bool) -> &Channel<L> {
        match (&self.small, small) {
            (Some(s), true) => &s.channel,
            _ => &self.large,
        }
    }
}

/// One end of a link to another rank. The rank that routes sends requests on it; the other serves them. `Z` is what its small
/// channel keeps: [`Copies`], or [`Zero`] for messages without copies.
pub struct Link<L: JacclLink + 'static = RdmaLink, Z: Mode<L> = Copies> {
    channels: Arc<Channels<L>>,
    mode: Arc<Z>,
    /// What a served request is copied into, kept for the next once it is answered.
    spare: Arc<Mutex<Vec<u8>>>,
    /// Of the serving end: the channel to look at first, and those the peer has stopped.
    serving: Mutex<Serving>,
    /// Whether it was stopped: held, shared, while a request is posted, so that each one posted goes before the peer is told.
    stopped: RwLock<bool>,
}

#[derive(Default)]
struct Serving {
    turn: usize,
    stopped: Vec<bool>,
}

fn failed(error: impl std::fmt::Display) -> Error {
    Error::Backend(error.to_string())
}

/// Bytes of slots of `frames` frames, if that many fit.
fn slot_bytes(frames: usize) -> Result<usize> {
    frames
        .checked_mul(FRAME)
        .ok_or_else(|| failed(format!("slots of {frames} frames")))
}

fn options(frames: usize) -> Result<ChannelOptions> {
    Ok(ChannelOptions {
        max_recv_payload: LARGEST,
        recv_slot_bytes: Some(slot_bytes(frames)?),
        recv_slots: SLOTS,
        inbox: 4,
        send_slots: SLOTS,
        max_outstanding: 4,
    })
}

impl Link<RdmaLink> {
    /// Both channels over Thunderbolt RDMA, as JACCL's environment says (`JACCL_RANK`, `JACCL_IBV_DEVICES`,
    /// `JACCL_COORDINATOR`). The small one is set up through the coordinator's next port. `asks` says whether this end sends
    /// requests: it receives replies in the small channel's reply slots.
    pub fn connect(slots: Slots, asks: bool) -> Result<Self> {
        let config = Config::from_env().map_err(failed)?;
        Self::connect_on(
            &mut RdmaBackend::new().map_err(failed)?,
            &config,
            slots,
            asks,
        )
    }
}

impl<P: Pins> Link<RdmaLink, Zero<P, RdmaLink>> {
    /// As [`Link::connect`], the small channel without copies: its messages land in pinned memory of `pins`', and the end that asks
    /// sends its requests from registered memory.
    pub fn connect_zero_copy(slots: Slots, asks: bool, pins: &Arc<P>) -> Result<Self> {
        let config = Config::from_env().map_err(failed)?;
        let backend = &mut RdmaBackend::new().map_err(failed)?;
        Self::connect_zero_copy_on(backend, &config, (slots, asks), pins)
    }
}

impl<L: JacclLink + 'static, P: Pins> Link<L, Zero<P, L>> {
    /// As [`Link::connect_zero_copy`], on `backend`, as `config` says.
    pub fn connect_zero_copy_on<B: Backend<Link = L>>(
        backend: &mut B,
        config: &Config,
        (slots, asks): (Slots, bool),
        pins: &Arc<P>,
    ) -> Result<Self> {
        // Without a small channel, every request copies.
        let alone = || Ok(Zero::none());
        Self::connect_with(
            backend,
            config,
            (slots, asks),
            alone,
            |backend, config, mut own, request| {
                own.recv_slots = ARENA_SLOTS;
                let slot = own
                    .recv_slot_bytes
                    .ok_or_else(|| failed("slots of no size"))?;
                let (mode, arena) = zero::arena(&**pins, slot)?;
                let channel =
                    Channel::connect_zero_copy(backend, config, &own, &mode).map_err(failed)?;
                let zero = Zero::new(pins, &channel, arena, (asks, request))?;
                Ok((channel, zero))
            },
        )
    }

    /// How its exchanges went, as they go on and once it has ended; none without a small channel.
    pub fn counts(&self) -> Option<Arc<Counts>> {
        self.mode.counts()
    }
}

impl<L: JacclLink + 'static> Link<L> {
    /// Both channels on `backend`, as `config` says, as [`Link::connect`] does.
    pub fn connect_on<B: Backend<Link = L>>(
        backend: &mut B,
        config: &Config,
        slots: Slots,
        asks: bool,
    ) -> Result<Self> {
        let alone = || Ok(Copies);
        Self::connect_with(
            backend,
            config,
            (slots, asks),
            alone,
            |backend, config, own, _| {
                Ok((
                    Channel::connect(backend, config, &own).map_err(failed)?,
                    Copies,
                ))
            },
        )
    }
}

impl<L: JacclLink + 'static, Z: Mode<L>> Link<L, Z> {
    /// Both channels on `backend`, as `config` says: the small one, if there is one, with `small`, given its options and the most of
    /// a request a slot holds; else what `alone` gives.
    fn connect_with<B: Backend<Link = L>>(
        backend: &mut B,
        config: &Config,
        (slots, asks): (Slots, bool),
        alone: impl FnOnce() -> Result<Z>,
        small: impl FnOnce(&mut B, &Config, ChannelOptions, usize) -> Result<(Channel<L>, Z)>,
    ) -> Result<Self> {
        // Every size is checked before either channel is opened, so that both ends fail at once.
        let fits = |frames: usize| -> Result<usize> {
            let bytes = slot_bytes(frames)?;
            bytes
                .checked_sub(SLOT_HEADER)
                .ok_or_else(|| failed(format!("slots of {frames} frames")))
        };
        let large_options = options(slots.large)?;
        let small_plan = slots
            .small
            .map(|[request, reply]| {
                let own = if asks { reply } else { request };
                Ok::<_, Error>((options(own)?, fits(request)?, fits(reply)?))
            })
            .transpose()?;
        let config = config
            .clone()
            .with_setup_timeout(Some(Duration::from_secs(300)));
        let large = Channel::connect(backend, &config, &large_options).map_err(failed)?;
        let small = small_plan.map(|(own, request, reply)| {
            let coordinator = config
                .coordinator()
                .ok_or_else(|| failed("no coordinator"))?;
            let (host, port) = coordinator
                .rsplit_once(':')
                .ok_or_else(|| failed("a coordinator's port"))?;
            let port = port
                .parse::<u16>()
                .map_err(failed)?
                .checked_add(1)
                .ok_or_else(|| failed("a port too high"))?;
            let config = config.clone().with_coordinator(format!("{host}:{port}"));
            let (channel, mode) = small(backend, &config, own, request)?;
            Ok::<_, Error>((
                Small {
                    channel,
                    request,
                    reply,
                },
                mode,
            ))
        });
        let (small, mode) = match small.transpose()? {
            Some((small, mode)) => (Some(small), mode),
            None => (None, alone()?),
        };
        let channels = Channels { large, small };
        Ok(Self {
            channels: Arc::new(channels),
            mode: Arc::new(mode),
            spare: Arc::default(),
            serving: Mutex::default(),
            stopped: RwLock::new(false),
        })
    }

    /// Closes both channels, the small one first, once nothing else uses them.
    pub fn close(self, until: Option<Instant>) -> Result<()> {
        self.mode.ended();
        let channels =
            Arc::into_inner(self.channels).ok_or_else(|| failed("the link is still used"))?;
        if let Some(small) = channels.small {
            small.channel.close(until).map_err(failed)?;
        }
        channels.large.close(until).map_err(failed)
    }

    /// Keeps the link from being stopped while it is held, as a request is posted. Fails once it is stopped.
    fn open(&self) -> Result<RwLockReadGuard<'_, bool>> {
        let stopped = self.stopped.read().unwrap_or_else(PoisonError::into_inner);
        if *stopped {
            return Err(Error::Lost("the link was stopped".into()));
        }
        Ok(stopped)
    }

    /// Whether a request of `request` bytes, whose reply has `reply`, goes on the small channel: if a slot holds the request and
    /// two the reply.
    fn small(&self, request: usize, reply: usize) -> bool {
        let Some(small) = &self.channels.small else {
            return false;
        };
        let fits = request <= small.request && reply <= 2 * small.reply;
        // Replies of two slots couldn't land, so they are what the small channel's landings move to the large one.
        if fits && reply > small.reply && !self.mode.copies_on_small() {
            self.mode.moved();
        }
        fits && self.mode.copies_on_small()
    }
}

/// A request on its way: the channel it went on, and its ticket there.
#[derive(Debug)]
pub struct Ticket {
    small: bool,
    ticket: jaccl_rs::Ticket,
}

impl<L: JacclLink + 'static, Z: Mode<L>> Requests for Link<L, Z> {
    type Ticket = Ticket;

    fn submit(
        &self,
        tag: u64,
        request: &[u8],
        reply: usize,
        until: Option<Instant>,
    ) -> Result<Ticket> {
        let _open = self.open()?;
        let small = self.small(request.len(), reply);
        let channels = &self.channels;
        let ticket =
            (channels.get(small).submit(tag, request, until)).map_err(|e| channels.fault(e))?;
        Ok(Ticket { small, ticket })
    }

    fn wait(&self, ticket: Ticket, into: &mut [u8], until: Option<Instant>) -> Result<usize> {
        let channels = &self.channels;
        let channel = channels.get(ticket.small);
        let mut reason = Vec::new();
        let got = match channel.wait(ticket.ticket, into, until) {
            Ok(got) if got.tag == FAILED => {
                reason.extend_from_slice(&into[..got.len]);
                got
            }
            // Too long for `into`, and still queued: a failure's reason, or a reply of another length.
            Err(jaccl_rs::Error::Truncated { needed }) => {
                reason.resize(needed, 0);
                (channel.wait(ticket.ticket, &mut reason, until)).map_err(|e| channels.fault(e))?
            }
            got => got.map_err(|e| channels.fault(e))?,
        };
        match got.tag {
            FAILED => Err(Error::Backend(
                String::from_utf8_lossy(&reason).into_owned(),
            )),
            _ if !reason.is_empty() => Err(Error::Shape(format!(
                "a reply of {} bytes into {}",
                got.len,
                into.len()
            ))),
            _ => Ok(got.len),
        }
    }

    /// Tells the peer on both channels, so that it serves what came before on either. Waits for requests that are being posted.
    fn stop(&self) -> Result<()> {
        let stopped = mem::replace(
            &mut *self.stopped.write().unwrap_or_else(PoisonError::into_inner),
            true,
        );
        if stopped {
            return Ok(());
        }
        let until = Some(Instant::now() + PATIENCE);
        let stopped = self
            .channels
            .all()
            .map(|channel| channel.send(STOP, &[0], until).map_err(failed));
        stopped.fold(Ok(()), Result::and)
    }
}

/// A request that was served, until it is answered. Dropped unanswered, it fails at the peer.
pub struct Request<L: JacclLink + 'static> {
    channels: Arc<Channels<L>>,
    spare: Arc<Mutex<Vec<u8>>>,
    small: bool,
    id: Option<RequestId>,
    tag: u64,
    len: usize,
    bytes: Vec<u8>,
    /// Its bytes where they landed, if they were claimed there.
    landed: Option<Arc<InSlot<L>>>,
}

impl<L: JacclLink + 'static> Request<L> {
    /// Answers with `tag` and `payload`, once.
    fn answer(mut self, tag: u64, payload: &[u8]) -> Result<()> {
        let id = self
            .id
            .take()
            .ok_or_else(|| failed("an answer to a message that isn't a request"))?;
        let until = Some(Instant::now() + PATIENCE);
        let channels = &self.channels;
        (channels.get(self.small).reply(id, tag, payload, until)).map_err(|e| channels.fault(e))
    }
}

impl<L: JacclLink + 'static> Drop for Request<L> {
    fn drop(&mut self) {
        if let Some(id) = self.id.take() {
            let until = Some(Instant::now() + PATIENCE);
            let channels = &self.channels;
            let replied =
                channels
                    .get(self.small)
                    .reply(id, FAILED, b"a request that was dropped", until);
            drop(replied.map_err(|e| channels.fault(e)));
        }
        // The larger of the two is kept for the next request.
        let mut spare = self.spare.lock().unwrap_or_else(PoisonError::into_inner);
        if spare.len() < self.bytes.len() {
            *spare = mem::take(&mut self.bytes);
        }
    }
}

impl<L: JacclLink + 'static> rheon_transport::Request for Request<L> {
    fn tag(&self) -> u64 {
        self.tag
    }

    fn bytes(&self) -> &[u8] {
        match &self.landed {
            Some(landed) => landed.bytes(),
            None => &self.bytes[..self.len],
        }
    }
}

/// Whether to wait for a channel's next message, and until when.
#[derive(Clone, Copy)]
enum Wait {
    Not,
    Until(Option<Instant>),
}

/// Of a channel's next message: one that came, copied or where it landed, or nothing yet.
enum Next<L: JacclLink> {
    Came(jaccl_rs::Incoming),
    Landed(jaccl_rs::Lease<L>),
    Nothing,
}

impl<L: JacclLink + 'static> Channels<L> {
    /// Claims the next message of the small channel where it landed.
    fn claim_lease(&self, wait: Wait) -> Result<Next<L>> {
        let channel = self.get(true);
        let got = match wait {
            Wait::Until(until) => channel.serve_lease(until),
            Wait::Not => channel.try_serve_lease(),
        };
        match got {
            Ok(lease) => Ok(Next::Landed(lease)),
            Err(jaccl_rs::Error::WouldBlock) => Ok(Next::Nothing),
            Err(error) => Err(self.fault(error)),
        }
    }

    /// Claims the next message of the small channel or the large one into `bytes`, growing it if the message needs more.
    fn claim(&self, small: bool, bytes: &mut Vec<u8>, wait: Wait) -> Result<Next<L>> {
        let channel = self.get(small);
        loop {
            let got = match wait {
                Wait::Until(until) => channel.serve(bytes, until),
                Wait::Not => channel.try_serve(bytes),
            };
            match got {
                Ok(incoming) => return Ok(Next::Came(incoming)),
                Err(jaccl_rs::Error::WouldBlock) => return Ok(Next::Nothing),
                Err(jaccl_rs::Error::Truncated { needed }) => bytes.resize(needed, 0),
                Err(error) => return Err(self.fault(error)),
            }
        }
    }
}

impl<L: JacclLink + 'static, Z: Mode<L>> Serves for Link<L, Z> {
    type Request = Request<L>;

    /// Each channel in turn, the one after the last that had something first, spinning, then yielding. `None` once the peer has
    /// stopped on every channel.
    fn next(&self, until: Option<Instant>) -> Result<Option<Request<L>>> {
        let count = self.channels.count();
        let mut bytes = mem::take(&mut *self.spare.lock().unwrap_or_else(PoisonError::into_inner));
        let mut serving = self.serving.lock().unwrap_or_else(PoisonError::into_inner);
        let Serving { turn, stopped } = &mut *serving;
        stopped.resize(count, false);
        let mut idle = 0_u32;
        loop {
            let open = stopped.iter().filter(|&&stopped| !stopped).count();
            if open == 0 {
                return Ok(None);
            }
            // One channel left: wait on it.
            let wait = if open == 1 {
                Wait::Until(until)
            } else {
                Wait::Not
            };
            let mut came = None;
            for at in (0..count).map(|i| (*turn + i) % count) {
                if stopped[at] {
                    continue;
                }
                let next = if at > 0 && self.mode.leases() {
                    self.channels.claim_lease(wait)?
                } else {
                    self.channels.claim(at > 0, &mut bytes, wait)?
                };
                if !matches!(next, Next::Nothing) {
                    came = Some((at, next));
                    break;
                }
            }
            let Some((at, incoming)) = came else {
                if until.is_some_and(|until| Instant::now() >= until) {
                    return Err(failed("no request came in time"));
                }
                idle += 1;
                if idle.is_multiple_of(1024) {
                    thread::yield_now();
                } else {
                    std::hint::spin_loop();
                }
                continue;
            };
            idle = 0;
            *turn = at + 1;
            let (id, tag, len, landed) = match incoming {
                Next::Came(incoming) => (incoming.request, incoming.tag, incoming.len, None),
                Next::Landed(lease) => (lease.request(), lease.tag(), 0, Some(InSlot::new(lease))),
                Next::Nothing => continue,
            };
            if id.is_none() && tag == STOP {
                stopped[at] = true;
                continue;
            }
            return Ok(Some(Request {
                channels: Arc::clone(&self.channels),
                spare: Arc::clone(&self.spare),
                small: at > 0,
                id,
                tag,
                len,
                bytes,
                landed,
            }));
        }
    }

    fn reply(&self, request: Request<L>, reply: &[u8]) -> Result<()> {
        request.answer(ANSWERED, reply)
    }

    fn fail(&self, request: Request<L>, why: &str) -> Result<()> {
        request.answer(FAILED, why.as_bytes())
    }
}

/// Both ends of a link in one process, on jaccl-rs's in-process transport: the end that asks first.
#[cfg(feature = "fake")]
pub fn in_process(
    slots: Slots,
) -> Result<(
    Link<jaccl_rs::fake::FakeLink>,
    Link<jaccl_rs::fake::FakeLink>,
)> {
    pair(move |backend, config, asks| Link::connect_on(backend, config, slots, asks))
}

/// The same, each end's small channel without copies, in pinned memory of its backend's: the end that asks first.
#[cfg(feature = "fake")]
#[expect(clippy::type_complexity, reason = "both ends")]
pub fn in_process_zero_copy<P: Pins>(
    slots: Slots,
    [asking, serving]: [Arc<P>; 2],
) -> Result<(
    Link<jaccl_rs::fake::FakeLink, Zero<P, jaccl_rs::fake::FakeLink>>,
    Link<jaccl_rs::fake::FakeLink, Zero<P, jaccl_rs::fake::FakeLink>>,
)> {
    pair(move |backend, config, asks| {
        let pins = if asks { &asking } else { &serving };
        Link::connect_zero_copy_on(backend, config, (slots, asks), pins)
    })
}

/// Both ends that `connect` makes, each on its own thread, on one in-process fabric: the end that asks first.
#[cfg(feature = "fake")]
fn pair<T: Send + 'static>(
    connect: impl Fn(&mut jaccl_rs::fake::FakeBackend, &Config, bool) -> Result<T>
    + Clone
    + Send
    + 'static,
) -> Result<(T, T)> {
    use std::{env, fs::File, net::TcpListener};

    const DEVICES: &str = r#"[[null, "rdma_en0"], ["rdma_en0", null]]"#;
    // The ports are found free here and bound later by the ends' setup. Until both ends are set up, every other process making a
    // pair waits on this lock, so none finds the same ports in between and sets up with the wrong peer.
    let lock =
        File::create(env::temp_dir().join("rheon-transport-jaccl-pairs.lock")).map_err(failed)?;
    lock.lock().map_err(failed)?;
    // A coordinator's port whose next one is free too, for the small channel.
    let addr = loop {
        let first = TcpListener::bind("127.0.0.1:0").map_err(failed)?;
        let port = first.local_addr().map_err(failed)?.port();
        if port < u16::MAX && TcpListener::bind(("127.0.0.1", port + 1)).is_ok() {
            break format!("127.0.0.1:{port}");
        }
    };
    let fabric = Arc::new(jaccl_rs::fake::Fabric::default());
    let ends = (0..2).map(|rank| {
        let (fabric, addr, connect) = (Arc::clone(&fabric), addr.clone(), connect.clone());
        thread::spawn(move || {
            let devices = Config::parse_devices(DEVICES).map_err(failed)?;
            let config = Config::new(rank, devices)
                .map_err(failed)?
                .with_coordinator(addr);
            connect(&mut fabric.backend(), &config, rank == 0)
        })
    });
    let ends: Vec<_> = ends.collect();
    let mut ends = ends
        .into_iter()
        .map(|end| end.join().map_err(|_| failed("a link's setup panicked"))?);
    let (asks, serves) = (ends.next(), ends.next());
    drop(lock);
    Ok((
        asks.ok_or_else(|| failed("no end"))??,
        serves.ok_or_else(|| failed("no end"))??,
    ))
}

#[cfg(all(test, feature = "fake"))]
mod tests {
    use std::{
        assert_matches,
        sync::{Barrier, mpsc},
    };

    use jaccl_rs::fake::FakeLink;
    use rheon_transport::{Lands as _, Lengths, Request as _};

    use super::*;

    /// Both ends, with large slots of 2 frames and small ones of 1.
    fn pair() -> (Link<FakeLink>, Link<FakeLink>) {
        let slots = Slots {
            large: 2,
            small: Some([1, 1]),
        };
        in_process(slots).unwrap()
    }

    #[test]
    fn requests_go_on_the_channel_that_fits_them_and_get_their_replies() {
        let (asks, serves) = pair();
        let (short, long) = (vec![7; 100], vec![9; 20_000]);
        let a = asks.submit(1, &short, 50, None).unwrap();
        let b = asks.submit(2, &long, 30_000, None).unwrap();
        assert_eq!((a.small, b.small), (true, false));
        let serving = thread::spawn(move || {
            for _ in 0..2 {
                let request = serves.next(None).unwrap().unwrap();
                let reply = vec![u8::try_from(request.tag()).unwrap(); request.bytes().len() / 2];
                assert!(request.bytes().iter().all(|&b| b == request.bytes()[0]));
                serves.reply(request, &reply).unwrap();
            }
            serves
        });
        let mut into = vec![0; 30_000];
        assert_eq!(asks.wait(a, &mut into, None).unwrap(), 50);
        assert!(into[..50].iter().all(|&b| b == 1));
        assert_eq!(asks.wait(b, &mut into, None).unwrap(), 10_000);
        assert!(into[..10_000].iter().all(|&b| b == 2));
        drop(serving.join().unwrap());
    }

    /// A rank that gives up may stop a link that was stopped already, whose other end has gone meanwhile.
    #[test]
    fn stopping_again_does_nothing() {
        let (asks, serves) = pair();
        asks.stop().unwrap();
        let began = Instant::now();
        assert!(serves.next(None).unwrap().is_none());
        asks.stop().unwrap();
        // Nor does it take a request, on either channel.
        for bytes in [100, 20_000] {
            let late = asks.submit(1, &vec![0; bytes], 1, None);
            assert_matches!(late.map(drop), Err(Error::Lost(_)));
        }
        // Nothing more came on either channel.
        for small in [false, true] {
            let Ok(Next::Nothing) = serves.channels.claim(small, &mut Vec::new(), Wait::Not) else {
                panic!("another message came, small {small}");
            };
        }
        drop(serves);
        asks.stop().unwrap();
        assert!(began.elapsed() < PATIENCE / 2);
    }

    /// However a stop and requests fall together, each request that was sent has its ticket and is answered, and each other is refused:
    /// copied or landing.
    #[test]
    fn a_stop_loses_no_request_that_was_sent() {
        let soon = || Some(Instant::now() + Duration::from_secs(10));
        let pins = Arc::new(rheon_backend_cpu::Backend::new());
        let slots = Slots {
            large: 2,
            small: Some([1, 1]),
        };
        let lengths = Lengths {
            request: 16,
            reply: 32,
            value: 4,
        };
        for round in 0..3 {
            let (asks, serves) =
                in_process_zero_copy(slots, [Arc::clone(&pins), Arc::clone(&pins)]).unwrap();
            let (asks, go) = (&asks, &Barrier::new(3));
            let (sent, answered) = thread::scope(|scope| {
                let serving = scope.spawn(move || {
                    let mut answered = 0;
                    while let Some(request) = serves.next(soon()).unwrap() {
                        let reply = vec![1; 2 * request.bytes().len()];
                        serves.reply(request, &reply).unwrap();
                        answered += 1;
                    }
                    answered
                });
                let copied = scope.spawn(move || {
                    go.wait();
                    let mut sent = 0;
                    while let Ok(ticket) = asks.submit(1, &[1; 16], 32, soon()) {
                        asks.wait(ticket, &mut [0; 32], soon()).unwrap();
                        sent += 1;
                    }
                    sent
                });
                let landing = scope.spawn(move || {
                    go.wait();
                    let mut sent = 0;
                    let pack = |into: &mut [u8]| {
                        into.fill(1);
                        Ok(())
                    };
                    while let Ok(landing) = asks.submit_landing(2, lengths, pack, soon()) {
                        let Some((landing, placed)) = landing else {
                            continue;
                        };
                        asks.wait_landed(landing, soon()).unwrap();
                        drop(placed);
                        sent += 1;
                    }
                    sent
                });
                go.wait();
                thread::sleep(Duration::from_micros(200 * round));
                asks.stop().unwrap();
                let sent: usize = copied.join().unwrap() + landing.join().unwrap();
                (sent, serving.join().unwrap())
            });
            assert_eq!(sent, answered, "round {round}");
        }
    }

    #[test]
    fn a_failure_carries_its_reason_and_a_dropped_request_fails() {
        let (asks, serves) = pair();
        let [a, b] = [1, 2].map(|tag| asks.submit(tag, &[1], 4, None).unwrap());
        let why = "x".repeat(5_000);
        let serving = thread::spawn({
            let why = why.clone();
            move || {
                let first = serves.next(None).unwrap().unwrap();
                serves.fail(first, &why).unwrap();
                drop(serves.next(None).unwrap().unwrap());
                serves
            }
        });
        // A reason longer than the reply's room still comes whole.
        let mut into = [0; 4];
        assert_matches!(asks.wait(a, &mut into, None), Err(Error::Backend(reason)) if reason == why);
        assert_matches!(asks.wait(b, &mut into, None), Err(Error::Backend(_)));
        drop(serving.join().unwrap());
    }

    #[test]
    fn a_peer_gone_is_lost_on_both_channels() {
        let (asks, serves) = pair();
        drop(serves);
        // Waits without a deadline, so that only the peer's going can end them; a watchdog bounds the test.
        let (done, results) = mpsc::channel();
        thread::spawn(move || {
            let mut into = vec![0; 30_000];
            for request in [vec![1; 100], vec![2; 20_000]] {
                let waited = (asks.submit(1, &request, 50, None))
                    .and_then(|ticket| asks.wait(ticket, &mut into, None));
                done.send(waited).unwrap();
            }
        });
        for _ in 0..2 {
            let waited = results
                .recv_timeout(Duration::from_secs(10))
                .expect("a wait that didn't end");
            assert_matches!(&waited, Err(error) if error.is_lost(), "{waited:?}");
        }
    }

    #[test]
    fn a_stop_comes_after_what_was_sent_on_either_channel() {
        let (asks, serves) = pair();
        let ticket = asks.submit(3, &[5; 10], 10, None).unwrap();
        asks.stop().unwrap();
        let serving = thread::spawn(move || {
            let request = serves.next(None).unwrap().unwrap();
            assert_eq!(request.tag(), 3);
            serves.reply(request, &[6; 10]).unwrap();
            assert!(serves.next(None).unwrap().is_none());
            serves
        });
        assert_eq!(asks.wait(ticket, &mut [0; 10], None).unwrap(), 10);
        drop(serving.join().unwrap());
    }

    #[test]
    fn a_channel_that_stops_stops_the_other_one_too() {
        let (asks, serves) = pair();
        let small = asks.submit(1, &[1], 4, None).unwrap();
        let large = asks.submit(2, &vec![2; 20_000], 4, None).unwrap();
        assert!(small.small && !large.small);
        // Nothing answers: the small channel's wait times out, which stops it for good.
        let soon = Some(Instant::now() + Duration::from_millis(50));
        assert_matches!(asks.wait(small, &mut [0; 4], soon), Err(Error::Lost(_)));
        // A wait without a deadline on the other fails rather than waits.
        assert_matches!(asks.wait(large, &mut [0; 4], None), Err(Error::Lost(_)));
        drop(serves);
    }
}
