//! A link between two ranks on two hosts, over `jaccl-rs` channels: one for everything, and one with small slots for the requests
//! of decoded rows and their replies, if it is asked for. Both are set up in the same order on both hosts.
//!
//! Requests and replies are copied once each way: into a channel's send slots, and out of its receive slots. A link without copies
//! on its small channel ([`Link::connect_zero_copy`]) sends its requests from registered memory, its replies land in pinned memory
//! where the device reads them, and the end that serves reads its requests where they landed. On Unix, as `jaccl-rs` is.

#![cfg(unix)]
// Only where memory is given to jaccl-rs and parts of it are cut (`zero`), and where a thread's CPUs are set (`affinity`, on Linux).
#![deny(unsafe_code)]

#[cfg(target_os = "linux")]
#[allow(unsafe_code, reason = "a thread's CPUs, set and read through libc")]
pub mod affinity;
pub mod builder;
mod connecting;
mod network;
mod routed;
#[allow(
    unsafe_code,
    reason = "memory given to jaccl-rs, and parts of it as buffers"
)]
mod zero;

#[cfg(feature = "fake")]
use std::{env, fs::File, net::TcpListener};
use std::{
    mem,
    sync::{
        Arc, Mutex, OnceLock, PoisonError, RwLock, RwLockReadGuard, TryLockError,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

pub use connecting::{Over, PairControl, Returned, SetControl, SetUpError};
use jaccl_rs::{Backend, Channel, ChannelOptions, Link as JacclLink, RequestId, ZeroCopy};
pub use jaccl_rs::{Config, RdmaBackend, RdmaLink, RoutedLink};
pub use network::{JacclPair, JacclPairCopied, PairError, Rdma, RdmaError};
use rheon_core::{Error, Pins, Result, TransportError, error::Cause};
use rheon_transport::{Requests, Serves, once_free};
pub use routed::{
    JacclRouted, Measured, Measuring, Peer, PeerLink, PeerTimes, RouteConfigError, Routed,
    RoutedError, Set,
};
#[cfg(feature = "fake")]
pub use routed::{in_process_ranks, in_process_routed};
pub use zero::{
    ARENA_SLOTS, Copies, Counts, InSlot, Landing, LandingError, Mode, On, ReplyHold, Zero,
};

/// Bytes of a frame, which slots are made of.
const FRAME: usize = 4096;
/// Bytes of a channel's header in each slot.
const SLOT_HEADER: usize = 64;
/// Receive slots of each channel of a link between two ranks: 31 slots of up to 33 frames fit the provider's 1,023 frames of posted
/// receives.
const SLOTS: usize = 31;
/// The largest message either end receives.
const LARGEST: usize = 256 << 20;
/// Requests under way on a channel at the same time.
const UNDER_WAY: usize = 4;
/// How long setting a link or a set up may take, by default.
const SETUP: Duration = Duration::from_secs(300);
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

/// What a link between two hosts has unless it is told otherwise.
impl Default for Slots {
    fn default() -> Self {
        Self {
            large: 33,
            small: Some([5, 9]),
        }
    }
}

/// Lets `$link`, whose field `slots` has its [`Slots`], be told how they are cut.
macro_rules! cut_into_slots {
    ($($link:ty),+) => {$(
        impl $link {
            /// Cuts the channel for everything into slots of `frames` frames of 4 KiB, both ways; 33 unless set, which is the most that fit.
            #[must_use]
            pub const fn with_large_frames(mut self, frames: usize) -> Self {
                self.slots.large = frames;
                self
            }

            /// Cuts the small channel into slots of `request` frames of 4 KiB for requests, and of `reply` for replies; 5 and 9 unless set.
            #[must_use]
            pub const fn with_small_frames(mut self, request: usize, reply: usize) -> Self {
                self.slots.small = Some([request, reply]);
                self
            }

            /// Has no small channel: everything goes over the one for everything.
            #[must_use]
            pub const fn without_small_link(mut self) -> Self {
                self.slots.small = None;
                self
            }

            /// Cuts its channels as `slots` say.
            #[must_use]
            pub const fn with_slots(mut self, slots: Slots) -> Self {
                self.slots = slots;
                self
            }

            /// How its channels are cut.
            pub const fn slots(&self) -> Slots {
                self.slots
            }
        }
    )+};
}
use cut_into_slots;

/// What holds a link's channel for everything: the link alone ([`Own`]), or a set of channels that it shares with links to other ranks
/// ([`Peer`]).
pub trait Holds<L: JacclLink>: Send + Sync + 'static {
    /// The channel.
    fn channel(&self) -> &Channel<L>;

    /// Gives the channel back, and the link's `small` one if it has one, by `until` if given: closes them, the small one first, or leaves
    /// that to what the link shares them with.
    fn close(self, small: Option<Channel<L>>, until: Option<Instant>) -> Result<()>;

    /// Fails the channel, and everything that shares its fate, for `why`.
    fn abort(&self, why: &str);

    /// Fails what shares the channel's fate with this link, for `why`, when the link is dropped before it closed: nothing, by default, as
    /// a channel of its own fails its peer's waits when it goes.
    fn give_up(&self, why: &str) {
        let _ = why;
    }
}

/// A channel that a link holds alone.
pub struct Own<L: JacclLink>(Channel<L>);

impl<L: JacclLink + 'static> Holds<L> for Own<L> {
    fn channel(&self) -> &Channel<L> {
        &self.0
    }

    fn close(self, small: Option<Channel<L>>, until: Option<Instant>) -> Result<()> {
        if let Some(small) = small {
            small.close(until).map_err(lost)?;
        }
        self.0.close(until).map_err(lost)
    }

    fn abort(&self, why: &str) {
        self.0.abort_handle().abort(why);
    }
}

/// The small channel, and the most of a request and of a reply that one of its slots holds.
struct Small<L: JacclLink> {
    channel: Channel<L>,
    request: usize,
    reply: usize,
}

struct Channels<L: JacclLink, H = Own<L>> {
    large: H,
    small: Option<Small<L>>,
    /// What the link has carried, on either channel.
    traffic: Arc<Traffic>,
    /// The first failure that was seen of either, which both have ended for.
    failed: OnceLock<Arc<jaccl_rs::Error>>,
}

impl<L: JacclLink + 'static, H: Holds<L>> Channels<L, H> {
    /// Each channel; the large one first.
    fn all(&self) -> impl Iterator<Item = &Channel<L>> {
        [self.large.channel()]
            .into_iter()
            .chain(self.small.as_ref().map(|small| &small.channel))
    }

    /// How many there are.
    const fn count(&self) -> usize {
        1 + self.small.is_some() as usize
    }

    /// What `error` comes to: if a channel has stopped, the link's first failure, as permanent loss, every channel having been stopped for it.
    /// A ticket on the other then fails rather than waits, and the link can't be used again.
    fn fault(&self, error: jaccl_rs::Error) -> Error {
        // Also if its peer closed one, which only something done on it since makes a failure.
        if self.all().any(|channel| channel.check().is_err()) {
            return self.stopped_by(error);
        }
        // Idle serving and posts rejected before acceptance leave the channel usable.
        match error {
            jaccl_rs::Error::TimedOut(_) => TransportError::Deadline(Cause::new(error)).into(),
            _ => Error::backend(error),
        }
    }

    /// Stops every channel, and what shares their fate, so that every wait on them ends, for `reason`, unless one has failed already: then
    /// for that.
    fn abort(&self, reason: &str) {
        if self.failed().is_none() {
            self.end(jaccl_rs::Error::Aborted(reason.to_owned()));
        }
    }

    /// Stops every channel for `error`, unless one has failed already, and gives the link's first failure.
    fn stopped_by(&self, error: jaccl_rs::Error) -> Error {
        loss(self.failed().unwrap_or_else(|| self.end(error)))
    }

    /// The link's first failure, if a channel has failed. One that its peer closed hasn't.
    fn failed(&self) -> Option<&Arc<jaccl_rs::Error>> {
        self.failed.get().or_else(|| {
            let error = self.all().find_map(|channel| match channel.check() {
                Ok(()) | Err(jaccl_rs::Error::Closed(_)) => None,
                Err(error) => Some(error),
            })?;
            Some(self.end(error))
        })
    }

    /// Stops every channel for `error`, unless something else was first, and gives what was.
    fn end(&self, error: jaccl_rs::Error) -> &Arc<jaccl_rs::Error> {
        let first = self.failed.get_or_init(|| Arc::new(error));
        let reason = first.to_string();
        self.large.abort(&reason);
        if let Some(small) = &self.small {
            small.channel.abort_handle().abort(&reason);
        }
        first
    }

    /// Answers request `id` that came on the small channel if `small`, with `tag` and `payload`, counting it.
    fn answer(&self, small: bool, id: RequestId, tag: u64, payload: &[u8]) -> Result<()> {
        let until = Some(Instant::now() + PATIENCE);
        (self.get(small).reply(id, tag, payload, until)).map_err(|e| self.fault(e))?;
        Traffic::count(&self.traffic.answered, 1);
        Traffic::count(&self.traffic.sent, payload.len());
        Ok(())
    }

    fn get(&self, small: bool) -> &Channel<L> {
        match (&self.small, small) {
            (Some(s), true) => &s.channel,
            _ => self.large.channel(),
        }
    }
}

/// One end of a link to another rank. The rank that routes sends requests on it; the other serves them. `Z` is what its small
/// channel keeps: [`Copies`], or [`Zero`] for messages without copies. `H` holds its channel for everything: the link alone ([`Own`]),
/// or a routed set shared with links to other ranks ([`Peer`]).
pub struct Link<L: JacclLink + 'static = RdmaLink, Z: Mode<L> = Copies, H: Holds<L> = Own<L>> {
    channels: Arc<Channels<L, H>>,
    mode: Arc<Z>,
    /// What a served request is copied into, kept for the next once it is answered.
    spare: Arc<Mutex<Vec<u8>>>,
    /// Of the serving end: the channel to look at first, and those the peer has stopped.
    serving: Mutex<Serving>,
    /// Whether it is being stopped: no request is posted from then on.
    stopping: AtomicBool,
    /// Whether it was stopped: held, shared, while a request is posted, so that each one posted goes before the peer is told.
    stopped: RwLock<bool>,
    /// Whether it was closed, rather than dropped.
    closed: bool,
}

/// What a link has carried so far, at either end.
#[derive(Debug, Default)]
pub struct Traffic {
    /// Requests sent.
    pub requests: AtomicU64,
    /// Replies with an answer that were waited for.
    pub replies: AtomicU64,
    /// Requests that failed at the peer, waited for.
    pub failures: AtomicU64,
    /// Requests served and answered, with a reply or a failure.
    pub answered: AtomicU64,
    /// Bytes of requests and answers sent.
    pub sent: AtomicU64,
    /// Bytes of requests served and replies waited for.
    pub received: AtomicU64,
}

impl Traffic {
    fn count(counter: &AtomicU64, by: usize) {
        counter.fetch_add(by as u64, Ordering::Relaxed);
    }
}

#[derive(Default)]
struct Serving {
    turn: usize,
    stopped: Vec<bool>,
}

/// Channel setup, message and shutdown failures.
#[derive(Debug, thiserror::Error)]
pub enum ChannelError {
    /// The frame count cannot form a usable slot.
    #[error("slots of {0} frames")]
    Slots(usize),
    /// A second channel needs a coordinator.
    #[error("no coordinator")]
    MissingCoordinator,
    /// The coordinator needs a second usable port.
    #[error("no secondary coordinator port")]
    CoordinatorPort,
    /// An outstanding request prevented closing.
    #[error("a link still used when it was to close")]
    Held,
    /// A request was still being posted at shutdown.
    #[error("requests still posting when the link was to stop")]
    Posting,
    /// No channel had a request before the deadline.
    #[error("no request came in time")]
    Idle,
    /// The incoming message cannot be answered.
    #[error("an answer to a message that isn't a request")]
    NotRequest,
    /// The reply exceeded the supplied buffer.
    #[error("a reply of {bytes} bytes into {room}")]
    ReplySize {
        /// Bytes received.
        bytes: usize,
        /// Bytes available.
        room: usize,
    },
    /// One endpoint was absent.
    #[error("a missing link endpoint")]
    MissingEnd,
    /// A setup thread panicked.
    #[error("a rank's setup panicked")]
    SetupPanic,
}

/// A failed required channel invalidates all outstanding tickets.
fn lost(error: jaccl_rs::Error) -> Error {
    match error {
        jaccl_rs::Error::TimedOut(_) => TransportError::DeadlineLost(Cause::new(error)).into(),
        _ => Error::link_lost(error),
    }
}

/// As [`lost`], of a failure that is kept.
fn loss(error: &Arc<jaccl_rs::Error>) -> Error {
    match **error {
        jaccl_rs::Error::TimedOut(_) => {
            TransportError::DeadlineLost(Cause::new(Arc::clone(error))).into()
        }
        _ => Error::link_lost(Arc::clone(error)),
    }
}

/// Bytes of slots of `frames` frames, if that many fit.
fn slot_bytes(frames: usize) -> Result<usize> {
    frames
        .checked_mul(FRAME)
        .ok_or_else(|| Error::contract(ChannelError::Slots(frames)))
}

/// A channel's options for `slots` receive slots of `frames` frames.
fn options(frames: usize, slots: usize) -> Result<ChannelOptions> {
    Ok(ChannelOptions {
        max_recv_payload: LARGEST,
        recv_slot_bytes: Some(slot_bytes(frames)?),
        recv_slots: slots,
        inbox: 4,
        send_slots: slots,
        max_outstanding: UNDER_WAY,
    })
}

impl Link<RdmaLink> {
    /// Both channels over Thunderbolt RDMA, as JACCL's environment says (`JACCL_RANK`, `JACCL_IBV_DEVICES`,
    /// `JACCL_COORDINATOR`). The small one is set up through the coordinator's next port. `asks` says whether this end sends
    /// requests: it receives replies in the small channel's reply slots.
    pub fn connect(slots: Slots, asks: bool) -> Result<Self> {
        let config = Config::from_env().map_err(Error::backend)?;
        Self::connect_on(
            &mut RdmaBackend::new().map_err(Error::backend)?,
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
        let config = Config::from_env().map_err(Error::backend)?;
        let backend = &mut RdmaBackend::new().map_err(Error::backend)?;
        Self::connect_zero_copy_on(backend, &config, (slots, asks), pins)
    }
}

/// Which of a link's channels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Which {
    /// The one for everything, which is set up first.
    Large,
    /// The small one.
    Small,
}

impl Which {
    /// Its name, the same at both ends.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Large => "large",
            Self::Small => "small",
        }
    }
}

/// What sets a link's channels up with the other end, one after another.
pub trait SetsUp<L: JacclLink> {
    /// What holds the large channel, and closes both.
    type Holds: Holds<L>;

    /// The large channel, held.
    fn hold(&self, large: Channel<L>) -> Self::Holds;

    /// The channel `which`, with this end's `options`, and without copies if `zero_copy` is given.
    fn channel(
        &mut self,
        which: Which,
        options: &ChannelOptions,
        zero_copy: Option<&ZeroCopy>,
    ) -> Result<Channel<L>>;
}

/// Sets them up through a coordinator: the small channel through its next port.
struct Coordinated<'a, B> {
    backend: &'a mut B,
    config: Config,
}

impl<'a, B: Backend> Coordinated<'a, B> {
    /// As `config` says, on `backend`.
    fn new(backend: &'a mut B, config: &Config) -> Self {
        let config = config.clone().with_setup_timeout(Some(SETUP));
        Self { backend, config }
    }
}

impl<B: Backend> SetsUp<B::Link> for Coordinated<'_, B>
where
    B::Link: 'static,
{
    type Holds = Own<B::Link>;

    fn hold(&self, large: Channel<B::Link>) -> Own<B::Link> {
        Own(large)
    }

    fn channel(
        &mut self,
        which: Which,
        options: &ChannelOptions,
        zero_copy: Option<&ZeroCopy>,
    ) -> Result<Channel<B::Link>> {
        let config = match which {
            Which::Large => self.config.clone(),
            Which::Small => {
                let next = next_port(&self.config)?;
                self.config.clone().with_coordinator(next)
            }
        };
        let channel = match zero_copy {
            None => Channel::connect(self.backend, &config, options),
            Some(mode) => Channel::connect_zero_copy(self.backend, &config, options, mode),
        };
        channel.map_err(Error::backend)
    }
}

/// The address of `config`'s coordinator, at the port after its own.
fn next_port(config: &Config) -> Result<String> {
    let coordinator = config
        .coordinator()
        .ok_or_else(|| Error::contract(ChannelError::MissingCoordinator))?;
    let (host, port) = coordinator
        .rsplit_once(':')
        .ok_or_else(|| Error::contract(ChannelError::CoordinatorPort))?;
    let port = port
        .parse::<u16>()
        .map_err(Error::backend)?
        .checked_add(1)
        .ok_or_else(|| Error::contract(ChannelError::CoordinatorPort))?;
    Ok(format!("{host}:{port}"))
}

impl<L: JacclLink + 'static, P: Pins> Link<L, Zero<P, L>> {
    /// As [`Link::connect_zero_copy`], on `backend`, as `config` says.
    pub fn connect_zero_copy_on<B: Backend<Link = L>>(
        backend: &mut B,
        config: &Config,
        (slots, asks): (Slots, bool),
        pins: &Arc<P>,
    ) -> Result<Self> {
        Self::set_up_zero_copy(&mut Coordinated::new(backend, config), (slots, asks), pins)
    }
}

impl<L: JacclLink + 'static, P: Pins, H: Holds<L>> Link<L, Zero<P, L>, H> {
    /// As [`Link::connect_zero_copy`], its channels set up by `sets_up`.
    pub fn set_up_zero_copy(
        sets_up: &mut impl SetsUp<L, Holds = H>,
        (slots, asks): (Slots, bool),
        pins: &Arc<P>,
    ) -> Result<Self> {
        // Without a small channel, every request copies.
        let alone = || Ok(Zero::none());
        Self::connect_with(
            sets_up,
            (slots, asks),
            alone,
            |sets_up, mut own, request| {
                own.recv_slots = ARENA_SLOTS;
                let slot = own
                    .recv_slot_bytes
                    .ok_or_else(|| Error::contract(ChannelError::Slots(0)))?;
                let (mode, arena) = zero::arena(&**pins, slot)?;
                let channel = sets_up.channel(Which::Small, &own, Some(&mode))?;
                let zero = Zero::new(pins, &channel, arena, (asks, request))?;
                Ok((channel, zero))
            },
        )
    }

    /// Bytes of the pinned memory that its small channel keeps.
    pub fn pinned(&self) -> usize {
        self.mode.pinned()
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
        Self::set_up(&mut Coordinated::new(backend, config), slots, asks)
    }
}

impl<L: JacclLink + 'static, H: Holds<L>> Link<L, Copies, H> {
    /// As [`Link::connect`], its channels set up by `sets_up`.
    pub fn set_up(
        sets_up: &mut impl SetsUp<L, Holds = H>,
        slots: Slots,
        asks: bool,
    ) -> Result<Self> {
        let alone = || Ok(Copies);
        Self::connect_with(sets_up, (slots, asks), alone, |sets_up, own, _| {
            Ok((sets_up.channel(Which::Small, &own, None)?, Copies))
        })
    }
}

impl<L: JacclLink + 'static, Z: Mode<L>, H: Holds<L>> Link<L, Z, H> {
    /// Both channels, set up by `sets_up`: the small one, if there is one, with `small`, given its options and the most of a request
    /// that a slot holds; else what `alone` gives.
    fn connect_with<S: SetsUp<L, Holds = H>>(
        sets_up: &mut S,
        (slots, asks): (Slots, bool),
        alone: impl FnOnce() -> Result<Z>,
        small: impl FnOnce(&mut S, ChannelOptions, usize) -> Result<(Channel<L>, Z)>,
    ) -> Result<Self> {
        // Every size is checked before either channel is opened, so that both ends fail at once.
        let fits = |frames: usize| -> Result<usize> {
            let bytes = slot_bytes(frames)?;
            bytes
                .checked_sub(SLOT_HEADER)
                .ok_or_else(|| Error::contract(ChannelError::Slots(frames)))
        };
        let large_options = options(slots.large, SLOTS)?;
        let small_plan = slots
            .small
            .map(|[request, reply]| {
                let own = if asks { reply } else { request };
                Ok::<_, Error>((options(own, SLOTS)?, fits(request)?, fits(reply)?))
            })
            .transpose()?;

        let large = sets_up.channel(Which::Large, &large_options, None)?;
        let (small, mode) = match small_plan {
            Some((own, request, reply)) => {
                // Aborted, not drained, as nobody is going to use it.
                let failed = |error: &Error| large.abort_handle().abort(&error.to_string());
                let (channel, mode) = small(sets_up, own, request).inspect_err(failed)?;
                let small = Small {
                    channel,
                    request,
                    reply,
                };
                (Some(small), mode)
            }
            None => (None, alone()?),
        };
        let channels = Channels {
            large: sets_up.hold(large),
            small,
            traffic: Arc::default(),
            failed: OnceLock::new(),
        };
        Ok(Self::over(channels, mode))
    }
}

impl<L: JacclLink + 'static, Z: Mode<L>, H: Holds<L>> Link<L, Z, H> {
    /// A link over `channels`, keeping `mode` on its small channel.
    fn over(channels: Channels<L, H>, mode: Z) -> Self {
        Self {
            channels: Arc::new(channels),
            mode: Arc::new(mode),
            spare: Arc::default(),
            serving: Mutex::default(),
            stopping: AtomicBool::new(false),
            stopped: RwLock::new(false),
            closed: false,
        }
    }

    /// What it has carried so far.
    pub fn traffic(&self) -> &Arc<Traffic> {
        &self.channels.traffic
    }

    /// Closes both channels, the small one first, once nothing else uses them (a request not yet answered), waiting until `until`
    /// if given; a channel held in a routed set is given back to it. A link still used then is aborted.
    pub fn close(mut self, until: Option<Instant>) -> Result<()> {
        self.mode.ended();
        self.closed = true;
        let channels = Arc::clone(&self.channels);
        drop(self);
        let channels = once_free(channels, until).map_err(|held| {
            held.abort(&ChannelError::Held.to_string());
            Error::from(TransportError::DeadlineLost(Cause::new(ChannelError::Held)))
        })?;
        let small = channels.small.map(|small| small.channel);
        channels.large.close(small, until)
    }

    /// Keeps the link from being stopped while it is held, as a request is posted. Fails once it is being stopped.
    fn open(&self) -> Result<RwLockReadGuard<'_, bool>> {
        if self.stopping.load(Ordering::Acquire) {
            return Err(TransportError::Stopped.into());
        }
        let stopped = self.stopped.read().unwrap_or_else(PoisonError::into_inner);
        if *stopped {
            return Err(TransportError::Stopped.into());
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

/// A link dropped before it was closed lets its holder know: a routed set is aborted, so no rank waits for it.
impl<L: JacclLink + 'static, Z: Mode<L>, H: Holds<L>> Drop for Link<L, Z, H> {
    fn drop(&mut self) {
        if !self.closed {
            self.channels
                .large
                .give_up("a link was dropped before it closed");
        }
    }
}

/// A request on its way: the channel it went on, and its ticket there.
#[derive(Debug)]
pub struct Ticket {
    small: bool,
    ticket: jaccl_rs::Ticket,
}

impl<L: JacclLink + 'static, Z: Mode<L>, H: Holds<L>> Requests for Link<L, Z, H> {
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
        Traffic::count(&channels.traffic.requests, 1);
        Traffic::count(&channels.traffic.sent, request.len());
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
        let traffic = &channels.traffic;
        Traffic::count(&traffic.received, got.len);
        match got.tag {
            FAILED => {
                Traffic::count(&traffic.failures, 1);
                Err(TransportError::Rejected(String::from_utf8_lossy(&reason).into_owned()).into())
            }
            _ if !reason.is_empty() => Err(Error::contract(ChannelError::ReplySize {
                bytes: got.len,
                room: into.len(),
            })),
            _ => {
                Traffic::count(&traffic.replies, 1);
                Ok(got.len)
            }
        }
    }

    /// Tells the peer on both channels, so that it serves what came before on either: refuses requests from now on, waits for those
    /// being posted, then tells it, all by `until`. A stop that can't be told in time aborts the link, so the peer doesn't wait for it.
    fn stop(&self, until: Option<Instant>) -> Result<()> {
        if self.stopping.swap(true, Ordering::AcqRel) {
            return Ok(());
        }
        let until = until.unwrap_or_else(|| Instant::now() + PATIENCE);
        let mut stopped = loop {
            match self.stopped.try_write() {
                Ok(stopped) => break stopped,
                Err(TryLockError::Poisoned(poisoned)) => break poisoned.into_inner(),
                Err(TryLockError::WouldBlock) if Instant::now() >= until => {
                    self.channels.abort(&ChannelError::Posting.to_string());
                    return Err(
                        TransportError::DeadlineLost(Cause::new(ChannelError::Posting)).into(),
                    );
                }
                Err(TryLockError::WouldBlock) => thread::yield_now(),
            }
        };
        *stopped = true;
        drop(stopped);
        for channel in self.channels.all() {
            (channel.send(STOP, &[0], Some(until))).map_err(|error| {
                self.channels.abort(&error.to_string());
                lost(error)
            })?;
        }
        Ok(())
    }

    fn abort(&self, why: &str) {
        self.channels.abort(why);
    }

    fn lost(&self) -> Option<Error> {
        self.channels.failed().map(loss)
    }
}

/// A request that was served, until it is answered. Dropped unanswered, it fails at the peer.
pub struct Request<L: JacclLink + 'static, H: Holds<L> = Own<L>> {
    channels: Arc<Channels<L, H>>,
    spare: Arc<Mutex<Vec<u8>>>,
    small: bool,
    id: Option<RequestId>,
    tag: u64,
    len: usize,
    bytes: Vec<u8>,
    /// Its bytes where they landed, if they were claimed there.
    landed: Option<Arc<InSlot<L>>>,
}

impl<L: JacclLink + 'static, H: Holds<L>> Request<L, H> {
    /// Answers with `tag` and `payload`, once.
    fn answer(mut self, tag: u64, payload: &[u8]) -> Result<()> {
        let id = self
            .id
            .take()
            .ok_or_else(|| Error::contract(ChannelError::NotRequest))?;
        self.channels.answer(self.small, id, tag, payload)
    }
}

impl<L: JacclLink + 'static, H: Holds<L>> Drop for Request<L, H> {
    fn drop(&mut self) {
        if let Some(id) = self.id.take() {
            drop(
                self.channels
                    .answer(self.small, id, FAILED, b"a request that was dropped"),
            );
        }
        // The larger of the two is kept for the next request.
        let mut spare = self.spare.lock().unwrap_or_else(PoisonError::into_inner);
        if spare.len() < self.bytes.len() {
            *spare = mem::take(&mut self.bytes);
        }
    }
}

impl<L: JacclLink + 'static, H: Holds<L>> rheon_transport::Request for Request<L, H> {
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

impl<L: JacclLink + 'static, H: Holds<L>> Channels<L, H> {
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

impl<L: JacclLink + 'static, Z: Mode<L>, H: Holds<L>> Serves for Link<L, Z, H> {
    type Request = Request<L, H>;

    /// Each channel in turn, the one after the last that had something first, spinning, then yielding. `None` once the peer has
    /// stopped on every channel.
    fn next(&self, until: Option<Instant>) -> Result<Option<Request<L, H>>> {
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
                    return Err(TransportError::Deadline(Cause::new(ChannelError::Idle)).into());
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
            let received = landed.as_ref().map_or(len, |landed| landed.bytes().len());
            Traffic::count(&self.channels.traffic.received, received);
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

    fn reply(&self, request: Request<L, H>, reply: &[u8]) -> Result<()> {
        request.answer(ANSWERED, reply)
    }

    fn fail(&self, request: Request<L, H>, why: &str) -> Result<()> {
        request.answer(FAILED, why.as_bytes())
    }

    fn abort(&self, why: &str) {
        self.channels.abort(why);
    }

    fn lost(&self) -> Option<Error> {
        self.channels.failed().map(loss)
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
    in_process_pair(move |backend, config, asks| Link::connect_on(backend, config, slots, asks))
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
    in_process_pair(move |backend, config, asks| {
        let pins = if asks { &asking } else { &serving };
        Link::connect_zero_copy_on(backend, config, (slots, asks), pins)
    })
}

/// Both ends that `connect` makes, each on its own thread, on one in-process fabric: the end that asks first.
#[cfg(feature = "fake")]
pub fn in_process_pair<T: Send + 'static>(
    connect: impl Fn(&mut jaccl_rs::fake::FakeBackend, &Config, bool) -> Result<T>
    + Clone
    + Send
    + 'static,
) -> Result<(T, T)> {
    let devices = vec![
        vec![vec![], vec!["rdma_en0".to_owned()]],
        vec![vec!["rdma_en0".to_owned()], vec![]],
    ];
    let fabric = Arc::new(jaccl_rs::fake::Fabric::default());
    let ends = on_fabric(&fabric, &devices, move |backend, config| {
        connect(backend, config, config.rank() == 0)
    })?;
    let mut ends = ends.into_iter();
    let (asks, serves) = (ends.next(), ends.next());
    Ok((
        asks.ok_or_else(|| Error::contract(ChannelError::MissingEnd))??,
        serves.ok_or_else(|| Error::contract(ChannelError::MissingEnd))??,
    ))
}

/// What `connect` makes on each rank of the graph that `devices` describe, each on its own thread, on `fabric`, in the ranks' order.
/// The coordinator is on loopback, and its next port is free too.
#[cfg(feature = "fake")]
fn on_fabric<T: Send + 'static, E: From<Error> + Send + 'static>(
    fabric: &Arc<jaccl_rs::fake::Fabric>,
    devices: &[Vec<Vec<String>>],
    connect: impl Fn(&mut jaccl_rs::fake::FakeBackend, &Config) -> Result<T, E> + Clone + Send + 'static,
) -> Result<Vec<Result<T, E>>> {
    // The ports are found free here and bound later by the ranks' setup. Until every rank is set up, every other process making ranks
    // waits on this lock, so none finds the same ports in between and sets up with the wrong peer.
    let lock = File::create(env::temp_dir().join("rheon-transport-jaccl-pairs.lock"))
        .map_err(Error::backend)?;
    lock.lock().map_err(Error::backend)?;
    // A coordinator's port whose next one is free too, for a link's small channel.
    let addr = loop {
        let first = TcpListener::bind("127.0.0.1:0").map_err(Error::backend)?;
        let port = first.local_addr().map_err(Error::backend)?.port();
        if port < u16::MAX && TcpListener::bind(("127.0.0.1", port + 1)).is_ok() {
            break format!("127.0.0.1:{port}");
        }
    };
    let ranks = (0..devices.len()).map(|rank| {
        let (fabric, addr, connect) = (Arc::clone(fabric), addr.clone(), connect.clone());
        let devices = devices.to_vec();
        thread::spawn(move || {
            let config = Config::new(rank, devices)
                .map_err(Error::backend)?
                .with_coordinator(addr);
            connect(&mut fabric.backend(), &config)
        })
    });
    let ranks: Vec<_> = ranks.collect();
    let ranks = ranks
        .into_iter()
        .map(|rank| {
            rank.join()
                .map_err(|_| Error::contract(ChannelError::SetupPanic))?
        })
        .collect();
    drop(lock);
    Ok(ranks)
}

#[cfg(all(test, feature = "fake"))]
mod tests {
    use std::{
        assert_matches,
        sync::{Barrier, mpsc},
    };

    use jaccl_rs::fake::FakeLink;
    use rheon::{
        builder::{Requesting, ServingLink},
        ranks::SHUTDOWN,
    };
    use rheon_backend_cpu::Backend as Cpu;
    use rheon_transport::{Lands as _, Lengths, Request as _, testing};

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
        // Both ends use the builder's direct, copied link and its shutdown deadline.
        let serves = serving.join().unwrap();
        let counts = Requesting::<Cpu>::counts(&asks).unwrap();
        let sent = <Link<FakeLink> as Requesting<Cpu>>::report(&counts);
        let received = ServingLink::<Cpu>::report(&serves);
        assert_eq!(sent["requests"], 2);
        assert_eq!(sent["replies"], 2);
        assert_eq!(received["answered"], 2);
        assert_eq!(sent["sent_bytes"], 20_100);
        assert_eq!(sent["received_bytes"], 10_050);
        assert_eq!(received["sent_bytes"], sent["received_bytes"]);
        assert_eq!(received["received_bytes"], sent["sent_bytes"]);

        assert_eq!(ServingLink::<Cpu>::in_place(&serves), 0);
        let until = Some(Instant::now() + SHUTDOWN);
        let closing = thread::spawn(move || ServingLink::<Cpu>::close(serves, until));
        Requesting::<Cpu>::close(asks, until).unwrap();
        closing.join().unwrap().unwrap();
    }

    /// With copies on both channels, without on the small one, and with one channel alone.
    #[test]
    fn a_link_ends_as_every_link_does() {
        let zero_copy = || {
            let pins = [(); 2].map(|()| Arc::new(Cpu::new()));
            let slots = Slots {
                large: 2,
                small: Some([1, 1]),
            };
            in_process_zero_copy(slots, pins).unwrap()
        };
        let one = || {
            let slots = Slots {
                large: 2,
                small: None,
            };
            in_process(slots).unwrap()
        };
        testing::aborting_ends_both_ends(pair);
        testing::aborting_ends_both_ends(zero_copy);
        testing::aborting_ends_both_ends(one);
        testing::stopping_is_no_loss(pair);
        testing::stopping_is_no_loss(zero_copy);
        testing::stopping_is_no_loss(one);
    }

    /// What fails first on either channel is why the link is lost, also to what is on the other, and to an abort that comes after it.
    #[test]
    fn the_first_failure_of_either_channel_is_the_links() {
        for small in [true, false] {
            let (asks, serves) = pair();
            let asks = Arc::new(asks);
            let bytes = if small { 20_000 } else { 16 };
            let ticket = asks.submit(1, &vec![1; bytes], 4, None).unwrap();
            assert_eq!(ticket.small, !small);
            let (done, waited) = mpsc::channel();
            let waiting = Arc::clone(&asks);
            thread::spawn(move || done.send(waiting.wait(ticket, &mut [0; 4], None)));

            asks.channels.get(small).abort_handle().abort("this one");
            // Looking is enough to end the other channel.
            assert!(asks.lost().unwrap().to_string().contains("this one"));
            asks.abort("another reason");
            let error = waited.recv_timeout(Duration::from_secs(10));
            let error = error.expect("a wait that ends").unwrap_err();
            for error in [error, asks.lost().unwrap()] {
                assert!(
                    error.is_lost() && error.to_string().contains("this one"),
                    "{error}"
                );
            }
            drop(serves);
        }
    }

    /// A request that waits for room, as many being under way as may, ends too, whichever end aborts.
    #[test]
    fn an_abort_ends_a_request_that_waits_for_room() {
        for asking_aborts in [true, false] {
            let (asks, serves) = pair();
            let asks = Arc::new(asks);
            for _ in 0..UNDER_WAY {
                asks.submit(1, &[1; 16], 4, None).unwrap();
            }
            let (done, waited) = mpsc::channel();
            let waiting = Arc::clone(&asks);
            thread::spawn(move || done.send(waiting.submit(1, &[1; 16], 4, None).map(drop)));
            // It is being posted, and there is no room for it: a request keeps the link from being stopped meanwhile.
            let late = Instant::now() + Duration::from_secs(10);
            while !matches!(asks.stopped.try_write(), Err(TryLockError::WouldBlock)) {
                assert!(Instant::now() < late, "never posted");
                thread::yield_now();
            }
            assert!(waited.try_recv().is_err(), "it had room");

            if asking_aborts {
                asks.abort("out of paper");
            } else {
                Serves::abort(&serves, "out of paper");
            }
            let ended = waited.recv_timeout(Duration::from_secs(10));
            assert!(ended.expect("it ends").is_err_and(|error| error.is_lost()));
            drop(serves);
        }
    }

    /// A peer that closes once it was told to stop is no loss.
    #[test]
    fn a_peer_that_closes_in_order_is_no_loss() {
        let (asks, serves) = pair();
        let until = || Some(Instant::now() + Duration::from_secs(10));
        asks.stop(until()).unwrap();
        assert!(serves.next(until()).unwrap().is_none());
        let closing = thread::spawn(move || serves.close(until()));
        let closed = |channel: &Channel<FakeLink>| {
            matches!(channel.check(), Err(jaccl_rs::Error::Closed(_)))
        };
        let late = until();
        while !asks.channels.all().any(closed) && Some(Instant::now()) < late {
            thread::sleep(Duration::from_millis(1));
        }
        assert!(asks.channels.all().any(closed));
        assert!(Requests::lost(&asks).is_none());
        asks.close(until()).unwrap();
        closing.join().unwrap().unwrap();
    }

    /// A rank that gives up may stop a link that was stopped already, whose other end has gone meanwhile.
    #[test]
    fn stopping_again_does_nothing() {
        let (asks, serves) = pair();
        asks.stop(None).unwrap();
        let began = Instant::now();
        assert!(serves.next(None).unwrap().is_none());
        asks.stop(None).unwrap();
        // Nor does it take a request, on either channel.
        for bytes in [100, 20_000] {
            let late = asks.submit(1, &vec![0; bytes], 1, None);
            assert_matches!(
                late.map(drop),
                Err(Error::Transport(TransportError::Stopped))
            );
        }
        // Nothing more came on either channel.
        for small in [false, true] {
            let Ok(Next::Nothing) = serves.channels.claim(small, &mut Vec::new(), Wait::Not) else {
                panic!("another message came, small {small}");
            };
        }
        drop(serves);
        asks.stop(None).unwrap();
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
                        asks.wait_landed(landing, soon(), || (), |error| error)
                            .unwrap();
                        drop(placed);
                        sent += 1;
                    }
                    sent
                });
                go.wait();
                thread::sleep(Duration::from_micros(200 * round));
                asks.stop(None).unwrap();
                let sent: usize = copied.join().unwrap() + landing.join().unwrap();
                (sent, serving.join().unwrap())
            });
            assert_eq!(sent, answered, "round {round}");
        }
    }

    #[test]
    fn a_failure_carries_its_reason_and_a_dropped_request_fails() {
        let (asks, serves) = pair();
        assert_matches!(
            serves.next(Some(Instant::now())).map(drop),
            Err(Error::Transport(TransportError::Deadline(_)))
        );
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
        assert_matches!(asks.wait(a, &mut into, None), Err(Error::Transport(TransportError::Rejected(reason))) if reason == why);
        assert_matches!(
            asks.wait(b, &mut into, None),
            Err(Error::Transport(TransportError::Rejected(_)))
        );
        let serves = serving.join().unwrap();
        let ticket = asks.submit(3, &[1], 1, None).unwrap();
        let request = serves.next(None).unwrap().unwrap();
        serves.reply(request, &[7]).unwrap();
        assert_eq!(asks.wait(ticket, &mut into, None).unwrap(), 1);
        assert_eq!(into[0], 7);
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
        asks.stop(None).unwrap();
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
        assert_matches!(
            asks.wait(small, &mut [0; 4], soon),
            Err(Error::Transport(TransportError::DeadlineLost(_)))
        );
        // A wait without a deadline on the other fails rather than waits.
        assert_matches!(asks.wait(large, &mut [0; 4], None), Err(error) if error.is_lost());
        drop(serves);
    }
}
