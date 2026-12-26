//! A rank's routed channel set: one `jaccl-rs` set reaching every rank of a sparse graph of Thunderbolt links through the ranks
//! between, and a link to each of the rank's logical peers over it. The graph is `jaccl-rs`'s device matrix; who talks to whom is
//! given apart from it.

use std::{
    collections::BTreeSet,
    env,
    net::TcpListener,
    sync::{
        Arc, Mutex, OnceLock, PoisonError,
        atomic::{AtomicUsize, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

use jaccl_rs::{
    Backend, CancelToken, Channel, ChannelSet, Config, FailureDomain, Link as JacclLink, RdmaLink,
    RoutedChannels, RoutedLink, SetupContext,
    wire::{MAX_POSTED_FRAMES, MAX_RECV_WR},
};
use rheon_core::{Error, Result, TransportError, error::Cause};
use rheon_transport::once_free;

use crate::{
    Copies, Holds, Link, SETUP,
    builder::{OpensRdma, Rdma},
    lost, options,
};

use std::num::ParseIntError;

/// Invalid routed environment or peer selection.
#[derive(Debug, thiserror::Error)]
pub enum RouteConfigError {
    /// Required variable unavailable.
    #[error("reading {name}: {source}")]
    Variable {
        /// Name in the input.
        name: &'static str,
        /// Original failure.
        source: env::VarError,
    },
    /// Invalid peer identifier.
    #[error("a peer {peer:?}: {source}")]
    Peer {
        /// Peer text from the launcher.
        peer: String,
        /// Original failure.
        source: ParseIntError,
    },
    /// Invalid generation.
    #[error("a generation {generation:?}: {source}")]
    Generation {
        /// Generation text from the launcher.
        generation: String,
        /// Original failure.
        source: ParseIntError,
    },
    /// A forwarding rank has logical peers.
    #[error("a rank that only forwards has no logical peers: {peers:?}")]
    Relay {
        /// Configured logical peers.
        peers: Vec<usize>,
    },
    /// Unknown peer.
    #[error("rank {peer} isn't a peer of rank {rank}")]
    Unknown {
        /// Remote rank.
        peer: usize,
        /// Rank index.
        rank: usize,
    },
    /// Link already taken.
    #[error("the link to rank {peer} was taken already")]
    Taken {
        /// Remote rank.
        peer: usize,
    },
}

/// Routed channel set failures.
#[derive(Debug, thiserror::Error)]
pub enum RoutedError {
    /// A link was held through the close deadline.
    #[error("a routed link still held when its set was to close")]
    Held,
    /// There is no channel for this peer.
    #[error("no channel to rank {0}")]
    Missing(usize),
    /// The set has already closed.
    #[error("a set that was closed")]
    Closed,
    /// The relay failed to close normally.
    #[error("a relay's close panicked")]
    RelayPanic,
    /// An unexpected message arrived during measurement.
    #[error("measuring: a message tagged {0}")]
    UnexpectedTag(u64),
    /// An earlier connection attempt failed.
    #[error("the routed set failed to connect")]
    ConnectionFailed,
    /// Connection did not yield a routed set.
    #[error("no routed set")]
    NoSet,
}

/// How many slots of `frames` frames a routed link's end keeps posted: as many as the provider's posted frames hold, up to its most.
fn slots(frames: usize) -> usize {
    (MAX_POSTED_FRAMES / frames.max(1)).clamp(1, MAX_RECV_WR as usize)
}

/// Bytes of the slots, of `frames` frames, that a routed link's end keeps posted.
pub fn posted(frames: usize) -> u64 {
    (slots(frames) * frames * crate::FRAME) as u64
}

/// Tags of the messages that measure a pair, apart from the link's own, which are used only once links are handed out.
const PROBE: u64 = u64::MAX - 2;
const BULK: u64 = u64::MAX - 1;
const ACK: u64 = u64::MAX;

/// A link to a logical peer over a routed set.
pub type PeerLink<P = RdmaLink> = Link<RoutedLink, Copies, Peer<P>>;

/// How one rank's end of a routed set is tuned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Tuned {
    /// Frames of 4 KiB in a receive slot.
    frames: usize,
    /// How its pairs are measured once it is connected, if they are.
    measuring: Option<Measuring>,
    /// On Linux, whether it receives into memory the driver maps, and sends staged in it.
    mapped: [bool; 2],
    /// On Linux, the CPU that its router runs on, if chosen.
    router_cpu: Option<usize>,
}

impl Tuned {
    /// In no way.
    const NOT: Self = Self {
        frames: Routed::FRAMES,
        measuring: None,
        mapped: [false; 2],
        router_cpu: None,
    };
}

/// Hosts of a graph of cables, all over one routed set ([`Routed`]). A message takes the fewest cables, through the hosts
/// between, whatever their speeds; of equal ways, `jaccl-rs` takes one by its ranks' numbers, which are the order of the network's hosts.
///
/// Every host tunes its own end, but for whether the set is measured, which its first host says for all.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JacclRouted(Tuned);

impl Default for JacclRouted {
    fn default() -> Self {
        Self::new()
    }
}

impl JacclRouted {
    /// Tuned in no way.
    pub const fn new() -> Self {
        Self(Tuned::NOT)
    }

    /// Receives in slots of `frames` frames of 4 KiB, on this host's end of each link; 17 unless set.
    #[must_use]
    pub const fn frames(mut self, frames: usize) -> Self {
        self.0.frames = frames;
        self
    }

    /// Measures every pair of hosts that talk once the set is connected ([`Routed::measured`]), as [`Measuring::default`] says, so that
    /// hosts have only to agree on whether.
    #[must_use]
    pub fn measured(mut self) -> Self {
        self.0.measuring = Some(Measuring::default());
        self
    }

    /// Measures nothing, as unless it is told to.
    #[must_use]
    pub const fn unmeasured(mut self) -> Self {
        self.0.measuring = None;
        self
    }

    /// On Linux, receives into memory the driver maps, and sends staged in it ([`Routed::mapped`]).
    #[must_use]
    pub const fn mapped(mut self, receives: bool, staging: bool) -> Self {
        self.0.mapped = [receives, staging];
        self
    }

    /// On Linux, runs this host's router on the CPU `cpu` alone ([`Routed::router_cpu`]).
    #[must_use]
    pub const fn router_cpu(mut self, cpu: usize) -> Self {
        self.0.router_cpu = Some(cpu);
        self
    }

    /// Frames of 4 KiB in this host's receive slots.
    pub const fn slot_frames(&self) -> usize {
        self.0.frames
    }

    /// Whether the set is measured, if this is its first host.
    pub const fn is_measured(&self) -> bool {
        self.0.measuring.is_some()
    }
}

/// One rank's routed set, before it is connected: the graph and this rank in it (`jaccl-rs`'s config), the generation every rank
/// of an attempt shares, and this rank's logical peers in the order the caller numbers them.
#[derive(Clone, Debug)]
pub struct Routed {
    config: Config,
    generation: u64,
    peers: Vec<usize>,
    setup: Duration,
    tuned: Tuned,
    listener: Option<Arc<TcpListener>>,
    ends: Option<Ends>,
}

/// What ends a set from outside, whether it is connected or not.
#[derive(Clone, Debug, Default)]
pub struct Ends {
    /// The failure domain of everything in it.
    pub domain: FailureDomain,
    /// Interrupts its setup.
    pub cancel: CancelToken,
}

impl Ends {
    /// Ends it for `why`.
    pub fn abort(&self, why: &str) {
        self.domain.abort(why);
        self.cancel.cancel();
    }

    /// Why it failed, if it has.
    pub fn lost(&self) -> Option<Error> {
        self.domain.check().err().map(lost)
    }
}

impl Routed {
    /// Frames of 4 KiB in a receive slot unless [set](Self::frames): one decoded row's request or reply of the presets in one segment, and
    /// every hop still keeping 32 slots posted.
    pub const FRAMES: usize = 17;

    /// This rank's set as `config` says, of generation `generation`, with links to `peers`: `jaccl-rs` ranks, in the order the caller
    /// numbers them.
    pub fn new(config: Config, generation: u64, peers: impl IntoIterator<Item = usize>) -> Self {
        Self {
            config,
            generation,
            peers: peers.into_iter().collect(),
            setup: SETUP,
            tuned: Tuned::NOT,
            listener: None,
            ends: None,
        }
    }

    /// As JACCL's environment says (`JACCL_RANK`, `JACCL_IBV_DEVICES`, `JACCL_COORDINATOR`), with the peers and generation of
    /// `RHEON_ROUTED_PEERS` (ranks, by commas; none if unset, as a rank that only forwards has) and `RHEON_ROUTED_GENERATION`.
    pub fn from_env() -> Result<Self> {
        let config = Config::from_env().map_err(Error::backend)?;
        let var = |name: &'static str| {
            env::var(name)
                .map_err(|source| Error::request(RouteConfigError::Variable { name, source }))
        };
        let peers = match env::var("RHEON_ROUTED_PEERS") {
            Ok(peers) => peers,
            Err(env::VarError::NotPresent) => String::new(),
            Err(error) => {
                return Err(Error::request(RouteConfigError::Variable {
                    name: "RHEON_ROUTED_PEERS",
                    source: error,
                }));
            }
        };
        let peers = (peers
            .split(',')
            .map(str::trim)
            .filter(|peer| !peer.is_empty()))
        .map(|peer| {
            (peer.parse()).map_err(|source| {
                Error::request(RouteConfigError::Peer {
                    peer: peer.to_owned(),
                    source,
                })
            })
        })
        .collect::<Result<Vec<usize>>>()?;
        let generation = var("RHEON_ROUTED_GENERATION")?;
        let generation = (generation.parse()).map_err(|source| {
            Error::request(RouteConfigError::Generation { generation, source })
        })?;
        Ok(Self::new(config, generation, peers))
    }

    /// This rank's logical peers, in the order they were given.
    pub fn peers(&self) -> &[usize] {
        &self.peers
    }

    /// Receive slots of `frames` frames of 4 KiB, on this rank's end of each link; 17 unless set.
    #[must_use]
    pub const fn frames(mut self, frames: usize) -> Self {
        self.tuned.frames = frames;
        self
    }

    /// How long setting the set up may take, measuring included: 300 s unless set.
    #[must_use]
    pub const fn setup(mut self, setup: Duration) -> Self {
        self.setup = setup;
        self
    }

    /// Measures every pair of logical peers once the set is connected, as `measuring` says; every rank must ask for the same.
    #[must_use]
    pub const fn measured(mut self, measuring: Measuring) -> Self {
        self.tuned.measuring = Some(measuring);
        self
    }

    /// On Linux, receives into memory the driver maps and sends staged in it (each saves a copy in the kernel); elsewhere nothing.
    #[must_use]
    pub const fn mapped(mut self, receives: bool, staging: bool) -> Self {
        self.tuned.mapped = [receives, staging];
        self
    }

    /// On Linux, runs the set's router on `cpu`, one of the process's CPUs: kept for it by [`keep_for_router`](crate::affinity::keep_for_router)
    /// before the rank started its other threads, or not.
    #[must_use]
    pub const fn router_cpu(mut self, cpu: usize) -> Self {
        self.tuned.router_cpu = Some(cpu);
        self
    }

    /// Tuned as `kind` is, whatever it was told before.
    #[must_use]
    pub const fn tuned_as(mut self, kind: &JacclRouted) -> Self {
        self.tuned = kind.0;
        self
    }

    /// On the first rank, hosts the set's coordinator on `listener`, which the config's address leads to, from this rank too, instead of
    /// binding that address.
    #[must_use]
    pub fn listener(mut self, listener: TcpListener) -> Self {
        self.listener = Some(Arc::new(listener));
        self
    }

    /// Lets `ends` end the set, from before it is connected.
    #[must_use]
    pub fn ended_by(mut self, ends: &Ends) -> Self {
        self.ends = Some(ends.clone());
        self
    }

    /// Connects over Thunderbolt RDMA, with every other rank of the graph.
    pub fn connect(self) -> Result<Set<RdmaLink>> {
        self.connect_over(&Rdma)
    }

    /// Connects over what `opens` its devices, with every other rank of the graph.
    pub fn connect_over<O: OpensRdma>(self, opens: &O) -> Result<Set<O::Link>> {
        let mut backend = opens.backend(self.tuned.mapped)?;
        self.connect_on(&mut backend)
    }

    /// Connects on `backend`, with every other rank of the graph: all of them take part, with logical peers or none, and fail together
    /// if one does, within the setup deadline. Then measures, if asked to.
    pub fn connect_on<B: Backend>(self, backend: &mut B) -> Result<Set<B::Link>>
    where
        B::Link: 'static,
    {
        let until = Instant::now() + self.setup;
        let rank = self.config.rank();
        let Tuned {
            frames,
            measuring,
            router_cpu,
            ..
        } = self.tuned;
        let Ends { domain, cancel } = self.ends.unwrap_or_default();
        let mut builder =
            ChannelSet::from_config(&self.config, self.generation).failure_domain(&domain);
        if let Some(listener) = self.listener {
            builder = builder.listener(listener.try_clone().map_err(Error::backend)?);
        }
        for &peer in &self.peers {
            builder = builder.peer(peer as u64, options(frames, slots(frames))?);
        }
        let cx = SetupContext::new(Some(until), Some(cancel));
        // The CPUs the router runs on, as it reads them back once set.
        let router = Arc::new(Mutex::new(None));
        let set = match router_cpu {
            None => builder.connect_routed(backend, &cx),
            Some(cpu) => {
                let read = Arc::clone(&router);
                builder.connect_routed_with_init(backend, &cx, move || pin(cpu, &read))
            }
        };
        // Set construction has no single remote peer to blame.
        let set = set.map_err(lost)?;
        let shared = Arc::new(Shared {
            set,
            domain,
            open: AtomicUsize::new(1),
        });
        let mut set = Set {
            shared: Some(shared),
            rank,
            peers: self.peers,
            taken: Mutex::default(),
            measured: None,
            router: router.lock().unwrap_or_else(PoisonError::into_inner).take(),
        };
        if let Some(measuring) = measuring {
            let measured = set.measure(measuring, until);
            set.measured = Some(measured.inspect_err(|error| set.abort(&error.to_string()))?);
        }
        Ok(set)
    }

    /// Connects over Thunderbolt RDMA as a rank that only forwards, and returns once every rank has closed, or with the set's first
    /// fault. `jaccl-rs`'s close can't be interrupted, so after a fault it is left on its thread, holding the set, until the process
    /// exits.
    pub fn relay(self) -> Result<()> {
        self.forwards_only()?;
        self.connect()?.relay()
    }

    /// Fails unless this rank only forwards: it has no logical peers.
    pub fn forwards_only(&self) -> Result<()> {
        if self.peers.is_empty() {
            return Ok(());
        }
        Err(Error::request(RouteConfigError::Relay {
            peers: self.peers.clone(),
        }))
    }
}

/// Sets the calling thread, the router, onto `cpu`, which may lie outside the CPUs it started with ([`affinity`](crate::affinity)), and
/// keeps what it runs on after in `read`.
#[cfg(target_os = "linux")]
fn pin(cpu: usize, read: &Mutex<Option<Vec<usize>>>) -> jaccl_rs::Result<()> {
    let config = |error: Error| jaccl_rs::Error::Config(error.to_string());
    crate::affinity::set(&[cpu]).map_err(config)?;
    *read.lock().unwrap_or_else(PoisonError::into_inner) =
        Some(crate::affinity::allowed().map_err(config)?);
    Ok(())
}

/// Elsewhere a router isn't pinned.
#[cfg(not(target_os = "linux"))]
fn pin(_: usize, _: &Mutex<Option<Vec<usize>>>) -> jaccl_rs::Result<()> {
    Err(jaccl_rs::Error::Config(
        "a router's CPU is chosen on Linux only".into(),
    ))
}

/// What the set's links and its handle share: the set, its failure domain, and how many of them haven't closed.
struct Shared<P: JacclLink> {
    set: RoutedChannels<P>,
    domain: FailureDomain,
    open: AtomicUsize,
}

impl<P: JacclLink> Shared<P> {
    /// Gives back one hold, by `until`: the last closes the set, once nothing else holds it, with every other rank.
    fn release(self: Arc<Self>, until: Option<Instant>) -> Result<()> {
        if self.open.fetch_sub(1, Ordering::AcqRel) != 1 {
            return Ok(());
        }
        match once_free(self, until) {
            Ok(Self { set, .. }) => set.close(until).map_err(lost),
            Err(held) => {
                held.domain.abort(&RoutedError::Held.to_string());
                Err(TransportError::DeadlineLost(Cause::new(RoutedError::Held)).into())
            }
        }
    }
}

/// A rank's routed set, connected: each logical peer's link is taken from it once. It closes, collectively, once it and every link
/// taken from it are closed; dropping it or one of them unclosed aborts it on every rank.
pub struct Set<P: JacclLink + 'static = RdmaLink> {
    shared: Option<Arc<Shared<P>>>,
    rank: usize,
    peers: Vec<usize>,
    taken: Mutex<BTreeSet<usize>>,
    measured: Option<Measured>,
    /// The CPUs its router runs on, read back once set, if it was set onto one.
    router: Option<Vec<usize>>,
}

impl<P: JacclLink + 'static> Set<P> {
    fn shared(&self) -> &Arc<Shared<P>> {
        self.shared
            .as_ref()
            .expect("a set's handle holds it until it closes")
    }

    /// This rank, as `jaccl-rs` numbers it.
    pub const fn rank(&self) -> usize {
        self.rank
    }

    /// This rank's logical peers, in the order they were given.
    pub fn peers(&self) -> &[usize] {
        &self.peers
    }

    /// What measuring the pairs found, if they were measured.
    pub const fn measured(&self) -> Option<&Measured> {
        self.measured.as_ref()
    }

    /// The CPUs its router runs on, read back once it was set onto one; none if it wasn't.
    pub fn router_cpus(&self) -> Option<&[usize]> {
        self.router.as_deref()
    }

    /// The link to logical peer `peer`, once.
    pub fn link(&self, peer: usize) -> Result<PeerLink<P>> {
        let shared = self.shared();
        // A set that has failed gives no more links.
        (shared.domain.check()).map_err(lost)?;
        if !self.peers.contains(&peer) {
            return Err(Error::request(RouteConfigError::Unknown {
                peer,
                rank: self.rank,
            }));
        }
        if !self
            .taken
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(peer)
        {
            return Err(Error::request(RouteConfigError::Taken { peer }));
        }
        shared
            .set
            .channel(peer as u64)
            .ok_or_else(|| Error::contract(RoutedError::Missing(peer)))?;
        shared.open.fetch_add(1, Ordering::AcqRel);
        let measured = (self.measured.iter())
            .flat_map(|measured| &measured.peers)
            .find(|times| times.peer == peer)
            .copied();
        let peer = Peer {
            shared: Some(Arc::clone(shared)),
            rank: peer as u64,
            measured,
            router: self.router.clone(),
        };
        Ok(Link::over(
            crate::Channels {
                large: peer,
                small: None,
                traffic: Arc::default(),
                failed: OnceLock::new(),
            },
            Copies,
        ))
    }

    /// Fails every link of the set, on every rank, for `why`.
    pub fn abort(&self, why: &str) {
        self.shared().domain.abort(why);
    }

    /// Gives back the handle, by `until`: the set closes with the last of it and its links, waiting until then for what else holds it.
    pub fn close(mut self, until: Option<Instant>) -> Result<()> {
        self.shared
            .take()
            .map_or(Ok(()), |shared| shared.release(until))
    }

    /// Holds the set, as a rank that only forwards, until every rank has closed or the set fails.
    pub fn relay(mut self) -> Result<()>
    where
        P: Send,
    {
        let shared = (self.shared.take()).ok_or_else(|| Error::contract(RoutedError::Closed))?;
        let domain = shared.domain.clone();
        let closing = thread::Builder::new()
            .name("rheon-relay-close".into())
            .spawn(move || shared.release(None))
            .map_err(Error::backend)?;
        loop {
            if closing.is_finished() {
                return closing
                    .join()
                    .map_err(|_| Error::link_lost(RoutedError::RelayPanic))?;
            }
            domain.check().map_err(lost)?;
            thread::sleep(Duration::from_millis(20));
        }
    }

    /// Measures every pair of this rank and a logical peer, by `until`: each rank takes its pairs in one order (by the lower rank, then
    /// the higher), so that no wait can form a cycle, the lower rank asking first, then the higher.
    fn measure(&self, measuring: Measuring, until: Instant) -> Result<Measured> {
        let began = Instant::now();
        let mut pairs = self.peers.clone();
        pairs.sort_by_key(|&peer| (peer.min(self.rank), peer.max(self.rank)));
        let mut peers = Vec::with_capacity(pairs.len());
        for peer in pairs {
            let channel = (self.shared().set.channel(peer as u64))
                .ok_or_else(|| Error::contract(RoutedError::Missing(peer)))?;
            let started = began.elapsed();
            let times = if self.rank < peer {
                let times = measuring.ask(channel, until)?;
                measuring.answer(channel, until)?;
                times
            } else {
                measuring.answer(channel, until)?;
                measuring.ask(channel, until)?
            };
            peers.push(PeerTimes {
                peer,
                started,
                ended: began.elapsed(),
                ..times
            });
        }
        Ok(Measured {
            peers,
            took: began.elapsed(),
        })
    }
}

impl<P: JacclLink + 'static> Drop for Set<P> {
    fn drop(&mut self) {
        if let Some(shared) = self.shared.take() {
            shared
                .domain
                .abort("a routed set's handle was dropped before it closed");
        }
    }
}

/// Closes `set` with every other rank, by `until`, once every link taken from it has been closed or dropped. Gives it back if one is still
/// held then.
pub fn close_whole<P: JacclLink + 'static>(
    mut set: Box<Set<P>>,
    until: Instant,
) -> std::result::Result<Result<()>, Box<Set<P>>> {
    let Some(shared) = set.shared.take() else {
        return Ok(Ok(()));
    };
    match once_free(shared, Some(until)) {
        // One that has failed is let go of as it drops.
        Ok(Shared { set, domain, .. }) => Ok(match domain.check() {
            Ok(()) => set.close(Some(until)).map_err(lost),
            Err(error) => Err(lost(error)),
        }),
        Err(held) => {
            set.shared = Some(held);
            Err(set)
        }
    }
}

/// A logical peer's channel in a routed set, as a link holds it.
pub struct Peer<P: JacclLink> {
    shared: Option<Arc<Shared<P>>>,
    /// The peer's rank, as `jaccl-rs` numbers it.
    rank: u64,
    /// The peer's times, if the set measured them when it started.
    measured: Option<PeerTimes>,
    /// The CPUs the set's router runs on, if it was set onto one.
    router: Option<Vec<usize>>,
}

impl<P: JacclLink + 'static> PeerLink<P> {
    /// The peer's times, if the set measured them when it started.
    pub fn measured(&self) -> Option<PeerTimes> {
        self.channels.large.measured
    }

    /// The CPUs its set's router runs on, if it was set onto one.
    pub fn router_cpus(&self) -> Option<&[usize]> {
        self.channels.large.router.as_deref()
    }
}

impl<P: JacclLink + 'static> Holds<RoutedLink> for Peer<P> {
    fn channel(&self) -> &Channel<RoutedLink> {
        let shared = self
            .shared
            .as_ref()
            .expect("a link holds its set until it closes");
        shared
            .set
            .channel(self.rank)
            .expect("a link's peer is one of its set's")
    }

    /// A routed link has no small channel.
    fn close(mut self, _: Option<Channel<RoutedLink>>, until: Option<Instant>) -> Result<()> {
        self.shared
            .take()
            .map_or(Ok(()), |shared| shared.release(until))
    }

    fn abort(&self, why: &str) {
        if let Some(shared) = &self.shared {
            shared.domain.abort(why);
        }
    }

    fn give_up(&self, why: &str) {
        self.abort(why);
    }
}

impl<P: JacclLink> Drop for Peer<P> {
    fn drop(&mut self) {
        if let Some(shared) = self.shared.take() {
            let why = format!(
                "the link to rank {} was dropped before it closed",
                self.rank
            );
            shared.domain.abort(&why);
        }
    }
}

/// How the pairs of a set are measured when it starts: round trips of a small message, then a stream of one-way messages through a
/// one-way acknowledgement, as `jaccl-rs`'s `routed_channels` example measures.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Measuring {
    /// Round trips not counted, first.
    pub warmups: usize,
    /// Round trips counted.
    pub rounds: usize,
    /// Bytes of each way of a round trip, at least one.
    pub small: usize,
    /// Messages of the stream.
    pub messages: usize,
    /// Bytes of each, at least one.
    pub size: usize,
}

impl Default for Measuring {
    /// 8 round trips not counted, then 64, of 64 bytes; a stream of 256 messages of 64 KiB.
    fn default() -> Self {
        Self {
            warmups: 8,
            rounds: 64,
            small: 64,
            messages: 256,
            size: 64 << 10,
        }
    }
}

impl Measuring {
    /// Asks `channel`'s peer for round trips, then streams to it until it acknowledges.
    fn ask(self, channel: &Channel<RoutedLink>, until: Instant) -> Result<PeerTimes> {
        let until = Some(until);
        let small = vec![0x5a; self.small.max(1)];
        let mut back = vec![0; small.len()];
        let mut rounds = Vec::with_capacity(self.rounds);
        for round in 0..self.warmups + self.rounds {
            let sent = Instant::now();
            let ticket = channel.submit(PROBE, &small, until).map_err(lost)?;
            channel.wait(ticket, &mut back, until).map_err(lost)?;
            if round >= self.warmups {
                rounds.push(sent.elapsed());
            }
        }
        rounds.sort_unstable();
        let at = |share: usize| {
            let at = (rounds.len() * share).div_ceil(100).saturating_sub(1);
            rounds.get(at).copied().unwrap_or_default()
        };

        // Made before the clock starts, so that only sending is timed.
        let message = vec![0xa5; self.size.max(1)];
        let sent = Instant::now();
        for _ in 0..self.messages {
            channel.send(BULK, &message, until).map_err(lost)?;
        }
        let came = channel.serve(&mut [0], until).map_err(lost)?;
        if (came.tag, came.request) != (ACK, None) {
            return Err(Error::link_lost(RoutedError::UnexpectedTag(came.tag)));
        }
        let took = sent.elapsed();
        #[expect(clippy::cast_precision_loss, reason = "bytes far below 2^52")]
        let bytes = (self.messages * message.len()) as f64;
        Ok(PeerTimes {
            peer: 0,
            started: Duration::ZERO,
            ended: Duration::ZERO,
            round_trip: [at(50), at(99)],
            bytes_per_second: bytes / took.as_secs_f64(),
        })
    }

    /// Answers `channel`'s peer's round trips, takes its stream and acknowledges it.
    fn answer(self, channel: &Channel<RoutedLink>, until: Instant) -> Result<()> {
        let until = Some(until);
        let mut bytes = vec![0; self.size.max(self.small).max(1)];
        let (mut rounds, mut streamed) = (0, 0);
        while rounds < self.warmups + self.rounds || streamed < self.messages {
            let came = channel.serve(&mut bytes, until).map_err(lost)?;
            match (came.tag, came.request) {
                (BULK, None) => streamed += 1,
                (PROBE, Some(request)) => {
                    rounds += 1;
                    let reply = &bytes[..came.len];
                    channel.reply(request, PROBE, reply, until).map_err(lost)?;
                }
                (tag, _) => return Err(Error::link_lost(RoutedError::UnexpectedTag(tag))),
            }
        }
        channel.send(ACK, &[0], until).map_err(lost)
    }
}

/// What measuring a set's pairs found, on one rank.
#[derive(Clone, Debug, PartialEq)]
pub struct Measured {
    /// Each logical peer's, in the order they were measured.
    pub peers: Vec<PeerTimes>,
    /// How long measuring took.
    pub took: Duration,
}

/// One logical peer's times, as this rank asked it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PeerTimes {
    /// The peer, as `jaccl-rs` numbers it.
    pub peer: usize,
    /// When measuring the pair began and ended, from when measuring began, on this rank's clock: ranks' clocks aren't common, so
    /// pairs measured at once on paths that share a hop may have contended.
    pub started: Duration,
    /// See `started`.
    pub ended: Duration,
    /// Round trips' median and 99th percentile.
    pub round_trip: [Duration; 2],
    /// Bytes a second sent one way, through an acknowledgement.
    pub bytes_per_second: f64,
}

/// Every rank of the graph whose physical `edges` join ranks `0..ranks`, each set up as `routed` says of it on its own thread, on
/// `fabric`, in the ranks' order.
#[cfg(feature = "fake")]
pub fn in_process_routed(
    fabric: &Arc<jaccl_rs::fake::Fabric>,
    ranks: usize,
    edges: &[(usize, usize)],
    routed: impl Fn(Config) -> Routed + Clone + Send + 'static,
) -> Result<Vec<Result<Set<jaccl_rs::fake::FakeLink>>>> {
    let fabric_of = Arc::clone(fabric);
    in_process_ranks(fabric, ranks, edges, move |config| {
        routed(config).connect_on(&mut fabric_of.backend())
    })
}

/// What `rank` comes to on each rank of the graph whose physical `edges` join ranks `0..ranks`, each on its own thread, given its
/// config, in the ranks' order: a rank connects its own set on `fabric`, when it chooses to. Other processes making ranks on loopback
/// wait until these end.
#[cfg(feature = "fake")]
pub fn in_process_ranks<T: Send + 'static, E: From<Error> + Send + 'static>(
    fabric: &Arc<jaccl_rs::fake::Fabric>,
    ranks: usize,
    edges: &[(usize, usize)],
    rank: impl Fn(Config) -> Result<T, E> + Clone + Send + 'static,
) -> Result<Vec<Result<T, E>>> {
    let mut devices = vec![vec![Vec::new(); ranks]; ranks];
    for &(a, b) in edges {
        devices[a][b].push(format!("{a}/{b}"));
        devices[b][a].push(format!("{b}/{a}"));
    }
    crate::on_fabric(fabric, &devices, move |_, config| rank(config.clone()))
}

#[cfg(all(test, feature = "fake"))]
mod tests {
    use std::{
        assert_matches,
        cell::RefCell,
        sync::{Barrier, mpsc},
        thread,
    };

    use jaccl_rs::fake::{Fabric, FakeLink, Stage};
    use rheon_transport::{Request as _, Requests, Serves as _, testing};

    use super::*;

    /// Sizes of requests: a byte, one segment of a slot of one frame, one more, and many segments.
    const SIZES: [usize; 4] = [1, 4032, 4033, 131_073];

    #[expect(clippy::unnecessary_wraps, reason = "what every call takes")]
    fn soon() -> Option<Instant> {
        Some(Instant::now() + Duration::from_secs(30))
    }

    /// Every rank of the graph of `edges`, each with the logical peers `peers` gives it, slots of one frame.
    fn sets(
        fabric: &Arc<Fabric>,
        ranks: usize,
        edges: &[(usize, usize)],
        peers: fn(usize) -> Vec<usize>,
    ) -> Vec<Set<FakeLink>> {
        let made = in_process_routed(fabric, ranks, edges, move |config| {
            let rank = config.rank();
            Routed::new(config, 1, peers(rank))
                .frames(1)
                .setup(Duration::from_secs(30))
        });
        made.unwrap().into_iter().map(Result::unwrap).collect()
    }

    /// A rank that only forwards, on a thread of its own, its outcome sent when it ends.
    fn relaying(set: Set<FakeLink>) -> mpsc::Receiver<Result<()>> {
        let (ended, outcome) = mpsc::channel();
        thread::spawn(move || ended.send(set.relay()));
        outcome
    }

    /// Whatever a set was told before, it is tuned as its kind is.
    #[test]
    fn a_kind_replaces_all_that_a_set_was_told() {
        let config = Config::new(0, vec![vec![Vec::new()]]).unwrap();
        let told = Routed::new(config, 1, [])
            .frames(3)
            .measured(Measuring::default())
            .mapped(true, true)
            .router_cpu(1);
        assert_eq!(told.clone().tuned_as(&JacclRouted::new()).tuned, Tuned::NOT);

        let kind = JacclRouted::new().frames(9).measured().router_cpu(2);
        let wanted = Tuned {
            frames: 9,
            measuring: Some(Measuring::default()),
            mapped: [false; 2],
            router_cpu: Some(2),
        };
        assert_eq!(told.tuned_as(&kind).tuned, wanted);
    }

    /// Between the first and the last of three ranks, through one that only forwards.
    #[test]
    fn a_link_over_a_set_ends_as_every_link_does() {
        // Each set's handles, which abort it as they go.
        let kept = RefCell::new(Vec::new());
        let link = || {
            let ends = |rank: usize| if rank == 1 { vec![] } else { vec![2 - rank] };
            let sets = sets(&Arc::default(), 3, &[(0, 1), (1, 2)], ends);
            let [asks, serves] = [(0, 2), (2, 0)].map(|(rank, peer)| sets[rank].link(peer));
            kept.borrow_mut().push(sets);
            (asks.unwrap(), serves.unwrap())
        };
        testing::aborting_ends_both_ends(link);
        testing::stopping_is_no_loss(link);
    }

    /// What `relay` ended with, failing the test if it doesn't end in time.
    fn ended(relay: &mpsc::Receiver<Result<()>>) -> Result<()> {
        let outcome = relay.recv_timeout(Duration::from_secs(30));
        outcome.unwrap_or_else(|error| panic!("a relay that didn't end: {error}"))
    }

    /// The reply to a request: its bytes reversed, each plus its tag.
    fn answer(tag: u64, bytes: &[u8]) -> Vec<u8> {
        let tag = tag.to_le_bytes()[0];
        bytes.iter().rev().map(|b| b.wrapping_add(tag)).collect()
    }

    /// A request of `len` bytes for `peer`.
    fn request(peer: usize, len: usize) -> Vec<u8> {
        (0..len).map(|i| (i * 7 + peer).to_le_bytes()[0]).collect()
    }

    /// Serves `link` until its peer stops, `batch` requests at a time, answering each batch in reverse order. How many it answered.
    fn serve(link: &PeerLink<FakeLink>, batch: usize) -> usize {
        let mut answered = 0;
        loop {
            let mut taken = Vec::new();
            while taken.len() < batch {
                match link.next(soon()).unwrap() {
                    Some(request) => taken.push(request),
                    None => break,
                }
            }
            let stopped = taken.len() < batch;
            for request in taken.into_iter().rev() {
                let reply = answer(request.tag(), request.bytes());
                link.reply(request, &reply).unwrap();
                answered += 1;
            }
            if stopped {
                return answered;
            }
        }
    }

    /// Asks every peer in `peers` for every size at once, checks every reply, then stops each.
    fn ask(set: &Set<FakeLink>, peers: &[usize]) -> Vec<PeerLink<FakeLink>> {
        let links: Vec<_> = peers.iter().map(|&peer| set.link(peer).unwrap()).collect();
        let mut tickets = Vec::new();
        for (link, &peer) in links.iter().zip(peers) {
            for (tag, len) in (1..).zip(SIZES) {
                tickets.push((
                    link,
                    peer,
                    tag,
                    len,
                    link.submit(tag, &request(peer, len), len, soon()).unwrap(),
                ));
            }
        }
        for (link, peer, tag, len, ticket) in tickets {
            let mut into = vec![0; len];
            assert_eq!(link.wait(ticket, &mut into, soon()).unwrap(), len);
            assert_eq!(
                into,
                answer(tag, &request(peer, len)),
                "rank {peer}, {len} bytes"
            );
        }
        for link in &links {
            link.stop(soon()).unwrap();
        }
        links
    }

    /// Ranks that serve their one peer, in batches as large as what it sends at once, then close.
    fn serving(set: Set<FakeLink>, peer: usize) -> usize {
        let link = set.link(peer).unwrap();
        let answered = serve(&link, SIZES.len());
        link.close(soon()).unwrap();
        set.close(soon()).unwrap();
        answered
    }

    /// One rank asks the others, wherever it is in the graph and however they are reached; each serving rank answers all it was sent.
    #[test]
    fn a_rank_asks_every_peer_at_once_however_the_graph_is_laid_out() {
        // A line, asked from an end and from the middle; a star asked from a leaf; a diamond, two paths to the far end.
        let line = [(0, 1), (1, 2), (2, 3)];
        let star = [(0, 1), (0, 2), (0, 3)];
        let diamond = [(0, 1), (0, 2), (1, 3), (2, 3)];
        let cases: [(&[(usize, usize)], usize); 4] =
            [(&line, 0), (&line, 1), (&star, 1), (&diamond, 0)];
        for (edges, asks) in cases {
            let fabric = Arc::new(Fabric::default());
            let peers: fn(usize) -> Vec<usize> = match asks {
                0 => |rank| if rank == 0 { vec![3, 1, 2] } else { vec![0] },
                _ => |rank| if rank == 1 { vec![0, 2, 3] } else { vec![1] },
            };
            let sets = sets(&fabric, 4, edges, peers);
            thread::scope(|scope| {
                let mut asking = None;
                let mut served = Vec::new();
                for (rank, set) in sets.into_iter().enumerate() {
                    if rank == asks {
                        asking = Some(set);
                    } else {
                        served.push(scope.spawn(move || serving(set, asks)));
                    }
                }
                let set = asking.unwrap();
                let order = set.peers().to_vec();
                for link in ask(&set, &order) {
                    link.close(soon()).unwrap();
                }
                set.close(soon()).unwrap();
                for served in served {
                    assert_eq!(
                        served.join().unwrap(),
                        SIZES.len(),
                        "{edges:?}, asked from {asks}"
                    );
                }
            });
        }
    }

    /// A rank both asks one peer and serves another at once.
    #[test]
    fn a_rank_asks_one_peer_while_it_serves_another() {
        let fabric = Arc::new(Fabric::default());
        let sets = sets(&fabric, 3, &[(0, 1), (1, 2)], |rank| match rank {
            1 => vec![0, 2],
            _ => vec![1],
        });
        let mut sets = sets.into_iter();
        let (first, middle, last) = (
            sets.next().unwrap(),
            sets.next().unwrap(),
            sets.next().unwrap(),
        );
        thread::scope(|scope| {
            let last = scope.spawn(move || serving(last, 1));
            let middle = scope.spawn(move || {
                let (serves, asks) = (middle.link(0).unwrap(), &middle);
                thread::scope(|inner| {
                    let asked = inner.spawn(move || ask(asks, &[2]));
                    assert_eq!(serve(&serves, SIZES.len()), SIZES.len());
                    for link in asked.join().unwrap() {
                        link.close(soon()).unwrap();
                    }
                });
                serves.close(soon()).unwrap();
                middle.close(soon()).unwrap();
            });
            for link in ask(&first, &[1]) {
                link.close(soon()).unwrap();
            }
            first.close(soon()).unwrap();
            middle.join().unwrap();
            assert_eq!(last.join().unwrap(), SIZES.len());
        });
    }

    /// A rank with no logical peers forwards between the others, and ends once they have closed.
    #[test]
    fn a_rank_that_only_forwards_ends_after_the_others() {
        let fabric = Arc::new(Fabric::default());
        let sets = sets(&fabric, 3, &[(0, 1), (1, 2)], |rank| match rank {
            0 => vec![2],
            1 => vec![],
            _ => vec![0],
        });
        let mut sets = sets.into_iter();
        let (first, relay, last) = (
            sets.next().unwrap(),
            sets.next().unwrap(),
            sets.next().unwrap(),
        );
        thread::scope(|scope| {
            let relay = relaying(relay);
            let last = scope.spawn(move || serving(last, 0));
            for link in ask(&first, &[2]) {
                link.close(soon()).unwrap();
            }
            first.close(soon()).unwrap();
            assert_eq!(last.join().unwrap(), SIZES.len());
            ended(&relay).unwrap();
        });
    }

    /// A slow peer, one that fails a request and one that drops one unanswered: only those requests fail, with their reasons.
    #[test]
    fn a_failed_request_fails_only_its_own_ticket() {
        let fabric = Arc::new(Fabric::default());
        let sets = sets(&fabric, 4, &[(0, 1), (0, 2), (0, 3)], |rank| match rank {
            0 => vec![1, 2, 3],
            _ => vec![0],
        });
        let mut sets = sets.into_iter();
        let asking = sets.next().unwrap();
        thread::scope(|scope| {
            for (rank, set) in (1..).zip(sets) {
                scope.spawn(move || {
                    let link = set.link(0).unwrap();
                    let mut first = true;
                    while let Some(request) = link.next(soon()).unwrap() {
                        match (rank, first) {
                            (1, _) => thread::sleep(Duration::from_millis(50)),
                            (2, true) => {
                                link.fail(request, "not this one").unwrap();
                                first = false;
                                continue;
                            }
                            (3, true) => {
                                drop(request);
                                first = false;
                                continue;
                            }
                            _ => {}
                        }
                        let reply = answer(request.tag(), request.bytes());
                        link.reply(request, &reply).unwrap();
                    }
                    link.close(soon()).unwrap();
                    set.close(soon()).unwrap();
                });
            }
            let links: Vec<_> = [1, 2, 3].map(|peer| asking.link(peer).unwrap()).into();
            for round in 0..2 {
                let tickets: Vec<_> = links
                    .iter()
                    .map(|link| link.submit(5, &[1, 2, 3], 3, soon()).unwrap())
                    .collect();
                for ((link, ticket), peer) in links.iter().zip(tickets).zip(1..) {
                    let got = link.wait(ticket, &mut [0; 3], soon());
                    match (peer, round) {
                        (2, 0) => {
                            assert_matches!(got, Err(Error::Transport(TransportError::Rejected(why))) if why == "not this one");
                        }
                        (3, 0) => {
                            assert_matches!(
                                got,
                                Err(Error::Transport(TransportError::Rejected(_)))
                            );
                        }
                        _ => assert_eq!(got.unwrap(), 3, "rank {peer}, round {round}"),
                    }
                }
            }
            for link in links {
                link.stop(soon()).unwrap();
                link.close(soon()).unwrap();
            }
            asking.close(soon()).unwrap();
        });
    }

    /// Each way a serving rank fails ends every rank's waits on the set, well within their deadlines; an abort carries its cause.
    #[test]
    fn a_fault_anywhere_ends_every_rank() {
        // What the serving rank in the middle of a line does once a request was sent to it: never answer (the asking rank's wait
        // gives up), drop its link and set, or abort.
        for fault in 0..3 {
            let fabric = Arc::new(Fabric::default());
            let sets = sets(&fabric, 3, &[(0, 1), (1, 2)], |rank| match rank {
                0 => vec![1, 2],
                _ => vec![0],
            });
            let mut sets = sets.into_iter();
            let (asking, faulty, other) = (
                sets.next().unwrap(),
                sets.next().unwrap(),
                sets.next().unwrap(),
            );
            // Every link is taken before anything fails: a set that has failed gives none.
            let (other_link, faulty_link) = (other.link(0).unwrap(), faulty.link(0).unwrap());
            let [to_faulty, to_other] = [1, 2].map(|peer| asking.link(peer).unwrap());
            let (sent, sending) = mpsc::channel();
            let began = Instant::now();
            thread::scope(|scope| {
                let other = scope.spawn(move || {
                    let link = other_link;
                    let next = link.next(soon()).map(|next| next.is_some());
                    drop((link, other));
                    next
                });
                let faulty = scope.spawn(move || {
                    let link = faulty_link;
                    sending.recv_timeout(Duration::from_secs(30)).unwrap();
                    match fault {
                        // Claims nothing, until the set has ended.
                        0 => {
                            let until = Instant::now() + Duration::from_secs(10);
                            while link.channels.large.channel().check().is_ok()
                                && Instant::now() < until
                            {
                                thread::sleep(Duration::from_millis(5));
                            }
                        }
                        1 => {
                            drop((link, faulty));
                            return None;
                        }
                        _ => Requests::abort(&link, "given up on purpose"),
                    }
                    let next = link.next(soon()).map(|next| next.is_some());
                    drop((link, faulty));
                    Some(next)
                });
                let ticket = to_faulty.submit(1, &[1], 1, soon()).unwrap();
                sent.send(()).unwrap();
                let until = Some(
                    Instant::now() + Duration::from_millis(if fault == 0 { 300 } else { 10_000 }),
                );
                let waited = to_faulty.wait(ticket, &mut [0], until);
                assert_matches!(&waited, Err(error) if error.is_lost(), "fault {fault}");
                // The rest of the set ends too, at once, on every rank.
                let late = to_other
                    .submit(2, &[2], 1, soon())
                    .and_then(|ticket| to_other.wait(ticket, &mut [0], soon()));
                assert_matches!(&late, Err(error) if error.is_lost(), "fault {fault}");
                assert_matches!(other.join().unwrap(), Err(error) if error.is_lost(), "fault {fault}");
                // The rank that aborted knows its cause; the others may not.
                if let Some(next) = faulty.join().unwrap() {
                    assert_matches!(&next, Err(error) if error.is_lost(), "fault {fault}");
                    if fault == 2 {
                        assert_matches!(&next, Err(error) if error.to_string().contains("given up on purpose"));
                    }
                }
                drop((to_faulty, to_other, asking));
            });
            assert!(
                began.elapsed() < Duration::from_secs(15),
                "fault {fault} took {:?}",
                began.elapsed()
            );
        }
    }

    /// A rank that only forwards ends with the set's first fault, rather than waiting for ranks that are gone.
    #[test]
    fn a_rank_that_only_forwards_ends_with_a_fault() {
        let fabric = Arc::new(Fabric::default());
        let sets = sets(&fabric, 3, &[(0, 1), (1, 2)], |rank| match rank {
            0 => vec![2],
            1 => vec![],
            _ => vec![0],
        });
        let mut sets = sets.into_iter();
        let (first, relay, last) = (
            sets.next().unwrap(),
            sets.next().unwrap(),
            sets.next().unwrap(),
        );
        let began = Instant::now();
        let relay = relaying(relay);
        let link = last.link(0).unwrap();
        drop((link, last));
        assert_matches!(ended(&relay), Err(error) if error.is_lost());
        drop(first);
        assert!(began.elapsed() < Duration::from_secs(15));
    }

    /// A physical message lost on its way through a forwarding rank fails its wait at the wait's deadline, which ends the whole set,
    /// every rank seeing it: `jaccl-rs` doesn't detect such a loss on a routed hop itself.
    #[test]
    fn a_lost_message_ends_the_set_at_its_waits_deadline() {
        let fabric = Arc::new(Fabric::default());
        let sets = sets(&fabric, 3, &[(0, 1), (1, 2)], |rank| match rank {
            0 => vec![2],
            1 => vec![],
            _ => vec![0],
        });
        let mut sets = sets.into_iter();
        let (first, relay, last) = (
            sets.next().unwrap(),
            sets.next().unwrap(),
            sets.next().unwrap(),
        );
        let began = Instant::now();
        let last_link = last.link(0).unwrap();
        thread::scope(|scope| {
            let relay = relaying(relay);
            let last = scope.spawn(move || {
                let link = last_link;
                // Nothing is delivered: the request was lost; the set's end is.
                let next = link.next(soon()).map(|next| next.is_some());
                (next, link, last)
            });
            let link = first.link(2).unwrap();
            // The forwarding rank's next send towards the last loses its message.
            fabric.drop_send("1/2", 1);
            let until = Some(Instant::now() + Duration::from_secs(2));
            let waited = link
                .submit(1, &[1; 64], 64, soon())
                .and_then(|ticket| link.wait(ticket, &mut [0; 64], until));
            assert_matches!(
                &waited,
                Err(Error::Transport(TransportError::DeadlineLost(_)))
            );
            let waited = began.elapsed();
            assert!(
                waited >= Duration::from_secs(2) && waited < Duration::from_secs(10),
                "ended after {waited:?}"
            );
            assert_eq!(fabric.pending_drops(), 0);
            let (next, last_link, last_set) = last.join().unwrap();
            assert_matches!(next, Err(error) if error.is_lost());
            assert_matches!(ended(&relay), Err(error) if error.is_lost());
            drop((last_link, last_set, link, first));
        });
        assert!(
            began.elapsed() < Duration::from_secs(15),
            "took {:?}",
            began.elapsed()
        );
    }

    /// A rank whose set can't be made fails every rank's setup.
    #[test]
    fn a_rank_that_fails_its_setup_fails_every_ranks() {
        let fabric = Arc::new(Fabric::default());
        let made = in_process_routed(&fabric, 3, &[(0, 1), (1, 2)], |config| {
            let peers = if config.rank() == 2 { vec![7] } else { vec![] };
            Routed::new(config, 1, peers).setup(Duration::from_secs(20))
        });
        for (rank, set) in made.unwrap().into_iter().enumerate() {
            assert_matches!(set.map(drop), Err(error) if error.is_lost(), "rank {rank}");
        }
    }

    /// A rank that never comes fails every other rank's setup by its deadline.
    #[test]
    fn a_rank_that_never_comes_fails_the_others_by_their_setup_deadline() {
        let fabric = Arc::new(Fabric::default());
        let began = Instant::now();
        let made = in_process_routed(&fabric, 3, &[(0, 1), (1, 2)], |config| {
            let rank = config.rank();
            if rank == 2 {
                // Comes only once the others have given up.
                thread::sleep(Duration::from_secs(4));
            }
            Routed::new(config, 1, if rank == 1 { vec![] } else { vec![2 - rank] })
                .setup(Duration::from_secs(2))
        });
        let made = made.unwrap();
        for (rank, set) in made.into_iter().enumerate() {
            assert_matches!(set.map(drop), Err(error) if error.is_lost(), "rank {rank}");
        }
        assert!(
            began.elapsed() < Duration::from_secs(12),
            "took {:?}",
            began.elapsed()
        );
    }

    /// A link is taken once, and only to a peer.
    #[test]
    fn a_link_is_taken_once_and_only_to_a_peer() {
        let fabric = Arc::new(Fabric::default());
        let mut sets = sets(&fabric, 2, &[(0, 1)], |rank| vec![1 - rank]).into_iter();
        let (first, second) = (sets.next().unwrap(), sets.next().unwrap());
        thread::scope(|scope| {
            scope.spawn(move || {
                let link = second.link(0).unwrap();
                assert!(link.next(soon()).unwrap().is_none());
                link.close(soon()).unwrap();
                second.close(soon()).unwrap();
            });
            let link = first.link(1).unwrap();
            assert_matches!(first.link(1).map(drop), Err(Error::Request(_)));
            assert_matches!(first.link(0).map(drop), Err(Error::Request(_)));
            link.stop(soon()).unwrap();
            link.close(soon()).unwrap();
            first.close(soon()).unwrap();
        });
    }

    /// Closing the handle first and the links in any order closes the set once, on every rank.
    #[test]
    fn a_set_closes_with_the_last_of_its_holds_in_any_order() {
        let fabric = Arc::new(Fabric::default());
        let sets = sets(&fabric, 4, &[(0, 1), (0, 2), (0, 3)], |rank| match rank {
            0 => vec![1, 2, 3],
            _ => vec![0],
        });
        let mut sets = sets.into_iter();
        let asking = sets.next().unwrap();
        thread::scope(|scope| {
            let served: Vec<_> = sets
                .map(|set| scope.spawn(move || serving(set, 0)))
                .collect();
            let links = ask(&asking, &[1, 2, 3]);
            let until = soon();
            asking.close(until).unwrap();
            for link in links.into_iter().rev() {
                link.close(until).unwrap();
            }
            for served in served {
                assert_eq!(served.join().unwrap(), SIZES.len());
            }
        });
        assert_eq!(fabric.live_links(), 0);
    }

    /// On Linux, a router set onto a CPU runs there, as its set reads back.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_router_runs_on_the_cpu_it_was_given() {
        let Some(&cpu) = crate::affinity::allowed().unwrap().first() else {
            return;
        };
        let fabric = Arc::new(Fabric::default());
        let made = in_process_routed(&fabric, 2, &[(0, 1)], move |config| {
            let rank = config.rank();
            Routed::new(config, 1, [1 - rank]).router_cpu(cpu)
        });
        let sets: Vec<_> = made.unwrap().into_iter().map(Result::unwrap).collect();
        for set in &sets {
            assert_eq!(set.router_cpus(), Some(&[cpu][..]));
        }
        thread::scope(|scope| {
            for set in sets {
                scope.spawn(move || set.close(soon()).unwrap());
            }
        });
    }

    /// Measured at start, every rank has times for each of its peers, wherever they are and whoever measures at once; unasked,
    /// nothing is measured.
    #[test]
    fn every_pair_is_measured_when_asked() {
        let measuring = Measuring {
            warmups: 1,
            rounds: 4,
            small: 64,
            messages: 4,
            size: 30_000,
        };
        let line = [(0, 1), (1, 2), (2, 3)];
        let diamond = [(0, 1), (0, 2), (1, 3), (2, 3)];
        let star = [(0, 1), (1, 2), (1, 3)];
        // Each graph, and the rank of it that only forwards, if one does.
        let cases = [
            (&line[..], None),
            (&diamond[..], None),
            (&star[..], Some(1)),
        ];
        for (edges, relay) in cases {
            let fabric = Arc::new(Fabric::default());
            let made = in_process_routed(&fabric, 4, edges, move |config| {
                let rank = config.rank();
                let peers: Vec<_> = (0..4)
                    .filter(|&peer| Some(rank) != relay && peer != rank && Some(peer) != relay)
                    .collect();
                Routed::new(config, 1, peers).frames(1).measured(measuring)
            });
            let sets: Vec<_> = made.unwrap().into_iter().map(Result::unwrap).collect();
            for set in &sets {
                let measured = set.measured().unwrap();
                let mut peers: Vec<_> = measured.peers.iter().map(|times| times.peer).collect();
                peers.sort_unstable();
                let mut expected = set.peers().to_vec();
                expected.sort_unstable();
                assert_eq!(peers, expected, "rank {} of {edges:?}", set.rank());
                for times in &measured.peers {
                    assert!(
                        times.round_trip[0] > Duration::ZERO
                            && times.round_trip[0] <= times.round_trip[1]
                    );
                    assert!(times.bytes_per_second > 0.0 && times.started <= times.ended);
                }
            }
            thread::scope(|scope| {
                for set in sets {
                    scope.spawn(move || set.close(soon()).unwrap());
                }
            });
        }

        let fabric = Arc::new(Fabric::default());
        let unasked = sets(&fabric, 2, &[(0, 1)], |rank| vec![1 - rank]);
        assert!(unasked.iter().all(|set| set.measured().is_none()));
        assert_eq!(fabric.steps(Stage::PostSend), 0, "sends without measuring");
        thread::scope(|scope| {
            for set in unasked {
                scope.spawn(move || set.close(soon()).unwrap());
            }
        });
    }

    /// A rank that doesn't measure leaves its peers' measuring unanswered: every rank fails by the setup deadline.
    #[test]
    fn measuring_that_isnt_answered_fails_the_set() {
        let fabric = Arc::new(Fabric::default());
        let began = Instant::now();
        let made = in_process_routed(&fabric, 2, &[(0, 1)], |config| {
            let rank = config.rank();
            let routed = Routed::new(config, 1, [1 - rank]).setup(Duration::from_secs(2));
            if rank == 0 {
                routed.measured(Measuring::default())
            } else {
                routed
            }
        });
        let mut made = made.unwrap().into_iter();
        assert_matches!(made.next().unwrap().map(drop), Err(error) if error.is_lost());
        // The other's set ends with it: it gives no link once it has, or its link ends.
        let other = made.next().unwrap().unwrap();
        let next = (other.link(0)).and_then(|link| link.next(soon()).map(|next| next.is_some()));
        assert_matches!(next, Err(error) if error.is_lost());
        drop(other);
        assert!(
            began.elapsed() < Duration::from_secs(12),
            "took {:?}",
            began.elapsed()
        );
    }

    /// Requests to two peers that share a hop, long and short at once: each peer gets its own in the order sent, whole.
    #[test]
    fn long_and_short_messages_on_a_shared_hop_arrive_whole_and_in_order() {
        let fabric = Arc::new(Fabric::default());
        let sets = sets(&fabric, 4, &[(0, 1), (1, 2), (1, 3)], |rank| match rank {
            0 => vec![2, 3],
            1 => vec![],
            _ => vec![0],
        });
        let mut sets = sets.into_iter();
        let (asking, relay) = (sets.next().unwrap(), sets.next().unwrap());
        thread::scope(|scope| {
            let relay = relaying(relay);
            for set in sets {
                scope.spawn(move || {
                    let link = set.link(0).unwrap();
                    let mut last = 0;
                    while let Some(request) = link.next(soon()).unwrap() {
                        assert!(request.tag() > last, "tag {} after {last}", request.tag());
                        last = request.tag();
                        let reply = answer(request.tag(), request.bytes());
                        link.reply(request, &reply).unwrap();
                    }
                    link.close(soon()).unwrap();
                    set.close(soon()).unwrap();
                });
            }
            let [long, short] = [2, 3].map(|peer| asking.link(peer).unwrap());
            thread::scope(|inner| {
                // Several requests to each peer at once, so that they could arrive out of order.
                inner.spawn(|| {
                    let bytes = request(2, 300_000);
                    let tickets: Vec<_> = (1..=4)
                        .map(|tag| (tag, long.submit(tag, &bytes, bytes.len(), soon()).unwrap()))
                        .collect();
                    for (tag, ticket) in tickets {
                        let mut into = vec![0; bytes.len()];
                        long.wait(ticket, &mut into, soon()).unwrap();
                        assert_eq!(into, answer(tag, &bytes));
                    }
                });
                let bytes = request(3, 64);
                for first in (1..=64).step_by(4) {
                    let tickets: Vec<_> = (first..first + 4)
                        .map(|tag| (tag, short.submit(tag, &bytes, 64, soon()).unwrap()))
                        .collect();
                    for (tag, ticket) in tickets {
                        let mut into = [0; 64];
                        short.wait(ticket, &mut into, soon()).unwrap();
                        assert_eq!(into[..], answer(tag, &bytes)[..]);
                    }
                }
            });
            for link in [long, short] {
                link.stop(soon()).unwrap();
                link.close(soon()).unwrap();
            }
            asking.close(soon()).unwrap();
            ended(&relay).unwrap();
        });
    }

    /// However a stop and requests fall together, each request sent is answered, and each other is refused.
    #[test]
    fn a_stop_loses_no_request_that_was_sent() {
        for round in 0..3 {
            let fabric = Arc::new(Fabric::default());
            let mut sets = sets(&fabric, 2, &[(0, 1)], |rank| vec![1 - rank]).into_iter();
            let (asking, serving) = (sets.next().unwrap(), sets.next().unwrap());
            let asks = asking.link(1).unwrap();
            let (link, go) = (&asks, &Barrier::new(3));
            let (sent, answered) = thread::scope(|scope| {
                let answered = scope.spawn(move || {
                    let served = serving.link(0).unwrap();
                    (serve(&served, 1), served, serving)
                });
                let asking_threads = [
                    scope.spawn(move || {
                        go.wait();
                        let mut sent = 0;
                        while let Ok(ticket) = link.submit(1, &[1; 16], 16, soon()) {
                            link.wait(ticket, &mut [0; 16], soon()).unwrap();
                            sent += 1;
                        }
                        sent
                    }),
                    scope.spawn(move || {
                        go.wait();
                        let mut sent = 0;
                        while let Ok(ticket) = link.submit(2, &[2; 5000], 5000, soon()) {
                            link.wait(ticket, &mut [0; 5000], soon()).unwrap();
                            sent += 1;
                        }
                        sent
                    }),
                ];
                go.wait();
                thread::sleep(Duration::from_micros(200 * round));
                link.stop(soon()).unwrap();
                let sent: usize = (asking_threads.into_iter())
                    .map(|asks| asks.join().unwrap())
                    .sum();
                (sent, answered.join().unwrap())
            });
            let (answered, served, serving) = answered;
            assert_eq!(sent, answered, "round {round}");
            assert_eq!(link.traffic().requests.load(Ordering::Relaxed), sent as u64);
            assert_eq!(link.traffic().replies.load(Ordering::Relaxed), sent as u64);
            // Both ranks close at once, as a set closes.
            thread::scope(|scope| {
                scope.spawn(move || {
                    served.close(soon()).unwrap();
                    serving.close(soon()).unwrap();
                });
                asks.close(soon()).unwrap();
                asking.close(soon()).unwrap();
            });
        }
    }

    /// A link closed while a request it served is unanswered waits for it until its deadline, then aborts the set.
    #[test]
    fn a_link_closed_while_a_request_is_held_aborts_at_its_deadline() {
        let fabric = Arc::new(Fabric::default());
        let mut sets = sets(&fabric, 2, &[(0, 1)], |rank| vec![1 - rank]).into_iter();
        let (asking, serving) = (sets.next().unwrap(), sets.next().unwrap());
        thread::scope(|scope| {
            let held = scope.spawn(move || {
                let link = serving.link(0).unwrap();
                let request = link.next(soon()).unwrap().unwrap();
                let began = Instant::now();
                let closed = link.close(Some(began + Duration::from_millis(200)));
                assert!(began.elapsed() >= Duration::from_millis(200));
                drop((request, serving));
                closed
            });
            let link = asking.link(1).unwrap();
            let ticket = link.submit(1, &[1], 1, soon()).unwrap();
            assert_matches!(link.wait(ticket, &mut [0], soon()), Err(error) if error.is_lost());
            assert_matches!(held.join().unwrap(), Err(error) if error.is_lost());
            drop((link, asking));
        });
    }

    /// A link dropped unclosed while a request it served is held ends the set at once, rather than when the request goes.
    #[test]
    fn a_link_dropped_while_a_request_is_held_ends_the_set_at_once() {
        let fabric = Arc::new(Fabric::default());
        let mut sets = sets(&fabric, 2, &[(0, 1)], |rank| vec![1 - rank]).into_iter();
        let (asking, serving) = (sets.next().unwrap(), sets.next().unwrap());
        let (dropped, gone) = mpsc::channel();
        let (seen, release) = mpsc::channel::<()>();
        thread::scope(|scope| {
            scope.spawn(move || {
                let link = serving.link(0).unwrap();
                let request = link.next(soon()).unwrap().unwrap();
                drop(link);
                dropped.send(()).unwrap();
                // Held until the asking rank has seen the end.
                let _ = release.recv_timeout(Duration::from_secs(30));
                drop((request, serving));
            });
            let link = asking.link(1).unwrap();
            let ticket = link.submit(1, &[1], 1, soon()).unwrap();
            gone.recv_timeout(Duration::from_secs(30)).unwrap();
            let began = Instant::now();
            assert_matches!(link.wait(ticket, &mut [0], soon()), Err(error) if error.is_lost());
            assert!(
                began.elapsed() < Duration::from_secs(3),
                "took {:?}",
                began.elapsed()
            );
            seen.send(()).unwrap();
            drop((link, asking));
        });
    }

    /// A stop that can't be told in time, or that waits past its deadline for a request being posted, aborts the link, so the peer
    /// doesn't wait for it.
    #[test]
    fn a_stop_that_fails_aborts_the_link() {
        // A deadline already gone: nothing is posting, the stop's own send can't be made.
        let fabric = Arc::new(Fabric::default());
        let mut made = sets(&fabric, 2, &[(0, 1)], |rank| vec![1 - rank]).into_iter();
        let (asking, serving) = (made.next().unwrap(), made.next().unwrap());
        let (link, served) = (asking.link(1).unwrap(), serving.link(0).unwrap());
        let gone = Instant::now().checked_sub(Duration::from_millis(1));
        assert_matches!(link.stop(gone), Err(error) if error.is_lost());
        assert_matches!(served.next(soon()).map(|next| next.is_some()), Err(error) if error.is_lost());
        drop((served, serving, link, asking));

        // A request being posted past the stop's deadline (held here as a request being posted holds it): the stop gives up at its
        // deadline.
        let fabric = Arc::new(Fabric::default());
        let mut made = sets(&fabric, 2, &[(0, 1)], |rank| vec![1 - rank]).into_iter();
        let (asking, serving) = (made.next().unwrap(), made.next().unwrap());
        let (link, served) = (asking.link(1).unwrap(), serving.link(0).unwrap());
        let posting = link.open().unwrap();
        let began = Instant::now();
        assert_matches!(link.stop(Some(began + Duration::from_millis(200))), Err(error) if error.is_lost());
        assert!(
            began.elapsed() >= Duration::from_millis(200)
                && began.elapsed() < Duration::from_secs(3)
        );
        drop(posting);
        assert_matches!(served.next(soon()).map(|next| next.is_some()), Err(error) if error.is_lost());
        drop((served, serving, link, asking));
    }

    /// Ranks entering close at different times, within the deadline, all close; a rank's traffic counts what it carried.
    #[test]
    fn ranks_closing_at_different_times_all_close() {
        let fabric = Arc::new(Fabric::default());
        let sets = sets(&fabric, 4, &[(0, 1), (0, 2), (0, 3)], |rank| match rank {
            0 => vec![1, 2, 3],
            _ => vec![0],
        });
        let mut sets = sets.into_iter();
        let asking = sets.next().unwrap();
        thread::scope(|scope| {
            for (rank, set) in (1_u64..).zip(sets) {
                scope.spawn(move || {
                    let link = set.link(0).unwrap();
                    let answered = serve(&link, SIZES.len());
                    let traffic = link.traffic();
                    assert_eq!(traffic.answered.load(Ordering::Relaxed), answered as u64);
                    assert_eq!(
                        traffic.received.load(Ordering::Relaxed),
                        SIZES.iter().sum::<usize>() as u64
                    );
                    thread::sleep(Duration::from_millis(100 * rank));
                    let until = soon();
                    link.close(until).unwrap();
                    set.close(until).unwrap();
                });
            }
            let links = ask(&asking, &[1, 2, 3]);
            let until = soon();
            for link in links {
                link.close(until).unwrap();
            }
            asking.close(until).unwrap();
        });
        assert_eq!(fabric.live_links(), 0);
    }
}
