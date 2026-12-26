//! Links over Thunderbolt RDMA for rheon's builder, at either end: [`ThunderboltRdma`] makes a link between two ranks, its small channel
//! without copies, on any backend that pins memory and combines replies where they landed; [`RoutedRdma`] makes a rank's links over a
//! routed set, on any backend.

use std::{
    sync::{
        Arc, Mutex, PoisonError,
        atomic::{AtomicU64, Ordering},
    },
    time::Instant,
};

use jaccl_rs::Link as JacclLink;
use rheon::{
    Backend, Error, Result,
    builder::{
        MakeRequesting, MakeServing, Requesting, ServingLink, link::MakeLink,
        sections::LinkSettings,
    },
    layers::moe::MoeCombinePlaced,
    parallel_expert::{Copied, Landing},
    ranks::SHUTDOWN,
};
use serde_json::{Value, json};

use crate::{
    Config, Copies, Counts, Holds, Link, Measuring, Own, PeerLink, PeerTimes, RdmaBackend,
    RdmaLink, Returned, Routed, RoutedError, Set, Slots, Traffic, Zero,
};

/// A link to the other host over Thunderbolt RDMA, its small channel without copies landing in backend `B`'s memory.
pub type RdmaZero<B> = Link<RdmaLink, Zero<B, RdmaLink>>;

/// The link's slots, as `settings` say.
pub const fn slots(settings: &LinkSettings) -> Slots {
    Slots {
        large: settings.large_frames,
        small: settings.small_frames,
    }
}

/// Makes one link over Thunderbolt RDMA, at either end, its small channel without copies landing in the backend's memory.
///
/// A rank reaches one other with it: each of a link's channels, two with the small one, takes a queue pair of the provider's
/// budget for a process.
#[derive(Clone, Debug)]
pub struct ThunderboltRdma(Reaches);

/// How an end of a link reaches the other.
#[derive(Clone, Debug)]
enum Reaches {
    /// As JACCL's environment says.
    Environment,
    /// Through this host's `device`, set up at `routing`, where the routing end listens.
    Direct { device: String, routing: String },
}

impl ThunderboltRdma {
    /// The link that JACCL's environment says: `JACCL_RANK`, `JACCL_IBV_DEVICES` and `JACCL_COORDINATOR`, read when it connects.
    pub const fn from_env() -> Self {
        Self(Reaches::Environment)
    }

    /// The link through `device`, this host's RDMA device that the other is connected to, set up over the network at `routing`, the
    /// routing end's `host:port`, and its next port.
    pub fn direct(device: impl Into<String>, routing: impl Into<String>) -> Self {
        Self(Reaches::Direct {
            device: device.into(),
            routing: routing.into(),
        })
    }

    /// Connects the end that sends requests if `asks`, or the one that serves them.
    fn connect<B: MoeCombinePlaced>(
        self,
        backend: &Arc<B>,
        settings: &LinkSettings,
        asks: bool,
    ) -> Result<RdmaZero<B>> {
        let slots = slots(settings);
        match self.0 {
            Reaches::Environment => Link::connect_zero_copy(slots, asks, backend),
            Reaches::Direct { device, routing } => {
                let config = pair(&device, routing, asks)?;
                let rdma = &mut RdmaBackend::new().map_err(Error::backend)?;
                Link::connect_zero_copy_on(rdma, &config, (slots, asks), backend)
            }
        }
    }
}

/// The two ends of a link, the routing one first, which listens at `routing`: this is that one if it `asks`. Each opens only its own
/// device, so either names its own both ways.
fn pair(device: &str, routing: String, asks: bool) -> Result<Config> {
    let through = || vec![device.to_owned()];
    let devices = vec![vec![vec![], through()], vec![through(), vec![]]];
    let config = Config::new(usize::from(!asks), devices).map_err(Error::backend)?;
    Ok(config.with_coordinator(routing))
}

impl MakeLink for ThunderboltRdma {
    type Settings = LinkSettings;
}

impl<B: MoeCombinePlaced> MakeRequesting<B> for ThunderboltRdma {
    type Link = RdmaZero<B>;

    fn requesting(self, backend: &Arc<B>, settings: &LinkSettings) -> Result<Self::Link> {
        self.connect(backend, settings, true)
    }
}

impl<B: MoeCombinePlaced> MakeServing<B> for ThunderboltRdma {
    type Link = RdmaZero<B>;

    fn serving(self, backend: &Arc<B>, settings: &LinkSettings) -> Result<Self::Link> {
        self.connect(backend, settings, false)
    }
}

/// Whatever opened its devices, and whatever holds it.
impl<B: MoeCombinePlaced, L: JacclLink + 'static, H: Holds<L>> Requesting<B>
    for Link<L, Zero<B, L>, H>
{
    type Exchange = Landing;
    type Counts = Counts;

    fn counts(&self) -> Option<Arc<Counts>> {
        Self::counts(self)
    }

    fn report(counts: &Counts) -> Value {
        let n = |count: &AtomicU64| count.load(Ordering::Relaxed);
        json!({"landed": n(&counts.landed), "no_credit": n(&counts.no_credit), "no_part": n(&counts.no_part),
            "moved_to_large": n(&counts.moved), "parts_lost": n(&counts.lost)})
    }

    fn close(self, until: Option<Instant>) -> Result<()> {
        Self::close(self, until)
    }
}

impl<B: MoeCombinePlaced, L: JacclLink + 'static, H: Holds<L>> ServingLink<B>
    for Link<L, Zero<B, L>, H>
{
    type Reads = Landing;

    fn in_place(&self) -> u64 {
        Self::counts(self).map_or(0, |counts| counts.in_place.load(Ordering::Relaxed))
    }

    fn close(self, until: Option<Instant>) -> Result<()> {
        Self::close(self, until)
    }
}

/// The environment-selected RDMA channels with host copies on both channels at this end.
#[derive(Clone, Copy, Debug)]
pub struct CopiedRdma;

impl MakeLink for CopiedRdma {
    type Settings = LinkSettings;
}

impl<B: Backend> MakeRequesting<B> for CopiedRdma {
    type Link = Link;

    fn requesting(self, _: &Arc<B>, settings: &LinkSettings) -> Result<Link> {
        Link::connect(slots(settings), true)
    }
}

impl<B: Backend> MakeServing<B> for CopiedRdma {
    type Link = Link;

    fn serving(self, _: &Arc<B>, settings: &LinkSettings) -> Result<Link> {
        Link::connect(slots(settings), false)
    }
}

/// What holds the channel of a link between two ranks, which it shares with links to no other: unlike a routed set's.
trait OfPair {}

impl<L: JacclLink> OfPair for Own<L> {}

impl<L: JacclLink + 'static> OfPair for Returned<L> {}

/// Whatever opened its devices, and whichever of the two holds it.
impl<B: Backend, L: JacclLink + 'static, H: Holds<L> + OfPair> Requesting<B>
    for Link<L, Copies, H>
{
    type Exchange = Copied;
    type Counts = Traffic;

    fn counts(&self) -> Option<Arc<Traffic>> {
        Some(Arc::clone(self.traffic()))
    }

    fn report(counts: &Traffic) -> Value {
        counts.request_report()
    }

    fn close(self, until: Option<Instant>) -> Result<()> {
        Self::close(self, until)
    }
}

impl<B: Backend, L: JacclLink + 'static, H: Holds<L> + OfPair> ServingLink<B>
    for Link<L, Copies, H>
{
    type Reads = Copied;

    fn in_place(&self) -> u64 {
        0
    }

    fn report(&self) -> Value {
        let traffic = self.traffic();
        json!({"answered": traffic.answered.load(Ordering::Relaxed),
            "sent_bytes": traffic.sent.load(Ordering::Relaxed),
            "received_bytes": traffic.received.load(Ordering::Relaxed)})
    }

    fn close(self, until: Option<Instant>) -> Result<()> {
        Self::close(self, until)
    }
}

/// What opens RDMA devices for links and sets: those of Thunderbolt ports ([`Rdma`]), or `jaccl-rs`'s in-process fabric.
pub trait OpensRdma: Clone + Send + Sync + 'static {
    /// The physical links that it opens.
    type Link: JacclLink + 'static;

    /// What opens one device after another.
    type Backend: jaccl_rs::Backend<Link = Self::Link>;

    /// Gives it. On Linux, receives go into memory that the driver maps, and sends are staged in it, as `mapped` says.
    fn backend(&self, mapped: [bool; 2]) -> Result<Self::Backend>;
}

/// Over Thunderbolt RDMA.
#[derive(Clone, Copy, Debug, Default)]
pub struct Rdma;

impl OpensRdma for Rdma {
    type Link = RdmaLink;
    type Backend = RdmaBackend;

    fn backend(&self, [receives, staging]: [bool; 2]) -> Result<RdmaBackend> {
        let backend = RdmaBackend::new().map_err(Error::backend)?;
        Ok(backend
            .with_mapped_buffers(receives)
            .with_mapped_staging(staging))
    }
}

/// On `jaccl-rs`'s in-process fabric, for tests.
#[cfg(feature = "fake")]
#[derive(Clone)]
pub struct OnFabric(pub Arc<jaccl_rs::fake::Fabric>);

#[cfg(feature = "fake")]
impl OpensRdma for OnFabric {
    type Link = jaccl_rs::fake::FakeLink;
    type Backend = jaccl_rs::fake::FakeBackend;

    fn backend(&self, _: [bool; 2]) -> Result<jaccl_rs::fake::FakeBackend> {
        Ok(self.0.backend())
    }
}

impl Routed {
    /// Its slots, whether it is measured, and on Linux its memory and its router's CPU, as `settings` say.
    #[must_use]
    pub fn tuned(self, settings: &LinkSettings) -> Self {
        let [receives, staging] = settings.mapped;
        let mut tuned = self
            .frames(settings.routed_frames)
            .mapped(receives, staging);
        if settings.measure {
            tuned = tuned.measured(Measuring::default());
        }
        if let Some(cpu) = settings.router_cpu {
            tuned = tuned.router_cpu(cpu);
        }
        tuned
    }
}

/// What a rank's values share: the set, once the first of them connects it, and how many of them haven't been made or dropped.
struct Connection<O: OpensRdma> {
    unconnected: Option<(Routed, O)>,
    set: Option<Set<O::Link>>,
    left: usize,
}

/// Makes one of a rank's links over its routed set, at either end, on any backend: [`RoutedRdma::peers`] gives one for each of the
/// rank's logical peers, in the order the builder numbers ranks. The first that the builder makes connects the set, with the link
/// settings it is given; each takes its own link from it; the set's handle is closed once every one is made or dropped.
pub struct RoutedRdma<O: OpensRdma = Rdma> {
    connection: Arc<Mutex<Connection<O>>>,
    peer: usize,
}

impl RoutedRdma {
    /// One for each of `routed`'s logical peers, in its order, over Thunderbolt RDMA.
    pub fn peers(routed: Routed) -> Vec<Self> {
        Self::peers_by(routed, Rdma)
    }
}

impl<O: OpensRdma> RoutedRdma<O> {
    /// One for each of `routed`'s logical peers, in its order, over what `opens` its devices.
    pub fn peers_by(routed: Routed, opens: O) -> Vec<Self> {
        let peers = routed.peers().to_vec();
        let connection = Arc::new(Mutex::new(Connection {
            unconnected: Some((routed, opens)),
            set: None,
            left: peers.len(),
        }));
        let each = peers.into_iter().map(|peer| Self {
            connection: Arc::clone(&connection),
            peer,
        });
        each.collect()
    }

    /// The link to its peer, connecting the set first if no other has, as `settings` say.
    fn link(self, settings: &LinkSettings) -> Result<PeerLink<O::Link>> {
        let mut connection = self
            .connection
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if connection.set.is_none() {
            let (routed, opens) = (connection.unconnected.take())
                .ok_or_else(|| Error::link_lost(RoutedError::ConnectionFailed))?;
            connection.set = Some(routed.tuned(settings).connect_over(&opens)?);
        }
        let set = connection
            .set
            .as_ref()
            .ok_or_else(|| Error::contract(RoutedError::NoSet))?;
        set.link(self.peer)
    }
}

/// Its set's handle closes with the last of a rank's values, made or not.
impl<O: OpensRdma> Drop for RoutedRdma<O> {
    fn drop(&mut self) {
        let mut connection = self
            .connection
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        connection.left = connection.left.saturating_sub(1);
        if connection.left == 0
            && let Some(set) = connection.set.take()
        {
            // The links taken hold the set, so closing its handle only lets go of it; if they have closed already, this closes the set,
            // with every other rank, by a rank's shutdown deadline.
            drop(set.close(Some(Instant::now() + SHUTDOWN)));
        }
    }
}

impl<O: OpensRdma> MakeLink for RoutedRdma<O> {
    type Settings = LinkSettings;
}

impl<B: Backend, O: OpensRdma> MakeRequesting<B> for RoutedRdma<O> {
    type Link = PeerLink<O::Link>;

    fn requesting(self, _: &Arc<B>, settings: &LinkSettings) -> Result<Self::Link> {
        self.link(settings)
    }
}

impl<B: Backend, O: OpensRdma> MakeServing<B> for RoutedRdma<O> {
    type Link = PeerLink<O::Link>;

    fn serving(self, _: &Arc<B>, settings: &LinkSettings) -> Result<Self::Link> {
        self.link(settings)
    }
}

impl Traffic {
    /// Request-side counters shared by direct and routed links.
    fn request_report(&self) -> Value {
        let n = |count: &AtomicU64| count.load(Ordering::Relaxed);
        json!({"requests": n(&self.requests), "replies": n(&self.replies), "failures": n(&self.failures),
            "sent_bytes": n(&self.sent), "received_bytes": n(&self.received)})
    }
}

/// What a link over a routed set reports: what it carried, and its peer's times if they were measured.
#[derive(Debug)]
pub struct PeerCounts {
    /// What it carried.
    pub traffic: Arc<Traffic>,
    /// Its peer's times, measured when the set started.
    pub measured: Option<PeerTimes>,
    /// The CPUs its set's router runs on, read back, if it was set onto one.
    pub router_cpus: Option<Vec<usize>>,
}

impl<B: Backend, P: JacclLink + 'static> Requesting<B> for PeerLink<P> {
    type Exchange = Copied;
    type Counts = PeerCounts;

    fn counts(&self) -> Option<Arc<PeerCounts>> {
        Some(Arc::new(PeerCounts {
            traffic: Arc::clone(self.traffic()),
            measured: self.measured(),
            router_cpus: self.router_cpus().map(<[usize]>::to_vec),
        }))
    }

    fn report(counts: &PeerCounts) -> Value {
        let mut report = counts.traffic.request_report();
        let measured = counts.measured.map(|times| {
            let micros = times.round_trip.map(|time| time.as_secs_f64() * 1e6);
            json!({"round_trip_us_p50_p99": micros, "bytes_per_second": times.bytes_per_second})
        });
        report["measured"] = json!(measured);
        report["router_cpus"] = json!(counts.router_cpus);
        report
    }

    fn close(self, until: Option<Instant>) -> Result<()> {
        Self::close(self, until)
    }
}

impl<B: Backend, P: JacclLink + 'static> ServingLink<B> for PeerLink<P> {
    type Reads = Copied;

    fn in_place(&self) -> u64 {
        0
    }

    fn report(&self) -> Value {
        json!({"router_cpus": self.router_cpus()})
    }

    fn close(self, until: Option<Instant>) -> Result<()> {
        Self::close(self, until)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_direct_link_is_a_pair_whose_ends_each_name_their_own_device() {
        for (asks, rank, device) in [(true, 0, "rdma_en3"), (false, 1, "rdma_en5")] {
            let config = pair(device, "10.0.0.1:4000".into(), asks).unwrap();
            assert_eq!((config.rank(), config.size()), (rank, 2));
            assert!(config.is_valid_mesh());
            assert_eq!(config.device(0, 1), Some(device));
            assert_eq!(config.device(1, 0), Some(device));
            assert_eq!(config.coordinator(), Some("10.0.0.1:4000"));
        }
    }
}
