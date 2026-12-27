//! `jaccl-rs`'s kinds of network as rheon's builder connects them for hosts that have joined a leader: routed sets, and pairs.
//!
//! What sets a network up goes over streams between its hosts, so none has an address to be given. Its first host says to the others what
//! they have to have in common.

use std::{
    collections::BTreeSet,
    fmt,
    hash::{BuildHasher as _, RandomState},
    io::{self, Read, Write},
    net::{IpAddr, Ipv4Addr, Shutdown, SocketAddrV4, TcpListener, TcpStream},
    sync::{
        Arc, Mutex, MutexGuard, PoisonError,
        atomic::{AtomicU64, AtomicUsize, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

use jaccl_rs::{
    Channel, ChannelBuilder, ChannelOptions, Link as JacclLink, Ready, SetupContext, ZeroCopy,
    wire::MAX_POSTED_FRAMES,
};
use rheon::{
    Backend,
    builder::network::{Closed, Connects, ConnectsOn, Control, Member, Partner},
    layers::moe::MoeCombinePlaced,
};
use rheon_cluster::{Forms, NetworkKind, Paths, Wires};
use rheon_core::{Error, Result};

use crate::{
    Config, Copies, FRAME, Holds, JacclPair, JacclPairCopied, JacclRouted, Link, PeerLink, Routed,
    SLOTS, Set, SetsUp, Slots, Which, Zero,
    builder::{OpensRdma, Rdma},
    lost,
    network::device_at,
    routed::{Ends, close_whole, posted},
};

/// Bytes of a pair's slots at one end, cut as `slots` say, of the end that `asks` or serves: those that it receives in, and those that it sends
/// from, which are as large as the other's. The small channel receives in `pinned` bytes, if replies land there.
fn kept(slots: Slots, asks: bool, pinned: Option<usize>) -> u64 {
    let small = slots.small.map_or(0, |[request, reply]| {
        let (own, theirs) = if asks {
            (reply, request)
        } else {
            (request, reply)
        };
        pinned.unwrap_or(SLOTS * own * FRAME) + SLOTS * theirs * FRAME
    });
    (2 * SLOTS * slots.large * FRAME + small) as u64
}

/// Bytes of the frames that a channel may have posted, one way.
const POSTED: u64 = (MAX_POSTED_FRAMES * FRAME) as u64;

/// A network that can't be connected as it was asked for.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum SetUpError {
    /// This host has no RDMA device at the port to another.
    #[error("no RDMA device at the port to host {0}")]
    NoDevice(String),
    /// Two hosts have one link over a network.
    #[error("host {0} is to be asked and to be served over one network, which has one link to it")]
    Twice(String),
    /// `jaccl-rs` reads a coordinator's address as one of IPv4.
    #[error("the hosts of a routed set reach each other over IPv4, and {0} isn't of that")]
    NotIpv4(IpAddr),
    /// Nothing is passed on over a pair.
    #[error("a pair passes nothing on, so both of its hosts talk")]
    PassesOn,
    /// The channel for everything is set up once, and first.
    #[error("a link's first channel was set up already")]
    Again,
}

/// The kind `K` over what `O` opens, instead of over Thunderbolt RDMA: for tests, `jaccl-rs`'s in-process fabric.
#[derive(Clone, Copy, Debug, Default)]
pub struct Over<K, O = Rdma> {
    kind: K,
    opens: O,
}

impl<K, O> Over<K, O> {
    /// Of `kind`, over what `opens` its devices.
    pub const fn new(kind: K, opens: O) -> Self {
        Self { kind, opens }
    }
}

impl<K: NetworkKind, O> NetworkKind for Over<K, O> {
    const NAME: &'static str = K::NAME;

    const FORMS: Forms = K::FORMS;

    type Interface = K::Interface;

    fn paths(wires: &Wires<'_>) -> rheon_cluster::Result<Paths> {
        K::paths(wires)
    }
}

/// What a kind does over Thunderbolt RDMA.
macro_rules! over_thunderbolt {
    ($kind:ident $(: $needs:ident)?) => {
        impl Connects for $kind {
            type Control = <Over<Self> as Connects>::Control;

            fn control(&self, member: &Member) -> Self::Control {
                Over::new(*self, Rdma).control(member)
            }

            fn forward(
                &self,
                member: &Member,
                control: &Self::Control,
            ) -> Result<()> {
                Over::new(*self, Rdma).forward(member, control)
            }
        }

        impl<B: Backend $(+ $needs)?> ConnectsOn<B> for $kind {
            type Link = <Over<Self> as ConnectsOn<B>>::Link;

            fn connect(
                &self,
                member: &Member,
                control: &Self::Control,
                backend: &Arc<B>,
            ) -> Result<Vec<Self::Link>> {
                Over::new(*self, Rdma).connect(member, control, backend)
            }
        }
    };
}

over_thunderbolt!(JacclRouted);
over_thunderbolt!(JacclPair: MoeCombinePlaced);
over_thunderbolt!(JacclPairCopied);

/// What ends a routed set, and keeps it until it closes.
pub struct SetControl<L: JacclLink + 'static> {
    ends: Ends,
    set: Arc<Mutex<Option<Box<Set<L>>>>>,
    keeps: Arc<AtomicU64>,
}

impl<L: JacclLink + 'static> Clone for SetControl<L> {
    fn clone(&self) -> Self {
        Self {
            ends: self.ends.clone(),
            set: Arc::clone(&self.set),
            keeps: Arc::clone(&self.keeps),
        }
    }
}

impl<L: JacclLink + 'static> SetControl<L> {
    /// Keeps `set`, which `member` connected, its links here receiving in slots of `frames` frames. Each of its cables here, and each link to a
    /// host that it talks to, keeps slots to receive in and to send from; those to send from are as large as the other end's, and no more than
    /// may be posted.
    fn keep(&self, set: Set<L>, member: &Member, frames: usize) {
        let place = member.place();
        let cables = member.wiring().joints.iter();
        let cables = cables.filter(|joint| joint.hosts.contains(&place)).count() as u64;
        let links = member
            .partners()
            .into_iter()
            .map(|_| posted(frames) + POSTED);
        let keeps = 2 * cables * POSTED + links.sum::<u64>();
        self.keeps.store(keeps, Ordering::Release);
        *self.lock() = Some(Box::new(set));
    }

    fn lock(&self) -> MutexGuard<'_, Option<Box<Set<L>>>> {
        self.set.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl<L: JacclLink + 'static> Control for SetControl<L> {
    fn abort(&self, why: &str) {
        self.ends.abort(why);
    }

    fn lost(&self) -> Option<Error> {
        self.ends.lost()
    }

    fn keeps(&self) -> u64 {
        self.keeps.load(Ordering::Acquire)
    }

    fn close(&self, until: Instant) -> Closed {
        // Not under the lock, as it may take until then.
        let set = self.lock().take();
        let Some(set) = set else {
            return self.lost().map_or(Closed::InOrder, Closed::Failed);
        };
        match close_whole(set, until) {
            Ok(closed) => closed.map_or_else(Closed::Failed, |()| Closed::InOrder),
            Err(held) => {
                *self.lock() = Some(held);
                Closed::Held
            }
        }
    }
}

impl<O: OpensRdma> Connects for Over<JacclRouted, O> {
    type Control = SetControl<O::Link>;

    fn control(&self, _: &Member) -> SetControl<O::Link> {
        SetControl {
            ends: Ends::default(),
            set: Arc::default(),
            keeps: Arc::default(),
        }
    }

    fn forward(&self, member: &Member, control: &SetControl<O::Link>) -> Result<()> {
        let set = routed(member, &self.kind, &control.ends, &self.opens)?;
        control.keep(set, member, self.kind.slot_frames());
        Ok(())
    }
}

impl<B: Backend, O: OpensRdma> ConnectsOn<B> for Over<JacclRouted, O> {
    type Link = PeerLink<O::Link>;

    fn connect(
        &self,
        member: &Member,
        control: &SetControl<O::Link>,
        _: &Arc<B>,
    ) -> Result<Vec<Self::Link>> {
        let set = routed(member, &self.kind, &control.ends, &self.opens)?;
        let links = (member.partners().iter())
            .map(|partner| set.link(partner.place))
            .collect::<Result<_>>()?;
        control.keep(set, member, self.kind.slot_frames());
        Ok(links)
    }
}

/// Connects the routed set that `member` is of, tuned as `kind` is, over what `opens` its devices, until `ends` end it.
fn routed<O: OpensRdma>(
    member: &Member,
    kind: &JacclRouted,
    ends: &Ends,
    opens: &O,
) -> Result<Set<O::Link>> {
    let hosts = &member.wiring().hosts;
    let mut peers = BTreeSet::new();
    let partners = member.partners();
    if let Some(twice) = partners.iter().find(|partner| !peers.insert(partner.place)) {
        let host = hosts[twice.place].clone();
        return Err(Error::request(SetUpError::Twice(host)));
    }
    let devices = devices(member)?;

    // The first host is asked at a port of the system's, which it keeps.
    let cx = setup(member, ends);
    let (says, at, listener) = if member.place() == 0 {
        let streams = (1..hosts.len()).map(|other| member.stream(other, "coordinator"));
        let streams = streams.collect::<Result<Vec<_>>>()?;
        let met: io::Result<Vec<_>> = (streams.iter())
            .map(|stream| Ok(stream.local_addr()?.ip()))
            .collect();
        let met = met.map_err(Error::link_lost)?;
        let (own, listens) = own_address(&met)?;
        let listener = TcpListener::bind((listens, 0)).map_err(Error::backend)?;
        let port = listener.local_addr().map_err(Error::backend)?.port();

        // A generation, which no other set has.
        let drawn = RandomState::new().hash_one(());
        let says = [drawn, u64::from(port), u64::from(kind.is_measured())];
        for stream in streams {
            say(&stream, says, &cx)?;
        }
        (says, own, Some(listener))
    } else {
        let stream = member.stream(0, "coordinator")?;
        let says = hear(&stream, &cx)?;
        let first = stream.peer_addr().map_err(Error::link_lost)?;
        (says, ipv4(first.ip())?, None)
    };
    let [generation, port, measure] = says;
    let port = u16::try_from(port).map_err(Error::link_lost)?;

    let config = Config::new(member.place(), devices).map_err(Error::backend)?;
    let config = config.with_coordinator(SocketAddrV4::new(at, port).to_string());
    let kind = match measure {
        0 => kind.unmeasured(),
        _ => kind.measured(),
    };
    let mut routed = Routed::new(config, generation, partners.iter().map(|p| p.place))
        .tuned_as(&kind)
        .setup(member.until().saturating_duration_since(Instant::now()))
        .ended_by(ends);
    if let Some(listener) = listener {
        routed = routed.listener(listener);
    }
    routed.connect_over(opens)
}

/// Which device leads from each host to each, as `jaccl-rs` has it. A host opens only its own, so the others' are named for their ports.
fn devices(member: &Member) -> Result<Vec<Vec<Vec<String>>>> {
    let wiring = member.wiring();
    let count = wiring.hosts.len();
    let mut devices = vec![vec![Vec::new(); count]; count];
    for joint in &wiring.joints {
        for (own, other) in [(0, 1), (1, 0)] {
            let [from, to] = [joint.hosts[own], joint.hosts[other]];
            let device = if from == member.place() {
                device(member, to)?
            } else {
                let port = joint.ports.as_ref().map(|ports| ports[own].clone());
                port.unwrap_or_default()
            };
            devices[from][to] = vec![device];
        }
    }
    Ok(devices)
}

/// This host's device that leads to the host at `place`.
fn device(member: &Member, place: usize) -> Result<String> {
    let device = member.port(place).and_then(device_at);
    device.ok_or_else(|| {
        let host = member.wiring().hosts[place].clone();
        Error::request(SetUpError::NoDevice(host))
    })
}

/// Where this host reaches itself, of the addresses at which the others `met` it: where the first of them did. And where it listens for them
/// all: there alone, if each met it there, else at every address.
///
/// On macOS another program may bind one address at a port that is held at every address, and then takes what connects there.
fn own_address(met: &[IpAddr]) -> Result<(Ipv4Addr, Ipv4Addr)> {
    let own = met.first().copied().map_or(Ok(Ipv4Addr::LOCALHOST), ipv4)?;
    let all_there = met.iter().all(|at| at.to_canonical() == IpAddr::V4(own));
    let listens = if all_there {
        own
    } else {
        Ipv4Addr::UNSPECIFIED
    };
    Ok((own, listens))
}

/// `address`, if it is one of IPv4, however it is written.
fn ipv4(address: IpAddr) -> Result<Ipv4Addr> {
    match address.to_canonical() {
        IpAddr::V4(address) => Ok(address),
        IpAddr::V6(_) => Err(Error::request(SetUpError::NotIpv4(address))),
    }
}

/// The setup of the network that `member` is of, until `ends` end it.
fn setup(member: &Member, ends: &Ends) -> SetupContext {
    SetupContext::new(Some(member.until()), Some(ends.cancel.clone()))
}

/// Says `numbers` over `stream`, as the first host of a network does to another, unless `cx` ends before.
fn say<const N: usize>(stream: &TcpStream, numbers: [u64; N], cx: &SetupContext) -> Result<()> {
    let bytes: Vec<_> = numbers.into_iter().flat_map(u64::to_le_bytes).collect();
    during(stream, cx, |stream| stream.write_all(&bytes))
}

/// The numbers that the first host says over `stream`, unless `cx` ends before.
fn hear<const N: usize>(stream: &TcpStream, cx: &SetupContext) -> Result<[u64; N]> {
    during(stream, cx, |stream| {
        let mut numbers = [0; N];
        for number in &mut numbers {
            let mut bytes = [0; 8];
            stream.read_exact(&mut bytes)?;
            *number = u64::from_le_bytes(bytes);
        }
        Ok(numbers)
    })
}

/// What `exchange` gives, which reads or writes `stream` until `cx` ends. The stream blocks without a deadline again after it.
fn during<T>(
    stream: &TcpStream,
    cx: &SetupContext,
    exchange: impl FnOnce(&mut During<'_>) -> io::Result<T>,
) -> Result<T> {
    let ends = stream.try_clone().map_err(Error::link_lost)?;
    let registered = cx.on_cancel(Box::new(move || drop(ends.shutdown(Shutdown::Both))));
    let exchanged = exchange(&mut During { stream, cx });
    drop(registered);

    // That the setup ended is why, whatever came of it here.
    cx.remaining().map_err(lost)?;
    let blocks = |()| {
        stream.set_read_timeout(None)?;
        stream.set_write_timeout(None)
    };
    let exchanged = exchanged.and_then(|exchanged| blocks(()).map(|()| exchanged));
    exchanged.map_err(Error::link_lost)
}

/// A stream while a network is set up: every read and write of it ends by the setup's deadline.
struct During<'a> {
    stream: &'a TcpStream,
    cx: &'a SetupContext,
}

impl During<'_> {
    /// What is left, and never nothing, which a socket takes for no deadline.
    fn left(&self) -> io::Result<Option<Duration>> {
        let left = self.cx.remaining().map_err(io::Error::other)?;
        Ok(left.map(|left| left.max(Duration::from_millis(1))))
    }
}

impl Read for During<'_> {
    fn read(&mut self, into: &mut [u8]) -> io::Result<usize> {
        self.stream.set_read_timeout(self.left()?)?;
        self.stream.read(into)
    }
}

impl Write for During<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.stream.set_write_timeout(self.left()?)?;
        self.stream.write(bytes)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// What ends a pair's link, and closes its channels once the link has given them back.
pub struct PairControl<L: JacclLink + 'static> {
    ends: Ends,
    lent: Arc<Lent<L>>,
}

impl<L: JacclLink + 'static> Clone for PairControl<L> {
    fn clone(&self) -> Self {
        Self {
            ends: self.ends.clone(),
            lent: Arc::clone(&self.lent),
        }
    }
}

/// The channels of a pair: with its link, or given back.
struct Lent<L: JacclLink + 'static> {
    /// Those given back, in the order in which they are closed.
    back: Mutex<Vec<Channel<L>>>,
    /// How many links have some.
    out: AtomicUsize,
    /// Bytes of their slots.
    keeps: AtomicU64,
}

impl<L: JacclLink + 'static> Lent<L> {
    fn back(&self) -> MutexGuard<'_, Vec<Channel<L>>> {
        self.back.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl<L: JacclLink + 'static> Control for PairControl<L> {
    fn abort(&self, why: &str) {
        self.ends.abort(why);
    }

    fn lost(&self) -> Option<Error> {
        self.ends.lost()
    }

    fn keeps(&self) -> u64 {
        self.lent.keeps.load(Ordering::Acquire)
    }

    fn close(&self, until: Instant) -> Closed {
        while self.lent.out.load(Ordering::Acquire) > 0 {
            if Instant::now() >= until {
                return Closed::Held;
            }
            thread::sleep(Duration::from_millis(1));
        }

        let channels: Vec<_> = self.lent.back().drain(..).collect();
        // Those of a pair that has failed are let go of as they drop.
        if let Some(error) = self.lost() {
            return Closed::Failed(error);
        }
        for channel in channels {
            if let Err(error) = channel.close(Some(until)) {
                return Closed::Failed(lost(error));
            }
        }
        Closed::InOrder
    }
}

/// The channel for everything of a pair's link, which gives its channels back to its network as it closes.
pub struct Returned<L: JacclLink + 'static> {
    channel: Option<Channel<L>>,
    lent: Arc<Lent<L>>,
    ends: Ends,
}

impl<L: JacclLink + 'static> Holds<L> for Returned<L> {
    fn channel(&self) -> &Channel<L> {
        let channel = self.channel.as_ref();
        channel.expect("a link holds its channel until it closes")
    }

    /// The network closes them, in its turn.
    fn close(mut self, small: Option<Channel<L>>, _: Option<Instant>) -> Result<()> {
        let mut back = self.lent.back();
        back.extend(small);
        back.extend(self.channel.take());
        Ok(())
    }

    fn abort(&self, why: &str) {
        self.ends.domain.abort(why);
    }

    fn give_up(&self, why: &str) {
        self.abort(why);
    }
}

impl<L: JacclLink + 'static> Drop for Returned<L> {
    fn drop(&mut self) {
        drop(self.channel.take());
        self.lent.out.fetch_sub(1, Ordering::AcqRel);
    }
}

impl<L: JacclLink + 'static> fmt::Debug for Returned<L> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Returned").finish_non_exhaustive()
    }
}

/// Sets a pair's channels up, each over a stream of its own.
struct Met<'a, O: OpensRdma> {
    member: &'a Member,
    other: usize,
    /// The first stream, which is met before anything is opened.
    first: Option<TcpStream>,
    device: String,
    backend: O::Backend,
    control: &'a PairControl<O::Link>,
    cx: SetupContext,
}

impl<O: OpensRdma> SetsUp<O::Link> for Met<'_, O> {
    type Holds = Returned<O::Link>;

    fn hold(&self, large: Channel<O::Link>) -> Returned<O::Link> {
        let PairControl { ends, lent } = self.control.clone();
        lent.out.fetch_add(1, Ordering::AcqRel);
        Returned {
            channel: Some(large),
            lent,
            ends,
        }
    }

    fn channel(
        &mut self,
        which: Which,
        options: &ChannelOptions,
        zero_copy: Option<&ZeroCopy>,
    ) -> Result<Channel<O::Link>> {
        let stream = match which {
            Which::Large => {
                (self.first.take()).ok_or_else(|| Error::contract(SetUpError::Again))?
            }
            Which::Small => self.member.stream(self.other, which.name())?,
        };
        let mut builder = ChannelBuilder::new(self.device.clone(), *options)
            .local_id(self.member.place() as u64)
            .expect_peer(self.other as u64)
            .failure_domain(&self.control.ends.domain);
        if let Some(mode) = zero_copy {
            builder = builder.zero_copy(mode.clone());
        }
        builder
            .connect(&mut self.backend, Ready(stream), &self.cx)
            .map_err(lost)
    }
}

/// Meets the other host of the pair that `member` is of, and settles the slots of both ends, which are the first host's: `slots`, if this is
/// that. Gives what sets the
/// link's channels up, those slots, and whether this end asks.
fn met<'a, O: OpensRdma>(
    member: &'a Member,
    slots: Slots,
    control: &'a PairControl<O::Link>,
    opens: &O,
) -> Result<(Met<'a, O>, Slots, bool)> {
    let (place, asks) = match member.partners()[..] {
        [Partner { place, asked }] => (place, asked),
        [] => return Err(Error::request(SetUpError::PassesOn)),
        [Partner { place, .. }, ..] => {
            let host = member.wiring().hosts[place].clone();
            return Err(Error::request(SetUpError::Twice(host)));
        }
    };
    let device = device(member, place)?;

    let cx = setup(member, &control.ends);
    let stream = member.stream(place, Which::Large.name())?;
    let slots = if member.place() == 0 {
        // Without a small channel, both of its numbers are none.
        let [request, reply] = slots.small.unwrap_or_default();
        let says = [slots.large, request, reply].map(|frames| frames as u64);
        say(&stream, says, &cx)?;
        slots
    } else {
        let [large, request, reply] = hear(&stream, &cx)?.map(frames);
        let (request, reply) = (request?, reply?);
        Slots {
            large: large?,
            small: (request > 0 || reply > 0).then_some([request, reply]),
        }
    };
    let met = Met {
        member,
        other: place,
        first: Some(stream),
        device,
        backend: opens.backend([false; 2])?,
        control,
        cx,
    };
    Ok((met, slots, asks))
}

/// A number of frames, as the first host said it.
fn frames(said: u64) -> Result<usize> {
    usize::try_from(said).map_err(Error::link_lost)
}

/// What both kinds of a pair do alike.
macro_rules! pair_connects {
    ($kind:ident) => {
        impl<O: OpensRdma> Connects for Over<$kind, O> {
            type Control = PairControl<O::Link>;

            fn control(&self, _: &Member) -> PairControl<O::Link> {
                PairControl {
                    ends: Ends::default(),
                    lent: Arc::new(Lent {
                        back: Mutex::default(),
                        out: AtomicUsize::new(0),
                        keeps: AtomicU64::new(0),
                    }),
                }
            }

            fn forward(&self, _: &Member, _: &PairControl<O::Link>) -> Result<()> {
                Err(Error::request(SetUpError::PassesOn))
            }
        }
    };
}

pair_connects!(JacclPair);
pair_connects!(JacclPairCopied);

impl<B: Backend + MoeCombinePlaced, O: OpensRdma> ConnectsOn<B> for Over<JacclPair, O> {
    type Link = Link<O::Link, Zero<B, O::Link>, Returned<O::Link>>;

    fn connect(
        &self,
        member: &Member,
        control: &PairControl<O::Link>,
        backend: &Arc<B>,
    ) -> Result<Vec<Self::Link>> {
        let (mut met, slots, asks) = met(member, self.kind.slots(), control, &self.opens)?;
        let link = Link::set_up_zero_copy(&mut met, (slots, asks), backend)?;
        let keeps = kept(slots, asks, Some(link.pinned()));
        control.lent.keeps.store(keeps, Ordering::Release);
        Ok(vec![link])
    }
}

impl<B: Backend, O: OpensRdma> ConnectsOn<B> for Over<JacclPairCopied, O> {
    type Link = Link<O::Link, Copies, Returned<O::Link>>;

    fn connect(
        &self,
        member: &Member,
        control: &PairControl<O::Link>,
        _: &Arc<B>,
    ) -> Result<Vec<Self::Link>> {
        let (mut met, slots, asks) = met(member, self.kind.slots(), control, &self.opens)?;
        let link = Link::set_up(&mut met, slots, asks)?;
        control
            .lent
            .keeps
            .store(kept(slots, asks, None), Ordering::Release);
        Ok(vec![link])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_set_listens_where_every_host_meets_it() {
        let one = Ipv4Addr::new(192, 0, 2, 1);
        let other = Ipv4Addr::new(198, 51, 100, 1);
        let mapped = |at: Ipv4Addr| IpAddr::V6(at.to_ipv6_mapped());

        for met in [vec![one.into()], vec![one.into(), mapped(one)]] {
            assert_eq!(own_address(&met).unwrap(), (one, one));
        }

        let met = [mapped(one), other.into()];
        assert_eq!(own_address(&met).unwrap(), (one, Ipv4Addr::UNSPECIFIED));
    }
}
