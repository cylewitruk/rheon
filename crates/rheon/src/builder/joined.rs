//! An engine that other hosts join, whose devices its parts then use: [`joined_at`](super::Builder::joined_at).
//!
//! ```ignore
//! let desk = Host::local("desk").memory_gib(40);
//! let gpu = desk.device(Metal::new()).host_memory();
//! let shelf = Host::remote("shelf");
//! let other = shelf.device("metal");
//! desk.port(Rdma::device("rdma_en5")).leads_to(&shelf);
//!
//! let ready = Engine::for_model::<M>()
//!     .with_tensors(tensors.stored_as::<Affine>())
//!     .on(&gpu)
//!     .with_experts(|experts| {
//!         experts
//!             .cached_in(EqualSlots::with_room(gib(30)))
//!             .provided_by(ExpertPool::over(OwnDevice).and(&other).placed_by(HelperShare::of(0.5)))
//!     })
//!     .connecting(JacclRouted::new())
//!     .joined_at(Listen::tcp("0.0.0.0:7000"))
//!     .build()?;
//! ```
//!
//! The model's host leads. It opens its own devices and reads its model's files, then waits for the hosts that its ports lead to and those whose
//! devices are asked, each running a [`Worker`](super::Worker). It says which networks they connect, and once they have, everything is as over links
//! given by hand. The engine's [`finish`](super::ReadyRouted::finish) ends it on every host.
//!
//! A device of another host needs both steps:
//!
//! ```compile_fail,E0277
//! # use rheon::{Dense, Engine, builder::{ExpertPool, provider::OwnDevice, store::EqualSlots}, cluster::{Device, Host, InMemory}, cpu::Cpu};
//! # use rheon::{family::Tensors, safetensors::Checkpoint, testing::MadeUpRouted};
//! # fn unjoined(cores: &Device<Cpu, InMemory>, tensors: Tensors<Checkpoint<Vec<u8>>>) {
//! let there = Host::remote("tower").device("gpu");
//! let ready = Engine::for_model::<MadeUpRouted>()
//!     .with_tensors(tensors.stored_as::<Dense>())
//!     .on(cores)
//!     .with_experts(|experts| {
//!         let pool = ExpertPool::over(OwnDevice).and(&there);
//!         experts.cached_in(EqualSlots::with_slots(8)).provided_by(pool)
//!     })
//!     .build();
//! # }
//! ```
//!
//! And kinds of network alone say nothing of where hosts join:
//!
//! ```compile_fail,E0277
//! # use rheon::{Dense, Engine, builder::{network::Connects, store::EqualSlots}, cluster::{Device, InMemory}, cpu::Cpu};
//! # use rheon::{family::Tensors, safetensors::Checkpoint, testing::MadeUpRouted};
//! # fn nowhere<K: Connects>(cores: &Device<Cpu, InMemory>, tensors: Tensors<Checkpoint<Vec<u8>>>, kinds: K) {
//! let ready = Engine::for_model::<MadeUpRouted>()
//!     .with_tensors(tensors.stored_as::<Dense>())
//!     .on(cores)
//!     .with_experts(|experts| experts.cached_in(EqualSlots::with_slots(8)))
//!     .connecting(kinds)
//!     .build();
//! # }
//! ```
//!
//! A dense model has nothing that other hosts could run:
//!
//! ```compile_fail,E0277
//! # use rheon::{Engine, builder::network::Connects, testing::MadeUp};
//! # fn dense<K: Connects>(kinds: K) {
//! let builder = Engine::for_model::<MadeUp>().connecting(kinds);
//! # }
//! ```

pub mod told;

use std::{
    collections::BTreeMap,
    error::Error as _,
    sync::{Arc, Mutex, OnceLock, PoisonError},
    time::{Duration, Instant},
};

use rheon_cluster::{
    DeviceId, Leg, Profile, RemoteDevice, Resolved, Topology,
    description::Host,
    join::{JoinError, Leading, Listen, Start as Begun},
};
use rheon_core::{Backend, Error, ExpertCatalog, ExpertKey, Result};
use rheon_parallel_expert::{Acknowledged, Offer, PIECE, Placement, Provides, Share};
use serde_json::{Map, Value, json};

use self::told::{Asked, Begins, Did, Ends, Says};
use super::{
    BuildError, BuildResult,
    ending::{behind, within_memory},
    link::Requesting,
    network::{
        Among, Connected, Connecting, Connects, ConnectsOn, Control, Limited, Linked, NetworkWork,
        Networks, StartError, Wiring,
    },
    placement::Owners,
    provider::{
        self, Asks, ExpertProvider, Reports, Room, SharedExperts, Start, StoredExperts, Targets,
    },
    remote::AskedError,
};
use crate::ranks::{RankError, SHUTDOWN};

/// How an engine reaches other hosts, as the builder is told: not at all ([`Alone`]), or as those that join it ([`Joined`]). It says what of
/// that the model's files are given, and what goes around the provider of its experts.
#[diagnostic::on_unimplemented(
    message = "`{Self}` doesn't say how other hosts are reached from a device of the backend `{B}`",
    note = "after `connecting(…)` comes `joined_at(…)`, where the other hosts join; and links of each of the kinds have to be ones that this backend asks over"
)]
pub trait Reaches<B: Backend> {
    /// What the model's files have of links to other hosts, which there are none of yet.
    type Links: Default;
    /// What provides the experts if `P` was chosen to.
    type Provider<P>;

    /// `provider`, which reaches other hosts so.
    fn around<P>(self, provider: P) -> Self::Provider<P>;
}

/// No other host: an engine's own, and links that it is given.
#[derive(Clone, Copy, Debug, Default)]
pub struct Alone;

/// No links to other hosts.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoLinks;

impl<B: Backend> Reaches<B> for Alone {
    type Links = NoLinks;
    type Provider<P> = P;

    fn around<P>(self, provider: P) -> P {
        provider
    }
}

/// The kinds of network that this host connects, before it is said where others join.
pub struct ConnectedBy<K>(pub K);

/// Hosts that join at an address, over networks of the kinds `K`.
pub struct Joined<K> {
    /// The kinds that this host connects, the preferred first.
    pub kinds: K,
    /// Where the others join.
    pub listen: Listen,
    /// How long they are waited for.
    pub waits: Waits,
}

/// How long hosts are waited for as an engine starts over several.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Waits {
    /// Within which every host has to have joined the one that leads.
    pub join: Duration,
    /// Within which a host's networks have to be connected, once it knows them.
    pub connect: Duration,
}

/// Five minutes each.
impl Default for Waits {
    fn default() -> Self {
        Self {
            join: Duration::from_mins(5),
            connect: Duration::from_mins(5),
        }
    }
}

/// When `limit` from now is over. One longer than a century is a century, as a clock doesn't go on for ever.
pub fn end_of(limit: Duration) -> Instant {
    const LONGEST: Duration = Duration::from_hours(100 * 365 * 24);
    Instant::now() + limit.min(LONGEST)
}

impl<B: Backend, K: ConnectsOn<B, Link: Requesting<B>>> Reaches<B> for Joined<K> {
    type Links = LinksTo<Among<K::Link>>;
    type Provider<P> = Leads<K, P>;

    fn around<P>(self, provider: P) -> Leads<K, P> {
        Leads {
            joined: self,
            provider,
        }
    }
}

/// Links to the devices of other hosts, by what is asked there, once these have joined.
pub struct LinksTo<L>(Mutex<LinkToEach<L>>);

/// A link to each of those that are asked.
type LinkToEach<L> = Vec<(Asks, Limited<L>)>;

impl<L> Default for LinksTo<L> {
    fn default() -> Self {
        Self(Mutex::default())
    }
}

impl<L> LinksTo<L> {
    /// Has `links` from now on.
    pub fn fill(&self, links: LinkToEach<L>) {
        *self.0.lock().unwrap_or_else(PoisonError::into_inner) = links;
    }

    /// The link to who does what is `asked`. Fails if there is none, or it was taken.
    pub fn take(&self, asked: &Asks) -> Result<Limited<L>> {
        let mut links = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        let place = links.iter().position(|(asks, _)| asks == asked);
        let place =
            place.ok_or_else(|| Error::contract(JoinedError::NoLink(asked.device.to_string())))?;
        Ok(links.swap_remove(place).1)
    }
}

/// Files that have a place for links to other hosts ([`LinksTo`]).
pub trait HasLinks<L> {
    /// It.
    fn links(&self) -> &LinksTo<L>;
}

/// Hosts that don't come to what an engine asks of them.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum JoinedError {
    /// A device of the engine's own host is asked as another's.
    #[error("device {0} is asked as another host's, and this is that host: give the device itself")]
    Own(String),
    /// A device is asked for one service more than once.
    #[error("device {device} is asked for {service} twice")]
    Twice {
        /// The device.
        device: String,
        /// The service.
        service: String,
    },
    /// A host has no such device.
    #[error("host {host} has no device {device}, but {}", listed(.has))]
    Device {
        /// The host.
        host: String,
        /// The device.
        device: String,
        /// Those that it has.
        has: Vec<String>,
    },
    /// A device doesn't give the service that it is asked for.
    #[error("device {device} doesn't serve {service}: its host gives {}", listed(.gives))]
    Service {
        /// The device.
        device: String,
        /// The service.
        service: String,
        /// What the host gives, each with its device.
        gives: Vec<String>,
    },
    /// No network has both hosts.
    #[error("no network that both can connect leads from host {from} to host {to}")]
    Apart {
        /// The engine's host.
        from: String,
        /// The host that is asked.
        to: String,
    },
    /// Every network to a host carries too little.
    #[error(
        "a step of {rows} rows may need messages of {needs} bytes, and network {network} to host {host} carries {largest} at most"
    )]
    Largest {
        /// The host.
        host: String,
        /// The network that carries the most.
        network: String,
        /// The most that it carries.
        largest: u64,
        /// The largest message.
        needs: usize,
        /// The rows.
        rows: usize,
    },
    /// A device is to be reached through a port of another host than the engine's.
    #[error("device {device} is to be reached through port {port}, which isn't one of this host's")]
    NotOwnPort {
        /// The device.
        device: String,
        /// The port.
        port: String,
    },
    /// No network to a device starts at the port that was chosen for it.
    #[error(
        "no network leads from port {port} to device {device}; ports that do: {}",
        listed(.others)
    )]
    Port {
        /// The port.
        port: String,
        /// The device.
        device: String,
        /// The ports at which networks to it start.
        others: Vec<String>,
    },
    /// Nothing leads to a device that is asked, or its link was taken.
    #[error("no link to device {0}")]
    NoLink(String),
}

/// `names` in a row, or that there are none.
fn listed(names: &[String]) -> String {
    if names.is_empty() {
        return "none".to_owned();
    }
    names.join(", ")
}

/// Wraps `error` as one of the start's, which names what this host saw first.
fn lost(error: StartError) -> Error {
    Error::link_lost(error)
}

/// `P`, whose engine leads other hosts, over networks of the kinds `K`.
pub struct Leads<K, P> {
    joined: Joined<K>,
    provider: P,
}

/// [`Leads`], started: `S` is its provider, started.
pub struct LeadsStarted<B, K: Connects, S> {
    provider: S,
    asks: Vec<Asks>,
    /// The same with their networks, once the others have joined.
    routed: Vec<Routed>,
    /// Rows of the longest step.
    rows: usize,
    backend: Arc<B>,
    own: Host,
    work: Arc<NetworkWork>,
    /// Until the others have joined.
    joined: Option<Joined<K>>,
    /// From then on.
    networks: Option<Networks<K::Control>>,
}

/// What the start of `networks` was lost for, if `error` is that the link to a host of it was lost: that host says why.
fn cause<C: Control>(networks: &Networks<C>, error: &Error) -> Option<StartError> {
    let why = is_unlinked(error).then(|| error.to_string())?;
    behind(networks, &why)
}

/// Whether `error` is that the link to a device of a host that joined was lost, as that was asked something.
fn is_unlinked(error: &Error) -> bool {
    let Error::Request(cause) = error else {
        return false;
    };
    let asked = cause.source().and_then(|cause| cause.downcast_ref());
    asked.is_some_and(|asked: &AskedError| asked.source.is_lost())
}

/// A service that is asked, and the network over which that goes.
#[derive(Clone, Debug)]
struct Routed {
    asks: Asks,
    network: String,
}

/// Fails unless each of `asks` is of another host than `own`, once, and is to be reached through a port of the host that has `model`, if through any.
/// Hosts are told apart by their names, as they do so themselves.
fn check_asked(asks: &[Asks], own: &Host, model: &DeviceId) -> Result<()> {
    let is_same =
        |a: &Asks, b: &Asks| (named(&a.device), a.service) == (named(&b.device), b.service);
    for (at, asked) in asks.iter().enumerate() {
        let device = || asked.device.to_string();
        if asked.device.host() == own.name {
            return Err(Error::request(JoinedError::Own(device())));
        }
        if asks[..at].iter().any(|before| is_same(before, asked)) {
            return Err(Error::request(JoinedError::Twice {
                device: device(),
                service: asked.service.to_owned(),
            }));
        }
        if let Some(port) = asked.device.port().filter(|port| !port.is_beside(model)) {
            return Err(Error::request(JoinedError::NotOwnPort {
                device: device(),
                port: port.to_string(),
            }));
        }
    }
    Ok(())
}

/// The names of a device's host and of the device, which tell it from others between hosts.
fn named(device: &RemoteDevice) -> (String, String) {
    (device.host(), device.name().to_owned())
}

/// `items` by the `key` of each, in the order in which keys and items first come.
fn grouped<'a, T, K: PartialEq>(items: &'a [T], key: impl Fn(&'a T) -> K) -> Vec<(K, Vec<&'a T>)> {
    let mut groups = Vec::<(K, Vec<_>)>::new();
    for item in items {
        let key = key(item);
        match groups.iter_mut().find(|(own, _)| *own == key) {
            Some((_, group)) => group.push(item),
            None => groups.push((key, vec![item])),
        }
    }
    groups
}

/// The services of `routed` on each link, which a host and a network identify. Their order on a link gives them their numbers.
fn by_link(routed: &[Routed]) -> Vec<((String, &str), Vec<&Routed>)> {
    grouped(routed, |routed| {
        (routed.asks.device.host(), routed.network.as_str())
    })
}

/// `routed`, as every host is told them.
fn as_told(routed: &[Routed]) -> Vec<Asked> {
    let asked = |Routed { asks, network }: &Routed| Asked {
        host: asks.device.host(),
        device: asks.device.name().to_owned(),
        service: asks.service.to_owned(),
        network: network.clone(),
    };
    routed.iter().map(asked).collect()
}

/// Fails unless the host of `asked` has the device, and gives the service on it, by its description in `topology` and what it `says`.
fn check_gives(asked: &Asks, topology: &Topology, says: &Says) -> Result<()> {
    let (host, device) = (asked.device.host(), asked.device.name());
    let described = topology.hosts.iter().find(|own| own.name == host);
    let has = described.map(|own| &own.devices);
    if !has.is_some_and(|devices| devices.contains_key(device)) {
        let has = has.into_iter().flat_map(BTreeMap::keys).cloned();
        return Err(Error::request(JoinedError::Device {
            has: has.collect(),
            host,
            device: device.to_owned(),
        }));
    }

    let mut services = says.services.iter();
    if !services.any(|gives| gives.device == device && gives.service == asked.service) {
        let gives =
            (says.services.iter()).map(|gives| format!("{} on {}", gives.service, gives.device));
        return Err(Error::request(JoinedError::Service {
            device: asked.device.to_string(),
            service: asked.service.to_owned(),
            gives: gives.collect(),
        }));
    }
    Ok(())
}

/// The leg over which each of `asks` goes from the first host of `resolved`, for messages of up to `needs` bytes, those of a step of `rows` rows. It is
/// the first that carries so much: of those that start at the device's port, if one was chosen, else first of those that no other device of its host
/// is to be reached by.
fn legs(resolved: &Resolved, asks: &[Asks], (needs, rows): (usize, usize)) -> Result<Vec<Leg>> {
    // What a leg is priced by is measured by nobody yet: they come by their networks' order.
    let ways = resolved.ways(0, 0);
    let from_here: Vec<_> = ways.legs().filter(|leg| leg.from == 0).collect();
    let names = |host: usize| resolved.topology().hosts[host].name.clone();
    let network = |leg: &Leg| &resolved.networks()[resolved.pairs()[leg.pair].network];
    let port = |leg: &Leg| {
        let paths = resolved.pairs()[leg.pair].from(0);
        paths.and_then(|[there, _]| there.port.clone())
    };
    let largest = |leg: &Leg| resolved.pairs()[leg.pair].limits.largest;
    let carries = |leg: &&Leg| largest(leg).is_none_or(|largest| largest >= needs as u64);

    // Those to the host of `asked`, that start at its port if one was chosen.
    let candidates = |asked: &Asks| -> Result<Vec<Leg>> {
        let host = asked.device.host();
        let to = resolved.host(&host);
        let mut legs = from_here.clone();
        legs.retain(|leg| Some(leg.to) == to);
        if legs.is_empty() {
            return Err(Error::request(JoinedError::Apart {
                from: names(0),
                to: host,
            }));
        }

        let Some(chosen) = asked.device.port() else {
            return Ok(legs);
        };
        let mut others: Vec<_> = legs.iter().filter_map(port).collect();
        others.sort_unstable();
        others.dedup();
        legs.retain(|leg| port(leg) == Some(chosen.name()));
        if legs.is_empty() {
            let own = |port| format!("{}.{port}", names(0));
            return Err(Error::request(JoinedError::Port {
                port: chosen.to_string(),
                device: asked.device.to_string(),
                others: others.into_iter().map(own).collect(),
            }));
        }
        Ok(legs)
    };
    let too_small = |legs: &[Leg]| {
        let most = legs.iter().max_by_key(|leg| largest(leg));
        let most = most.unwrap_or_else(|| unreachable!("there are some"));
        Error::request(JoinedError::Largest {
            host: names(most.to),
            network: network(most).name.clone(),
            largest: largest(most).unwrap_or_default(),
            needs,
            rows,
        })
    };

    // Ports that were chosen come first, so that the order of devices makes no difference.
    let mut chosen = Vec::with_capacity(asks.len());
    for asked in asks {
        let legs = candidates(asked)?;
        let first = legs.iter().find(carries).copied();
        let first = first.ok_or_else(|| too_small(&legs))?;
        chosen.push(asked.device.port().map(|_| first));
    }
    let taken: Vec<_> = chosen.iter().flatten().map(|leg| leg.pair).collect();
    let legs = asks.iter().zip(chosen).map(|(asked, chosen)| {
        if let Some(chosen) = chosen {
            return Ok(chosen);
        }
        let legs = candidates(asked)?;
        let mut carry = legs.iter().filter(carries);
        let free = carry.clone().find(|leg| !taken.contains(&leg.pair));
        let any = free.or_else(|| carry.next()).copied();
        any.ok_or_else(|| too_small(&legs))
    });
    legs.collect()
}

/// Bytes of the largest message of a start and of its steps of `rows` rows, as far as `own`, the model's files here, describe the experts: what
/// a step asks and is answered, what hosts agree on, which experts of a layer one is asked to describe, and a piece of a long answer.
fn largest<E: SharedExperts + StoredExperts>(own: &E, rows: usize) -> BuildResult<usize> {
    let catalog = own.catalog()?;
    let step = provider::exchanged(own, &catalog, catalog.keys(), rows)?;
    let experts = catalog.layers().map(|(_, experts)| experts.count()).max();
    let described = (experts.unwrap_or(0) + 1) * size_of::<u16>();
    let agreed = own.agreement()?.len();
    let sizes = [step.request, step.reply, agreed, described, PIECE];
    Ok(sizes.into_iter().max().unwrap_or(PIECE))
}

impl<B, K: Connects, S> LeadsStarted<B, K, S> {
    /// What the engine fails with where its provider did with `error`.
    fn failed(&self, error: BuildError) -> BuildError {
        let (BuildError::Component(failed), Some(networks)) = (&error, &self.networks) else {
            return error;
        };
        cause(networks, failed).map_or(error, Into::into)
    }

    /// Waits for the other hosts, says which networks they connect, and connects this host's: its links, each with what is asked over it.
    fn joins(&mut self, needs: usize) -> BuildResult<LinkToEach<Among<K::Link>>>
    where
        B: Backend,
        K: ConnectsOn<B>,
    {
        let joined = self.joined.take();
        let joined = joined.ok_or_else(|| Error::contract(RankError::Repeated))?;
        let hosts = grouped(&self.asks, |asks| asks.device.host()).into_iter();
        let hosts: Vec<_> = hosts.map(|(host, _)| host).collect();
        let until = end_of(joined.waits.join);
        let gathered = joined.listen.gather(self.own.clone(), hosts, until);
        let Leading {
            start,
            topology,
            says,
        } = gathered.map_err(StartError::of)?;

        // Whatever goes wrong here is told to every host as it is.
        let planned = planned::<K>(&topology, says, &self.asks, (needs, self.rows));
        let planned = planned.and_then(|(networks, routed)| {
            let begins = Begins {
                networks,
                rows: self.rows,
                asks: as_told(&routed),
            };
            told::tell(&start, &begins).map_err(StartError::of)?;
            self.routed = routed;
            Ok(begins.networks)
        });
        let wirings = planned.inspect_err(|error| {
            start.abort(&error.to_string());
        })?;

        let until = end_of(joined.waits.connect);
        let connecting = Connecting::of(start, joined.kinds);
        let connecting = connecting.as_work(Arc::clone(&self.work));
        let connected = connecting.connect(&self.own, wirings, &self.backend, until)?;
        let Connected { networks, links } = within_memory(&self.own, connected)?;
        self.networks = Some(networks);

        // Whoever is asked on one host over one network shares the link.
        let asked = by_link(&self.routed);
        let mut to_each = Vec::new();
        for Linked {
            host,
            network,
            link,
            ..
        } in links
        {
            let on_it = |((of, over), _): &&((String, &str), _)| (of, *over) == (&host, &network);
            let on_it = asked.iter().find(on_it).map_or(&[][..], |(_, asked)| asked);
            let links = link.shared_by(on_it.len())?;
            to_each.extend(on_it.iter().map(|routed| routed.asks.clone()).zip(links));
        }
        Ok(to_each)
    }
}

/// The networks that `asks` need of the hosts of `topology`, each of which `says` what it gives, and over which of them each goes; see [`legs`].
fn planned<K: Connects>(
    topology: &Topology,
    mut says: BTreeMap<String, Value>,
    asks: &[Asks],
    sizes: (usize, usize),
) -> BuildResult<(Vec<Wiring>, Vec<Routed>)> {
    let resolved = topology.resolve::<K>(&Profile::default());
    let resolved = resolved.map_err(Error::request)?;
    for (host, asked) in grouped(asks, |asks| asks.device.host()) {
        let said = says.remove(&host).unwrap_or_default();
        let said = told::read(said, &host).map_err(StartError::of)?;
        for asked in asked {
            check_gives(asked, resolved.topology(), &said)?;
        }
    }
    let legs = legs(&resolved, asks, sizes)?;
    let routed = asks.iter().zip(&legs).map(|(asks, leg)| {
        let network = resolved.pairs()[leg.pair].network;
        Routed {
            asks: asks.clone(),
            network: resolved.networks()[network].name.clone(),
        }
    });
    let routed = routed.collect();
    Ok((Wiring::of(&resolved, legs), routed))
}

impl<B, E, K, P> ExpertProvider<B, E> for Leads<K, P>
where
    B: Backend,
    E: SharedExperts + StoredExperts + HasLinks<Among<K::Link>>,
    K: ConnectsOn<B, Link: Requesting<B>>,
    P: ExpertProvider<B, E>,
{
    type Started = LeadsStarted<B, K, P::Started>;
    type Running = Led<P::Running, K::Control>;

    fn check(&self) -> BuildResult<()> {
        self.provider.check()
    }

    fn targets(&self, device: &DeviceId, first: usize) -> Targets {
        self.provider.targets(device, first)
    }

    fn start(self, on: &mut Start<'_, B>) -> BuildResult<Self::Started> {
        let asks = self.provider.asks();
        let own = on.device.described().map_err(Error::request)?;
        let own = own.connecting::<K>().map_err(Error::request)?;
        check_asked(&asks, &own, on.device)?;

        let work = Arc::<NetworkWork>::default();
        on.devices.ends(on.device, Arc::clone(&work));
        Ok(LeadsStarted {
            provider: self.provider.start(on)?,
            asks,
            routed: Vec::new(),
            rows: on.rows,
            backend: Arc::clone(on.backend),
            own,
            work,
            joined: Some(self.joined),
            networks: None,
        })
    }

    /// Has the other hosts join first, now that this one's files are read: if they can't be, nobody has waited for this host.
    fn describe(started: &mut Self::Started, own: &E) -> BuildResult<ExpertCatalog<E::Experts>> {
        let needs = largest(own, started.rows)?;
        own.links().fill(started.joins(needs)?);
        let described = P::describe(&mut started.provider, own);
        described.map_err(|error| started.failed(error))
    }

    fn asks_own(started: &Self::Started) -> bool {
        P::asks_own(&started.provider)
    }

    fn offers(
        started: &mut Self::Started,
        own: &E,
        catalog: &Arc<ExpertCatalog<E::Experts>>,
    ) -> BuildResult<Vec<Offer>> {
        let offers = P::offers(&mut started.provider, own, catalog);
        offers.map_err(|error| started.failed(error))
    }

    fn assign(
        started: &mut Self::Started,
        catalog: &ExpertCatalog<E::Experts>,
        offers: &[Offer],
    ) -> Result<Owners> {
        P::assign(&mut started.provider, catalog, offers)
    }

    fn can_run(
        started: &Self::Started,
        offers: &[Offer],
        placement: &Placement,
        runs: impl Fn(ExpertKey) -> bool,
    ) -> BuildResult<()> {
        P::can_run(&started.provider, offers, placement, runs)
    }

    fn rooms(
        started: &Self::Started,
        own: &E,
        catalog: &ExpertCatalog<E::Experts>,
        placement: &Placement,
    ) -> Result<Vec<Room>> {
        P::rooms(&started.provider, own, catalog, placement)
    }

    /// What its networks do, beside what its provider does.
    fn keeps(started: &Self::Started) -> u64 {
        let networks = started.networks.as_ref().map_or(0, Networks::keeps);
        networks.saturating_add(P::keeps(&started.provider))
    }

    fn run(
        started: Self::Started,
        own: &E,
        backend: &Arc<B>,
        catalog: &Arc<ExpertCatalog<E::Experts>>,
        placement: &Placement,
    ) -> BuildResult<Self::Running> {
        let networks = started.networks;
        let networks = networks.ok_or_else(|| Error::contract(RankError::Repeated))?;
        let provider = started.provider;
        match P::run(provider, own, backend, catalog, placement) {
            Ok(provider) => Ok(Led {
                provider,
                networks,
                asks: started.routed,
                served: Arc::default(),
            }),
            Err(error) => {
                networks.fail(&error.to_string());
                Err(error)
            }
        }
    }

    fn give_up(started: Self::Started, why: &str) {
        // Every host hears why, before links end for what that then looks like.
        if let Some(networks) = &started.networks {
            networks.lose(why, false);
        }
        P::give_up(started.provider, why);
        if let Some(networks) = started.networks {
            networks.fail(why);
        }
    }
}

/// A provider at work, `R`, over networks that `C` ends, which end with it.
pub struct Led<R, C: Control> {
    provider: R,
    networks: Networks<C>,
    asks: Vec<Routed>,
    served: Arc<OnceLock<Reported>>,
}

/// What each service that was asked reports that it did.
type Reported = Vec<(Asks, Value)>;

impl<R, C: Control> Led<R, C> {
    /// Fails if the start is lost.
    fn whole(&self) -> Result<()> {
        let first = self.networks.lost();
        first.map_or(Ok(()), |why| Err(lost(StartError::of(why))))
    }
}

impl<B: Backend, R: Provides<B>, C: Control> Provides<B> for Led<R, C> {
    type Underway<'a> = R::Underway<'a>;
    type Landed = R::Landed;

    /// Fails also if another host was lost while this one loaded its model, or as they were told, though nothing may be asked of it. If a link
    /// was lost, what the start was lost for is said instead.
    fn placed(&self, placement: &Placement) -> Result<BTreeMap<u16, Acknowledged>> {
        self.whole()?;
        let placed = self.provider.placed(placement);
        let placed = placed.map_err(|error| cause(&self.networks, &error).map_or(error, lost))?;
        self.whole()?;
        Ok(placed)
    }

    fn land(&self, share: &Share<'_, B>, first: bool) -> Result<Option<Self::Landed>> {
        self.provider.land(share, first)
    }

    fn send(&self, share: &Share<'_, B>, rows: &mut B::Buffer) -> Result<Self::Underway<'_>> {
        self.provider.send(share, rows)
    }

    /// If a link is lost already, what the start was lost for is said instead.
    fn stop(&self, until: Option<Instant>) -> Result<()> {
        let Err(error) = self.provider.stop(until) else {
            return Ok(());
        };
        if self.networks.lose(&error.to_string(), error.is_lost()) {
            return Err(error);
        }
        self.whole()?;
        Err(error)
    }

    fn abort(&self, why: &str) {
        self.networks.lose(why, false);
        self.provider.abort(why);
    }

    /// Closes its links, then ends the start on every host. If it was lost, it says for what first.
    fn finish(self, until: Option<Instant>) -> Result<()> {
        let until = until.unwrap_or_else(|| Instant::now() + SHUTDOWN);
        let Self {
            provider,
            networks,
            asks,
            served,
        } = self;
        if let Err(error) = provider.finish(Some(until)) {
            let own = networks.lose(&error.to_string(), error.is_lost());
            let ended = networks.fail(&error.to_string());
            let let_go = ended.held.is_empty();
            return Err(if own && let_go { error } else { lost(ended) });
        }
        match told::tell(networks.start(), &Ends) {
            Ok(()) => {
                let start = networks.close(until).map_err(lost)?;
                let reported = finished(start, &asks, until).map_err(lost)?;
                served.get_or_init(|| reported);
                Ok(())
            }
            Err(error) => Err(lost(networks.fail(&error.to_string()))),
        }
    }
}

/// Ends `start` by `until`, once each host that `asks` names has said what its services did: that.
fn finished(start: Begun, asks: &[Routed], until: Instant) -> Result<Reported, StartError> {
    let mut reported = Reported::new();
    for (host, asked) in grouped(asks, |routed| routed.asks.device.host()) {
        let did = told::heard_from(&start, &host, Some(until)).and_then(|Did { reports }| {
            // It doesn't say what it was asked to.
            let whole = reports.len() == asked.len();
            whole.then_some(reports).ok_or(JoinError::Foreign(host))
        });
        let did = did.map_err(|error| {
            // Every other host hears why too.
            start.abort(&error.to_string());
            StartError::of(error)
        })?;
        reported.extend(asked.into_iter().map(|routed| routed.asks.clone()).zip(did));
    }

    start.finish(until).map_err(StartError::of)?;
    Ok(reported)
}

/// What a provider counted that other hosts were asked for, `C`, and what these report once the start has ended in order.
pub struct LedCounts<C> {
    provider: C,
    asks: Vec<Routed>,
    served: Arc<OnceLock<Reported>>,
}

/// As its provider does, by the devices' names. What a device's own host reports of it is `served` there: the service's own report, or each
/// service's by its name if the device is asked for more than one. Devices that share a link, whose counts are of all that went over it, say so, by
/// whom it is `link_shared_by`.
impl<B: Backend, R: Reports<B>, C: Control> Reports<B> for Led<R, C> {
    type Counts = LedCounts<R::Counts>;

    fn counts(&self) -> Self::Counts {
        LedCounts {
            provider: self.provider.counts(),
            asks: self.asks.clone(),
            served: Arc::clone(&self.served),
        }
    }

    fn report(counts: &Self::Counts) -> Map<String, Value> {
        let served = counts.served.get().map_or(&[][..], Vec::as_slice);
        with_served(R::report(&counts.provider), &counts.asks, served)
    }
}

/// `report`, of what was counted of the devices that `asks` names, with who shares a link, and what each service says that it did, `served`.
fn with_served(
    mut report: Map<String, Value>,
    asks: &[Routed],
    served: &[(Asks, Value)],
) -> Map<String, Value> {
    let mut say = |device: &str, name: &str, value: Value| {
        let of_device = report.entry(device).or_insert_with(|| json!({}));
        if let Some(of_device) = of_device.as_object_mut() {
            of_device.insert(name.to_owned(), value);
        }
    };

    // The devices on any of the links that a device's services go over, itself among them, each once.
    let links = by_link(asks);
    let sharing = |device: &RemoteDevice| {
        let name = |routed: &&Routed| routed.asks.device.to_string();
        let is_own = |routed: &&Routed| named(&routed.asks.device) == named(device);
        let mut names = Vec::new();
        for (_, on_it) in &links {
            if !on_it.iter().any(is_own) {
                continue;
            }
            for name in on_it.iter().map(name) {
                if !names.contains(&name) {
                    names.push(name);
                }
            }
        }
        names
    };

    for (_, asked) in grouped(asks, |routed| routed.asks.device.host()) {
        // Each with the services that it is asked for, and what these did that say so.
        let mut devices = Vec::<(&RemoteDevice, usize, Map<_, _>)>::new();
        for Routed { asks, .. } in asked {
            let Asks { device, service } = asks;
            let known = devices
                .iter()
                .position(|(own, ..)| own.name() == device.name());
            let at = known.unwrap_or_else(|| {
                devices.push((device, 0, Map::new()));
                devices.len() - 1
            });
            let (_, services, did) = &mut devices[at];
            *services += 1;
            let mut of_it = served.iter().filter(|(own, did)| {
                own.device == *device && own.service == *service && !did.is_null()
            });
            did.extend(
                of_it
                    .next()
                    .map(|(_, did)| ((*service).to_owned(), did.clone())),
            );
        }

        for (device, services, did) in devices {
            let shared_by = sharing(device);
            let device = &device.to_string();
            if shared_by.len() > 1 {
                say(device, "link_shared_by", json!(shared_by));
            }
            if services > 1 && !did.is_empty() {
                say(device, "served", Value::Object(did));
            } else if let Some((_, did)) = did.into_iter().next() {
                say(device, "served", did);
            }
        }
    }
    report
}

#[cfg(test)]
mod tests {
    use std::{assert_matches, net::TcpListener, thread};

    use rheon_cluster::{Host, join::Join};

    use super::*;
    use crate::builder::network::FirstFailure;

    /// What a host does in a start.
    type Part<'a> = &'a (dyn Fn(Begun) -> Result<(), JoinError> + Sync);

    fn soon() -> Instant {
        Instant::now() + Duration::from_secs(10)
    }

    /// How a start ends for the desk that leads it, which asked a device of each of `others`, and for these, each of which does its part once it
    /// hears that the start ends.
    fn ends<const N: usize>(
        others: [(&str, Part<'_>); N],
    ) -> (Result<Reported, FirstFailure>, [Result<(), JoinError>; N]) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let join = Join::to(listener.local_addr().unwrap().to_string());
        let described = |name: &str| Host::local(name).description().unwrap();
        let asks = others.map(|(name, _)| Routed {
            asks: Asks {
                device: Host::remote(name).device("gpu"),
                service: "experts",
            },
            network: "cable".into(),
        });

        thread::scope(|scope| {
            let (join, described) = (&join, &described);
            let others = others.map(|(name, part)| {
                scope.spawn(move || {
                    let start = join.start(&described(name), &Value::Null, Some(soon()));
                    let start = start.unwrap();
                    let Ends = told::heard(&start, Some(soon()))?;
                    part(start)
                })
            });
            let hosts = asks.iter().map(|asked| asked.asks.device.host());
            let gathered = Listen::on(listener).gather(described("desk"), hosts, soon());
            let start = gathered.unwrap().start;
            // One that hears it first may be gone before another does.
            drop(told::tell(&start, &Ends));
            let ended = finished(start, &asks, soon());
            let ended = ended.map_err(|error| error.why);
            (ended, others.map(|other| other.join().unwrap()))
        })
    }

    #[test]
    fn a_host_that_was_asked_says_what_it_did_before_it_is_done() {
        let did = json!({"served": 3});
        let says = |start: Begun| {
            let reports = vec![did.clone()];
            told::tell_leader(&start, &Did { reports })?;
            start.finish(soon())
        };
        let (ended, others) = ends([("tower", &says), ("shelf", &says)]);
        let reported = ended.unwrap().into_iter();
        let reported: Vec<_> = reported
            .map(|(asked, did)| (asked.device.to_string(), did))
            .collect();
        let want = ["tower.gpu", "shelf.gpu"].map(|device| (device.to_owned(), did.clone()));
        assert_eq!(reported, want);
        assert!(others.iter().all(Result::is_ok), "{others:?}");

        // It is done without a word of that, which it hears was wrong.
        let (ended, [tower]) = ends([("tower", &|start| start.finish(soon()))]);
        assert_matches!(ended, Err(FirstFailure::Start(JoinError::Done(host))) if host == "tower");
        assert_matches!(tower, Err(JoinError::Failed { host, .. }) if host == "desk");

        // It says what two services did, and was asked for one.
        let (ended, [tower]) = ends([("tower", &|start| {
            let reports = vec![did.clone(); 2];
            told::tell_leader(&start, &Did { reports })?;
            start.finish(soon())
        })]);
        assert_matches!(ended, Err(FirstFailure::Start(JoinError::Foreign(host))) if host == "tower");
        assert_matches!(tower, Err(JoinError::Failed { host, .. }) if host == "desk");

        // It says something else.
        let (ended, [tower]) = ends([("tower", &|start| {
            told::tell_leader(&start, &Ends)?;
            start.finish(soon())
        })]);
        assert_matches!(ended, Err(FirstFailure::Start(JoinError::Foreign(host))) if host == "tower");
        assert_matches!(tower, Err(JoinError::Failed { host, .. }) if host == "desk");

        // One goes while another is waited for, which hears of it too.
        let (ended, [tower, _]) = ends([
            ("tower", &|start| start.lost_by(soon()).map_or(Ok(()), Err)),
            ("shelf", &|start| {
                drop(start);
                Ok(())
            }),
        ]);
        assert_matches!(ended, Err(FirstFailure::Start(JoinError::Failed { host, .. })) if host == "shelf");
        assert_matches!(tower, Err(JoinError::Failed { host, .. }) if host == "shelf");
    }

    /// By its device's name, and by its own where that is asked for two; and whose link it is.
    #[test]
    fn a_report_has_what_each_service_did() {
        let [tower, shelf] = ["tower", "shelf"].map(Host::remote);
        let (gpu, cores, other) = (
            tower.device("gpu"),
            tower.device("cores"),
            shelf.device("gpu"),
        );
        let over = |device: &RemoteDevice, service, network: &str| Routed {
            asks: Asks {
                device: device.clone(),
                service,
            },
            network: network.to_owned(),
        };
        let asked = |device: &RemoteDevice, service| over(device, service, "cable");
        let asks = [
            asked(&gpu, "experts"),
            asked(&other, "experts"),
            asked(&cores, "experts"),
            asked(&gpu, "drafts"),
        ];
        let did = [json!(1), json!(2), Value::Null, json!(4)];
        let served: Vec<_> = asks
            .iter()
            .map(|asked| asked.asks.clone())
            .zip(did)
            .collect();

        let counted = Map::from_iter([("tower.gpu".to_owned(), json!({"requests": 7}))]);
        let shared = json!(["tower.gpu", "tower.cores"]);
        let want = json!({
            "tower.gpu": {
                "requests": 7, "link_shared_by": shared, "served": {"experts": 1, "drafts": 4},
            },
            "tower.cores": {"link_shared_by": shared},
            "shelf.gpu": {"served": 2},
        });
        assert_eq!(Value::Object(with_served(counted, &asks, &served)), want);
        // Until all have ended there is nothing to say.
        let report = with_served(Map::new(), &asks, &[]);
        assert_eq!(report["tower.gpu"], json!({"link_shared_by": shared}));
        assert!(!report.contains_key("shelf.gpu"));
        // One that has nothing to say doesn't hide whose the other's is.
        let served = [
            (asks[0].asks.clone(), Value::Null),
            (asks[3].asks.clone(), json!(4)),
        ];
        let report = with_served(Map::new(), &asks, &served);
        assert_eq!(report["tower.gpu"]["served"], json!({"drafts": 4}));

        // Services over two networks, each shared with another device; and one device on a link of its own.
        let (npu, card) = (tower.device("npu"), tower.device("card"));
        let asks = [
            over(&gpu, "experts", "left"),
            over(&cores, "experts", "left"),
            over(&npu, "experts", "right"),
            over(&gpu, "drafts", "right"),
            over(&card, "experts", "third"),
        ];
        let report = with_served(Map::new(), &asks, &[]);
        let shared_by = |device: &str| report.get(device).map(|own| own["link_shared_by"].clone());
        assert_eq!(
            shared_by("tower.gpu"),
            Some(json!(["tower.gpu", "tower.cores", "tower.npu"]))
        );
        assert_eq!(
            shared_by("tower.cores"),
            Some(json!(["tower.gpu", "tower.cores"]))
        );
        assert_eq!(
            shared_by("tower.npu"),
            Some(json!(["tower.npu", "tower.gpu"]))
        );
        assert_eq!(shared_by("tower.card"), None);
    }

    #[test]
    fn a_limit_of_any_length_ends_at_some_time() {
        let now = Instant::now();
        assert!(end_of(Duration::from_secs(5)) >= now + Duration::from_secs(5));
        assert!(end_of(Duration::MAX) > now + Duration::from_hours(24));
    }
}
