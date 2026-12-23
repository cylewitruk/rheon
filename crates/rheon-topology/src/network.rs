//! How messages cross a network: which of its hosts are linked, over which ports and lanes, and the paths that its kind takes.

use std::collections::{BTreeMap, VecDeque};

use rheon_settings::{Error, Result};
use serde_json::{Map, Value};

use crate::{
    description,
    hardware::{Hardware, Plug, Plugged, Way},
    names::{found, places},
    profile::{LinkBothWays, LinkCosts, Profile},
    units,
    values::{self, Host},
};

/// What messages queue for: one direction of a port, or what several ports share. It is one, whatever networks use it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Lane {
    /// Its name, for a reader.
    pub name: String,
    /// Bytes a second. Without one it limits nothing.
    pub rate: Option<u64>,
}

/// From one host straight to another: lanes used at the same time, then a delay.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Hop {
    /// The lanes, by their places in the topology's.
    pub lanes: Vec<usize>,
    /// Nanoseconds, if that is known.
    pub delay: Option<u64>,
}

/// How a message goes from one host to another inside a network: over each stage's lanes in turn, then a delay.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Path {
    /// Each stage's lanes, used at the same time, by their places in the topology's.
    pub stages: Vec<Vec<usize>>,
    /// Nanoseconds, if every hop's is known.
    pub delay: Option<u128>,
}

impl Path {
    /// One hop after another.
    pub fn over<'a>(hops: impl IntoIterator<Item = &'a Hop>) -> Self {
        let start = Self {
            stages: Vec::new(),
            delay: Some(0),
        };
        hops.into_iter().fold(start, |mut path, hop| {
            path.stages.push(hop.lanes.clone());
            path.delay = (path.delay.zip(hop.delay)).map(|(so_far, hop)| so_far + u128::from(hop));
            path
        })
    }

    /// Nanoseconds that a message of `bytes` takes with nothing else on its lanes, each stage at the rate of its slowest that is known;
    /// or what isn't known of it.
    pub fn alone(&self, bytes: u64, lanes: &[Lane]) -> Result<u128, Missing> {
        let mut took = self.delay.ok_or(Missing::Delay)?;
        for stage in &self.stages {
            let slowest = stage.iter().filter_map(|&lane| lanes[lane].rate).min();
            took += units::nanos(bytes, slowest.ok_or(Missing::Rate)?);
        }
        Ok(took)
    }
}

/// A cost that a path's time needs and the profile lacks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Missing {
    /// Any rate at all of one of its hops.
    Rate,
    /// The delay of one of its hops.
    Delay,
}

/// Two hosts that a network connects without a third between them, and how.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Joint {
    /// The hosts, by their places in the network.
    pub hosts: [usize; 2],
    /// The port of each that it goes through; none for a kind that uses none.
    pub ports: Option<[String; 2]>,
}

/// A network as its kind sees it: its hosts, by their places in it, and how they are joined.
pub struct Wires<'a> {
    network: &'a description::Network,
    /// The hosts' names, in the network's order.
    hosts: &'a [String],
    joints: &'a [Joint],
    /// From each host to each.
    hops: Vec<Vec<Option<Hop>>>,
    lanes: &'a [Lane],
}

impl<'a> Wires<'a> {
    /// The network, as described.
    pub const fn network(&self) -> &'a description::Network {
        self.network
    }

    /// The names of its hosts, in its order.
    pub const fn hosts(&self) -> &'a [String] {
        self.hosts
    }

    /// Its links, each with the ports it goes through.
    pub const fn joints(&self) -> &'a [Joint] {
        self.joints
    }

    /// The topology's lanes.
    pub const fn lanes(&self) -> &'a [Lane] {
        self.lanes
    }

    /// Straight from one host to another, if they are linked.
    pub fn hop(&self, from: usize, to: usize) -> Option<&Hop> {
        self.hops[from][to].as_ref()
    }

    /// What `paths` gives from each host, in order.
    pub fn from_each(&self, paths: impl Fn(usize) -> Vec<Option<Path>>) -> Vec<Vec<Option<Path>>> {
        (0..self.hosts.len()).map(paths).collect()
    }

    /// The paths from `from` to the hosts that are linked to it. For a kind whose transport doesn't forward.
    pub fn straight(&self, from: usize) -> Vec<Option<Path>> {
        let hops = self.hops[from].iter();
        hops.map(|hop| hop.as_ref().map(|hop| Path::over([hop])))
            .collect()
    }

    /// The path of fewest hops from `from` to each host it can reach, through others; of equal ones, the one found by asking each
    /// host's neighbours in the network's order. For a kind whose transport forwards so.
    pub fn fewest_hops(&self, from: usize) -> Vec<Option<Path>> {
        let mut before = vec![None; self.hosts.len()];
        let mut next = VecDeque::from([from]);
        while let Some(at) = next.pop_front() {
            for (to, before) in before.iter_mut().enumerate() {
                if to != from && before.is_none() && self.hop(at, to).is_some() {
                    *before = Some(at);
                    next.push_back(to);
                }
            }
        }
        self.paths_by(from, &before)
    }

    /// The paths from `from` in the tree in which each host comes after `before` it.
    pub fn paths_by(&self, from: usize, before: &[Option<usize>]) -> Vec<Option<Path>> {
        let path = |to: usize| {
            let mut hops = Vec::new();
            let mut at = to;
            while at != from {
                let previous = before[at]?;
                hops.push(self.hop(previous, at)?);
                at = previous;
            }
            (to != from).then(|| Path::over(hops.into_iter().rev()))
        };
        (0..self.hosts.len()).map(path).collect()
    }
}

/// What a leg over a network is held to, whatever its transport could take beyond it. None: as much as anyone asks for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Limits {
    /// Requests under way at the same time, for which there is room whatever their sizes.
    pub under_way: Option<usize>,
    /// Bytes of the largest message.
    pub largest: Option<u64>,
}

/// What a kind says of a network.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Paths {
    /// What a leg over it is held to.
    pub limits: Limits,
    /// The path that the transport takes from each host to each, by their places in the network: none to itself, nor to one it can't
    /// reach.
    pub between: Vec<Vec<Option<Path>>>,
}

/// What a transport finds at a port, and what opens it: an RDMA device, an address.
#[diagnostic::on_unimplemented(
    message = "`{Self}` isn't something a port offers",
    note = "a transport's crate has its interface, such as `rheon_transport_jaccl::Rdma`"
)]
pub trait NetworkInterface {
    /// Its name, as a port says that it offers it: beside `controller` and `through`, so neither of these.
    const NAME: &'static str;

    /// What opens it, for the transport.
    fn open(self) -> Map<String, Value>
    where
        Self: Sized,
    {
        Map::new()
    }
}

/// The interface of a kind that uses no ports, whose hosts are [named](NetworkKind::among) and all joined to each other. It has no name,
/// so that no port offers it.
#[derive(Clone, Copy, Debug)]
pub enum NoPort {}

impl NetworkInterface for NoPort {
    const NAME: &'static str = "";
}

/// A kind of network, which a transport gives: what it uses of ports, and how messages get from one of its hosts to another. It connects
/// nothing here. A value of it is one network's, with what its transport is to be told of it.
#[diagnostic::on_unimplemented(
    message = "`{Self}` isn't a kind of network",
    note = "a transport's crate has its kinds, such as `rheon_transport_jaccl::JacclRouted`"
)]
pub trait NetworkKind {
    /// Its name, as a network's `kind` says it.
    const NAME: &'static str;

    /// What it uses of the ports between two hosts.
    type Interface: NetworkInterface;

    /// What its transport makes of `wires`. It fails if the transport can't connect such a network.
    fn paths(wires: &Wires<'_>) -> Result<Paths>;

    /// A network of this kind over `cables`: a link for each between two ports, and for each two into one switch.
    fn over<'a>(self, cables: impl IntoIterator<Item = &'a values::Cable>) -> values::Network<Self>
    where
        Self: Sized,
    {
        values::Network::over(self, cables)
    }

    /// A network of this kind, which uses no ports, with `host` on it: [`and`](values::Network::and) adds others.
    fn among<W>(self, host: &Host<W>) -> values::Network<Self>
    where
        Self: Sized + NetworkKind<Interface = NoPort>,
    {
        values::Network::among(self, host)
    }
}

/// The kinds that a program knows: one, or a tuple of them; or those of a [`Cluster`](crate::Cluster)'s networks.
#[diagnostic::on_unimplemented(
    message = "`{Self}` isn't a kind of network, nor a tuple of up to six",
    note = "a topology is resolved with the kinds its networks may be, such as `(JacclRouted, JacclPair)`"
)]
pub trait Kinds {
    /// Their names, in order.
    fn names() -> Vec<&'static str>;

    /// The interface that the kind `kind` uses, which has no name if it uses no ports; none if it isn't one of them.
    fn interface(kind: &str) -> Option<&'static str>;

    /// What the kind of `wires`' network says of it, or none if it isn't one of them.
    fn paths(wires: &Wires<'_>) -> Option<Result<Paths>>;
}

impl<K: NetworkKind> Kinds for K {
    fn names() -> Vec<&'static str> {
        vec![K::NAME]
    }

    fn interface(kind: &str) -> Option<&'static str> {
        (kind == K::NAME).then_some(K::Interface::NAME)
    }

    fn paths(wires: &Wires<'_>) -> Option<Result<Paths>> {
        (wires.network().kind == K::NAME).then(|| <K as NetworkKind>::paths(wires))
    }
}

macro_rules! kinds_of {
    ($($kind:ident),+) => {
        /// The first of them with a name is the one that has it.
        impl<$($kind: NetworkKind),+> Kinds for ($($kind,)+) {
            fn names() -> Vec<&'static str> {
                vec![$($kind::NAME),+]
            }

            fn interface(kind: &str) -> Option<&'static str> {
                None$(.or_else(|| <$kind as Kinds>::interface(kind)))+
            }

            fn paths(wires: &Wires<'_>) -> Option<Result<Paths>> {
                None$(.or_else(|| <$kind as Kinds>::paths(wires)))+
            }
        }
    };
}

kinds_of!(A);
kinds_of!(A, B);
kinds_of!(A, B, C);
kinds_of!(A, B, C, D);
kinds_of!(A, B, C, D, E);
kinds_of!(A, B, C, D, E, F);

/// A network with its hosts and links found.
pub struct Connected {
    /// Its hosts, by their places in the topology, in its order.
    pub hosts: Vec<usize>,
    /// Its links.
    pub joints: Vec<Joint>,
    /// What its kind says of it.
    pub paths: Paths,
}

/// Finds the hosts and links of `network`, which is called `name`, over `hardware`, whose lanes it adds to, and asks its kind for the
/// paths. `hosts` has each host's place, by its name.
pub fn connected<'a, K: Kinds>(
    (topology, network, name): (&'a description::Topology, &'a description::Network, &str),
    hosts: &BTreeMap<&str, usize>,
    profile: &Profile,
    hardware: &mut Hardware<'a>,
) -> Result<Connected> {
    let interface = K::interface(&network.kind).ok_or_else(|| {
        let (kind, known) = (&network.kind, K::names().join(", "));
        Error::new(format!("no kind {kind:?} among those given ({known})"))
    })?;
    let Linked { on, links, joined } = if interface.is_empty() {
        Linked::among(network, hosts)?
    } else {
        Linked::over(topology, network, interface, hardware)?
    };
    if on.len() < 2 {
        return Err(Error::new("it joins no two hosts"));
    }

    let names: Vec<_> = (on.iter())
        .map(|&host| topology.hosts[host].name.clone())
        .collect();
    let of = profile.networks.get(name).map_or(&[][..], Vec::as_slice);
    let costs = costs(&names, (&links, &joined), of)?;

    let mut hops = vec![vec![None; on.len()]; on.len()];
    for ((joint, way), (rates, delays)) in links.iter().zip(costs) {
        let [a, b] = joint.hosts;
        for (at, [from, to]) in [[a, b], [b, a]].into_iter().enumerate() {
            let mut hop = way.as_ref().map_or_else(Hop::default, |way| Hop {
                lanes: way.lanes[at].clone(),
                delay: way.delays[at],
            });
            if let Some(rates) = rates {
                let name = format!("{name}: {} to {}", names[from], names[to]);
                hop.lanes
                    .push(hardware.add_lane(name, rates[at].per_second()));
            }
            if let Some(delays) = delays {
                hop.delay = Some(delays[at].nanos());
            }
            hops[from][to] = Some(hop);
        }
    }

    let joints: Vec<_> = links.into_iter().map(|(joint, _)| joint).collect();
    let wires = Wires {
        network,
        hosts: &names,
        joints: &joints,
        hops,
        lanes: hardware.lanes(),
    };
    let paths = K::paths(&wires).unwrap_or_else(|| unreachable!("a kind that is known"))?;
    Ok(Connected {
        hosts: on,
        joints,
        paths,
    })
}

/// A link, with its way over the hardware if its kind uses ports.
type Link = (Joint, Option<Way>);

/// A network's hosts, by their places in the topology, in the order that they first come, and its links.
#[derive(Default)]
struct Linked {
    on: Vec<usize>,
    links: Vec<Link>,
    /// The place of the link of two hosts, by their places here, the lower first.
    joined: BTreeMap<[usize; 2], usize>,
}

impl Linked {
    /// Each to each of those that a network names, whose kind uses no ports.
    fn among(network: &description::Network, hosts: &BTreeMap<&str, usize>) -> Result<Self> {
        if !network.over.is_empty() {
            let kind = &network.kind;
            return Err(Error::new(format!(
                "{kind:?} uses no ports: it is among hosts, over no cables"
            )));
        }
        let on = found("host", &network.among, |name| hosts.get(name).copied())?;
        let every = (0..on.len()).flat_map(|a| (a + 1..on.len()).map(move |b| [a, b]));
        let mut linked = Self::default();
        for (place, hosts) in every.enumerate() {
            linked.links.push((Joint { hosts, ports: None }, None));
            linked.joined.insert(hosts, place);
        }
        Ok(Self { on, ..linked })
    }

    /// One for each of the network's cables that joins two ports, and for each two that go into one switch. The ports offer `interface`.
    fn over<'a>(
        topology: &'a description::Topology,
        network: &description::Network,
        interface: &str,
        hardware: &Hardware<'a>,
    ) -> Result<Self> {
        if !network.among.is_empty() {
            let kind = &network.kind;
            return Err(Error::new(format!(
                "{kind:?} uses ports: it is over cables, among no hosts"
            )));
        }
        let cables = found("cable", &network.over, |name| hardware.cable(name))?;

        let mut linked = Self::default();
        let mut switches: BTreeMap<&str, Vec<Plug<'a>>> = BTreeMap::new();
        let offers = |(host, port): Plug<'a>| {
            let host = &topology.hosts[host];
            if host.ports[port].offers.contains_key(interface) {
                return Ok(());
            }
            let (kind, name) = (&network.kind, &host.name);
            Err(Error::new(format!(
                "port {port:?} of host {name:?} doesn't offer {interface:?}, which {kind:?} uses"
            )))
        };
        for cable in cables {
            match cable {
                Plugged::Ports(ends) => {
                    ends.into_iter().try_for_each(offers)?;
                    linked.link(topology, ends, hardware.way(ends, None))?;
                }
                Plugged::Switch(port, switch) => {
                    offers(port)?;
                    linked.place(port.0);
                    let others = switches.entry(switch).or_default();
                    for &other in &*others {
                        let ends = [other, port];
                        linked.link(topology, ends, hardware.way(ends, Some(switch)))?;
                    }
                    others.push(port);
                }
            }
        }
        Ok(linked)
    }

    /// The place on the network of the host at `host`, which is put on it if it isn't.
    fn place(&mut self, host: usize) -> usize {
        self.on
            .iter()
            .position(|&on| on == host)
            .unwrap_or_else(|| {
                self.on.push(host);
                self.on.len() - 1
            })
    }

    /// Links the hosts of two ports. On one network two hosts are joined once.
    fn link(
        &mut self,
        topology: &description::Topology,
        ends: [Plug<'_>; 2],
        way: Way,
    ) -> Result<()> {
        let [a, b] = ends.map(|(host, _)| &topology.hosts[host].name);
        if a == b {
            return Err(Error::new(format!("it joins host {a:?} to itself")));
        }

        let hosts = ends.map(|(host, _)| self.place(host));
        let ports = ends.map(|(_, port)| port.to_owned());
        if let Some(other) = self.joined.insert(ordered(hosts), self.links.len()) {
            let first = self.links[other].0.ports.as_ref().unwrap_or(&ports);
            return Err(Error::new(format!(
                "it joins {a:?} and {b:?} twice, by {first:?} and {ports:?}: a second cable is for another network"
            )));
        }
        let joint = Joint {
            hosts,
            ports: Some(ports),
        };
        self.links.push((joint, Some(way)));
        Ok(())
    }
}

/// Two hosts, the same whichever is named first.
fn ordered([a, b]: [usize; 2]) -> [usize; 2] {
    [a.min(b), a.max(b)]
}

/// What `of` says of each of `links` between the hosts `names`, which `joined` finds by their places, from its first and from its second. Fails if it tells of a link that isn't
/// there, of one twice, or of one by other ports.
fn costs(
    names: &[String],
    (links, joined): (&[Link], &BTreeMap<[usize; 2], usize>),
    of: &[LinkCosts],
) -> Result<Vec<LinkBothWays>> {
    let hosts = places("hosts", names.iter())?;

    let mut found = vec![None; links.len()];
    for costs in of {
        let [a, b] = &costs.between;
        let ends = (hosts.get(a.as_str()).copied()).zip(hosts.get(b.as_str()).copied());
        let link = ends.and_then(|(a, b)| joined.get(&ordered([a, b])).copied());
        let link = link.ok_or_else(|| {
            Error::new(format!(
                "the profile has a link of {a:?} and {b:?}, which isn't there"
            ))
        })?;
        if found[link].is_some() {
            return Err(Error::new(format!(
                "the profile has the link of {a:?} and {b:?} twice"
            )));
        }

        let joint = &links[link].0;
        let turned = names[joint.hosts[0]] != *a;
        if let Some(measured) = &costs.ports {
            let mut goes = joint.ports.clone();
            if turned {
                goes = goes.map(|[first, second]| [second, first]);
            }
            if goes.as_ref() != Some(measured) {
                return Err(Error::new(format!(
                    "the profile has the link of {a:?} and {b:?} by ports {measured:?}, which it doesn't go through"
                )));
            }
        }
        found[link] = Some(costs.both_ways(turned));
    }
    Ok(found.into_iter().map(Option::unwrap_or_default).collect())
}
