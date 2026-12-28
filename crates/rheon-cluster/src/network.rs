//! How messages cross a network: which of its hosts are linked, over which ports and lanes, and the paths that its kind takes.

use std::collections::{BTreeMap, VecDeque};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::{
    NetworkError, ProfileError, Result,
    description::Host,
    forming::Formed,
    hardware::{Hardware, Way},
    names::places,
    profile::{LinkBothWays, LinkCosts, Profile},
    units,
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
    /// The port of the sending host, if the network uses ports.
    pub port: Option<String>,
    /// The lanes, by their places in the topology's.
    pub lanes: Vec<usize>,
    /// Nanoseconds, if that is known.
    pub delay: Option<u64>,
}

/// How a message goes from one host to another inside a network: over each stage's lanes in turn, then a delay.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Path {
    /// The port that messages leave the first host by, if the network uses ports. A kind that makes its own paths gives the port that its transport
    /// uses.
    pub port: Option<String>,
    /// Each stage's lanes, used at the same time, by their places in the topology's.
    pub stages: Vec<Vec<usize>>,
    /// Nanoseconds, if every hop's is known.
    pub delay: Option<u128>,
}

impl Path {
    /// One hop after another.
    pub fn over<'a>(hops: impl IntoIterator<Item = &'a Hop>) -> Self {
        let mut hops = hops.into_iter().peekable();
        let start = Self {
            port: hops.peek().and_then(|first| first.port.clone()),
            stages: Vec::new(),
            delay: Some(0),
        };
        hops.fold(start, |mut path, hop| {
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
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub struct Joint {
    /// The hosts, by their places in the network.
    pub hosts: [usize; 2],
    /// The port of each that it goes through; none for a kind that uses none.
    pub ports: Option<[String; 2]>,
}

/// A network as its kind sees it: its hosts, by their places in it, and how they are joined.
pub struct Wires<'a> {
    /// The hosts' names, in the network's order.
    hosts: &'a [String],
    joints: &'a [Joint],
    /// From each host to each.
    hops: Vec<Vec<Option<Hop>>>,
    lanes: &'a [Lane],
}

impl<'a> Wires<'a> {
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
    /// Its name, as a port says that it offers it: beside `controller`, `through` and `to`, so none of
    /// these, nor empty.
    const NAME: &'static str;

    /// Returns the default name of a port that offers this interface first: [`NAME`](Self::NAME), unless the interface overrides it. A port's name
    /// can't contain dots.
    fn label(&self) -> String {
        Self::NAME.to_owned()
    }

    /// What opens it, for the transport.
    fn open(self) -> Map<String, Value>
    where
        Self: Sized,
    {
        Map::new()
    }
}

/// The interface of a kind that uses no ports, whose network joins all hosts that can connect it to each other. It has no name, so that
/// no port offers it.
#[derive(Clone, Copy, Debug)]
pub enum NoPort {}

impl NetworkInterface for NoPort {
    const NAME: &'static str = "";
}

/// Which links one network of a kind is made of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Forms {
    /// One: each link is a network of two hosts.
    Each,
    /// All that hang together. Two hosts are joined once on it, so a second link between them is another network's.
    Together,
}

/// A kind of network, which a transport gives: what it uses of ports, which links make a network, and how messages get from one of its
/// hosts to another. It connects nothing here.
#[diagnostic::on_unimplemented(
    message = "`{Self}` isn't a kind of network",
    note = "a transport's crate has its kinds, such as `rheon_transport_jaccl::JacclRouted`"
)]
pub trait NetworkKind {
    /// Its name, as a host says that it can connect it.
    const NAME: &'static str;

    /// Which links one network is made of. One without ports is of all hosts that can connect it, whatever this says.
    const FORMS: Forms;

    /// What it uses of the ports between two hosts.
    type Interface: NetworkInterface;

    /// What its transport makes of `wires`. It fails if the transport can't connect such a network.
    fn paths(wires: &Wires<'_>) -> Result<Paths>;
}

/// What is to be known of a kind before a network of it is formed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Known {
    /// The name of its interface, which is empty if it uses no ports.
    pub interface: &'static str,
    /// Which links one network is made of.
    pub forms: Forms,
}

impl Known {
    /// Whether it uses ports.
    pub const fn uses_ports(&self) -> bool {
        !self.interface.is_empty()
    }
}

/// The kinds that a program knows: one, or a tuple of them.
#[diagnostic::on_unimplemented(
    message = "`{Self}` isn't a kind of network, nor a tuple of up to six",
    note = "a topology is resolved with the kinds that its networks may be, such as `(JacclRouted, JacclPair)`"
)]
pub trait Kinds {
    /// Their names, in order.
    fn names() -> Vec<&'static str>;

    /// What is known of `kind`, or none if it isn't one of them.
    fn known(kind: &str) -> Option<Known>;

    /// What `kind` says of a network of `wires`, or none if it isn't one of them.
    fn paths(kind: &str, wires: &Wires<'_>) -> Option<Result<Paths>>;
}

impl<K: NetworkKind> Kinds for K {
    fn names() -> Vec<&'static str> {
        vec![K::NAME]
    }

    fn known(kind: &str) -> Option<Known> {
        (kind == K::NAME).then_some(Known {
            interface: K::Interface::NAME,
            forms: K::FORMS,
        })
    }

    fn paths(kind: &str, wires: &Wires<'_>) -> Option<Result<Paths>> {
        (kind == K::NAME).then(|| <K as NetworkKind>::paths(wires))
    }
}

macro_rules! kinds_of {
    ($($kind:ident),+) => {
        /// The first of them with a name is the one that has it.
        impl<$($kind: NetworkKind),+> Kinds for ($($kind,)+) {
            fn names() -> Vec<&'static str> {
                vec![$($kind::NAME),+]
            }

            fn known(kind: &str) -> Option<Known> {
                None$(.or_else(|| <$kind as Kinds>::known(kind)))+
            }

            fn paths(kind: &str, wires: &Wires<'_>) -> Option<Result<Paths>> {
                None$(.or_else(|| <$kind as Kinds>::paths(kind, wires)))+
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

/// A network's links, and what its kind says of them.
pub struct Connected {
    pub joints: Vec<Joint>,
    pub paths: Paths,
}

/// Finds the way of each link of `network`, whose hosts are among `hosts`, over `hardware`, whose lanes it adds to, and asks its kind for
/// the paths.
pub fn connected<'a, K: Kinds>(
    network: &Formed<'a>,
    hosts: &[Host],
    profile: &Profile,
    hardware: &mut Hardware<'a>,
) -> Result<Connected> {
    let Formed { name, kind, .. } = network;
    let names: Vec<_> = (network.hosts.iter())
        .map(|&host| hosts[host].name.clone())
        .collect();
    let count = names.len();
    let Linked { links, joined } = if network.links.is_empty() {
        Linked::all(count)
    } else {
        Linked::over(network, &names, hardware)?
    };
    let of = profile.networks.get(name).map_or(&[][..], Vec::as_slice);
    let costs = costs(&names, (&links, &joined), of)?;

    let mut hops = vec![vec![None; count]; count];
    for ((joint, way), (rates, delays)) in links.iter().zip(costs) {
        let [a, b] = joint.hosts;
        for (at, [from, to]) in [[a, b], [b, a]].into_iter().enumerate() {
            let mut hop = way.as_ref().map_or_else(Hop::default, |way| Hop {
                port: joint.ports.as_ref().map(|ports| ports[at].clone()),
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
        hosts: &names,
        joints: &joints,
        hops,
        lanes: hardware.lanes(),
    };
    let paths =
        K::paths(kind, &wires).ok_or_else(|| NetworkError::NoPaths((*kind).to_owned()))??;
    let between = &paths.between;
    if between.len() != count || between.iter().any(|from| from.len() != count) {
        let kind = (*kind).to_owned();
        return Err(NetworkError::Paths { kind, hosts: count }.into());
    }
    Ok(Connected { joints, paths })
}

/// A joint, with its way over the hardware if its kind uses ports.
type Found = (Joint, Option<Way>);

/// A network's links.
#[derive(Default)]
struct Linked {
    links: Vec<Found>,
    /// The place of the link of two hosts, by their places on the network, the lower first.
    joined: BTreeMap<[usize; 2], usize>,
}

impl Linked {
    /// Each of `count` hosts to each, over no ports.
    fn all(count: usize) -> Self {
        let every = (0..count).flat_map(|a| (a + 1..count).map(move |b| [a, b]));
        let mut linked = Self::default();
        for hosts in every {
            linked.joined.insert(hosts, linked.links.len());
            linked.links.push((Joint { hosts, ports: None }, None));
        }
        linked
    }

    /// Those of `network`, whose hosts are called `names`. On one network two hosts are joined once.
    fn over(
        network: &Formed<'_>,
        names: &[String],
        hardware: &Hardware<'_>,
    ) -> Result<Self, NetworkError> {
        let places: BTreeMap<_, _> = (network.hosts.iter().enumerate())
            .map(|(place, &host)| (host, place))
            .collect();
        let mut linked = Self::default();
        for &link in &network.links {
            let hosts = link.hosts().map(|host| places[&host]);
            let ports = link.ends.map(|(_, port)| port.to_owned());
            if let Some(other) = linked.joined.insert(ordered(hosts), linked.links.len()) {
                let first = linked.links[other].0.ports.as_ref().unwrap_or(&ports);
                return Err(NetworkError::Joined {
                    hosts: hosts.map(|host| names[host].clone()),
                    ports: Box::new([first.clone(), ports]),
                });
            }
            let joint = Joint {
                hosts,
                ports: Some(ports),
            };
            linked.links.push((joint, Some(hardware.way(link))));
        }
        Ok(linked)
    }
}

/// Two hosts, the same whichever is named first.
fn ordered([a, b]: [usize; 2]) -> [usize; 2] {
    [a.min(b), a.max(b)]
}

/// What `of` says of each of `links` between the hosts `names`, which `joined` finds by their places, from its first and from its second.
/// Fails if it tells of a link that isn't there, of one twice, or of one by other ports.
fn costs(
    names: &[String],
    (links, joined): (&[Found], &BTreeMap<[usize; 2], usize>),
    of: &[LinkCosts],
) -> Result<Vec<LinkBothWays>> {
    let hosts = places("hosts", names.iter())?;

    let mut found = vec![None; links.len()];
    for costs in of {
        let [a, b] = &costs.between;
        let ends = (hosts.get(a.as_str()).copied()).zip(hosts.get(b.as_str()).copied());
        let link = ends.and_then(|(a, b)| joined.get(&ordered([a, b])).copied());
        let link = link.ok_or_else(|| ProfileError::Link(costs.between.clone()))?;
        if found[link].is_some() {
            return Err(ProfileError::Repeated(costs.between.clone()).into());
        }

        let joint = &links[link].0;
        let turned = names[joint.hosts[0]] != *a;
        if let Some(measured) = &costs.ports {
            let mut goes = joint.ports.clone();
            if turned {
                goes = goes.map(|[first, second]| [second, first]);
            }
            if goes.as_ref() != Some(measured) {
                return Err(ProfileError::Ports {
                    hosts: costs.between.clone(),
                    ports: measured.clone(),
                }
                .into());
            }
        }
        found[link] = Some(costs.both_ways(turned));
    }
    Ok(found.into_iter().map(Option::unwrap_or_default).collect())
}
