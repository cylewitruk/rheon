//! What tests of a topology, and of what is built on one, share: the named layouts, topologies made up from a seed, and kinds of
//! network, an interface and a driver that nothing real is behind.

use std::collections::BTreeSet;

use rheon_settings::{Error, Layers, Result};
use serde::de::DeserializeOwned;
use serde_json::Map;

use crate::{
    Compute, DeviceCosts, DiskCosts, Driver, EachWay, GbitsS, HostCosts, LaneCosts, Limits,
    LinkCosts, NetworkInterface, NetworkKind, NoPort, Path, Paths, PerMessage, PortCosts, Profile,
    Rate, Topology, Wires,
    description::{Cable, Device, End, Host, Memory, Network, Port, PortOf},
};

macro_rules! layouts {
    ($($name:literal),+ $(,)?) => {
        /// Every named layout: its name, its topology's file and its profile's. Their networks are of the kinds in [`Kinds`].
        pub const LAYOUTS: &[(&str, &str, &str)] = &[$((
            $name,
            include_str!(concat!("../layouts/", $name, ".toml")),
            include_str!(concat!("../layouts/", $name, ".profile.toml")),
        )),+];
    };
}

layouts!(
    "pair-slow",
    "pair-fast",
    "star",
    "line",
    "two-networks",
    "twice-joined",
    "slow-side",
    "diamond",
    "one-controller",
    "three-in-a-row",
    "mesh",
);

/// The kinds of the layouts' networks and of the made-up ones.
pub type Kinds = (Direct, FewestHops, Quickest, Inside);

/// The layout `name`.
///
/// # Panics
///
/// If there is none, its files can't be read, or something in them wasn't.
pub fn layout(name: &str) -> (Topology, Profile) {
    let layout = LAYOUTS.iter().find(|(of, ..)| *of == name);
    let (_, topology, profile) = layout.unwrap_or_else(|| panic!("no layout {name:?}"));
    (read(topology), read(profile))
}

/// Reads a file, of which nothing may be left unread.
///
/// # Panics
///
/// If it can't be read, or something in it wasn't.
pub fn read<T: DeserializeOwned>(file: &'static str) -> T {
    let read = Layers::new().toml(file).read::<T>();
    let read = read.unwrap_or_else(|error| panic!("a file: {error}"));
    assert_eq!(read.unread, [""; 0], "a file");
    read.settings
}

/// What the kinds here use of a port. There is nothing to open.
#[derive(Clone, Copy, Debug, Default)]
pub struct Wire;

impl NetworkInterface for Wire {
    const NAME: &'static str = "wire";
}

/// A network that doesn't forward: a link or nothing.
#[derive(Clone, Copy, Debug, Default)]
pub struct Direct;

impl NetworkKind for Direct {
    const NAME: &'static str = "direct";

    type Interface = Wire;

    fn paths(wires: &Wires<'_>) -> Result<Paths> {
        Ok(Paths {
            limits: Limits::default(),
            between: wires.from_each(|from| wires.straight(from)),
        })
    }
}

/// A network that uses no ports: between threads of a process, or processes of one machine.
#[derive(Clone, Copy, Debug, Default)]
pub struct Inside;

impl NetworkKind for Inside {
    const NAME: &'static str = "inside";

    type Interface = NoPort;

    fn paths(wires: &Wires<'_>) -> Result<Paths> {
        Direct::paths(wires)
    }
}

/// A network that forwards by the fewest hops, whatever the links' speeds.
#[derive(Clone, Copy, Debug, Default)]
pub struct FewestHops;

impl NetworkKind for FewestHops {
    const NAME: &'static str = "fewest-hops";

    type Interface = Wire;

    fn paths(wires: &Wires<'_>) -> Result<Paths> {
        Ok(Paths {
            limits: Limits::default(),
            between: wires.from_each(|from| wires.fewest_hops(from)),
        })
    }
}

/// A network that forwards by the path that takes a message of 16 KiB the least time, a hop that lacks a cost taking none.
#[derive(Clone, Copy, Debug, Default)]
pub struct Quickest;

impl NetworkKind for Quickest {
    const NAME: &'static str = "quickest";

    type Interface = Wire;

    fn paths(wires: &Wires<'_>) -> Result<Paths> {
        Ok(Paths {
            limits: Limits::default(),
            between: wires.from_each(|from| Self::from(wires, from)),
        })
    }
}

impl Quickest {
    /// The paths from one host.
    fn from(wires: &Wires<'_>, from: usize) -> Vec<Option<Path>> {
        // Time, then hops, so that a way without a cost doesn't go round.
        let mut best = vec![None; wires.hosts().len()];
        let mut before = vec![None; wires.hosts().len()];
        best[from] = Some((0, 0));

        for _ in 1..wires.hosts().len() {
            for at in 0..wires.hosts().len() {
                for to in 0..wires.hosts().len() {
                    let Some(((so_far, hops), hop)) = best[at].zip(wires.hop(at, to)) else {
                        continue;
                    };
                    let took = Path::over([hop])
                        .alone(16 << 10, wires.lanes())
                        .unwrap_or(0);
                    let through = (so_far + took, hops + 1);
                    if best[to].is_none_or(|own| through < own) {
                        (best[to], before[to]) = (Some(through), Some(at));
                    }
                }
            }
        }
        wires.paths_by(from, &before)
    }
}

/// What drives the devices here, each by its number.
#[derive(Clone, Copy, Debug)]
pub struct MadeUp(pub u32);

impl Driver for MadeUp {
    const NAME: &'static str = "made-up";

    fn options(&self) -> Map<String, serde_json::Value> {
        Map::from_iter([("number".to_owned(), self.0.into())])
    }
}

/// What the costs of a made-up topology are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Costs {
    /// All there.
    Given,
    /// Times of zero and messages of no bytes, so that every way costs the same.
    Zero,
    /// Some left out.
    Missing,
    /// None there: the profile is empty.
    Unknown,
}

/// Numbers that a seed makes, the same on every host (`SplitMix64`).
#[derive(Clone, Debug)]
pub struct Numbers(u64);

impl Numbers {
    /// Those of `seed`.
    pub const fn new(seed: u64) -> Self {
        Self(seed)
    }

    /// One below `end`.
    ///
    /// # Panics
    ///
    /// If `end` is zero.
    pub fn below(&mut self, end: usize) -> usize {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut mixed = self.0;
        mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        mixed ^= mixed >> 31;

        let end = u64::try_from(end).expect("a small number");
        usize::try_from(mixed % end).expect("below `end`")
    }

    /// One of `of`.
    pub fn one<T: Copy>(&mut self, of: &[T]) -> T {
        of[self.below(of.len())]
    }

    /// Whether something that happens once in `times` does.
    pub fn once_in(&mut self, times: usize) -> bool {
        self.below(times) == 0
    }
}

/// A topology that `seed` makes, and its profile: two to eight hosts, joined by cables and switches; networks of the kinds in [`Kinds`]
/// over them, of which two may run over one cable. In one of eight a host is on none of the networks that join the others.
pub fn made_up(seed: u64, costs: Costs) -> (Topology, Profile) {
    let mut made = MakingUp {
        numbers: Numbers::new(seed),
        costs,
        lanes: Vec::new(),
        topology: Topology::default(),
        profile: Profile::default(),
    };
    let count = 2 + made.numbers.below(7);
    for lane in 0..made.numbers.below(3) {
        made.lanes.push(format!("lane-{lane}"));
    }
    for host in 0..count {
        made.host(host);
    }

    let left_out = (made.numbers.once_in(8)).then(|| made.numbers.below(count));
    let on: Vec<_> = (0..count).filter(|&host| Some(host) != left_out).collect();
    let mut memberships = made.memberships(&on);
    memberships.retain(|members| members.len() > 1);
    for (place, members) in memberships.iter().enumerate() {
        made.network(place, members);
    }
    if on.len() > 1 && made.numbers.once_in(4) {
        made.inside(&on);
    }
    if !memberships.is_empty() && made.numbers.once_in(4) {
        made.again();
    }

    // Those that no port came to go through are no part of it.
    for name in made.lanes.clone() {
        let hosts = made.topology.hosts.iter();
        let mut ports = hosts.flat_map(|host| host.ports.values());
        if ports.any(|port| port.through.contains(&name)) {
            let costs = made.lane(&[10.0, 40.0]);
            made.profile.lanes.insert(name, costs);
        }
    }
    match costs {
        Costs::Unknown => (made.topology, Profile::default()),
        _ => (made.topology, made.profile),
    }
}

struct MakingUp {
    numbers: Numbers,
    costs: Costs,
    lanes: Vec<String>,
    topology: Topology,
    profile: Profile,
}

impl MakingUp {
    /// One of `of`, or nothing if this cost is left out.
    fn cost<T: TryFrom<f64, Error = Error>>(&mut self, of: &[f64]) -> Option<T> {
        if self.costs == Costs::Missing && self.numbers.once_in(16) {
            return None;
        }
        let value = self.numbers.one(of);
        Some(T::try_from(value).expect("a cost"))
    }

    /// A time: one of `of`, zero where every way is to cost the same, or nothing.
    fn time<T: TryFrom<f64, Error = Error>>(&mut self, of: &[f64]) -> Option<T> {
        let of = if self.costs == Costs::Zero {
            &[0.0]
        } else {
            of
        };
        self.cost(of)
    }

    fn per_message(&mut self) -> Option<PerMessage> {
        Some(PerMessage {
            call_us: self.time(&[2.0, 15.0, 60.0])?,
            gbytes_s: self.cost(&[5.0, 20.0])?,
        })
    }

    fn lane(&mut self, of: &[f64]) -> LaneCosts {
        LaneCosts {
            gbits_s: self.cost(of),
        }
    }

    /// A rate, or two.
    fn rates(&mut self) -> Option<EachWay<GbitsS>> {
        let rates = [1.0, 10.0, 40.0, 80.0];
        let rate = self.cost(&rates)?;
        if self.numbers.once_in(4) {
            return Some(EachWay::Each([rate, self.cost(&rates)?]));
        }
        Some(EachWay::Same(rate))
    }

    fn host(&mut self, place: usize) {
        let name = format!("host-{place}");
        let mut host = Host {
            name: name.clone(),
            memory_gib: self.cost(&[32.0, 48.0, 64.0]),
            controllers: vec!["controller".into()],
            disks: [("disk".to_owned(), "/".into())].into(),
            ..Host::default()
        };
        let mut costs = HostCosts {
            pack: self.per_message(),
            relay: self.per_message(),
            ..HostCosts::default()
        };
        for device in ["cores", "gpu"] {
            let own = self.numbers.once_in(2);
            let compute = self
                .per_message()
                .map(|PerMessage { call_us, gbytes_s }| Compute {
                    call_us,
                    gbytes_s,
                    gflops: Rate::try_from(500.0).expect("a rate"),
                });
            let described = Device {
                backend: device.into(),
                memory: if own {
                    Memory::Own(self.cost(&[8.0, 24.0]))
                } else {
                    Memory::Host
                },
                options: Map::new(),
            };
            let device_costs = DeviceCosts {
                copy: own.then(|| self.per_message()).flatten(),
                compute,
            };
            host.devices.insert(device.to_owned(), described);
            costs.devices.insert(device.to_owned(), device_costs);
        }
        costs
            .controllers
            .insert("controller".into(), self.lane(&[20.0, 60.0]));
        let disk = DiskCosts {
            gbytes_s: self.cost(&[3.0, 6.0]),
            delay_us: self.time(&[80.0]),
            at_once: Some(8),
        };
        costs.disks.insert("disk".into(), disk);

        self.topology.hosts.push(host);
        self.profile.hosts.insert(name, costs);
    }

    /// Adds a port to the host at `host`.
    fn port(&mut self, host: usize) -> PortOf {
        let lanes = self.lanes.clone();
        let port = Port {
            controller: self.numbers.once_in(3).then(|| "controller".into()),
            through: lanes
                .into_iter()
                .filter(|_| self.numbers.once_in(6))
                .collect(),
            offers: [(Wire::NAME.to_owned(), Map::new())].into(),
        };
        let costs = PortCosts {
            gbits_s: self.rates(),
            delay_us: self.time(&[2.0, 60.0, 500.0]),
        };

        let on = &mut self.topology.hosts[host];
        let of = PortOf {
            host: on.name.clone(),
            port: format!("port-{}", on.ports.len()),
        };
        let host_costs = self.profile.hosts.entry(on.name.clone()).or_default();
        host_costs.ports.insert(of.port.clone(), costs);
        on.ports.insert(of.port.clone(), port);
        of
    }

    /// Which of the hosts `on` are on each network: one of them all, or enough networks to join them all and up to two more.
    fn memberships(&mut self, on: &[usize]) -> Vec<Vec<usize>> {
        if self.numbers.once_in(4) {
            return vec![on.to_vec()];
        }

        let mut networks = Vec::new();
        let (mut joined, mut rest) = (vec![on[0]], on[1..].to_vec());
        while !rest.is_empty() {
            let new = rest.split_off(self.numbers.below(rest.len()));
            let mut members = BTreeSet::from([self.numbers.one(&joined)]);
            members.extend(joined.iter().filter(|_| self.numbers.once_in(3)));
            members.extend(&new);
            joined.extend(new);
            networks.push(members.into_iter().collect());
        }
        for _ in 0..self.numbers.below(3) {
            let some = self.some_of(on, on.len());
            networks.push(some);
        }
        networks
    }

    /// A cable between `ends`, by its name.
    fn cable(&mut self, ends: [End; 2]) -> String {
        let name = format!("cable-{}", self.topology.cables.len());
        self.topology.cables.insert(name.clone(), Cable(ends));
        name
    }

    /// A network of `members`, over a switch or cables of its own that join them all.
    fn network(&mut self, place: usize, members: &[usize]) {
        let mut over = Vec::new();
        let mut links = Vec::new();
        if self.numbers.once_in(2) {
            let switch = format!("switch-{place}");
            for (at, &host) in members.iter().enumerate() {
                let mut ends = [End::Port(self.port(host)), End::Switch(switch.clone())];
                if self.numbers.once_in(2) {
                    ends.reverse();
                }
                over.push(self.cable(ends));
                links.extend(members[..at].iter().map(|&other| [other, host]));
            }
            let costs = self.lane(&[40.0, 100.0]);
            self.topology.switches.push(switch.clone());
            self.profile.switches.insert(switch, costs);
        } else {
            for b in 1..members.len() {
                let first = self.numbers.below(b);
                for a in 0..b {
                    if a == first || self.numbers.once_in(4) {
                        let link = [members[a], members[b]];
                        let ends = link.map(|host| End::Port(self.port(host)));
                        over.push(self.cable(ends));
                        links.push(link);
                    }
                }
            }
        }

        let kinds = [Direct::NAME, FewestHops::NAME, Quickest::NAME];
        let network = Network {
            name: Some(format!("network-{place}")),
            kind: self.numbers.one(&kinds).into(),
            over,
            ..Network::default()
        };
        self.add(network, &links);
    }

    /// Adds `network`. Some of its `links` have costs of their own that are known; all of them where no port has any.
    fn add(&mut self, network: Network, links: &[[usize; 2]]) {
        let mut costs = Vec::new();
        for link in links {
            if network.over.is_empty() || self.numbers.once_in(4) {
                let mut between = link.map(|host| self.topology.hosts[host].name.clone());
                if self.numbers.once_in(2) {
                    between.reverse();
                }
                costs.push(LinkCosts {
                    between,
                    ports: None,
                    gbits_s: self.rates(),
                    delay_us: self.time(&[1.0, 30.0]).map(EachWay::Same),
                });
            }
        }
        let name = network.name.clone().expect("a name");
        self.profile.networks.insert(name, costs);
        self.topology.networks.push(network);
    }

    /// A network among two or three of the hosts `on`, over no ports.
    fn inside(&mut self, on: &[usize]) {
        let mut among = self.some_of(on, 3);
        if let [only] = among[..] {
            among.extend(on.iter().find(|&&other| other != only));
        }
        let links: Vec<_> = (0..among.len())
            .flat_map(|b| (0..b).map(move |a| [a, b]))
            .map(|link| link.map(|at| among[at]))
            .collect();
        let network = Network {
            name: Some("inside".into()),
            kind: Inside::NAME.into(),
            among: (among.iter())
                .map(|&host| self.topology.hosts[host].name.clone())
                .collect(),
            ..Network::default()
        };
        self.add(network, &links);
    }

    /// The first network once more, over the same cables, by another transport.
    fn again(&mut self) {
        let mut network = self.topology.networks[0].clone();
        network.name = Some("again".into());
        network.kind = Direct::NAME.into();
        self.add(network, &[]);
    }

    /// One to `most` of `of`, all different, in any order.
    fn some_of<T: Clone>(&mut self, of: &[T], most: usize) -> Vec<T> {
        let mut left = of.to_vec();
        let count = 1 + self.numbers.below(most.min(left.len()));
        (0..count)
            .map(|_| left.swap_remove(self.numbers.below(left.len())))
            .collect()
    }
}
