//! What hosts come to together: networks, and every two hosts that can talk.

use crate::{
    Error, NetworkError, Result, cabling,
    description::Topology,
    forming::{self, Formed},
    hardware::{self, Hardware},
    names::places,
    network::{self, Connected, Joint, Kinds, Lane, Limits, Path},
    profile::{self, HostCosts, Profile},
    ways::{self, Ways},
};

/// Two hosts that a network leads between, both ways. Its number is its place among all of them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Pair {
    /// The hosts, by their places in the topology.
    pub hosts: [usize; 2],
    /// The network, by its place.
    pub network: usize,
    /// How a message gets from the first host to the second, and from the second to the first.
    pub paths: [Path; 2],
    /// What a leg over it is held to.
    pub limits: Limits,
}

impl Pair {
    /// The host at its other end from `host`, if `host` is at one.
    pub fn across(&self, host: usize) -> Option<usize> {
        let at = self.hosts.iter().position(|&end| end == host)?;
        Some(self.hosts[1 - at])
    }

    /// The paths of a request from `host` and of its reply, if `host` is at an end.
    pub fn from(&self, host: usize) -> Option<[&Path; 2]> {
        let [there, back] = &self.paths;
        let at = self.hosts.iter().position(|&end| end == host)?;
        Some(if at == 0 {
            [there, back]
        } else {
            [back, there]
        })
    }
}

/// A network that was found.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FoundNetwork {
    /// What it is called: as its ports say, or by its kind and its first link's first end.
    pub name: String,
    /// Its kind.
    pub kind: String,
    /// Its hosts, by their places in the topology, in order.
    pub hosts: Vec<usize>,
    /// Its links: which of its hosts it connects straight to each other, and through which ports.
    pub joints: Vec<Joint>,
}

/// Hosts put together, with what connects them.
#[derive(Clone, Debug, PartialEq)]
pub struct Resolved {
    topology: Topology,
    profile: Profile,
    networks: Vec<FoundNetwork>,
    lanes: Vec<Lane>,
    pairs: Vec<Pair>,
}

impl Topology {
    /// Puts the hosts together: matches the ends of their cables, finds the networks that they come to, of the leader's kinds, and asks
    /// these, which are among `K`, for their paths. What anything costs is `profile`'s, which may be empty. It is the same whatever order
    /// the hosts after the leader's come in, and wherever it is done.
    pub fn resolve<K: Kinds>(&self, profile: &Profile) -> Result<Resolved> {
        let topology = self.ordered()?;
        let joins = cabling::joined(&topology.hosts)?;
        let formed = forming::formed::<K>(&topology.hosts, &joins)?;
        let names = places("networks", formed.iter().map(|network| &network.name))?;
        profile::check(profile, &topology, hardware::switches(&joins), names.keys())?;

        let mut hardware = Hardware::new(&topology, &joins, profile)?;
        let (mut networks, mut pairs) = (Vec::new(), Vec::new());
        for (place, network) in formed.iter().enumerate() {
            let failed = |source: Error| Error::OfNetwork {
                network: network.name.clone(),
                source: Box::new(source),
            };
            let Connected { joints, paths } =
                network::connected::<K>(network, &topology.hosts, profile, &mut hardware)
                    .map_err(failed)?;

            let of_network = pairs_of(place, &network.hosts, paths);
            if let Some(apart) = apart(&network.hosts, &of_network) {
                let [from, to] =
                    [network.hosts[0], apart].map(|host| topology.hosts[host].name.clone());
                return Err(failed(NetworkError::Apart { from, to }.into()));
            }
            pairs.extend(of_network);
            let Formed {
                name, kind, hosts, ..
            } = network;
            networks.push(FoundNetwork {
                name: name.clone(),
                kind: (*kind).to_owned(),
                hosts: hosts.clone(),
                joints,
            });
        }

        let lanes = hardware.into_lanes();
        Ok(Resolved {
            topology,
            profile: profile.clone(),
            networks,
            lanes,
            pairs,
        })
    }
}

/// Every two of `hosts`, those of the network at `network`, that `paths` lead between both ways, in the network's order.
fn pairs_of(network: usize, hosts: &[usize], paths: network::Paths) -> Vec<Pair> {
    let network::Paths {
        limits,
        mut between,
    } = paths;
    let mut pairs = Vec::new();
    for a in 0..hosts.len() {
        for b in a + 1..hosts.len() {
            let both = between[a][b].take().zip(between[b][a].take());
            pairs.extend(both.map(|(there, back)| Pair {
                hosts: [hosts[a], hosts[b]],
                network,
                paths: [there, back],
                limits,
            }));
        }
    }
    pairs
}

/// The first of `hosts` that `pairs`, one after another, don't lead to from the first of all, if there is one.
fn apart(hosts: &[usize], pairs: &[Pair]) -> Option<usize> {
    let mut reached = vec![hosts[0]];
    let mut next = 0;
    while let Some(&at) = reached.get(next) {
        let across: Vec<_> = pairs.iter().filter_map(|pair| pair.across(at)).collect();
        for to in across {
            if !reached.contains(&to) {
                reached.push(to);
            }
        }
        next += 1;
    }
    hosts.iter().copied().find(|host| !reached.contains(host))
}

impl Resolved {
    /// The hosts, in the order that they are counted in: the leader's, then others as ports lead to them, by the ports' names, through
    /// switches too, then the rest by name.
    pub const fn topology(&self) -> &Topology {
        &self.topology
    }

    /// What it was resolved with.
    pub const fn profile(&self) -> &Profile {
        &self.profile
    }

    /// The place of the host `name`.
    pub fn host(&self, name: &str) -> Option<usize> {
        let mut hosts = self.topology.hosts.iter();
        hosts.position(|host| host.name == name)
    }

    /// What the host at `host` costs, if anything of it is known.
    pub fn costs(&self, host: usize) -> Option<&HostCosts> {
        self.profile.hosts.get(&self.topology.hosts[host].name)
    }

    /// The networks, in the order that they are counted in: by their first links, then by kind and name, those without ports last.
    pub fn networks(&self) -> &[FoundNetwork] {
        &self.networks
    }

    /// Every lane: the hardware's, then those of links whose own rate is known. One without a rate limits nothing.
    pub fn lanes(&self) -> &[Lane] {
        &self.lanes
    }

    /// Every two hosts that a network leads between, by their numbers: network by network, in the order of its hosts.
    pub fn pairs(&self) -> &[Pair] {
        &self.pairs
    }

    /// The ways from the host at `from` to every other, for requests and replies of `message_kib`.
    pub fn ways(&self, from: usize, message_kib: u32) -> Ways<'_> {
        ways::ways(self, from, message_kib)
    }
}
