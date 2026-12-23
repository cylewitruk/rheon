//! A topology read through: every name found, and every two hosts that can talk.

use std::{collections::BTreeMap, iter};

use rheon_settings::{Error, Result};

use crate::{
    description::{Network, Topology},
    hardware::Hardware,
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

/// A network, found.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Found {
    name: String,
    hosts: Vec<usize>,
    joints: Vec<Joint>,
}

/// A topology with every name found.
#[derive(Clone, Debug, PartialEq)]
pub struct Resolved {
    topology: Topology,
    profile: Profile,
    networks: Vec<Found>,
    lanes: Vec<Lane>,
    pairs: Vec<Pair>,
}

impl Topology {
    /// Finds every name, links the networks' hosts over the hardware and asks the kinds `K` for their paths. What anything costs is
    /// `profile`'s, which may be empty. It is the same wherever it is done with the same of both.
    pub fn resolve<K: Kinds>(&self, profile: &Profile) -> Result<Resolved> {
        let hosts = places("hosts", self.hosts.iter().map(|host| &host.name))?;
        let names = names(&self.networks);
        places("networks", names.iter())?;
        profile::check(profile, self, &names)?;

        let mut hardware = Hardware::new(self, &hosts, profile)?;
        let (mut networks, mut pairs) = (Vec::new(), Vec::new());
        for (place, (network, name)) in iter::zip(&self.networks, names).enumerate() {
            let failed = |error: Error| Error::new(format!("network {name:?}: {error}"));
            let described = (self, network, name.as_str());
            let Connected {
                hosts,
                joints,
                paths,
            } = network::connected::<K>(described, &hosts, profile, &mut hardware)
                .map_err(failed)?;

            let of_network = pairs_of(place, &hosts, paths);
            if let Some(apart) = apart(&hosts, &of_network) {
                let [from, to] = [hosts[0], apart].map(|host| &self.hosts[host].name);
                return Err(failed(Error::new(format!(
                    "nothing on it leads from {from:?} to {to:?} and back"
                ))));
            }
            pairs.extend(of_network);
            networks.push(Found {
                name,
                hosts,
                joints,
            });
        }

        Ok(Resolved {
            topology: self.clone(),
            profile: profile.clone(),
            networks,
            lanes: hardware.into_lanes(),
            pairs,
        })
    }
}

/// What `networks` are called: as each says, or its kind, with its number among those of that kind from the second on.
fn names(networks: &[Network]) -> Vec<String> {
    let mut of_kind = BTreeMap::<_, usize>::new();
    let names = networks.iter().map(|network| {
        let count = of_kind.entry(&network.kind).or_default();
        *count += 1;
        match (&network.name, *count) {
            (Some(name), _) => name.clone(),
            (None, 1) => network.kind.clone(),
            (None, count) => format!("{}-{count}", network.kind),
        }
    });
    names.collect()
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
    /// The description.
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

    /// What the network at `network` is called.
    pub fn network(&self, network: usize) -> &str {
        &self.networks[network].name
    }

    /// The hosts of the network at `network`, by their places, in its order.
    pub fn on(&self, network: usize) -> &[usize] {
        &self.networks[network].hosts
    }

    /// The links of the network at `network`: which of its hosts it connects straight to each other, and through which ports.
    pub fn joints(&self, network: usize) -> &[Joint] {
        &self.networks[network].joints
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
