//! A topology read through: every name found, every two ranks that can talk, and who asks whom.

use std::{
    collections::{BTreeMap, BTreeSet},
    slice,
};

use rheon_settings::{Error, Result};

use crate::{
    description::{Device, Group, Memory, Rank, Topology},
    network::{self, Kinds, Lane, Limits, Path, Paths, Wires},
    units::Rate,
    ways::{self, Ways},
};

/// Two ranks that a network leads between, both ways. Its number is its place among all of them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Pair {
    /// The ranks, by their places in the topology.
    pub ranks: [usize; 2],
    /// The network, by its place.
    pub network: usize,
    /// How a message gets from the first rank to the second, and from the second to the first.
    pub paths: [Path; 2],
    /// What a leg over it is held to.
    pub limits: Limits,
}

impl Pair {
    /// The rank at its other end from `rank`, if `rank` is at one.
    pub fn across(&self, rank: usize) -> Option<usize> {
        let at = self.ranks.iter().position(|&end| end == rank)?;
        Some(self.ranks[1 - at])
    }

    /// The paths of a request from `rank` and of its reply, if `rank` is at an end.
    pub fn from(&self, rank: usize) -> Option<[&Path; 2]> {
        let [there, back] = &self.paths;
        let at = self.ranks.iter().position(|&end| end == rank)?;
        Some(if at == 0 {
            [there, back]
        } else {
            [back, there]
        })
    }
}

/// What a role is on: a rank, or a group. By its place among them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Endpoint {
    /// A rank.
    Rank(usize),
    /// A group.
    Group(usize),
}

/// A role, its names found.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Part {
    on: Vec<Endpoint>,
    /// The ranks that its requests come from.
    askers: Vec<usize>,
}

/// A topology with every name found.
#[derive(Clone, Debug, PartialEq)]
pub struct Resolved {
    topology: Topology,
    /// Each rank's host.
    hosts: Vec<usize>,
    /// Each group's ranks.
    groups: Vec<Vec<usize>>,
    lanes: Vec<Lane>,
    pairs: Vec<Pair>,
    roles: Vec<Part>,
}

impl Topology {
    /// Finds every name, asks `kinds` for the networks' paths, and checks that whoever asks reaches whom it asks. It is the same on
    /// every rank that reads the same description with the same kinds.
    pub fn resolve(&self, kinds: &impl Kinds) -> Result<Resolved> {
        let ranks = places("ranks", self.ranks.iter().map(|rank| &rank.name))?;
        let hosts = self.hosts_of_ranks()?;
        let groups = self.ranks_of_groups(&ranks)?;
        let roles = self.parts(&ranks, &groups)?;
        let (lanes, pairs) = self.joined(&ranks, kinds)?;

        let resolved = Resolved {
            topology: self.clone(),
            hosts,
            groups,
            lanes,
            pairs,
            roles,
        };
        resolved.check_reached()?;
        Ok(resolved)
    }

    /// Each rank's host, on which its devices and disks are.
    fn hosts_of_ranks(&self) -> Result<Vec<usize>> {
        let hosts = places("hosts", self.hosts.iter().map(|host| &host.name))?;
        let on_hosts = (self.hosts.iter())
            .map(|host| {
                let failed = |error: Error| Error::new(format!("host {:?}: {error}", host.name));
                for device in &host.devices {
                    if device.memory == Memory::Host && device.memory_gib.is_some() {
                        let device = &device.name;
                        let what = format!("device {device:?} has a size for its host's memory");
                        return Err(failed(Error::new(what)));
                    }
                }
                let devices = host.devices.iter().map(|device| &device.name);
                let disks = host.disks.iter().map(|disk| &disk.name);
                Ok([
                    places("devices", devices).map_err(failed)?,
                    places("disks", disks).map_err(failed)?,
                ])
            })
            .collect::<Result<Vec<_>>>()?;

        let host_of = |rank: &Rank| {
            let (name, on) = (&rank.name, &rank.host);
            let failed = |what: String| Error::new(format!("rank {name:?}: {what}"));
            let host =
                *(hosts.get(on.as_str())).ok_or_else(|| failed(format!("no host {on:?}")))?;

            let [devices, disks] = &on_hosts[host];
            for (what, named, there) in [
                ("device", &rank.uses, devices),
                ("disk", &rank.reads, disks),
            ] {
                found(what, named, |one| there.get(one))
                    .map_err(|error| failed(format!("{error} on host {on:?}")))?;
            }
            Ok(host)
        };
        self.ranks.iter().map(host_of).collect()
    }

    /// Each group's ranks.
    fn ranks_of_groups(&self, ranks: &BTreeMap<&str, usize>) -> Result<Vec<Vec<usize>>> {
        places("groups", self.groups.iter().map(|group| &group.name))?;
        let ranks_of = |group: &Group| {
            let name = &group.name;
            if ranks.contains_key(name.as_str()) {
                return Err(Error::new(format!("a rank and a group named {name:?}")));
            }
            some("rank", &group.ranks, |rank| ranks.get(rank).copied())
                .map_err(|error| Error::new(format!("group {name:?}: {error}")))
        };
        self.groups.iter().map(ranks_of).collect()
    }

    /// Each role's endpoints, and the ranks that ask for it.
    fn parts(&self, ranks: &BTreeMap<&str, usize>, groups: &[Vec<usize>]) -> Result<Vec<Part>> {
        let named = places("roles", self.roles.iter().map(|role| &role.name))?;
        let endpoint = |name: &str| {
            let group = || self.groups.iter().position(|group| group.name == name);
            let rank = ranks.get(name).copied().map(Endpoint::Rank);
            rank.or_else(|| group().map(Endpoint::Group))
        };

        let mut on = Vec::new();
        let mut asked_by = Vec::new();
        for role in &self.roles {
            let failed = |error| Error::new(format!("role {:?}: {error}", role.name));
            on.push(some("rank or group", &role.on, endpoint).map_err(failed)?);
            let asks = found("role", &role.asked_by, |name| named.get(name).copied());
            asked_by.push(asks.map_err(failed)?);
        }
        if let Some(ring) = ring(&asked_by) {
            let ring: Vec<_> = ring.iter().map(|&role| &self.roles[role].name).collect();
            return Err(Error::new(format!(
                "roles that ask each other in a ring: {ring:?}"
            )));
        }

        let askers = |roles: &Vec<usize>| {
            let mut askers = Vec::new();
            for &endpoint in roles.iter().flat_map(|&role| &on[role]) {
                let asks = match endpoint {
                    Endpoint::Rank(rank) => rank,
                    Endpoint::Group(group) => groups[group][0],
                };
                if !askers.contains(&asks) {
                    askers.push(asks);
                }
            }
            askers
        };
        let askers: Vec<_> = asked_by.iter().map(askers).collect();
        let parts = on.into_iter().zip(askers);
        Ok(parts.map(|(on, askers)| Part { on, askers }).collect())
    }

    /// Every lane, those that links share first, and every two ranks that a network leads between.
    fn joined(
        &self,
        ranks: &BTreeMap<&str, usize>,
        kinds: &impl Kinds,
    ) -> Result<(Vec<Lane>, Vec<Pair>)> {
        let shared = places("lanes", self.lanes.iter().map(|lane| &lane.name))?;
        places("networks", self.networks.iter().map(|net| &net.name))?;

        let mut lanes: Vec<_> = (self.lanes.iter())
            .map(|lane| Lane {
                name: lane.name.clone(),
                rate: lane.gbits_s.map(Rate::per_second),
            })
            .collect();
        let mut pairs = Vec::new();
        for network in 0..self.networks.len() {
            let shared = |name: &str| shared.get(name).copied();
            pairs.extend(self.pairs(network, ranks, &mut lanes, shared, kinds)?);
        }
        Ok((lanes, pairs))
    }

    /// Every two ranks that `network` leads between both ways, in its order. Adds the network's lanes.
    fn pairs(
        &self,
        network: usize,
        ranks: &BTreeMap<&str, usize>,
        lanes: &mut Vec<Lane>,
        shared: impl Fn(&str) -> Option<usize>,
        kinds: &impl Kinds,
    ) -> Result<Vec<Pair>> {
        let described = &self.networks[network];
        let failed = |what: String| Error::new(format!("network {:?}: {what}", described.name));

        let on = found("rank", &described.ranks, |rank| ranks.get(rank).copied())
            .map_err(|error| failed(error.to_string()))?;
        let hops = network::joined(described, lanes, shared)?;
        let wires = Wires::new(described, hops, lanes);
        let Paths {
            limits,
            mut between,
        } = (kinds.paths_of(&wires))
            .ok_or_else(|| {
                let (kind, known) = (&described.kind, kinds.names().join(", "));
                failed(format!("no kind {kind:?} among those given ({known})"))
            })?
            .map_err(|error| failed(error.to_string()))?;

        let mut pairs = Vec::new();
        for (a, &first) in on.iter().enumerate() {
            for (b, &second) in on.iter().enumerate().skip(a + 1) {
                let paths = between[a][b].take().zip(between[b][a].take());
                pairs.extend(paths.map(|(there, back)| Pair {
                    ranks: [first, second],
                    network,
                    paths: [there, back],
                    limits,
                }));
            }
        }
        Ok(pairs)
    }
}

/// Where each of `names` is, which are all different.
fn places<'a>(
    of: &str,
    names: impl Iterator<Item = &'a String>,
) -> Result<BTreeMap<&'a str, usize>> {
    let mut places = BTreeMap::new();
    for (place, name) in names.enumerate() {
        if places.insert(name.as_str(), place).is_some() {
            return Err(Error::new(format!("two {of} named {name:?}")));
        }
    }
    Ok(places)
}

/// What `find` finds for each of `names`, which are all different.
fn found<T>(of: &str, names: &[String], find: impl Fn(&str) -> Option<T>) -> Result<Vec<T>> {
    let mut seen = BTreeSet::new();
    let each = |name: &String| {
        if !seen.insert(name.clone()) {
            return Err(Error::new(format!("{name:?} is there twice")));
        }
        find(name).ok_or_else(|| Error::new(format!("no {of} {name:?}")))
    };
    names.iter().map(each).collect()
}

/// The same, of at least one name.
fn some<T>(of: &str, names: &[String], find: impl Fn(&str) -> Option<T>) -> Result<Vec<T>> {
    if names.is_empty() {
        return Err(Error::new(format!("it names no {of}")));
    }
    found(of, names, find)
}

/// Roles that ask each other in a ring, if some do, given who asks each.
fn ring(asked_by: &[Vec<usize>]) -> Option<Vec<usize>> {
    let mut left: Vec<_> = (0..asked_by.len()).collect();
    loop {
        let before = left.len();
        let asked = left.clone();
        left.retain(|&role| asked_by[role].iter().any(|asks| asked.contains(asks)));
        if left.len() == before {
            break;
        }
    }

    // Each that is left is asked by another that is, so going from one to the next comes round.
    let mut walked = vec![*left.first()?];
    loop {
        let last = walked[walked.len() - 1];
        let next = *asked_by[last].iter().find(|asks| left.contains(asks))?;
        if let Some(first) = walked.iter().position(|&role| role == next) {
            return Some(walked.split_off(first));
        }
        walked.push(next);
    }
}

impl Resolved {
    /// Fails if a rank that asks for a role can't reach one that it is on, or a group's first rank another of the group.
    fn check_reached(&self) -> Result<()> {
        let part = self.parts_joined();
        let name = |rank: usize| &self.topology.ranks[rank].name;

        for (group, ranks) in self.topology.groups.iter().zip(&self.groups) {
            let first = ranks[0];
            if let Some(&apart) = ranks.iter().find(|&&rank| part[rank] != part[first]) {
                let (of, from, to) = (&group.name, name(first), name(apart));
                let what = format!("group {of:?}: no network leads from {from:?} to {to:?}");
                return Err(Error::new(what));
            }
        }

        for (role, Part { on, askers }) in self.topology.roles.iter().zip(&self.roles) {
            for &asks in askers {
                let mut on = on.iter();
                if let Some(&apart) = on.find(|&&to| part[self.receives(to)] != part[asks]) {
                    let (of, from, to) = (&role.name, name(asks), self.name(apart));
                    return Err(Error::new(format!(
                        "role {of:?}: no network leads from {from:?}, which asks for it, to {to:?}"
                    )));
                }
            }
        }
        Ok(())
    }

    /// For each rank, the lowest that pairs join it to: ranks that reach each other have the same.
    fn parts_joined(&self) -> Vec<usize> {
        let mut lowest: Vec<_> = (0..self.topology.ranks.len()).collect();
        for pair in &self.pairs {
            let [a, b] = pair.ranks.map(|rank| lowest[rank]);
            if a != b {
                for own in &mut lowest {
                    if *own == a.max(b) {
                        *own = a.min(b);
                    }
                }
            }
        }
        lowest
    }

    /// The description.
    pub const fn topology(&self) -> &Topology {
        &self.topology
    }

    /// The place of the rank `name`.
    pub fn rank(&self, name: &str) -> Option<usize> {
        self.topology
            .ranks
            .iter()
            .position(|rank| rank.name == name)
    }

    /// The place of the role `name`.
    pub fn role(&self, name: &str) -> Option<usize> {
        self.topology
            .roles
            .iter()
            .position(|role| role.name == name)
    }

    /// The place of a rank's host.
    pub fn host(&self, rank: usize) -> usize {
        self.hosts[rank]
    }

    /// The devices that a rank uses, in the order it names them.
    pub fn devices(&self, rank: usize) -> impl Iterator<Item = &Device> {
        let on = &self.topology.hosts[self.hosts[rank]].devices;
        let named = self.topology.ranks[rank].uses.iter();
        named.filter_map(|name| on.iter().find(|device| device.name == *name))
    }

    /// Every lane: first those that links share, in the description's order, then each network's.
    pub fn lanes(&self) -> &[Lane] {
        &self.lanes
    }

    /// Every two ranks that a network leads between, by their numbers: network by network, in the order of its ranks.
    pub fn pairs(&self) -> &[Pair] {
        &self.pairs
    }

    /// The ranks and groups that a role is on, by their numbers in it.
    pub fn endpoints(&self, role: usize) -> &[Endpoint] {
        &self.roles[role].on
    }

    /// The ranks that a role's requests come from: those that receive for the ranks and groups of the roles that ask for it.
    pub fn askers(&self, role: usize) -> &[usize] {
        &self.roles[role].askers
    }

    /// An endpoint's name.
    pub fn name(&self, endpoint: Endpoint) -> &str {
        match endpoint {
            Endpoint::Rank(rank) => &self.topology.ranks[rank].name,
            Endpoint::Group(group) => &self.topology.groups[group].name,
        }
    }

    /// An endpoint's ranks, in order.
    pub fn members<'a>(&'a self, endpoint: &'a Endpoint) -> &'a [usize] {
        match endpoint {
            Endpoint::Rank(rank) => slice::from_ref(rank),
            Endpoint::Group(group) => &self.groups[*group],
        }
    }

    /// The rank that receives what is asked of an endpoint, and sends what it asks. Several endpoints may have the same.
    pub fn receives(&self, endpoint: Endpoint) -> usize {
        self.members(&endpoint)[0]
    }

    /// Whether a rank only relays: it is in no role, nor in a group that is.
    pub fn only_relays(&self, rank: usize) -> bool {
        let mut on = self.roles.iter().flat_map(|part| &part.on);
        !on.any(|endpoint| self.members(endpoint).contains(&rank))
    }

    /// The ways from the rank at `from` to every other, for requests and replies of `message_kib`: a role's, or those of what a group's
    /// ranks send each other.
    pub fn ways(&self, from: usize, message_kib: u32) -> Ways<'_> {
        ways::ways(self, from, message_kib)
    }
}
