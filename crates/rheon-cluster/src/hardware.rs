//! What each way through the hardware uses.

use std::collections::{BTreeMap, BTreeSet};

use crate::{
    DescriptionError, Error, NameError, Result,
    cabling::{Joins, Plug},
    description::{Host, Topology},
    forming::Link,
    names::{found, places},
    network::Lane,
    profile::{EachWay, Profile},
    units::{Micros, Rate},
};

/// What goes through a port uses.
#[derive(Clone, Debug)]
struct PortLanes {
    out: usize,
    into: usize,
    /// Its controller's, and those it shares with ports elsewhere.
    beyond: Vec<usize>,
    /// How long what leaves it takes.
    delay: Option<Micros>,
}

/// The lanes of all of a topology's hardware.
pub struct Hardware<'a> {
    lanes: Vec<Lane>,
    ports: BTreeMap<Plug<'a>, PortLanes>,
    /// Each switch's lane.
    switches: BTreeMap<&'a str, usize>,
}

/// A way for two hosts to be joined: what a message uses from the first to the second, and back.
#[derive(Clone, Debug)]
pub struct Way {
    /// The lanes, each way.
    pub lanes: [Vec<usize>; 2],
    /// The delay, each way, in nanoseconds.
    pub delays: [Option<u64>; 2],
}

impl<'a> Hardware<'a> {
    /// The lanes of `topology`, whose ports `joins` join, at what `profile` says they cost.
    pub fn new(topology: &'a Topology, joins: &[Joins<'a>], profile: &Profile) -> Result<Self> {
        let mut lanes = Vec::new();
        let mut lane = |name: String, rate: Option<u64>| {
            lanes.push(Lane { name, rate });
            lanes.len() - 1
        };

        // What ports share, wherever they are.
        let shared: BTreeMap<_, _> = (shared_lanes(topology).into_iter())
            .map(|name| {
                let costs = profile.lanes.get(name).copied().unwrap_or_default();
                let rate = costs.gbits_s.map(Rate::per_second);
                (name, lane(name.to_owned(), rate))
            })
            .collect();

        let mut ports = BTreeMap::new();
        for (place, host) in topology.hosts.iter().enumerate() {
            let of_host =
                ports_of(host, profile, &shared, &mut lane).map_err(|source| Error::OfHost {
                    host: host.name.clone(),
                    source: Box::new(source),
                })?;
            ports.extend((of_host.into_iter()).map(|(port, lanes)| ((place, port), lanes)));
        }

        let switches = switches(joins)
            .map(|name| {
                let costs = profile.switches.get(name).copied().unwrap_or_default();
                let rate = costs.gbits_s.map(Rate::per_second);
                (name, lane(name.to_owned(), rate))
            })
            .collect();

        Ok(Self {
            lanes,
            ports,
            switches,
        })
    }

    /// The way over `link`.
    pub fn way(&self, link: Link<'a>) -> Way {
        let [a, b] = link.ends.map(|plug| &self.ports[&plug]);
        let lanes = |from: &PortLanes, to: &PortLanes| {
            let shared = from.beyond.iter().chain(&to.beyond).copied();
            let mut lanes: Vec<_> = [from.out, to.into].into_iter().chain(shared).collect();
            lanes.extend(link.switch.map(|switch| self.switches[switch]));

            // What both ends share is used once.
            lanes.sort_unstable();
            lanes.dedup();
            lanes
        };
        Way {
            lanes: [lanes(a, b), lanes(b, a)],
            delays: [a, b].map(|port| port.delay.map(Micros::nanos)),
        }
    }

    /// Every lane.
    pub fn into_lanes(self) -> Vec<Lane> {
        self.lanes
    }

    /// Adds a lane of rate `rate`, for what is no part of the hardware: what a transport reaches between two hosts.
    pub fn add_lane(&mut self, name: String, rate: u64) -> usize {
        self.lanes.push(Lane {
            name,
            rate: Some(rate),
        });
        self.lanes.len() - 1
    }

    /// Every lane so far.
    pub fn lanes(&self) -> &[Lane] {
        &self.lanes
    }
}

/// The names of the switches among `joins`.
pub fn switches<'a>(joins: &[Joins<'a>]) -> impl Iterator<Item = &'a str> {
    joins.iter().filter_map(|joins| match joins {
        Joins::Switch(switch, _) => Some(*switch),
        Joins::Cable(_) => None,
    })
}

/// The lanes that ports of `topology` name, wherever they are.
pub fn shared_lanes(topology: &Topology) -> BTreeSet<&str> {
    let ports = topology.hosts.iter().flat_map(|host| host.ports.values());
    let named = ports.flat_map(|port| &port.through);
    named.map(String::as_str).collect()
}

/// The lanes of `host`'s ports, by name, with those of its controllers.
fn ports_of<'a>(
    host: &'a Host,
    profile: &Profile,
    shared: &BTreeMap<&str, usize>,
    lane: &mut impl FnMut(String, Option<u64>) -> usize,
) -> Result<Vec<(&'a str, PortLanes)>> {
    let name = &host.name;
    let costs = profile.hosts.get(name).cloned().unwrap_or_default();
    let controllers: BTreeMap<_, _> = places("controllers", host.controllers.iter())?
        .into_keys()
        .map(|controller| {
            let costs = costs.controllers.get(controller).copied();
            let rate = costs.unwrap_or_default().gbits_s.map(Rate::per_second);
            (controller, lane(format!("{name}.{controller}"), rate))
        })
        .collect();

    let mut ports = Vec::new();
    for (port, described) in &host.ports {
        let failed = |source: DescriptionError| Error::OfPort {
            port: port.clone(),
            source,
        };
        if port.contains('.') {
            return Err(failed(DescriptionError::Dot {
                host: name.clone(),
                port: port.clone(),
            }));
        }
        let on = found("controller", described.controller.as_slice(), |name| {
            controllers.get(name).copied()
        });
        let through = found("lane", &described.through, |name| shared.get(name).copied());
        let failed_name = |error: NameError| failed(error.into());
        let beyond = [on.map_err(failed_name)?, through.map_err(failed_name)?].concat();

        let costs = costs.ports.get(port).copied().unwrap_or_default();
        let [out, into] = match costs.gbits_s.map(EachWay::both) {
            Some(rates) => rates.map(|rate| Some(rate.per_second())),
            None => [None; 2],
        };
        let lanes = PortLanes {
            out: lane(format!("{name}.{port}: out"), out),
            into: lane(format!("{name}.{port}: in"), into),
            beyond,
            delay: costs.delay_us,
        };
        ports.push((port.as_str(), lanes));
    }
    Ok(ports)
}
