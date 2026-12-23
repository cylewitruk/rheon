//! What is plugged into what, and what each way through it uses.

use std::collections::{BTreeMap, BTreeSet};

use rheon_settings::{Error, Result};

use crate::{
    description::{End, Host, PortOf, Topology},
    names::{found, places},
    network::Lane,
    profile::{EachWay, Profile},
    units::{Micros, Rate},
};

/// A port that is plugged in: its host, by its place, and its name there.
pub type Plug<'a> = (usize, &'a str);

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

/// A topology's cables, found, with the lanes of all its hardware.
pub struct Hardware<'a> {
    lanes: Vec<Lane>,
    ports: BTreeMap<Plug<'a>, PortLanes>,
    /// Each switch's lane.
    switches: BTreeMap<&'a str, usize>,
    cables: BTreeMap<&'a str, Plugged<'a>>,
}

/// Where a cable's ends are.
#[derive(Clone, Copy, Debug)]
pub enum Plugged<'a> {
    /// In a port each.
    Ports([Plug<'a>; 2]),
    /// In a port and a switch.
    Switch(Plug<'a>, &'a str),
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
    /// Finds what `topology` plugs into what, at what `profile` says it costs. `hosts` has each host's place, by its name.
    pub fn new(
        topology: &'a Topology,
        hosts: &BTreeMap<&str, usize>,
        profile: &Profile,
    ) -> Result<Self> {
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
            let of_host = ports_of(host, profile, &shared, &mut lane)
                .map_err(|error| Error::new(format!("host {:?}: {error}", host.name)))?;
            ports.extend((of_host.into_iter()).map(|(port, lanes)| ((place, port), lanes)));
        }

        if let Some(name) = topology.switches.iter().find(|name| name.contains('.')) {
            return Err(Error::new(format!(
                "switch {name:?} has a dot in its name, by which a cable's end would be a host's port"
            )));
        }
        let switches = places("switches", topology.switches.iter())?
            .into_keys()
            .map(|name| {
                let costs = profile.switches.get(name).copied().unwrap_or_default();
                let rate = costs.gbits_s.map(Rate::per_second);
                (name, lane(name.to_owned(), rate))
            })
            .collect();

        let mut hardware = Self {
            lanes,
            ports,
            switches,
            cables: BTreeMap::new(),
        };
        hardware.plug_in(topology, hosts)?;
        Ok(hardware)
    }

    /// Finds the ends of every cable. A port has one cable at most.
    fn plug_in(&mut self, topology: &'a Topology, hosts: &BTreeMap<&str, usize>) -> Result<()> {
        let mut taken = BTreeSet::new();
        for (name, cable) in &topology.cables {
            let mut plug = |of: &'a PortOf| {
                let host = *(hosts.get(of.host.as_str()))
                    .ok_or_else(|| Error::new(format!("no host {:?}", of.host)))?;
                let plug = (host, of.port.as_str());
                if !self.ports.contains_key(&plug) {
                    return Err(Error::new(format!(
                        "host {:?} has no port {:?}",
                        of.host, of.port
                    )));
                }
                if !taken.insert(plug) {
                    return Err(Error::new(format!("port \"{of}\" is plugged in twice")));
                }
                Ok(plug)
            };
            let plugged = match &cable.0 {
                [End::Port(a), End::Port(b)] => {
                    plug(a).and_then(|a| Ok(Plugged::Ports([a, plug(b)?])))
                }
                [End::Port(port), End::Switch(switch)] | [End::Switch(switch), End::Port(port)] => {
                    plug(port).and_then(|port| {
                        let known = self.switches.contains_key(switch.as_str());
                        known
                            .then_some(Plugged::Switch(port, switch))
                            .ok_or_else(|| Error::new(format!("no switch {switch:?}")))
                    })
                }
                [End::Switch(a), End::Switch(b)] => Err(Error::new(format!(
                    "it joins {a:?} and {b:?}, of which neither is a port, written host.port"
                ))),
            };
            let plugged =
                plugged.map_err(|error| Error::new(format!("cable {name:?}: {error}")))?;
            self.cables.insert(name, plugged);
        }
        Ok(())
    }

    /// Where the ends of the cable `name` are, if it is there.
    pub fn cable(&self, name: &str) -> Option<Plugged<'a>> {
        self.cables.get(name).copied()
    }

    /// The way between two ports that a cable joins, or cables into `switch`.
    pub fn way(&self, ends: [Plug<'a>; 2], switch: Option<&str>) -> Way {
        let [a, b] = ends.map(|plug| &self.ports[&plug]);
        let lanes = |from: &PortLanes, to: &PortLanes| {
            let shared = from.beyond.iter().chain(&to.beyond).copied();
            let mut lanes: Vec<_> = [from.out, to.into].into_iter().chain(shared).collect();
            lanes.extend(switch.map(|switch| self.switches[switch]));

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
        let failed = |error: Error| Error::new(format!("port {port:?}: {error}"));
        if port.contains('.') {
            return Err(failed(Error::new(format!(
                "it has a dot in its name, which parts a host from its port in {name}.{port}"
            ))));
        }
        let on = found("controller", described.controller.as_slice(), |name| {
            controllers.get(name).copied()
        });
        let through = found("lane", &described.through, |name| shared.get(name).copied());
        let beyond = [on.map_err(failed)?, through.map_err(failed)?].concat();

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
