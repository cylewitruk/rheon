//! How messages cross a network: the lanes they queue for, and the paths that the network's kind takes over them.

use std::collections::VecDeque;

use rheon_settings::{Error, Result};

use crate::{
    description::Network,
    units::{self, Micros},
};

/// What messages queue for: one direction of a link, a rank's port, or what several links share.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Lane {
    /// Its name, for a reader.
    pub name: String,
    /// Bytes a second, if that was said.
    pub rate: Option<u64>,
}

/// From one rank straight to another: lanes used at the same time, then a delay.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Hop {
    /// The lanes, by their places in the topology's.
    pub lanes: Vec<usize>,
    /// Nanoseconds, if that was said.
    pub delay: Option<u64>,
}

/// How a message goes from one rank to another inside a network: over each stage's lanes in turn, then a delay.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Path {
    /// Each stage's lanes, used at the same time, by their places in the topology's.
    pub stages: Vec<Vec<usize>>,
    /// Nanoseconds, if every hop's was said.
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

    /// Nanoseconds that a message of `bytes` takes with nothing else on its lanes, or what isn't known of `lanes` or the delay.
    pub fn alone(&self, bytes: u64, lanes: &[Lane]) -> Result<u128, Missing> {
        let mut took = self.delay.ok_or(Missing::Delay)?;
        for stage in &self.stages {
            let mut slowest = 0;
            for &lane in stage {
                let rate = lanes[lane].rate.ok_or(Missing::Rate(lane))?;
                slowest = slowest.max(units::nanos(bytes, rate));
            }
            took += slowest;
        }
        Ok(took)
    }
}

/// A cost that a path's time needs and nobody gave.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Missing {
    /// The rate of the lane at this place.
    Rate(usize),
    /// The delay of one of its hops.
    Delay,
}

/// A network as its kind sees it: its ranks, by their places in it, and how they are joined.
pub struct Wires<'a> {
    network: &'a Network,
    /// From each rank to each.
    hops: Vec<Vec<Option<Hop>>>,
    lanes: &'a [Lane],
}

impl<'a> Wires<'a> {
    /// `network`, whose ranks are joined by `hops` over `lanes`, from each to each.
    pub const fn new(network: &'a Network, hops: Vec<Vec<Option<Hop>>>, lanes: &'a [Lane]) -> Self {
        Self {
            network,
            hops,
            lanes,
        }
    }

    /// The network, as described.
    pub const fn network(&self) -> &'a Network {
        self.network
    }

    /// The topology's lanes.
    pub const fn lanes(&self) -> &'a [Lane] {
        self.lanes
    }

    /// How many ranks are on it.
    pub const fn ranks(&self) -> usize {
        self.hops.len()
    }

    /// Straight from one rank to another, if they are joined.
    pub fn hop(&self, from: usize, to: usize) -> Option<&Hop> {
        self.hops[from][to].as_ref()
    }

    /// What `paths` gives from each rank, in order.
    pub fn from_each(&self, paths: impl Fn(usize) -> Vec<Option<Path>>) -> Vec<Vec<Option<Path>>> {
        (0..self.ranks()).map(paths).collect()
    }

    /// The path of fewest hops from `from` to each rank it can reach, through others; of equal ones, the one found by asking each
    /// rank's neighbours in the network's order. For a kind whose transport forwards so.
    pub fn fewest_hops(&self, from: usize) -> Vec<Option<Path>> {
        let mut before = vec![None; self.ranks()];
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

    /// The paths from `from` in the tree in which each rank comes after `before` it.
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
        (0..self.ranks()).map(path).collect()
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
    /// The path that the transport takes from each rank to each, by their places in the network: none to itself, nor to one it can't
    /// reach.
    pub between: Vec<Vec<Option<Path>>>,
}

/// A kind of network, which a transport gives: how messages get from one of its ranks to another.
#[diagnostic::on_unimplemented(
    message = "`{Self}` isn't a kind of network",
    note = "a transport's crate has its kinds, such as `rheon_transport_jaccl::JacclRouted`; `rheon_topology::Direct` is any link or switch"
)]
pub trait Kind {
    /// Its name, as a network's `kind` says it.
    const NAME: &'static str;

    /// What its transport makes of `wires`. It fails if the transport can't connect such a network.
    fn paths(&self, wires: &Wires<'_>) -> Result<Paths>;
}

/// The kinds that a program knows: one, or a tuple of them.
#[diagnostic::on_unimplemented(
    message = "`{Self}` isn't a kind of network, nor a tuple of up to six",
    note = "a topology is resolved with the kinds its networks may be, such as `(Direct, JacclRouted)`"
)]
pub trait Kinds {
    /// Their names, in order.
    fn names(&self) -> Vec<&'static str>;

    /// What the first of them with the name that `wires`' network gives says of it, or none if none has that name.
    fn paths_of(&self, wires: &Wires<'_>) -> Option<Result<Paths>>;
}

impl<K: Kind> Kinds for K {
    fn names(&self) -> Vec<&'static str> {
        vec![K::NAME]
    }

    fn paths_of(&self, wires: &Wires<'_>) -> Option<Result<Paths>> {
        (wires.network().kind == K::NAME).then(|| self.paths(wires))
    }
}

macro_rules! kinds_of {
    ($($kind:ident $at:tt),+) => {
        impl<$($kind: Kind),+> Kinds for ($($kind,)+) {
            fn names(&self) -> Vec<&'static str> {
                vec![$($kind::NAME),+]
            }

            fn paths_of(&self, wires: &Wires<'_>) -> Option<Result<Paths>> {
                None$(.or_else(|| self.$at.paths_of(wires)))+
            }
        }
    };
}

kinds_of!(A 0);
kinds_of!(A 0, B 1);
kinds_of!(A 0, B 1, C 2);
kinds_of!(A 0, B 1, C 2, D 3);
kinds_of!(A 0, B 1, C 2, D 3, E 4);
kinds_of!(A 0, B 1, C 2, D 3, E 4, F 5);

/// A link or a switch between two ranks, never through a third.
#[derive(Clone, Copy, Debug, Default)]
pub struct Direct;

impl Kind for Direct {
    const NAME: &'static str = "direct";

    fn paths(&self, wires: &Wires<'_>) -> Result<Paths> {
        let straight = |from, to| wires.hop(from, to).map(|hop| Path::over([hop]));
        Ok(Paths {
            limits: Limits::default(),
            between: wires
                .from_each(|from| (0..wires.ranks()).map(|to| straight(from, to)).collect()),
        })
    }
}

/// How the ranks of `network` are joined, adding its own lanes to `lanes`, in which `shared` finds one that links share.
pub fn joined(
    network: &Network,
    lanes: &mut Vec<Lane>,
    shared: impl Fn(&str) -> Option<usize>,
) -> Result<Vec<Vec<Option<Hop>>>> {
    let (name, ranks) = (&network.name, &network.ranks);
    let failed = |what: String| Error::new(format!("network {name:?}: {what}"));
    if network.ports.is_some() && !network.links.is_empty() {
        return Err(failed(
            "it has links and ports, and one of them joins its ranks".into(),
        ));
    }

    let mut lane = |name: String, rate: Option<u64>| {
        lanes.push(Lane { name, rate });
        lanes.len() - 1
    };
    let mut hops = vec![vec![None; ranks.len()]; ranks.len()];

    // At a switch, or with nothing said, each rank has a lane out and one in, whoever is at the other end.
    if network.links.is_empty() {
        let rates = network.ports.and_then(|ports| ports.gbits_s);
        let [out, into] = [0, 1].map(|way| rates.map(|rates| rates.each()[way].per_second()));
        let ports: Vec<_> = (ranks.iter())
            .map(|rank| {
                [
                    lane(format!("{name}: out of {rank}"), out),
                    lane(format!("{name}: into {rank}"), into),
                ]
            })
            .collect();

        for (from, [out, _]) in ports.iter().enumerate() {
            for (to, [_, into]) in ports.iter().enumerate().filter(|(to, _)| *to != from) {
                hops[from][to] = Some(Hop {
                    lanes: vec![*out, *into],
                    delay: network.delay_us.map(Micros::nanos),
                });
            }
        }
        return Ok(hops);
    }

    for link in &network.links {
        let [a, b] = &link.between;
        let at = |rank: &String| {
            (ranks.iter().position(|on| on == rank))
                .ok_or_else(|| failed(format!("a link of {rank:?}, which isn't on it")))
        };
        let ends = [at(a)?, at(b)?];
        if ends[0] == ends[1] {
            return Err(failed(format!("a link from {a:?} to itself")));
        }
        if hops[ends[0]][ends[1]].is_some() {
            return Err(failed(format!("two links between {a:?} and {b:?}")));
        }

        let through = (link.through.iter())
            .map(|name| shared(name).ok_or_else(|| failed(format!("no lane {name:?}"))))
            .collect::<Result<Vec<_>>>()?;
        let delay = (link.delay_us.or(network.delay_us)).map(Micros::nanos);

        for (way, [from, to]) in [ends, [ends[1], ends[0]]].into_iter().enumerate() {
            let rate = link.gbits_s.map(|rates| rates.each()[way].per_second());
            let own = lane(format!("{name}: {} to {}", ranks[from], ranks[to]), rate);
            hops[from][to] = Some(Hop {
                lanes: [own].into_iter().chain(through.iter().copied()).collect(),
                delay,
            });
        }
    }
    Ok(hops)
}
