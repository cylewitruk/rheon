//! What tests of a topology, and of what is built on one, share: the named layouts, topologies made up from a seed, and two kinds of
//! network whose transports would forward.

use std::collections::BTreeSet;

use rheon_settings::{Error, Layers, Result};
use serde_json::Map;

use crate::{
    Compute, Device, Direct, Disk, Group, Host, Kind, Limits, Link, Network, Path, Paths, Ports,
    Rank, Rate, Rates, Role, SharedLane, Topology, Wires, Work,
};

macro_rules! layouts {
    ($($name:literal),+ $(,)?) => {
        /// Every named layout: its name and its file. Their networks are of the kinds in [`KINDS`].
        pub const LAYOUTS: &[(&str, &str)] =
            &[$(($name, include_str!(concat!("../layouts/", $name, ".toml")))),+];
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
pub const KINDS: (Direct, FewestHops, Quickest) = (Direct, FewestHops, Quickest);

/// Reads a layout's file, of which nothing may be left unread.
///
/// # Panics
///
/// If it can't be read, or something in it wasn't.
pub fn read(file: &'static str) -> Topology {
    let read = Layers::new().toml(file).read::<Topology>();
    let read = read.unwrap_or_else(|error| panic!("a layout: {error}"));
    assert_eq!(read.unread, [""; 0], "a layout");
    read.settings
}

/// A network that forwards by the fewest hops, whatever the links' speeds.
#[derive(Clone, Copy, Debug, Default)]
pub struct FewestHops;

impl Kind for FewestHops {
    const NAME: &'static str = "fewest-hops";

    fn paths(&self, wires: &Wires<'_>) -> Result<Paths> {
        Ok(Paths {
            limits: Limits::default(),
            between: wires.from_each(|from| wires.fewest_hops(from)),
        })
    }
}

/// A network that forwards by the path that takes a message of 16 KiB the least time, a hop that lacks a cost taking none.
#[derive(Clone, Copy, Debug, Default)]
pub struct Quickest;

impl Kind for Quickest {
    const NAME: &'static str = "quickest";

    fn paths(&self, wires: &Wires<'_>) -> Result<Paths> {
        Ok(Paths {
            limits: Limits::default(),
            between: wires.from_each(|from| Self::from(wires, from)),
        })
    }
}

impl Quickest {
    /// The paths from one rank.
    fn from(wires: &Wires<'_>, from: usize) -> Vec<Option<Path>> {
        // Time, then hops, so that a way without a cost doesn't go round.
        let mut best = vec![None; wires.ranks()];
        let mut before = vec![None; wires.ranks()];
        best[from] = Some((0, 0));

        for _ in 1..wires.ranks() {
            for at in 0..wires.ranks() {
                for to in 0..wires.ranks() {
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

/// What the costs of a made-up topology are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Costs {
    /// All there.
    Given,
    /// Times of zero and messages of no bytes, so that every way costs the same.
    Zero,
    /// Some left out.
    Missing,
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

/// A topology that `seed` makes: two to eight ranks on networks of the kinds in [`KINDS`], joined in all ways that a description has;
/// up to two groups of them, which may overlap; and two or three roles on ranks and groups, the later ones asked by earlier ones. In
/// one of eight a rank is on none of the networks that join the others.
pub fn made_up(seed: u64, costs: Costs) -> Topology {
    let mut made = MakingUp {
        numbers: Numbers::new(seed),
        costs,
    };
    let count = 2 + made.numbers.below(7);
    let names: Vec<_> = (0..count).map(|rank| format!("rank-{rank}")).collect();

    let hosts = (0..count).map(|host| made.host(host)).collect();
    let ranks = (names.iter().enumerate())
        .map(|(place, name)| made.rank(name, place))
        .collect();
    let lanes: Vec<_> = (0..made.numbers.below(3))
        .map(|lane| SharedLane {
            name: format!("lane-{lane}"),
            gbits_s: made.cost(&[10.0, 40.0]),
        })
        .collect();

    let left_out = (made.numbers.once_in(8)).then(|| made.numbers.below(count));
    let on: Vec<_> = (0..count).filter(|&rank| Some(rank) != left_out).collect();
    let networks = made.memberships(&on);
    let networks = (networks.iter().enumerate())
        .map(|(place, on)| {
            let on: Vec<_> = on.iter().map(|&rank| names[rank].clone()).collect();
            made.network(place, on, &lanes)
        })
        .collect();

    let groups: Vec<_> = (0..made.numbers.below(3))
        .map(|group| {
            let ranks = made.some_of(&names, 3);
            Group::new(format!("group-{group}"), "tensor").ranks(ranks)
        })
        .collect();
    let of_groups = groups.iter().map(|group| group.name.clone());
    let endpoints: Vec<_> = names.into_iter().chain(of_groups).collect();
    let roles = made.roles(&endpoints);

    Topology {
        hosts,
        ranks,
        groups,
        networks,
        lanes,
        roles,
    }
}

struct MakingUp {
    numbers: Numbers,
    costs: Costs,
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

    fn work(&mut self) -> Option<Work> {
        Some(Work {
            call_us: self.time(&[2.0, 15.0, 60.0])?,
            gbytes_s: self.cost(&[5.0, 20.0])?,
        })
    }

    fn host(&mut self, place: usize) -> Host {
        Host {
            name: format!("host-{place}"),
            memory_gib: self.cost(&[32.0, 48.0, 64.0]),
            relay: self.work(),
            devices: vec![self.device("cores"), self.device("gpu")],
            disks: vec![Disk {
                name: "disk".into(),
                gbytes_s: self.cost(&[3.0, 6.0]),
                delay_us: self.time(&[80.0]),
                at_once: Some(8),
            }],
        }
    }

    /// A device in its host's memory, or with its own.
    fn device(&mut self, name: &str) -> Device {
        let mut device = Device::in_host_memory(name, name);
        if self.numbers.once_in(2) {
            device = Device::with_own_memory(name, name);
            device.memory_gib = self.cost(&[8.0, 24.0]);
            device.copy = self.work();
        }
        device.compute = self.work().map(|Work { call_us, gbytes_s }| Compute {
            call_us,
            gbytes_s,
            gflops: Rate::try_from(500.0).expect("a rate"),
        });
        device
    }

    /// One to `most` of `names`, all different, in any order.
    fn some_of(&mut self, names: &[String], most: usize) -> Vec<String> {
        let mut left = names.to_vec();
        let count = 1 + self.numbers.below(most.min(left.len()));
        (0..count)
            .map(|_| left.swap_remove(self.numbers.below(left.len())))
            .collect()
    }

    /// Two or three roles on `endpoints`, each but the first asked by one or more before it.
    fn roles(&mut self, endpoints: &[String]) -> Vec<Role> {
        let mut roles: Vec<Role> = Vec::new();
        for runs in ["model", "experts", "records"]
            .iter()
            .take(2 + self.numbers.below(2))
        {
            let before: Vec<_> = roles.iter().map(|role| role.name.clone()).collect();
            let asked_by = if before.is_empty() {
                before
            } else {
                self.some_of(&before, 2)
            };
            let most = if roles.is_empty() { 2 } else { endpoints.len() };
            let message_kib = match self.costs {
                Costs::Zero => 0,
                _ => self.numbers.one(&[8, 16, 1024]),
            };
            let role = Role::new(format!("the {runs}"), *runs).message_kib(message_kib);
            roles.push(role.on(self.some_of(endpoints, most)).asked_by(asked_by));
        }
        roles
    }

    /// The rank at `place`, on a host of its own or an earlier one's.
    fn rank(&mut self, name: &str, place: usize) -> Rank {
        let host = if self.numbers.once_in(4) {
            self.numbers.below(place + 1)
        } else {
            place
        };
        Rank {
            name: name.into(),
            host: format!("host-{host}"),
            uses: vec![self.numbers.one(&["cores", "gpu"]).into()],
            reads: vec!["disk".into()],
            holds: None,
            pack: self.work(),
            settings: Map::new(),
        }
    }

    /// Which of the ranks `on` are on each network: enough networks to join them all, then up to two more.
    fn memberships(&mut self, on: &[usize]) -> Vec<Vec<usize>> {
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
            let members: Vec<_> = (on.iter().copied())
                .filter(|_| self.numbers.once_in(2))
                .collect();
            networks.push(members);
        }
        networks
    }

    /// A network of the ranks `on`: by ports, by links that join them all, or without either.
    fn network(&mut self, place: usize, on: Vec<String>, lanes: &[SharedLane]) -> Network {
        let kind = self
            .numbers
            .one(&[Direct::NAME, FewestHops::NAME, Quickest::NAME]);
        let mut links = Vec::new();
        let mut ports = None;
        match self.numbers.below(4) {
            // With nothing said of what joins its ranks, their rates aren't known.
            0 if self.costs == Costs::Missing => {}
            0 | 1 => {
                let gbits_s = self.rates();
                ports = Some(Ports { gbits_s });
            }
            _ => {
                for to in 1..on.len() {
                    let first = self.numbers.below(to);
                    for from in 0..to {
                        if from == first || self.numbers.once_in(4) {
                            links.push(self.link([&on[from], &on[to]], lanes));
                        }
                    }
                }
            }
        }
        Network {
            name: format!("network-{place}"),
            kind: kind.into(),
            ranks: on,
            links,
            ports,
            delay_us: self.time(&[2.0, 60.0, 500.0]),
            connect: Map::new(),
        }
    }

    fn link(&mut self, [a, b]: [&String; 2], lanes: &[SharedLane]) -> Link {
        Link {
            between: [a.clone(), b.clone()],
            gbits_s: self.rates(),
            delay_us: (self.numbers.once_in(3))
                .then(|| self.time(&[2.0, 5.0]))
                .flatten(),
            through: (lanes.iter())
                .filter(|_| self.numbers.once_in(4))
                .map(|lane| lane.name.clone())
                .collect(),
        }
    }

    fn rates(&mut self) -> Option<Rates> {
        let rates = [1.0, 10.0, 40.0, 80.0];
        let rate = self.cost(&rates)?;
        if self.numbers.once_in(4) {
            return Some(Rates::Each([rate, self.cost(&rates)?]));
        }
        Some(Rates::Same(rate))
    }
}
