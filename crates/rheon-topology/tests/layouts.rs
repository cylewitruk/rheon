//! Each named layout's legs and first routes, written out.

use std::collections::BTreeMap;

use rheon_topology::{
    Cable, Cluster, Driver, Host, Leg, Local, NetworkKind as _, Networks, Port, Priced, Remote,
    Resolved, Switch, description,
    testing::{self, Direct, FewestHops, Wire},
};

/// A layout: its name; the host that asks; its legs, as the two hosts and the network, by their numbers; and the first routes to each
/// other host, by the numbers of their legs.
type Written = (
    &'static str,
    &'static str,
    &'static [&'static str],
    &'static [(&'static str, &'static [&'static [usize]])],
);

const WRITTEN: &[Written] = &[
    ("pair-slow", "a", &["ab wire"], &[("b", &[&[0]])]),
    ("pair-fast", "a", &["ab wire"], &[("b", &[&[0]])]),
    (
        "star",
        "a",
        &[
            "ab cables",
            "ac cables",
            "ad cables",
            "bc cables",
            "bd cables",
            "cd cables",
        ],
        &[
            ("b", &[&[0]]),
            ("c", &[&[1], &[0, 3]]),
            ("d", &[&[2], &[0, 4], &[1, 5]]),
        ],
    ),
    // "c" is reached before "a", over a faster cable, and "d" last.
    (
        "line",
        "b",
        &[
            "ba cables",
            "ca cables",
            "ad cables",
            "bc cables",
            "bd cables",
            "cd cables",
        ],
        &[
            ("a", &[&[0], &[3, 1]]),
            ("c", &[&[3]]),
            ("d", &[&[4], &[3, 5], &[0, 2]]),
        ],
    ),
    (
        "two-networks",
        "a",
        &["ab cable", "bc switch"],
        &[("b", &[&[0]]), ("c", &[&[0, 1]])],
    ),
    // The cables are faster than the switch, also where they take two legs.
    (
        "twice-joined",
        "a",
        &[
            "ab switch",
            "ac switch",
            "bc switch",
            "ab cables",
            "ac cables",
            "bc cables",
        ],
        &[("b", &[&[3], &[0]]), ("c", &[&[4], &[3, 5], &[1]])],
    ),
    // Two legs beat the slow cable, which is what one leg takes.
    (
        "slow-side",
        "a",
        &["ab cables", "ac cables", "bc cables"],
        &[("b", &[&[0]]), ("c", &[&[0, 2], &[1]])],
    ),
    // One leg to "d" goes by "b"; so does the first route that relays, of two that cost the same.
    (
        "diamond",
        "a",
        &[
            "ab cables",
            "ac cables",
            "ad cables",
            "bc cables",
            "bd cables",
            "cd cables",
        ],
        &[
            ("b", &[&[0]]),
            ("c", &[&[1], &[0, 3]]),
            ("d", &[&[2], &[0, 4], &[1, 5]]),
        ],
    ),
    (
        "one-controller",
        "a",
        &["ab cables", "ac cables", "bc cables"],
        &[("b", &[&[0]]), ("c", &[&[1], &[0, 2]])],
    ),
    (
        "three-in-a-row",
        "a",
        &["ab first", "bc second", "cd third"],
        &[("b", &[&[0]]), ("c", &[&[0, 1]]), ("d", &[&[0, 1, 2]])],
    ),
    (
        "mesh",
        "b",
        &[
            "ba cables",
            "ca cables",
            "ad cables",
            "ae cables",
            "bc cables",
            "bd cables",
            "be cables",
            "cd cables",
            "ce cables",
            "ed cables",
        ],
        &[
            ("a", &[&[0], &[4, 1]]),
            ("c", &[&[4]]),
            ("d", &[&[5], &[4, 7], &[6, 9]]),
            ("e", &[&[6], &[4, 8], &[0, 3]]),
        ],
    ),
];

/// The most routes to a host that are written out.
const FIRST: usize = 3;

/// The layout `name`, resolved.
fn layout(name: &str) -> Resolved {
    let (topology, profile) = testing::layout(name);
    topology.resolve::<testing::Kinds>(&profile).unwrap()
}

/// A leg's hosts and its network.
fn named(resolved: &Resolved, leg: Leg) -> String {
    let [from, to] = [leg.from, leg.to].map(|place| &resolved.topology().hosts[place].name);
    let network = resolved.network(resolved.pairs()[leg.pair].network);
    format!("{from}{to} {network}")
}

#[test]
fn each_layout_has_the_legs_and_first_routes_written_out() {
    let names: Vec<_> = testing::LAYOUTS.iter().map(|(name, ..)| *name).collect();
    let written: Vec<_> = WRITTEN.iter().map(|(name, ..)| *name).collect();
    assert_eq!(names, written);

    for (name, asks, legs, routes) in WRITTEN {
        let resolved = layout(name);
        let ways = resolved.ways(resolved.host(asks).unwrap(), 16);
        assert_eq!(*ways.priced(), Priced::ByTime, "{name}");
        let found: Vec<_> = ways.legs().map(|leg| named(&resolved, leg)).collect();
        assert_eq!(found, *legs, "{name}");

        let hosts = resolved.topology().hosts.iter().enumerate();
        let others = hosts.filter(|(place, _)| *place != ways.from());
        let found: Vec<_> = others
            .map(|(place, host)| {
                let first: Vec<_> = ways.routes(place).take(FIRST).collect();
                (host.name.as_str(), first)
            })
            .collect();
        let routes: Vec<_> = (routes.iter())
            .map(|(host, routes)| (*host, routes.iter().map(|legs| legs.to_vec()).collect()))
            .collect();
        assert_eq!(found, routes, "{name}");
    }
}

/// What drives the layouts' devices, of which each host has one.
struct Only;

impl Driver for Only {
    const NAME: &'static str = "made-up";
}

/// A host of a layout, described as its own program would: a GPU, a disk, and `ports`, of which those written `nhi/port` are on one
/// controller.
fn host(name: &str, ports: &str) -> (Host<Local>, BTreeMap<String, Port<Local>>) {
    let host = Host::local(name).memory_gib(48);
    host.device("gpu").driven_by(Only).host_memory();
    host.disk("internal").at("/");
    let nhi = ports.contains('/').then(|| host.controller("nhi"));
    let ports = ports.split_whitespace().map(|port| {
        let name = port.rsplit('/').next().unwrap();
        let port = host.port(name).offers(Wire);
        let port = match &nhi {
            Some(nhi) => port.on(nhi),
            None => port,
        };
        (name.to_owned(), port)
    });
    let ports = ports.collect();
    (host, ports)
}

/// A layout in code: its first host here, the others by what they call theirs and what they say of themselves.
struct Laid {
    ports: BTreeMap<String, Port<Local>>,
    others: Vec<(String, Host<Remote>)>,
    say: Vec<description::Host>,
}

impl Laid {
    fn out(first: (&str, &str), others: &[(&str, &str)]) -> Self {
        let (_, ports) = host(first.0, first.1);
        let say = others
            .iter()
            .map(|(name, ports)| host(name, ports).0.description().unwrap());
        Self {
            ports,
            say: say.collect(),
            others: (others.iter())
                .map(|(name, _)| ((*name).to_owned(), Host::remote(*name)))
                .collect(),
        }
    }

    /// The cable `name` between two ports, each written `host.port`, or from a port into `switch`.
    fn cable(&mut self, name: &str, [a, b]: [&str; 2]) -> Cable {
        let [(a_host, a_port), (b_host, b_port)] = [a, b].map(|end| end.split_once('.').unwrap());
        let here = self
            .is_here(a_host)
            .then(|| self.ports.remove(a_port).unwrap());
        let b = self.other(b_host).port(b_port);
        let cable = match here {
            Some(a) => Cable::between(a, b),
            None => Cable::between(self.other(a_host).port(a_port), b),
        };
        cable.named(name)
    }

    /// A cable from `port` of `host` into `switch`, called by the host and `to`.
    fn plug(&mut self, switch: &Switch, host: &str, port: &str, to: &str) -> Cable {
        let cable = if self.is_here(host) {
            Cable::into(switch, self.ports.remove(port).unwrap())
        } else {
            Cable::into(switch, self.other(host).port(port))
        };
        cable.named(format!("{host}-{to}"))
    }

    fn is_here(&self, host: &str) -> bool {
        self.others.iter().all(|(name, _)| name != host)
    }

    fn other(&self, host: &str) -> &Host<Remote> {
        &(self.others.iter().find(|(name, _)| name == host).unwrap()).1
    }

    /// Holds it, with `networks`, to the file of the layout `name`. Every host is in some network.
    fn is<N: Networks>(self, name: &str, cluster: &Cluster<N>) {
        let (file, profile) = testing::layout(name);
        assert_eq!(cluster.topology(self.say.clone()).unwrap(), file, "{name}");
        cluster.resolve(self.say, &profile).unwrap();
    }
}

/// The layouts of one network of cables that forwards or, of two hosts, needn't.
#[test]
fn layouts_of_cables_are_said_in_code() {
    type Hosts = &'static [(&'static str, &'static str)];
    type Cables = &'static [(&'static str, [&'static str; 2])];
    const PAIR: (Hosts, Cables) = (
        &[("a", "to-b"), ("b", "to-a")],
        &[("a-b", ["a.to-b", "b.to-a"])],
    );
    let of_cables: [(&str, Hosts, Cables); 6] = [
        (
            "star",
            &[
                ("a", "to-b to-c to-d"),
                ("b", "to-a"),
                ("c", "to-a"),
                ("d", "to-a"),
            ],
            &[
                ("a-b", ["a.to-b", "b.to-a"]),
                ("a-c", ["a.to-c", "c.to-a"]),
                ("a-d", ["a.to-d", "d.to-a"]),
            ],
        ),
        (
            "line",
            &[
                ("a", "to-b"),
                ("b", "to-a to-c"),
                ("c", "to-b to-d"),
                ("d", "to-c"),
            ],
            &[
                ("a-b", ["a.to-b", "b.to-a"]),
                ("b-c", ["b.to-c", "c.to-b"]),
                ("c-d", ["c.to-d", "d.to-c"]),
            ],
        ),
        (
            "slow-side",
            &[("a", "to-b to-c"), ("b", "to-a to-c"), ("c", "to-b to-a")],
            &[
                ("a-b", ["a.to-b", "b.to-a"]),
                ("b-c", ["b.to-c", "c.to-b"]),
                ("a-c", ["a.to-c", "c.to-a"]),
            ],
        ),
        (
            "diamond",
            &[
                ("a", "to-b to-c"),
                ("b", "to-a to-d"),
                ("c", "to-a to-d"),
                ("d", "to-b to-c"),
            ],
            &[
                ("a-b", ["a.to-b", "b.to-a"]),
                ("a-c", ["a.to-c", "c.to-a"]),
                ("b-d", ["b.to-d", "d.to-b"]),
                ("c-d", ["c.to-d", "d.to-c"]),
            ],
        ),
        (
            "one-controller",
            &[("a", "nhi/to-b nhi/to-c"), ("b", "to-a"), ("c", "to-a")],
            &[("a-b", ["a.to-b", "b.to-a"]), ("a-c", ["a.to-c", "c.to-a"])],
        ),
        (
            "mesh",
            &[
                ("a", "to-b"),
                ("b", "to-a to-c to-e"),
                ("c", "to-b to-d to-e"),
                ("d", "to-c"),
                ("e", "to-b to-c"),
            ],
            &[
                ("a-b", ["a.to-b", "b.to-a"]),
                ("b-c", ["b.to-c", "c.to-b"]),
                ("c-d", ["c.to-d", "d.to-c"]),
                ("b-e", ["b.to-e", "e.to-b"]),
                ("e-c", ["e.to-c", "c.to-e"]),
            ],
        ),
    ];
    let cables = |laid: &mut Laid, cables: Cables| -> Vec<Cable> {
        (cables.iter())
            .map(|(name, ends)| laid.cable(name, *ends))
            .collect()
    };

    for (name, hosts, joins) in of_cables {
        let mut laid = Laid::out(hosts[0], &hosts[1..]);
        let network = FewestHops.over(&cables(&mut laid, joins)).named("cables");
        laid.is(name, &Cluster::new().network(&network));
    }
    for name in ["pair-slow", "pair-fast"] {
        let (hosts, joins) = PAIR;
        let mut laid = Laid::out(hosts[0], &hosts[1..]);
        let network = Direct.over(&cables(&mut laid, joins)).named("wire");
        laid.is(name, &Cluster::new().network(&network));
    }
}

/// The layouts of several networks, some over switches.
#[test]
fn layouts_of_several_networks_are_said_in_code() {
    let mut laid = Laid::out(
        ("a", "cable-b"),
        &[("b", "cable-a switch"), ("c", "switch")],
    );
    let lan = Switch::new("switch-switch");
    let cable = laid.cable("a-b", ["a.cable-b", "b.cable-a"]);
    let into = ["b", "c"].map(|host| laid.plug(&lan, host, "switch", "switch"));
    let cluster = Cluster::new()
        .network(&FewestHops.over([&cable]).named("cable"))
        .network(&Direct.over(&into).named("switch"));
    laid.is("two-networks", &cluster);

    let mut laid = Laid::out(
        ("a", "switch cables-b cables-c"),
        &[("b", "switch cables-a"), ("c", "switch cables-a")],
    );
    let lan = Switch::new("switch-switch");
    let into = ["a", "b", "c"].map(|host| laid.plug(&lan, host, "switch", "switch"));
    let cables = [
        laid.cable("a-b", ["a.cables-b", "b.cables-a"]),
        laid.cable("a-c", ["a.cables-c", "c.cables-a"]),
    ];
    let cluster = Cluster::new()
        .network(&Direct.over(&into).named("switch"))
        .network(&FewestHops.over(&cables).named("cables"));
    laid.is("twice-joined", &cluster);

    let mut laid = Laid::out(
        ("a", "first-b"),
        &[
            ("b", "first-a second"),
            ("c", "second third-d"),
            ("d", "third-c"),
        ],
    );
    let lan = Switch::new("second-switch");
    let first = laid.cable("a-b", ["a.first-b", "b.first-a"]);
    let into = ["b", "c"].map(|host| laid.plug(&lan, host, "second", "second"));
    let third = laid.cable("c-d", ["c.third-d", "d.third-c"]);
    let cluster = Cluster::new()
        .network(&FewestHops.over([&first]).named("first"))
        .network(&Direct.over(&into).named("second"))
        .network(&FewestHops.over([&third]).named("third"));
    laid.is("three-in-a-row", &cluster);
}

/// The names of the lanes of the one hop between the hosts of a pair, from its first.
fn lanes(resolved: &Resolved, pair: usize) -> Vec<&str> {
    let stage = &resolved.pairs()[pair].paths[0].stages[0];
    let lanes = stage
        .iter()
        .map(|&lane| resolved.lanes()[lane].name.as_str());
    lanes.collect()
}

/// What messages of two cables into one controller queue for: each its ports, and both the controller.
#[test]
fn cables_into_one_controller_share_it() {
    let resolved = layout("one-controller");
    assert_eq!(lanes(&resolved, 0), ["a.nhi", "a.to-b: out", "b.to-a: in"]);
    assert_eq!(lanes(&resolved, 1), ["a.nhi", "a.to-c: out", "c.to-a: in"]);
}

/// At a switch each host has one lane out and one in, whoever is at the other end, and all share the switch.
#[test]
fn a_switchs_ports_are_shared_by_a_hosts_peers() {
    let resolved = layout("twice-joined");
    assert_eq!(
        lanes(&resolved, 0),
        ["a.switch: out", "b.switch: in", "switch-switch"]
    );
    assert_eq!(
        lanes(&resolved, 1),
        ["a.switch: out", "c.switch: in", "switch-switch"]
    );
}
