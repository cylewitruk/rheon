//! Each named layout's legs and first routes, written out.

use rheon_cluster::{
    Driver, Host, Kinds, Leg, Network, Priced, Resolved, Switch, Topology,
    testing::{self, Direct, FewestHops, Wire},
};

/// A layout: its name; the host that asks; its legs, as the two hosts and the network's kind, by their numbers; and the first routes to each
/// other host, by the numbers of their legs.
type Written = (
    &'static str,
    &'static str,
    &'static [&'static str],
    &'static [(&'static str, &'static [&'static [usize]])],
);

const WRITTEN: &[Written] = &[
    ("pair-slow", "a", &["ab direct"], &[("b", &[&[0]])]),
    ("pair-fast", "a", &["ab direct"], &[("b", &[&[0]])]),
    (
        "star",
        "a",
        &[
            "ab fewest-hops",
            "ac fewest-hops",
            "ad fewest-hops",
            "bc fewest-hops",
            "bd fewest-hops",
            "cd fewest-hops",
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
            "ba fewest-hops",
            "ca fewest-hops",
            "ad fewest-hops",
            "bc fewest-hops",
            "bd fewest-hops",
            "cd fewest-hops",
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
        &["ab fewest-hops", "bc direct"],
        &[("b", &[&[0]]), ("c", &[&[0, 1]])],
    ),
    // The cables are faster than the switch, also where they take two legs.
    (
        "twice-joined",
        "a",
        &[
            "ab fewest-hops",
            "ac fewest-hops",
            "bc fewest-hops",
            "ab direct",
            "ac direct",
            "bc direct",
        ],
        &[("b", &[&[0], &[3]]), ("c", &[&[1], &[0, 2], &[4]])],
    ),
    // Two legs beat the slow cable, which is what one leg takes.
    (
        "slow-side",
        "a",
        &["ab fewest-hops", "ac fewest-hops", "bc fewest-hops"],
        &[("b", &[&[0]]), ("c", &[&[0, 2], &[1]])],
    ),
    // One leg to "d" goes by "b"; so does the first route that relays, of two that cost the same.
    (
        "diamond",
        "a",
        &[
            "ab fewest-hops",
            "ac fewest-hops",
            "ad fewest-hops",
            "bc fewest-hops",
            "bd fewest-hops",
            "cd fewest-hops",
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
        &["ab fewest-hops", "ac fewest-hops", "bc fewest-hops"],
        &[("b", &[&[0]]), ("c", &[&[1], &[0, 2]])],
    ),
    (
        "three-in-a-row",
        "a",
        &["ab fewest-hops", "bc direct", "cd fewest-hops"],
        &[("b", &[&[0]]), ("c", &[&[0, 1]]), ("d", &[&[0, 1, 2]])],
    ),
    // Its hosts are counted as ports lead to them, so "e" comes before "d".
    (
        "mesh",
        "b",
        &[
            "ba fewest-hops",
            "ca fewest-hops",
            "ae fewest-hops",
            "ad fewest-hops",
            "bc fewest-hops",
            "be fewest-hops",
            "bd fewest-hops",
            "ce fewest-hops",
            "cd fewest-hops",
            "ed fewest-hops",
        ],
        &[
            ("a", &[&[0], &[4, 1]]),
            ("c", &[&[4]]),
            ("e", &[&[5], &[4, 7], &[0, 2]]),
            ("d", &[&[6], &[4, 8], &[5, 9]]),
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

/// A leg's hosts and its network's kind.
fn named(resolved: &Resolved, leg: Leg) -> String {
    let [from, to] = [leg.from, leg.to].map(|place| &resolved.topology().hosts[place].name);
    let network = &resolved.networks()[resolved.pairs()[leg.pair].network];
    format!("{from}{to} {}", network.kind)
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

/// A layout in code: the host `name` says its `ports`, each `port>host` or `port>>switch`, those after `nhi:` on one controller, and which
/// kinds `K` it can connect. Ports into a switch are for a network of the kind that doesn't forward, if `straight`.
fn host<K: Kinds>(name: &str, ports: &str, straight: bool) -> rheon_cluster::description::Host {
    let host = Host::local(name).memory_gib(48);
    host.device("gpu").driven_by(Only).host_memory();
    host.disk("internal").at("/");

    let (on_nhi, ports) = match ports.strip_prefix("nhi:") {
        Some(ports) => (Some(host.controller("nhi")), ports),
        None => (None, ports),
    };
    for port in ports.split_whitespace() {
        let (port, to) = port.split_once('>').unwrap();
        let port = host.port(port);
        let port = match &on_nhi {
            Some(nhi) => port.on(nhi),
            None => port,
        };
        if let Some(switch) = to.strip_prefix('>') {
            let network = Network::new();
            let network = if straight {
                network.of::<Direct>()
            } else {
                network
            };
            port.offers_for(&network, Wire)
                .leads_to(&Switch::new(switch));
        } else {
            port.offers(Wire).leads_to(&Host::remote(to));
        }
    }
    host.description().unwrap().connecting::<K>().unwrap()
}

/// Every layout, in code.
#[test]
fn layouts_are_said_in_code() {
    type Both = (FewestHops, Direct);
    let cables = |hosts: &[(&str, &str)]| -> Vec<_> {
        let hosts = hosts.iter();
        hosts
            .map(|(name, ports)| host::<FewestHops>(name, ports, false))
            .collect()
    };
    let pair = || {
        let hosts = [("a", "to-b>b"), ("b", "to-a>a")];
        hosts
            .map(|(name, ports)| host::<Direct>(name, ports, false))
            .to_vec()
    };
    let said = [
        ("pair-slow", pair()),
        ("pair-fast", pair()),
        (
            "star",
            cables(&[
                ("a", "to-b>b to-c>c to-d>d"),
                ("b", "to-a>a"),
                ("c", "to-a>a"),
                ("d", "to-a>a"),
            ]),
        ),
        (
            "line",
            cables(&[
                ("a", "to-b>b"),
                ("b", "to-a>a to-c>c"),
                ("c", "to-b>b to-d>d"),
                ("d", "to-c>c"),
            ]),
        ),
        (
            "two-networks",
            vec![
                host::<Both>("a", "cable-b>b", false),
                host::<Both>("b", "cable-a>a switch>>switch-switch", false),
                host::<Direct>("c", "switch>>switch-switch", false),
            ],
        ),
        (
            "twice-joined",
            vec![
                host::<Both>("a", "switch>>switch-switch cables-b>b cables-c>c", true),
                host::<Both>("b", "switch>>switch-switch cables-a>a", true),
                host::<Both>("c", "switch>>switch-switch cables-a>a", true),
            ],
        ),
        (
            "slow-side",
            cables(&[
                ("a", "to-b>b to-c>c"),
                ("b", "to-a>a to-c>c"),
                ("c", "to-b>b to-a>a"),
            ]),
        ),
        (
            "diamond",
            cables(&[
                ("a", "to-b>b to-c>c"),
                ("b", "to-a>a to-d>d"),
                ("c", "to-a>a to-d>d"),
                ("d", "to-b>b to-c>c"),
            ]),
        ),
        (
            "one-controller",
            cables(&[("a", "nhi:to-b>b to-c>c"), ("b", "to-a>a"), ("c", "to-a>a")]),
        ),
        (
            "three-in-a-row",
            vec![
                host::<Both>("a", "first-b>b", true),
                host::<Both>("b", "first-a>a second>>second-switch", true),
                host::<Both>("c", "second>>second-switch third-d>d", true),
                host::<FewestHops>("d", "third-c>c", true),
            ],
        ),
        (
            "mesh",
            cables(&[
                ("a", "to-b>b"),
                ("b", "to-a>a to-c>c to-e>e"),
                ("c", "to-b>b to-d>d to-e>e"),
                ("d", "to-c>c"),
                ("e", "to-b>b to-c>c"),
            ]),
        ),
    ];

    let names: Vec<_> = said.iter().map(|(name, _)| *name).collect();
    let layouts: Vec<_> = testing::LAYOUTS.iter().map(|(name, ..)| *name).collect();
    assert_eq!(names, layouts);
    for (name, hosts) in said {
        assert_eq!(Topology { hosts }, testing::layout(name).0, "{name}");
    }
}

/// What the networks of the layouts with several are called, in order.
#[test]
fn networks_are_called_by_where_they_begin() {
    let called = |name: &str| {
        let resolved = layout(name);
        let names = resolved
            .networks()
            .iter()
            .map(|network| network.name.clone());
        names.collect::<Vec<_>>()
    };
    assert_eq!(called("mesh"), ["fewest-hops:a.to-b"]);
    assert_eq!(
        called("two-networks"),
        ["fewest-hops:a.cable-b", "direct:b.switch"]
    );
    assert_eq!(
        called("twice-joined"),
        ["fewest-hops:a.cables-b", "direct:a.switch"]
    );
    assert_eq!(
        called("three-in-a-row"),
        [
            "fewest-hops:a.first-b",
            "direct:b.second",
            "fewest-hops:c.third-d"
        ]
    );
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
        lanes(&resolved, 3),
        ["a.switch: out", "b.switch: in", "switch-switch"]
    );
    assert_eq!(
        lanes(&resolved, 4),
        ["a.switch: out", "c.switch: in", "switch-switch"]
    );
}
