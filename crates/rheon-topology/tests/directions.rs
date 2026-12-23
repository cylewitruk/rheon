//! Which of two hosts asks the other, by prices worked out by hand.

use rheon_settings::Layers;
use rheon_topology::{
    Forms, Limits, Missing, NetworkInterface as _, NetworkKind, Path, Paths, Priced, Profile,
    Resolved, Result, Topology, Ways, Wires,
    description::{Host, Offer, Port, To},
    testing::{self, Direct, Wire},
};

/// Three hosts, each joined to each by a cable.
const TRIANGLE: &str = r#"
hosts = [
  { name = "a", networks = ["direct"], ports = { b = { to = "b", wire = {} }, c = { to = "c", wire = {} } } },
  { name = "b", networks = ["direct"], ports = { a = { to = "a", wire = {} }, c = { to = "c", wire = {} } } },
  { name = "c", networks = ["direct"], ports = { a = { to = "a", wire = {} }, b = { to = "b", wire = {} } } },
]
"#;

/// What the network of [`TRIANGLE`] is called.
const CABLES: &str = "direct:a.b";

/// Two slow links and a fast one. A message of 1 KiB takes 1,024 ns at 8 Gb/s.
const COSTS: &str = r"
[hosts.a.ports]
b = { gbits_s = 8, delay_us = 1 }
c = { gbits_s = 1, delay_us = 9 }

[hosts.b]
relay = { call_us = 1, gbytes_s = 1 }
ports.a = { gbits_s = [4, 8], delay_us = 1 }
ports.c = { gbits_s = 8, delay_us = 1 }

[hosts.c]
relay = { call_us = 1, gbytes_s = 1 }
ports.a = { gbits_s = 1, delay_us = 9 }
ports.b = { gbits_s = 8, delay_us = 1 }
";

/// [`COSTS`] with `changes`, as `path=value`.
fn costs(changes: &[&str]) -> Profile {
    let layers = (changes.iter()).try_fold(Layers::new().toml(COSTS), |layers, change| {
        layers.change(change)
    });
    layers.and_then(Layers::read::<Profile>).unwrap().settings
}

/// [`TRIANGLE`], resolved with `profile`.
fn triangle(profile: &Profile) -> Resolved {
    let topology = testing::read::<Topology>(TRIANGLE);
    topology.resolve::<Direct>(profile).unwrap()
}

/// Each leg's hosts, by its number.
fn legs(ways: &Ways<'_>) -> Vec<(usize, usize)> {
    ways.legs().map(|leg| (leg.from, leg.to)).collect()
}

fn routes(ways: &Ways<'_>, to: usize) -> Vec<Vec<usize>> {
    ways.routes(to).collect()
}

/// Each way counts at its own rate, and forwarding twice.
#[test]
fn a_leg_goes_from_the_host_reached_sooner() {
    // To "b": 1,024 and 2,048 ns, and 1,000 twice: 5,072. To "c" straight: twice 8,192 and 9,000: 34,384. By "b": 5,072, then twice
    // 1,024 and 1,000, and forwarding twice 1,000 and 1,024: 13,168.
    let resolved = triangle(&costs(&[]));
    let ways = resolved.ways(0, 1);
    assert_eq!(legs(&ways), [(0, 1), (0, 2), (1, 2)]);
    assert_eq!(routes(&ways, 2), [vec![0, 2], vec![1]]);

    let [there, back] = resolved.pairs()[0].from(0).unwrap();
    assert_eq!(there.alone(1 << 10, resolved.lanes()), Ok(2_024));
    assert_eq!(back.alone(1 << 10, resolved.lanes()), Ok(3_048));

    // Forwarding by "b" now costs more than the slow link.
    let resolved = triangle(&costs(&["hosts.b.relay.call_us=20"]));
    assert_eq!(routes(&resolved.ways(0, 1), 2), [vec![1], vec![0, 2]]);

    // A slow way back alone makes "b" the later one, and turns the leg between them around, with its paths.
    let resolved = triangle(&costs(&["hosts.b.ports.a.gbits_s=[0.05, 8]"]));
    assert_eq!(legs(&resolved.ways(0, 1)), [(0, 1), (0, 2), (2, 1)]);
    let lane = |path: &Path| {
        let lanes = path.stages[0]
            .iter()
            .map(|&lane| resolved.lanes()[lane].name.as_str());
        lanes.collect::<Vec<_>>()
    };
    let turned = resolved.pairs()[2].from(2).unwrap().map(lane);
    assert_eq!(resolved.pairs()[2].from(0), None);
    assert_eq!(turned, [["b.c: in", "c.b: out"], ["b.c: out", "c.b: in"]]);
}

/// Each host has ways of its own over the same pairs: they lead from it, and only others forward.
#[test]
fn ways_start_at_any_host() {
    let resolved = triangle(&costs(&[]));
    // "c" reaches "b" first, whose forwarding to "a" counts as it did from "a".
    let ways = resolved.ways(2, 1);
    assert_eq!(legs(&ways), [(1, 0), (2, 0), (2, 1)]);
    assert_eq!(routes(&ways, 0), [vec![2, 0], vec![1]]);
    assert_eq!(routes(&ways, 2), [vec![0_usize; 0]]);
}

/// A larger message can turn a leg around: rates count for more, and delays for less.
#[test]
fn directions_go_by_the_usual_message() {
    let far_and_fast = costs(&[
        "hosts.a.ports.b.gbits_s=1",
        "hosts.a.ports.c={\"gbits_s\":80,\"delay_us\":50}",
        "hosts.c.ports.a={\"gbits_s\":80,\"delay_us\":50}",
    ]);
    let resolved = triangle(&far_and_fast);
    assert_eq!(legs(&resolved.ways(0, 1))[2], (1, 2));
    assert_eq!(legs(&resolved.ways(0, 1024))[2], (2, 1));
}

/// A missing cost found only after some directions were settled by time leaves none of them so.
#[test]
fn a_cost_found_missing_late_makes_every_direction_go_by_legs() {
    // By time "c" comes first, and asks "b".
    let quick_c = [
        "hosts.a.ports.c={\"gbits_s\":80,\"delay_us\":0}",
        "hosts.c.ports.a={\"gbits_s\":80,\"delay_us\":0}",
    ];
    let mut profile = costs(&quick_c);
    let by_time = triangle(&profile);
    let by_time = by_time.ways(0, 1);
    assert_eq!(
        (by_time.priced(), legs(&by_time)[2]),
        (&Priced::ByTime, (2, 1))
    );

    // Forwarding by "c" is needed once "c" is reached. By legs both are as near, and "b" is counted first.
    profile.hosts.get_mut("c").unwrap().relay = None;
    let by_legs = triangle(&profile);
    let by_legs = by_legs.ways(0, 1);
    let missing = r#"what relaying costs host "c""#.into();
    assert_eq!(*by_legs.priced(), Priced::ByLegs { missing });
    assert_eq!(legs(&by_legs), [(0, 1), (0, 2), (1, 2)]);
    assert_eq!(routes(&by_legs, 2), [vec![1], vec![0, 2]]);
}

/// Before anything is measured there is a way all the same.
#[test]
fn without_a_profile_legs_are_counted() {
    let resolved = triangle(&Profile::default());
    let ways = resolved.ways(0, 16);
    let missing = format!(r#"a delay from "a" to "b" on network {CABLES:?}"#);
    assert_eq!(*ways.priced(), Priced::ByLegs { missing });
    assert_eq!(routes(&ways, 2), [vec![1], vec![0, 2]]);
}

/// A lane without a rate limits nothing. A link's own rate counts beside its ports', and its own delay in their place.
#[test]
fn a_link_is_as_slow_as_the_slowest_that_is_known() {
    let took = |changes: &[&str]| {
        let resolved = triangle(&costs(changes));
        let [there, back] = resolved.pairs()[0].from(0).unwrap();
        [there, back].map(|path| path.alone(1 << 10, resolved.lanes()))
    };
    let link = |costs: &str| {
        let between = r#""between":["b","a"]"#;
        let costs = format!("networks={{{CABLES:?}:[{{{between},{costs}}}]}}");
        took(&[&costs])
    };

    assert_eq!(
        took(&["hosts.a.ports.b.gbits_s=null"]),
        [Ok(2_024), Ok(3_048)]
    );
    // Written from "b" to "a".
    assert_eq!(link(r#""gbits_s":[8, 2]"#), [Ok(5_096), Ok(3_048)]);
    assert_eq!(link(r#""delay_us":[3, 0]"#), [Ok(1_024), Ok(5_048)]);

    let none = [
        "hosts.a.ports.b.gbits_s=null",
        "hosts.b.ports.a.gbits_s=null",
    ];
    assert_eq!(took(&none), [Err(Missing::Rate); 2]);
}

/// A transport that leads from a host to those after it, and back only from the next one.
struct OneWay;

impl NetworkKind for OneWay {
    const NAME: &'static str = "one-way";

    const FORMS: Forms = Forms::Together;

    type Interface = Wire;

    fn paths(wires: &Wires<'_>) -> Result<Paths> {
        let path = |from: usize, to: usize| {
            let leads = from < to || from == to + 1;
            (wires.hop(from, to))
                .filter(|_| leads)
                .map(|hop| Path::over([hop]))
        };
        Ok(Paths {
            limits: Limits::default(),
            between: wires
                .from_each(|from| (0..wires.hosts().len()).map(|to| path(from, to)).collect()),
        })
    }
}

/// A reply has to come back: hosts between which messages go only one way aren't a pair.
#[test]
fn a_way_without_one_back_is_no_pair() {
    let mut topology = testing::read::<Topology>(TRIANGLE);
    for host in &mut topology.hosts {
        host.networks = vec![OneWay::NAME.into()];
    }
    let resolved = topology.resolve::<OneWay>(&costs(&[]));
    assert_eq!(legs(&resolved.unwrap().ways(0, 1)), [(0, 1), (1, 2)]);
}

/// The first routes are found without the others: a chain of 40 triangles, each of which shares a host with the next, has far too many to
/// list.
#[test]
fn the_first_of_too_many_routes_are_found() {
    let count = 81;
    let name = |place: usize| format!("host-{place:02}");
    let mut hosts: Vec<_> = (0..count)
        .map(|place| Host {
            name: name(place),
            networks: vec![Direct::NAME.into()],
            ..Host::default()
        })
        .collect();
    for first in (0..count - 1).step_by(2) {
        for [a, b] in [[0, 1], [0, 2], [1, 2]].map(|link| link.map(|at| first + at)) {
            for (from, to) in [(a, b), (b, a)] {
                let port = Port {
                    to: Some(To::Host(name(to))),
                    offers: [(Wire::NAME.to_owned(), Offer::default())].into(),
                    ..Port::default()
                };
                hosts[from].ports.insert(format!("to-{to:02}"), port);
            }
        }
    }

    let chain = Topology { hosts };
    let resolved = chain.resolve::<Direct>(&Profile::default()).unwrap();
    let ways = resolved.ways(0, 16);
    let first: Vec<_> = ways
        .routes(resolved.host(&name(count - 1)).unwrap())
        .take(3)
        .map(|route| route.len())
        .collect();
    assert_eq!(first, [count / 2, count / 2 + 1, count / 2 + 1]);
}
