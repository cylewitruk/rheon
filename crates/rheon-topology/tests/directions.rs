//! Which of two ranks asks the other, by prices worked out by hand.

use rheon_settings::Layers;
use rheon_topology::{
    Direct, Host, Kind, Limits, Network, Path, Paths, Priced, Rank, Result, Role, Topology, Ways,
    Wires,
};

/// Three ranks on hosts of their own, joined by two slow links and a fast one. A message of 1 KiB takes 1,024 ns at 8 Gb/s. The
/// first rank asks the others.
const TRIANGLE: &str = r#"
hosts = [
  { name = "a" },
  { name = "b", relay = { call_us = 1, gbytes_s = 1 } },
  { name = "c", relay = { call_us = 1, gbytes_s = 1 } },
]
ranks = [{ name = "a", host = "a" }, { name = "b", host = "b" }, { name = "c", host = "c" }]
roles = [
  { name = "main", runs = "model", on = ["a"] },
  { name = "experts", runs = "experts", on = ["b", "c"], asked_by = ["main"] },
]

[[networks]]
name = "cables"
kind = "direct"
ranks = ["a", "b", "c"]
links = [
  { between = ["a", "b"], gbits_s = [8, 4], delay_us = 1 },
  { between = ["a", "c"], gbits_s = 1, delay_us = 9 },
  { between = ["b", "c"], gbits_s = 8, delay_us = 1 },
]
"#;

/// [`TRIANGLE`] with `changes`, as `path=value`.
fn triangle(changes: &[&str]) -> Topology {
    let layers = (changes.iter()).try_fold(Layers::new().toml(TRIANGLE), |layers, change| {
        layers.change(change)
    });
    layers.and_then(Layers::read::<Topology>).unwrap().settings
}

/// Each leg's ranks, by its number.
fn legs(ways: &Ways<'_>) -> Vec<(usize, usize)> {
    ways.legs().map(|leg| (leg.from, leg.to)).collect()
}

fn routes(ways: &Ways<'_>, to: usize) -> Vec<Vec<usize>> {
    ways.routes(to).collect()
}

/// Each way counts at its own rate, and forwarding twice.
#[test]
fn a_leg_goes_from_the_rank_reached_sooner() {
    // To "b": 1,024 and 2,048 ns, and 1,000 twice: 5,072. To "c" straight: twice 8,192 and 9,000: 34,384. By "b": 5,072, then twice
    // 1,024 and 1,000, and forwarding twice 1,000 and 1,024: 13,168.
    let resolved = triangle(&[]).resolve(&Direct).unwrap();
    let ways = resolved.ways(0, 1);
    assert_eq!(legs(&ways), [(0, 1), (0, 2), (1, 2)]);
    assert_eq!(routes(&ways, 2), [vec![0, 2], vec![1]]);

    let [there, back] = resolved.pairs()[0].from(0).unwrap();
    assert_eq!(there.alone(1 << 10, resolved.lanes()), Ok(2_024));
    assert_eq!(back.alone(1 << 10, resolved.lanes()), Ok(3_048));

    // Forwarding by "b" now costs more than the slow link.
    let resolved = triangle(&["hosts[1].relay.call_us=20"]).resolve(&Direct);
    assert_eq!(
        routes(&resolved.unwrap().ways(0, 1), 2),
        [vec![1], vec![0, 2]]
    );

    // A slow way back alone makes "b" the later one, and turns the leg between them around, with its paths.
    let resolved = triangle(&["networks[0].links[0].gbits_s=[8, 0.05]"]).resolve(&Direct);
    let resolved = resolved.unwrap();
    assert_eq!(legs(&resolved.ways(0, 1)), [(0, 1), (0, 2), (2, 1)]);
    let lane = |path: &Path| resolved.lanes()[path.stages[0][0]].name.clone();
    let turned = resolved.pairs()[2].from(2).unwrap().map(lane);
    assert_eq!(resolved.pairs()[2].from(0), None);
    assert_eq!(turned, ["cables: c to b", "cables: b to c"]);
}

/// Each rank has ways of its own over the same pairs: they lead from it, and only others forward.
#[test]
fn ways_start_at_any_rank() {
    let resolved = triangle(&[]).resolve(&Direct).unwrap();
    // "c" reaches "b" first, whose forwarding to "a" counts as it did from "a".
    let ways = resolved.ways(2, 1);
    assert_eq!(legs(&ways), [(1, 0), (2, 0), (2, 1)]);
    assert_eq!(routes(&ways, 0), [vec![2, 0], vec![1]]);
    assert_eq!(routes(&ways, 2), [vec![0_usize; 0]]);
}

/// A larger message can turn a leg around: rates count for more, and delays for less. So roles may differ.
#[test]
fn directions_go_by_the_usual_message() {
    let far_and_fast = triangle(&[
        "networks[0].links[0].gbits_s=1",
        "networks[0].links[1].gbits_s=80",
        "networks[0].links[1].delay_us=50",
    ]);
    let resolved = far_and_fast.resolve(&Direct).unwrap();
    assert_eq!(legs(&resolved.ways(0, 1))[2], (1, 2));
    assert_eq!(legs(&resolved.ways(0, 1024))[2], (2, 1));
}

/// A missing cost found only after some directions were settled by time leaves none of them so.
#[test]
fn a_cost_found_missing_late_makes_every_direction_go_by_legs() {
    // By time "c" comes first, and asks "b".
    let quick_c = "networks[0].links[1]={\"between\":[\"a\",\"c\"],\"gbits_s\":80,\"delay_us\":0}";
    let by_time = triangle(&[quick_c]).resolve(&Direct).unwrap();
    let by_time = by_time.ways(0, 1);
    assert_eq!(
        (by_time.priced(), legs(&by_time)[2]),
        (&Priced::ByTime, (2, 1))
    );

    // Forwarding by "c" is needed once "c" is reached. By legs both are as near, and "b" is first in the file.
    let mut topology = triangle(&[quick_c]);
    topology.hosts[2].relay = None;
    let by_legs = topology.resolve(&Direct).unwrap();
    let by_legs = by_legs.ways(0, 1);
    let missing = r#"what relaying costs host "c""#.into();
    assert_eq!(*by_legs.priced(), Priced::ByLegs { missing });
    assert_eq!(legs(&by_legs), [(0, 1), (0, 2), (1, 2)]);
    assert_eq!(routes(&by_legs, 2), [vec![1], vec![0, 2]]);
}

/// A transport that leads from a rank to those after it, and back only from the next one.
struct OneWay;

impl Kind for OneWay {
    const NAME: &'static str = "one-way";

    fn paths(&self, wires: &Wires<'_>) -> Result<Paths> {
        let path = |from: usize, to: usize| {
            let leads = from < to || from == to + 1;
            (wires.hop(from, to))
                .filter(|_| leads)
                .map(|hop| Path::over([hop]))
        };
        Ok(Paths {
            limits: Limits::default(),
            between: wires.from_each(|from| (0..wires.ranks()).map(|to| path(from, to)).collect()),
        })
    }
}

/// A reply has to come back: ranks between which messages go only one way aren't a pair.
#[test]
fn a_way_without_one_back_is_no_pair() {
    let resolved = triangle(&["networks[0].kind=one-way"]).resolve(&OneWay);
    assert_eq!(legs(&resolved.unwrap().ways(0, 1)), [(0, 1), (1, 2)]);
}

/// The first routes are found without the others: a chain of 40 switches of three ranks each has far too many to list.
#[test]
fn the_first_of_too_many_routes_are_found() {
    let count = 81;
    let name = |place: usize| format!("rank-{place}");
    let mut chain = Topology::new().host(Host::new("one"));
    for place in 0..count {
        chain = chain.rank(Rank::new(name(place)).host("one"));
    }
    for place in 0..count / 2 {
        let on = (2 * place..2 * place + 3).map(name);
        chain = chain.network(Network::new(format!("switch-{place}"), "direct").ranks(on));
    }
    chain = chain.role(Role::new("main", "model").on([name(0)])).role(
        Role::new("experts", "experts")
            .on([name(count - 1)])
            .asked_by(["main"]),
    );

    let resolved = chain.resolve(&Direct).unwrap();
    let ways = resolved.ways(0, 16);
    let first: Vec<_> = ways
        .routes(count - 1)
        .take(3)
        .map(|route| route.len())
        .collect();
    assert_eq!(first, [count / 2, count / 2 + 1, count / 2 + 1]);
}
