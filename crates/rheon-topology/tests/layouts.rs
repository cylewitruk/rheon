//! Each named layout's legs and first routes, written out.

use rheon_topology::{
    Leg, Resolved, Ways,
    testing::{self, KINDS},
};

/// A layout: its name; its legs, as the two ranks and the network, by their numbers; and the first routes to each rank but the one
/// that routes, by the numbers of their legs.
type Written = (
    &'static str,
    &'static [&'static str],
    &'static [(&'static str, &'static [&'static [usize]])],
);

const WRITTEN: &[Written] = &[
    ("pair-slow", &["ab wire"], &[("b", &[&[0]])]),
    ("pair-fast", &["ab wire"], &[("b", &[&[0]])]),
    (
        "star",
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
        &["ab cable", "bc switch"],
        &[("b", &[&[0]]), ("c", &[&[0, 1]])],
    ),
    // The cables are faster than the switch, also where they take two legs.
    (
        "twice-joined",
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
        &["ab cables", "ac cables", "bc cables"],
        &[("b", &[&[0]]), ("c", &[&[0, 2], &[1]])],
    ),
    // One leg to "d" goes by "b"; so does the first route that relays, of two that cost the same.
    (
        "diamond",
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
        &["ab cables", "ac cables", "bc cables"],
        &[("b", &[&[0]]), ("c", &[&[1], &[0, 2]])],
    ),
    (
        "three-in-a-row",
        &["ab first", "bc second", "cd third"],
        &[("b", &[&[0]]), ("c", &[&[0, 1]]), ("d", &[&[0, 1, 2]])],
    ),
    (
        "mesh",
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

/// The most routes to a rank that are written out.
const FIRST: usize = 3;

/// The layout `name`, resolved.
fn layout(name: &str) -> Resolved {
    let file = testing::LAYOUTS.iter().find(|(of, _)| *of == name);
    testing::read(file.unwrap().1).resolve(&KINDS).unwrap()
}

/// The ways from the rank that the model is on to those of the experts.
fn ways(resolved: &Resolved) -> Ways<'_> {
    let experts = resolved.role("experts").unwrap();
    let size = resolved.topology().roles[experts].message_kib;
    resolved.ways(resolved.askers(experts)[0], size)
}

/// A leg's ranks and its network.
fn named(resolved: &Resolved, leg: Leg) -> String {
    let topology = resolved.topology();
    let [from, to] = [leg.from, leg.to].map(|place| &topology.ranks[place].name);
    let network = resolved.pairs()[leg.pair].network;
    format!("{from}{to} {}", topology.networks[network].name)
}

#[test]
fn each_layout_has_the_legs_and_first_routes_written_out() {
    let names: Vec<_> = testing::LAYOUTS.iter().map(|(name, _)| *name).collect();
    let written: Vec<_> = WRITTEN.iter().map(|(name, ..)| *name).collect();
    assert_eq!(names, written);

    for (name, legs, routes) in WRITTEN {
        let resolved = layout(name);
        let ways = ways(&resolved);
        let found: Vec<_> = ways.legs().map(|leg| named(&resolved, leg)).collect();
        assert_eq!(found, *legs, "{name}");

        let ranks = resolved.topology().ranks.iter().enumerate();
        let others = ranks.filter(|(place, _)| *place != ways.from());
        let found: Vec<_> = others
            .map(|(place, rank)| {
                let first: Vec<_> = ways.routes(place).take(FIRST).collect();
                (rank.name.as_str(), first)
            })
            .collect();
        let routes: Vec<_> = (routes.iter())
            .map(|(rank, routes)| (*rank, routes.iter().map(|legs| legs.to_vec()).collect()))
            .collect();
        assert_eq!(found, routes, "{name}");
    }
}

/// A path's stages are the lanes its messages queue for: two cables into one controller share its lane, both ways.
#[test]
fn links_through_one_lane_share_it() {
    let resolved = layout("one-controller");
    let paths = resolved.pairs()[..2].iter().flat_map(|pair| &pair.paths);
    let stages: Vec<_> = paths.map(|path| path.stages.clone()).collect();

    let names: Vec<_> = (resolved.lanes().iter())
        .map(|lane| lane.name.as_str())
        .collect();
    assert_eq!(
        names,
        [
            "a-controller",
            "cables: a to b",
            "cables: b to a",
            "cables: a to c",
            "cables: c to a"
        ]
    );
    assert_eq!(stages, [[[1, 0]], [[2, 0]], [[3, 0]], [[4, 0]]]);
}

/// At a switch each rank has one lane out and one in, whoever is at the other end.
#[test]
fn ports_are_shared_by_a_ranks_peers() {
    let resolved = layout("twice-joined");
    let first = |pair: usize| {
        let stage = &resolved.pairs()[pair].paths[0].stages[0];
        [stage[0], stage[1]].map(|lane| resolved.lanes()[lane].name.as_str())
    };
    assert_eq!(first(0), ["switch: out of a", "switch: into b"]);
    assert_eq!(first(1), ["switch: out of a", "switch: into c"]);
}
