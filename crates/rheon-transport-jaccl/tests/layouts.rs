//! The paths that a topology says a routed set takes are those that `jaccl-rs` takes: over every named layout, on its in-process
//! fabric, a loss on a cable stops an exchange exactly when the exchange is said to use that cable that way.

#![cfg(unix)]

use std::{
    collections::BTreeSet,
    sync::Arc,
    thread,
    time::{Duration, Instant},
};

use jaccl_rs::fake::{Fabric, FakeLink};
use rheon_topology::{
    Direct, Host, Kind as _, Link, Network, Pair, Path, Rank, Resolved, Role, Topology,
    testing::{self, FewestHops},
};
use rheon_transport::{Request as _, Requests as _, Serves as _};
use rheon_transport_jaccl::{JacclPair, JacclRouted, Routed, Set, in_process_routed};

/// How long anything may take. A loss is noticed long before.
const PATIENCE: Duration = Duration::from_secs(30);
/// Bytes of a request and of its reply: two segments of a slot of one frame, so that a first one that is lost is missed when the
/// second comes.
const MESSAGE: usize = 5_000;

/// A cable one way, by its ranks' places in the network.
type Way = (usize, usize);

/// The layout `name`, its networks of cables being routed sets.
fn layout(name: &str) -> Topology {
    let (_, file) = (testing::LAYOUTS.iter())
        .find(|(of, _)| *of == name)
        .expect("a layout");
    let mut topology = testing::read(file);
    for network in &mut topology.networks {
        let cables = network.kind == Direct::NAME && !network.links.is_empty();
        if cables || network.kind == FewestHops::NAME {
            network.kind = JacclRouted::NAME.into();
        }
    }
    topology
}

/// The cables of the network at `place`.
fn cables(topology: &Topology, place: usize) -> Vec<Way> {
    let network = &topology.networks[place];
    let at = |rank: &String| network.ranks.iter().position(|on| on == rank).unwrap();
    let links = network.links.iter().map(|link| &link.between);
    links.map(|[a, b]| (at(a), at(b))).collect()
}

/// Both ways of each of `cables`.
fn both_ways(cables: &[Way]) -> BTreeSet<Way> {
    cables.iter().flat_map(|&(a, b)| [(a, b), (b, a)]).collect()
}

/// The ways that `path` goes, one after another, which lead from one of `ends` to the other.
fn ways(resolved: &Resolved, place: usize, path: &Path, ends: [usize; 2]) -> Vec<Way> {
    let network = &resolved.topology().networks[place];
    let every = both_ways(&cables(resolved.topology(), place));
    let used = |stage: &Vec<usize>| {
        let is = |&(a, b): &Way| {
            let [a, b] = [a, b].map(|rank| &network.ranks[rank]);
            let own = format!("{}: {a} to {b}", network.name);
            stage.iter().any(|&lane| resolved.lanes()[lane].name == own)
        };
        let mut used = every.iter().copied().filter(is);
        let way = used.next().expect("a cable's lane");
        assert_eq!(used.next(), None, "one stage over two cables");
        way
    };
    let ways: Vec<_> = path.stages.iter().map(used).collect();

    let reached = ways.iter().fold(ends[0], |at, &(from, to)| {
        assert_eq!(from, at, "{ways:?} from {ends:?}");
        to
    });
    assert_eq!(reached, ends[1], "{ways:?} from {ends:?}");
    ways
}

/// One exchange between two ranks of a new set over `cables`, `asks` asking `serves`, with a message lost on each of `losing`. Whether
/// the reply came, or else the set was lost, and how many losses didn't happen.
fn exchange(
    ranks: usize,
    cables: &[Way],
    [asks, serves]: [usize; 2],
    losing: &BTreeSet<Way>,
) -> (bool, usize) {
    let fabric = Arc::new(Fabric::default());
    let sets = in_process_routed(&fabric, ranks, cables, move |config| {
        let peers = match config.rank() {
            rank if rank == asks => vec![serves],
            rank if rank == serves => vec![asks],
            _ => Vec::new(),
        };
        Routed::new(config, 1, peers).frames(1).setup(PATIENCE)
    });
    let sets = sets.unwrap().into_iter().map(Result::unwrap);
    let mut sets: Vec<Option<Set<FakeLink>>> = sets.map(Some).collect();
    let [asking, serving] = [asks, serves].map(|rank| sets[rank].take().unwrap());
    let (link, answers) = (asking.link(serves).unwrap(), serving.link(asks).unwrap());

    // Every other rank forwards until the set fails, as it does at the end.
    let relays = sets.into_iter().flatten();
    let relays: Vec<_> = relays
        .map(|set| thread::spawn(move || set.relay()))
        .collect();

    for (from, to) in losing {
        fabric.drop_send(&format!("{from}/{to}"), 1);
    }
    let until = Some(Instant::now() + PATIENCE);
    let answering = thread::spawn(move || {
        // A request that is lost never comes; the set's end does.
        if let Ok(Some(request)) = answers.next(until) {
            let reply = request.bytes().to_vec();
            drop(answers.reply(request, &reply));
        }
        (answers, serving)
    });

    let mut reply = vec![0; MESSAGE];
    let waited = (link.submit(1, &[7; MESSAGE], MESSAGE, until))
        .and_then(|ticket| link.wait(ticket, &mut reply, until));
    let came = match waited {
        Ok(len) => {
            assert_eq!(reply[..len], [7; MESSAGE]);
            true
        }
        Err(error) => {
            assert!(error.is_lost(), "{error}");
            false
        }
    };
    let left = fabric.pending_drops();
    assert!(until > Some(Instant::now()), "a loss that nothing noticed");

    drop((link, asking));
    drop(answering.join().unwrap());
    for relay in relays {
        assert!(relay.join().unwrap().is_err(), "a relay outlived its set");
    }
    (came, left)
}

/// Holds a routed set to its paths between the ranks of `pair`.
fn losses_stop_what_uses_them(resolved: &Resolved, pair: &Pair) {
    let (topology, place) = (resolved.topology(), pair.network);
    let network = &topology.networks[place];
    let (cables, ranks) = (cables(topology, place), network.ranks.len());
    let [asks, serves] = pair.ranks.map(|rank| {
        let name = &topology.ranks[rank].name;
        network.ranks.iter().position(|on| on == name).unwrap()
    });

    let [there, back] = &pair.paths;
    let there = ways(resolved, place, there, [asks, serves]);
    let back = ways(resolved, place, back, [serves, asks]);
    let used: BTreeSet<_> = there.into_iter().chain(back).collect();

    // Losses on every way it doesn't use, all at once: none happens, whichever end asks.
    let unused: BTreeSet<_> = both_ways(&cables).difference(&used).copied().collect();
    for ends in [[asks, serves], [serves, asks]] {
        let passed = exchange(ranks, &cables, ends, &unused);
        assert_eq!(passed, (true, unused.len()), "{ends:?}");
    }

    // A loss on any way it does use stops it.
    for &way in &used {
        let lost = exchange(ranks, &cables, [asks, serves], &BTreeSet::from([way]));
        assert_eq!(lost, (false, 0), "{asks} asking {serves} without {way:?}");
    }
}

/// Holds every pair of ranks of every routed set of the layout `name` to its paths.
fn as_said(name: &str) {
    let resolved = layout(name).resolve(&(Direct, JacclRouted)).unwrap();
    let networks = resolved.topology().networks.iter().enumerate();
    let mut sets = networks
        .filter(|(_, network)| network.kind == JacclRouted::NAME)
        .peekable();
    assert!(sets.peek().is_some(), "{name} has no cables");

    for (place, network) in sets {
        let of_set = resolved.pairs().iter().filter(|pair| pair.network == place);
        let of_set: Vec<_> = of_set.collect();

        // A set joins each of its ranks to each other.
        let joined: BTreeSet<_> = (of_set.iter())
            .map(|pair| pair.ranks.map(|rank| &resolved.topology().ranks[rank].name))
            .collect();
        let ranks = &network.ranks;
        let every: BTreeSet<_> = (0..ranks.len())
            .flat_map(|b| (0..b).map(move |a| [&ranks[a], &ranks[b]]))
            .collect();
        assert_eq!(joined, every, "{name}");

        for pair in of_set {
            losses_stop_what_uses_them(&resolved, pair);
        }
    }
}

macro_rules! layouts {
    ($($test:ident $name:literal),+ $(,)?) => {
        $(#[test] fn $test() { as_said($name); })+

        /// Every named layout is among them.
        #[test]
        fn every_layout_is_checked() {
            let names = testing::LAYOUTS.iter().map(|(name, _)| *name);
            assert_eq!(names.collect::<Vec<_>>(), [$($name),+]);
        }
    };
}

layouts!(
    pair_slow "pair-slow",
    pair_fast "pair-fast",
    star "star",
    line "line",
    two_networks "two-networks",
    twice_joined "twice-joined",
    slow_side "slow-side",
    diamond "diamond",
    one_controller "one-controller",
    three_in_a_row "three-in-a-row",
    mesh "mesh",
);

/// In a ring of six, a reply between opposite ranks can come back the other way around: each rank takes its own neighbours in order.
#[test]
fn a_reply_may_take_another_way_back() {
    let names: Vec<_> = (0..6).map(|rank| rank.to_string()).collect();
    let mut ring = Network::new("ring", JacclRouted::NAME).ranks(&names);
    let mut topology = Topology::new().host(Host::new("one"));
    for (place, name) in names.iter().enumerate() {
        topology = topology.rank(Rank::new(name).host("one"));
        ring = ring.link(Link::between(name, &names[(place + 1) % 6]));
    }
    let topology = topology
        .network(ring)
        .role(Role::new("main", "model").on(["1"]));

    let resolved = topology.resolve(&JacclRouted).unwrap();
    let opposite = resolved.pairs().iter().find(|pair| pair.ranks == [1, 4]);
    let opposite = opposite.unwrap();
    let [there, back] = &opposite.paths;
    assert_eq!(ways(&resolved, 0, there, [1, 4]), [(1, 0), (0, 5), (5, 4)]);
    assert_eq!(ways(&resolved, 0, back, [4, 1]), [(4, 3), (3, 2), (2, 1)]);
    losses_stop_what_uses_them(&resolved, opposite);
}

/// A network that `jaccl-rs` couldn't connect is refused when the topology is resolved, by its name.
#[test]
fn what_cant_be_connected_is_refused() {
    let refused = |change: fn(&mut Topology)| {
        let mut topology = layout("line");
        change(&mut topology);
        let resolved = topology.resolve(&(JacclRouted, JacclPair));
        resolved.map(drop).unwrap_err().to_string()
    };

    let apart = refused(|line| drop(line.networks[0].links.remove(1)));
    let says = r#"network "cables": no cables lead from "a" to "c""#;
    assert!(apart.contains(says), "{apart}");

    let without = refused(|line| line.networks[0].links.clear());
    assert!(without.contains("it has none"), "{without}");

    let four = refused(|line| line.networks[0].kind = JacclPair::NAME.into());
    assert!(four.contains("a pair of 4 ranks"), "{four}");

    // Also beside a network that is whole, and without a rank.
    for kind in [JacclRouted::NAME, JacclPair::NAME] {
        let mut topology = layout("line");
        let mut empty = topology.networks[0].clone();
        (empty.name, empty.kind) = ("empty".into(), kind.into());
        empty.ranks.clear();
        empty.links.clear();
        topology.networks.push(empty);
        let resolved = topology.resolve(&(JacclRouted, JacclPair));
        let why = resolved.map(drop).unwrap_err().to_string();
        assert!(why.contains(r#"network "empty": its cables"#), "{why}");
    }
}

/// A pair of ranks is joined by its cable, and a leg over it is held to what either of its link's channels has room for.
#[test]
fn a_pair_is_two_ranks() {
    let mut topology = layout("pair-fast");
    topology.networks[0].kind = JacclPair::NAME.into();
    let resolved = topology.resolve(&JacclPair).unwrap();
    let [pair] = resolved.pairs() else {
        panic!("{:?}", resolved.pairs());
    };
    assert_eq!(pair.paths.each_ref().map(|path| path.stages.len()), [1, 1]);
    assert_eq!(pair.limits.largest, Some(256 << 20));
    assert_eq!(pair.limits.under_way, Some(4));
}
