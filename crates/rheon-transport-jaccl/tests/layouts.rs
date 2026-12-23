//! The paths that a topology says a routed set takes are those that `jaccl-rs` takes: over every named layout's cables, on its
//! in-process fabric, a loss on a cable stops an exchange exactly when the exchange is said to use that cable that way.

#![cfg(unix)]

use std::{
    collections::BTreeSet,
    sync::Arc,
    thread,
    time::{Duration, Instant},
};

use jaccl_rs::fake::{Fabric, FakeLink};
use rheon_topology::{
    Cable, Cluster, Host, NetworkInterface as _, NetworkKind as _, Pair, Path, Profile, Resolved,
    Topology,
    description::End,
    testing::{self, Direct, FewestHops},
};
use rheon_transport::{Request as _, Requests as _, Serves as _};
use rheon_transport_jaccl::{JacclPair, JacclRouted, Rdma, Routed, Set, in_process_routed};

/// How long anything may take. A loss is noticed long before.
const PATIENCE: Duration = Duration::from_secs(30);
/// Bytes of a request and of its reply: two segments of a slot of one frame, so that a first one that is lost is missed when the
/// second comes.
const MESSAGE: usize = 5_000;

/// A cable one way, by its hosts' places in the network, which are their ranks in the set.
type Way = (usize, usize);

/// The kinds of the layouts as [`layout`] gives them.
type Kinds = (Direct, JacclRouted);

/// The layout `name`, its networks of cables being routed sets, and its ports offering what those use.
fn layout(name: &str) -> (Topology, Profile) {
    let (mut topology, profile) = testing::layout(name);
    for port in (topology.hosts.iter_mut()).flat_map(|host| host.ports.values_mut()) {
        port.offers
            .insert(Rdma::NAME.into(), serde_json::Map::new());
    }
    for network in &mut topology.networks {
        let into_a_switch = |cable: &String| {
            let ends = &topology.cables[cable].0;
            ends.iter().any(|end| matches!(end, End::Switch(_)))
        };
        if !network.over.iter().any(into_a_switch) || network.kind == FewestHops::NAME {
            network.kind = JacclRouted::NAME.into();
        }
    }
    (topology, profile)
}

/// The cables of the network at `place`.
fn cables(resolved: &Resolved, place: usize) -> Vec<Way> {
    let joints = resolved.joints(place).iter();
    joints
        .map(|joint| (joint.hosts[0], joint.hosts[1]))
        .collect()
}

/// Both ways of each of `cables`.
fn both_ways(cables: &[Way]) -> BTreeSet<Way> {
    cables.iter().flat_map(|&(a, b)| [(a, b), (b, a)]).collect()
}

/// The ways that `path` goes in the network at `place`, one after another, which lead from one of `ends` to the other. A cable one way
/// is known by the port it leaves by.
fn ways(resolved: &Resolved, place: usize, path: &Path, ends: [usize; 2]) -> Vec<Way> {
    let leaves_by = |rank: usize, port: &str| {
        let host = &resolved.topology().hosts[resolved.on(place)[rank]];
        format!("{}.{port}: out", host.name)
    };
    let both = resolved.joints(place).iter().flat_map(|joint| {
        let ([a, b], [at_a, at_b]) = (joint.hosts, joint.ports.as_ref().expect("a cable"));
        [((a, b), leaves_by(a, at_a)), ((b, a), leaves_by(b, at_b))]
    });
    let both: Vec<(Way, String)> = both.collect();

    let used = |stage: &Vec<usize>| {
        let is = |lane: &String| stage.iter().any(|&at| resolved.lanes()[at].name == *lane);
        let mut used = both
            .iter()
            .filter(|(_, lane)| is(lane))
            .map(|(way, _)| *way);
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

/// Holds a routed set to its paths between the hosts of `pair`.
fn losses_stop_what_uses_them(resolved: &Resolved, pair: &Pair) {
    let place = pair.network;
    let on = resolved.on(place);
    let (cables, ranks) = (cables(resolved, place), on.len());
    let [asks, serves] = (pair.hosts).map(|host| on.iter().position(|&at| at == host).unwrap());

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

/// Holds every pair of hosts of every routed set of the layout `name` to its paths.
fn as_said(name: &str) {
    let (topology, profile) = layout(name);
    let resolved = topology.resolve::<Kinds>(&profile).unwrap();
    let networks = resolved.topology().networks.iter().enumerate();
    let mut sets = networks
        .filter(|(_, network)| network.kind == JacclRouted::NAME)
        .peekable();
    assert!(sets.peek().is_some(), "{name} has no cables");

    for (place, _) in sets {
        let of_set = resolved.pairs().iter().filter(|pair| pair.network == place);
        let of_set: Vec<_> = of_set.collect();

        // A set joins each of its hosts to each other.
        let count = resolved.on(place).len();
        assert_eq!(of_set.len(), count * (count - 1) / 2, "{name}");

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
            let names = testing::LAYOUTS.iter().map(|(name, ..)| *name);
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

/// In a ring of six, a reply between opposite hosts can come back the other way around: each takes its own neighbours in order.
#[test]
fn a_reply_may_take_another_way_back() {
    let names = ["a", "b", "c", "d", "e", "f"];
    let hosts = names.map(Host::remote);
    let cables: Vec<_> = (0..6)
        .map(|at| Cable::between(hosts[at].port("right"), hosts[(at + 1) % 6].port("left")))
        .collect();
    let ring = Cluster::new().network(&JacclRouted::new().over(&cables));

    let say = names.map(|name| {
        let host = Host::local(name);
        for port in ["left", "right"] {
            host.port(port).offers(Rdma::device(port));
        }
        host.description().unwrap()
    });
    assert_eq!(say[0].ports["right"].offers["rdma"]["device"], "right");

    let resolved = ring.resolve(say, &Profile::default()).unwrap();
    let opposite = resolved.pairs().iter().find(|pair| pair.hosts == [1, 4]);
    let opposite = opposite.unwrap();
    let [there, back] = &opposite.paths;
    assert_eq!(ways(&resolved, 0, there, [1, 4]), [(1, 0), (0, 5), (5, 4)]);
    assert_eq!(ways(&resolved, 0, back, [4, 1]), [(4, 3), (3, 2), (2, 1)]);
    losses_stop_what_uses_them(&resolved, opposite);
}

/// On Linux a port's device is a service node, with an address that stands for this end.
#[test]
fn a_linux_port_has_an_address_for_its_gid() {
    let open = Rdma::linux("/dev/tbuc-0-1.1", [192, 0, 2, 1].into()).open();
    assert_eq!(
        serde_json::Value::from(open),
        serde_json::json!({ "device": "/dev/tbuc-0-1.1", "gid": "192.0.2.1" })
    );
}

/// A network that `jaccl-rs` couldn't connect is refused when the topology is resolved, by its name.
#[test]
fn what_cant_be_connected_is_refused() {
    let refused = |change: &dyn Fn(&mut Topology)| {
        let (mut topology, profile) = layout("line");
        change(&mut topology);
        let resolved = topology.resolve::<(JacclRouted, JacclPair)>(&profile);
        resolved.map(drop).unwrap_err().to_string()
    };

    let apart = refused(&|line| drop(line.networks[0].over.remove(1)));
    let says = r#"network "cables": nothing on it leads from "a" to "c""#;
    assert!(apart.contains(says), "{apart}");

    let four = refused(&|line| line.networks[0].kind = JacclPair::NAME.into());
    assert!(four.contains("a pair of 4 hosts"), "{four}");

    let alone = refused(&|line| line.networks[0].over.clear());
    assert!(alone.contains("it joins no two hosts"), "{alone}");
}

/// Two hosts are joined by their cable, and a leg over it is held to what either of its link's channels has room for.
#[test]
fn a_pair_is_two_hosts() {
    let (mut topology, profile) = layout("pair-fast");
    topology.networks[0].kind = JacclPair::NAME.into();
    let resolved = topology.resolve::<JacclPair>(&profile).unwrap();
    let [pair] = resolved.pairs() else {
        panic!("{:?}", resolved.pairs());
    };
    assert_eq!(pair.paths.each_ref().map(|path| path.stages.len()), [1, 1]);
    assert_eq!(pair.limits.largest, Some(256 << 20));
    assert_eq!(pair.limits.under_way, Some(4));
}

/// Two pairs between two hosts, a cable each.
#[test]
fn two_cables_are_two_pairs() {
    let (desk, tower) = (Host::local("desk"), Host::remote("tower"));
    let cables = ["first", "second"].map(|port| {
        let here = desk.port(port).offers(Rdma::device(port));
        Cable::between(here, tower.port(port))
    });
    let [first, second] = cables
        .each_ref()
        .map(|cable| JacclPair::new().over([cable]));
    let cluster = Cluster::new().network(&first).network(&second);

    let own = Host::local("tower");
    for port in ["first", "second"] {
        own.port(port).offers(Rdma::device(port));
    }
    let say = own.description().unwrap();
    let resolved = cluster.resolve([say], &Profile::default()).unwrap();
    let ports = [0, 1].map(|network| resolved.joints(network)[0].ports.clone().unwrap());
    assert_eq!(ports, [["first", "first"], ["second", "second"]]);
}
