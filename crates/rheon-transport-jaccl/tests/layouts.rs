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
use rheon_cluster::{
    Host, NetworkInterface as _, NetworkKind as _, Pair, Path, Profile, Resolved, Topology,
    description::To,
    testing::{self, Direct},
};
use rheon_testing::cause;
use rheon_transport::{Request as _, Requests as _, Serves as _};
use rheon_transport_jaccl::{
    JacclPair, JacclRouted, PairError, Rdma, Routed, Set, in_process_routed,
};

/// How long anything may take. A loss is noticed long before.
const PATIENCE: Duration = Duration::from_secs(30);
/// Bytes of a request and of its reply: two segments of a slot of one frame, so that a first one that is lost is missed when the
/// second comes.
const MESSAGE: usize = 5_000;

/// A cable one way, by its hosts' places in the network, which are their ranks in the set.
type Way = (usize, usize);

/// The kinds of the layouts as [`layout`] gives them.
type Kinds = (Direct, JacclRouted);

/// The layout `name`, its cables being those of routed sets. What goes through a switch stays as it is.
fn layout(name: &str) -> (Topology, Profile) {
    let (mut topology, profile) = testing::layout(name);
    for host in &mut topology.hosts {
        host.networks = vec![JacclRouted::NAME.into(), Direct::NAME.into()];
        for port in host.ports.values_mut() {
            if !matches!(port.to, Some(To::Switch { .. })) {
                let wire = port.offers.remove("wire").unwrap();
                port.offers.insert(Rdma::NAME.into(), wire);
            }
        }
    }
    (topology, profile)
}

/// The cables of the network at `place`.
fn cables(resolved: &Resolved, place: usize) -> Vec<Way> {
    let joints = resolved.networks()[place].joints.iter();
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
        let host = &resolved.topology().hosts[resolved.networks()[place].hosts[rank]];
        format!("{}.{port}: out", host.name)
    };
    let both = resolved.networks()[place].joints.iter().flat_map(|joint| {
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
    let on = &resolved.networks()[place].hosts;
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
    let networks = resolved.networks().iter().enumerate();
    let mut sets = networks
        .filter(|(_, network)| network.kind == JacclRouted::NAME)
        .peekable();
    assert!(sets.peek().is_some(), "{name} has no cables");

    for (place, _) in sets {
        let of_set = resolved.pairs().iter().filter(|pair| pair.network == place);
        let of_set: Vec<_> = of_set.collect();

        // A set joins each of its hosts to each other.
        let count = resolved.networks()[place].hosts.len();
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

/// In a ring of six, a reply between opposite hosts can come back the other way around: each takes its own neighbours in order. A seventh
/// that leads, joined to two of them, gives the ring's hosts such places.
#[test]
fn a_reply_may_take_another_way_back() {
    // Each host with those beside it, in the order that they are counted in.
    let ring = [
        ("lead", ["b", "c"].as_slice()),
        ("b", &["lead", "asks", "d"]),
        ("c", &["lead", "e", "serves"]),
        ("asks", &["b", "e"]),
        ("d", &["b", "serves"]),
        ("e", &["c", "asks"]),
        ("serves", &["c", "d"]),
    ];
    let hosts = ring.map(|(name, beside)| {
        let host = Host::local(name);
        for (at, other) in beside.iter().enumerate() {
            let device = format!("rdma{at}");
            let port = host.port(Rdma::device(device)).named(format!("{at}"));
            port.leads_to(&Host::remote(*other));
        }
        host.description()
            .unwrap()
            .connecting::<JacclRouted>()
            .unwrap()
    });
    let ring = Topology {
        hosts: hosts.into(),
    };
    let first = &ring.hosts[0].ports["0"];
    assert_eq!(first.offers["rdma"].open["device"], "rdma0");

    let resolved = ring.resolve::<JacclRouted>(&Profile::default()).unwrap();
    assert_eq!(*resolved.topology(), ring);
    let opposite = resolved.pairs().iter().find(|pair| pair.hosts == [3, 6]);
    let opposite = opposite.unwrap();
    let [there, back] = &opposite.paths;
    assert_eq!(ways(&resolved, 0, there, [3, 6]), [(3, 1), (1, 4), (4, 6)]);
    assert_eq!(ways(&resolved, 0, back, [6, 3]), [(6, 2), (2, 5), (5, 3)]);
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

/// A port is called as its RDMA device, on Linux by the last part of the node's path without dots, so that hosts are put together by it.
#[test]
fn a_port_is_called_as_its_device() {
    let (mac, linux) = (Host::local("mac"), Host::local("linux"));
    let node = Rdma::linux("/dev/tbuc-0-1.1", [192, 0, 2, 1].into());
    mac.port(Rdma::device("rdma_en5"))
        .leads_to(Host::remote("linux").port("tbuc-0-1_1"));
    linux.port(node).leads_to(&Host::remote("mac"));

    let hosts = [mac, linux].map(|host| {
        let described = host.description().unwrap();
        described.connecting::<JacclPair>().unwrap()
    });
    let device = &hosts[1].ports["tbuc-0-1_1"].offers[Rdma::NAME].open["device"];
    assert_eq!(device, "/dev/tbuc-0-1.1");
    let both = Topology {
        hosts: hosts.into(),
    };
    let resolved = both.resolve::<JacclPair>(&Profile::default()).unwrap();
    assert_eq!(resolved.networks()[0].name, "jaccl-pair:mac.rdma_en5");
}

/// A network that `jaccl-rs` couldn't connect is refused when hosts are put together, by its name.
#[test]
fn what_cant_be_connected_is_refused() {
    let (mut line, profile) = layout("line");
    for host in &mut line.hosts {
        host.networks = vec![JacclPair::NAME.into()];
    }
    // A pair of each cable, unless ports say that all are for one.
    let pairs = line.resolve::<JacclPair>(&profile).unwrap();
    assert_eq!(pairs.networks().len(), 3);

    for port in (line.hosts.iter_mut()).flat_map(|host| host.ports.values_mut()) {
        port.offers.get_mut(Rdma::NAME).unwrap().network = Some("one".into());
    }
    let four = line.resolve::<JacclPair>(&profile).map(drop).unwrap_err();
    assert_eq!(four.to_string(), r#"network "one": a pair of 4 hosts"#);
    assert_eq!(*cause::<PairError>(&four), PairError(4));
}

/// Two hosts are joined by their cable, and a leg over it is held to what either of its link's channels has room for.
#[test]
fn a_pair_is_two_hosts() {
    let (mut topology, profile) = layout("pair-fast");
    for host in &mut topology.hosts {
        host.networks = vec![JacclPair::NAME.into()];
    }
    let resolved = topology.resolve::<JacclPair>(&profile).unwrap();
    let [pair] = resolved.pairs() else {
        panic!("{:?}", resolved.pairs());
    };
    assert_eq!(pair.paths.each_ref().map(|path| path.stages.len()), [1, 1]);
    assert_eq!(pair.limits.largest, Some(256 << 20));
    assert_eq!(pair.limits.under_way, Some(4));
}

/// Two cables between two hosts are two pairs, or a routed set each. Which end is which is said by the names that the ports have of their own.
#[test]
fn two_cables_are_two_networks() {
    let (desk, tower) = (Host::remote("desk"), Host::remote("tower"));
    let hosts = [("desk", &tower), ("tower", &desk)].map(|(name, other)| {
        let host = Host::local(name);
        for port in ["first", "second"] {
            host.port(Rdma::device(port)).leads_to(other.port(port));
        }
        host.description().unwrap()
    });

    let ports = |resolved: Resolved| {
        let networks = resolved.networks().iter();
        let ports = networks.map(|network| network.joints[0].ports.clone().unwrap());
        ports.collect::<Vec<_>>()
    };
    let twice = [["first", "first"], ["second", "second"]];
    let none = Profile::default();
    let pairs = Topology {
        hosts: hosts
            .clone()
            .map(|host| host.connecting::<JacclPair>().unwrap())
            .into(),
    };
    assert_eq!(ports(pairs.resolve::<JacclPair>(&none).unwrap()), twice);
    let sets = Topology {
        hosts: hosts
            .map(|host| host.connecting::<JacclRouted>().unwrap())
            .into(),
    };
    assert_eq!(ports(sets.resolve::<JacclRouted>(&none).unwrap()), twice);
}
