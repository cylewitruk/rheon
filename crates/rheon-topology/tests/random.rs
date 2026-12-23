//! What holds of every topology, over hundreds made up from seeds.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use rheon_topology::{
    Leg, Priced, Profile, Resolved, Topology, Ways,
    description::{End, Network},
    testing::{Costs, Kinds, Numbers, made_up},
};

const SEEDS: u64 = 400;

/// Every topology with its profile, its seed and what its costs are.
fn all() -> impl Iterator<Item = (Topology, Profile, u64, Costs)> {
    (0..SEEDS).flat_map(|seed| {
        [Costs::Given, Costs::Zero, Costs::Missing, Costs::Unknown].map(|costs| {
            let (topology, profile) = made_up(seed, costs);
            (topology, profile, seed, costs)
        })
    })
}

/// `topology`, resolved with `profile`.
fn resolve(topology: &Topology, profile: &Profile, case: &str) -> Resolved {
    let resolved = topology.resolve::<Kinds>(profile);
    resolved.unwrap_or_else(|error| panic!("{case}: {error}"))
}

/// The ways from two hosts of `resolved`, with the size of their messages in KiB; of no bytes where every cost is zero.
fn some_ways(resolved: &Resolved, seed: u64, costs: Costs) -> Vec<(Ways<'_>, u32)> {
    let mut numbers = Numbers::new(!seed);
    let hosts = resolved.topology().hosts.len();
    let first = numbers.below(hosts);
    let second = (first + 1 + numbers.below(hosts - 1)) % hosts;
    let ways = [first, second].map(|from| {
        let size = match costs {
            Costs::Zero => 0,
            _ => numbers.one(&[8, 16, 1024]),
        };
        (resolved.ways(from, size), size)
    });
    ways.into()
}

fn host(topology: &Topology, name: &str) -> usize {
    let mut hosts = topology.hosts.iter();
    hosts.position(|host| host.name == name).unwrap()
}

/// Which hosts a network links without a third between them: those it is among, or each two that one of its cables joins or that have
/// cables of its into one switch.
fn joined(topology: &Topology, network: &Network) -> BTreeSet<(usize, usize)> {
    let mut groups = vec![
        network
            .among
            .iter()
            .map(|name| host(topology, name))
            .collect(),
    ];
    let mut into = BTreeMap::<_, Vec<_>>::new();
    for cable in &network.over {
        let (mut hosts, mut switch) = (Vec::new(), None);
        for end in &topology.cables[cable].0 {
            match end {
                End::Port(port) => hosts.push(host(topology, &port.host)),
                End::Switch(name) => switch = Some(name),
            }
        }
        match switch {
            Some(switch) => into.entry(switch).or_default().extend(hosts),
            None => groups.push(hosts),
        }
    }
    groups.extend(into.into_values());

    let pairs = groups.iter().flat_map(|group| {
        let every = group
            .iter()
            .flat_map(|&a| group.iter().map(move |&b| (a, b)));
        every.filter(|(a, b)| a != b)
    });
    pairs.collect()
}

/// The hosts that `edges` lead to from `start`, itself included.
fn found(start: usize, edges: &BTreeSet<(usize, usize)>) -> BTreeSet<usize> {
    let mut found = BTreeSet::from([start]);
    let mut next = VecDeque::from([start]);
    while let Some(at) = next.pop_front() {
        for &(_, to) in edges.iter().filter(|(from, _)| *from == at) {
            if found.insert(to) {
                next.push_back(to);
            }
        }
    }
    found
}

/// Every route to `to`, found by trying every leg, or none if there are more than `most`.
fn every_route(ways: &Ways<'_>, to: usize, most: usize) -> Option<Vec<Vec<usize>>> {
    let mut routes = Vec::new();
    let mut open = vec![(ways.from(), Vec::new())];
    while let Some((at, legs)) = open.pop() {
        if at == to {
            routes.push(legs);
        } else {
            for leg in ways.legs().filter(|leg| leg.from == at) {
                let longer = legs.iter().copied().chain([leg.pair]).collect();
                open.push((leg.to, longer));
            }
        }
        if routes.len() + open.len() > most {
            return None;
        }
    }
    Some(routes)
}

/// What `leg` costs by the description: a request of `kib` there and a reply as large back, and forwarding both unless it is the first.
fn price(resolved: &Resolved, ways: &Ways<'_>, leg: Leg, kib: u32) -> u128 {
    if *ways.priced() != Priced::ByTime {
        return 1;
    }
    let bytes = u64::from(kib) * 1024;
    let paths = resolved.pairs()[leg.pair].from(leg.from).unwrap();
    let paths = paths.map(|path| path.alone(bytes, resolved.lanes()).unwrap());

    let relay = resolved.costs(leg.from).and_then(|costs| costs.relay);
    let relay = relay.map_or(0, |relay| {
        let rate = u128::from(relay.gbytes_s.per_second());
        u128::from(relay.call_us.nanos()) + (u128::from(bytes) * 1_000_000_000).div_ceil(rate)
    });
    let relayed = if leg.from == ways.from() {
        0
    } else {
        2 * relay
    };
    paths.iter().sum::<u128>() + relayed
}

/// The topologies made up are of every sort that the others here are held to.
#[test]
fn some_are_apart_and_some_have_two_networks_over_one_cable() {
    let (mut apart, mut inside, mut again, mut switched) = (0, 0, 0, 0);
    for seed in 0..SEEDS {
        let (topology, _) = made_up(seed, Costs::Given);
        let named = |name: &str| {
            let mut networks = topology.networks.iter();
            networks.any(|network| network.name.as_deref() == Some(name))
        };
        inside += usize::from(named("inside"));
        again += usize::from(named("again"));
        switched += usize::from(!topology.switches.is_empty());
        apart += usize::from(topology.hosts.iter().any(|host| host.ports.is_empty()));
    }
    let counts = [apart, inside, again, switched];
    assert!(counts.iter().all(|&count| count > 30), "{counts:?}");
}

/// From any host, ways reach just whom a plain search of the described networks finds, whatever they cost.
#[test]
fn the_hosts_reached_are_those_that_the_networks_join() {
    let mut unreached = 0;
    for (topology, profile, seed, costs) in all() {
        let case = format!("seed {seed}, {costs:?}");
        let networks = topology.networks.iter();
        let edges = networks
            .flat_map(|network| joined(&topology, network))
            .collect();

        let resolved = resolve(&topology, &profile, &case);
        for (ways, _) in some_ways(&resolved, seed, costs) {
            let reached = (0..topology.hosts.len()).filter(|&host| ways.reach(host));
            let reached: BTreeSet<_> = reached.collect();
            assert_eq!(reached, found(ways.from(), &edges), "{case}");

            let legs = ways.legs().map(|leg| (leg.from, leg.to)).collect();
            assert_eq!(found(ways.from(), &legs), reached, "{case}");
            unreached += usize::from(reached.len() < topology.hosts.len());
        }
    }
    assert!(unreached > 100, "only {unreached} left someone out");
}

/// Each two hosts that a network leads between are one pair, which is a leg from the one that is reached sooner; so following legs
/// ends.
#[test]
fn each_pair_has_one_direction_and_none_leads_back() {
    for (topology, profile, seed, costs) in all() {
        let case = format!("seed {seed}, {costs:?}");
        let resolved = resolve(&topology, &profile, &case);
        pairs_are_as_joined(&resolved, &case);

        for (ways, kib) in some_ways(&resolved, seed, costs) {
            let reached: Vec<_> = (0..topology.hosts.len())
                .map(|host| {
                    let route = ways.routes(host).next()?;
                    let legs = ways.legs().filter(|leg| route.contains(&leg.pair));
                    let prices = legs.map(|leg| price(&resolved, &ways, leg, kib));
                    Some(prices.sum::<u128>())
                })
                .collect();

            // A pair is a leg if its hosts are reached, whichever way.
            let legs: BTreeMap<_, _> = ways.legs().map(|leg| (leg.pair, leg)).collect();
            for (number, pair) in resolved.pairs().iter().enumerate() {
                let leg = legs.get(&number).map(|leg| {
                    let mut ends = [leg.from, leg.to];
                    ends.sort_unstable();
                    ends
                });
                let mut ends = pair.hosts;
                ends.sort_unstable();
                assert_eq!(leg, ways.reach(ends[0]).then_some(ends), "{case}");
            }

            // Sooner, and of two reached at the same time, one before the other in every leg.
            let mut left: BTreeSet<_> = (0..topology.hosts.len()).collect();
            while let Some(&first) = left.iter().find(|&&host| {
                let mut into = legs.values().filter(|leg| leg.to == host);
                into.all(|leg| !left.contains(&leg.from))
            }) {
                left.remove(&first);
            }
            assert_eq!(left, BTreeSet::new(), "{case}: legs in a ring");
            for leg in legs.values() {
                assert!(reached[leg.from] <= reached[leg.to], "{case}: {leg:?}");
            }
        }
    }
}

/// Holds the pairs of `resolved` to the networks as described: one for each two hosts that one leads between.
fn pairs_are_as_joined(resolved: &Resolved, case: &str) {
    let topology = resolved.topology();
    for (place, network) in topology.networks.iter().enumerate() {
        let edges = joined(topology, network);
        let mut pairs = BTreeMap::new();
        for pair in resolved.pairs().iter().filter(|pair| pair.network == place) {
            let [a, b] = pair.hosts;
            *pairs.entry((a.max(b), a.min(b))).or_insert(0) += 1;
        }

        for a in 0..topology.hosts.len() {
            let found = found(a, &edges);
            for b in 0..a {
                let leads = if ["direct", "inside"].contains(&network.kind.as_str()) {
                    edges.contains(&(a, b))
                } else {
                    found.contains(&b)
                };
                let count = pairs.remove(&(a, b)).unwrap_or(0);
                assert_eq!(count, usize::from(leads), "{case}: {a} and {b}");
            }
        }
        assert!(pairs.is_empty(), "{case}: {pairs:?}");
    }
}

/// Routes come one after another as sorting all of them would give them: by price, then by how many legs, then by their numbers.
#[test]
fn routes_come_cheapest_first_and_all_of_them_do() {
    let mut compared = 0;
    for (topology, profile, seed, costs) in all() {
        let case = format!("seed {seed}, {costs:?}");
        let resolved = resolve(&topology, &profile, &case);
        for (ways, kib) in some_ways(&resolved, seed, costs) {
            let prices: BTreeMap<_, _> = (ways.legs())
                .map(|leg| (leg.pair, price(&resolved, &ways, leg, kib)))
                .collect();
            for to in 0..topology.hosts.len() {
                let Some(mut every) = every_route(&ways, to, 300) else {
                    continue;
                };
                every.sort_by_key(|route| {
                    let price: u128 = route.iter().map(|leg| prices[leg]).sum();
                    (price, route.len(), route.clone())
                });
                let routes: Vec<_> = ways.routes(to).collect();
                assert_eq!(routes, every, "{case}: to {to}");
                compared += every.len();
            }
        }
    }
    assert!(compared > 10_000, "only {compared} routes");
}

/// Without a cost that directions need, all go by the number of legs, and the cost is named.
#[test]
fn a_missing_cost_is_named_and_legs_are_counted_instead() {
    let mut by_legs = 0;
    for (topology, profile, seed, costs) in all() {
        let case = format!("seed {seed}, {costs:?}");
        let resolved = resolve(&topology, &profile, &case);
        for (ways, _) in some_ways(&resolved, seed, costs) {
            match ways.priced() {
                // Where nothing is known, only a host that reaches nobody has no use for it.
                Priced::ByTime => {
                    assert!(
                        costs != Costs::Unknown || ways.legs().next().is_none(),
                        "{case}"
                    );
                }
                Priced::ByLegs { missing } => {
                    assert!([Costs::Missing, Costs::Unknown].contains(&costs), "{case}");
                    assert!(missing.contains('"'), "{case}: {missing} names nothing");
                    by_legs += usize::from(costs == Costs::Missing);
                }
            }
        }
    }
    assert!(by_legs > 100, "only {by_legs} lacked a cost");
}
