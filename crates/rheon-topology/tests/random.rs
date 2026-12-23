//! What holds of every topology, over hundreds made up from seeds.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use rheon_topology::{
    Gathered, Leg, MissingHost, Priced, Profile, Resolved, Topology, Ways,
    description::To,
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

/// The ports at the ends of a link, each its host's place and its name, the lower first.
type Ends = [(usize, String); 2];

/// The networks that should be found, in order: each its first link, its kind, its name and its links.
type Expected = BTreeSet<(Ends, String, String, BTreeSet<Ends>)>;

/// Every link of `topology`, read plainly: between ports of which one leads to the other, and between two of two hosts that lead to one
/// switch.
fn links(topology: &Topology) -> BTreeSet<Ends> {
    let place = |name: &str| {
        let mut hosts = topology.hosts.iter();
        hosts.position(|host| host.name == name).unwrap()
    };
    let mut links = BTreeSet::new();
    let mut at_switch = BTreeMap::<_, Vec<(usize, String)>>::new();
    for (host, described) in topology.hosts.iter().enumerate() {
        for (name, port) in &described.ports {
            let own = (host, name.clone());
            match &port.to {
                Some(To::Port { host, port }) => {
                    let mut ends = [own, (place(host), port.clone())];
                    ends.sort();
                    links.insert(ends);
                }
                Some(To::Switch { switch }) => {
                    let others = at_switch.entry(switch).or_default();
                    let new = others.iter().map(|other| [other.clone(), own.clone()]);
                    links.extend(new.filter(|[a, b]| a.0 != b.0));
                    others.push(own);
                }
                _ => {}
            }
        }
    }
    links
}

/// The networks over ports that `topology` should come to: of links whose ports name one, all; of the others of a kind, each that hang
/// together, of the first between any two hosts, of the second, and so on.
fn expected(topology: &Topology) -> Expected {
    let mut networks = Vec::new();
    let mut named = BTreeMap::<_, BTreeSet<Ends>>::new();
    let mut others = BTreeMap::<_, BTreeSet<Ends>>::new();
    for link in links(topology) {
        let offers = &topology.hosts[link[0].0].ports[&link[0].1].offers;
        if offers.contains_key("socket") {
            networks.push(("apart".to_owned(), None, [link.clone()].into()));
        }
        let wire = &offers["wire"];
        let kind = wire.kind.clone().unwrap_or_else(|| "direct".into());
        let links = match &wire.network {
            Some(name) => named.entry((name, kind)).or_default(),
            None => others.entry(kind).or_default(),
        };
        links.insert(link);
    }
    let named = named.into_iter();
    networks.extend(named.map(|((name, kind), links)| (kind, Some(name.clone()), links)));

    for (kind, links) in others {
        let hosts = |link: &Ends| [link[0].0, link[1].0];
        let round = |link: &Ends| {
            let before = links.iter().take_while(|other| *other != link);
            before.filter(|other| hosts(other) == hosts(link)).count()
        };
        for link in &links {
            let of_round = links.iter().filter(|other| round(other) == round(link));
            let edges = of_round.clone().flat_map(|other| {
                let [a, b] = hosts(other);
                [(a, b), (b, a)]
            });
            let joined = found(link[0].0, &edges.collect());
            let own = of_round.filter(|other| joined.contains(&other[0].0));
            let network = (kind.clone(), None, own.cloned().collect());
            if !networks.contains(&network) {
                networks.push(network);
            }
        }
    }

    // One without a name is called by the port that it begins at, or by both of its first link's if others of its kind begin there.
    let end = |(host, port): &(usize, String)| format!("{}.{port}", topology.hosts[*host].name);
    let first = |links: &BTreeSet<Ends>| links.first().unwrap().clone();
    let called = networks.iter().map(|(kind, name, links)| {
        let [begins, other] = first(links);
        let alike = networks.iter().filter(|(of, name, others)| {
            of == kind && name.is_none() && first(others)[0] == begins
        });
        let name = match (name, alike.count()) {
            (Some(name), _) => name.clone(),
            (None, 1) => format!("{kind}:{}", end(&begins)),
            (None, _) => format!("{kind}:{}-{}", end(&begins), end(&other)),
        };
        (first(links), kind.clone(), name, links.clone())
    });
    called.collect()
}

/// Which hosts `topology` links without a third between them, both ways.
fn joined(topology: &Topology) -> BTreeSet<(usize, usize)> {
    let inside = topology.hosts.iter().enumerate();
    let inside = inside.filter(|(_, host)| host.networks.iter().any(|kind| kind == "inside"));
    let inside: Vec<_> = inside.map(|(place, _)| place).collect();
    let every = inside
        .iter()
        .flat_map(|&a| inside.iter().map(move |&b| (a, b)));
    let linked = links(topology)
        .into_iter()
        .flat_map(|[(a, _), (b, _)]| [(a, b), (b, a)]);
    every.chain(linked).filter(|(a, b)| a != b).collect()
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
    let (mut silent, mut second) = (0, 0);
    for seed in 0..SEEDS {
        let (topology, _) = made_up(seed, Costs::Given);
        let ports = || topology.hosts.iter().flat_map(|host| host.ports.values());
        let connects = |kind: &str| {
            let mut kinds = topology.hosts.iter().flat_map(|host| &host.networks);
            kinds.any(|own| own == kind)
        };
        inside += usize::from(connects("inside"));
        again += usize::from(ports().any(|port| port.offers.contains_key("socket")));
        switched += usize::from(ports().any(|port| matches!(port.to, Some(To::Switch { .. }))));
        silent += usize::from(ports().any(|port| port.to.is_none()));
        let resolved = topology.resolve::<Kinds>(&Profile::default()).unwrap();
        let found = expected(resolved.topology());
        second += usize::from(found.iter().any(|(_, kind, _, links)| {
            // Of one kind, two networks that share two hosts.
            let on = |links: &BTreeSet<Ends>| -> BTreeSet<_> {
                links.iter().flatten().map(|end| end.0).collect()
            };
            kind != "apart"
                && found.iter().any(|(_, other, _, others)| {
                    other == kind
                        && others != links
                        && on(others).intersection(&on(links)).count() > 1
                })
        }));
        apart += usize::from(topology.hosts.iter().any(|host| host.ports.is_empty()));
    }
    let counts = [apart, inside, again, switched, silent, second];
    assert!(counts.iter().all(|&count| count > 30), "{counts:?}");
}

/// The networks found are those that a plain reading gives, whatever order the hosts after the first come in, and all else is the same too.
#[test]
fn networks_are_those_that_ports_lead_to() {
    for (topology, profile, seed, costs) in all() {
        let case = format!("seed {seed}, {costs:?}");
        let resolved = resolve(&topology, &profile, &case);
        let mut numbers = Numbers::new(seed ^ 0xff);
        let mut turned = topology.clone();
        for at in (2..turned.hosts.len()).rev() {
            turned.hosts.swap(at, 1 + numbers.below(at));
        }
        assert_eq!(resolve(&turned, &profile, &case), resolved, "{case}");

        let over_ports = resolved.networks().iter().filter(|of| of.kind != "inside");
        let found = over_ports.map(|network| {
            let links = network.joints.iter().map(|joint| {
                let ports = joint.ports.clone().unwrap();
                let hosts = joint.hosts.map(|host| network.hosts[host]);
                let [a, b] = ports;
                [(hosts[0], a), (hosts[1], b)]
            });
            let links: BTreeSet<_> = links.collect();
            let first = links.first().unwrap().clone();
            (first, network.kind.clone(), network.name.clone(), links)
        });
        let expected = expected(resolved.topology());
        assert!(found.eq(expected), "{case}");
    }
}

/// The hosts are in the order that ports lead to them.
#[test]
fn hosts_are_counted_as_ports_lead_to_them() {
    for seed in 0..SEEDS {
        let (topology, _) = made_up(seed, Costs::Unknown);
        let resolved = resolve(&topology, &Profile::default(), &format!("seed {seed}"));
        let hosts = &resolved.topology().hosts;
        let links = links(resolved.topology());
        assert_eq!(hosts[0], topology.hosts[0]);

        // Where a host is reached from: the first that links to it, by that one's first port to it. Of two at one port, by name.
        let from = |host: usize| {
            let ends = links.iter().flat_map(|[a, b]| [(a, b), (b, a)]);
            let into = ends.filter(|(_, to)| to.0 == host);
            into.map(|(from, _)| (from.0, from.1.clone())).min()
        };
        let mut reached = found(0, &joined_by_ports(&links)).len();
        for host in 1..reached {
            assert!(from(host).unwrap().0 < host, "seed {seed}");
        }
        for host in 2..reached {
            let key = |host: usize| (from(host).unwrap(), &hosts[host].name);
            assert!(key(host - 1) < key(host), "seed {seed}");
        }
        reached = reached.max(1);
        assert!(hosts[reached..].is_sorted_by_key(|host| &host.name));
    }
}

/// Which hosts `links` join, both ways.
fn joined_by_ports(links: &BTreeSet<Ends>) -> BTreeSet<(usize, usize)> {
    let both = links.iter().map(|[a, b]| (a.0, b.0));
    both.flat_map(|(a, b)| [(a, b), (b, a)]).collect()
}

/// As hosts come one by one in any order, a leader waits for just those that it needs and that aren't there: whom ports of needed hosts
/// that are there lead to, and one that it names itself.
#[test]
fn a_leader_waits_for_whom_it_needs() {
    let (mut let_go, mut waited) = (0, 0);
    for seed in 0..SEEDS {
        let (topology, _) = made_up(seed, Costs::Unknown);
        let mut numbers = Numbers::new(!seed);
        let named = numbers
            .one(&topology.hosts.iter().collect::<Vec<_>>())
            .name
            .as_str();

        let mut left = topology.hosts.clone();
        let mut here = Topology {
            hosts: vec![left.remove(0)],
        };
        loop {
            let Gathered { missing, unneeded } = here.gathered([named]).unwrap();
            let (needs, lacks) = needed(&here, named);
            let missing: BTreeSet<_> = missing
                .into_iter()
                .map(|MissingHost { host, .. }| host)
                .collect();
            assert_eq!(missing, lacks, "seed {seed}");
            let others = here.hosts.iter().map(|host| host.name.clone());
            let others: Vec<_> = others.filter(|name| !needs.contains(name)).collect();
            assert_eq!(
                BTreeSet::from_iter(unneeded.clone()),
                others.into_iter().collect()
            );

            waited += missing.len();
            if left.is_empty() {
                // Whom ports lead to is here, so nobody is waited for in vain.
                assert!(missing.is_empty(), "seed {seed}");
                let_go += unneeded.len();
                break;
            }
            here.hosts.push(left.remove(numbers.below(left.len())));
        }
    }
    assert!(
        let_go > 100 && waited > 100,
        "{let_go} let go, {waited} waited for"
    );
}

/// Which hosts are needed, of those `here`, and which that aren't.
fn needed(here: &Topology, named: &str) -> (BTreeSet<String>, BTreeSet<String>) {
    let mut needs = BTreeSet::from([here.hosts[0].name.clone(), named.to_owned()]);
    for _ in &here.hosts {
        for host in here
            .hosts
            .iter()
            .filter(|host| needs.contains(&host.name))
            .cloned()
            .collect::<Vec<_>>()
        {
            let to = host
                .ports
                .values()
                .filter_map(|port| port.to.as_ref()?.host());
            needs.extend(to.map(str::to_owned));
        }
    }
    let is_here = |name: &String| here.hosts.iter().any(|host| host.name == *name);
    needs.into_iter().partition(is_here)
}

/// From any host, ways reach just whom a plain search of the described networks finds, whatever they cost.
#[test]
fn the_hosts_reached_are_those_that_the_networks_join() {
    let mut unreached = 0;
    for (topology, profile, seed, costs) in all() {
        let case = format!("seed {seed}, {costs:?}");
        let resolved = resolve(&topology, &profile, &case);
        let edges = joined(resolved.topology());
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

/// Where every way costs the same, hosts are reached by their places, each as soon as another that is reached leads to it; and of two the
/// one reached sooner asks.
#[test]
fn hosts_at_equal_prices_are_reached_by_their_places() {
    for seed in 0..SEEDS {
        let case = format!("seed {seed}");
        let (topology, profile) = made_up(seed, Costs::Zero);
        let resolved = resolve(&topology, &profile, &case);
        for (ways, _) in some_ways(&resolved, seed, Costs::Zero) {
            let mut order = vec![ways.from()];
            while let Some(next) = (0..topology.hosts.len()).find(|host| {
                let mut pairs = resolved.pairs().iter();
                !order.contains(host)
                    && pairs.any(|pair| pair.across(*host).is_some_and(|to| order.contains(&to)))
            }) {
                order.push(next);
            }

            let at = |host: usize| order.iter().position(|&of| of == host).unwrap();
            for leg in ways.legs() {
                assert!(at(leg.from) < at(leg.to), "{case}: {leg:?} of {order:?}");
            }
        }
    }
}

/// Holds the pairs of `resolved` to its networks: one for each two hosts that one leads between.
fn pairs_are_as_joined(resolved: &Resolved, case: &str) {
    for (place, network) in resolved.networks().iter().enumerate() {
        let joints = network.joints.iter().map(|joint| joint.hosts);
        let ways = joints.map(|joint| joint.map(|host| network.hosts[host]));
        let edges: BTreeSet<_> = ways.flat_map(|[a, b]| [(a, b), (b, a)]).collect();
        let mut pairs = BTreeMap::new();
        for pair in resolved.pairs().iter().filter(|pair| pair.network == place) {
            let [a, b] = pair.hosts;
            *pairs.entry((a.max(b), a.min(b))).or_insert(0) += 1;
        }

        for a in 0..resolved.topology().hosts.len() {
            let found = found(a, &edges);
            for b in 0..a {
                let leads = if ["direct", "apart", "inside"].contains(&network.kind.as_str()) {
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
