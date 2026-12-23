//! What holds of every topology, over hundreds made up from seeds.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use rheon_topology::{
    Endpoint, Leg, Priced, Resolved, Topology, Ways,
    testing::{Costs, KINDS, made_up},
};

const SEEDS: u64 = 400;

/// Every topology, with its seed and what its costs are.
fn all() -> impl Iterator<Item = (Topology, String)> {
    (0..SEEDS).flat_map(|seed| {
        [Costs::Given, Costs::Zero, Costs::Missing]
            .map(|costs| (made_up(seed, costs), format!("seed {seed}, {costs:?}")))
    })
}

/// Every way of a role of `resolved`, from each rank that asks for it, with the size of its messages in KiB.
fn every_way(resolved: &Resolved) -> Vec<(Ways<'_>, u32)> {
    let roles = resolved.topology().roles.iter().enumerate();
    let ways = roles.flat_map(|(role, described)| {
        let size = described.message_kib;
        (resolved.askers(role).iter()).map(move |&asks| (resolved.ways(asks, size), size))
    });
    ways.collect()
}

fn rank(topology: &Topology, name: &str) -> usize {
    let mut ranks = topology.ranks.iter();
    ranks.position(|rank| rank.name == name).unwrap()
}

/// The ranks of the rank or group `name`, by the description.
fn ranks_of(topology: &Topology, name: &str) -> Vec<usize> {
    match topology.groups.iter().find(|group| group.name == name) {
        Some(group) => group
            .ranks
            .iter()
            .map(|name| rank(topology, name))
            .collect(),
        None => vec![rank(topology, name)],
    }
}

/// Which ranks a network joins without a third between them.
fn joined(topology: &Topology, network: usize) -> BTreeSet<(usize, usize)> {
    let network = &topology.networks[network];
    let pairs: Vec<_> = if network.links.is_empty() {
        let on = &network.ranks;
        (on.iter().flat_map(|a| on.iter().map(move |b| [a, b]))).collect()
    } else {
        let links = network.links.iter().map(|link| &link.between);
        links.flat_map(|[a, b]| [[a, b], [b, a]]).collect()
    };
    (pairs.into_iter())
        .map(|pair| pair.map(|name| rank(topology, name)))
        .filter(|[a, b]| a != b)
        .map(|[a, b]| (a, b))
        .collect()
}

/// The ranks that `edges` lead to from `start`, itself included.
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

    let host = &resolved.topology().hosts[resolved.host(leg.from)];
    let relay = host.relay.map_or(0, |relay| {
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

/// A topology resolves exactly when a plain search of the described networks finds everyone that a role or a group needs, whatever
/// they cost; and then its ways reach just whom that search finds.
#[test]
fn the_ranks_reached_are_those_that_the_networks_join() {
    let (mut refused, mut several) = (0, 0);
    for (topology, case) in all() {
        let edges = (0..topology.networks.len()).flat_map(|network| joined(&topology, network));
        let edges = edges.collect();
        let apart = |from: usize, to: usize| !found(from, &edges).contains(&to);

        let first = |name: &String| ranks_of(&topology, name)[0];
        let group_apart = topology.groups.iter().any(|group| {
            let ranks = ranks_of(&topology, &group.name);
            ranks.iter().any(|&rank| apart(ranks[0], rank))
        });
        let role_apart = topology.roles.iter().any(|role| {
            let asking = topology
                .roles
                .iter()
                .filter(|asks| role.asked_by.contains(&asks.name));
            let mut asking = asking.flat_map(|asks| &asks.on);
            asking.any(|asks| role.on.iter().any(|on| apart(first(asks), first(on))))
        });

        match topology.resolve(&KINDS) {
            Ok(resolved) => {
                assert!(!group_apart && !role_apart, "{case}");
                let ways = every_way(&resolved);
                several += usize::from(ways.len() > 1);
                for (ways, _) in ways {
                    let reached = (0..topology.ranks.len()).filter(|&rank| ways.reach(rank));
                    let reached: BTreeSet<_> = reached.collect();
                    assert_eq!(reached, found(ways.from(), &edges), "{case}");

                    let legs = ways.legs().map(|leg| (leg.from, leg.to)).collect();
                    assert_eq!(found(ways.from(), &legs), reached, "{case}");
                }
            }
            Err(error) => {
                assert!(group_apart || role_apart, "{case}: {error}");
                refused += 1;
            }
        }
    }
    assert!(
        refused > 50 && several > 500,
        "{refused} refused, {several} with several ways"
    );
}

/// Each role's endpoints are those it names, in its order, and those who ask for it are the first ranks of whom its askers are on.
#[test]
fn endpoints_and_askers_are_as_described() {
    for (topology, case) in all() {
        let Ok(resolved) = topology.resolve(&KINDS) else {
            continue;
        };
        for (place, role) in topology.roles.iter().enumerate() {
            let endpoints = resolved.endpoints(place);
            let names: Vec<_> = endpoints.iter().map(|&on| resolved.name(on)).collect();
            assert_eq!(names, role.on, "{case}");
            for endpoint in endpoints {
                let ranks = ranks_of(&topology, resolved.name(*endpoint));
                assert_eq!(resolved.members(endpoint), ranks, "{case}");
                assert_eq!(resolved.receives(*endpoint), ranks[0], "{case}");
                assert_eq!(
                    matches!(endpoint, Endpoint::Rank(_)),
                    names_a_rank(&topology, resolved.name(*endpoint))
                );
            }

            // Each once, where it first comes in the order of `asked_by` and then of `on`.
            let mut asking = Vec::new();
            for name in &role.asked_by {
                let asks = topology
                    .roles
                    .iter()
                    .find(|asks| asks.name == *name)
                    .unwrap();
                asking.extend(asks.on.iter().map(|on| ranks_of(&topology, on)[0]));
            }
            let mut seen = BTreeSet::new();
            asking.retain(|&rank| seen.insert(rank));
            assert_eq!(resolved.askers(place), asking, "{case}");
        }

        for place in 0..topology.ranks.len() {
            let mut on = topology.roles.iter().flat_map(|role| &role.on);
            let has_a_role = on.any(|name| ranks_of(&topology, name).contains(&place));
            assert_eq!(resolved.only_relays(place), !has_a_role, "{case}");
        }
    }
}

fn names_a_rank(topology: &Topology, name: &str) -> bool {
    topology.ranks.iter().any(|rank| rank.name == name)
}

/// Each two ranks that a network leads between are one pair, which is a leg from the one that is reached sooner; so following legs
/// ends.
#[test]
fn each_pair_has_one_direction_and_none_leads_back() {
    for (topology, case) in all() {
        let Ok(resolved) = topology.resolve(&KINDS) else {
            continue;
        };
        pairs_are_as_joined(&resolved, &case);

        for (ways, kib) in every_way(&resolved) {
            let reached: Vec<_> = (0..topology.ranks.len())
                .map(|rank| {
                    let route = ways.routes(rank).next()?;
                    let legs = ways.legs().filter(|leg| route.contains(&leg.pair));
                    Some(
                        legs.map(|leg| price(&resolved, &ways, leg, kib))
                            .sum::<u128>(),
                    )
                })
                .collect();

            // A pair is a leg if its ranks are reached, whichever way.
            let legs: BTreeMap<_, _> = ways.legs().map(|leg| (leg.pair, leg)).collect();
            for (number, pair) in resolved.pairs().iter().enumerate() {
                let leg = legs.get(&number).map(|leg| {
                    let mut ends = [leg.from, leg.to];
                    ends.sort_unstable();
                    ends
                });
                let mut ends = pair.ranks;
                ends.sort_unstable();
                assert_eq!(leg, ways.reach(ends[0]).then_some(ends), "{case}");
            }

            // Sooner, and of two reached at the same time, one before the other in every leg.
            let mut left: BTreeSet<_> = (0..topology.ranks.len()).collect();
            while let Some(&first) = left.iter().find(|&&rank| {
                let mut into = legs.values().filter(|leg| leg.to == rank);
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

/// Holds the pairs of `resolved` to the networks as described: one for each two ranks that one leads between.
fn pairs_are_as_joined(resolved: &Resolved, case: &str) {
    let topology = resolved.topology();
    for (place, network) in topology.networks.iter().enumerate() {
        let edges = joined(topology, place);
        let mut pairs = BTreeMap::new();
        for pair in resolved.pairs().iter().filter(|pair| pair.network == place) {
            let [a, b] = pair.ranks;
            *pairs.entry((a.max(b), a.min(b))).or_insert(0) += 1;
        }

        for a in 0..topology.ranks.len() {
            let found = found(a, &edges);
            for b in 0..a {
                let leads = if network.kind == "direct" {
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
    for (topology, case) in all() {
        let Ok(resolved) = topology.resolve(&KINDS) else {
            continue;
        };
        for (ways, kib) in every_way(&resolved) {
            let prices: BTreeMap<_, _> = (ways.legs())
                .map(|leg| (leg.pair, price(&resolved, &ways, leg, kib)))
                .collect();
            for to in 0..topology.ranks.len() {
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
    for seed in 0..SEEDS {
        if let Ok(with) = made_up(seed, Costs::Given).resolve(&KINDS) {
            let mut ways = every_way(&with).into_iter();
            assert!(ways.all(|(ways, _)| *ways.priced() == Priced::ByTime));
        }
        if let Ok(without) = made_up(seed, Costs::Missing).resolve(&KINDS) {
            for (ways, _) in every_way(&without) {
                if let Priced::ByLegs { missing } = ways.priced() {
                    assert!(
                        missing.contains('"'),
                        "seed {seed}: {missing} names nothing"
                    );
                    by_legs += 1;
                }
            }
        }
    }
    assert!(by_legs > SEEDS / 4, "only {by_legs} lacked a cost");
}
