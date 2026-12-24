//! The ways from one host to the others: who asks whom of each two that can talk, and the routes that makes.

use std::{cmp::Reverse, collections::BinaryHeap};

use crate::{
    network::Missing,
    resolved::{Pair, Resolved},
    units,
};

/// One host asking another, by their places. It leads away from the host that its [`Ways`] start at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Leg {
    /// The number of their pair ([`Resolved::pairs`]), and so of the leg.
    pub pair: usize,
    /// The host that asks.
    pub from: usize,
    /// The host that it asks.
    pub to: usize,
}

/// What legs and routes are chosen by.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Priced {
    /// The time of a usual request and its reply, with nothing else on the way.
    ByTime,
    /// The number of legs, as a time needs this cost, which the profile lacks.
    ByLegs {
        /// The cost.
        missing: String,
    },
}

/// Directions from one host over the topology's pairs, for messages of one size. Each two hosts that it reaches have one leg for each
/// network that leads between them, from the one it reaches sooner; so no route comes back.
#[derive(Clone, Debug)]
pub struct Ways<'a> {
    resolved: &'a Resolved,
    from: usize,
    settled: Settled,
    priced: Priced,
}

/// Which hosts are reached, and what that makes of each pair.
#[derive(Clone, Debug)]
struct Settled {
    /// Whether each host is.
    reached: Vec<bool>,
    /// Of each pair, the host that asks and the leg's price, if they are reached.
    asks: Vec<Option<(usize, u128)>>,
}

/// Settles the pairs by the number of legs.
fn by_legs(from: usize, resolved: &Resolved) -> Settled {
    let counted = settle(from, resolved, |_, _| Ok(1));
    counted
        .unwrap_or_else(|missing| unreachable!("a leg counts as one, whatever it costs: {missing}"))
}

/// Dijkstra's algorithm from `from` over the pairs, either way, by the `price` of one if a given host asks. Hosts are reached by the
/// price of the cheapest way to them, equal ones by their places. Of a pair, the host reached sooner asks. Fails if a price does.
fn settle(
    from: usize,
    resolved: &Resolved,
    price: impl Fn(&Pair, usize) -> Result<u128, String>,
) -> Result<Settled, String> {
    let hosts = resolved.topology().hosts.len();
    let mut best = vec![None; hosts];
    let mut reached = vec![false; hosts];
    let mut asks = vec![None; resolved.pairs().len()];
    best[from] = Some(0_u128);

    let next = |best: &[Option<u128>], reached: &[bool]| {
        let open = (0..hosts).filter(|&host| !reached[host]);
        open.filter_map(|host| Some((best[host]?, host))).min()
    };
    while let Some((so_far, at)) = next(&best, &reached) {
        reached[at] = true;

        for (pair, asks) in resolved.pairs().iter().zip(&mut asks) {
            let Some(to) = pair.across(at).filter(|&to| !reached[to]) else {
                continue;
            };
            let price = price(pair, at)?;
            *asks = Some((at, price));
            let whole = so_far + price;
            best[to] = Some(best[to].map_or(whole, |best: u128| best.min(whole)));
        }
    }
    Ok(Settled { reached, asks })
}

/// Nanoseconds that a request of `bytes` over `pair` and a reply as large take if the host `asks` sends it, with its forwarding of both
/// unless ways start at it. Or the cost that is missing.
fn time(
    resolved: &Resolved,
    pair: &Pair,
    asks: usize,
    (starts, bytes): (usize, u64),
) -> Result<u128, String> {
    let topology = resolved.topology();
    let [a, b] = pair.hosts;
    let ends = [[a, b], [b, a]];
    let mut whole = 0;
    for (path, ends) in pair.paths.iter().zip(ends) {
        whole += (path.alone(bytes, resolved.lanes())).map_err(|missing| {
            let what = match missing {
                Missing::Rate => "a rate",
                Missing::Delay => "a delay",
            };
            let [from, to] = ends.map(|host| &topology.hosts[host].name);
            let network = &resolved.networks()[pair.network].name;
            format!("{what} from {from:?} to {to:?} on network {network:?}")
        })?;
    }
    if asks == starts {
        return Ok(whole);
    }

    let relay = resolved.costs(asks).and_then(|costs| costs.relay);
    let relay = relay.ok_or_else(|| {
        let host = &topology.hosts[asks].name;
        format!("what relaying costs host {host:?}")
    })?;
    let once = u128::from(relay.call_us.nanos()) + units::nanos(bytes, relay.gbytes_s.per_second());
    Ok(whole + 2 * once)
}

/// The ways from the host at `from`, for messages of `message_kib` ([`Resolved::ways`]).
pub fn ways(resolved: &Resolved, from: usize, message_kib: u32) -> Ways<'_> {
    let bytes = u64::from(message_kib) << 10;
    let by_time = settle(from, resolved, |pair, asks| {
        time(resolved, pair, asks, (from, bytes))
    });
    let (settled, priced) = match by_time {
        Ok(settled) => (settled, Priced::ByTime),
        Err(missing) => (by_legs(from, resolved), Priced::ByLegs { missing }),
    };
    Ways {
        resolved,
        from,
        settled,
        priced,
    }
}

impl Ways<'_> {
    /// The host they start at.
    pub const fn from(&self) -> usize {
        self.from
    }

    /// Whether they lead to the host at `host`.
    pub fn reach(&self, host: usize) -> bool {
        self.settled.reached[host]
    }

    /// What legs and routes are chosen by.
    pub const fn priced(&self) -> &Priced {
        &self.priced
    }

    /// Every leg, by its number, which is its pair's: those of pairs that aren't reached are left out.
    pub fn legs(&self) -> impl Iterator<Item = Leg> {
        self.priced_legs().map(|(leg, _)| leg)
    }

    /// Every leg, with its price.
    fn priced_legs(&self) -> impl Iterator<Item = (Leg, u128)> {
        let pairs = self.resolved.pairs().iter().zip(&self.settled.asks);
        pairs.enumerate().filter_map(|(number, (pair, asks))| {
            let (from, price) = (*asks)?;
            let to = pair.across(from)?;
            let leg = Leg {
                pair: number,
                from,
                to,
            };
            Some((leg, price))
        })
    }

    /// The routes to the host at `to`, the cheapest first; of equal ones the shorter, then the one whose first legs have lower
    /// numbers. Each is found when it is asked for, as there may be very many. The one route to the host they start at has no legs.
    pub fn routes(&self, to: usize) -> Routes {
        let legs: Vec<_> = self.priced_legs().collect();
        let mut routes = Routes {
            left: left(&legs, to, self.settled.reached.len()),
            legs,
            to,
            open: BinaryHeap::new(),
        };
        routes.add((0, 0), Vec::new(), self.from);
        routes
    }
}

/// Nanoseconds, or as many as legs; then the number of legs.
type Price = (u128, usize);

/// The price of the cheapest way over `legs` from each of `hosts` hosts to the one at `to`, if there is one.
fn left(legs: &[(Leg, u128)], to: usize, hosts: usize) -> Vec<Option<Price>> {
    let mut left = vec![None; hosts];
    left[to] = Some((0, 0));

    // No leg leads back, so this ends once each host after another has its own.
    let mut changed = true;
    while changed {
        changed = false;
        for (leg, price) in legs {
            let through = left[leg.to].map(|(rest, legs): Price| (rest + price, legs + 1));
            if through.is_some_and(|through| left[leg.from].is_none_or(|own| through < own)) {
                left[leg.from] = through;
                changed = true;
            }
        }
    }
    left
}

/// The routes to a host, each the numbers of its legs in order ([`Ways::routes`]).
#[derive(Clone, Debug)]
pub struct Routes {
    legs: Vec<(Leg, u128)>,
    to: usize,
    /// The cheapest rest of a route from each host.
    left: Vec<Option<Price>>,
    /// Beginnings of routes, each by the price of the cheapest route that begins so, then its legs, with the host it has come to.
    open: BinaryHeap<Reverse<(Price, Vec<usize>, usize)>>,
}

impl Routes {
    /// Adds the beginning `legs`, which costs `so_far` and has come to `at`, if it can go on to the host.
    fn add(&mut self, so_far: Price, legs: Vec<usize>, at: usize) {
        if let Some((rest, more)) = self.left[at] {
            let whole = (so_far.0 + rest, so_far.1 + more);
            self.open.push(Reverse((whole, legs, at)));
        }
    }
}

impl Iterator for Routes {
    type Item = Vec<usize>;

    fn next(&mut self) -> Option<Vec<usize>> {
        while let Some(Reverse((whole, legs, at))) = self.open.pop() {
            if at == self.to {
                return Some(legs);
            }

            let (rest, more) = self.left[at]?;
            let so_far = (whole.0 - rest, whole.1 - more);
            for place in 0..self.legs.len() {
                let (leg, price) = self.legs[place];
                if leg.from == at {
                    let longer = legs.iter().copied().chain([leg.pair]).collect();
                    self.add((so_far.0 + price, so_far.1 + 1), longer, leg.to);
                }
            }
        }
        None
    }
}
