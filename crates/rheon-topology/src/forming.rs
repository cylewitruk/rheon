//! Which networks hosts come to, by what their ports offer and which kinds they can connect.

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
};

use rheon_settings::{Error, Result};

use crate::{
    cabling::{Joins, Plug, named},
    description::{Host, Offer},
    network::{Forms, Kinds, Known},
};

/// Two ports that can talk, that of the first host first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Link<'a> {
    pub ends: [Plug<'a>; 2],
    /// The switch between them, if they have no cable of their own.
    pub switch: Option<&'a str>,
}

impl Link<'_> {
    /// Its hosts, by their places.
    pub fn hosts(&self) -> [usize; 2] {
        self.ends.map(|(host, _)| host)
    }
}

/// A network, by what it is made of.
pub struct Formed<'a> {
    /// What it is called.
    pub name: String,
    pub kind: &'a str,
    /// Its links, in order; none if its kind uses no ports.
    pub links: Vec<Link<'a>>,
    /// Its hosts, by their places, in order.
    pub hosts: Vec<usize>,
}

impl<'a> Formed<'a> {
    fn over(links: Vec<Link<'a>>, kind: &'a str, name: String) -> Self {
        let hosts: BTreeSet<_> = links.iter().flat_map(Link::hosts).collect();
        Self {
            name,
            kind,
            links,
            hosts: hosts.into_iter().collect(),
        }
    }
}

/// The networks that `hosts`, the leader's first, come to over what `joins` them: in the order of their first links, then by kind and
/// name, those without ports last. The kinds are the leader's, which `K` has to have.
pub fn formed<'a, K: Kinds>(hosts: &'a [Host], joins: &[Joins<'a>]) -> Result<Vec<Formed<'a>>> {
    let kinds = hosts.first().map_or(&[][..], |leader| &leader.networks);
    let known = |kind: &'a String| {
        let known = K::known(kind).ok_or_else(|| {
            let known = K::names().join(", ");
            Error::new(format!("no kind {kind:?} among those given ({known})"))
        })?;
        Ok((kind.as_str(), known))
    };
    let kinds = kinds.iter().map(known).collect::<Result<_>>()?;

    let forming = Forming { hosts, kinds };
    let mut networks = forming.over_ports(joins)?;
    networks.sort_by(|a, b| (a.links[0], a.kind, &a.name).cmp(&(b.links[0], b.kind, &b.name)));
    networks.extend(forming.without_ports());
    Ok(networks)
}

/// The links of one kind that ports say are for one network, or that say nothing of it.
type OfKind<'a> = BTreeMap<&'a str, Vec<Link<'a>>>;

/// What networks are formed from: hosts, and the leader's kinds in its order.
struct Forming<'a> {
    hosts: &'a [Host],
    kinds: Vec<(&'a str, Known)>,
}

impl<'a> Forming<'a> {
    fn over_ports(&self, joins: &[Joins<'a>]) -> Result<Vec<Formed<'a>>> {
        let (mut by_name, mut others) = (BTreeMap::<_, OfKind<'a>>::new(), OfKind::new());
        let mut used = BTreeSet::new();
        for link in links(joins) {
            for interface in self.offered(link) {
                let Some((name, kind)) = self.chosen(link, interface)? else {
                    continue;
                };
                used.extend(link.ends);
                let of_name = name.map_or(&mut others, |name| by_name.entry(name).or_default());
                of_name.entry(kind).or_default().push(link);
            }
        }
        self.all_used(joins, &used)?;

        let mut networks = Vec::new();
        for (name, kinds) in by_name {
            if kinds.len() > 1 {
                let kinds: Vec<_> = kinds.into_keys().collect();
                return Err(Error::new(format!(
                    "network {name:?} would be of several kinds, {kinds:?}: say which at its ports"
                )));
            }
            let named = |(kind, links)| Formed::over(links, kind, name.to_owned());
            networks.extend(kinds.into_iter().map(named));
        }
        for (kind, links) in others {
            let known = self.kinds.iter().find(|(name, _)| *name == kind);
            let groups = match known.map(|(_, known)| known.forms) {
                Some(Forms::Each) => links.into_iter().map(|link| vec![link]).collect(),
                _ => together(links, self.hosts.len()),
            };
            networks.extend(self.called(kind, groups));
        }
        Ok(networks)
    }

    /// A network of each kind that uses no ports, of all hosts that can connect it.
    fn without_ports(&self) -> impl Iterator<Item = Formed<'a>> {
        let kinds = self.kinds.iter().filter(|(_, known)| !known.uses_ports());
        let kinds: BTreeSet<_> = kinds.map(|(kind, _)| *kind).collect();
        let networks = kinds.into_iter().map(|kind| Formed {
            name: kind.to_owned(),
            kind,
            links: Vec::new(),
            hosts: (0..self.hosts.len())
                .filter(|&host| self.connects(host, kind))
                .collect(),
        });
        networks.filter(|network| network.hosts.len() > 1)
    }

    fn offer(&self, (host, port): Plug<'_>, interface: &str) -> Option<&'a Offer> {
        self.hosts[host].ports[port].offers.get(interface)
    }

    /// The interfaces that either end of `link` offers.
    fn offered(&self, link: Link<'_>) -> BTreeSet<&'a str> {
        let ends = link.ends.into_iter();
        let offers = ends.flat_map(|(host, port)| self.hosts[host].ports[port].offers.keys());
        offers.map(String::as_str).collect()
    }

    fn connects(&self, host: usize, kind: &str) -> bool {
        self.hosts[host].networks.iter().any(|own| own == kind)
    }

    /// The network, if its ends name one, and the kind that `link` is for by `interface`; none if it is for none.
    fn chosen(
        &self,
        link: Link<'a>,
        interface: &str,
    ) -> Result<Option<(Option<&'a str>, &'a str)>> {
        let offers = link.ends.map(|plug| self.offer(plug, interface));
        let says = offers.map(Says::of);
        let failed = |why: String| {
            let [a, b] = link.ends.map(|plug| named(plug, self.hosts));
            Err(Error::new(format!("{a} and {b}: {why}")))
        };
        if says[0] != says[1] {
            // A switch joins ports that are for other networks too.
            return if link.switch.is_some() {
                Ok(None)
            } else {
                let [a, b] = says;
                failed(format!("of {interface:?} one says {a}, and the other {b}"))
            };
        }
        let [Some(_), Some(_)] = offers else {
            return Ok(None);
        };

        let fits = |kind: &str| link.hosts().iter().all(|&host| self.connects(host, kind));
        let mut usable = self
            .kinds
            .iter()
            .filter(|(_, known)| known.uses_ports() && known.interface == interface);
        let Says { network, kind } = says[0];
        let chosen = usable.find(|(name, _)| fits(name) && kind.is_none_or(|kind| kind == *name));
        match chosen {
            Some((chosen, _)) => Ok(Some((network, chosen))),
            None if says[0] == Says::default() => Ok(None),
            None => failed(format!(
                "of {interface:?} both say {}, which the leader and both hosts have no kind to connect with",
                says[0]
            )),
        }
    }

    /// Fails unless every port that something joins is `used`.
    fn all_used(&self, joins: &[Joins<'_>], used: &BTreeSet<Plug<'_>>) -> Result<()> {
        let unused = joins.iter().find_map(|joins| {
            let mut plugs = joins.plugs().iter();
            let unused = plugs.find(|plug| !used.contains(*plug))?;
            Some((*unused, joins))
        });
        let Some((plug, joins)) = unused else {
            return Ok(());
        };

        let kinds: Vec<_> = self.kinds.iter().map(|(kind, _)| kind).collect();
        let port = named(plug, self.hosts);
        Err(Error::new(match joins {
            Joins::Cable(ends) => {
                let across = named(ends[usize::from(ends[0] == plug)], self.hosts);
                format!(
                    "{port} and {across} have no kind of network in common that uses what both offer, of the leader's {kinds:?}"
                )
            }
            Joins::Switch(switch, plugs) => {
                let says = self.said_at(plugs);
                format!(
                    "no other port at switch {switch:?} can be linked to {port} by one of the leader's kinds, {kinds:?}{says}"
                )
            }
        }))
    }

    /// What `plugs`, which are at one switch, say that they are for, if any does: those that don't say the same aren't linked.
    fn said_at(&self, plugs: &[Plug<'_>]) -> String {
        let offers = plugs.iter().flat_map(|&(host, port)| {
            let offers = self.hosts[host].ports[port].offers.iter();
            offers.map(move |(interface, offer)| ((host, port), interface, Says::of(Some(offer))))
        });
        let offers: Vec<_> = offers.collect();
        if offers.iter().all(|(.., says)| *says == Says::default()) {
            return String::new();
        }

        let each = offers.iter().map(|&(plug, interface, says)| {
            let port = named(plug, self.hosts);
            format!("{port} says {says} of {interface:?}")
        });
        format!("; {}", each.collect::<Vec<_>>().join(", "))
    }

    /// Networks of `groups`, each called by its kind and its first link's first end; or by both ends, where several would be called so.
    fn called(&self, kind: &'a str, groups: Vec<Vec<Link<'a>>>) -> Vec<Formed<'a>> {
        let mut begin = BTreeMap::<_, usize>::new();
        for links in &groups {
            *begin.entry(links[0].ends[0]).or_default() += 1;
        }
        let name = |link: Link<'_>| {
            let [a, b] = link.ends.map(|plug| named(plug, self.hosts));
            if begin[&link.ends[0]] > 1 {
                format!("{kind}:{a}-{b}")
            } else {
                format!("{kind}:{a}")
            }
        };
        let networks = groups.into_iter().map(|links| {
            let name = name(links[0]);
            Formed::over(links, kind, name)
        });
        networks.collect()
    }
}

/// Every two ports that a cable joins, or that lead to one switch from two hosts, in order.
fn links<'a>(joins: &[Joins<'a>]) -> Vec<Link<'a>> {
    let mut links = Vec::new();
    for joins in joins {
        match joins {
            Joins::Cable(ends) => links.push(Link {
                ends: *ends,
                switch: None,
            }),
            Joins::Switch(switch, plugs) => {
                let every = plugs.iter().enumerate();
                let every = every.flat_map(|(at, &a)| plugs[at + 1..].iter().map(move |&b| [a, b]));
                let links_of = every.filter(|[a, b]| a.0 != b.0).map(|ends| Link {
                    ends,
                    switch: Some(switch),
                });
                links.extend(links_of);
            }
        }
    }
    links.sort_unstable();
    links
}

/// `links` of one kind, in order, by the networks that they come to among `hosts` hosts. A network joins two hosts once: the first links
/// between any two are of one round, the second of another. Those of a round that hang together are a network.
fn together(links: Vec<Link<'_>>, hosts: usize) -> Vec<Vec<Link<'_>>> {
    let mut before = BTreeMap::<_, usize>::new();
    let mut rounds: Vec<Vec<_>> = Vec::new();
    for link in links {
        let count = before.entry(link.hosts()).or_default();
        if rounds.len() == *count {
            rounds.push(Vec::new());
        }
        rounds[*count].push(link);
        *count += 1;
    }

    let mut networks = Vec::new();
    for round in rounds {
        // Each host leads to one that stands for all that it hangs together with.
        let mut stands: Vec<_> = (0..hosts).collect();
        let find = |stands: &[usize], mut host: usize| {
            while stands[host] != host {
                host = stands[host];
            }
            host
        };
        for link in &round {
            let [a, b] = link.hosts().map(|host| find(&stands, host));
            stands[a.max(b)] = a.min(b);
        }

        let mut groups = BTreeMap::<_, Vec<_>>::new();
        for link in round {
            let of = find(&stands, link.ends[0].0);
            groups.entry(of).or_default().push(link);
        }
        networks.extend(groups.into_values());
    }
    networks
}

/// What a port says that an interface of it is for.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct Says<'a> {
    network: Option<&'a str>,
    kind: Option<&'a str>,
}

impl<'a> Says<'a> {
    fn of(offer: Option<&'a Offer>) -> Self {
        offer.map_or_else(Self::default, |offer| Self {
            network: offer.network.as_deref(),
            kind: offer.kind.as_deref(),
        })
    }
}

impl fmt::Display for Says<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match (self.network, self.kind) {
            (None, None) => f.write_str("nothing"),
            (Some(network), None) => write!(f, "network {network:?}"),
            (None, Some(kind)) => write!(f, "kind {kind:?}"),
            (Some(network), Some(kind)) => write!(f, "network {network:?} of kind {kind:?}"),
        }
    }
}
