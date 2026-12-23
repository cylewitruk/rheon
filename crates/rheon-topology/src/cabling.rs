//! What is plugged into what, by what each host says that its ports lead to.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use rheon_settings::{Error, Result};

use crate::{
    description::{Host, To, Topology},
    names::{once, places},
};

/// A port that is plugged in: its host, by its place, and its name there.
pub type Plug<'a> = (usize, &'a str);

/// What joins ports.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Joins<'a> {
    /// A cable, from one to the other.
    Cable([Plug<'a>; 2]),
    /// A switch, by its name, that each of them leads to.
    Switch(&'a str, Vec<Plug<'a>>),
}

impl<'a> Joins<'a> {
    /// The ports, in the order of their hosts and of their names.
    pub fn plugs(&self) -> &[Plug<'a>] {
        match self {
            Self::Cable(ends) => ends,
            Self::Switch(_, plugs) => plugs,
        }
    }
}

/// A port as it is told of: `desk.left`.
pub fn named((host, port): Plug<'_>, hosts: &[Host]) -> String {
    format!("{}.{port}", hosts[host].name)
}

/// The cables and switches that `hosts` come to together, in the order of their first ports. Fails where two ends disagree, or don't say
/// enough.
pub fn joined(hosts: &[Host]) -> Result<Vec<Joins<'_>>> {
    let mut matching = Matching {
        hosts,
        places: places("hosts", hosts.iter().map(|host| &host.name))?,
        across: BTreeMap::new(),
    };
    // Ends that name a port come first: they leave less to be found.
    for (plug, to) in ends(hosts) {
        if let To::Port { host, port } = to {
            matching.by_port(plug, (host, port))?;
        }
    }
    for (plug, to) in ends(hosts) {
        if let To::Host(host) = to {
            matching.by_host(plug, host)?;
        }
    }

    let cables = matching.across.iter().filter(|(a, b)| a < b);
    let mut joined: Vec<_> = cables.map(|(&a, &b)| Joins::Cable([a, b])).collect();
    joined.extend(switches(hosts)?);
    joined.sort_by_key(|joins| joins.plugs()[0]);
    Ok(joined)
}

/// Each port of `hosts` that says what it leads to.
fn ends(hosts: &[Host]) -> impl Iterator<Item = (Plug<'_>, &To)> {
    hosts.iter().enumerate().flat_map(|(place, host)| {
        let ports = host.ports.iter();
        ports.filter_map(move |(name, port)| Some(((place, name.as_str()), port.to.as_ref()?)))
    })
}

/// The switches that ports of `hosts` lead to. One that a single port leads to joins nothing, which is more likely a mistake.
fn switches(hosts: &[Host]) -> Result<impl Iterator<Item = Joins<'_>>> {
    let mut switches = BTreeMap::<_, Vec<_>>::new();
    for (plug, to) in ends(hosts) {
        if let To::Switch { switch } = to {
            switches.entry(switch.as_str()).or_default().push(plug);
        }
    }
    if let Some((switch, plugs)) = switches.iter().find(|(_, plugs)| plugs.len() < 2) {
        let only = named(plugs[0], hosts);
        return Err(Error::new(format!(
            "only {only} leads to switch {switch:?}"
        )));
    }
    Ok((switches.into_iter()).map(|(switch, plugs)| Joins::Switch(switch, plugs)))
}

/// Ends of cables, being matched.
struct Matching<'a> {
    hosts: &'a [Host],
    places: BTreeMap<&'a str, usize>,
    /// The port at the other end of each that is matched.
    across: BTreeMap<Plug<'a>, Plug<'a>>,
}

impl<'a> Matching<'a> {
    fn named(&self, plug: Plug<'_>) -> String {
        named(plug, self.hosts)
    }

    fn host(&self, plug: Plug<'_>, name: &str) -> Result<usize> {
        let at = self.places.get(name).copied();
        let from = self.named(plug);
        let at =
            at.ok_or_else(|| Error::new(format!("{from} leads to {name}, which isn't here")))?;
        if at == plug.0 {
            return Err(Error::new(format!("{from} leads to its own host")));
        }
        Ok(at)
    }

    /// `plug` leads to the port `to`, which has nothing to say against it.
    fn by_port(&mut self, plug: Plug<'a>, (name, port): (&str, &str)) -> Result<()> {
        let host = self.host(plug, name)?;
        let from = self.named(plug);
        let Some((port, there)) = self.hosts[host].ports.get_key_value(port) else {
            return Err(Error::new(format!(
                "{from} leads to {name}.{port}, which {name} doesn't have"
            )));
        };

        let (own, own_port) = (&self.hosts[plug.0].name, plug.1);
        let agrees = match &there.to {
            None => true,
            Some(To::Host(host)) => host == own,
            Some(To::Port { host, port }) => host == own && port == own_port,
            Some(To::Switch { .. }) => false,
        };
        if !agrees {
            let back = there.to.as_ref().map_or_else(String::new, To::to_string);
            return Err(Error::new(format!(
                "{from} leads to {name}.{port}, but {name}.{port} leads to {back}"
            )));
        }
        self.join(plug, (host, port))
    }

    /// `plug` leads to the host `name`, where one port leads back that no other could mean.
    fn by_host(&mut self, plug: Plug<'a>, name: &str) -> Result<()> {
        if self.across.contains_key(&plug) {
            return Ok(());
        }
        let host = self.host(plug, name)?;
        let ours = self.open(plug.0, host);
        let theirs = self.open(host, plug.0);
        match (&*ours, &*theirs) {
            ([_], &[back]) => self.join(plug, back),
            (_, []) => Err(Error::new(format!(
                "{} leads to {name}, but no port of {name} that is left leads back",
                self.named(plug)
            ))),
            _ => {
                let ports = ours.iter().chain(&theirs).map(|&plug| self.named(plug));
                let ports = ports.collect::<Vec<_>>().join(", ");
                let own = &self.hosts[plug.0].name;
                Err(Error::new(format!(
                    "several ports of {own} and {name} lead to the other: {ports}: say which port each leads to"
                )))
            }
        }
    }

    /// The ports of the host at `from` that lead to the host at `to`, whichever port there, and aren't matched yet.
    fn open(&self, from: usize, to: usize) -> Vec<Plug<'a>> {
        let ports = self.hosts[from].ports.iter();
        let leads = ports.filter(|(_, port)| match &port.to {
            Some(To::Host(host)) => *host == self.hosts[to].name,
            _ => false,
        });
        let plugs = leads.map(|(name, _)| (from, name.as_str()));
        plugs
            .filter(|plug| !self.across.contains_key(plug))
            .collect()
    }

    fn join(&mut self, a: Plug<'a>, b: Plug<'a>) -> Result<()> {
        for (end, other) in [(a, b), (b, a)] {
            if let Some(&before) = self.across.get(&end)
                && before != other
            {
                let [end, before, other] = [end, before, other].map(|plug| self.named(plug));
                return Err(Error::new(format!(
                    "both {before} and {other} lead to {end}"
                )));
            }
        }
        self.across.extend([(a, b), (b, a)]);
        Ok(())
    }
}

impl Topology {
    /// The same hosts in the order that they are counted in, whatever order they came in: the leader's, then others as ports lead to
    /// them, by the ports' names, through switches too, then the rest by name.
    pub fn ordered(&self) -> Result<Self> {
        let joined = joined(&self.hosts)?;
        let mut order = Vec::new();
        let mut left: BTreeSet<_> = (0..self.hosts.len()).collect();
        let mut next = VecDeque::from_iter(left.first().copied());
        while let Some(at) = next.pop_front() {
            if !left.remove(&at) {
                continue;
            }
            order.push(at);

            let mut beyond: Vec<_> = (joined.iter())
                .filter_map(|joins| {
                    let own = joins.plugs().iter().find(|plug| plug.0 == at)?.1;
                    let hosts = joins.plugs().iter().map(|plug| plug.0);
                    Some((own, hosts.filter(|&host| host != at).collect::<Vec<_>>()))
                })
                .collect();
            beyond.sort_unstable_by_key(|(port, _)| *port);
            for (_, mut hosts) in beyond {
                hosts.sort_unstable_by_key(|&host| &self.hosts[host].name);
                next.extend(hosts);
            }
        }

        let mut rest: Vec<_> = left.into_iter().collect();
        rest.sort_unstable_by_key(|&host| &self.hosts[host].name);
        order.extend(rest);
        Ok(Self {
            hosts: (order.into_iter())
                .map(|host| self.hosts[host].clone())
                .collect(),
        })
    }

    /// Whom the leader, the first host, still waits for, and who is here that it has no need of, if it needs the hosts `named` beside
    /// those that its ports lead to. Whom a host leads to is needed once that host is, and is here. Fails if two are of one name.
    pub fn gathered<'a>(&'a self, named: impl IntoIterator<Item = &'a str>) -> Result<Gathered> {
        let here = once("hosts", self.hosts.iter().map(|host| (&host.name, host)))?;
        let leader = self.hosts.first().map(|host| (host.name.as_str(), None));
        let named = named.into_iter().map(|name| (name, None));
        let mut next: VecDeque<(&str, Option<String>)> = leader.into_iter().chain(named).collect();

        let mut needed = BTreeSet::new();
        let mut missing = Vec::new();
        while let Some((name, by)) = next.pop_front() {
            if !needed.insert(name) {
                continue;
            }
            let Some(host) = here.get(name) else {
                missing.push(MissingHost {
                    host: name.to_owned(),
                    by,
                });
                continue;
            };
            next.extend(host.ports.iter().filter_map(|(port, described)| {
                let to = described.to.as_ref()?.host()?;
                Some((to, Some(format!("{name}.{port}"))))
            }));
        }
        let unneeded = here.keys().filter(|name| !needed.contains(*name));
        Ok(Gathered {
            missing,
            unneeded: unneeded.map(|&name| name.to_owned()).collect(),
        })
    }
}

/// How far hosts have come together ([`Topology::gathered`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Gathered {
    /// Those that are waited for.
    pub missing: Vec<MissingHost>,
    /// Those that are here and that nobody who is needed named: once nobody is missing, they never will be.
    pub unneeded: Vec<String>,
}

/// A host that is waited for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MissingHost {
    /// Its name.
    pub host: String,
    /// The first port found that leads to it, `desk.left`; none if the leader named it itself.
    pub by: Option<String>,
}
