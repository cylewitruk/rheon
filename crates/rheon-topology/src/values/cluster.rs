//! What connects hosts: cables, switches, and the networks over them.

use std::{collections::BTreeMap, fmt, sync::Arc};

use rheon_settings::{Error, Result};

use super::{Host, Port, Said};
use crate::{
    description::{self, End, PortOf, Topology},
    network::{Kinds, NetworkKind, NoPort, Paths, Wires},
    profile::Profile,
    resolved::Resolved,
};

/// A switch. Cables that are plugged [into](Cable::into) it join each other.
#[derive(Clone, Debug)]
pub struct Switch {
    name: Arc<str>,
}

impl Switch {
    /// One that is called `name`.
    pub fn new(name: impl Into<Arc<str>>) -> Self {
        Self { name: name.into() }
    }
}

/// A cable, which networks run over. It uses up the ports it is plugged into:
///
/// ```compile_fail,E0382
/// use rheon_topology::{Cable, Host, testing::Wire};
///
/// let desk = Host::local("desk");
/// let left = desk.port("left").offers(Wire);
/// let to_shelf = Cable::between(left, Host::remote("shelf").port("left"));
/// let to_tower = Cable::between(left, Host::remote("tower").port("left"));
/// ```
///
/// A device is no port:
///
/// ```compile_fail,E0308
/// # use rheon_topology::{Cable, Host};
/// # let desk = Host::local("desk");
/// Cable::between(desk.port("left"), Host::remote("tower").device("gpu"));
/// ```
#[derive(Clone)]
pub struct Cable(Arc<Joins>);

/// A cable's name, if it was given one, and its ends.
struct Joins {
    name: Option<String>,
    ends: [Plugged; 2],
}

#[derive(Clone)]
enum Plugged {
    Port { said: Said, place: usize },
    Switch(Switch),
}

impl<W> From<Port<W>> for Plugged {
    fn from(Port { said, place, .. }: Port<W>) -> Self {
        Self::Port { said, place }
    }
}

impl Plugged {
    fn end(&self) -> End {
        match self {
            Self::Port { said, place } => End::Port(PortOf {
                host: said.name(),
                port: said.port(*place),
            }),
            Self::Switch(switch) => End::Switch(switch.name.to_string()),
        }
    }
}

impl Cable {
    /// One between two ports.
    pub fn between<A, B>(a: Port<A>, b: Port<B>) -> Self {
        Self::of([a.into(), b.into()])
    }

    /// One from a port into a switch, which joins it to every other there that a network runs over.
    pub fn into<W>(switch: &Switch, port: Port<W>) -> Self {
        Self::of([port.into(), Plugged::Switch(switch.clone())])
    }

    fn of(ends: [Plugged; 2]) -> Self {
        Self(Arc::new(Joins { name: None, ends }))
    }

    /// The same, called `name`. Else it is called by its ends: `desk.left-tower.left`.
    #[must_use]
    pub fn named(self, name: impl Into<String>) -> Self {
        let ends = self.0.ends.clone();
        Self(Arc::new(Joins {
            name: Some(name.into()),
            ends,
        }))
    }

    fn name(&self) -> String {
        let [a, b] = &self.0.ends;
        let named = self.0.name.clone();
        named.unwrap_or_else(|| format!("{}-{}", a.end(), b.end()))
    }
}

impl fmt::Debug for Cable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Cable").field(&self.name()).finish()
    }
}

/// Hosts that one transport connects, over cables or without: what a [kind](NetworkKind) makes of them. They are numbered in the order that
/// its cables, or it, first name them. How they find each other to set it up isn't said here.
pub struct Network<K> {
    kind: Arc<K>,
    name: Option<String>,
    over: Vec<Cable>,
    among: Vec<Said>,
}

impl<K: NetworkKind> Network<K> {
    /// As [`NetworkKind::over`].
    pub fn over<'a>(kind: K, cables: impl IntoIterator<Item = &'a Cable>) -> Self {
        Self {
            kind: Arc::new(kind),
            name: None,
            over: cables.into_iter().cloned().collect(),
            among: Vec::new(),
        }
    }

    /// The same, called `name`, by profiles and saved plans. Else it is called as its kind is, with a number from the second of a kind on.
    #[must_use]
    pub fn named(mut self, name: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self
    }

    /// Its kind, with what its transport is to be told of it.
    pub fn kind(&self) -> &K {
        &self.kind
    }

    fn description(&self) -> description::Network {
        description::Network {
            name: self.name.clone(),
            kind: K::NAME.to_owned(),
            over: self.over.iter().map(Cable::name).collect(),
            among: self.among.iter().map(Said::name).collect(),
        }
    }
}

impl<K> Clone for Network<K> {
    fn clone(&self) -> Self {
        Self {
            kind: Arc::clone(&self.kind),
            name: self.name.clone(),
            over: self.over.clone(),
            among: self.among.clone(),
        }
    }
}

impl<K: NetworkKind<Interface = NoPort>> Network<K> {
    /// As [`NetworkKind::among`].
    pub fn among<W>(kind: K, host: &Host<W>) -> Self {
        Self {
            kind: Arc::new(kind),
            name: None,
            over: Vec::new(),
            among: vec![host.said.clone()],
        }
    }

    /// The same, with `host` on it too.
    #[must_use]
    pub fn and<W>(mut self, host: &Host<W>) -> Self {
        self.among.push(host.said.clone());
        self
    }
}

impl<K: NetworkKind> fmt::Debug for Network<K> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Network")
            .field("kind", &K::NAME)
            .field("name", &self.name)
            .field("over", &self.over)
            .field(
                "among",
                &self.among.iter().map(Said::name).collect::<Vec<_>>(),
            )
            .finish()
    }
}

/// Hosts and the networks that connect them. It says nothing of what they are for. Its type has the kinds of its networks (`N`), and nothing
/// else of it.
///
/// ```
/// use rheon_topology::{Cable, Cluster, Host, NetworkKind, Profile, testing::{Direct, MadeUp, Wire}};
///
/// // This host in full, and another by what it calls its own.
/// let desk = Host::local("desk");
/// let left = desk.port("left").offers(Wire);
/// let tower = Host::remote("tower");
/// let to_tower = Cable::between(left, tower.port("left"));
/// let cluster = Cluster::new().network(&Direct.over([&to_tower]));
///
/// // What the other says of itself, on its own.
/// let own = Host::local("tower");
/// own.device("gpu").driven_by(MadeUp(0)).own_memory_gib(6);
/// own.port("left").offers(Wire);
///
/// let resolved = cluster.resolve([own.description()?], &Profile::default())?;
/// assert_eq!(resolved.pairs()[0].hosts, [0, 1]);
/// # Ok::<_, rheon_topology::Error>(())
/// ```
pub struct Cluster<N = ()> {
    networks: N,
    /// Its hosts, in the order that they are first named.
    hosts: Vec<Said>,
    /// The cables of its networks, each once.
    cables: Vec<Cable>,
}

/// The networks `N`, and one of kind `K`.
pub struct With<N, K> {
    before: N,
    network: Network<K>,
}

impl Cluster {
    /// One of no hosts yet.
    pub const fn new() -> Self {
        Self {
            networks: (),
            hosts: Vec::new(),
            cables: Vec::new(),
        }
    }
}

impl Default for Cluster {
    fn default() -> Self {
        Self::new()
    }
}

impl<N> Cluster<N> {
    /// The same with `network`, and the hosts that it connects.
    #[must_use]
    pub fn network<K: NetworkKind>(mut self, network: &Network<K>) -> Cluster<With<N, K>> {
        for cable in &network.over {
            if !self
                .cables
                .iter()
                .any(|other| Arc::ptr_eq(&other.0, &cable.0))
            {
                self.cables.push(cable.clone());
            }
            for end in &cable.0.ends {
                if let Plugged::Port { said, .. } = end {
                    self.put(said);
                }
            }
        }
        network.among.iter().for_each(|host| self.put(host));
        Cluster {
            networks: With {
                before: self.networks,
                network: network.clone(),
            },
            hosts: self.hosts,
            cables: self.cables,
        }
    }

    /// The same with `host`, which no network has to lead to.
    #[must_use]
    pub fn host<W>(mut self, host: &Host<W>) -> Self {
        self.put(&host.said);
        self
    }

    fn put(&mut self, host: &Said) {
        if !self.hosts.iter().any(|other| other.is(host)) {
            self.hosts.push(host.clone());
        }
    }
}

/// The networks that a [`Cluster`] has in its type: none, or [one](With) after others.
pub trait Networks: Kinds {
    /// Adds what each is described as, in order.
    fn describe(&self, networks: &mut Vec<description::Network>);
}

impl Networks for () {
    fn describe(&self, _: &mut Vec<description::Network>) {}
}

impl<N: Networks, K: NetworkKind> Networks for With<N, K> {
    fn describe(&self, networks: &mut Vec<description::Network>) {
        self.before.describe(networks);
        networks.push(self.network.description());
    }
}

/// None.
impl Kinds for () {
    fn names() -> Vec<&'static str> {
        Vec::new()
    }

    fn interface(_: &str) -> Option<&'static str> {
        None
    }

    fn paths(_: &Wires<'_>) -> Option<Result<Paths>> {
        None
    }
}

impl<N: Networks, K: NetworkKind> Kinds for With<N, K> {
    fn names() -> Vec<&'static str> {
        let mut names = N::names();
        if !names.contains(&K::NAME) {
            names.push(K::NAME);
        }
        names
    }

    fn interface(kind: &str) -> Option<&'static str> {
        N::interface(kind).or_else(|| <K as Kinds>::interface(kind))
    }

    fn paths(wires: &Wires<'_>) -> Option<Result<Paths>> {
        N::paths(wires).or_else(|| <K as Kinds>::paths(wires))
    }
}

impl<N: Networks> Cluster<N> {
    /// The cluster in plain data, as it is now: its local host as described here, and each remote one as it describes itself in `others`,
    /// in whatever order they come. Fails, by name, for what was said wrong or twice, and for what another host doesn't have.
    pub fn topology(
        &self,
        others: impl IntoIterator<Item = description::Host>,
    ) -> Result<Topology> {
        let mut described = BTreeMap::new();
        for host in others {
            let name = host.name.clone();
            if described.insert(name.clone(), host).is_some() {
                return Err(Error::new(format!("two hosts say that they are {name:?}")));
            }
        }

        let mut hosts: Vec<description::Host> = Vec::new();
        let mut local: Option<String> = None;
        for said in &self.hosts {
            let name = said.name();
            if hosts.iter().any(|host| host.name == name) {
                return Err(Error::new(format!("two hosts named {name:?}")));
            }
            let host = if said.is_local() {
                if let Some(other) = local.replace(name.clone()) {
                    return Err(Error::new(format!(
                        "two local hosts, {other:?} and {name:?}"
                    )));
                }
                said.description()?
            } else {
                (described.remove(&name))
                    .ok_or_else(|| Error::new(format!("nothing describes host {name:?}")))?
            };
            said.check(&host)?;
            hosts.push(host);
        }
        if let Some(name) = described.keys().next() {
            return Err(Error::new(format!("host {name:?} isn't in the cluster")));
        }

        let mut networks = Vec::new();
        self.networks.describe(&mut networks);
        Ok(Topology {
            hosts,
            switches: self.switches()?,
            cables: self.cables()?,
            networks,
        })
    }

    /// [`topology`](Self::topology), resolved with the kinds of its own networks.
    pub fn resolve(
        &self,
        others: impl IntoIterator<Item = description::Host>,
        profile: &Profile,
    ) -> Result<Resolved> {
        self.topology(others)?.resolve::<N>(profile)
    }

    /// The switches that its cables go into, in the order that they come there.
    fn switches(&self) -> Result<Vec<String>> {
        let ends = self.cables.iter().flat_map(|cable| &cable.0.ends);
        let mut switches: Vec<&Switch> = Vec::new();
        for end in ends {
            let Plugged::Switch(switch) = end else {
                continue;
            };
            match switches.iter().find(|other| other.name == switch.name) {
                Some(other) if Arc::ptr_eq(&other.name, &switch.name) => {}
                Some(_) => {
                    return Err(Error::new(format!("two switches named {:?}", switch.name)));
                }
                None => switches.push(switch),
            }
        }
        Ok((switches.into_iter())
            .map(|switch| switch.name.to_string())
            .collect())
    }

    fn cables(&self) -> Result<BTreeMap<String, description::Cable>> {
        let mut cables = BTreeMap::new();
        for cable in &self.cables {
            let name = cable.name();
            let described = description::Cable(cable.0.ends.each_ref().map(Plugged::end));
            if cables.insert(name.clone(), described).is_some() {
                return Err(Error::new(format!("two cables named {name:?}")));
            }
        }
        Ok(cables)
    }
}

impl<N: Networks> fmt::Debug for Cluster<N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut networks = Vec::new();
        self.networks.describe(&mut networks);
        f.debug_struct("Cluster")
            .field(
                "hosts",
                &self.hosts.iter().map(Said::name).collect::<Vec<_>>(),
            )
            .field("networks", &networks)
            .finish_non_exhaustive()
    }
}
