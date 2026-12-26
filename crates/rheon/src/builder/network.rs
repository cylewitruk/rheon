//! Networks between hosts that have joined a leader: which of them a start needs ([`Wiring`]), what connects each ([`Connects`]), and the
//! one owner of them all on a host ([`Networks`]).
//!
//! A transport's crate gives its kinds of network, which a host says that it can connect. Hosts first meet over TCP
//! ([`join`](rheon_cluster::join)), and a kind sets itself up over streams that it is given between any two of a network's hosts
//! ([`Member::stream`]), so that only the leader's address is ever given. What the hosts of a network have to agree on, its first host
//! says to the others over such a stream.

mod links;
mod owner;

use std::{net::TcpStream, sync::Arc, time::Instant};

use rheon_cluster::{
    Joint, Kinds, Leg, NetworkKind, Resolved,
    description::{Host, Port},
    join::Meets,
};
use rheon_core::{Backend, Error, Result};
use rheon_settings::Sections;
use serde::{Deserialize, Serialize};

pub use links::{AsItsKind, Limited, LinkError, WithinLimit};
pub use owner::{
    Connected, Connecting, FirstFailure, KindError, Linked, NetworkWork, Networks, StartError,
};

/// One host asking another over a network, by their places in it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Deserialize, Serialize)]
pub struct Talk {
    /// The host that asks.
    pub asks: usize,
    /// The host that serves.
    pub serves: usize,
}

/// A network that a start connects, as all of its hosts are told it.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub struct Wiring {
    /// Its name.
    pub name: String,
    /// Its kind.
    pub kind: String,
    /// Its hosts' names, in its order.
    pub hosts: Vec<String>,
    /// Which of them it connects straight to each other, and through which ports.
    pub joints: Vec<Joint>,
    /// Who asks whom over it, each once, in order. A host that isn't among them only passes on what others say.
    pub talks: Vec<Talk>,
    /// Bytes of the largest message that it carries, if there is one, which its links are held to.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub largest: Option<u64>,
}

impl Wiring {
    /// The networks of `resolved` that some of `legs` go over, in its order, which every host connects them in.
    pub fn of(resolved: &Resolved, legs: impl IntoIterator<Item = Leg>) -> Vec<Self> {
        let legs: Vec<_> = legs.into_iter().collect();
        let wired = resolved.networks().iter().enumerate().map(|(at, network)| {
            let place = |host| network.hosts.iter().position(|&own| own == host);
            let over = |leg: &&Leg| resolved.pairs()[leg.pair].network == at;
            let mut talks: Vec<_> = (legs.iter().filter(over))
                .filter_map(|leg| {
                    let (asks, serves) = (place(leg.from)?, place(leg.to)?);
                    Some(Talk { asks, serves })
                })
                .collect();
            talks.sort_unstable();
            talks.dedup();

            let hosts = &resolved.topology().hosts;
            let mut pairs = resolved.pairs().iter();
            // Its pairs' are its own.
            let of_it = pairs.find(|pair| pair.network == at);
            Self {
                name: network.name.clone(),
                kind: network.kind.clone(),
                hosts: (network.hosts.iter())
                    .map(|&host| hosts[host].name.clone())
                    .collect(),
                joints: network.joints.clone(),
                talks,
                largest: of_it.and_then(|pair| pair.limits.largest),
            }
        });
        wired.filter(|network| !network.talks.is_empty()).collect()
    }
}

/// Another host of a network that this one talks to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Partner {
    /// Its place in the network.
    pub place: usize,
    /// Whether this host asks it, rather than serves it.
    pub asked: bool,
}

/// What this host is in a network that is to be connected.
#[derive(Clone)]
pub struct Member {
    wiring: Arc<Wiring>,
    own: Arc<Host>,
    place: usize,
    meets: Meets,
    until: Instant,
}

impl Member {
    /// The network.
    pub fn wiring(&self) -> &Wiring {
        &self.wiring
    }

    /// This host's place in it.
    pub const fn place(&self) -> usize {
        self.place
    }

    /// The hosts that this one talks to, in the order of the network's talks: none if it only passes on what others say.
    pub fn partners(&self) -> Vec<Partner> {
        let partner = |talk: &Talk| match *talk {
            Talk { asks, serves } if asks == self.place => Some(Partner {
                place: serves,
                asked: true,
            }),
            Talk { asks, serves } if serves == self.place => Some(Partner {
                place: asks,
                asked: false,
            }),
            _ => None,
        };
        self.wiring.talks.iter().filter_map(partner).collect()
    }

    /// This host's port that the network joins it straight to the host at `place` through: none if it doesn't, or uses no ports.
    pub fn port(&self, place: usize) -> Option<&Port> {
        let ports = self.wiring.joints.iter().filter_map(|joint| {
            let own = joint.hosts.iter().position(|&host| host == self.place)?;
            (joint.hosts[1 - own] == place).then_some(&joint.ports.as_ref()?[own])
        });
        self.own.ports.get(ports.into_iter().next()?)
    }

    /// When the network has to be connected by.
    pub const fn until(&self) -> Instant {
        self.until
    }

    /// A connection to the host at `place`, which asks for it by the same `name`. It blocks and has no deadline: whoever reads it sees to
    /// both. Fails by the member's deadline, and once the start is lost.
    pub fn stream(&self, place: usize, name: &str) -> Result<TcpStream> {
        let host = &self.wiring.hosts[place];
        let met = (self.meets).stream(&self.wiring.name, host, name, self.until);
        met.map_err(Error::link_lost)
    }
}

/// What became of a network that was to close.
#[derive(Debug)]
pub enum Closed {
    /// It closed in order.
    InOrder,
    /// It had failed, or failed as it closed. All of it was let go of.
    Failed(Error),
    /// Something of it can't be let go of: a link that is still used, or a call that doesn't return.
    Held,
}

/// What ends a network, from before it is connected. Clones are of one network.
pub trait Control: Clone + Send + Sync + 'static {
    /// Ends it for `why`, whatever state it is in: connecting it fails soon, every wait on its links ends, and its other hosts hear of it if
    /// the transport can tell them. Again, it does nothing.
    fn abort(&self, why: &str);

    /// Why it failed, if it has, without waiting for anything.
    fn lost(&self) -> Option<Error>;

    /// Bytes of this host's memory that it keeps once it is connected, for receiving and sending. By default none that it knows of.
    fn keeps(&self) -> u64 {
        0
    }

    /// Lets go of what is left of it, by `until`, once all of its links have been closed or dropped: in order, with its other hosts, unless it
    /// has failed.
    fn close(&self, until: Instant) -> Closed;
}

/// A kind of network that this program can connect, or a tuple of up to six of them, of which each network has the first of its name.
///
/// A host connects a network once, as its [`Member`] says, and gives up as soon as the `control` that it was given is aborted. It is one
/// thread's, so it may block. What it can't be interrupted in, its [owner](Networks) waits for a little.
#[diagnostic::on_unimplemented(
    message = "`{Self}` isn't a kind of network that can be connected here",
    note = "a transport's kinds are, such as `rheon_transport_jaccl::JacclRouted`, and tuples of them"
)]
pub trait Connects: Kinds + Clone + Send + Sync + 'static {
    /// What it reads of the settings.
    type Settings: Sections + Clone + Send + Sync + 'static;

    /// What ends a network of it.
    type Control: Control;

    /// What is to end the network that `member` is of.
    fn control(&self, member: &Member) -> Self::Control;

    /// Connects this host, which talks to nobody over the network, but passes on what others say until the network closes. It returns once
    /// the network is connected.
    fn forward(
        &self,
        member: &Member,
        settings: &Self::Settings,
        control: &Self::Control,
    ) -> Result<()>;
}

/// A kind of network whose links a device of backend `B` can use, or a tuple of them.
#[diagnostic::on_unimplemented(
    message = "`{Self}` doesn't connect links for the backend `{B}`",
    note = "links whose replies land need a backend that they can land on; `rheon_transport_jaccl::JacclPairCopied` copies on any"
)]
pub trait ConnectsOn<B: Backend>: Connects {
    /// An end of a link.
    type Link: Send + 'static;

    /// Connects this host, and gives a link to each of its [partners](Member::partners), in their order.
    fn connect(
        &self,
        member: &Member,
        settings: &Self::Settings,
        control: &Self::Control,
        backend: &Arc<B>,
    ) -> Result<Vec<Self::Link>>;
}

/// Something of one of two kinds. A link of either is one that an engine asks over and a worker serves over, if both kinds' are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Either<A, B> {
    /// Of the first.
    First(A),
    /// Of the second.
    Second(B),
}

impl<A: Control, B: Control> Control for Either<A, B> {
    fn abort(&self, why: &str) {
        match self {
            Self::First(control) => control.abort(why),
            Self::Second(control) => control.abort(why),
        }
    }

    fn lost(&self) -> Option<Error> {
        match self {
            Self::First(control) => control.lost(),
            Self::Second(control) => control.lost(),
        }
    }

    fn keeps(&self) -> u64 {
        match self {
            Self::First(control) => control.keeps(),
            Self::Second(control) => control.keeps(),
        }
    }

    fn close(&self, until: Instant) -> Closed {
        match self {
            Self::First(control) => control.close(until),
            Self::Second(control) => control.close(until),
        }
    }
}

/// One kind alone, which a longer tuple ends in.
impl<K: Connects + NetworkKind> Connects for (K,) {
    type Settings = K::Settings;
    type Control = K::Control;

    fn control(&self, member: &Member) -> K::Control {
        self.0.control(member)
    }

    fn forward(&self, member: &Member, settings: &K::Settings, control: &K::Control) -> Result<()> {
        self.0.forward(member, settings, control)
    }
}

impl<B: Backend, K: ConnectsOn<B> + NetworkKind> ConnectsOn<B> for (K,) {
    type Link = K::Link;

    fn connect(
        &self,
        member: &Member,
        settings: &K::Settings,
        control: &K::Control,
        backend: &Arc<B>,
    ) -> Result<Vec<K::Link>> {
        self.0.connect(member, settings, control, backend)
    }
}

macro_rules! connects_of {
    ($first:ident, $($rest:ident),+) => {
        /// The first of them, or one of the rest.
        impl<$first: Connects + NetworkKind, $($rest: Connects + NetworkKind),+> Connects for ($first, $($rest),+) {
            type Settings = ($first::Settings, <($($rest,)+) as Connects>::Settings);
            type Control = Either<$first::Control, <($($rest,)+) as Connects>::Control>;

            #[expect(non_snake_case, reason = "a value for each type")]
            fn control(&self, member: &Member) -> Self::Control {
                let ($first, $($rest),+) = self;
                if <$first as Kinds>::known(&member.wiring.kind).is_some() {
                    Either::First($first.control(member))
                } else {
                    Either::Second(($($rest.clone(),)+).control(member))
                }
            }

            #[expect(non_snake_case, reason = "a value for each type")]
            fn forward(&self, member: &Member, settings: &Self::Settings, control: &Self::Control) -> Result<()> {
                let ($first, $($rest),+) = self;
                match control {
                    Either::First(control) => $first.forward(member, &settings.0, control),
                    Either::Second(control) => ($($rest.clone(),)+).forward(member, &settings.1, control),
                }
            }
        }

        impl<Dev, $first, $($rest),+> ConnectsOn<Dev> for ($first, $($rest),+)
        where
            Dev: Backend,
            $first: ConnectsOn<Dev> + NetworkKind,
            $($rest: ConnectsOn<Dev> + NetworkKind),+
        {
            type Link = Either<$first::Link, <($($rest,)+) as ConnectsOn<Dev>>::Link>;

            #[expect(non_snake_case, reason = "a value for each type")]
            fn connect(
                &self,
                member: &Member,
                settings: &Self::Settings,
                control: &Self::Control,
                backend: &Arc<Dev>,
            ) -> Result<Vec<Self::Link>> {
                let ($first, $($rest),+) = self;
                Ok(match control {
                    Either::First(control) => {
                        let links = $first.connect(member, &settings.0, control, backend)?;
                        links.into_iter().map(Either::First).collect()
                    }
                    Either::Second(control) => {
                        let links = ($($rest.clone(),)+).connect(member, &settings.1, control, backend)?;
                        links.into_iter().map(Either::Second).collect()
                    }
                })
            }
        }
    };
}

connects_of!(A, B);
connects_of!(A, B, C);
connects_of!(A, B, C, D);
connects_of!(A, B, C, D, E);
connects_of!(A, B, C, D, E, F);
