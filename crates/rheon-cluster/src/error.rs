//! Why hosts can't be described, or don't come to anything together.

use std::{error, result};

use crate::description::To;

/// Result with [`Error`] as the default error type.
pub type Result<T, E = Error> = result::Result<T, E>;

/// Hosts, or what they come to, are refused.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// A name is missing or there twice.
    #[error("{0}")]
    Name(#[from] NameError),
    /// A number isn't a cost or a size.
    #[error("{0}")]
    Unit(#[from] UnitError),
    /// A host says too little of itself, or something wrong.
    #[error("{0}")]
    Description(#[from] DescriptionError),
    /// What ports lead to doesn't fit together.
    #[error("{0}")]
    Cable(#[from] CableError),
    /// Links don't come to networks.
    #[error("{0}")]
    Network(#[from] NetworkError),
    /// The profile doesn't fit the hosts.
    #[error("{0}")]
    Profile(#[from] ProfileError),
    /// The transport can't connect such a network.
    #[error("{0}")]
    Kind(#[source] Box<dyn error::Error + Send + Sync>),
    /// A failure of one host.
    #[error("host {host:?}: {source}")]
    OfHost {
        /// Its name.
        host: String,
        /// What is wrong there.
        source: Box<Self>,
    },
    /// A failure of one port of a host.
    #[error("port {port:?}: {source}")]
    OfPort {
        /// Its name.
        port: String,
        /// What is wrong there.
        source: DescriptionError,
    },
    /// A failure of one network.
    #[error("network {network:?}: {source}")]
    OfNetwork {
        /// Its name.
        network: String,
        /// What is wrong there.
        source: Box<Self>,
    },
    /// The profile doesn't fit one host.
    #[error("{source} on host {host:?}")]
    OfCosts {
        /// Its name.
        host: String,
        /// What doesn't fit.
        source: ProfileError,
    },
}

impl Error {
    /// Why a [`NetworkKind`](crate::NetworkKind) can't connect a network, as its transport has it.
    pub fn kind(source: impl error::Error + Send + Sync + 'static) -> Self {
        Self::Kind(Box::new(source))
    }
}

/// A name is missing or there twice.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum NameError {
    /// Two things have one name.
    #[error("two {of} named {name:?}")]
    Shared {
        /// What they are.
        of: &'static str,
        /// The name of both.
        name: String,
    },
    /// Something is named twice.
    #[error("{0:?} is there twice")]
    Repeated(String),
    /// Nothing has this name.
    #[error("no {of} {name:?}")]
    Unknown {
        /// What it would be.
        of: &'static str,
        /// The name.
        name: String,
    },
}

/// A number isn't a cost or a size.
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
pub enum UnitError {
    /// It can't be held.
    #[error("{0} is negative, too large or no number")]
    Range(f64),
    /// Nothing would ever arrive.
    #[error("{0} isn't a rate, which is above zero")]
    Zero(f64),
}

/// A host says too little of itself, or something wrong.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum DescriptionError {
    /// A name is missing or there twice.
    #[error("{0}")]
    Name(#[from] NameError),
    /// A device has no driver.
    #[error("nothing says what drives device {0:?}")]
    Driver(String),
    /// A device has no memory.
    #[error("nothing says whose memory device {0:?} works in")]
    Memory(String),
    /// A written device has no memory.
    #[error(
        "a device says whose memory it works in: memory = \"host\" or \"own\", or own_memory_gib"
    )]
    WrittenMemory,
    /// A written device works in its host's memory, and has some of its own.
    #[error("a device that works in its host's memory has no own_memory_gib")]
    BothMemories,
    /// A disk has no place.
    #[error("nothing says where disk {0:?} is mounted")]
    Unmounted(String),
    /// A port is on what isn't its host's.
    #[error("port {port:?} is on a controller of another host, {controller}")]
    Controller {
        /// The port.
        port: String,
        /// The controller, with its host.
        controller: String,
    },
    /// A port's name would be read as a host's and a port's.
    #[error("it has a dot in its name, which parts a host from its port in {host}.{port}")]
    Dot {
        /// The host.
        host: String,
        /// The port.
        port: String,
    },
    /// An interface has a name that a port has another use for.
    #[error("an interface is called {0:?}, which isn't a name for one")]
    Interface(&'static str),
    /// A driver has an option that a device has another use for.
    #[error("an option of {driver:?} is called {option:?}, as a device's own")]
    DriverOption {
        /// The driver.
        driver: &'static str,
        /// Its option.
        option: &'static str,
    },
    /// A described device is another driver's.
    #[error("device {device:?} is one of {backend:?}, not of {driver:?}")]
    OtherDriver {
        /// The device.
        device: String,
        /// The driver that its description names.
        backend: String,
        /// The one that was to drive it.
        driver: &'static str,
    },
    /// A described device isn't the one that a driver drives, or has an option that the driver doesn't know.
    #[error("device {device:?} has {said}, and what {driver:?} drives hasn't")]
    OtherDevice {
        /// The device.
        device: String,
        /// The driver.
        driver: &'static str,
        /// The option that its description has.
        said: String,
    },
    /// An interface is opened by what an offer has another use for.
    #[error("{interface:?} is opened by {option:?}, which says what it is for")]
    InterfaceOption {
        /// The interface.
        interface: &'static str,
        /// What opens it.
        option: &'static str,
    },
    /// A port offers an interface twice.
    #[error("port {port:?} offers {interface:?} twice")]
    Offered {
        /// The port.
        port: String,
        /// The interface.
        interface: &'static str,
    },
}

/// What ports lead to doesn't fit together. Ports are named with their hosts: `desk.left`.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum CableError {
    /// A switch joins nothing.
    #[error("only {port} leads to switch {switch:?}")]
    Switch {
        /// The one port there.
        port: String,
        /// The switch.
        switch: String,
    },
    /// The host at the other end isn't there.
    #[error("{port} leads to {host}, which isn't here")]
    Host {
        /// The port.
        port: String,
        /// The host that it leads to.
        host: String,
    },
    /// A cable would join a host to itself.
    #[error("{0} leads to its own host")]
    Own(String),
    /// The host at the other end has no such port.
    #[error("{port} leads to {host}.{other}, which {host} doesn't have")]
    Port {
        /// The port.
        port: String,
        /// The host that it leads to.
        host: String,
        /// The port that it leads to there.
        other: String,
    },
    /// The port at the other end leads elsewhere.
    #[error("{port} leads to {other}, but {other} leads to {back}")]
    Disagree {
        /// The port.
        port: String,
        /// The port that it leads to.
        other: String,
        /// What that one leads to.
        back: To,
    },
    /// Nothing at the other end leads back.
    #[error("{port} leads to {host}, but no port of {host} that is left leads back")]
    Unanswered {
        /// The port.
        port: String,
        /// The host that it leads to.
        host: String,
    },
    /// Which ports a cable joins can't be told.
    #[error(
        "several ports of {} and {} lead to the other: {}: say which port each leads to",
        .hosts[0], .hosts[1], .ports.join(", ")
    )]
    Several {
        /// The two hosts.
        hosts: [String; 2],
        /// The ports of both.
        ports: Vec<String>,
    },
    /// Two ports lead to one.
    #[error("both {} and {} lead to {end}", .ports[0], .ports[1])]
    Taken {
        /// The two ports.
        ports: [String; 2],
        /// The port that both lead to.
        end: String,
    },
}

/// Links don't come to networks, or a network to paths.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum NetworkError {
    /// The leader names a kind that the program doesn't have.
    #[error("no kind {kind:?} among those given ({})", .known.join(", "))]
    Kind {
        /// The kind.
        kind: String,
        /// Those that the program has.
        known: Vec<&'static str>,
    },
    /// Links of several kinds are said to be of one network.
    #[error("network {network:?} would be of several kinds, {kinds:?}: say which at its ports")]
    Kinds {
        /// The network.
        network: String,
        /// The kinds.
        kinds: Vec<String>,
    },
    /// The ends of a link are for different networks.
    #[error(
        "{} and {}: of {interface:?} one says {}, and the other {}",
        .ports[0], .ports[1], .says[0], .says[1]
    )]
    Unlike {
        /// The two ports.
        ports: [String; 2],
        /// What both offer.
        interface: String,
        /// What each says of it.
        says: Box<[String; 2]>,
    },
    /// The ends of a link agree on what can't be connected.
    #[error(
        "{} and {}: of {interface:?} both say {says}, which the leader and both hosts have no kind to connect with",
        .ports[0], .ports[1]
    )]
    Unconnectable {
        /// The two ports.
        ports: [String; 2],
        /// What both offer.
        interface: String,
        /// What both say of it.
        says: String,
    },
    /// No kind fits a cable.
    #[error(
        "{} and {} have no kind of network in common that uses what both offer, of the leader's {kinds:?}",
        .ports[0], .ports[1]
    )]
    Cable {
        /// The ports that it joins.
        ports: [String; 2],
        /// The leader's kinds.
        kinds: Vec<String>,
    },
    /// No kind fits a port and any other at its switch.
    #[error(
        "no other port at switch {switch:?} can be linked to {port} by one of the leader's kinds, {kinds:?}{says}"
    )]
    Switch {
        /// The switch.
        switch: String,
        /// The port.
        port: String,
        /// The leader's kinds.
        kinds: Vec<String>,
        /// What the ports there say that they are for, if any does.
        says: String,
    },
    /// Two links of one network join the same hosts.
    #[error(
        "it joins {:?} and {:?} twice, by {:?} and {:?}: a second link is for another network",
        .hosts[0], .hosts[1], .ports[0], .ports[1]
    )]
    Joined {
        /// The hosts.
        hosts: [String; 2],
        /// The ports of each link.
        ports: Box<[[String; 2]; 2]>,
    },
    /// Two hosts of a network can't talk.
    #[error("nothing on it leads from {from:?} to {to:?} and back")]
    Apart {
        /// One host.
        from: String,
        /// The other.
        to: String,
    },
    /// [`Kinds`](crate::Kinds) know a kind, but not its paths.
    #[error("its kind {0:?} is known, but gives no paths")]
    NoPaths(String),
    /// A kind's paths aren't from each host to each.
    #[error("its kind {kind:?} doesn't give a path or none from each of its {hosts} hosts to each")]
    Paths {
        /// The kind.
        kind: String,
        /// How many hosts the network has.
        hosts: usize,
    },
}

/// The profile tells of what isn't there, or of something twice.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ProfileError {
    /// Nothing has this name.
    #[error("the profile's {what} {name:?} isn't there")]
    Unknown {
        /// What it would be.
        what: &'static str,
        /// The name.
        name: String,
    },
    /// No link joins these hosts.
    #[error("the profile has a link of {:?} and {:?}, which isn't there", .0[0], .0[1])]
    Link([String; 2]),
    /// The link of these hosts is there twice.
    #[error("the profile has the link of {:?} and {:?} twice", .0[0], .0[1])]
    Repeated([String; 2]),
    /// The link of two hosts goes through other ports.
    #[error(
        "the profile has the link of {:?} and {:?} by ports {ports:?}, which it doesn't go through",
        .hosts[0], .hosts[1]
    )]
    Ports {
        /// The hosts.
        hosts: [String; 2],
        /// The ports that the profile has.
        ports: [String; 2],
    },
}
