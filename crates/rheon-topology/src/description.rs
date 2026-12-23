//! A cluster in plain data: what each host says of itself, and how they are connected. What any of it costs is a
//! [`Profile`](crate::Profile)'s.
//!
//! A file says it, each key a field of its name, or a [`Cluster`](crate::Cluster) does in code. A host's own description is a document of
//! its own: it is the same in a file of that host's, in what it tells another, and in a plan for hosts that nobody has.

use std::{
    collections::BTreeMap,
    fmt,
    path::{Path, PathBuf},
};

use rheon_settings::Error;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::units::Gib;

/// Hosts, and how they are connected. Lists keep their order, which settles ties. [`resolve`](Topology::resolve) finds its names.
#[derive(Clone, Debug, Default, PartialEq, Deserialize, Serialize)]
pub struct Topology {
    /// The hosts.
    pub hosts: Vec<Host>,
    /// The switches that cables are plugged into.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub switches: Vec<String>,
    /// The cables, by name.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub cables: BTreeMap<String, Cable>,
    /// What connects hosts, over the cables or without.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub networks: Vec<Network>,
}

/// What a host says of itself.
#[derive(Clone, Debug, Default, PartialEq, Deserialize, Serialize)]
pub struct Host {
    /// Its name.
    pub name: String,
    /// The memory that may be used, for every device that works in it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory_gib: Option<Gib>,
    /// What computes there, by name.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub devices: BTreeMap<String, Device>,
    /// What several of its ports share.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub controllers: Vec<String>,
    /// Where cables can be plugged in, by name.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub ports: BTreeMap<String, Port>,
    /// Its disks, by name: where each is mounted.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub disks: BTreeMap<String, PathBuf>,
}

impl Host {
    /// The disk that `path` is on: the one mounted at the longest place that `path` is under. None if it is under none.
    pub fn disk_of(&self, path: impl AsRef<Path>) -> Option<&str> {
        let path = path.as_ref();
        let under = self.disks.iter().filter(|(_, at)| path.starts_with(at));
        let deepest = under.max_by_key(|(_, at)| at.components().count());
        deepest.map(|(name, _)| name.as_str())
    }
}

/// A device that computes: a GPU, or a host's cores.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(try_from = "Written", into = "Written")]
pub struct Device {
    /// What drives it, as its [`Driver`](crate::Driver) is named.
    pub backend: String,
    /// The memory it works in.
    pub memory: Memory,
    /// What tells the driver which device it is, such as an ordinal: every key that isn't one of the above. Whoever opens the device
    /// reads them, and tells which it doesn't know.
    pub options: Map<String, Value>,
}

/// The memory that a device works in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Memory {
    /// Its host's, shared with what else is there.
    Host,
    /// Its own, and how much of it may be used, if that is said.
    Own(Option<Gib>),
}

/// A device as it is written: its options beside the rest, and memory of its own by its size where that is known.
#[derive(Deserialize, Serialize)]
struct Written {
    backend: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    memory: Option<Whose>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    own_memory_gib: Option<Gib>,
    #[serde(flatten)]
    options: Map<String, Value>,
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
enum Whose {
    Host,
    Own,
}

impl TryFrom<Written> for Device {
    type Error = Error;

    fn try_from(written: Written) -> Result<Self, Error> {
        let memory = match (written.memory, written.own_memory_gib) {
            (Some(Whose::Host), None) => Memory::Host,
            (Some(Whose::Host), Some(_)) => {
                return Err(Error::new(
                    "a device that works in its host's memory has no own_memory_gib",
                ));
            }
            (Some(Whose::Own) | None, Some(size)) => Memory::Own(Some(size)),
            (Some(Whose::Own), None) => Memory::Own(None),
            (None, None) => {
                return Err(Error::new(
                    "a device says whose memory it works in: memory = \"host\" or \"own\", or own_memory_gib",
                ));
            }
        };
        Ok(Self {
            backend: written.backend,
            memory,
            options: written.options,
        })
    }
}

impl From<Device> for Written {
    fn from(device: Device) -> Self {
        let (memory, own_memory_gib) = match device.memory {
            Memory::Host => (Some(Whose::Host), None),
            Memory::Own(None) => (Some(Whose::Own), None),
            Memory::Own(size) => (None, size),
        };
        Self {
            backend: device.backend,
            memory,
            own_memory_gib,
            options: device.options,
        }
    }
}

/// A port of a host.
#[derive(Clone, Debug, Default, PartialEq, Deserialize, Serialize)]
pub struct Port {
    /// The controller it is on, if others are too.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub controller: Option<String>,
    /// Lanes that what goes through it uses too, wherever else they are used: a dock, an uplink.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub through: Vec<String>,
    /// The interfaces that transports find there, each with what opens it, such as an RDMA device or an address: every key that isn't one
    /// of the above. A transport reads its own.
    #[serde(flatten)]
    pub offers: BTreeMap<String, Map<String, Value>>,
}

/// A host's port, written `host.port`.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct PortOf {
    /// The host.
    pub host: String,
    /// Its port.
    pub port: String,
}

impl fmt::Display for PortOf {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}", self.host, self.port)
    }
}

/// What a cable is plugged into. A port is written with a dot, a switch without.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Deserialize, Serialize)]
#[serde(from = "String", into = "String")]
pub enum End {
    /// A host's port.
    Port(PortOf),
    /// A switch.
    Switch(String),
}

impl From<String> for End {
    fn from(written: String) -> Self {
        // A host's name may have dots of its own.
        match written.rsplit_once('.') {
            Some((host, port)) => Self::Port(PortOf {
                host: host.into(),
                port: port.into(),
            }),
            None => Self::Switch(written),
        }
    }
}

impl From<End> for String {
    fn from(end: End) -> Self {
        end.to_string()
    }
}

impl fmt::Display for End {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Port(port) => port.fmt(f),
            Self::Switch(switch) => switch.fmt(f),
        }
    }
}

/// A cable, by what it joins: two ports, or a port and a switch. Cables into one switch join each other.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub struct Cable(pub [End; 2]);

/// Hosts that one transport connects. They are numbered in the order they are first given here.
#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
pub struct Network {
    /// Its name. Without one it is its kind's, and its number among the networks of that kind from the second on: `direct`, `direct-2`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// The kind of network it is, as a transport names it ([`NetworkKind`](crate::NetworkKind)).
    pub kind: String,
    /// The cables it runs over, if its kind uses ports.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub over: Vec<String>,
    /// The hosts it connects, each to each, if its kind uses no ports.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub among: Vec<String>,
}
