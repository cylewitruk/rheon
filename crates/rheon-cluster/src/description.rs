//! Hosts in plain data, each as it describes itself: what is in it, and what its ports lead to. What any of it costs is a
//! [`Profile`](crate::Profile)'s.
//!
//! A host's description is a document of its own, each key a field of its name. It is the same in a file, in what a host tells another,
//! and in a plan for hosts that nobody has.

use std::{
    collections::BTreeMap,
    fmt,
    path::{Path, PathBuf},
};

use serde::{
    Deserialize, Deserializer, Serialize,
    de::{self, MapAccess, Visitor, value::MapAccessDeserializer},
};
use serde_json::{Map, Value};

use crate::{DescriptionError, NameError, names, network::Kinds, units::Gib};

/// Hosts, the leader's first. How they are connected follows from what each says ([`resolve`](Topology::resolve)), whatever order the
/// others come in.
#[derive(Clone, Debug, Default, PartialEq, Deserialize, Serialize)]
pub struct Topology {
    /// The hosts.
    pub hosts: Vec<Host>,
}

/// What a host says of itself.
#[derive(Clone, Debug, Default, PartialEq, Deserialize, Serialize)]
pub struct Host {
    /// Its name.
    pub name: String,
    /// The kinds of network that it can connect, by their names ([`NetworkKind`](crate::NetworkKind)). The leader's come in the order in
    /// which it prefers them.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub networks: Vec<String>,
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
    /// The same host, whose program can connect the kinds `K`: those that it says, in its order, or all of them in theirs if it says none.
    /// Fails if it says one that isn't among them, or one twice.
    pub fn connecting<K: Kinds>(mut self) -> Result<Self, NameError> {
        if self.networks.is_empty() {
            self.networks = K::names().into_iter().map(str::to_owned).collect();
        } else {
            names::found("kind of network", &self.networks, |kind| K::known(kind))?;
        }
        Ok(self)
    }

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
    type Error = DescriptionError;

    fn try_from(written: Written) -> Result<Self, DescriptionError> {
        let memory = match (written.memory, written.own_memory_gib) {
            (Some(Whose::Host), None) => Memory::Host,
            (Some(Whose::Host), Some(_)) => {
                return Err(DescriptionError::BothMemories);
            }
            (Some(Whose::Own) | None, Some(size)) => Memory::Own(Some(size)),
            (Some(Whose::Own), None) => Memory::Own(None),
            (None, None) => {
                return Err(DescriptionError::WrittenMemory);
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
    /// What its cable leads to. One that doesn't say leads nowhere, unless another host's port says that it leads here.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub to: Option<To>,
    /// The interfaces that transports find there: every key that isn't one of the above.
    #[serde(flatten)]
    pub offers: BTreeMap<String, Offer>,
}

/// An interface at a port.
#[derive(Clone, Debug, Default, PartialEq, Deserialize, Serialize)]
pub struct Offer {
    /// The network that it is for, where that isn't left to be found. Both ends of a cable say the same.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub network: Option<String>,
    /// The kind of that network, where the first that both hosts can connect isn't meant. Both ends of a cable say the same.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
    /// What opens it, such as an RDMA device or an address: every key that isn't one of the above. Its transport reads it.
    #[serde(flatten)]
    pub open: Map<String, Value>,
}

/// What a port leads to: a host by its name, `"tower"`; a port of one, `{ host = "tower", port = "left" }`; or a switch,
/// `{ switch = "lan" }`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(untagged)]
pub enum To {
    /// Another host, at the port that leads back.
    Host(String),
    /// A port of another host.
    Port {
        /// The host.
        host: String,
        /// Its port.
        port: String,
    },
    /// A switch, which joins all that lead to it.
    Switch {
        /// Its name.
        switch: String,
    },
}

impl To {
    /// The host that it is or that it is at, if it isn't a switch.
    pub fn host(&self) -> Option<&str> {
        match self {
            Self::Host(host) | Self::Port { host, .. } => Some(host),
            Self::Switch { .. } => None,
        }
    }
}

/// Read by what it is, not by trying each, so that a key that nothing reads is told of.
impl<'de> Deserialize<'de> for To {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_any(ReadsTo)
    }
}

struct ReadsTo;

impl<'de> Visitor<'de> for ReadsTo {
    type Value = To;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a host's name, { host, port } or { switch }")
    }

    fn visit_str<E: de::Error>(self, host: &str) -> Result<To, E> {
        Ok(To::Host(host.to_owned()))
    }

    fn visit_map<A: MapAccess<'de>>(self, keys: A) -> Result<To, A::Error> {
        #[derive(Deserialize)]
        struct Keys {
            host: Option<String>,
            port: Option<String>,
            switch: Option<String>,
        }

        let keys = Keys::deserialize(MapAccessDeserializer::new(keys))?;
        match (keys.host, keys.port, keys.switch) {
            (Some(host), Some(port), None) => Ok(To::Port { host, port }),
            (None, None, Some(switch)) => Ok(To::Switch { switch }),
            _ => Err(de::Error::custom(
                "a port leads to a host's name, { host, port } or { switch }",
            )),
        }
    }
}

impl fmt::Display for To {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Host(host) => f.write_str(host),
            Self::Port { host, port } => write!(f, "{host}.{port}"),
            Self::Switch { switch } => write!(f, "switch {switch}"),
        }
    }
}
