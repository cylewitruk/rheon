//! What a user describes, in a file or in code: hosts, the ranks on them, groups of ranks, the networks between them, what each costs,
//! and who does what. A cost may be left out.
//!
//! Each key of a file is a field of the same name. What has a name is made with it, and with what else it can't be without; a method
//! sets each other key. What is only costs is written out.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::units::{GbitsS, GbytesS, Gflops, Gib, Micros};

/// The methods that set a type's fields: `one` sets a field, `all` adds names to a list, `each` adds one part to a list, and `table`
/// adds keys to a table.
macro_rules! setters {
    ($of:ident { $($form:ident $($rest:ident)*: $part:ty = $doc:literal,)+ }) => {
        impl $of {
            $(setters!(@$form $($rest)*: $part = $doc);)+
        }
    };
    (@one $field:ident: $part:ty = $doc:literal) => {
        #[doc = $doc]
        #[must_use]
        pub fn $field(mut self, $field: impl Into<$part>) -> Self {
            self.$field = Some($field.into());
            self
        }
    };
    (@all $field:ident: $part:ty = $doc:literal) => {
        #[doc = $doc]
        #[must_use]
        pub fn $field(mut self, $field: impl IntoIterator<Item = impl Into<$part>>) -> Self {
            self.$field.extend($field.into_iter().map(Into::into));
            self
        }
    };
    (@each $field:ident $one:ident: $part:ty = $doc:literal) => {
        #[doc = $doc]
        #[must_use]
        pub fn $one(mut self, $one: $part) -> Self {
            self.$field.push($one);
            self
        }
    };
    (@table $field:ident: $part:ty = $doc:literal) => {
        #[doc = $doc]
        #[must_use]
        pub fn $field(
            mut self,
            $field: impl IntoIterator<Item = (impl Into<String>, impl Into<$part>)>,
        ) -> Self {
            let keys = $field.into_iter().map(|(key, value)| (key.into(), value.into()));
            self.$field.extend(keys);
            self
        }
    };
}

/// Hosts, ranks, groups, networks and roles. Read it from settings' [`Layers`](rheon_settings::Layers) or put it together, then
/// [`resolve`](Topology::resolve) it. Lists keep their order, which settles ties.
#[derive(Clone, Debug, Default, PartialEq, Deserialize, Serialize)]
pub struct Topology {
    /// The hosts.
    pub hosts: Vec<Host>,
    /// The ranks on them.
    pub ranks: Vec<Rank>,
    /// Ranks that act as one.
    #[serde(default)]
    pub groups: Vec<Group>,
    /// The networks between ranks.
    #[serde(default)]
    pub networks: Vec<Network>,
    /// Lanes that several links share.
    #[serde(default)]
    pub lanes: Vec<SharedLane>,
    /// What is done, by whom.
    pub roles: Vec<Role>,
}

impl Topology {
    /// One of nothing yet.
    pub fn new() -> Self {
        Self::default()
    }
}

setters!(Topology {
    each hosts host: Host = "Adds a host.",
    each ranks rank: Rank = "Adds a rank.",
    each groups group: Group = "Adds a group.",
    each networks network: Network = "Adds a network.",
    each lanes lane: SharedLane = "Adds a lane that links share.",
    each roles role: Role = "Adds a role.",
});

/// A host.
#[derive(Clone, Debug, Default, PartialEq, Deserialize, Serialize)]
pub struct Host {
    /// Its name.
    pub name: String,
    /// Its memory.
    pub memory_gib: Option<Gib>,
    /// What forwarding one message costs.
    pub relay: Option<Work>,
    /// What computes there.
    #[serde(default)]
    pub devices: Vec<Device>,
    /// Its disks.
    #[serde(default)]
    pub disks: Vec<Disk>,
}

impl Host {
    /// The host `name`.
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            ..Self::default()
        }
    }
}

setters!(Host {
    one memory_gib: Gib = "Its memory.",
    one relay: Work = "What forwarding one message costs.",
    each devices device: Device = "Adds a device.",
    each disks disk: Disk = "Adds a disk.",
});

/// Work with one message: a call, and its bytes at a rate.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub struct Work {
    /// The call.
    pub call_us: Micros,
    /// The rate.
    pub gbytes_s: GbytesS,
}

/// A device that computes: a GPU, or a host's cores.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
pub struct Device {
    /// Its name, on its host.
    pub name: String,
    /// What drives it, as a backend names itself.
    pub backend: String,
    /// The memory it works in.
    pub memory: Memory,
    /// How large that is, if it is its own.
    pub memory_gib: Option<Gib>,
    /// What moving bytes between its own memory and the host's costs.
    pub copy: Option<Work>,
    /// What running experts costs.
    pub compute: Option<Compute>,
    /// What opens it, for its backend: which of several it is.
    #[serde(default)]
    pub open: Map<String, Value>,
}

/// The memory that a device works in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Memory {
    /// Its host's, shared with what else is there.
    Host,
    /// Its own.
    Own,
}

impl Device {
    /// The device `name`, driven by `backend`, which works in its host's memory.
    pub fn in_host_memory(name: impl Into<String>, backend: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            backend: backend.into(),
            memory: Memory::Host,
            memory_gib: None,
            copy: None,
            compute: None,
            open: Map::new(),
        }
    }

    /// The device `name`, driven by `backend`, which has memory of its own.
    pub fn with_own_memory(name: impl Into<String>, backend: impl Into<String>) -> Self {
        Self {
            memory: Memory::Own,
            ..Self::in_host_memory(name, backend)
        }
    }
}

setters!(Device {
    one memory_gib: Gib = "How large its own memory is.",
    one copy: Work = "What moving bytes between its own memory and the host's costs.",
    one compute: Compute = "What running experts costs.",
    table open: Value = "Adds to what opens it, for its backend.",
});

/// What experts take: a call for a request, their weights once at the memory's rate, their rows at the rate of the device's arithmetic.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub struct Compute {
    /// The call.
    pub call_us: Micros,
    /// The memory's rate.
    pub gbytes_s: GbytesS,
    /// Multiply-adds.
    pub gflops: Gflops,
}

/// A disk.
#[derive(Clone, Debug, Default, PartialEq, Deserialize, Serialize)]
pub struct Disk {
    /// Its name, on its host.
    pub name: String,
    /// The rate that its reads share.
    pub gbytes_s: Option<GbytesS>,
    /// How long a read takes before its first byte.
    pub delay_us: Option<Micros>,
    /// Reads it takes at the same time.
    pub at_once: Option<usize>,
}

impl Disk {
    /// The disk `name`.
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            ..Self::default()
        }
    }
}

setters!(Disk {
    one gbytes_s: GbytesS = "The rate that its reads share.",
    one delay_us: Micros = "How long a read takes before its first byte.",
    one at_once: usize = "Reads it takes at the same time.",
});

/// A process on a host.
#[derive(Clone, Debug, Default, PartialEq, Deserialize, Serialize)]
pub struct Rank {
    /// Its name.
    pub name: String,
    /// Its host.
    pub host: String,
    /// The devices it uses. If none is named, the one its engine is built with, which isn't described.
    #[serde(default)]
    pub uses: Vec<String>,
    /// The disks its experts are on.
    #[serde(default)]
    pub reads: Vec<String>,
    /// A file of the experts it holds, for a plan made without asking it; every one, if there is none.
    pub holds: Option<PathBuf>,
    /// What making a request costs.
    pub pack: Option<Work>,
    /// Its settings: a layer over its model's preset and under the command line's.
    #[serde(default)]
    pub settings: Map<String, Value>,
}

impl Rank {
    /// The rank `name`.
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            ..Self::default()
        }
    }

    /// Its host.
    #[must_use]
    pub fn host(mut self, host: impl Into<String>) -> Self {
        self.host = host.into();
        self
    }
}

setters!(Rank {
    all uses: String = "Adds devices that it uses.",
    all reads: String = "Adds disks that its experts are on.",
    one holds: PathBuf = "A file of the experts it holds.",
    one pack: Work = "What making a request costs.",
    table settings: Value = "Adds to its settings.",
});

/// Ranks that act as one. A whole request to the group goes to the first, and one of the group's comes from it. How they share the
/// work, and what they send each other for it, is up to what splits it.
#[derive(Clone, Debug, Default, PartialEq, Deserialize, Serialize)]
pub struct Group {
    /// Its name, which no rank has.
    pub name: String,
    /// The ranks, in order.
    pub ranks: Vec<String>,
    /// How they share work, as what splits it names itself.
    pub split: String,
    /// Settings for that: unequal shares.
    #[serde(default)]
    pub settings: Map<String, Value>,
}

impl Group {
    /// The group `name`, whose ranks share work as `split` says.
    pub fn new(name: impl Into<String>, split: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            split: split.into(),
            ..Self::default()
        }
    }
}

setters!(Group {
    all ranks: String = "Adds ranks, in order.",
    table settings: Value = "Adds to the settings for what splits its work.",
});

/// Ranks that reach each other by one transport. They are joined by `links`, or each to all by `ports`; without either, each to
/// all at rates that aren't said.
#[derive(Clone, Debug, Default, PartialEq, Deserialize, Serialize)]
pub struct Network {
    /// Its name.
    pub name: String,
    /// The kind of network it is, as a transport names it ([`Kind`](crate::Kind)).
    pub kind: String,
    /// The ranks on it, in its transport's order.
    pub ranks: Vec<String>,
    /// Its links.
    #[serde(default)]
    pub links: Vec<Link>,
    /// Each rank's own way in and way out, as at a switch.
    pub ports: Option<Ports>,
    /// How long a message takes from one rank to the next beside its bytes, for links that don't say.
    pub delay_us: Option<Micros>,
    /// What connects it, for its transport: addresses, devices.
    #[serde(default)]
    pub connect: Map<String, Value>,
}

impl Network {
    /// The network `name`, of kind `kind`.
    pub fn new(name: impl Into<String>, kind: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            kind: kind.into(),
            ..Self::default()
        }
    }
}

setters!(Network {
    all ranks: String = "Adds ranks, in its transport's order.",
    each links link: Link = "Adds a link.",
    one ports: Ports = "Each rank's own way in and way out.",
    one delay_us: Micros = "How long a message takes beside its bytes, for links that don't say.",
    table connect: Value = "Adds to what connects it, for its transport.",
});

/// A link between two ranks: a lane each way.
#[derive(Clone, Debug, Default, PartialEq, Deserialize, Serialize)]
pub struct Link {
    /// The ranks at its ends.
    pub between: [String; 2],
    /// Its rate.
    pub gbits_s: Option<Rates>,
    /// How long a message takes beside its bytes.
    pub delay_us: Option<Micros>,
    /// Lanes that its messages, either way, use at the same time.
    #[serde(default)]
    pub through: Vec<String>,
}

impl Link {
    /// The link between ranks `a` and `b`.
    pub fn between(a: impl Into<String>, b: impl Into<String>) -> Self {
        Self {
            between: [a.into(), b.into()],
            ..Self::default()
        }
    }
}

setters!(Link {
    one gbits_s: Rates = "Its rate: one, or one from the first rank and one from the second.",
    one delay_us: Micros = "How long a message takes beside its bytes.",
    all through: String = "Adds lanes that its messages use at the same time.",
});

/// A lane out and a lane in for each rank of a network, for all its peers together.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub struct Ports {
    /// Their rate: one, or one out and one in.
    pub gbits_s: Option<Rates>,
}

impl<R: Into<Rates>> From<R> for Ports {
    fn from(rates: R) -> Self {
        Self {
            gbits_s: Some(rates.into()),
        }
    }
}

/// A rate each way.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(untagged, expecting = "expected a rate above zero, or two in a list")]
pub enum Rates {
    /// The same both ways.
    Same(GbitsS),
    /// One for each way.
    Each([GbitsS; 2]),
}

impl Rates {
    /// Both.
    pub const fn each(self) -> [GbitsS; 2] {
        match self {
            Self::Same(rate) => [rate; 2],
            Self::Each(rates) => rates,
        }
    }
}

impl From<GbitsS> for Rates {
    fn from(rate: GbitsS) -> Self {
        Self::Same(rate)
    }
}

impl From<[GbitsS; 2]> for Rates {
    fn from(rates: [GbitsS; 2]) -> Self {
        Self::Each(rates)
    }
}

/// A lane that links name in `through`: a controller, a card, an uplink.
#[derive(Clone, Debug, Default, PartialEq, Deserialize, Serialize)]
pub struct SharedLane {
    /// Its name.
    pub name: String,
    /// Its rate.
    pub gbits_s: Option<GbitsS>,
}

impl SharedLane {
    /// The lane `name`.
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            gbits_s: None,
        }
    }
}

setters!(SharedLane {
    one gbits_s: GbitsS = "Its rate.",
});

/// Something that is done, and by whom. Which part of it each does isn't said here.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
pub struct Role {
    /// Its name.
    pub name: String,
    /// What is done, as what does it names itself: `model`, `experts`.
    pub runs: String,
    /// The ranks and groups that do it, which their places here number.
    pub on: Vec<String>,
    /// The roles whose work needs this one's before it can go on. One that none asks is where work starts.
    #[serde(default)]
    pub asked_by: Vec<String>,
    /// KiB of a usual request, and of a usual reply: the ways to those that do it are priced for them.
    #[serde(default = "message_kib")]
    pub message_kib: u32,
    /// Settings for what does it.
    #[serde(default)]
    pub settings: Map<String, Value>,
}

/// One decoded row's request or reply is about this.
const fn message_kib() -> u32 {
    16
}

impl Role {
    /// The role `name`, which does what `runs` says.
    pub fn new(name: impl Into<String>, runs: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            runs: runs.into(),
            on: Vec::new(),
            asked_by: Vec::new(),
            message_kib: message_kib(),
            settings: Map::new(),
        }
    }

    /// KiB of a usual request, and of a usual reply.
    #[must_use]
    pub const fn message_kib(mut self, message_kib: u32) -> Self {
        self.message_kib = message_kib;
        self
    }
}

setters!(Role {
    all on: String = "Adds ranks and groups that do it.",
    all asked_by: String = "Adds roles that ask for it.",
    table settings: Value = "Adds to the settings for what does it.",
});
