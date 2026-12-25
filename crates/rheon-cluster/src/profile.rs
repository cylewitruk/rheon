//! What a cluster's parts cost, by the names its topology gives them. Measuring is to write one; a person does to make hardware up.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::{
    Error, ProfileError, Result,
    description::{Host, Topology},
    hardware::shared_lanes,
    units::{GbitsS, GbytesS, Gflops, Micros},
};

/// Times and rates, any of which may be left out; empty before anything is measured.
#[derive(Clone, Debug, Default, PartialEq, Deserialize, Serialize)]
#[serde(default)]
pub struct Profile {
    /// Each host's.
    pub hosts: BTreeMap<String, HostCosts>,
    /// Each switch's.
    pub switches: BTreeMap<String, LaneCosts>,
    /// Each shared lane's.
    pub lanes: BTreeMap<String, LaneCosts>,
    /// Of each network, its links'.
    pub networks: BTreeMap<String, Vec<LinkCosts>>,
}

/// A host's costs.
#[derive(Clone, Debug, Default, PartialEq, Deserialize, Serialize)]
#[serde(default)]
pub struct HostCosts {
    /// What making a request costs.
    pub pack: Option<PerMessage>,
    /// What forwarding one message costs.
    pub relay: Option<PerMessage>,
    /// Each device's.
    pub devices: BTreeMap<String, DeviceCosts>,
    /// Each controller's.
    pub controllers: BTreeMap<String, LaneCosts>,
    /// Each port's.
    pub ports: BTreeMap<String, PortCosts>,
    /// Each disk's.
    pub disks: BTreeMap<String, DiskCosts>,
}

/// What handling one message costs: a call, and its bytes at a rate.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub struct PerMessage {
    /// The call.
    pub call_us: Micros,
    /// The rate.
    pub gbytes_s: GbytesS,
}

/// A device's costs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(default)]
pub struct DeviceCosts {
    /// What moving bytes between its own memory and the host's costs.
    pub copy: Option<PerMessage>,
    /// What running experts costs.
    pub compute: Option<Compute>,
}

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

/// What several messages share: a controller, a switch, a lane.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(default)]
pub struct LaneCosts {
    /// Its rate, all messages together.
    pub gbits_s: Option<GbitsS>,
}

/// A port's costs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(default)]
pub struct PortCosts {
    /// Its rate: one, or one out and one in.
    pub gbits_s: Option<EachWay<GbitsS>>,
    /// How long what leaves it takes to the next port, beside its bytes.
    pub delay_us: Option<Micros>,
}

/// A disk's costs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(default)]
pub struct DiskCosts {
    /// The rate that its reads share.
    pub gbytes_s: Option<GbytesS>,
    /// How long a read takes before its first byte.
    pub delay_us: Option<Micros>,
    /// Reads it takes at the same time.
    pub at_once: Option<usize>,
}

/// What an exchange over a network's link costs, its transport's own work included.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub struct LinkCosts {
    /// The hosts it is between. A network has these costs once for each two.
    pub between: [String; 2],
    /// The port of each that it was measured through. If they are named, the link has to go through them.
    pub ports: Option<[String; 2]>,
    /// Its rate: one, or one from the first host and one from the second.
    pub gbits_s: Option<EachWay<GbitsS>>,
    /// How long a message takes beside its bytes, in place of its ports' delays: one, or one from each.
    pub delay_us: Option<EachWay<Micros>>,
}

/// One for both ways, or one for each.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(
    untagged,
    expecting = "expected one that is above zero, or two in a list"
)]
pub enum EachWay<T> {
    /// The same both ways.
    Same(T),
    /// One for each way.
    Each([T; 2]),
}

impl<T: Copy> EachWay<T> {
    /// Both.
    pub const fn both(self) -> [T; 2] {
        match self {
            Self::Same(one) => [one; 2],
            Self::Each(two) => two,
        }
    }
}

/// Fails if `profile` names something that isn't there: in `topology`, or among the `switches` and `networks` of its hosts.
pub fn check<'a>(
    profile: &Profile,
    topology: &Topology,
    switches: impl Iterator<Item = &'a str>,
    networks: impl Iterator<Item = &'a &'a str>,
) -> Result<()> {
    let hosts = topology.hosts.iter().map(|host| host.name.as_str());
    known("host", profile.hosts.keys(), hosts)?;
    known("switch", profile.switches.keys(), switches)?;
    known("lane", profile.lanes.keys(), shared_lanes(topology))?;
    known("network", profile.networks.keys(), networks.copied())?;

    for host in &topology.hosts {
        if let Some(costs) = profile.hosts.get(&host.name) {
            costs.check(host).map_err(|source| Error::OfCosts {
                host: host.name.clone(),
                source,
            })?;
        }
    }
    Ok(())
}

/// A rate and a delay each way, if they are known.
pub type LinkBothWays = (Option<[GbitsS; 2]>, Option<[Micros; 2]>);

impl LinkCosts {
    /// From the first host to the second and back; or, if `turned`, the other way round.
    pub fn both_ways(&self, turned: bool) -> LinkBothWays {
        let mut rates = self.gbits_s.map(EachWay::both);
        let mut delays = self.delay_us.map(EachWay::both);
        if turned {
            rates = rates.map(|[there, back]| [back, there]);
            delays = delays.map(|[there, back]| [back, there]);
        }
        (rates, delays)
    }
}

impl HostCosts {
    fn check(&self, host: &Host) -> Result<(), ProfileError> {
        let controllers = host.controllers.iter().map(String::as_str);
        known("device", self.devices.keys(), names(&host.devices))?;
        known("controller", self.controllers.keys(), controllers)?;
        known("port", self.ports.keys(), names(&host.ports))?;
        known("disk", self.disks.keys(), names(&host.disks))
    }
}

fn names<T>(of: &BTreeMap<String, T>) -> impl Iterator<Item = &str> {
    of.keys().map(String::as_str)
}

/// Fails unless each of `named` is one of `there`.
fn known<'n, 't>(
    what: &'static str,
    mut named: impl Iterator<Item = &'n String>,
    there: impl IntoIterator<Item = &'t str>,
) -> Result<(), ProfileError> {
    let there: BTreeSet<_> = there.into_iter().collect();
    match named.find(|name| !there.contains(name.as_str())) {
        Some(name) => Err(ProfileError::Unknown {
            what,
            name: name.clone(),
        }),
        None => Ok(()),
    }
}
