//! How networks that `jaccl-rs` connects are described: what it finds at a port, and its kinds of network.

use std::net::Ipv4Addr;

use rheon_cluster::{
    Error, Forms, Limits, Map, NetworkInterface, NetworkKind, Paths, Result, Value, Wires,
    description::Port,
};

use crate::{JacclRouted, LARGEST, Slots, UNDER_WAY, cut_into_slots};

/// What a link has room for whatever its messages' sizes. A pair's small channel has as much again, for what fits it.
const LIMITS: Limits = Limits {
    under_way: Some(UNDER_WAY),
    largest: Some(LARGEST as u64),
};

/// RDMA over Thunderbolt, at a port. Its data uses no IP; what sets a network up does, and that may be over other cables.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rdma {
    device: String,
    gid: Option<Ipv4Addr>,
}

impl Rdma {
    /// The RDMA device of this port on macOS, such as `rdma_en5`.
    pub fn device(device: impl Into<String>) -> Self {
        Self {
            device: device.into(),
            gid: None,
        }
    }

    /// The service node of this port on Linux, such as `/dev/tbuc-0-1.1`. `gid` stands for this end towards the other, which takes an
    /// address of this form for it.
    pub fn linux(node: impl Into<String>, gid: Ipv4Addr) -> Self {
        Self {
            device: node.into(),
            gid: Some(gid),
        }
    }
}

/// What a description says opens a port for RDMA doesn't.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum RdmaError {
    /// It names no device.
    #[error("rdma says which `device` it is, by its name")]
    Device,
    /// Its GID isn't an address.
    #[error("rdma has a `gid`, {0}, that isn't an IPv4 address")]
    Gid(Value),
    /// It says something that nothing reads.
    #[error("nothing reads rdma.{0}")]
    Unread(String),
}

impl Rdma {
    /// That which `open` opens, as a description has it. Fails if that says something else too.
    pub fn read(open: &Map<String, Value>) -> Result<Self, RdmaError> {
        let unread = open
            .keys()
            .find(|key| !["device", "gid"].contains(&key.as_str()));
        if let Some(key) = unread {
            return Err(RdmaError::Unread(key.clone()));
        }
        let device = open.get("device").and_then(Value::as_str);
        let device = device.ok_or(RdmaError::Device)?;
        let Some(gid) = open.get("gid") else {
            return Ok(Self::device(device));
        };
        let address = gid.as_str().and_then(|gid| gid.parse().ok());
        let address = address.ok_or_else(|| RdmaError::Gid(gid.clone()))?;
        Ok(Self::linux(device, address))
    }
}

/// The device that `port` offers for RDMA, as `jaccl-rs` opens it: on Linux with this end's address after it.
pub fn device_at(port: &Port) -> Option<String> {
    let open = &port.offers.get(Rdma::NAME)?.open;
    let device = open.get("device")?.as_str()?;
    let gid = open.get("gid").and_then(Value::as_str);
    Some(gid.map_or_else(|| device.to_owned(), |gid| format!("{device}@{gid}")))
}

impl NetworkInterface for Rdma {
    const NAME: &'static str = "rdma";

    /// The device, by the last part of its path: `rdma_en5`, and `tbuc-0-1_1` for `/dev/tbuc-0-1.1`, as a port's name has no dots.
    fn label(&self) -> String {
        let last = self.device.rsplit('/').next();
        last.unwrap_or(&self.device).replace('.', "_")
    }

    fn open(self) -> Map<String, Value> {
        let mut open = Map::from_iter([("device".to_owned(), self.device.into())]);
        if let Some(gid) = self.gid {
            open.insert("gid".into(), gid.to_string().into());
        }
        open
    }
}

impl NetworkKind for JacclRouted {
    const NAME: &'static str = "jaccl-routed";

    const FORMS: Forms = Forms::Together;

    type Interface = Rdma;

    fn paths(wires: &Wires<'_>) -> Result<Paths> {
        Ok(Paths {
            limits: LIMITS,
            between: wires.from_each(|from| wires.fewest_hops(from)),
        })
    }
}

/// A pair of more or fewer hosts than two.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("a pair of {0} hosts")]
pub struct PairError(pub usize);

/// Two hosts and the cable between them, over a link of their own ([`Link`](crate::Link)), whose replies land in the asking device's
/// memory. A device whose backend can't take them so has [`JacclPairCopied`]. The pair's first host says for both how its channels are cut.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct JacclPair {
    slots: Slots,
}

impl JacclPair {
    /// Tuned in no way.
    pub fn new() -> Self {
        Self::default()
    }
}

impl NetworkKind for JacclPair {
    const NAME: &'static str = "jaccl-pair";

    const FORMS: Forms = Forms::Each;

    type Interface = Rdma;

    fn paths(wires: &Wires<'_>) -> Result<Paths> {
        let count = wires.hosts().len();
        if count != 2 {
            return Err(Error::kind(PairError(count)));
        }
        Ok(Paths {
            limits: LIMITS,
            between: wires.from_each(|from| wires.straight(from)),
        })
    }
}

/// As [`JacclPair`], whose replies this host copies, on any backend. The other end may be either.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct JacclPairCopied {
    slots: Slots,
}

impl JacclPairCopied {
    /// Tuned in no way.
    pub fn new() -> Self {
        Self::default()
    }
}

cut_into_slots!(JacclPair, JacclPairCopied);

impl NetworkKind for JacclPairCopied {
    const NAME: &'static str = JacclPair::NAME;

    const FORMS: Forms = JacclPair::FORMS;

    type Interface = Rdma;

    fn paths(wires: &Wires<'_>) -> Result<Paths> {
        JacclPair::paths(wires)
    }
}
