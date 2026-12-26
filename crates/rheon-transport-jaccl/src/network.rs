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

/// The device that `port` offers for RDMA, as `jaccl-rs` opens it: on Linux with this end's address after it.
pub fn device_at(port: &Port) -> Option<String> {
    let open = &port.offers.get(Rdma::NAME)?.open;
    let device = open.get("device")?.as_str()?;
    let gid = open.get("gid").and_then(Value::as_str);
    Some(gid.map_or_else(|| device.to_owned(), |gid| format!("{device}@{gid}")))
}

impl NetworkInterface for Rdma {
    const NAME: &'static str = "rdma";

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
