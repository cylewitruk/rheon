//! How networks that `jaccl-rs` connects are described: what it finds at a port, and its kinds of network.

use std::net::Ipv4Addr;

use rheon_topology::{
    Error, Forms, Limits, Map, NetworkInterface, NetworkKind, Paths, Result, Value, Wires,
};

use crate::{LARGEST, UNDER_WAY};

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

/// Hosts of a graph of cables, all over one routed set ([`Routed`](crate::Routed)). A message takes the fewest cables, through the hosts
/// between, whatever their speeds; of equal ways, `jaccl-rs` takes one by its ranks' numbers, which are the order of the network's hosts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct JacclRouted;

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
/// memory where its backend can take them so.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct JacclPair;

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
