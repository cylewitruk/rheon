//! The kinds of network that `jaccl-rs` connects, as a topology describes them.

use rheon_topology::{Direct, Error, Kind, Limits, Network, Paths, Result, Wires};

use crate::{LARGEST, UNDER_WAY};

/// What a link has room for whatever its messages' sizes. A pair's small channel has as much again, for what fits it.
const LIMITS: Limits = Limits {
    under_way: Some(UNDER_WAY),
    largest: Some(LARGEST as u64),
};

/// Ranks of a graph of cables that every rank is on, over one routed set ([`Routed`](crate::Routed)). A message takes the fewest cables,
/// through the ranks between, whatever their speeds; of equal ways, `jaccl-rs` takes one by its ranks' numbers, which are the network's
/// order.
#[derive(Clone, Copy, Debug, Default)]
pub struct JacclRouted;

impl Kind for JacclRouted {
    const NAME: &'static str = "jaccl-routed";

    fn paths(&self, wires: &Wires<'_>) -> Result<Paths> {
        cables(wires.network())?;

        // Every rank connects to all others, or none does.
        let ranks = &wires.network().ranks;
        let between = wires.from_each(|from| wires.fewest_hops(from));
        let apart = (ranks.iter().zip(&between[0]).skip(1)).find(|(_, path)| path.is_none());
        if let Some((rank, _)) = apart {
            let from = &ranks[0];
            return Err(Error::new(format!(
                "no cables lead from {from:?} to {rank:?}"
            )));
        }

        Ok(Paths {
            limits: LIMITS,
            between,
        })
    }
}

/// Two ranks and the cable between them, over a link of their own ([`Link`](crate::Link)), whose replies land in the asking rank's
/// memory where its backend can take them so.
#[derive(Clone, Copy, Debug, Default)]
pub struct JacclPair;

impl Kind for JacclPair {
    const NAME: &'static str = "jaccl-pair";

    fn paths(&self, wires: &Wires<'_>) -> Result<Paths> {
        cables(wires.network())?;
        match wires.ranks() {
            2 => Ok(Paths {
                limits: LIMITS,
                ..Direct.paths(wires)?
            }),
            ranks => Err(Error::new(format!("a pair of {ranks} ranks"))),
        }
    }
}

/// Fails unless `network` says which cables it has.
fn cables(network: &Network) -> Result<()> {
    if network.links.is_empty() {
        return Err(Error::new("its cables are its `links`, and it has none"));
    }
    Ok(())
}
