//! Who runs which expert.

use std::collections::{BTreeMap, BTreeSet};

use rheon_core::ExpertKey;

/// The rank that runs each expert, by layer, and the rank that routes. An expert that isn't listed runs where the routing is.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Placement {
    routing: u16,
    owners: BTreeMap<u16, Vec<u16>>,
    /// Of each layer, the other ranks that run any of its experts, in order.
    peers: BTreeMap<u16, Vec<u16>>,
}

impl Placement {
    /// The ranks in `owners`, by layer and expert; rank `routing` routes.
    pub fn new(routing: u16, owners: BTreeMap<u16, Vec<u16>>) -> Self {
        let peers = owners.iter().map(|(&layer, ranks)| {
            let others = ranks.iter().copied().filter(|&rank| rank != routing);
            (layer, others.collect::<BTreeSet<_>>().into_iter().collect())
        });
        let peers = peers.collect();
        Self {
            routing,
            owners,
            peers,
        }
    }

    /// The same, of `layers` (each with its number of experts, at most 65,536), each expert where `rule` says.
    pub fn by_rule(
        routing: u16,
        layers: impl IntoIterator<Item = (u16, usize)>,
        rule: impl Fn(ExpertKey) -> u16,
    ) -> Self {
        let owners = layers.into_iter().map(|(layer, experts)| {
            let ids = (0..=u16::MAX).take(experts);
            let ranks = ids.map(|expert| rule(ExpertKey { layer, expert }));
            (layer, ranks.collect())
        });
        Self::new(routing, owners.collect())
    }

    /// The rank that routes.
    pub const fn routing(&self) -> u16 {
        self.routing
    }

    /// The rank that runs `key`.
    pub fn owner(&self, key: ExpertKey) -> u16 {
        let ranks = self.owners.get(&key.layer);
        let owner = ranks.and_then(|ranks| ranks.get(usize::from(key.expert)));
        owner.copied().unwrap_or(self.routing)
    }

    /// The experts that `rank` runs among those listed, by layer and expert.
    pub fn keys_of(&self, rank: u16) -> impl Iterator<Item = ExpertKey> + '_ {
        let owned = self.owners().filter(move |&(_, owner)| owner == rank);
        owned.map(|(key, _)| key)
    }

    /// The experts that are listed, by layer and expert, each with the rank that runs it.
    pub fn owners(&self) -> impl Iterator<Item = (ExpertKey, u16)> + '_ {
        self.owners.iter().flat_map(|(&layer, ranks)| {
            let ids = (0..=u16::MAX).zip(ranks);
            ids.map(move |(expert, &owner)| (ExpertKey { layer, expert }, owner))
        })
    }

    /// The layers in which `rank` runs some experts, in ascending order.
    pub fn layers_of(&self, rank: u16) -> impl Iterator<Item = u16> + '_ {
        (self.owners.iter())
            .filter(move |(_, ranks)| ranks.contains(&rank))
            .map(|(&layer, _)| layer)
    }

    /// The other ranks that run any of `layer`'s experts, in order.
    pub fn peers(&self, layer: u16) -> &[u16] {
        self.peers.get(&layer).map_or(&[], Vec::as_slice)
    }

    /// As bytes: the rank that routes, then each layer's number, how many experts it lists (two words, the low first), and their
    /// ranks; all `u16`.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut words = vec![self.routing];
        for (&layer, ranks) in &self.owners {
            let count = u32::try_from(ranks.len()).unwrap_or(u32::MAX);
            let [low, high] =
                [count & 0xffff, count >> 16].map(|half| u16::try_from(half).unwrap_or(u16::MAX));
            words.extend([layer, low, high]);
            words.extend(ranks.iter().take(count as usize));
        }
        words.iter().flat_map(|word| word.to_le_bytes()).collect()
    }

    /// The placement in `bytes`, as [`to_bytes`](Self::to_bytes) wrote it, if it is one.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let (words, rest) = bytes.as_chunks::<2>();
        if !rest.is_empty() {
            return None;
        }
        let mut words = words.iter().map(|word| u16::from_le_bytes(*word));
        let routing = words.next()?;
        let mut owners = BTreeMap::new();
        while let Some(layer) = words.next() {
            let (low, high) = (words.next()?, words.next()?);
            let count = usize::try_from(u32::from(low) | (u32::from(high) << 16)).ok()?;
            let ranks: Vec<u16> = words.by_ref().take(count).collect();
            if ranks.len() != count {
                return None;
            }
            owners.insert(layer, ranks);
        }
        Some(Self::new(routing, owners))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn experts_run_where_the_placement_says_and_the_rest_where_the_routing_is() {
        let placement = Placement::by_rule(1, [(3, 4), (4, 2)], |key| key.expert % 3);
        let key = |layer, expert| ExpertKey { layer, expert };
        assert_eq!(placement.owner(key(3, 2)), 2);
        assert_eq!(placement.owner(key(3, 3)), 0);
        assert_eq!(placement.owner(key(9, 0)), 1);
        assert_eq!(placement.peers(3), [0, 2]);
        assert_eq!(placement.peers(4), [0]);
        assert_eq!(placement.peers(9), [] as [u16; 0]);
        let twos = placement.keys_of(2).collect::<Vec<_>>();
        assert_eq!(twos, [key(3, 2)]);
        let zeros = placement.keys_of(0).collect::<Vec<_>>();
        assert_eq!(zeros, [key(3, 0), key(3, 3), key(4, 0)]);
        assert_eq!(
            Placement::from_bytes(&placement.to_bytes()),
            Some(placement.clone())
        );
        assert_eq!(Placement::from_bytes(&placement.to_bytes()[..5]), None);
        // A layer of more experts than a word counts, the last of them elsewhere.
        let many = Placement::by_rule(0, [(3, usize::from(u16::MAX))], |key| {
            u16::from(key.expert == u16::MAX - 1)
        });
        let mut owners = many.owners.clone();
        owners.get_mut(&3).unwrap().push(2);
        let many = Placement::new(0, owners);
        assert_eq!(Placement::from_bytes(&many.to_bytes()), Some(many.clone()));
        assert_eq!(
            many.owner(ExpertKey {
                layer: 3,
                expert: u16::MAX
            }),
            2
        );
    }
}
