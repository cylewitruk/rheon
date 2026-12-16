//! What assigns experts to ranks, for the builder's [`placed_by`](super::RankChoices::placed_by): [`AssignExperts`], and
//! [`HelperShare`], the one a builder takes unless told otherwise.

use std::collections::{BTreeMap, HashSet};

use rheon_core::{Error, ExpertCatalog, ExpertKey, Experts, Result};
use rheon_parallel_expert::Placement;
use rheon_settings::Sections;

use super::{parts::holds, sections::PlacementSettings};

/// The experts that a rank holds, in what its store reads from.
pub type Held = HashSet<ExpertKey>;

/// The rank that runs each expert, by layer and number.
pub type Owners = BTreeMap<u16, Vec<u16>>;

/// What says which rank runs which expert, once it is known which experts each rank holds.
#[diagnostic::on_unimplemented(
    message = "`{Self}` doesn't say which rank runs which expert",
    label = "chosen with `placed_by`",
    note = "what assigns experts implements `rheon::builder::placement::AssignExperts`, as `HelperShare` does"
)]
pub trait AssignExperts {
    /// What it reads of the settings.
    type Settings: Sections;

    /// An owner for every expert of `catalog`, one of the ranks that `held` lists by their number, each with what it holds, as it
    /// says; rank 0 is the one that routes. Building fails if an expert has no owner or one that isn't there, or a rank lacks one it is given.
    fn assign<X: Experts>(
        self,
        catalog: &ExpertCatalog<X>,
        held: &[Held],
        settings: &Self::Settings,
    ) -> Result<Owners>;
}

/// The rank that routes runs the experts it holds, but for a share of them (`placement.helper_share`), spread evenly over every layer's;
/// the others run the rest, each expert on one that holds it.
#[derive(Clone, Copy, Debug, Default)]
pub struct HelperShare;

impl AssignExperts for HelperShare {
    type Settings = PlacementSettings;

    fn assign<X: Experts>(
        self,
        catalog: &ExpertCatalog<X>,
        held: &[Held],
        settings: &PlacementSettings,
    ) -> Result<Owners> {
        let owner = |key: ExpertKey| {
            let holding: Vec<u16> = (0..=u16::MAX)
                .zip(held)
                .filter_map(|(rank, held)| held.contains(&key).then_some(rank))
                .collect();
            match &*holding {
                [0, ..] if !in_share(key, settings.helper_share) => 0,
                [0, others @ ..] | others => one_of(key, others).unwrap_or(0),
            }
        };
        let layers = catalog.layers().map(|(layer, experts)| {
            let ids = (0..=u16::MAX).take(experts.count());
            let ranks = ids.map(|expert| owner(ExpertKey { layer, expert }));
            (layer, ranks.collect())
        });
        Ok(layers.collect())
    }
}

/// One of `ranks`, spread evenly over them, if there is any.
fn one_of(key: ExpertKey, ranks: &[u16]) -> Option<u16> {
    let at = mixed(key).checked_rem(ranks.len() as u64)?;
    ranks.get(usize::try_from(at).ok()?).copied()
}

/// `key`, mixed, its top bits best.
fn mixed(key: ExpertKey) -> u64 {
    u64::from(key.layer).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ u64::from(key.expert).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
}

/// Whether `key` falls in a share `share` of all experts, spread evenly.
fn in_share(key: ExpertKey, share: f64) -> bool {
    // The top bits are the best mixed; as a fraction of the whole range.
    #[expect(clippy::cast_precision_loss, reason = "a share needs no more")]
    let at = (mixed(key) >> 11) as f64 / (1_u64 << 53) as f64;
    at < share
}

/// The placement of the experts of `catalog` that `owners` say, over the ranks of `held`, each with what it holds, of which rank 0
/// routes. Fails, naming the first, if an expert has no owner, or one that isn't there, or that doesn't hold it.
pub fn placed<X: Experts>(
    catalog: &ExpertCatalog<X>,
    owners: Owners,
    held: &[Held],
) -> Result<Placement> {
    let ranks = held.len();
    for (layer, experts) in catalog.layers() {
        let listed = owners.get(&layer).map_or(0, Vec::len);
        if listed < experts.count() {
            return Err(Error::InvalidConfig(format!(
                "the placement gives layer {layer}'s expert {listed} to no rank"
            )));
        }
    }
    for (layer, owners) in &owners {
        let gone = (owners.iter().enumerate()).find(|(_, rank)| usize::from(**rank) >= ranks);
        if let Some((expert, rank)) = gone {
            return Err(Error::InvalidConfig(format!(
                "the placement gives layer {layer}'s expert {expert} to rank {rank}, of {ranks} ranks"
            )));
        }
    }
    let placement = Placement::new(0, owners);
    for (rank, held) in (0..=u16::MAX).zip(held) {
        holds(&placement, rank, |key| held.contains(&key))?;
    }
    Ok(placement)
}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use super::*;
    use crate::migrate::fixture::catalog;

    #[test]
    fn a_share_is_spread_over_every_layer() {
        let keys = |layer| (0..288).map(move |expert| ExpertKey { layer, expert });
        let moved = |layer, share| keys(layer).filter(|&key| in_share(key, share)).count();
        for layer in 0..48 {
            assert_eq!((moved(layer, 0.0), moved(layer, 1.0)), (0, 288));
            // A quarter of 288 is 72.
            assert!((50..=94).contains(&moved(layer, 0.25)), "{layer}");
        }
    }

    /// The owners of the fixture's two experts of layer 0.
    fn shared(held: &[&[u16]], share: f64) -> Vec<u16> {
        let held: Vec<Held> = (held.iter())
            .map(|held| {
                let keys = held.iter().map(|&expert| ExpertKey { layer: 0, expert });
                keys.collect()
            })
            .collect();
        let settings = PlacementSettings {
            helper_share: share,
        };
        let owners = HelperShare.assign(&catalog(), &held, &settings).unwrap();
        owners[&0].clone()
    }

    #[test]
    fn a_rank_is_given_what_it_holds() {
        // The rank that routes keeps what it holds, but for the share; the other runs the rest.
        assert_eq!(shared(&[&[0, 1], &[0, 1]], 0.0), [0, 0]);
        assert_eq!(shared(&[&[1], &[0, 1]], 0.0), [1, 0]);
        assert_eq!(shared(&[&[0, 1], &[0, 1]], 1.0), [1, 1]);
        // Of several others, one that holds it; and where none does, the rank that routes.
        assert_eq!(shared(&[&[0, 1], &[1], &[0]], 1.0), [2, 1]);
        assert_eq!(shared(&[&[0, 1], &[1]], 1.0), [0, 1]);
        // Experts that several others hold are spread over them.
        let keys = (0..288).map(|expert| ExpertKey { layer: 3, expert });
        let first = keys
            .filter(|&key| one_of(key, &[1, 2, 3]) == Some(1))
            .count();
        assert!((70..=122).contains(&first), "{first}");
    }

    #[test]
    fn a_placement_names_ranks_that_are_there_for_every_expert() {
        // Rank 1 lacks expert 1.
        let key = |expert| ExpertKey { layer: 0, expert };
        let held = [Held::from([key(0), key(1)]), Held::from([key(0)])];
        let of = |owners: &[(u16, Vec<u16>)]| {
            placed(&catalog(), owners.iter().cloned().collect(), &held)
        };
        assert_eq!(
            of(&[(0, vec![1, 0])]).unwrap(),
            Placement::new(0, [(0, vec![1, 0])].into())
        );
        for (owners, why) in [
            (vec![], "layer 0's expert 0 to no rank"),
            (vec![(0, vec![1])], "layer 0's expert 1 to no rank"),
            (
                vec![(0, vec![1, 2])],
                "layer 0's expert 1 to rank 2, of 2 ranks",
            ),
            (vec![(0, vec![0, 1])], "isn't among what rank 1 holds"),
        ] {
            assert_matches!(of(&owners), Err(Error::InvalidConfig(m)) if m.contains(why));
        }
    }
}
