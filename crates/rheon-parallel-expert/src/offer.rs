//! What a target could run, before any expert is assigned, and whether a placement keeps to it.

use std::collections::{BTreeMap, HashSet};

use rheon_core::ExpertKey;

use crate::Placement;

/// What a target says that it could run: a device, or a rank. What it leaves unsaid it isn't held to.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Offer {
    /// The experts that it holds, in what its store reads from.
    pub holds: HashSet<ExpertKey>,
    /// Those of them that the model runs and this target can't, each with why.
    pub refused: BTreeMap<ExpertKey, String>,
    /// The slots of its store that any expert may use, if they are a fixed number. One step may hold them all at once.
    pub slots: Option<usize>,
}

impl Offer {
    /// Of the experts `keys`, held, and nothing said of what can be run.
    pub fn holding(keys: impl IntoIterator<Item = ExpertKey>) -> Self {
        Self {
            holds: keys.into_iter().collect(),
            ..Self::default()
        }
    }

    /// Whether it holds the expert `key` and says nothing against running it.
    pub fn takes(&self, key: ExpertKey) -> bool {
        self.holds.contains(&key) && !self.refused.contains_key(&key)
    }
}

/// Why a placement can't run on the targets that it names.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum CannotRun {
    /// A target lacks an expert that it is given.
    #[error("{key:?} isn't among what target {target} holds")]
    Missing {
        /// The expert.
        key: ExpertKey,
        /// The target it is given to.
        target: u16,
    },
    /// A target holds an expert that it is given, but can't run it.
    #[error("target {target} can't run {key:?}: {why}")]
    Refused {
        /// The expert.
        key: ExpertKey,
        /// The target it is given to.
        target: u16,
        /// What keeps it from running there.
        why: String,
    },
    /// A target is given more experts of a layer than it can hold at once.
    #[error(
        "target {target} is given {experts} experts of layer {layer}, which one step may ask for at once, and has {slots} slots"
    )]
    Slots {
        /// The layer.
        layer: u16,
        /// The target they are given to.
        target: u16,
        /// How many of the layer's experts it is given, of those that the model runs.
        experts: usize,
        /// Its slots.
        slots: usize,
    },
}

/// Fails if `placement` can't run on the targets that `offers` lists by their number: unless each holds what it is given, can run what of
/// it the model runs, as `runs` says, and has the slots for all that it runs of any one layer. It may be given more over all layers.
pub fn can_run(
    offers: &[Offer],
    placement: &Placement,
    runs: impl Fn(ExpertKey) -> bool,
) -> Result<(), CannotRun> {
    // How many experts of a layer each target with slots is given, and how many slots it has.
    let mut given = BTreeMap::<_, (usize, usize)>::new();
    for (key, target) in placement.owners() {
        let offer = offers.get(usize::from(target));
        let offer = offer.filter(|offer| offer.holds.contains(&key));
        let offer = offer.ok_or(CannotRun::Missing { key, target })?;
        let unlimited = offer.refused.is_empty() && offer.slots.is_none();
        if unlimited || !runs(key) {
            continue;
        }

        if let Some(why) = offer.refused.get(&key) {
            let why = why.clone();
            return Err(CannotRun::Refused { key, target, why });
        }
        if let Some(slots) = offer.slots {
            let (experts, _) = given.entry((key.layer, target)).or_insert((0, slots));
            *experts += 1;
        }
    }

    for ((layer, target), (experts, slots)) in given {
        if slots < experts {
            return Err(CannotRun::Slots {
                layer,
                target,
                experts,
                slots,
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const fn key(layer: u16, expert: u16) -> ExpertKey {
        ExpertKey { layer, expert }
    }

    /// Every expert of two layers of three, on a target with `slots` slots.
    fn all(slots: Option<usize>) -> Offer {
        let keys = (0..2).flat_map(|layer| (0..3).map(move |expert| key(layer, expert)));
        Offer {
            slots,
            ..Offer::holding(keys)
        }
    }

    fn placement(owners: [[u16; 3]; 2]) -> Placement {
        let owners = (0..).zip(owners.map(Vec::from));
        Placement::new(0, owners.collect())
    }

    #[test]
    fn a_target_runs_what_it_holds_and_doesnt_refuse() {
        let mut offers = [all(None), all(None)];
        let placed = placement([[0, 1, 0], [1, 1, 0]]);
        assert_eq!(can_run(&offers, &placed, |_| true), Ok(()));

        offers[1].refused.insert(key(1, 0), "too wide".into());
        assert!(offers[1].takes(key(1, 1)) && !offers[1].takes(key(1, 0)));
        assert_eq!(
            can_run(&offers, &placed, |_| true),
            Err(CannotRun::Refused {
                key: key(1, 0),
                target: 1,
                why: "too wide".into()
            })
        );
        // The model never asks for one that it only describes: it is held, and that is enough.
        assert_eq!(can_run(&offers, &placed, |key| key.layer == 0), Ok(()));

        // One that it lacks, and one given to a target that isn't there, whether the model runs them or not.
        offers[1].holds.remove(&key(1, 1));
        let missing = |target| {
            Err(CannotRun::Missing {
                key: key(1, 1),
                target,
            })
        };
        assert_eq!(can_run(&offers, &placed, |_| false), missing(1));
        let gone = placement([[0; 3], [0, 2, 0]]);
        assert_eq!(can_run(&offers, &gone, |_| false), missing(2));
    }

    #[test]
    fn a_target_has_slots_for_what_it_runs_of_each_layer() {
        // Two slots: as many as it runs of either layer, and fewer than of both.
        let offers = [all(Some(1)), all(Some(2))];
        assert_eq!(
            can_run(&offers, &placement([[1, 0, 1], [0, 1, 1]]), |_| true),
            Ok(())
        );

        let more = placement([[1, 0, 1], [1, 1, 1]]);
        assert_eq!(
            can_run(&offers, &more, |_| true),
            Err(CannotRun::Slots {
                layer: 1,
                target: 1,
                experts: 3,
                slots: 2
            })
        );
        // One that the model doesn't run takes none, and a target that doesn't say has room for any.
        assert_eq!(can_run(&offers, &more, |asked| asked != key(1, 2)), Ok(()));
        assert_eq!(can_run(&[all(None), all(None)], &more, |_| true), Ok(()));
    }
}
