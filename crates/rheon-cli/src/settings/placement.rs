//! `[placement]`, which says who runs which expert of a model whose ranks are linked.

use std::{
    iter,
    path::{Path, PathBuf},
};

use rheon::{
    ExpertCatalog, Experts, Result,
    builder::placement::{AssignExperts, ByUse, HelperShare, Owners, Target, Who},
};
use rheon_settings::Section;
use serde::{Deserialize, Serialize};

/// `[placement]`, which assigns experts as it says, its lists in the order of what they are given to: the device that runs the model, as rank 0,
/// then the other ranks by their numbers. What a list says of no rank is passed over.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(default)]
pub struct Tuning {
    /// The share, from 0 to 1, of the experts the routing rank's disks hold that the serving ranks run.
    pub helper_share: f64,
    /// Each rank's weight, by number, in the share it runs of the experts that several serving ranks hold; none, each the same. A rank
    /// without one, or with one that isn't a finite positive number, runs none of them unless no holder of one has a weight.
    pub weights: Vec<f64>,
    /// A JSON file of how often each expert was picked, `[[layer, expert, count], …]`, as the report of a routing rank gives them
    /// (`picks_layer_expert_count`), for the layers of which another rank ran a part. None places by the share and the weights alone.
    pub uses: Option<PathBuf>,
    /// How many experts each rank, by number, is given for their use, at most; none for a rank not listed. The rest are placed as without
    /// counts, on any rank that holds them. Unless set, each has as many as it says that its store has slots, and ranks over links none.
    pub rooms: Option<Vec<usize>>,
}

/// The placement's.
impl Default for Tuning {
    fn default() -> Self {
        Self {
            helper_share: HelperShare::default().share(),
            weights: Vec::new(),
            uses: None,
            rooms: None,
        }
    }
}

impl Section for Tuning {
    const NAME: &'static str = "placement";
}

impl Tuning {
    /// The share of the others, and each one's weight if there are any.
    fn share(&self, targets: &[Target<'_>]) -> HelperShare {
        let share = HelperShare::of(self.helper_share);
        if self.weights.is_empty() {
            return share;
        }
        listed(targets, &self.weights)
            .fold(share, |share, (who, weight)| share.with_weight(who, weight))
    }

    /// The most used first, of the counts in the file `uses`, each target with its room if there are any; the rest by the share.
    fn by_use(&self, uses: &Path, targets: &[Target<'_>]) -> ByUse {
        let by_use = ByUse::read_from(uses).otherwise(self.share(targets));
        let Some(rooms) = &self.rooms else {
            return by_use;
        };
        listed(targets, rooms).fold(by_use, |by_use, (who, room)| by_use.with_room_on(who, room))
    }
}

/// What `list` says of each of `targets`, by its number: nothing of one that it doesn't reach.
fn listed<T: Copy + Default>(targets: &[Target<'_>], list: &[T]) -> impl Iterator<Item = (Who, T)> {
    let said = list.iter().copied().chain(iter::repeat(T::default()));
    let said = targets.iter().zip(said);
    said.filter_map(|(target, said)| Some((target.who?.clone(), said)))
}

impl AssignExperts for Tuning {
    fn assign<X: Experts>(
        self,
        catalog: &ExpertCatalog<X>,
        targets: &[Target<'_>],
    ) -> Result<Owners> {
        match &self.uses {
            None => self.share(targets).assign(catalog, targets),
            Some(uses) => self.by_use(uses, targets).assign(catalog, targets),
        }
    }
}

#[cfg(test)]
mod tests {
    use rheon::{cluster::Host, parallel_expert::Offer};
    use rheon_settings::Settings;

    use super::*;
    use crate::settings::testing::read;

    #[test]
    fn ranks_are_placed_as_their_section_says() {
        let gpu = Host::local("desk").device("gpu");
        let who = [Who::from(&gpu), Who::Rank(1), Who::Rank(2)];
        let offer = Offer::default();
        let targets = who.each_ref().map(|who| Target {
            who: Some(who),
            offer: &offer,
        });
        let told = |changes: &[&str]| read(changes, Settings::section::<Tuning>);
        let share = |weights: &str| told(&[weights]).share(&targets);

        assert_eq!(told(&[]).share(&targets), HelperShare::of(0.0));
        let weighted = |[own, first, second]: [f64; 3]| {
            HelperShare::of(0.0)
                .with_weight(&gpu, own)
                .with_weight(Who::Rank(1), first)
                .with_weight(Who::Rank(2), second)
        };
        assert_eq!(
            share("placement.weights=[1,0.5,2]"),
            weighted([1.0, 0.5, 2.0])
        );
        // One for some gives the others none, and one for nobody is passed over.
        assert_eq!(
            share("placement.weights=[1,0.5]"),
            weighted([1.0, 0.5, 0.0])
        );
        assert_eq!(
            share("placement.weights=[1,0.5,2,9]"),
            weighted([1.0, 0.5, 2.0])
        );

        let uses = Path::new("/a/file");
        let by_use = |rooms: &str| told(&["placement.uses=/a/file", rooms]).by_use(uses, &targets);
        let unsaid = ByUse::read_from(uses).otherwise(HelperShare::of(0.0));
        let roomy = |[own, first, second]: [usize; 3]| {
            unsaid
                .clone()
                .with_room_on(&gpu, own)
                .with_room_on(Who::Rank(1), first)
                .with_room_on(Who::Rank(2), second)
        };
        assert_eq!(by_use("placement.helper_share=0.0"), unsaid);
        assert_eq!(by_use("placement.rooms=[0,7]"), roomy([0, 7, 0]));
        assert_eq!(by_use("placement.rooms=[0,7,1,9]"), roomy([0, 7, 1]));
        // An empty list gives nobody any, where none leaves it to what each says that it has.
        assert_eq!(by_use("placement.rooms=[]"), roomy([0, 0, 0]));
    }
}
