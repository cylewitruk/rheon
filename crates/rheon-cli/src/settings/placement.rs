//! `[placement]`, which says who runs which expert of a model whose ranks are linked.

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

use rheon::{
    Error, ExpertCatalog, Experts, Result,
    builder::placement::{AssignExperts, ByUse, HelperShare, Owners, PlacementError, Target, Who},
};
use rheon_settings::Section;
use serde::{Deserialize, Serialize};

/// `[placement]`, which assigns experts as it says.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(default)]
pub struct Tuning {
    /// The share, from 0 to 1, of the experts the routing rank's disks hold that the serving ranks run.
    pub helper_share: f64,
    /// Each rank's weight in the share it runs of the experts that several serving ranks hold; none, each the same. A rank
    /// without one, or with one that isn't a finite positive number, runs none of them unless no holder of one has a weight.
    pub weights: Each<f64>,
    /// A JSON file of how often each expert was picked, `[[layer, expert, count], …]`, as the report of a routing rank gives them
    /// (`picks_layer_expert_count`), for the layers of which another rank ran a part. None places by the share and the weights alone.
    pub uses: Option<PathBuf>,
    /// How many experts each rank is given for their use, at most; none for a rank not listed. The rest are placed as without
    /// counts, on any rank that holds them. Unless set, each has as many as it says that its store has slots, and ranks over links none.
    pub rooms: Option<Each<usize>>,
}

/// Something of each rank, or device, that experts are given to.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(untagged)]
pub enum Each<T> {
    /// In their order: the device that runs the model, as rank 0, then the others by their numbers. What is said of no rank is passed over.
    Listed(Vec<T>),
    /// By their names, as a host's file and a report have them: `"gpu"`, a device of this host, or `"shelf.gpu"`, another's. A rank over a
    /// link is `"link.1"`.
    Named(BTreeMap<String, T>),
}

/// The one of `who` that `name` means, as a host's file has it: any device of this host that is called so, also one that isn't among them, and
/// else whoever is called so with its host.
fn named<'a>(who: &[&'a Who], name: &str) -> Option<&'a Who> {
    let own = who.iter().find_map(|who| match who {
        Who::Device(device) => Some(device),
        _ => None,
    });
    let own = own.filter(|own| {
        let host = own.described();
        host.is_ok_and(|host| host.devices.contains_key(name))
    });
    let meant = |who: &&&Who| match (own, who) {
        // Another host's may be called as this one is with its host.
        (Some(_), Who::Device(device)) => device.name() == name,
        (Some(_), _) => false,
        (None, who) => who.to_string() == name,
    };
    who.iter().find(meant).copied()
}

/// Two names mean one device.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("{0} is named twice")]
pub struct NamedTwice(String);

impl<T> Each<T> {
    fn is_empty(&self) -> bool {
        match self {
            Self::Listed(list) => list.is_empty(),
            Self::Named(named) => named.is_empty(),
        }
    }
}

impl<T: Copy + Default> Each<T> {
    /// What it says of each of `targets`, some of whom may be nobody, nothing being the default. Fails if it names one that isn't there, or one
    /// twice.
    fn of(&self, targets: &[Option<&Who>]) -> Result<Vec<(Who, T)>> {
        let by_name = match self {
            Self::Listed(list) => {
                let said = targets.iter().enumerate();
                let said = said.filter_map(|(number, who)| {
                    let said = list.get(number).copied().unwrap_or_default();
                    Some(((*who)?.clone(), said))
                });
                return Ok(said.collect());
            }
            Self::Named(by_name) => by_name,
        };

        let who: Vec<&Who> = targets.iter().copied().flatten().collect();
        let mut said: Vec<(&Who, T)> = Vec::new();
        for (name, value) in by_name {
            let meant = named(&who, name);
            let meant =
                meant.ok_or_else(|| Error::request(PlacementError::NoTarget(name.clone())))?;
            if said.iter().any(|(other, _)| *other == meant) {
                return Err(Error::request(NamedTwice(meant.to_string())));
            }
            said.push((meant, *value));
        }
        let of = |who: &Who| said.iter().find(|(other, _)| *other == who);
        let each = who.into_iter().map(|who| {
            let said = of(who).map(|(_, said)| *said);
            (who.clone(), said.unwrap_or_default())
        });
        Ok(each.collect())
    }
}

/// The placement's.
impl Default for Tuning {
    fn default() -> Self {
        Self {
            helper_share: HelperShare::default().share(),
            weights: Each::Listed(Vec::new()),
            uses: None,
            rooms: None,
        }
    }
}

impl Section for Tuning {
    const NAME: &'static str = "placement";
}

impl Tuning {
    /// Fails if a weight or a room names something that isn't among `who`, or names it twice, whether it is used or not.
    pub fn check(&self, who: &[Who]) -> Result<()> {
        let who: Vec<_> = who.iter().map(Some).collect();
        self.weights.of(&who)?;
        self.rooms
            .as_ref()
            .map_or(Ok(()), |rooms| rooms.of(&who).map(drop))
    }

    /// The share of the others, and each one's weight if there are any.
    fn share(&self, targets: &[Target<'_>]) -> Result<HelperShare> {
        let share = HelperShare::of(self.helper_share);
        if self.weights.is_empty() {
            return Ok(share);
        }
        let weights = self.weights.of(&who_of(targets))?.into_iter();
        Ok(weights.fold(share, |share, (who, weight)| share.with_weight(who, weight)))
    }

    /// The most used first, of the counts in the file `uses`, each target with its room if there are any; the rest by the share.
    fn by_use(&self, uses: &Path, targets: &[Target<'_>]) -> Result<ByUse> {
        let by_use = ByUse::read_from(uses).otherwise(self.share(targets)?);
        let Some(rooms) = &self.rooms else {
            return Ok(by_use);
        };
        let rooms = rooms.of(&who_of(targets))?.into_iter();
        Ok(rooms.fold(by_use, |by_use, (who, room)| by_use.with_room_on(who, room)))
    }
}

/// Who each of `targets` is.
fn who_of<'a>(targets: &[Target<'a>]) -> Vec<Option<&'a Who>> {
    targets.iter().map(|target| target.who).collect()
}

impl AssignExperts for Tuning {
    fn assign<X: Experts>(
        self,
        catalog: &ExpertCatalog<X>,
        targets: &[Target<'_>],
    ) -> Result<Owners> {
        match &self.uses {
            None => self.share(targets)?.assign(catalog, targets),
            Some(uses) => self.by_use(uses, targets)?.assign(catalog, targets),
        }
    }
}

#[cfg(test)]
mod tests {
    use rheon::{cluster::Host, cpu::Cpu, parallel_expert::Offer};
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
        let share = |weights: &str| told(&[weights]).share(&targets).unwrap();

        assert_eq!(told(&[]).share(&targets).unwrap(), HelperShare::of(0.0));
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
        let by_use = |rooms: &str| {
            let told = told(&["placement.uses=/a/file", rooms]);
            told.by_use(uses, &targets).unwrap()
        };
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

    /// By name it is as by number, and a name of nobody is refused.
    #[test]
    fn devices_are_placed_by_their_names() {
        let gpu = Host::local("desk").device("gpu");
        let gpu = gpu.driven_by(Cpu).host_memory();
        let there = Host::remote("shelf").device("gpu");
        let who = [Who::from(&gpu), Who::from(&there), Who::Rank(2)];
        let offer = Offer::default();
        let targets = who.each_ref().map(|who| Target {
            who: Some(who),
            offer: &offer,
        });
        let told = |change: &str| read(&[change], Settings::section::<Tuning>);
        let share = |change: &str| told(change).share(&targets);

        let listed = share("placement.weights=[1,2,3]").unwrap();
        for named in [
            r#"{"gpu":1,"shelf.gpu":2,"link.2":3}"#,
            r#"{"desk.gpu":1,"shelf.gpu":2,"link.2":3}"#,
        ] {
            let named = share(&format!("placement.weights={named}")).unwrap();
            assert_eq!(named, listed);
        }
        // Who isn't named has none; and no names are no weights.
        let one = share(r#"placement.weights={"shelf.gpu":2}"#).unwrap();
        assert_eq!(one, share("placement.weights=[0,2]").unwrap());
        assert_eq!(share("placement.weights={}").unwrap(), HelperShare::of(0.0));

        // No room for anybody isn't the same as none said.
        let uses = Path::new("/a/file");
        let rooms = |change: &str| told(change).by_use(uses, &targets).unwrap();
        assert_eq!(rooms("placement.rooms={}"), rooms("placement.rooms=[]"));
        assert_eq!(
            rooms(r#"placement.rooms={"shelf.gpu":7}"#),
            rooms("placement.rooms=[0,7]")
        );

        for change in [
            r#"placement.weights={"attic.gpu":1}"#,
            r#"placement.rooms={"attic.gpu":1}"#,
        ] {
            let refused = told(change).check(&who).unwrap_err().to_string();
            assert!(refused.contains("attic.gpu"), "{refused}");
        }
        let refused = share(r#"placement.weights={"attic.gpu":1}"#).unwrap_err();
        assert!(refused.to_string().contains("attic.gpu"), "{refused}");
        let twice = share(r#"placement.weights={"gpu":1,"desk.gpu":2}"#).unwrap_err();
        assert_eq!(twice.to_string(), "desk.gpu is named twice");

        // A device whose own name looks like another's with its host's.
        let desk = Host::local("desk");
        let device = |name: &str| Who::from(&desk.device(name).driven_by(Cpu).host_memory());
        let who = ["gpu", "desk.gpu"].map(device);
        let who = who.each_ref().map(Some);
        let weights = r#"placement.weights={"gpu":1,"desk.gpu":2}"#;
        let weights = told(weights).weights.of(&who).unwrap();
        let weights: Vec<_> = weights.iter().map(|(_, weight)| *weight).collect();
        assert_eq!(weights, [1.0, 2.0]);
        // It is that one which is meant, also where only the other is among them.
        let other = told(r#"placement.weights={"desk.gpu":2}"#).weights;
        let refused = other.of(&who[..1]).unwrap_err().to_string();
        assert!(refused.starts_with("desk.gpu has a weight"), "{refused}");
        device("x.gpu");
        let there = Who::from(&Host::remote("desk.x").device("gpu"));
        let other = told(r#"placement.weights={"x.gpu":2}"#).weights;
        assert!(other.of(&[who[0], Some(&there)]).is_err());
    }
}
