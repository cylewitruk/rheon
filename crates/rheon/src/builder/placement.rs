//! What assigns experts to the devices and ranks that can run them, for [`LinkedExperts::placed_by`](super::LinkedExperts::placed_by) and
//! [`ExpertPool::placed_by`](super::ExpertPool::placed_by): [`AssignExperts`], [`HelperShare`], the one that they take unless told otherwise,
//! and [`ByUse`], the most used first.
//!
//! A device is told apart by the handle that its host gave for it, whatever it is called:
//!
//! ```
//! use rheon::{builder::placement::{ByUse, HelperShare}, cluster::Host};
//!
//! let tower = Host::remote("tower");
//! let card = tower.device("cuda0");
//!
//! let _ = ByUse::read_from("uses.json")
//!     .with_room_on(&card, 128)
//!     .otherwise(HelperShare::of(0.5).with_weight(&card, 2.0));
//! ```

use std::{
    cmp::Reverse,
    collections::BTreeMap,
    fmt, fs, io,
    path::{Path, PathBuf},
};

use rheon_cluster::{Device, DeviceId, RemoteDevice};
use rheon_core::{Error, ExpertCatalog, ExpertKey, Experts, Result};
use rheon_parallel_expert::Placement;
pub use rheon_parallel_expert::{CannotRun, Offer};

/// Failures assigning experts to ranks.
#[derive(Debug, thiserror::Error)]
pub enum PlacementError {
    /// The usage file could not be opened.
    #[error("{path:?}: {source}")]
    Read {
        /// Usage file.
        path: PathBuf,
        /// Original read failure.
        source: io::Error,
    },
    /// The usage file could not be parsed.
    #[error("{path:?}: {source}")]
    Parse {
        /// Usage file.
        path: PathBuf,
        /// Original parse failure.
        source: serde_json::Error,
    },
    /// An expert has no owner.
    #[error("the placement gives layer {layer}'s expert {expert} to no rank")]
    Unassigned {
        /// Layer index.
        layer: u16,
        /// Expert index.
        expert: usize,
    },
    /// The owner is outside the set of ranks.
    #[error("the placement gives layer {layer}'s expert {expert} to rank {rank}, of {ranks} ranks")]
    Unknown {
        /// Layer index.
        layer: u16,
        /// Expert index.
        expert: usize,
        /// Selected owner.
        rank: u16,
        /// Number of ranks.
        ranks: usize,
    },
    /// Something is said of what no expert can be given to.
    #[error("{0} has a weight or a room, and no expert can be given to it")]
    NoTarget(String),
    /// An owner can't run what it is given.
    #[error("{0}")]
    CannotRun(#[from] CannotRun),
}

/// Who an expert can be given to.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Who {
    /// A device of this host.
    Device(DeviceId),
    /// One of another host, which has joined.
    Remote(RemoteDevice),
    /// A rank over a link, by its number among all targets.
    Rank(u16),
    /// What a provider of one's own calls so.
    Other(String),
}

/// As reports and errors name it: a device by its host and itself.
impl fmt::Display for Who {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Device(device) => device.fmt(f),
            Self::Remote(device) => device.fmt(f),
            Self::Rank(rank) => write!(f, "link.{rank}"),
            Self::Other(name) => f.write_str(name),
        }
    }
}

impl From<DeviceId> for Who {
    fn from(device: DeviceId) -> Self {
        Self::Device(device)
    }
}

impl<D, M> From<&Device<D, M>> for Who {
    fn from(device: &Device<D, M>) -> Self {
        Self::Device(device.id())
    }
}

impl From<&RemoteDevice> for Who {
    fn from(device: &RemoteDevice) -> Self {
        Self::Remote(device.clone())
    }
}

/// Something that experts can be given to.
#[derive(Clone, Copy, Debug)]
pub struct Target<'a> {
    /// Who it is; none for the model's own device where it takes no part.
    pub who: Option<&'a Who>,
    /// What it could run.
    pub offer: &'a Offer,
}

/// The target that runs each expert, by layer and number: a rank, of [`LinkedExperts`](super::LinkedExperts).
pub type Owners = BTreeMap<u16, Vec<u16>>;

/// What says which rank runs which expert, once it is known what each could run.
#[diagnostic::on_unimplemented(
    message = "`{Self}` doesn't say which rank runs which expert",
    label = "chosen with `placed_by`",
    note = "what assigns experts implements `rheon::builder::placement::AssignExperts`, as `HelperShare` does"
)]
pub trait AssignExperts {
    /// An owner for every expert of `catalog`, one of `targets` by its number, each of which says what it could run; 0 is the model's own device, and the others are ranks. Building fails if an expert has no owner or one that isn't there, or if a
    /// target can't run what it is given, by what it offers ([`can_run`](rheon_parallel_expert::can_run)). In a [pool](super::ExpertPool)
    /// offers say all that they can; without one, only what each target holds.
    fn assign<X: Experts>(
        self,
        catalog: &ExpertCatalog<X>,
        targets: &[Target<'_>],
    ) -> Result<Owners>;
}

/// The rank that routes runs the experts it holds, but for a share of them, spread evenly over every layer's; the others run the rest,
/// each expert on one that holds it, spread over them evenly or by their weights. A target that says it can't run an expert isn't given
/// it, unless none that holds it can.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HelperShare {
    share: f64,
    weights: Vec<(Who, f64)>,
}

impl HelperShare {
    /// The others run `share`, from 0 to 1, of the experts that the rank that routes holds, and those that it lacks.
    pub const fn of(share: f64) -> Self {
        Self {
            share,
            weights: Vec::new(),
        }
    }

    /// Of the experts that several of the others hold, `who` runs as many as `weight` says against theirs. Once one has a weight, the others
    /// have none unless they are given one, and one without, or with one that isn't a finite positive number, runs none of them unless no
    /// holder of one has a weight.
    #[must_use]
    pub fn with_weight(mut self, who: impl Into<Who>, weight: f64) -> Self {
        set(&mut self.weights, who.into(), weight);
        self
    }

    /// The share that the others run of what the rank that routes holds.
    pub const fn share(&self) -> f64 {
        self.share
    }
}

impl AssignExperts for HelperShare {
    fn assign<X: Experts>(
        self,
        catalog: &ExpertCatalog<X>,
        targets: &[Target<'_>],
    ) -> Result<Owners> {
        let weights = by_target(&self.weights, targets)?;
        let owner = |key: ExpertKey| {
            // Where nobody can run it, one that holds it says why.
            let mut among = those(targets, |offer| offer.takes(key));
            if among.is_empty() {
                among = those(targets, |offer| offer.holds.contains(&key));
            }
            match &*among {
                [0, ..] if !in_share(key, self.share) => 0,
                [0, others @ ..] | others => {
                    let chosen = match &weights {
                        Some(weights) => weighted(key, others, weights),
                        None => one_of(key, others),
                    };
                    chosen.unwrap_or(0)
                }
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

/// The experts that a recorded run used, the most used first, each to the first target that holds it, can run it, and has room for it among
/// those it runs so; the rest, those that the recording doesn't tell of among them, as a [`HelperShare`] places them.
#[derive(Clone, Debug, PartialEq)]
pub struct ByUse {
    uses: PathBuf,
    rooms: Vec<(Who, usize)>,
    rest: HelperShare,
}

impl ByUse {
    /// By the JSON file `path` of how often each expert was picked, `[[layer, expert, count], …]`, as the report of a rank that routes gives
    /// them (`picks_layer_expert_count`), for the layers of which another rank ran a part. The rest goes as [`HelperShare`] places it by
    /// default.
    pub fn read_from(path: impl Into<PathBuf>) -> Self {
        Self {
            uses: path.into(),
            rooms: Vec::new(),
            rest: HelperShare::default(),
        }
    }

    /// Gives `who` at most `experts` for their use. Once one has a room, the others have none unless they are given one; without any, each has as
    /// many as it says that its store has slots, and none where it doesn't say, as an arena and a linked rank don't.
    #[must_use]
    pub fn with_room_on(mut self, who: impl Into<Who>, experts: usize) -> Self {
        set(&mut self.rooms, who.into(), experts);
        self
    }

    /// Places the rest as `share` says.
    #[must_use]
    pub fn otherwise(mut self, share: HelperShare) -> Self {
        self.rest = share;
        self
    }

    /// The file it goes by.
    pub fn uses(&self) -> &Path {
        &self.uses
    }
}

impl AssignExperts for ByUse {
    fn assign<X: Experts>(
        self,
        catalog: &ExpertCatalog<X>,
        targets: &[Target<'_>],
    ) -> Result<Owners> {
        let rooms = by_target(&self.rooms, targets)?;
        let mut owners = self.rest.assign(catalog, targets)?;

        // The most used first; those used as often, by layer and number.
        let mut used: Vec<_> = (read_uses(&self.uses)?.into_iter())
            .filter(|&(_, count)| count > 0)
            .collect();
        used.sort_by_key(|&(key, count)| (Reverse(count), key.layer, key.expert));

        let slots = || targets.iter().map(|target| target.offer.slots.unwrap_or(0));
        let mut rooms = rooms.unwrap_or_else(|| slots().collect());
        for (key, _) in used {
            // None for an expert that this model doesn't have.
            let owner = (owners.get_mut(&key.layer))
                .and_then(|ranks| ranks.get_mut(usize::from(key.expert)));
            let kept = (0..=u16::MAX)
                .zip(targets)
                .zip(&mut rooms)
                .find(|((_, target), room)| **room > 0 && target.offer.takes(key));
            if let (Some(owner), Some(((rank, _), room))) = (owner, kept) {
                *owner = rank;
                *room -= 1;
            }
        }
        Ok(owners)
    }
}

/// Says `value` of `who` in `said`, in place of what was said of it before.
fn set<T>(said: &mut Vec<(Who, T)>, who: Who, value: T) {
    said.retain(|(other, _)| *other != who);
    said.push((who, value));
}

/// What `said` says of each of `targets`, by its number, nothing for one that it doesn't name; none if it names nobody. Fails if it names one
/// that is no target.
fn by_target<T: Copy + Default>(
    said: &[(Who, T)],
    targets: &[Target<'_>],
) -> Result<Option<Vec<T>>> {
    if said.is_empty() {
        return Ok(None);
    }
    let mut values = vec![T::default(); targets.len()];
    for (who, value) in said {
        let at = targets.iter().position(|target| target.who == Some(who));
        let at = at.ok_or_else(|| Error::request(PlacementError::NoTarget(who.to_string())))?;
        values[at] = *value;
    }
    Ok(Some(values))
}

/// Those of `targets`, by number, whose offer is one that `which` says.
fn those(targets: &[Target<'_>], which: impl Fn(&Offer) -> bool) -> Vec<u16> {
    let ranks = (0..=u16::MAX).zip(targets);
    ranks
        .filter_map(|(rank, target)| which(target.offer).then_some(rank))
        .collect()
}

/// How often each expert was used, as the file `path` says: `[[layer, expert, count], …]`, the counts of one told of again added.
fn read_uses(path: &Path) -> Result<BTreeMap<ExpertKey, u64>> {
    let read = fs::read(path).map_err(|source| {
        Error::request(PlacementError::Read {
            path: path.into(),
            source,
        })
    })?;
    let told: Vec<(u16, u16, u64)> = serde_json::from_slice(&read).map_err(|source| {
        Error::request(PlacementError::Parse {
            path: path.into(),
            source,
        })
    })?;

    let mut uses = BTreeMap::<_, u64>::new();
    for (layer, expert, count) in told {
        let sum = uses.entry(ExpertKey { layer, expert }).or_default();
        *sum = sum.saturating_add(count);
    }
    Ok(uses)
}

/// One of `ranks`, spread evenly over them, if there is any.
fn one_of(key: ExpertKey, ranks: &[u16]) -> Option<u16> {
    let at = mixed(key).checked_rem(ranks.len() as u64)?;
    ranks.get(usize::try_from(at).ok()?).copied()
}

/// One of `ranks`, each as often as its weight in `weights` says against the others' (none if it has none, or one that isn't a
/// finite positive number), if there is any; where none of them has a weight, the last.
fn weighted(key: ExpertKey, ranks: &[u16], weights: &[f64]) -> Option<u16> {
    let given = |rank: u16| {
        let weight = weights.get(usize::from(rank)).copied().unwrap_or(0.0);
        if weight.is_finite() && weight > 0.0 {
            weight
        } else {
            0.0
        }
    };
    // Each as a share of the largest, so that their sum stays finite.
    let largest = ranks.iter().map(|&rank| given(rank)).fold(0.0, f64::max);
    if largest == 0.0 {
        return ranks.last().copied();
    }
    let weight = |rank: u16| given(rank) / largest;
    let total: f64 = ranks.iter().map(|&rank| weight(rank)).sum();
    // Mixed again, so that the choice doesn't follow whether the routing rank gave the expert away.
    let mut point = fraction(
        mixed(key)
            .wrapping_mul(0xFF51_AFD7_ED55_8CCD)
            .rotate_left(29),
    ) * total;
    for &rank in ranks {
        point -= weight(rank);
        if point < 0.0 {
            return Some(rank);
        }
    }
    // Rounding left the point at the end.
    ranks
        .iter()
        .rev()
        .find(|&&rank| weight(rank) > 0.0)
        .copied()
}

/// `key`, mixed, its top bits best.
fn mixed(key: ExpertKey) -> u64 {
    u64::from(key.layer).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ u64::from(key.expert).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
}

/// Whether `key` falls in a share `share` of all experts, spread evenly.
fn in_share(key: ExpertKey, share: f64) -> bool {
    fraction(mixed(key)) < share
}

/// `mixed`'s top bits, the best mixed, as a fraction of the whole range.
fn fraction(mixed: u64) -> f64 {
    #[expect(clippy::cast_precision_loss, reason = "a share needs no more")]
    let at = (mixed >> 11) as f64 / (1_u64 << 53) as f64;
    at
}

/// The placement of the experts of `catalog` that `owners` say, over `ranks` ranks, of which rank 0 routes. Fails, naming the first, if an
/// expert has no owner, or one that isn't there.
pub fn placed<X: Experts>(
    catalog: &ExpertCatalog<X>,
    owners: Owners,
    ranks: usize,
) -> Result<Placement, PlacementError> {
    for (layer, experts) in catalog.layers() {
        let listed = owners.get(&layer).map_or(0, Vec::len);
        if listed < experts.count() {
            return Err(PlacementError::Unassigned {
                layer,
                expert: listed,
            });
        }
    }
    for (layer, owners) in &owners {
        let gone = (owners.iter().enumerate()).find(|(_, rank)| usize::from(**rank) >= ranks);
        if let Some((expert, rank)) = gone {
            return Err(PlacementError::Unknown {
                layer: *layer,
                expert,
                rank: *rank,
                ranks,
            });
        }
    }
    Ok(Placement::new(0, owners))
}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use rheon_testing::folder::Folder;

    use rheon_cluster::{Host, testing::MadeUp};
    use rheon_testing::cause;

    use super::*;
    use crate::{builder::provider::assigned, migrate::fixture::catalog};

    /// The model's device, and a rank for every other of `count` targets.
    fn targets(count: usize) -> Vec<Option<Who>> {
        let gpu = Host::local("desk").device(MadeUp(0)).named("gpu").id();
        let ranks = (1..).map(Who::Rank);
        let who = std::iter::once(gpu.into()).chain(ranks);
        who.take(count).map(Some).collect()
    }

    /// The owners that `placed` gives the fixture's two experts of layer 0, of targets that offer `offers`.
    fn owners(placed: impl AssignExperts, offers: &[Offer]) -> Vec<u16> {
        let who = targets(offers.len());
        assigned(placed, &catalog(), (&who, offers)).unwrap()[&0].clone()
    }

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
        let held: Vec<Offer> = (held.iter())
            .map(|held| Offer::holding(held.iter().map(|&expert| ExpertKey { layer: 0, expert })))
            .collect();
        owners(HelperShare::of(share), &held)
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

    /// An expert goes to those that can run it, of those that hold it; where none can, to one that says why.
    #[test]
    fn a_rank_isnt_given_what_it_cannot_run() {
        let key = |expert| ExpertKey { layer: 0, expert };
        let offer = |refused: &[u16]| Offer {
            refused: (refused.iter())
                .map(|&expert| (key(expert), "too wide".into()))
                .collect(),
            slots: Some(2),
            ..Offer::holding([key(0), key(1)])
        };
        let shared = |offers: &[Offer], share| owners(HelperShare::of(share), offers);
        assert_eq!(shared(&[offer(&[1]), offer(&[])], 0.0), [0, 1]);
        assert_eq!(shared(&[offer(&[]), offer(&[1])], 1.0), [1, 0]);
        assert_eq!(shared(&[offer(&[]), offer(&[0]), offer(&[1])], 1.0), [2, 1]);
        // Neither can run the second: the one that would be given it if both could.
        assert_eq!(shared(&[offer(&[1]), offer(&[1])], 0.0), [0, 0]);
        assert_eq!(shared(&[Offer::default(), offer(&[1])], 0.0), [1, 1]);

        // Nor however much it is used.
        let folder = Folder::new("refused");
        let uses = folder.path().join("uses.json");
        fs::write(&uses, "[[0, 1, 5], [0, 0, 2]]").unwrap();
        let offers = [offer(&[1]), offer(&[])];
        assert_eq!(owners(ByUse::read_from(uses), &offers), [0, 1]);
    }

    #[test]
    fn weights_share_what_several_hold() {
        let keys =
            || (0..48).flat_map(|layer| (0..288).map(move |expert| ExpertKey { layer, expert }));
        let count = |weights: &[f64], rank| {
            keys()
                .filter(|&key| weighted(key, &[1, 2, 3], weights) == Some(rank))
                .count()
        };
        // 13,824 experts over weights 6, 3 and 1 of rank 0's 10.
        let weights = [10.0, 6.0, 3.0, 1.0];
        for (rank, want) in [(1, 8_294), (2, 4_147), (3, 1_382)] {
            let got = count(&weights, rank);
            assert!(
                got.abs_diff(want) < want / 20,
                "rank {rank}: {got}, near {want}"
            );
        }
        // A rank of no weight, or none listed, runs none; where every one has none, the last does.
        assert_eq!(count(&[0.0, 1.0, 0.0], 2) + count(&[0.0, 1.0, 0.0], 3), 0);
        assert_eq!(count(&[0.0, 1.0], 1), 13_824);
        assert_eq!(count(&[0.0; 4], 3), 13_824);
        // Weights too large to add, or not numbers, are as good as their shares, or none.
        let huge = count(&[0.0, f64::MAX, f64::MAX, f64::NAN], 1);
        assert!(huge.abs_diff(6_912) < 6_912 / 20, "{huge}");
        assert_eq!(count(&[0.0, f64::INFINITY, -1.0, 1.0], 3), 13_824);

        // By whom each is given to: the others, once one has a weight, have none.
        let both = (0..2).map(|expert| ExpertKey { layer: 0, expert });
        let held = vec![Offer::holding(both); 3];
        let share = HelperShare::of(1.0).with_weight(Who::Rank(2), 1.0);
        assert_eq!(owners(share.clone(), &held), [2, 2]);
        // Said again, the last holds.
        let other = share.with_weight(Who::Rank(1), 3.0);
        let other = other.with_weight(Who::Rank(2), 0.0);
        assert_eq!(owners(other, &held), [1, 1]);
    }

    /// Whatever is said of somebody that no expert can be given to is refused, by name, as is what is said of the model's device where that
    /// takes no part. One device is another if their handles aren't the same, whatever they are called.
    #[test]
    fn what_is_said_of_no_target_is_refused() {
        let desk = Host::local("desk");
        let (gpu, cores) = (
            desk.device(MadeUp(0)).named("gpu"),
            desk.device(MadeUp(0)).named("cores"),
        );
        let namesake = Host::local("desk").device(MadeUp(0)).named("cores");
        let folder = Folder::new("nobody");
        let uses = folder.path().join("uses.json");
        fs::write(&uses, "[]").unwrap();

        let both = (0..2).map(|expert| ExpertKey { layer: 0, expert });
        let held = vec![Offer::holding(both); 2];
        let beside = [None, Some(Who::from(&cores))];
        let place = |placed: ByUse| {
            let owners = assigned(placed, &catalog(), (&beside, &held));
            owners.map(|owners| owners[&0].clone())
        };
        let by_use = || ByUse::read_from(&uses);
        assert_eq!(place(by_use().with_room_on(&cores, 1)).unwrap(), [0, 0]);
        for (nobody, name) in [
            (Who::from(&gpu), "desk.gpu"),
            (Who::from(&namesake), "desk.cores"),
            (Who::Rank(1), "link.1"),
            (Who::Other("npu".into()), "npu"),
        ] {
            let weighted = HelperShare::default().with_weight(nobody.clone(), 1.0);
            for placed in [
                by_use().with_room_on(nobody, 1),
                by_use().otherwise(weighted),
            ] {
                let error = place(placed).unwrap_err();
                assert_matches!(cause(&error), PlacementError::NoTarget(who) if who == name);
            }
        }
    }

    #[test]
    fn the_most_used_fill_the_ranks_with_room_in_order() {
        let key = |expert| ExpertKey { layer: 0, expert };
        let held = vec![Offer::holding([key(0), key(1)]); 3];
        let folder = Folder::new("uses");
        let uses = folder.path().join("uses.json");
        fs::write(&uses, "[[0, 1, 5], [0, 0, 2]]").unwrap();
        let gpu = Host::local("desk").device(MadeUp(0)).named("gpu").id();
        let who = [
            Some(Who::from(gpu.clone())),
            Some(Who::Rank(1)),
            Some(Who::Rank(2)),
        ];
        let of = |placed: ByUse, offers: &[Offer]| {
            assigned(placed, &catalog(), (&who, offers)).unwrap()[&0].clone()
        };
        let roomy = |rooms: &[usize]| {
            let by_use = ByUse::read_from(&uses);
            who.iter()
                .flatten()
                .zip(rooms)
                .fold(by_use, |by_use, (who, &room)| {
                    by_use.with_room_on(who.clone(), room)
                })
        };
        // The rest goes to the last.
        let rest = || HelperShare::of(1.0).with_weight(Who::Rank(2), 1.0);
        let place = |rooms: &[usize]| of(roomy(rooms).otherwise(rest()), &held);

        // The most used to the first rank with room; the next to the next.
        assert_eq!(place(&[0, 1, 1]), [2, 1]);
        assert_eq!(place(&[2]), [0, 0]);
        // What no room keeps goes where the share and weights say.
        assert_eq!(place(&[0, 1]), [2, 1]);
        assert_eq!(place(&[0]), [2, 2]);

        // Without rooms, as many as each says that it has slots.
        let slots = [None, Some(1), Some(2)].map(|slots| Offer {
            slots,
            ..held[0].clone()
        });
        assert_eq!(of(roomy(&[]), &slots), [2, 1]);
        assert_eq!(of(roomy(&[0, 0, 1]), &slots), [0, 2]);
        // Said of one, the others have none.
        assert_eq!(of(roomy(&[0]), &slots), [0, 0]);

        // Room is for what was used alone: what a recording doesn't tell of, or tells was never used, goes as without one, and what
        // this model doesn't have takes none.
        fs::write(&uses, "[]").unwrap();
        assert_eq!(place(&[0, 2]), [2, 2]);
        fs::write(&uses, "[[7, 0, 9], [0, 9, 9], [0, 1, 1], [0, 0, 0]]").unwrap();
        assert_eq!(place(&[0, 1]), [2, 1]);
        // Counts of two runs, one after the other, are added: expert 0's 2 and 4 are more than expert 1's 5.
        fs::write(&uses, "[[0, 0, 2], [0, 1, 5], [0, 0, 4]]").unwrap();
        assert_eq!(place(&[0, 1]), [1, 2]);
    }

    #[test]
    fn a_placement_names_ranks_that_are_there_for_every_expert() {
        let of =
            |owners: &[(u16, Vec<u16>)]| placed(&catalog(), owners.iter().cloned().collect(), 2);
        assert_eq!(
            of(&[(0, vec![1, 0])]).unwrap(),
            Placement::new(0, [(0, vec![1, 0])].into())
        );
        for (owners, expert) in [(vec![], 0), (vec![(0, vec![1])], 1)] {
            assert_matches!(of(&owners),Err(PlacementError::Unassigned {layer:0,expert:missing}) if missing == expert);
        }
        assert_matches!(
            of(&[(0, vec![1, 2])]),
            Err(PlacementError::Unknown {
                layer: 0,
                expert: 1,
                rank: 2,
                ranks: 2
            })
        );
    }
}
