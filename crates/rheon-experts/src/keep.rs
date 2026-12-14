//! Rules for which experts a store keeps.

use std::collections::{BTreeSet, HashMap};

use rheon_core::{Error, ExpertKey, Priority, Result};

use crate::counts::{Counts, Fading};

/// A rule for which experts a store keeps. It changes how often experts are read, and never an answer. The same calls give the same
/// answers. The store asks it under its lock.
#[diagnostic::on_unimplemented(
    message = "`{Self}` isn't a rule of which experts a store keeps",
    label = "a rule implements `Keep`"
)]
pub trait Keep: Send {
    /// Comes first: how many experts the store has room for, and the bytes of each room.
    fn begin(&mut self, _rooms: usize, _bytes: usize) {}

    /// A request asked for the experts `ids` of `layer`, each named once, in order. Returns whether [`is_ready`](Self::is_ready)
    /// may now say something else.
    fn used(&mut self, layer: u16, ids: &[u16], priority: Priority) -> bool;

    /// The same for a step of `rows` rows, of which each expert is used by so many. For rules that count rows, and not
    /// requests. By default, every expert counts the same.
    fn used_by(
        &mut self,
        layer: u16,
        rows: usize,
        uses: &[(u16, usize)],
        priority: Priority,
    ) -> bool {
        let _ = rows;
        let ids: Vec<_> = uses.iter().map(|(expert, _)| *expert).collect();
        self.used(layer, &ids, priority)
    }

    /// Which of `held` to drop next, by its place. There is at least one. None is in use.
    fn next_to_drop(&mut self, held: &[ExpertKey]) -> usize;

    /// Whether an expert's memory should be [kept ready](rheon_core::Backend::keep_ready) while it is loaded.
    fn is_ready(&self, _key: ExpertKey) -> bool {
        false
    }

    /// Whether the rule means to keep an expert, so that work with it may start before it's known to be needed.
    fn stays(&self, _key: ExpertKey) -> bool {
        false
    }
}

/// Drops the least recently used.
#[derive(Clone, Debug, Default)]
pub struct Recent {
    used: HashMap<ExpertKey, u64>,
    now: u64,
}

impl Keep for Recent {
    fn used(&mut self, layer: u16, ids: &[u16], _priority: Priority) -> bool {
        self.now += 1;
        for &expert in ids {
            self.used.insert(ExpertKey { layer, expert }, self.now);
        }
        false
    }

    fn next_to_drop(&mut self, held: &[ExpertKey]) -> usize {
        let used = held.iter().map(|key| self.used.get(key).copied());
        let oldest = used.enumerate().min_by_key(|(_, used)| *used);
        oldest.map_or(0, |(at, _)| at)
    }
}

/// Drops what is used the least, as uses fade. Rows of a step count as if they came one after another, each with every expert's share of
/// the step's picks.
#[derive(Clone, Debug)]
pub struct Faded(Counts);

impl Faded {
    /// Uses fade as `by` says. Fails if that [means nothing](Fading::check).
    pub fn new(by: Fading) -> Result<Self> {
        Counts::new(by).map(Self)
    }
}

impl Keep for Faded {
    fn used(&mut self, layer: u16, ids: &[u16], priority: Priority) -> bool {
        self.used_by(layer, 1, &each(ids), priority)
    }

    fn used_by(
        &mut self,
        layer: u16,
        rows: usize,
        uses: &[(u16, usize)],
        priority: Priority,
    ) -> bool {
        if priority == Priority::Demand {
            self.0.rows(layer, rows, uses);
        }
        false
    }

    fn next_to_drop(&mut self, held: &[ExpertKey]) -> usize {
        least(&self.0, held)
    }
}

/// One row uses each.
fn each(ids: &[u16]) -> Vec<(u16, usize)> {
    ids.iter().map(|&expert| (expert, 1)).collect()
}

/// The place of the one that is used the least.
fn least(counts: &Counts, held: &[ExpertKey]) -> usize {
    let counts = held.iter().map(|&key| counts.of(key)).enumerate();
    let least = counts.min_by(|(_, a), (_, b)| a.total_cmp(b));
    least.map_or(0, |(at, _)| at)
}

/// How many experts a group may have.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Most {
    /// That many.
    Experts(usize),
    /// As many as fit into these bytes, each counted as the store's largest record. What a device needs beside it isn't counted.
    Bytes(usize),
}

/// What [`Popular`] goes by. A step of a layer is a request of it that isn't a guess.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Popularity {
    /// The size of the group that is kept.
    pub most: Most,
    /// How uses fade.
    pub fading: Fading,
    /// After how many steps of each layer, on average, the group is chosen anew.
    pub every: u64,
    /// How many times as popular an expert has to be as one of the group, to take its place.
    pub margin: f64,
    /// Whether the group's memory is kept ready, too.
    pub ready: bool,
}

/// Keeps a group of experts that are used the most. Uses fade, and the group is chosen anew now and then. Among the others, `K`
/// decides. One of the group is dropped only if nothing else can be, and then the one that is used the least.
#[derive(Clone, Debug)]
pub struct Popular<K = Recent> {
    by: Popularity,
    others: K,
    uses: Counts,
    /// Steps of all layers since the group was chosen.
    since: u64,
    /// How many the group may have.
    places: usize,
    group: BTreeSet<ExpertKey>,
}

impl<K: Keep> Popular<K> {
    /// Keeps the popular by `by`, and lets `others` decide about all others. Fails if uses fade in a way that
    /// [means nothing](Fading::check), for a number of steps of zero, and for a margin below one or without end.
    pub fn new(by: Popularity, others: K) -> Result<Self> {
        if by.every == 0 || !(1.0..f64::INFINITY).contains(&by.margin) {
            return Err(Error::InvalidConfig(format!("{by:?}")));
        }
        Ok(Self {
            uses: Counts::new(by.fading)?,
            by,
            others,
            since: 0,
            places: 0,
            group: BTreeSet::new(),
        })
    }

    /// The group that is kept, loaded or not.
    pub fn group(&self) -> impl Iterator<Item = ExpertKey> {
        self.group.iter().copied()
    }

    /// Chooses the group: the most popular, but those of the group only go for what is `margin` times as popular.
    fn choose(&mut self) -> bool {
        let ranked = self.uses.all().map(|(key, popularity)| {
            let stays = self.group.contains(&key);
            let margin = if stays { self.by.margin } else { 1.0 };
            ((popularity * margin).min(f64::MAX), stays, popularity, key)
        });
        let mut ranked: Vec<_> = ranked.collect();
        if self.places < ranked.len() {
            ranked.select_nth_unstable_by(self.places, |a, b| {
                let most = b.0.total_cmp(&a.0).then(b.1.cmp(&a.1));
                most.then(b.2.total_cmp(&a.2)).then(a.3.cmp(&b.3))
            });
        }
        let group = ranked.iter().take(self.places).map(|r| r.3).collect();
        let changed = group != self.group;
        self.group = group;
        changed
    }
}

impl<K: Keep> Keep for Popular<K> {
    fn begin(&mut self, rooms: usize, bytes: usize) {
        self.places = match self.by.most {
            Most::Experts(experts) => experts,
            Most::Bytes(most) => most / bytes.max(1),
        };
        self.others.begin(rooms, bytes);
    }

    fn used(&mut self, layer: u16, ids: &[u16], priority: Priority) -> bool {
        self.used_by(layer, 1, &each(ids), priority)
    }

    fn used_by(
        &mut self,
        layer: u16,
        rows: usize,
        uses: &[(u16, usize)],
        priority: Priority,
    ) -> bool {
        let others = self.others.used_by(layer, rows, uses, priority);
        if priority == Priority::Prefetch {
            return others;
        }
        self.uses.rows(layer, rows, uses);
        self.since += 1;
        let layers = self.uses.layers() as u64;
        if self.since < self.by.every.saturating_mul(layers) {
            return others;
        }
        self.since = 0;
        let changed = self.choose();
        others || (changed && self.by.ready)
    }

    fn next_to_drop(&mut self, held: &[ExpertKey]) -> usize {
        let (places, rest): (Vec<_>, Vec<_>) = held
            .iter()
            .enumerate()
            .filter(|(_, key)| !self.group.contains(key))
            .unzip();
        if rest.is_empty() {
            return least(&self.uses, held);
        }
        let dropped = self.others.next_to_drop(&rest);
        places.get(dropped).or(places.first()).copied().unwrap_or(0)
    }

    fn is_ready(&self, key: ExpertKey) -> bool {
        self.others.is_ready(key) || (self.by.ready && self.group.contains(&key))
    }

    fn stays(&self, key: ExpertKey) -> bool {
        self.group.contains(&key) || self.others.stays(key)
    }
}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use super::{
        Error, ExpertKey, Faded, Fading, Keep, Most, Popular, Popularity, Priority, Recent,
    };

    const fn key(layer: u16, expert: u16) -> ExpertKey {
        ExpertKey { layer, expert }
    }

    const BY: Popularity = Popularity {
        most: Most::Experts(2),
        fading: Fading::once(8.0),
        every: 4,
        margin: 1.0,
        ready: false,
    };

    fn popular(by: Popularity) -> Popular {
        let mut rule = Popular::new(by, Recent::default()).unwrap();
        rule.begin(10, 100);
        rule
    }

    fn group(rule: &Popular) -> Vec<u16> {
        rule.group().map(|key| key.expert).collect()
    }

    /// Uses each of `steps` in turn, in layer 0.
    fn run(rule: &mut impl Keep, steps: &[&[u16]]) {
        for ids in steps {
            rule.used(0, ids, Priority::Demand);
        }
    }

    #[test]
    fn the_least_recent_goes_first_and_what_was_never_used_before_it() {
        let mut rule = Recent::default();
        run(&mut rule, &[&[1, 2], &[3], &[1]]);
        let drop = |rule: &mut Recent, experts: &[u16]| {
            let held: Vec<_> = experts.iter().map(|&e| key(0, e)).collect();
            experts[rule.next_to_drop(&held)]
        };
        assert_eq!(drop(&mut rule, &[1, 2, 3]), 2);
        assert_eq!(drop(&mut rule, &[1, 3]), 3);
        assert_eq!(drop(&mut rule, &[1, 9, 2]), 9);
        // Of two that are alike, the first.
        assert_eq!(drop(&mut rule, &[8, 7]), 8);
    }

    #[test]
    fn the_least_used_goes_first_as_uses_fade() {
        let mut rule = Faded::new(Fading::once(1.0)).unwrap();
        run(&mut rule, &[&[1, 2], &[1], &[3], &[2]]);
        let drop = |rule: &mut Faded, experts: &[u16]| {
            let held: Vec<_> = experts.iter().map(|&e| key(0, e)).collect();
            experts[rule.next_to_drop(&held)]
        };
        // 1 counts 3/8, 3 counts 1/2 and 2 counts 9/8.
        assert_eq!(drop(&mut rule, &[2, 3, 1]), 1);
        assert_eq!(drop(&mut rule, &[2, 3]), 3);
        assert_eq!(drop(&mut rule, &[2, 9, 1]), 9);
        // Guesses don't count.
        rule.used(0, &[1], Priority::Prefetch);
        assert_eq!(drop(&mut rule, &[2, 3, 1]), 1);
    }

    /// Both rules together: the group stays, and the others go by theirs.
    #[test]
    fn others_go_by_their_own_rule() {
        let others = Faded::new(Fading::once(f64::INFINITY)).unwrap();
        let mut rule = Popular::new(
            Popularity {
                most: Most::Experts(1),
                ..BY
            },
            others,
        )
        .unwrap();
        rule.begin(4, 1);
        run(&mut rule, &[&[1, 2], &[1, 2], &[1], &[3]]);
        assert_eq!(rule.group().collect::<Vec<_>>(), [key(0, 1)]);
        // The most recent, but used the least of all that aren't kept.
        let held = [1, 2, 3].map(|expert| key(0, expert));
        assert_eq!(rule.next_to_drop(&held), 2);
    }

    #[test]
    fn the_most_used_are_kept_though_others_are_more_recent() {
        let mut rule = popular(BY);
        run(&mut rule, &[&[1, 2], &[1, 2], &[1, 2], &[3, 4]]);
        assert_eq!(group(&rule), [1, 2]);
        // 2 is the least recent, but 3 goes, as it comes first of those that aren't kept.
        run(&mut rule, &[&[3, 4]]);
        let held = [2, 1, 3, 4].map(|e| key(0, e));
        assert_eq!(rule.next_to_drop(&held), 2);
        // Nothing but the group: the one that is used the least.
        run(&mut rule, &[&[1]]);
        assert_eq!(rule.next_to_drop(&held[..2]), 0);
    }

    #[test]
    fn the_group_is_chosen_only_now_and_then() {
        let mut rule = popular(BY);
        run(&mut rule, &[&[1], &[1], &[1]]);
        assert_eq!(group(&rule), [0; 0]);
        run(&mut rule, &[&[2]]);
        assert_eq!(group(&rule), [1, 2]);
        run(&mut rule, &[&[3], &[3], &[3]]);
        assert_eq!(group(&rule), [1, 2]);
        run(&mut rule, &[&[3]]);
        assert_eq!(group(&rule), [1, 3]);
    }

    /// Two uses long ago are less than one now.
    #[test]
    fn uses_fade() {
        let mut rule = popular(Popularity {
            most: Most::Experts(1),
            fading: Fading::once(2.0),
            every: 1,
            ..BY
        });
        run(&mut rule, &[&[1], &[1]]);
        assert_eq!(group(&rule), [1]);
        run(&mut rule, &[&[], &[], &[2]]);
        assert_eq!(group(&rule), [2]);
    }

    #[test]
    fn a_newcomer_has_to_be_clearly_more_popular() {
        let by = Popularity {
            most: Most::Experts(1),
            fading: Fading::once(f64::INFINITY),
            every: 1,
            margin: 2.0,
            ready: false,
        };
        let mut rule = popular(by);
        run(&mut rule, &[&[1], &[1], &[2], &[2], &[2], &[2]]);
        // Twice as popular is as good, and then the lower number wins.
        assert_eq!(group(&rule), [1]);
        run(&mut rule, &[&[2]]);
        assert_eq!(group(&rule), [2]);
    }

    /// Not only of the layer that leads: that one may stop.
    #[test]
    fn the_group_is_chosen_after_steps_of_any_layer() {
        let by = Popularity { every: 2, ..BY };
        let mut rule = popular(by);
        for _ in 0..40 {
            rule.used(1, &[9], Priority::Demand);
        }
        let of = |rule: &Popular| rule.group().collect::<Vec<_>>();
        assert_eq!(of(&rule), [key(1, 9)]);
        for _ in 0..4 {
            rule.used(0, &[5], Priority::Demand);
        }
        assert_eq!(of(&rule), [key(0, 5), key(1, 9)]);
    }

    #[test]
    fn guesses_are_no_uses() {
        let mut rule = popular(BY);
        for _ in 0..9 {
            rule.used(0, &[3], Priority::Prefetch);
        }
        assert_eq!(group(&rule), [0; 0]);
        run(&mut rule, &[&[1], &[1], &[2], &[1]]);
        assert_eq!(group(&rule), [1, 2]);
    }

    /// Two of the group that are boosted beyond all numbers are still told apart.
    #[test]
    fn a_huge_margin_keeps_the_order_within_the_group() {
        let by = Popularity {
            most: Most::Experts(1),
            fading: Fading::once(f64::INFINITY),
            every: 1,
            margin: f64::MAX,
            ready: false,
        };
        let mut rule = popular(by);
        rule.places = 2;
        run(&mut rule, &[&[1, 2], &[2], &[2]]);
        rule.places = 1;
        run(&mut rule, &[&[]]);
        assert_eq!(group(&rule), [2]);
    }

    #[test]
    fn a_groups_size_is_in_experts_or_bytes() {
        for (most, want) in [
            (Most::Experts(3), 3),
            (Most::Bytes(399), 3),
            (Most::Bytes(99), 0),
            (Most::Experts(0), 0),
            // More than there are.
            (Most::Experts(50), 4),
        ] {
            let mut rule = popular(Popularity { most, ..BY });
            run(&mut rule, &[&[1, 2, 3, 4][..]; 4]);
            assert_eq!(group(&rule).len(), want, "{most:?}");
        }
    }

    #[test]
    fn it_says_when_what_is_ready_changed() {
        let by = Popularity {
            every: 2,
            ready: true,
            ..BY
        };
        let mut rule = popular(by);
        assert!(!rule.used(0, &[1, 2], Priority::Demand));
        assert!(!rule.is_ready(key(0, 1)));
        assert!(rule.used(0, &[1, 2], Priority::Demand));
        assert!(rule.is_ready(key(0, 1)) && !rule.is_ready(key(0, 3)));
        assert!(!rule.used(0, &[3], Priority::Demand));
        // Chosen again, but the same.
        assert!(!rule.used(0, &[1, 2], Priority::Demand));
        let mut rule = popular(BY);
        assert!((0..9).all(|_| !rule.used(0, &[1, 2], Priority::Demand)));
        assert!(!rule.is_ready(key(0, 1)));
    }

    #[test]
    fn settings_that_mean_nothing_are_refused() {
        let nan = f64::NAN;
        for by in [
            Popularity {
                fading: Fading::once(0.0),
                ..BY
            },
            Popularity {
                fading: Fading::once(nan),
                ..BY
            },
            Popularity { every: 0, ..BY },
            Popularity { margin: 0.9, ..BY },
            Popularity { margin: nan, ..BY },
        ] {
            let got = Popular::new(by, Recent::default());
            assert_matches!(got, Err(Error::InvalidConfig(_)), "{by:?}");
        }
    }
}
