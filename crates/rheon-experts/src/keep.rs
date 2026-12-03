//! Rules for which experts a store keeps.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use rheon_core::{Error, ExpertKey, Result};

/// A rule for which experts a store keeps. It changes how often experts are read, and never an answer. The same calls give the same
/// answers. The store asks it under its lock.
pub trait Keep: Send {
    /// Comes first: how many experts the store has room for, and the bytes of each room.
    fn begin(&mut self, _rooms: usize, _bytes: usize) {}

    /// A request asked for the experts `ids` of `layer`, each named once, in order. Returns whether [`is_ready`](Self::is_ready)
    /// may now say something else.
    fn used(&mut self, layer: u16, ids: &[u16]) -> bool;

    /// Which of `held` to drop next, by its place. There is at least one. None is in use.
    fn next_to_drop(&mut self, held: &[ExpertKey]) -> usize;

    /// Whether an expert's memory should be [kept ready](rheon_core::Backend::keep_ready) while it is loaded.
    fn is_ready(&self, _key: ExpertKey) -> bool {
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
    fn used(&mut self, layer: u16, ids: &[u16]) -> bool {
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

/// How many experts a group may have.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Most {
    /// That many.
    Experts(usize),
    /// As many as fit into these bytes, each counted as the store's largest.
    Bytes(usize),
}

/// What [`Popular`] goes by. A step is a request of one layer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Popularity {
    /// The size of the group that is kept.
    pub most: Most,
    /// After how many steps of its layer a use counts half.
    pub half_life: f64,
    /// After how many steps the group is chosen anew.
    pub every: u64,
    /// How many times as popular an expert has to be as one of the group, to take its place.
    pub margin: f64,
    /// Whether the group's memory is kept ready, too.
    pub ready: bool,
}

impl Popularity {
    fn check(&self) -> Result<()> {
        let fits =
            self.half_life > 0.0 && self.every > 0 && (1.0..f64::INFINITY).contains(&self.margin);
        if fits {
            Ok(())
        } else {
            Err(Error::InvalidConfig(format!("{self:?}")))
        }
    }
}

/// Keeps a group of experts that are used the most. Uses fade, and the group is chosen anew now and then. Among the others, `K`
/// decides. One of the group is dropped only if nothing else can be, and then the one that is used the least.
#[derive(Clone, Debug)]
pub struct Popular<K = Recent> {
    by: Popularity,
    others: K,
    /// How often each expert was used, as it counts at a step of its layer.
    uses: BTreeMap<ExpertKey, (f64, u64)>,
    /// Each layer's steps.
    steps: HashMap<u16, u64>,
    /// The most steps of any layer.
    newest: u64,
    /// How many the group may have.
    places: usize,
    group: BTreeSet<ExpertKey>,
}

impl<K: Keep> Popular<K> {
    /// Keeps the popular by `by`, and lets `others` decide about all others. Fails for a half-life or a number of steps of zero, and
    /// a margin below one.
    pub fn new(by: Popularity, others: K) -> Result<Self> {
        by.check()?;
        Ok(Self {
            by,
            others,
            uses: BTreeMap::new(),
            steps: HashMap::new(),
            newest: 0,
            places: 0,
            group: BTreeSet::new(),
        })
    }

    /// The group that is kept, loaded or not.
    pub fn group(&self) -> impl Iterator<Item = ExpertKey> {
        self.group.iter().copied()
    }

    /// How popular an expert is now, at its layer's step.
    fn popularity(&self, key: ExpertKey) -> f64 {
        let Some(&(count, at)) = self.uses.get(&key) else {
            return 0.0;
        };
        let passed = self.steps.get(&key.layer).map_or(0, |now| now - at);
        self.faded(count, passed)
    }

    #[expect(clippy::cast_precision_loss, reason = "steps are few")]
    fn faded(&self, count: f64, steps: u64) -> f64 {
        count * (-(steps as f64) / self.by.half_life).exp2()
    }

    /// Chooses the group: the most popular, but those of the group only go for what is `margin` times as popular.
    fn choose(&mut self) -> bool {
        let mut ranked: Vec<_> = self
            .uses
            .keys()
            .map(|&key| {
                let stays = if self.group.contains(&key) {
                    self.by.margin
                } else {
                    1.0
                };
                (self.popularity(key) * stays, key)
            })
            .collect();
        ranked.sort_by(|(a, first), (b, second)| b.total_cmp(a).then(first.cmp(second)));
        let group = ranked
            .iter()
            .take(self.places)
            .map(|(_, key)| *key)
            .collect();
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

    fn used(&mut self, layer: u16, ids: &[u16]) -> bool {
        let others = self.others.used(layer, ids);
        let step = self.steps.entry(layer).or_default();
        *step += 1;
        let step = *step;
        for &expert in ids {
            let key = ExpertKey { layer, expert };
            let count = self.popularity(key) + 1.0;
            self.uses.insert(key, (count, step));
        }
        if step <= self.newest {
            return others;
        }
        self.newest = step;
        let changed = step.is_multiple_of(self.by.every) && self.choose();
        others || (changed && self.by.ready)
    }

    fn next_to_drop(&mut self, held: &[ExpertKey]) -> usize {
        let (places, rest): (Vec<_>, Vec<_>) = held
            .iter()
            .enumerate()
            .filter(|(_, key)| !self.group.contains(key))
            .unzip();
        if let Some(&at) = places.get(self.others_choice(&rest)) {
            return at;
        }
        let popularity = held.iter().map(|&key| self.popularity(key)).enumerate();
        let least = popularity.min_by(|(_, a), (_, b)| a.total_cmp(b));
        least.map_or(0, |(at, _)| at)
    }

    fn is_ready(&self, key: ExpertKey) -> bool {
        self.others.is_ready(key) || (self.by.ready && self.group.contains(&key))
    }
}

impl<K: Keep> Popular<K> {
    fn others_choice(&mut self, rest: &[ExpertKey]) -> usize {
        if rest.is_empty() {
            0
        } else {
            self.others.next_to_drop(rest)
        }
    }
}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use super::{Error, ExpertKey, Keep, Most, Popular, Popularity, Recent};

    const fn key(layer: u16, expert: u16) -> ExpertKey {
        ExpertKey { layer, expert }
    }

    const BY: Popularity = Popularity {
        most: Most::Experts(2),
        half_life: 8.0,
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
            rule.used(0, ids);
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
            half_life: 2.0,
            every: 1,
            ..BY
        });
        run(&mut rule, &[&[1], &[1]]);
        assert_eq!(group(&rule), [1]);
        let count = rule.popularity(key(0, 1));
        assert!((count - (1.0 + 0.5_f64.sqrt())).abs() < 1e-12, "{count}");
        run(&mut rule, &[&[], &[], &[2]]);
        assert_eq!(group(&rule), [2]);
        assert!((rule.popularity(key(0, 2)) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn a_newcomer_has_to_be_clearly_more_popular() {
        let by = Popularity {
            most: Most::Experts(1),
            half_life: f64::INFINITY,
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

    /// Layers are compared by their own steps: one that isn't asked doesn't fade.
    #[test]
    fn each_layer_has_its_own_steps() {
        let by = Popularity {
            most: Most::Experts(1),
            half_life: 1.0,
            every: 1,
            ..BY
        };
        let mut rule = popular(by);
        rule.used(1, &[5]);
        for _ in 0..3 {
            rule.used(0, &[]);
        }
        rule.used(0, &[6]);
        assert!((rule.popularity(key(1, 5)) - 1.0).abs() < 1e-12);
        rule.used(1, &[]);
        assert!((rule.popularity(key(1, 5)) - 0.5).abs() < 1e-12);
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
        assert!(!rule.used(0, &[1, 2]));
        assert!(!rule.is_ready(key(0, 1)));
        assert!(rule.used(0, &[1, 2]));
        assert!(rule.is_ready(key(0, 1)) && !rule.is_ready(key(0, 3)));
        assert!(!rule.used(0, &[3]));
        // Chosen again, but the same.
        assert!(!rule.used(0, &[1, 2]));
        let mut rule = popular(BY);
        assert!((0..9).all(|_| !rule.used(0, &[1, 2])));
        assert!(!rule.is_ready(key(0, 1)));
    }

    #[test]
    fn settings_that_mean_nothing_are_refused() {
        let nan = f64::NAN;
        for by in [
            Popularity {
                half_life: 0.0,
                ..BY
            },
            Popularity {
                half_life: nan,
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
