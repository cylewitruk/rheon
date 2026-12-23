//! Counts of uses that fade.

use std::f64::consts::LN_2;

use crate::PolicyError;
use rheon_core::{Error, ExpertKey, Result};

/// How uses fade. There are two counts, so that what is used now and what is used often both show.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fading {
    /// After how many steps of its layer a use counts half, in each of the two counts.
    pub half_lives: [f64; 2],
    /// How much the second count counts, next to the first.
    pub weight: f64,
}

impl Fading {
    /// One count.
    pub const fn once(half_life: f64) -> Self {
        Self {
            half_lives: [half_life; 2],
            weight: 0.0,
        }
    }

    /// Fails for a half-life of zero, and a weight below zero or without end.
    pub fn check(&self) -> Result<()> {
        let weight = (0.0..f64::INFINITY).contains(&self.weight);
        if weight && self.half_lives.iter().all(|&steps| steps > 0.0) {
            Ok(())
        } else {
            Err(Error::request(PolicyError::Fading { settings: *self }))
        }
    }
}

/// What counted at a step of a layer.
#[derive(Clone, Copy, Debug, Default)]
struct Count {
    counts: [f64; 2],
    at: u64,
}

/// A layer's steps, and its experts' counts.
#[derive(Clone, Debug, Default)]
struct Layer {
    step: u64,
    /// How many times its counts changed.
    changes: u64,
    /// By expert. One that was never used is missing, or counts nothing.
    experts: Vec<Count>,
}

/// How often experts were used: the two counts' weighted mean. Each layer has its own steps.
#[derive(Clone, Debug)]
pub struct Counts {
    by: Fading,
    /// By layer.
    layers: Vec<Layer>,
}

impl Counts {
    /// No uses yet. Fails if `by` [does](Fading::check).
    pub fn new(by: Fading) -> Result<Self> {
        by.check()?;
        Ok(Self {
            by,
            layers: Vec::new(),
        })
    }

    /// A step of `layer` of `rows` rows, of which each expert is used by so many: so many steps of one row, in each of which an expert
    /// counts as much as its share of the rows.
    #[expect(clippy::cast_precision_loss, reason = "rows are few")]
    pub fn rows(&mut self, layer: u16, rows: usize, uses: &[(u16, usize)]) {
        let by = self.by;
        let layer = grown(&mut self.layers, layer);
        layer.step += rows as u64;
        layer.changes += 1;
        let rows = rows as f64;
        // What a use in every row counts after the last of them.
        let every = by.half_lives.map(|steps| {
            let one = -LN_2 / steps;
            if one == 0.0 {
                rows
            } else {
                (one * rows).exp_m1() / one.exp_m1()
            }
        });
        for &(expert, used) in uses {
            let share = used as f64 / rows;
            let count = grown(&mut layer.experts, expert);
            let before = faded(by, *count, layer.step);
            *count = Count {
                counts: [0, 1].map(|at| share.mul_add(every[at], before[at])),
                at: layer.step,
            };
        }
    }

    /// A step of one row of `layer`, which uses experts `ids`.
    #[cfg(test)]
    fn step(&mut self, layer: u16, ids: &[u16]) {
        let uses: Vec<_> = ids.iter().map(|&expert| (expert, 1)).collect();
        self.rows(layer, 1, &uses);
    }

    /// How often `key` was used, as it counts now.
    pub fn of(&self, key: ExpertKey) -> f64 {
        let layer = self.layers.get(usize::from(key.layer));
        let count = layer.and_then(|layer| {
            let count = layer.experts.get(usize::from(key.expert))?;
            Some(self.sum(*count, layer.step))
        });
        count.unwrap_or(0.0)
    }

    fn sum(&self, count: Count, step: u64) -> f64 {
        let [first, second] = faded(self.by, count, step);
        // As shares of both, which have no overflow.
        let all = 1.0 + self.by.weight;
        (self.by.weight / all).mul_add(second, first / all)
    }

    /// Those that were used, in order, with how often.
    pub fn all(&self) -> impl Iterator<Item = (ExpertKey, f64)> {
        (0..=u16::MAX)
            .zip(&self.layers)
            .flat_map(move |(layer, of)| {
                let used = (0..=u16::MAX).zip(&of.experts);
                let used = used.filter(|(_, count)| count.at > 0);
                used.map(move |(expert, count)| {
                    let key = ExpertKey { layer, expert };
                    (key, self.sum(*count, of.step))
                })
            })
    }

    /// A count that changes whenever any of `layer`'s counts may have.
    pub fn changes(&self, layer: u16) -> u64 {
        self.layers
            .get(usize::from(layer))
            .map_or(0, |layer| layer.changes)
    }

    /// How many layers had steps.
    pub fn layers(&self) -> usize {
        self.layers.iter().filter(|layer| layer.step > 0).count()
    }
}

/// `count` at `step`.
#[expect(clippy::cast_precision_loss, reason = "steps are few")]
fn faded(by: Fading, count: Count, step: u64) -> [f64; 2] {
    let passed = (step - count.at) as f64;
    [0, 1].map(|at| count.counts[at] * (-passed / by.half_lives[at]).exp2())
}

/// Entry `at` of `of`, which grows as far as it needs to.
fn grown<T: Clone + Default>(of: &mut Vec<T>, at: u16) -> &mut T {
    let at = usize::from(at);
    if of.len() <= at {
        of.resize(at + 1, T::default());
    }
    &mut of[at]
}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use super::{Counts, Error, ExpertKey, Fading};

    const fn key(layer: u16, expert: u16) -> ExpertKey {
        ExpertKey { layer, expert }
    }

    #[track_caller]
    fn same(got: f64, want: f64) {
        assert!((got - want).abs() < 1e-12, "{got} instead of {want}");
    }

    #[test]
    fn uses_fade_by_each_layers_own_steps() {
        let mut counts = Counts::new(Fading::once(2.0)).unwrap();
        counts.step(0, &[1]);
        counts.step(0, &[1]);
        same(counts.of(key(0, 1)), 1.0 + 0.5_f64.sqrt());
        counts.step(3, &[1]);
        for _ in 0..2 {
            counts.step(0, &[]);
        }
        same(counts.of(key(0, 1)), f64::midpoint(1.0, 0.5_f64.sqrt()));
        same(counts.of(key(3, 1)), 1.0);
        for unused in [key(0, 0), key(0, 9), key(2, 1), key(9, 9)] {
            same(counts.of(unused), 0.0);
        }
        assert_eq!(counts.layers(), 2);
    }

    /// Rows of one step count as rows of one each do.
    #[test]
    fn rows_of_a_step_count_like_steps() {
        let by = Fading {
            half_lives: [2.0, 64.0],
            weight: 0.5,
        };
        // Expert 1 has every row, expert 2 every other, and expert 3 had one before.
        let rows = 40;
        let [mut together, mut apart] = [(); 2].map(|()| Counts::new(by).unwrap());
        for counts in [&mut together, &mut apart] {
            counts.step(0, &[3]);
        }
        together.rows(0, rows, &[(1, rows), (2, rows / 2)]);
        for row in 0..rows {
            let ids: &[u16] = if row % 2 == 0 { &[1, 2] } else { &[1] };
            apart.step(0, ids);
        }
        let of = |counts: &Counts, expert| counts.of(key(0, expert));
        same(of(&together, 1), of(&apart, 1));
        same(of(&together, 3), of(&apart, 3));
        // In a step of many rows, nobody says which rows came last.
        let half = of(&together, 2) / of(&together, 1);
        assert!((0.45..0.56).contains(&half), "{half}");
        // Half of two rows, as if each had half: ½ · ½ + ½. Without end, uses are added up.
        let mut halves = Counts::new(Fading::once(1.0)).unwrap();
        halves.rows(0, 2, &[(4, 1)]);
        same(of(&halves, 4), 0.75);
        let mut sums = Counts::new(Fading::once(f64::INFINITY)).unwrap();
        sums.rows(0, 7, &[(4, 3)]);
        sums.rows(0, 2, &[(4, 2)]);
        same(of(&sums, 4), 5.0);
    }

    #[test]
    fn both_counts_add_up() {
        let by = Fading {
            half_lives: [1.0, 2.0],
            weight: 0.5,
        };
        let mut counts = Counts::new(by).unwrap();
        counts.step(0, &[4]);
        same(counts.of(key(0, 4)), 1.0);
        counts.step(0, &[]);
        counts.step(0, &[4]);
        same(counts.of(key(0, 4)), (1.25 + 0.5 * 1.5) / 1.5);
    }

    #[test]
    fn a_huge_weight_still_tells_counts_apart() {
        let by = Fading {
            half_lives: [1.0, f64::INFINITY],
            weight: f64::MAX,
        };
        let mut counts = Counts::new(by).unwrap();
        counts.step(0, &[1, 2]);
        counts.step(0, &[2]);
        assert!(counts.of(key(0, 1)) < counts.of(key(0, 2)));
    }

    #[test]
    fn the_last_ids_are_counted() {
        let last = u16::MAX;
        let mut counts = Counts::new(Fading::once(1.0)).unwrap();
        counts.step(last, &[last]);
        let all: Vec<_> = counts.all().collect();
        assert_eq!(all, [(key(last, last), 1.0)]);
    }

    #[test]
    fn all_are_those_that_were_used_in_order() {
        let mut counts = Counts::new(Fading::once(1.0)).unwrap();
        counts.step(2, &[5]);
        counts.step(0, &[7, 1]);
        counts.step(0, &[]);
        let all: Vec<_> = counts.all().collect();
        assert_eq!(all, [(key(0, 1), 0.5), (key(0, 7), 0.5), (key(2, 5), 1.0)]);
    }

    #[test]
    fn fading_that_means_nothing_is_refused() {
        let by = |first, second, weight| Fading {
            half_lives: [first, second],
            weight,
        };
        by(0.1, f64::INFINITY, 0.0).check().unwrap();
        for by in [
            by(0.0, 1.0, 1.0),
            by(1.0, -1.0, 1.0),
            by(f64::NAN, 1.0, 1.0),
            by(1.0, 1.0, -0.1),
            by(1.0, 1.0, f64::NAN),
            by(1.0, 1.0, f64::INFINITY),
        ] {
            assert_matches!(Counts::new(by), Err(Error::Request(_)), "{by:?}");
        }
    }
}
