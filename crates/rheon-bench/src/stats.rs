//! Comparing times. A block is one data point: samples of one block depend on each other.

use serde::{Deserialize, Serialize};

/// Numbers drawn from a seed, always the same ones.
#[derive(Clone, Debug)]
pub struct Draws(u64);

impl Draws {
    /// Those of `seed`.
    pub const fn new(seed: u64) -> Self {
        Self(seed)
    }

    /// The next 64 bits (`SplitMix64`).
    pub const fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A number below `n`, which is above 0.
    pub fn below(&mut self, n: usize) -> usize {
        let wide = u128::from(self.next()) * (n as u128);
        usize::try_from(wide >> 64).unwrap_or(0)
    }

    /// Puts `items` in a random order.
    pub fn shuffle<T>(&mut self, items: &mut [T]) {
        for last in (1..items.len()).rev() {
            items.swap(last, self.below(last + 1));
        }
    }
}

/// For each of `blocks` blocks, whether the second of a pair goes first. Both orders are equally frequent. If the number is odd,
/// which has one more is drawn.
pub fn orders(blocks: usize, draws: &mut Draws) -> Vec<bool> {
    let more = draws.below(2);
    let mut swapped: Vec<bool> = (0..blocks).map(|block| block % 2 == more).collect();
    draws.shuffle(&mut swapped);
    swapped
}

/// Value `share` (0 to 1) of the way through `values`, in order. `None` without values.
pub fn quantile(values: &[f64], share: f64) -> Option<f64> {
    let mut values = values.to_vec();
    values.sort_by(f64::total_cmp);
    let last = values.len().checked_sub(1)?;
    let at = share.clamp(0.0, 1.0) * last as f64;
    let low = at.floor();
    let (from, to) = (values[low as usize], values[(at.ceil()) as usize]);
    Some(from + (to - from) * (at - low))
}

/// An estimate, and where the truth is with 95% confidence.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Interval {
    /// The estimate.
    pub estimate: f64,
    /// Its lower end.
    pub low: f64,
    /// Its upper end.
    pub high: f64,
}

/// Student's t for 95%, two-sided, by degrees of freedom from 1.
const T95: [f64; 30] = [
    12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160,
    2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056,
    2.052, 2.048, 2.045, 2.042,
];

/// The mean of `values`, with Student's interval. `None` with fewer than two.
pub fn mean(values: &[f64]) -> Option<Interval> {
    let count = values.len();
    if count < 2 {
        return None;
    }
    let n = count as f64;
    let mean = values.iter().sum::<f64>() / n;
    let spread = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0);
    let free = count - 1;
    let t = T95.get(free - 1).copied();
    let t = t.unwrap_or_else(|| 1.96 + 2.46 / free as f64);
    let wide = t * (spread / n).sqrt();
    Some(Interval {
        estimate: mean,
        low: mean - wide,
        high: mean + wide,
    })
}

/// How a block's times of the second of a pair compare with those of the first.
pub type Block = (Vec<f64>, Vec<f64>);

/// The second's time as a share of the first's, by each block's medians. `None` with fewer than two blocks, without samples, or if
/// a clock was too coarse to tell a median from zero.
///
/// The interval assumes that blocks' logarithms are independent and about normal.
pub fn ratio(blocks: &[Block]) -> Option<Interval> {
    let median = |times: &[f64]| quantile(times, 0.5).filter(|median| *median > 0.0);
    let logs: Option<Vec<f64>> = blocks
        .iter()
        .map(|(a, b)| Some((median(b)? / median(a)?).ln()))
        .collect();
    let logs = mean(&logs?)?;
    Some(Interval {
        estimate: logs.estimate.exp(),
        low: logs.low.exp(),
        high: logs.high.exp(),
    })
}

/// Quantile `share` of all samples of all blocks, and where it would be in other draws of as many blocks. With few blocks, that
/// says little, and with one, nothing: then there is no range.
pub fn pooled(
    blocks: &[Vec<f64>],
    share: f64,
    draws: &mut Draws,
) -> Option<(f64, Option<[f64; 2]>)> {
    const TIMES: usize = 2000;
    let of = |blocks: &mut dyn Iterator<Item = &Vec<f64>>| {
        quantile(&blocks.flatten().copied().collect::<Vec<_>>(), share)
    };
    let estimate = of(&mut blocks.iter())?;
    if blocks.len() < 2 {
        return Some((estimate, None));
    }
    let found: Option<Vec<f64>> = (0..TIMES)
        .map(|_| {
            let picked: Vec<_> = (0..blocks.len())
                .map(|_| &blocks[draws.below(blocks.len())])
                .collect();
            of(&mut picked.into_iter())
        })
        .collect();
    let found = found?;
    let range = [quantile(&found, 0.025)?, quantile(&found, 0.975)?];
    Some((estimate, Some(range)))
}

/// What can be said about a ratio of times.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Answer {
    /// The second is faster, by enough to be worth it.
    Faster,
    /// The second is faster, but it isn't known whether by enough.
    FasterSomewhat,
    /// No difference that is worth anything, either way.
    Same,
    /// The second is slower, but it isn't known whether by enough to matter.
    SlowerSomewhat,
    /// The second is slower, by enough to matter.
    Slower,
    /// It isn't known yet.
    Unknown,
}

/// What `ratio` says, if a share `worth` of the time is worth it.
pub fn answer(ratio: Interval, worth: f64) -> Answer {
    let (less, more) = (1.0 - worth, 1.0 / (1.0 - worth));
    if ratio.high <= less && ratio.high < 1.0 {
        Answer::Faster
    } else if ratio.low >= more && ratio.low > 1.0 {
        Answer::Slower
    } else if ratio.low >= less && ratio.high <= more {
        Answer::Same
    } else if ratio.high < 1.0 {
        Answer::FasterSomewhat
    } else if ratio.low > 1.0 {
        Answer::SlowerSomewhat
    } else {
        Answer::Unknown
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn near(got: f64, want: f64, by: f64) {
        assert!((got - want).abs() <= by, "{got} {want}");
    }

    #[test]
    fn quantiles_are_in_order_and_between_values() {
        let values = [5.0, 1.0, 3.0];
        let at = |share| quantile(&values, share).unwrap();
        near(at(0.0), 1.0, 0.0);
        near(at(0.5), 3.0, 0.0);
        near(at(0.75), 4.0, 0.0);
        near(at(1.0), 5.0, 0.0);
        assert_eq!(quantile(&[], 0.5), None);
    }

    #[test]
    fn both_orders_are_equally_frequent_and_come_from_the_seed() {
        for blocks in [0, 1, 2, 9, 40] {
            let order = |seed| orders(blocks, &mut Draws::new(seed));
            assert_eq!(order(7), order(7));
            let swapped = order(7).iter().filter(|s| **s).count();
            assert!(swapped == blocks / 2 || swapped == blocks.div_ceil(2));
        }
        assert_ne!(
            orders(40, &mut Draws::new(1)),
            orders(40, &mut Draws::new(2))
        );
    }

    #[test]
    fn either_may_have_the_odd_first_turn() {
        let swapped = |seed| orders(1, &mut Draws::new(seed))[0];
        let often = (0..200).filter(|&seed| swapped(seed)).count();
        assert!((60..140).contains(&often), "{often}");
    }

    #[test]
    fn the_interval_of_a_mean_is_students() {
        let got = mean(&[1.0, 2.0, 3.0, 4.0]).unwrap();
        near(got.estimate, 2.5, 1e-12);
        // 3.182 · sqrt((5/3) / 4)
        near(got.high - got.estimate, 2.0540, 1e-3);
        near(got.estimate - got.low, 2.0540, 1e-3);
        assert_eq!(mean(&[1.0]), None);
    }

    /// Blocks whose second is `gain` as long as the first, with noise in each block and between them, and drift.
    fn invented(seed: u64, gain: f64, noise: f64, blocks: usize) -> Vec<Block> {
        let mut draws = Draws::new(seed);
        // Nearly normal: twelve even ones.
        let mut bell = move || {
            let sum: f64 = (0..12).map(|_| draws.below(1 << 20) as f64).sum();
            sum / f64::from(1 << 20) - 6.0
        };
        (0..blocks)
            .map(|block| {
                let host = 100.0 * (1.0 + 0.02 * block as f64) * (noise * 3.0 * bell()).exp();
                let mut side = |gain: f64| -> Vec<f64> {
                    let own = host * gain * (noise * bell()).exp();
                    (0..20).map(|_| own * (noise * bell()).exp()).collect()
                };
                (side(1.0), side(gain))
            })
            .collect()
    }

    /// In how many of 200 invented runs the answer is `want`.
    fn answered(want: impl Fn(Answer) -> bool, gain: f64, noise: f64, blocks: usize) -> usize {
        (0..200)
            .filter(|&seed| {
                let blocks = invented(seed, gain, noise, blocks);
                want(answer(ratio(&blocks).unwrap(), 0.05))
            })
            .count()
    }

    #[test]
    fn differences_are_found_as_often_as_they_should_be() {
        use Answer::{Faster, FasterSomewhat, Same, Slower, SlowerSomewhat, Unknown};
        // Clear gains and losses, in spite of noise and drift.
        assert!(answered(|a| a == Faster, 0.85, 0.02, 12) >= 195);
        assert!(answered(|a| a == Slower, 1.2, 0.02, 12) >= 195);
        // Equal engines are called different in about 5% of runs, and never by much.
        let different = |a| matches!(a, Faster | Slower);
        assert_eq!(answered(different, 1.0, 0.02, 12), 0);
        assert!(answered(|a| a == Same, 1.0, 0.02, 12) >= 180);
        // Right at what is worth it, it is rarely certain.
        assert!(answered(|a| a == Faster, 0.95, 0.02, 12) <= 12);
        assert!(answered(|a| a == FasterSomewhat, 0.95, 0.02, 12) >= 150);
        // Too much noise for the number of blocks.
        let unsure = |a| matches!(a, Unknown | FasterSomewhat | SlowerSomewhat);
        assert!(answered(unsure, 0.97, 0.2, 4) >= 150);
    }

    #[test]
    fn the_interval_has_the_truth_about_95_times_in_100() {
        let has = (0..400)
            .filter(|&seed| {
                let got = ratio(&invented(seed, 0.9, 0.05, 8)).unwrap();
                got.low <= 0.9 && 0.9 <= got.high
            })
            .count();
        assert!((366..=394).contains(&has), "{has}");
    }

    #[test]
    fn one_slow_block_widens_the_interval() {
        let mut blocks = invented(3, 1.0, 0.01, 10);
        let before = ratio(&blocks).unwrap();
        blocks[4].1.iter_mut().for_each(|v| *v *= 3.0);
        let after = ratio(&blocks).unwrap();
        assert!(after.high - after.low > 5.0 * (before.high - before.low));
        assert_eq!(answer(after, 0.05), Answer::Unknown);
    }

    #[test]
    fn a_pooled_quantile_counts_blocks_and_not_samples() {
        let same = vec![vec![1.0; 50]; 6];
        let got = pooled(&same, 0.95, &mut Draws::new(1)).unwrap();
        assert_eq!(got, (1.0, Some([1.0, 1.0])));
        // One block of six is slow.
        let mut blocks = same;
        blocks[2] = vec![9.0; 50];
        let got = pooled(&blocks, 0.95, &mut Draws::new(1)).unwrap();
        assert_eq!(got.1, Some([1.0, 9.0]));
        // One block says nothing about others.
        assert_eq!(
            pooled(&blocks[2..3], 0.95, &mut Draws::new(1)),
            Some((9.0, None))
        );
        assert_eq!(pooled(&[], 0.95, &mut Draws::new(1)), None);
    }

    #[test]
    fn a_clock_that_is_too_coarse_gives_no_ratio() {
        let blocks = |a: f64, b: f64| vec![(vec![a; 3], vec![b; 3]); 4];
        assert!(ratio(&blocks(1.0, 1.0)).is_some());
        for (a, b) in [(0.0, 1.0), (1.0, 0.0), (0.0, 0.0)] {
            assert_eq!(ratio(&blocks(a, b)), None);
        }
    }

    #[test]
    fn if_anything_is_worth_it_equal_is_still_equal() {
        let equal = Interval {
            estimate: 1.0,
            low: 1.0,
            high: 1.0,
        };
        assert_eq!(answer(equal, 0.0), Answer::Same);
        let least = Interval {
            high: 0.999,
            low: 0.99,
            estimate: 0.995,
        };
        assert_eq!(answer(least, 0.0), Answer::Faster);
    }

    #[test]
    fn answers_follow_the_interval() {
        let say = |low, high| {
            let estimate = f64::midpoint(low, high);
            answer(
                Interval {
                    estimate,
                    low,
                    high,
                },
                0.05,
            )
        };
        assert_eq!(say(0.8, 0.95), Answer::Faster);
        assert_eq!(say(0.9, 0.99), Answer::FasterSomewhat);
        assert_eq!(say(0.96, 0.99), Answer::Same);
        assert_eq!(say(0.97, 1.03), Answer::Same);
        assert_eq!(say(0.9, 1.01), Answer::Unknown);
        assert_eq!(say(1.01, 1.2), Answer::SlowerSomewhat);
        assert_eq!(say(1.06, 1.2), Answer::Slower);
    }
}
