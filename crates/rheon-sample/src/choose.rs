//! A pick from one row of raw scores, by a fixed arithmetic: in `f32`, in a fixed order, so that a seed fixes the draw and the
//! same scores give the same ids on every host.

use std::{cmp::Ordering, collections::HashMap};

use crate::{Chooser, Likely, Limit, Logprobs, Mode, Penalties, Pick, Sampling, exp::exp};

/// The chooser cannot select a token from this row.
#[derive(Debug, thiserror::Error)]
pub enum ChooseError {
    /// A forced token lies outside the row.
    #[error("forced token {token} outside a vocabulary of {width}")]
    Forced {
        /// Requested token.
        token: u32,
        /// Vocabulary size.
        width: usize,
    },
    /// At least one input score is NaN.
    #[error("a pick of scores that aren't numbers")]
    NotNumbers,
    /// No candidate survived the active limits and sampling filters.
    #[error("a pick with nothing left to choose")]
    NothingLeft,
}

/// Chooses the token at `position` of the conversation from `row`, the model's raw scores there. `reply` is the reply's own ids
/// before it (what penalties count).
pub fn choose(
    row: &[f32],
    chooser: &Chooser,
    limit: &Limit,
    reply: &[u32],
    position: u64,
) -> Result<Pick, ChooseError> {
    choose_counted(row, chooser, limit, &counts(reply), position)
}

/// As [`choose`], with the reply's distinct ids and how many times each occurs in place of its ids.
pub fn choose_counted(
    row: &[f32],
    chooser: &Chooser,
    limit: &Limit,
    counts: &[(u32, u32)],
    position: u64,
) -> Result<Pick, ChooseError> {
    let logprobs = chooser
        .logprobs
        .and_then(|top| logprobs(row, usize::from(top)));
    let token = pick(row, chooser, limit, counts, position)?;
    let logprobs = logprobs.map(|(values, top)| Logprobs {
        chosen: values
            .get(token as usize)
            .copied()
            .unwrap_or(f32::NEG_INFINITY),
        top,
    });
    Ok(Pick { token, logprobs })
}

/// The log probabilities of a forced id, and the top `n`, if the row gives them.
pub fn forced_logprobs(row: &[f32], token: u32, top: u8) -> Option<Logprobs> {
    logprobs(row, usize::from(top)).map(|(values, top)| Logprobs {
        chosen: values
            .get(token as usize)
            .copied()
            .unwrap_or(f32::NEG_INFINITY),
        top,
    })
}

fn pick(
    row: &[f32],
    chooser: &Chooser,
    limit: &Limit,
    counts: &[(u32, u32)],
    position: u64,
) -> Result<u32, ChooseError> {
    if let Limit::Forced(token) = limit {
        return if (*token as usize) < row.len() {
            Ok(*token)
        } else {
            Err(ChooseError::Forced {
                token: *token,
                width: row.len(),
            })
        };
    }
    // 1. Scores that aren't finite, before any arithmetic; the limit first, as negative infinity.
    if row.iter().any(|score| score.is_nan()) {
        return Err(ChooseError::NotNumbers);
    }
    let admitted = |id: u32| match limit {
        Limit::None | Limit::Forced(_) => true,
        Limit::Banned(ids) => !ids.contains(&id),
        Limit::Allowed(ids) => ids.contains(&id),
    };
    let candidates = || (0_u32..).zip(row).filter(move |&(id, _)| admitted(id));
    if let Some((id, _)) = candidates().find(|(_, score)| **score == f32::INFINITY) {
        return Ok(id);
    }
    let plain = *limit == Limit::None && chooser.penalties == Penalties::NONE;
    if chooser.mode == Mode::Greedy && plain {
        // Today's greedy: the highest, the lower id of a tie; a row of only negative infinity gives id 0.
        return Ok(candidates()
            .fold(None::<(u32, f32)>, |best, (id, &score)| match best {
                Some((_, high)) if score <= high => best,
                _ => Some((id, score)),
            })
            .map_or(0, |(id, _)| id));
    }
    // 2. Penalties over the reply's own ids.
    let counts: HashMap<u32, u32> = counts.iter().copied().collect();
    let penalized = |id: u32, score: f32| {
        let count = counts.get(&id).copied().unwrap_or(0);
        if count == 0 {
            return score;
        }
        #[expect(clippy::cast_precision_loss, reason = "counts of a reply's tokens")]
        let count = count as f32;
        score - chooser.penalties.frequency * count - chooser.penalties.presence
    };
    let scored: Vec<(u32, f32)> = candidates()
        .map(|(id, &score)| (id, penalized(id, score)))
        .filter(|(_, score)| *score != f32::NEG_INFINITY && !score.is_nan())
        .collect();
    let Mode::Sampled(sampling) = chooser.mode else {
        // A penalized or limited greedy pick: the highest penalized score, the lower id of a tie.
        return scored
            .iter()
            .fold(None::<(u32, f32)>, |best, &(id, score)| match best {
                Some((_, high)) if score <= high => best,
                _ => Some((id, score)),
            })
            .map(|(id, _)| id)
            .ok_or(ChooseError::NothingLeft);
    };
    sample(scored, &sampling, chooser.choice, position)
}

/// Steps 3 to 7: temperature, top-k, softmax, top-p and min-p, and the draw.
fn sample(
    scored: Vec<(u32, f32)>,
    sampling: &Sampling,
    choice: u32,
    position: u64,
) -> Result<u32, ChooseError> {
    // 3. The largest subtracted first, then divided by the temperature; what overflows or underflows past f32 is excluded.
    let largest = scored
        .iter()
        .map(|&(_, score)| score)
        .fold(f32::NEG_INFINITY, f32::max);
    if largest == f32::NEG_INFINITY {
        return Err(ChooseError::NothingLeft);
    }
    let mut tempered: Vec<(u32, f32)> = scored
        .into_iter()
        .map(|(id, score)| (id, (score - largest) / sampling.temperature))
        .filter(|(_, score)| score.is_finite())
        .collect();
    // 4. The kept tokens sorted by score, high first, the lower id of a tie; top-k keeps the first k, selected before sorting.
    // Finite here, so equal values (+0 and -0 included) tie, and the lower id goes first: a total order, as ids are distinct.
    let order = |a: &(u32, f32), b: &(u32, f32)| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(Ordering::Equal)
            .then(a.0.cmp(&b.0))
    };
    if let Some(k) = sampling.top_k.map(|k| k as usize) {
        if k == 0 {
            tempered.clear();
        } else if k < tempered.len() {
            tempered.select_nth_unstable_by(k - 1, order);
            tempered.truncate(k);
        }
    }
    tempered.sort_by(order);
    let first = tempered.first().ok_or(ChooseError::NothingLeft)?.1;
    // 5. Softmax: each minus the largest, through the portable exp, summed one by one in order, each divided by the sum.
    let weights: Vec<f32> = tempered
        .iter()
        .map(|&(_, score)| exp(score - first))
        .collect();
    let sum = weights.iter().fold(0.0_f32, |sum, &w| sum + w);
    let probabilities: Vec<f32> = weights.iter().map(|&w| w / sum).collect();
    // 6. Top-p keeps tokens while the running sum is below p, the one that reaches or crosses it included; min-p then drops those
    // below `min_p` times the largest.
    let mut kept = 0;
    let mut running = 0.0_f32;
    for &p in &probabilities {
        kept += 1;
        running += p;
        if running >= sampling.top_p {
            break;
        }
    }
    let floor = sampling.min_p * probabilities[0];
    let kept: Vec<(u32, f32)> = (tempered.iter().zip(&probabilities))
        .take(kept)
        .filter(|&(_, &p)| p >= floor)
        .map(|(&(id, _), &p)| (id, p))
        .collect();
    let total = kept.iter().fold(0.0_f32, |sum, &(_, p)| sum + p);
    // 7. The draw: Philox 4×32-10, keyed by the seed, counted by the position, the choice and the draw.
    pick_at(&kept, draw(sampling.seed, position, choice) * total).ok_or(ChooseError::NothingLeft)
}

/// The first of `kept` (in order) whose running sum of probabilities exceeds `target`; the last if rounding leaves none.
fn pick_at(kept: &[(u32, f32)], target: f32) -> Option<u32> {
    let mut running = 0.0_f32;
    for &(id, p) in kept {
        running += p;
        if running > target {
            return Some(id);
        }
    }
    kept.last().map(|&(id, _)| id)
}

/// The draw in [0, 1) for the token at `position`, of choice `choice`: lane 0 of Philox 4×32-10 with key `[seed low, seed high]`
/// and counter `[position low, position high, choice, 0]`, its top 24 bits.
pub fn draw(seed: u64, position: u64, choice: u32) -> f32 {
    let halves = |x: u64| [(x & 0xFFFF_FFFF) as u32, (x >> 32) as u32];
    let [position_low, position_high] = halves(position);
    let word =
        rand_philox::philox4x32_10([position_low, position_high, choice, 0], halves(seed))[0];
    #[expect(clippy::cast_precision_loss, reason = "24 bits are exact in f32")]
    let unit = (word >> 8) as f32;
    unit * (1.0 / 16_777_216.0)
}

/// The distinct ids of `reply`, in order of id, with how many times each occurs.
pub fn counts(reply: &[u32]) -> Vec<(u32, u32)> {
    let mut ids = reply.to_vec();
    ids.sort_unstable();
    let mut counts: Vec<(u32, u32)> = Vec::new();
    for id in ids {
        match counts.last_mut() {
            Some((last, count)) if *last == id => *count += 1,
            _ => counts.push((id, 1)),
        }
    }
    counts
}

/// The model's log probabilities over `row` (log-softmax of the raw scores, in `f64`), and the top `n`, most likely first, the
/// lower id of a tie first. A row with a positive infinity gives that token 0 and every other negative infinity; a row with a NaN,
/// or of only negative infinity, gives none.
fn logprobs(row: &[f32], n: usize) -> Option<(Vec<f32>, Vec<Likely>)> {
    if row.iter().any(|s| s.is_nan()) {
        return None;
    }
    let infinite = (0_u32..)
        .zip(row)
        .find(|(_, s)| **s == f32::INFINITY)
        .map(|(id, _)| id);
    let values: Vec<f32> = if let Some(winner) = infinite {
        (0_u32..)
            .zip(row)
            .map(|(id, _)| if id == winner { 0.0 } else { f32::NEG_INFINITY })
            .collect()
    } else {
        let largest = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        if largest == f32::NEG_INFINITY {
            return None;
        }
        let largest = f64::from(largest);
        let sum: f64 = row.iter().map(|&s| (f64::from(s) - largest).exp()).sum();
        let log_sum = sum.ln();
        #[expect(
            clippy::cast_possible_truncation,
            reason = "log probabilities reported in f32"
        )]
        row.iter()
            .map(|&s| (f64::from(s) - largest - log_sum) as f32)
            .collect()
    };
    let rank = |id: u32| {
        if infinite.is_some() {
            values[id as usize]
        } else {
            row[id as usize]
        }
    };
    let mut order: Vec<u32> = (0..u32::try_from(values.len()).ok()?).collect();
    // Ranked by the raw scores, before rounding to f32: the lower id of an exact tie first.
    order.sort_by(|&a, &b| {
        rank(b)
            .partial_cmp(&rank(a))
            .unwrap_or(Ordering::Equal)
            .then(a.cmp(&b))
    });
    let top = order
        .iter()
        .take(n)
        .map(|&token| Likely {
            token,
            logprob: values[token as usize],
        })
        .collect();
    Some((values, top))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_draw_on_a_running_sum_takes_the_next_token() {
        let kept = [(4, 0.25), (2, 0.25), (9, 0.5)];
        assert_eq!(pick_at(&kept, 0.0), Some(4));
        // Exactly the first running sum: it must be exceeded, so the next token.
        assert_eq!(pick_at(&kept, 0.25), Some(2));
        assert_eq!(pick_at(&kept, 0.499_999), Some(2));
        assert_eq!(pick_at(&kept, 0.5), Some(9));
        // Rounding that leaves none takes the last.
        assert_eq!(pick_at(&kept, 1.0), Some(9));
        assert_eq!(pick_at(&[], 0.5), None);
    }
}
