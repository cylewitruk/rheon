//! Comparisons with the authors' records: picks by the score-error rule, candidate blocks as picks, and a row's logits within a share of
//! its largest.

use std::collections::BTreeSet;

/// Whether picks `got` are the authors' `want` of a row with scores `scores`, as the score-error rule has it: as many, none twice,
/// and each pick that only one of them has scores the cutoff, the least of the authors' picks' scores, within its allowance and the
/// cutoff's together.
pub fn picked_alike_by(
    got: &[i64],
    want: &[i64],
    scores: &[f32],
    allowance: &dyn Fn(usize) -> f32,
) -> bool {
    let (got, want) = (places(got), places(want));
    let once = |picks: &[usize]| {
        picks
            .iter()
            .enumerate()
            .all(|(at, p)| !picks[..at].contains(p))
    };
    let Some(cut) = cutoff(&want, scores) else {
        return got.is_empty();
    };
    let near = |p: &usize| (scores[*p] - scores[cut]).abs() <= allowance(*p) + allowance(cut);
    got.len() == want.len() && once(&got) && differing(&got, &want).all(|p| near(&p))
}

/// The same, each score's allowance `allowance`, twice that between two.
pub fn picked_alike(got: &[i64], want: &[i64], scores: &[f32], allowance: f32) -> bool {
    picked_alike_by(got, want, scores, &|_| allowance / 2.0)
}

/// The least allowance, the same for each score, under which [`picked_alike_by`] takes picks `got` for the authors' `want` of a row
/// with scores `scores`: half the farthest a pick that only one of them has scores from the cutoff. None if no allowance does (other
/// counts, or a pick twice).
pub fn allowance_needed(got: &[i64], want: &[i64], scores: &[f32]) -> Option<f32> {
    let (got_places, want_places) = (places(got), places(want));
    let Some(cut) = cutoff(&want_places, scores) else {
        return got_places.is_empty().then_some(0.0);
    };
    let farthest = differing(&got_places, &want_places)
        .map(|p| (scores[p] - scores[cut]).abs())
        .fold(0f32, f32::max);
    let needed = farthest / 2.0;
    picked_alike_by(got, want, scores, &|_| needed).then_some(needed)
}

/// The least allowance, the same for each score, under which `got` are the best of a row's eligible `scores` (those finite), as many as
/// `count`, places `apart` picked or not as they may be. None if no allowance does (another count, a pick twice or one not eligible).
pub fn allowance_among(
    got: &[i64],
    count: usize,
    scores: &[f32],
    apart: &BTreeSet<usize>,
) -> Option<f32> {
    let picked: BTreeSet<usize> = places(got).into_iter().collect();
    if picked.len() != places(got).len() || picked.len() != count {
        return None;
    }
    if picked.iter().any(|&p| !scores[p].is_finite()) {
        return None;
    }
    let compared = (0..scores.len()).filter(|p| scores[*p].is_finite() && !apart.contains(p));
    let (kept, left): (Vec<usize>, Vec<usize>) = compared.partition(|p| picked.contains(p));
    let least = kept
        .iter()
        .map(|&p| scores[p])
        .fold(f32::INFINITY, f32::min);
    let best = (left.iter().map(|&p| scores[p])).fold(f32::NEG_INFINITY, f32::max);
    Some((best - least).max(0.0) / 2.0)
}

/// The places of `picks`, -1 for none left out.
fn places(picks: &[i64]) -> Vec<usize> {
    picks
        .iter()
        .filter_map(|&p| usize::try_from(p).ok())
        .collect()
}

/// The authors' least picked place of `want`, by `scores`.
fn cutoff(want: &[usize], scores: &[f32]) -> Option<usize> {
    want.iter()
        .copied()
        .min_by(|&a, &b| scores[a].total_cmp(&scores[b]))
}

/// The places only one of `got` and `want` holds.
fn differing<'a>(got: &'a [usize], want: &'a [usize]) -> impl Iterator<Item = usize> + 'a {
    let only = |of: &'a [usize], other: &'a [usize]| of.iter().filter(|p| !other.contains(p));
    only(got, want).chain(only(want, got)).copied()
}

/// The best score of each block of `block` entries of a row's `scores`, that of its newest +∞, as the authors pick blocks by.
pub fn block_scores(scores: &[f32], block: usize) -> Vec<f32> {
    let blocks = scores.len().div_ceil(block);
    (0..blocks)
        .map(|at| {
            if at + 1 == blocks {
                f32::INFINITY
            } else {
                let own = &scores[at * block..][..block];
                own.iter().copied().fold(f32::NEG_INFINITY, f32::max)
            }
        })
        .collect()
}

/// The blocks of `block` entries a row's candidate `mask` keeps, as picks; each kept whole or not at all.
pub fn kept_blocks(mask: &[u8], block: usize) -> Vec<i64> {
    (mask.chunks(block).enumerate())
        .filter(|(at, entries)| {
            let kept = entries[0] != 0;
            let whole = entries.iter().all(|&e| (e != 0) == kept);
            assert!(whole, "block {at} is kept in part: {entries:?}");
            kept
        })
        .map(|(at, _)| i64::try_from(at).unwrap())
        .collect()
}

/// The largest error of a row's logits `got` from the authors' `want`, and the largest of `want` in magnitude.
fn worst_of(got: &[f32], want: &[f32]) -> (f32, f32) {
    let largest = want.iter().fold(0f32, |m, v| m.max(v.abs()));
    let worst = (got.iter().zip(want))
        .map(|(g, w)| (g - w).abs())
        .fold(0f32, f32::max);
    (worst, largest)
}

/// The largest error of a row's logits `got` from the authors' `want`, as a share of the largest of `want` in magnitude.
pub fn logits_share(got: &[f32], want: &[f32]) -> f32 {
    let (worst, largest) = worst_of(got, want);
    worst / largest
}

/// A difference between a logit row and the reference.
#[derive(Debug, thiserror::Error)]
pub enum LogitError {
    /// Actual and expected row lengths.
    #[error("{0} logits for {1}")]
    Length(usize, usize),
    /// A non-finite value in either row.
    #[error("a logit isn't finite")]
    NonFinite,
    /// Largest deviation, allowance and relative deviation.
    #[error("{0} past {1} ({2} of the largest)")]
    Deviation(f32, f32, f32),
    /// Actual and expected winners, and the reference margin.
    #[error("best token {0} for {1}, the authors' {2} clear")]
    Best(u32, u32, f32),
}

/// Whether a row's logits `got` are the authors' `want` within `share` of the largest of `want` in magnitude: each finite, each within
/// that, and the best token the same where the authors' two best are more than twice that apart. Says how they aren't, if not.
pub fn logits_within(got: &[f32], want: &[f32], share: f32) -> Result<(), LogitError> {
    if got.len() != want.len() {
        return Err(LogitError::Length(got.len(), want.len()));
    }
    if !got.iter().chain(want).all(|v| v.is_finite()) {
        return Err(LogitError::NonFinite);
    }
    let (worst, largest) = worst_of(got, want);
    let allowed = share * largest;
    if worst > allowed {
        return Err(LogitError::Deviation(worst, allowed, worst / largest));
    }
    let mut sorted = want.to_vec();
    sorted.sort_by(|a, b| b.total_cmp(a));
    let best = |row: &[f32]| rheon_core::best_token(row.iter().copied());
    if sorted.len() > 1 && sorted[0] - sorted[1] > 2.0 * allowed && best(got) != best(want) {
        return Err(LogitError::Best(
            best(got),
            best(want),
            sorted[0] - sorted[1],
        ));
    }
    Ok(())
}
