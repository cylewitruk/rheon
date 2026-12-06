//! The hash of n-gram embeddings, as the authors derive it from the settings.

use rheon_core::{Error, Result};
use rheon_layers_embed::NGramHash;

use crate::config::NGramSettings;

const GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const PRIME: u64 = 10_007;

fn splitmix64(value: u64) -> u64 {
    let mut v = value.wrapping_add(GAMMA);
    v = (v ^ (v >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    v = (v ^ (v >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    v ^ (v >> 31)
}

/// Whether `v` is prime.
fn prime(v: u64) -> bool {
    if v < 2 {
        return false;
    }
    if v.is_multiple_of(2) {
        return v == 2;
    }
    let mut d = 3;
    while d * d <= v {
        if v.is_multiple_of(d) {
            return false;
        }
        d += 2;
    }
    true
}

/// The hash of n-gram layer `at` (its place among them) of `settings`, of a vocabulary of `vocab` tokens; and the rows of its tables'
/// matrix, padded.
pub fn hash(settings: &NGramSettings, vocab: usize, at: usize) -> Result<(NGramHash, usize)> {
    let s = settings;
    let tables = s.n.checked_sub(1).and_then(|m| m.checked_mul(s.tables));
    let fits = s.n >= 2 && s.tables > 0 && s.base > 0 && s.divisible > 0;
    let tables = tables
        .filter(|_| fits)
        .ok_or_else(|| Error::InvalidConfig(format!("n-grams of {s:?}")))?;
    let first = at
        .checked_mul(tables)
        .ok_or_else(|| Error::InvalidConfig(format!("n-gram layer {at}")))?;
    // Multipliers: no product of a token and its multiplier overflows `i64`.
    let vocab = u64::try_from(vocab.max(1))
        .map_err(|_| Error::InvalidConfig("a vocabulary too large".into()))?;
    // Tables have distinct primes from `base + first` on, so at least this many rows; ids are `u32`.
    let (t, from) = (tables as u128, u128::from(s.base) + first as u128);
    let rows = (t.checked_mul(from))
        .zip(t.checked_mul(t - 1))
        .and_then(|(a, b)| a.checked_add(b / 2));
    if rows.is_none_or(|rows| rows > 1 << 32) {
        return Err(Error::InvalidConfig(format!("ids of n-grams of {s:?}")));
    }
    let half = (i64::MAX.unsigned_abs() / vocab / 2).max(1);
    let at_u64 =
        u64::try_from(at).map_err(|_| Error::InvalidConfig("too many n-gram layers".into()))?;
    let base = s.seed.wrapping_add(PRIME.wrapping_mul(at_u64));
    let shifts =
        u64::try_from(s.n).map_err(|_| Error::InvalidConfig(format!("n-grams of {s:?}")))?;
    let multipliers = (1..=shifts)
        .map(|i| 2 * (splitmix64(base.wrapping_add(GAMMA.wrapping_mul(i))) % half) + 1)
        .collect();
    // Sizes: the primes from the base on, numbered over all layers' tables; this layer's are the `tables` after `at · tables`.
    let mut sizes = Vec::new();
    sizes
        .try_reserve_exact(tables)
        .map_err(|e| Error::InvalidConfig(format!("{tables} tables: {e}")))?;
    let (mut candidate, mut seen) = (s.base, 0);
    while sizes.len() < tables {
        if prime(candidate) {
            if seen >= first {
                sizes.push(candidate);
            }
            seen += 1;
        }
        candidate = candidate
            .checked_add(1)
            .ok_or_else(|| Error::InvalidConfig(format!("primes after {}", s.base)))?;
    }
    let too_many = || Error::InvalidConfig(format!("tables of {s:?}"));
    let mut offsets = Vec::with_capacity(tables);
    let mut total: u64 = 0;
    for size in &sizes {
        offsets.push(total);
        total = total.checked_add(*size).ok_or_else(too_many)?;
    }
    let rows = total
        .div_ceil(s.divisible)
        .checked_mul(s.divisible)
        .ok_or_else(too_many)?;
    let rows = usize::try_from(rows).map_err(|_| too_many())?;
    let hash = NGramHash {
        n: s.n,
        tables: s.tables,
        multipliers,
        sizes,
        offsets,
        end: s.end,
    };
    hash.check()?;
    Ok((hash, rows))
}
