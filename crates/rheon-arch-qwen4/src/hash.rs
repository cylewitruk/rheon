//! The hash of n-gram embeddings, as the authors derive it from the settings.

use rheon_core::{Error, Result};
use rheon_layers::embed::NGramHash;

use crate::config::NGramSettings;

const GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const PRIME: u64 = 10_007;

fn splitmix64(value: u64) -> u64 {
    let mut v = value.wrapping_add(GAMMA);
    v = (v ^ (v >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    v = (v ^ (v >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    v ^ (v >> 31)
}

/// Qwen4 n-gram hashing and table sizes.
#[derive(Debug, thiserror::Error)]
pub enum HashError {
    /// Invalid table dimensions.
    #[error("n-grams of {settings:?}")]
    Settings {
        /// Hash and table settings.
        settings: Box<NGramSettings>,
    },
    /// The layer offset is too large.
    #[error("n-gram layer {at} of {tables} tables overflows")]
    Offset {
        /// Index of the affected layer.
        at: usize,
        /// Table count.
        tables: usize,
    },
    /// The vocabulary size cannot be encoded.
    #[error("a vocabulary too large ({vocab})")]
    Vocabulary {
        /// Vocabulary size.
        vocab: usize,
    },
    /// The table identifiers do not fit.
    #[error("ids of n-grams of {settings:?}")]
    Ids {
        /// Hash and table settings.
        settings: Box<NGramSettings>,
    },
    /// The layer index cannot be encoded.
    #[error("too many n-gram layers ({at})")]
    Layer {
        /// Index of the affected layer.
        at: usize,
    },
    /// The padded table is too large.
    #[error("tables of {settings:?}")]
    Tables {
        /// Hash and table settings.
        settings: Box<NGramSettings>,
    },
}

/// The hash of n-gram layer `at` (its place among them) of `settings`, of a vocabulary of `vocab` tokens; and the rows of its tables'
/// matrix, padded.
pub fn hash(settings: &NGramSettings, vocab: usize, at: usize) -> Result<(NGramHash, usize)> {
    let s = settings;
    let tables = s.n.checked_sub(1).and_then(|m| m.checked_mul(s.tables));
    let fits = s.n >= 2 && s.tables > 0 && s.base > 0 && s.divisible > 0;
    let tables = tables.filter(|_| fits).ok_or_else(|| {
        Error::request(HashError::Settings {
            settings: Box::new(s.clone()),
        })
    })?;
    let first = at
        .checked_mul(tables)
        .ok_or_else(|| Error::request(HashError::Offset { at, tables }))?;
    // Multipliers: no product of a token and its multiplier overflows `i64`.
    let vocab =
        u64::try_from(vocab.max(1)).map_err(|_| Error::request(HashError::Vocabulary { vocab }))?;
    // Tables have distinct primes from `base + first` on, so at least this many rows; ids are `u32`.
    let (t, from) = (tables as u128, u128::from(s.base) + first as u128);
    let rows = (t.checked_mul(from))
        .zip(t.checked_mul(t - 1))
        .and_then(|(a, b)| a.checked_add(b / 2));
    if rows.is_none_or(|rows| rows > 1 << 32) {
        return Err(Error::request(HashError::Ids {
            settings: Box::new(s.clone()),
        }));
    }
    let half = (i64::MAX.unsigned_abs() / vocab / 2).max(1);
    let at_u64 = u64::try_from(at).map_err(|_| Error::request(HashError::Layer { at }))?;
    let base = s.seed.wrapping_add(PRIME.wrapping_mul(at_u64));
    let shifts = u64::try_from(s.n).map_err(|_| {
        Error::request(HashError::Settings {
            settings: Box::new(s.clone()),
        })
    })?;
    let multipliers = (1..=shifts)
        .map(|i| 2 * (splitmix64(base.wrapping_add(GAMMA.wrapping_mul(i))) % half) + 1)
        .collect();
    // Sizes: the primes from the base on, numbered over all layers' tables; this layer's are the `tables` after `at · tables`.
    let tables_of = (s.n, s.tables);
    let (hash, total) = NGramHash::of_primes(
        tables_of,
        multipliers,
        (s.base, first),
        (s.end, Some(s.end)),
    )?;
    let too_many = || {
        Error::request(HashError::Tables {
            settings: Box::new(s.clone()),
        })
    };
    let rows = total
        .div_ceil(s.divisible)
        .checked_mul(s.divisible)
        .ok_or_else(too_many)?;
    let rows = usize::try_from(rows).map_err(|_| too_many())?;
    Ok((hash, rows))
}
