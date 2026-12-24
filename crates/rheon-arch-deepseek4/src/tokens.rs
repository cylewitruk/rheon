//! What the n-grams hash: the compressed map of token ids, and each n-gram layer's hash of them.

use rheon_core::{Error, Result};
use rheon_layers::embed::NGramHash;
use rheon_tokens::{Error as TokenizerError, Normal, Normalizer, Tokens};

use crate::numpy;

/// `DeepSeek` token normalization and n-gram hashing.
#[derive(Debug, thiserror::Error)]
pub enum TokenMapError {
    /// A token has no recoverable spelling.
    #[error("token {id} has no spelling")]
    Spelling {
        /// Identifier.
        id: u32,
    },
    /// The table dimensions are invalid.
    #[error("n-grams of {settings:?}")]
    Hash {
        /// Hash and table settings.
        settings: HashSettings,
    },
    /// The tokenizer could not decode or normalize a token.
    #[error("the token map: {source}")]
    Tokenizer {
        /// Original failure.
        source: TokenizerError,
    },
    /// The token or table count overflows.
    #[error("too many tokens or n-grams")]
    Count,
    /// The random draw bound is empty or too large.
    #[error("numpy's draws below {high}")]
    Draw {
        /// Exclusive upper bound.
        high: u64,
    },
    /// The table requires the tokenizer's remapping.
    #[error("DeepSeek-V4.1's n-grams hash its tokenizer's ids")]
    Unmapped,
}

/// A private-use character that a token of one space becomes while it is stripped, so that it stays a space.
const SPACE: &str = "\u{e000}";

/// Each token id's compressed id, and how many there are: ids whose text normalizes alike share one, numbered in order of first
/// appearance. A token's text is its decoder's, special tokens kept; one whose decoding isn't whole UTF-8 is keyed by its spelling
/// instead, and one that normalizes to nothing by its text.
pub fn token_map(tokens: &Tokens) -> Result<(Vec<u32>, u32)> {
    let normalizer = Normalizer::new(&[
        Normal::Nfkc,
        Normal::Nfd,
        Normal::StripAccents,
        Normal::Lowercase,
        Normal::ReplaceRegex("[ \t\r\n]+".into(), " ".into()),
        Normal::ReplaceRegex("^ $".into(), SPACE.into()),
        Normal::Strip,
        Normal::Replace(SPACE.into(), " ".into()),
    ])
    .map_err(tokenizer)?;
    // As many as the authors' `len(tokenizer)`: past a gap in the ids, fewer than the highest id.
    let len = tokens.count();
    let count = u32::try_from(len).map_err(|_| too_many())?;
    let mut keys = std::collections::HashMap::new();
    let mut map = Vec::with_capacity(len);
    for id in 0..count {
        let text = tokens.decode_kept(&[id]).map_err(tokenizer)?;
        let key = if text.contains('\u{fffd}') {
            let spelling = tokens.spelling(id).map_err(tokenizer)?;
            spelling.ok_or_else(|| Error::request(TokenMapError::Spelling { id }))?
        } else {
            let key = normalizer.normalize(&text).map_err(tokenizer)?;
            if key.is_empty() { text } else { key }
        };
        let next = u32::try_from(keys.len()).map_err(|_| too_many())?;
        map.push(*keys.entry(key).or_insert(next));
    }
    let count = u32::try_from(keys.len()).map_err(|_| too_many())?;
    Ok((map, count))
}

/// The settings of a model's n-grams that their hashes follow.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HashSettings {
    /// The longest n-gram.
    pub n: usize,
    /// Tables of each length of n-gram.
    pub heads: usize,
    /// The number from which each table's size is the next prime not taken.
    pub base: u64,
    /// The size of the compressed vocabulary, which bounds the multipliers.
    pub vocabulary: u64,
}

/// The hash of n-gram layer `layer`, the `at`th of a model's, as `settings` say: its multipliers drawn by numpy from `10007 · layer`,
/// odd and bounded so that a product of a compressed id can't overflow; its tables' sizes the primes from `settings.base` on that the
/// layers before took none of; their offsets from 0. A history before the sequence is `fill`, and nothing stops one.
pub fn hash(settings: &HashSettings, (layer, at): (u16, usize), fill: u32) -> Result<NGramHash> {
    let HashSettings {
        n,
        heads,
        base,
        vocabulary,
    } = *settings;
    if n < 2 || heads == 0 || vocabulary == 0 {
        return Err(Error::request(TokenMapError::Hash {
            settings: *settings,
        }));
    }
    let tables = (n - 1).checked_mul(heads).ok_or_else(too_many)?;
    let bound = (u64::try_from(i64::MAX).map_err(|_| too_many())? / vocabulary / 2).max(1);
    let multipliers = numpy::integers(10_007 * u64::from(layer), bound, n)?;
    let multipliers = multipliers.into_iter().map(|m| m * 2 + 1).collect();
    let skip = at.checked_mul(tables).ok_or_else(too_many)?;
    let (hash, _) = NGramHash::of_primes((n, heads), multipliers, (base, skip), (fill, None))?;
    Ok(hash)
}

/// Keep the tokenization source.
fn tokenizer(error: TokenizerError) -> Error {
    Error::request(TokenMapError::Tokenizer { source: error })
}

fn too_many() -> Error {
    Error::request(TokenMapError::Count)
}
