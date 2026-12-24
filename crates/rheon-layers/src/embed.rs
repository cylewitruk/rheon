//! Embeddings beside a token's own: ids of hashed n-grams of a row's last tokens, and a gate of a value per stream.
//!
//! `T` is the activation type; `T(…)` rounds to it and everything else is `f32`.

use std::collections::TryReserveError;

use rheon_core::{Backend, DType, DeviceBuffer as _, Error, Result, TensorDesc};

use crate::base::KeptTensor;

/// N-gram tables, history and stream gate widths.
#[derive(Debug, thiserror::Error)]
pub enum EmbeddingError {
    /// The table size vector cannot be reserved.
    #[error("cannot reserve {count} tables")]
    Allocation {
        /// Number of entries.
        count: usize,
        /// Original failure.
        source: TryReserveError,
    },
    /// The search for table sizes exhausted the integer range.
    #[error("primes after {base}")]
    Prime {
        /// Lower bound of the table size search.
        base: u64,
    },
    /// The table count is invalid.
    #[error("{tables} tables of n-grams of {n}")]
    Count {
        /// Tables per n-gram length.
        tables: usize,
        /// Maximum n-gram length.
        n: usize,
    },
    /// The total number of rows overflows.
    #[error("tables of {sizes:?}")]
    Sizes {
        /// Operand dimensions.
        sizes: Vec<u64>,
    },
    /// A hash can address a row outside its tables.
    #[error("tables of {rows} rows, which a hash of sizes {sizes:?} at {offsets:?} reads past")]
    Tables {
        /// Number of rows.
        rows: u64,
        /// Operand dimensions.
        sizes: Vec<u64>,
        /// Table starting offsets.
        offsets: Vec<u64>,
    },
    /// The hash settings disagree.
    #[error("invalid hash {hash:?}")]
    Hash {
        /// Hash settings.
        hash: NGramHash,
    },
    /// History spans do not cover the input.
    #[error("{total} rows of sequences for {rows}")]
    Sequences {
        /// Combined row count.
        total: usize,
        /// Number of rows.
        rows: usize,
    },
    /// The stream gate width is zero or overflows.
    #[error("a gate of {params:?}")]
    Gate {
        /// Supplied settings.
        params: GateParams,
    },
    /// The keyed gate width is zero or overflows.
    #[error("a gate of {params:?}")]
    Keyed {
        /// Supplied settings.
        params: KeyedParams,
    },
}

/// The `count` primes from `base` on, after the first `skip` of them: the sizes of tables that each take the smallest primes from `base`
/// on that no table before them took.
pub fn prime_sizes(base: u64, skip: usize, count: usize) -> Result<Vec<u64>> {
    let mut sizes = Vec::new();
    sizes
        .try_reserve_exact(count)
        .map_err(|e| Error::backend(EmbeddingError::Allocation { count, source: e }))?;
    let (mut candidate, mut seen) = (base, 0);
    while sizes.len() < count {
        if prime(candidate) {
            if seen >= skip {
                sizes.push(candidate);
            }
            seen += 1;
        }
        candidate = candidate
            .checked_add(1)
            .ok_or_else(|| Error::request(EmbeddingError::Prime { base }))?;
    }
    Ok(sizes)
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
    while d <= v / d {
        if v.is_multiple_of(d) {
            return false;
        }
        d += 2;
    }
    true
}

/// How a row's last tokens hash to ids of rows of tables, a table an id.
///
/// For each `m` of `2..=n`, a row's last `m` tokens, shifted by `s` of `0..m`, are mixed as `xor` over `s` of `token · multiplier[s]`,
/// in `u64`; an id of table `j` of those of `m` is `mixed % sizes[j] + offsets[j]`. A shifted token is `fill` where the shift reaches
/// before the sequence's first row, or over a `stop` token if there is one; a row's own token is itself, `stop` or not.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NGramHash {
    /// The longest n-gram, `n`, at least 2.
    pub n: usize,
    /// Tables of each n-gram length.
    pub tables: usize,
    /// One for each shift, `n` of them. No product of a token and its multiplier may overflow `u64`.
    pub multipliers: Vec<u64>,
    /// Rows of each table, `(n - 1) · tables` of them, those of `m = 2` first.
    pub sizes: Vec<u64>,
    /// The first row of each table among all.
    pub offsets: Vec<u64>,
    /// What a token before the sequence, or past a `stop`, becomes.
    pub fill: u32,
    /// The token that blocks a history, if any.
    pub stop: Option<u32>,
}

impl NGramHash {
    /// The hash of n-grams of up to `n` tokens, `tables` of each length, by `multipliers`: its tables' sizes the primes from `from` on
    /// after the first `skip` of them ([`prime_sizes`]), their offsets from 0 in order; a history before the sequence is `fill`, and
    /// `stop` blocks one. Gives it, and how many rows its tables have.
    pub fn of_primes(
        (n, tables): (usize, usize),
        multipliers: Vec<u64>,
        (from, skip): (u64, usize),
        (fill, stop): (u32, Option<u32>),
    ) -> Result<(Self, u64)> {
        let count = n.checked_sub(1).and_then(|m| m.checked_mul(tables));
        let count = count.ok_or_else(|| Error::request(EmbeddingError::Count { tables, n }))?;
        let sizes = prime_sizes(from, skip, count)?;
        let mut offsets = Vec::with_capacity(count);
        let mut rows: u64 = 0;
        for size in &sizes {
            offsets.push(rows);
            rows = rows.checked_add(*size).ok_or_else(|| {
                Error::request(EmbeddingError::Sizes {
                    sizes: sizes.clone(),
                })
            })?;
        }
        let hash = Self {
            n,
            tables,
            multipliers,
            sizes,
            offsets,
            fill,
            stop,
        };
        hash.check()?;
        Ok((hash, rows))
    }

    /// Ids a row has: `(n - 1) · tables`.
    pub fn ids(&self) -> usize {
        self.sizes.len()
    }

    /// Appends to `ids` those of the row at `at` of `history`, a sequence's tokens from its first that are known; ids that are checked
    /// to fit `u32`.
    pub fn row_ids(&self, history: &[u32], at: usize, ids: &mut Vec<u32>) {
        // The row's token shifted by `s`: `fill` past the first known token or over a stop.
        let shifted = |s: usize| {
            let Some(from) = at.checked_sub(s) else {
                return self.fill;
            };
            if self
                .stop
                .is_some_and(|stop| history[from..at].contains(&stop))
            {
                self.fill
            } else {
                history[from]
            }
        };
        let mut mixed = u64::from(shifted(0)).wrapping_mul(self.multipliers[0]);
        for m in 2..=self.n {
            mixed ^= u64::from(shifted(m - 1)).wrapping_mul(self.multipliers[m - 1]);
            let tables = (m - 2) * self.tables..(m - 1) * self.tables;
            for (size, offset) in self.sizes[tables.clone()].iter().zip(&self.offsets[tables]) {
                ids.push(u32::try_from(mixed % size + offset).unwrap_or(u32::MAX));
            }
        }
    }

    /// The tokens a sequence keeps: its last `n - 1`, `u32`.
    pub fn history(&self) -> TensorDesc {
        TensorDesc::new(DType::U32, [self.n.saturating_sub(1)])
    }

    /// Fails unless every row it names is one of tables of `rows` rows: each table's first row and its size within them.
    pub fn check_rows(&self, rows: u64) -> Result<()> {
        let mut ends =
            (self.offsets.iter().zip(&self.sizes)).map(|(offset, size)| offset.checked_add(*size));
        let within = |end: Option<u64>| end.is_some_and(|end| end <= rows);
        if self.offsets.len() != self.sizes.len() || !ends.all(within) {
            return Err(Error::mismatch(EmbeddingError::Tables {
                rows,
                sizes: self.sizes.clone(),
                offsets: self.offsets.clone(),
            }));
        }
        Ok(())
    }

    /// Whether the settings fit each other, and every id fits `u32`.
    pub fn check(&self) -> Result<()> {
        let tables = self
            .n
            .checked_sub(1)
            .and_then(|m| m.checked_mul(self.tables));
        let mut ids = self.sizes.iter().zip(&self.offsets);
        let fit = ids.all(|(size, offset)| {
            *size > 0 && size.checked_add(*offset).is_some_and(|end| end <= 1 << 32)
        });
        let ok = self.n >= 2
            && tables == Some(self.sizes.len())
            && self.offsets.len() == self.sizes.len()
            && self.multipliers.len() == self.n
            && fit;
        if ok {
            Ok(())
        } else {
            Err(Error::mismatch(EmbeddingError::Hash { hash: self.clone() }))
        }
    }
}

/// Ids of hashed n-grams.
pub trait NGramIds: Backend {
    /// Encodes each row's ids, as [`NGramHash`] says, `[rows, ids]` little-endian `u32`, of `tokens`, `u32`, each first mapped through
    /// `map` if given: a `u32` for each token id, which the tokens are hashed and kept as. A sequence's tokens before its step are its
    /// kept ones, [`NGramHash::history`], the last before it last; those before its first row are none. Its last tokens after its rows
    /// go in its `next`. A token past the map fails the batch.
    fn ngram_ids(
        &self,
        batch: &mut Self::Batch,
        hash: &NGramHash,
        tokens: &Self::Buffer,
        sequences: &mut [KeptTensor<'_, Self>],
        map: Option<&Self::Buffer>,
        out: &mut Self::Buffer,
    ) -> Result<()>;
}

/// Checks the sizes of an [`NGramIds::ngram_ids`] call.
pub fn check_ngram_ids<B: Backend>(
    hash: &NGramHash,
    tokens: &B::Buffer,
    sequences: &[KeptTensor<'_, B>],
    map: Option<&B::Buffer>,
    out: &B::Buffer,
) -> Result<()> {
    hash.check()?;
    if let Some(map) = map {
        TensorDesc::count_rows(DType::U32, 1, map.byte_len())?;
    }
    let rows = TensorDesc::count_rows(DType::U32, 1, tokens.byte_len())?;
    TensorDesc::new(DType::U32, [rows, hash.ids()]).check_bytes(out.byte_len())?;
    let bytes = hash.history().byte_len();
    let mut total: usize = 0;
    for s in sequences {
        s.check(bytes)?;
        total = total.saturating_add(s.rows);
    }
    if total != rows {
        return Err(Error::mismatch(EmbeddingError::Sequences { total, rows }));
    }
    Ok(())
}

/// Sizes of a [`StreamGate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GateParams {
    /// Activation type, `T`.
    pub dtype: DType,
    /// Streams of a row.
    pub streams: usize,
    /// Width of a stream.
    pub hidden: usize,
}

/// A value gated for each stream by a key of that stream.
pub trait StreamGate: Backend {
    /// Encodes `T(sigmoid(sign(d) · sqrt(max(|d|, 10^-6))) · value)` for each stream of each row, `[rows, streams · hidden]`, where `d =
    /// Σ key · stream / f32(√hidden)`, of the stream's `hidden` values of `keys` and `streams`, and `sign(0) = 0`. `value` is `[rows,
    /// hidden]`. All in `f32`; sums in order.
    fn stream_gate(
        &self,
        batch: &mut Self::Batch,
        params: &GateParams,
        keys: &Self::Buffer,
        streams: &Self::Buffer,
        value: &Self::Buffer,
        out: &mut Self::Buffer,
    ) -> Result<()>;
}

/// Checks the sizes of a [`StreamGate::stream_gate`] call.
pub fn check_stream_gate<B: Backend>(
    params: &GateParams,
    keys: &B::Buffer,
    streams: &B::Buffer,
    value: &B::Buffer,
    out: &B::Buffer,
) -> Result<()> {
    let width = params.streams.checked_mul(params.hidden).filter(|&w| w > 0);
    let width = width.ok_or_else(|| Error::mismatch(EmbeddingError::Gate { params: *params }))?;
    let rows = TensorDesc::count_rows(params.dtype, width, keys.byte_len())?;
    for (buffer, width) in [(streams, width), (value, params.hidden), (out, width)] {
        TensorDesc::new(params.dtype, [rows, width]).check_bytes(buffer.byte_len())?;
    }
    Ok(())
}

/// Sizes and settings of a [`KeyedGate`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KeyedParams {
    /// Activation type, `T`.
    pub dtype: DType,
    /// Streams of a row.
    pub streams: usize,
    /// Width of a stream.
    pub width: usize,
    /// Added to each mean square.
    pub eps: f32,
    /// The least magnitude whose root the gate takes.
    pub floor: f32,
}

/// Each stream plus a value, gated by how well the stream matches a key of its own.
pub trait KeyedGate: Backend {
    /// Encodes, for each stream `s` of each row of `streams` (`[rows, streams · width]`), `T(s + g · value)`, all in `f32`: `g =
    /// sigmoid(copysign(sqrt(max(|d|, floor)), d))`, `d = (Σ s · w · key) · (r(s) · r(key)) · width^-1/2`, `r(v) = (Σ v² / width +
    /// eps)^-1/2`, with `w` the stream's row of `weights` (`f32` `[streams, width]`) and the sums in order. A row of `keyed` is each
    /// stream's key, then the row's value: `[rows, (streams + 1) · width]`.
    fn keyed_gate(
        &self,
        batch: &mut Self::Batch,
        params: &KeyedParams,
        weights: &Self::Buffer,
        keyed: &Self::Buffer,
        streams: &Self::Buffer,
        out: &mut Self::Buffer,
    ) -> Result<()>;
}

/// Checks the sizes of a [`KeyedGate::keyed_gate`] call, and gives its rows.
pub fn check_keyed_gate<B: Backend>(
    params: &KeyedParams,
    weights: &B::Buffer,
    keyed: &B::Buffer,
    streams: &B::Buffer,
    out: &B::Buffer,
) -> Result<usize> {
    let width = params.streams.checked_mul(params.width).filter(|&w| w > 0);
    let width = width.ok_or_else(|| Error::mismatch(EmbeddingError::Keyed { params: *params }))?;
    let rows = TensorDesc::count_rows(params.dtype, width, streams.byte_len())?;
    TensorDesc::new(DType::F32, [params.streams, params.width]).check_bytes(weights.byte_len())?;
    TensorDesc::new(params.dtype, [rows, width + params.width]).check_bytes(keyed.byte_len())?;
    TensorDesc::new(params.dtype, [rows, width]).check_bytes(out.byte_len())?;
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::prime_sizes;

    #[test]
    fn tables_take_the_primes_from_the_base_that_those_before_them_did_not() {
        assert_eq!(prime_sizes(10, 0, 2).unwrap(), [11, 13]);
        assert_eq!(prime_sizes(10, 2, 3).unwrap(), [17, 19, 23]);
        assert_eq!(prime_sizes(2, 0, 1).unwrap(), [2]);
        assert!(prime_sizes(u64::MAX - 1, 0, 1).is_err());
    }
}
