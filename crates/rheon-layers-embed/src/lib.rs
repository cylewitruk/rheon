//! Embeddings beside a token's own: ids of hashed n-grams of a row's last tokens, and a gate of a value per stream.
//!
//! `T` is the activation type; `T(…)` rounds to it and everything else is `f32`.

#![forbid(unsafe_code)]

use rheon_core::{Backend, DType, DeviceBuffer as _, Error, Result, TensorDesc};
use rheon_layers_base::KeptTensor;

/// How a row's last tokens hash to ids of rows of tables, a table an id.
///
/// For each `m` of `2..=n`, a row's last `m` tokens, shifted by `s` of `0..m`, are mixed as `xor` over `s` of `token · multiplier[s]`,
/// in `u64`; an id of table `j` of those of `m` is `mixed % sizes[j] + offsets[j]`. A shifted token is `end` where the shift reaches
/// before the sequence's first row or over an `end` token; a row's own token is itself, `end` or not.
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
    /// The token that ends a history.
    pub end: u32,
}

impl NGramHash {
    /// Ids a row has: `(n - 1) · tables`.
    pub fn ids(&self) -> usize {
        self.sizes.len()
    }

    /// Appends to `ids` those of the row at `at` of `history`, a sequence's tokens from its first that are known; ids that are checked
    /// to fit `u32`.
    pub fn row_ids(&self, history: &[u32], at: usize, ids: &mut Vec<u32>) {
        // The row's token shifted by `s`: `end` past the first known token or over an end token.
        let shifted = |s: usize| {
            let Some(from) = at.checked_sub(s) else {
                return self.end;
            };
            if history[from..at].contains(&self.end) {
                self.end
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
            Err(Error::Shape(format!("a hash of {self:?}")))
        }
    }
}

/// Ids of hashed n-grams.
pub trait NGramIds: Backend {
    /// Encodes each row's ids, as [`NGramHash`] says, `[rows, ids]` little-endian `u32`, of `tokens`, `u32`. A sequence's tokens before its
    /// step are its kept ones, [`NGramHash::history`], the last before it last; those before its first row are none. Its last
    /// tokens after its rows go in its `next`.
    fn ngram_ids(
        &self,
        batch: &mut Self::Batch,
        hash: &NGramHash,
        tokens: &Self::Buffer,
        sequences: &mut [KeptTensor<'_, Self>],
        out: &mut Self::Buffer,
    ) -> Result<()>;
}

/// Checks the sizes of an [`NGramIds::ngram_ids`] call.
pub fn check_ngram_ids<B: Backend>(
    hash: &NGramHash,
    tokens: &B::Buffer,
    sequences: &[KeptTensor<'_, B>],
    out: &B::Buffer,
) -> Result<()> {
    hash.check()?;
    let rows = TensorDesc::count_rows(DType::U32, 1, tokens.byte_len())?;
    TensorDesc::new(DType::U32, [rows, hash.ids()]).check_bytes(out.byte_len())?;
    let bytes = hash.history().byte_len();
    let mut total: usize = 0;
    for s in sequences {
        s.check(bytes)?;
        total = total.saturating_add(s.rows);
    }
    if total != rows {
        return Err(Error::Shape(format!(
            "{total} rows of sequences for {rows}"
        )));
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
    let width = width.ok_or_else(|| Error::Shape(format!("a gate of {params:?}")))?;
    let rows = TensorDesc::count_rows(params.dtype, width, keys.byte_len())?;
    for (buffer, width) in [(streams, width), (value, params.hidden), (out, width)] {
        TensorDesc::new(params.dtype, [rows, width]).check_bytes(buffer.byte_len())?;
    }
    Ok(())
}
