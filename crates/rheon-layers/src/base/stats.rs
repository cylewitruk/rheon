//! Statistics of rows against targets, which objectives are made of.

use rheon_core::{Backend, DType, Result};

use crate::base::Contribution;

/// Each row's statistics against its target token.
pub trait TokenStats: Backend {
    /// Encodes, for each row of `width` scores of type `dtype` and its target (`inputs`: the scores, then the targets, each a
    /// little-endian `u32` among them), `[log p, log Σ]` into `stats`, `f32`, `[rows, 2]`: the log-probability of the target under
    /// the softmax of the scores, `(score - largest) - log Σ exp(score - largest)`, and the log of the softmax's sum,
    /// `largest + log Σ exp(score - largest)`, or an infinite largest score itself. A target out of range fails the batch.
    fn token_stats(
        &self,
        batch: &mut Self::Batch,
        dtype: DType,
        width: usize,
        inputs: [&Self::Buffer; 2],
        stats: &mut Self::Buffer,
    ) -> Result<()>;
}

/// The gradient of [`TokenStats`].
pub trait TokenStatsBack: TokenStats {
    /// Encodes the scores' gradient from the forward's `scores` and `targets` (`saved`, in that order) and each row's statistics'
    /// gradient `dstats`, `f32`, `[rows, 2]`: `d log p · (δ(target) − p) + d log Σ · p`, each probability made again from its score,
    /// the row's largest and its sum, as the forward made them, so that a shift of a row's scores changes none; in `log Σ`'s part,
    /// against an infinite largest score, `exp(score - log Σ)`. Each statistic's part is made on its own, and one seeded with zero adds
    /// nothing.
    fn token_stats_back(
        &self,
        batch: &mut Self::Batch,
        dtype: DType,
        width: usize,
        saved: [&Self::Buffer; 2],
        dstats: &Self::Buffer,
        dscores: Contribution<'_, Self>,
    ) -> Result<()>;
}
