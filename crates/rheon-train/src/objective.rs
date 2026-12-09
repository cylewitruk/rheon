//! What an update learns from.

use rheon_core::{Error, Result};

/// One sequence of an update: its tokens, and the target of each row, which counts where its mask says.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Example {
    /// The sequence's tokens.
    pub tokens: Vec<u32>,
    /// Each row's target: a valid id, also where it doesn't count.
    pub targets: Vec<u32>,
    /// Whether each row's target counts.
    pub mask: Vec<bool>,
}

impl Example {
    /// `tokens`, each row's target the next token; the last row's doesn't count.
    pub fn next_tokens(tokens: Vec<u32>) -> Self {
        let mut targets: Vec<u32> = tokens.iter().skip(1).copied().collect();
        targets.push(0);
        let mut mask = vec![true; tokens.len()];
        if let Some(last) = mask.last_mut() {
            *last = false;
        }
        Self {
            tokens,
            targets,
            mask,
        }
    }

    /// Fails unless it has a target and a mark for each token, one at least.
    pub fn check(&self) -> Result<()> {
        let rows = self.tokens.len();
        if rows == 0 || self.targets.len() != rows || self.mask.len() != rows {
            return Err(Error::Shape(format!(
                "a sequence of {rows} tokens, {} targets and {} marks",
                self.targets.len(),
                self.mask.len()
            )));
        }
        Ok(())
    }
}

/// What an update learns from: the seeds of its statistics' gradients. Those here are made before the update's first forward; one
/// whose seeds need the update's statistics comes with its first user.
pub trait Objective {
    /// For each sequence of `update`, each row's seeds of its `[log p, log Σ]`, `f32`, laid out as the statistics are; none if the
    /// update has nothing to learn.
    fn seeds(&self, update: &[Example]) -> Result<Option<Vec<Vec<f32>>>>;

    /// The update's loss, of each sequence's statistics `stats`, laid out as [`seeds`](Self::seeds) lays out theirs.
    fn loss(&self, update: &[Example], stats: &[Vec<f32>]) -> f32;
}

/// The mean cross-entropy of the update's targets that count: `(−1/N, 0)` for each such row, `(0, 0)` for another, `N` the update's
/// rows that count.
#[derive(Clone, Copy, Debug, Default)]
pub struct CrossEntropy;

impl Objective for CrossEntropy {
    fn seeds(&self, update: &[Example]) -> Result<Option<Vec<Vec<f32>>>> {
        let counted: usize = update
            .iter()
            .map(|e| e.mask.iter().filter(|&&m| m).count())
            .sum();
        if counted == 0 {
            return Ok(None);
        }
        #[expect(
            clippy::cast_precision_loss,
            reason = "a count of rows, as the reference divides by it"
        )]
        let seed = -1.0 / counted as f32;
        let seeds = update
            .iter()
            .map(|e| {
                e.check()?;
                Ok(e.mask
                    .iter()
                    .flat_map(|&m| [if m { seed } else { 0.0 }, 0.0])
                    .collect())
            })
            .collect::<Result<_>>()?;
        Ok(Some(seeds))
    }

    /// The mean of `−log p` over the rows that count, summed in `f64`.
    fn loss(&self, update: &[Example], stats: &[Vec<f32>]) -> f32 {
        let (mut sum, mut counted) = (0.0_f64, 0_usize);
        for (example, stats) in update.iter().zip(stats) {
            for (row, &counts) in stats.as_chunks::<2>().0.iter().zip(&example.mask) {
                if counts {
                    sum -= f64::from(row[0]);
                    counted += 1;
                }
            }
        }
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_precision_loss,
            reason = "a mean in f32 of a sum made in f64"
        )]
        let mean = (sum / counted as f64) as f32;
        mean
    }
}
