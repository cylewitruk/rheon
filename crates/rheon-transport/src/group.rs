//! Ranks that all take part in the same operation.

use std::time::Instant;

use rheon_core::{DType, Error, Result};

/// A sum requested an unsupported element type.
#[derive(Debug, thiserror::Error)]
#[error("rank {rank} wants a sum as {dtype:?}")]
pub struct SumType {
    /// The rank requesting the sum.
    pub rank: usize,
    /// Requested output type.
    pub dtype: DType,
}

/// A rank's end of a group: ranks that gather each other's bytes, and make sums of that. How they are connected, as a ring or a
/// mesh, is the transport's.
///
/// A group fails as one. Every error ends it, on every rank, and reports permanent link loss with the reason: a rank that fails or runs out of
/// time fails every ticket not yet waited for, and one that leaves, by dropping its end, fails those that still lack a rank's part.
/// So a rank may leave once it has waited for its own tickets. Nothing is submitted to a group that has ended.
pub trait Group: Send + Sync {
    /// A gather that this rank gave its part to.
    type Ticket: Send + 'static;

    /// This rank's number, from 0.
    fn rank(&self) -> usize;

    /// How many ranks there are.
    fn ranks(&self) -> usize;

    /// Gives `part` to the gather tagged `tag`, by `until`. `lengths` are the bytes of every rank's part, which may differ; all
    /// ranks give the same, or the gather fails. `part` is copied before this returns. Gathers under way at once have tags of their
    /// own, submitted in any order; a rank may use a tag again once it has waited for its ticket. Every ticket is waited for once.
    fn submit(
        &self,
        tag: u64,
        part: &[u8],
        lengths: &[usize],
        until: Instant,
    ) -> Result<Self::Ticket>;

    /// Writes every rank's part, in the ranks' order, into `into`, which they must fill exactly, by `until`.
    fn wait(&self, ticket: Self::Ticket, into: &mut [u8], until: Instant) -> Result<()>;

    /// Ends the group: every rank fails with `why`.
    fn fail(&self, why: &str);

    /// Gives `part` to a sum, a gather tagged `tag`, by `until`. Every rank's part has as many values.
    fn submit_sum(&self, tag: u64, part: &[f32], until: Instant) -> Result<Self::Ticket> {
        let bytes: Vec<u8> = part.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.submit(tag, &bytes, &vec![bytes.len(); self.ranks()], until)
    }

    /// Writes the sum of the ranks' parts into `into`, by `until`: added in `f32` in the ranks' order, then rounded once to `dtype`,
    /// `f32`, `f16` or `bf16`. The same bytes each time and on every rank, a NaN's payload aside; a transport that sums in its own
    /// way must give them too.
    fn wait_sum(
        &self,
        ticket: Self::Ticket,
        dtype: DType,
        into: &mut [f32],
        until: Instant,
    ) -> Result<()> {
        if !matches!(dtype, DType::F32 | DType::F16 | DType::BF16) {
            let error = SumType {
                rank: self.rank(),
                dtype,
            };
            self.fail(&error.to_string());
            return Err(Error::link_lost(error));
        }
        let mut parts = vec![0; self.ranks() * size_of_val(into)];
        self.wait(ticket, &mut parts, until)?;
        let mut values = parts.as_chunks().0.iter().map(|&b| f32::from_le_bytes(b));
        // From the first part, not from zero, which would turn a sum of `-0.0` into `0.0`.
        for (sum, value) in into.iter_mut().zip(&mut values) {
            *sum = value;
        }
        for _ in 1..self.ranks() {
            for (sum, value) in into.iter_mut().zip(&mut values) {
                *sum += value;
            }
        }
        for sum in into {
            *sum = dtype.round(*sum);
        }
        Ok(())
    }
}
