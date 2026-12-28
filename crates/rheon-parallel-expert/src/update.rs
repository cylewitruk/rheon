//! Attempt and version identities for resident expert work.

use rheon_core::{Error, Result, pass::TrainAttempt};

/// The published version of an owner's parameters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OwnerVersion {
    /// The successful attempt that produced it, or zero before any updates.
    pub id: u64,
    /// The number of published updates.
    pub count: u32,
}

/// A try that works against one published owner version.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Update {
    /// The trainer's attempt.
    pub attempt: TrainAttempt,
    /// The owner version selected by the trainer.
    pub base: OwnerVersion,
}

impl Update {
    /// The candidate prepared by this attempt.
    pub fn candidate(self) -> Result<OwnerVersion> {
        let count = self
            .base
            .count
            .checked_add(1)
            .ok_or_else(|| Error::contract(UpdateError::Version))?;
        if self.attempt.id == 0 || self.attempt.base != self.base.count {
            return Err(Error::contract(UpdateError::Version));
        }
        Ok(OwnerVersion {
            id: self.attempt.id,
            count,
        })
    }
}

/// Why an expert owner cannot participate in a training attempt.
#[derive(Debug, thiserror::Error)]
pub enum UpdateError {
    /// The configured owners or projection records differ.
    #[error("expert update owners or projection layout differ")]
    Layout,
    /// The selected owner version does not match.
    #[error("expert update version does not match")]
    Version,
    /// The work belongs to a stale, duplicate or inactive attempt.
    #[error("expert update attempt is stale, duplicate or inactive")]
    Attempt,
    /// The work doesn't match its forward.
    #[error("expert backward has no matching unused forward")]
    Forward,
}
