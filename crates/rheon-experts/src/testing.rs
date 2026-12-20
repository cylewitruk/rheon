//! Fixtures for tests of other crates.

use rheon_core::{ExpertKey, Priority};

use crate::Keep;

/// Means to keep every expert, so that work with them may start before they are known to be needed ([`Keep::stays`]), and drops the
/// first it is shown when it must.
#[derive(Clone, Copy, Debug, Default)]
pub struct KeepAll;

impl Keep for KeepAll {
    fn used(&mut self, _: u16, _: &[u16], _: Priority) -> bool {
        false
    }

    fn next_to_drop(&mut self, _: &[ExpertKey]) -> usize {
        0
    }

    fn stays(&self, _: ExpertKey) -> bool {
        true
    }
}
