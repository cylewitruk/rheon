//! Memory budgets, counted in units, in bytes.

use crate::{Error, Result};

/// An invalid memory budget.
#[derive(Debug, thiserror::Error)]
pub enum BudgetError {
    /// The requested allocation exceeds the address space.
    #[error("{count} of {unit} bytes")]
    Overflow {
        /// Number of entries.
        count: usize,
        /// Unit.
        unit: usize,
    },
}

/// `count` units of `unit` bytes each, if that many fit.
pub fn bytes(count: usize, unit: usize) -> Result<usize> {
    count
        .checked_mul(unit)
        .ok_or_else(|| Error::request(BudgetError::Overflow { count, unit }))
}
