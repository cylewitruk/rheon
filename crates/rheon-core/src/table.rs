//! Rows of a table that the host gathers by id, wherever they are kept.

use std::convert::Infallible;

use crate::{DType, Result};

/// A table, `[rows, width]`, whose rows the host gathers by id. [`Infallible`] is none: a model whose tables are in memory.
///
/// Bytes alone aren't a table:
///
/// ```compile_fail
/// use rheon_core::TableRows;
///
/// fn from_host<R: TableRows>() {}
/// from_host::<Vec<u8>>();
/// ```
#[diagnostic::on_unimplemented(
    message = "`{Self}` isn't a table whose rows the host gathers",
    label = "this doesn't implement `TableRows`"
)]
pub trait TableRows: Send + Sync + 'static {
    /// A gather under way.
    type Gather: GatherRows;

    /// Rows of the table.
    fn rows(&self) -> u64;

    /// The type of its values, and how many a row has.
    fn values(&self) -> (DType, usize);

    /// Starts gathering rows `ids`, repeated ids included. Each gather owns its request. Fails if an id isn't the table's.
    fn gather(&self, ids: &[u64]) -> Result<Self::Gather>;
}

/// Rows being gathered.
///
/// ```compile_fail
/// use rheon_core::GatherRows;
///
/// fn pending<G: GatherRows>() {}
/// pending::<Vec<u8>>();
/// ```
#[diagnostic::on_unimplemented(
    message = "`{Self}` isn't a gather of table rows",
    label = "this doesn't implement `GatherRows`"
)]
pub trait GatherRows: Send {
    /// Waits for the rows, and writes one raw row per id into `out`, in the order asked; no ids write no bytes. Fails if a read failed,
    /// or `out` isn't as long as the rows.
    fn finish(self, out: &mut [u8]) -> Result<()>;
}

impl TableRows for Infallible {
    type Gather = Self;

    fn rows(&self) -> u64 {
        match *self {}
    }

    fn values(&self) -> (DType, usize) {
        match *self {}
    }

    fn gather(&self, _: &[u64]) -> Result<Self> {
        match *self {}
    }
}

impl GatherRows for Infallible {
    fn finish(self, _: &mut [u8]) -> Result<()> {
        match self {}
    }
}
