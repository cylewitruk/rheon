//! What a batch keeps until it resolves.

use std::fmt;

/// Values another driver must not reuse while this device may still read them. Normally released
/// at batch resolution. An indeterminate stream wait keeps them pinned indefinitely.
#[derive(Default)]
pub struct Kept(pub Vec<Box<dyn Send>>);

impl fmt::Debug for Kept {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Kept({})", self.0.len())
    }
}
