//! What a batch keeps until it resolves.

use std::fmt;

/// Values a batch keeps until it resolves: once its device has finished all of it, or it has failed. For what another device's
/// driver mustn't use again while the device may still read it.
#[derive(Default)]
pub struct Kept(pub Vec<Box<dyn Send>>);

impl fmt::Debug for Kept {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Kept({})", self.0.len())
    }
}
