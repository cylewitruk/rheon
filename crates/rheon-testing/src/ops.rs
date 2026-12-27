//! Each op family's kernels on a device against the CPU's, as tests generic over both backends. A device backend's tests give a
//! [`Pair`] to each module's macro, which declares the module's tests there.

pub mod attn;
pub mod backward;
pub mod blocks;
pub mod choose;
pub mod index;
pub mod ngrams;
pub mod residual;

/// A device backend, and the CPU's to check it against.
pub struct Pair<D, C> {
    /// The backend under test.
    pub device: D,
    /// The CPU's backend.
    pub cpu: C,
}
