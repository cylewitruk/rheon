//! What drives an NVIDIA GPU, and how it is tuned.

use std::sync::Arc;

use rheon_cluster::{Driver, Map, Value};
use rheon_core::Result;
use rheon_devices::{Opens, Purpose};

use crate::{Backend, Candidate};

/// An NVIDIA GPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cuda {
    ordinal: u32,
    candidate: Candidate,
    packed_scratch: Option<usize>,
    freed_kept: Option<usize>,
}

impl Cuda {
    /// The device `ordinal`, as CUDA counts those of a host, tuned in no way.
    pub const fn ordinal(ordinal: u32) -> Self {
        Self {
            ordinal,
            candidate: Candidate::Control,
            packed_scratch: None,
            freed_kept: None,
        }
    }

    /// Runs the kernels of `candidate` where it has some, to compare with those that run otherwise ([`Backend::with_candidate`]).
    #[must_use]
    pub const fn with_candidate(mut self, candidate: Candidate) -> Self {
        self.candidate = candidate;
        self
    }

    /// Holds the temporary storage of each packed projection or warp expert call to `bytes` ([`Backend::with_packed_scratch`]).
    #[must_use]
    pub const fn with_packed_scratch(mut self, bytes: usize) -> Self {
        self.packed_scratch = Some(bytes);
        self
    }

    /// Keeps up to `bytes` of freed device memory for reuse ([`Backend::keep_freed`]); [as its purpose asks](Purpose::freed_kept) unless this is
    /// set.
    #[must_use]
    pub const fn with_freed_kept(mut self, bytes: usize) -> Self {
        self.freed_kept = Some(bytes);
        self
    }

    /// Which device it is, as CUDA counts those of a host.
    pub const fn number(&self) -> u32 {
        self.ordinal
    }

    /// The kernels that it runs.
    pub const fn candidate(&self) -> Candidate {
        self.candidate
    }

    /// Bytes of temporary storage that a packed call is held to, if it is.
    pub const fn packed_scratch(&self) -> Option<usize> {
        self.packed_scratch
    }

    /// Bytes of freed device memory kept for reuse by a device opened for `purpose`.
    pub const fn freed_kept(&self, purpose: Purpose) -> usize {
        match self.freed_kept {
            Some(bytes) => bytes,
            None => purpose.freed_kept(),
        }
    }
}

impl Driver for Cuda {
    const NAME: &'static str = "cuda";

    /// By its number: `cuda0`.
    fn label(&self) -> String {
        format!("{}{}", Self::NAME, self.ordinal)
    }

    fn options(&self) -> Map<String, Value> {
        Map::from_iter([("ordinal".to_owned(), self.ordinal.into())])
    }
}

impl Opens for Cuda {
    type Backend = Backend;
    type Hold = ();

    fn open(&self, purpose: Purpose) -> Result<(Arc<Backend>, ())> {
        let mut backend = Backend::on(self.ordinal as usize)?.with_candidate(self.candidate);
        if let Some(bytes) = self.packed_scratch {
            backend = backend.with_packed_scratch(bytes);
        }
        backend.keep_freed(self.freed_kept(purpose));
        Ok((Arc::new(backend), ()))
    }
}

#[cfg(test)]
mod tests {
    use rheon_cluster::json;

    use super::*;

    /// Tuning isn't part of what tells one device from another.
    #[test]
    fn a_description_says_which_device_and_not_how_it_is_tuned() {
        let tuned = Cuda::ordinal(1)
            .with_candidate(Candidate::Rows)
            .with_packed_scratch(0)
            .with_freed_kept(7);

        assert_eq!(tuned.options(), Cuda::ordinal(1).options());
        assert_eq!(tuned.label(), "cuda1");
        assert_eq!(Value::Object(tuned.options()), json!({"ordinal": 1}));
    }

    #[test]
    fn freed_memory_is_kept_beside_experts_unless_told_otherwise() {
        let plain = Cuda::ordinal(0);
        assert_eq!(plain.freed_kept(Purpose::Model), 0);
        assert_eq!(plain.freed_kept(Purpose::Experts), 1 << 30);

        let told = plain.with_freed_kept(7);
        assert_eq!(
            [Purpose::Model, Purpose::Experts].map(|purpose| told.freed_kept(purpose)),
            [7; 2]
        );
    }
}
