//! What drives a host's cores, for a builder to open.

use std::sync::Arc;

use rheon_cluster::Driver;
use rheon_core::Result;
use rheon_devices::{Opens, Purpose};

use crate::Backend;

/// A host's cores.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cpu;

impl Driver for Cpu {
    const NAME: &'static str = "cpu";
}

/// The CPU needs nothing prepared, and keeps nothing.
impl Opens for Cpu {
    type Backend = Backend;
    type Hold = ();

    fn open(&self, _: Purpose) -> Result<(Arc<Backend>, ())> {
        Ok((Arc::new(Backend::new()), ()))
    }
}
