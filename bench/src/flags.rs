//! How an engine on Metal runs, from the words after its arm.

use std::time::Duration;

use rheon_backend_metal::{Awake, Backend};
use rheon_bench::{Error, Result};

use crate::files::told;

/// How an engine on Metal runs: whether it notes what the GPU ran, each launch apart, and keeps the GPU awake, with launches
/// of what length.
#[derive(Clone, Copy, Debug, Default)]
pub struct Flags {
    pub timed: bool,
    pub apart: bool,
    pub awake: Option<Duration>,
    pub kept: bool,
}

impl Flags {
    /// Keeps `backend`'s GPU awake, if they ask.
    pub fn keep_awake(&self, backend: &Backend) -> Result<Option<Awake>> {
        (self.awake)
            .map(|launch| backend.keep_awake(launch))
            .transpose()
            .map_err(told)
    }

    /// How long the launches that keep the GPU awake are meant to take, in µs; none if it isn't kept awake.
    pub fn awake_launch_us(&self) -> Option<u128> {
        self.awake.map(|launch| launch.as_micros())
    }
}

/// Ends keeping the GPU awake, if it was: fails if a launch did, as the run's times are then not what was asked for.
pub fn end_awake(awake: Option<Awake>) -> Result<()> {
    (awake.map_or(Ok(()), Awake::finish))
        .map_err(|e| Error::new(format!("the GPU wasn't kept awake: {e}")))
}
