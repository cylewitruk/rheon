//! What drives the GPU of an Apple silicon host, and how it is tuned.

use std::{
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};

use rheon_cluster::Driver;
use rheon_core::{Error, Result};
use rheon_devices::{Hold, Opens, Purpose};

use crate::{Awake, Backend};

/// The GPU of an Apple silicon host.
///
/// ```
/// use std::time::Duration;
///
/// use rheon_backend_metal::Metal;
/// use rheon_cluster::Host;
///
/// let gpu = Host::local("desk")
///     .device("gpu")
///     .driven_by(Metal::new().with_keepalive(Duration::from_micros(50)))
///     .host_memory();
/// ```
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Metal {
    keepalive: Option<Duration>,
    gpu_times: Option<PathBuf>,
    escaped_decoded_from: Option<usize>,
    freed_kept: Option<usize>,
}

impl Metal {
    /// The system's default GPU, tuned in no way.
    pub fn new() -> Self {
        Self::default()
    }

    /// Keeps the GPU from sleeping between steps, by launches that are each meant to take `launch`: a step may wait for the one that runs.
    /// It may sleep unless this is set. [`Awake::LAUNCH`] is the length that was measured best.
    #[must_use]
    pub const fn with_keepalive(mut self, launch: Duration) -> Self {
        self.keepalive = Some(launch);
        self
    }

    /// Writes every command buffer's times to the file at `path`, made anew, as it completes ([`Backend::with_gpu_times`]): for diagnostics.
    #[must_use]
    pub fn with_gpu_times(mut self, path: impl Into<PathBuf>) -> Self {
        self.gpu_times = Some(path.into());
        self
    }

    /// Decodes escaped weights first in a forward product of `rows` rows an expert or more, which reads them in place otherwise
    /// ([`Backend::with_escaped_decoded_from`]): a choice of speed, measured per host class.
    #[must_use]
    pub const fn with_escaped_decoded_from(mut self, rows: usize) -> Self {
        self.escaped_decoded_from = Some(rows);
        self
    }

    /// Keeps up to `bytes` of freed memory for reuse ([`Backend::keep_freed`]); [as its purpose asks](Purpose::freed_kept) unless this is set.
    #[must_use]
    pub const fn with_freed_kept(mut self, bytes: usize) -> Self {
        self.freed_kept = Some(bytes);
        self
    }

    /// How long the launches that keep the GPU awake are meant to take, if it is kept so.
    pub const fn keepalive(&self) -> Option<Duration> {
        self.keepalive
    }

    /// Where command buffers' times are written, if anywhere.
    pub fn gpu_times(&self) -> Option<&Path> {
        self.gpu_times.as_deref()
    }

    /// Rows an expert from which escaped weights are decoded first, if they are.
    pub const fn escaped_decoded_from(&self) -> Option<usize> {
        self.escaped_decoded_from
    }

    /// Bytes of freed memory kept for reuse by a device opened for `purpose`.
    pub const fn freed_kept(&self, purpose: Purpose) -> usize {
        match self.freed_kept {
            Some(bytes) => bytes,
            None => purpose.freed_kept(),
        }
    }
}

impl Driver for Metal {
    const NAME: &'static str = "metal";
}

impl Opens for Metal {
    type Backend = Backend;
    type Hold = Option<Awake>;

    fn open(&self, purpose: Purpose) -> Result<(Arc<Backend>, Option<Awake>)> {
        let mut backend = Backend::new()?.with_escaped_decoded_from(self.escaped_decoded_from);
        if let Some(path) = &self.gpu_times {
            backend = backend.with_gpu_times(path)?;
        }
        backend.keep_freed(self.freed_kept(purpose));

        let awake = (self.keepalive)
            .map(|launch| backend.keep_awake(launch))
            .transpose()?;
        Ok((Arc::new(backend), awake))
    }
}

/// Keeping the GPU awake ends with the engine: a launch that failed fails it, as the run's times aren't then what was asked for.
impl Hold for Awake {
    fn finish(self) -> Result<()> {
        Self::finish(self).map_err(Error::Upstream)
    }
}
