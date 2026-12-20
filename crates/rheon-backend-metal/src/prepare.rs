//! The backend prepared for an engine as the host's settings say: GPU times, escaped weights decoded first, the memory it keeps, and
//! the hold that keeps it awake.

use std::{sync::Arc, time::Duration};

use rheon_core::{
    Error, Result,
    prepare::{BackendSettings, Hold, Prepare},
};
use rheon_settings::{self as settings, Settings};

use crate::{Awake, Backend};

impl Prepare for Backend {
    type Hold = Option<Awake>;
    type Settings = BackendSettings;

    fn settings(settings: &mut Settings, experts: bool) -> settings::Result<BackendSettings> {
        BackendSettings::read(settings, experts)
    }

    fn prepare(self, settings: &BackendSettings) -> Result<(Arc<Self>, Self::Hold)> {
        let host = &settings.host;
        let mut backend = self.with_escaped_decoded_from(host.escaped_decoded_from);
        if let Some(path) = &host.gpu_times {
            backend = backend.with_gpu_times(path)?;
        }
        let backend = Arc::new(backend);
        backend.keep_freed(settings.keep_freed()?);

        let launch = Duration::from_micros(host.awake_launch_us);
        let awake = (host.awake)
            .then(|| backend.keep_awake(launch))
            .transpose()?;
        Ok((backend, awake))
    }
}

/// Keeping the GPU awake ends with the engine: a launch that failed fails it, as the run's times aren't then what was asked for.
impl Hold for Awake {
    fn finish(self) -> Result<()> {
        Self::finish(self).map_err(|e| Error::Backend(format!("the GPU wasn't kept awake: {e}")))
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use rheon_core::prepare::HostSettings;

    use crate::Awake;

    /// The setting's default is the backend's.
    #[test]
    fn launches_take_the_backends_length_unless_set() {
        let launch = Duration::from_micros(HostSettings::default().awake_launch_us);
        assert_eq!(launch, Awake::LAUNCH);
    }
}
