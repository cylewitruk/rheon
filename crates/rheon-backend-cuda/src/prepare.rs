//! The backend prepared for an engine: the freed memory it keeps.

use std::sync::Arc;

use rheon_core::{
    Result,
    prepare::{BackendSettings, Prepare},
};
use rheon_settings::{self as settings, Settings};

use crate::Backend;

/// CUDA keeps the freed memory that the settings name.
impl Prepare for Backend {
    type Hold = ();
    type Settings = BackendSettings;

    fn settings(settings: &mut Settings, experts: bool) -> settings::Result<Self::Settings> {
        BackendSettings::read(settings, experts)
    }

    fn prepare(self, settings: &Self::Settings) -> Result<(Arc<Self>, ())> {
        self.keep_freed(settings.keep_freed()?);
        Ok((Arc::new(self), ()))
    }
}
