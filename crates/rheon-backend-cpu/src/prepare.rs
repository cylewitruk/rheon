//! The backend prepared for an engine: it needs nothing.

use std::sync::Arc;

use rheon_core::{
    Result,
    prepare::{BackendSettings, Prepare},
};
use rheon_settings::{self as settings, Settings};

use crate::Backend;

/// The CPU needs nothing prepared.
impl Prepare for Backend {
    type Hold = ();
    type Settings = BackendSettings;

    fn settings(settings: &mut Settings, experts: bool) -> settings::Result<Self::Settings> {
        BackendSettings::read(settings, experts)
    }

    fn prepare(self, _: &Self::Settings) -> Result<(Arc<Self>, ())> {
        Ok((Arc::new(self), ()))
    }
}
