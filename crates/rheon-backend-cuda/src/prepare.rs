//! CUDA kernel selection and per-call scratch alongside the shared allocation cache.

use std::sync::Arc;

use rheon_core::{
    Result,
    prepare::{BackendSettings, Prepare},
};
use rheon_settings::{self as settings, Section, Settings};
use serde::{Deserialize, Serialize};

use crate::{Backend, Candidate};

/// Optional overrides for an engine using the CUDA backend.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(default)]
pub struct CudaSettings {
    /// The family to compare with the control.
    pub candidate: Option<Candidate>,
    /// Temporary F32 storage per packed projection or warp expert call.
    pub packed_scratch_bytes: Option<usize>,
}

impl Section for CudaSettings {
    const NAME: &'static str = "cuda";
}

impl Prepare for Backend {
    type Hold = ();
    type Settings = (BackendSettings, CudaSettings);

    fn settings(settings: &mut Settings, experts: bool) -> settings::Result<Self::Settings> {
        Ok((
            BackendSettings::read(settings, experts)?,
            settings.section()?,
        ))
    }

    fn prepare(mut self, (common, tuning): &Self::Settings) -> Result<(Arc<Self>, ())> {
        self.keep_freed(common.keep_freed()?);
        if let Some(candidate) = tuning.candidate {
            self = self.with_candidate(candidate);
        }
        if let Some(bytes) = tuning.packed_scratch_bytes {
            self = self.with_packed_scratch(bytes);
        }
        Ok((Arc::new(self), ()))
    }
}

#[cfg(test)]
mod tests {
    use rheon_core::prepare::Prepare as _;
    use rheon_settings::{Layers, Settings};

    use super::{Backend, Candidate};

    /// Absent overrides keep programmatic choices. Explicit zero is a real budget.
    #[test]
    fn optional_overrides() {
        let (_, defaults) = Backend::settings(&mut Settings::default(), false).unwrap();
        assert_eq!(defaults.candidate, None);
        assert_eq!(defaults.packed_scratch_bytes, None);

        let mut settings = Layers::new()
            .toml("[cuda]\ncandidate = \"rows\"\npacked_scratch_bytes = 8192")
            .change("cuda.candidate=attention")
            .unwrap()
            .change("cuda.packed_scratch_bytes=0")
            .unwrap()
            .change("store.keep_freed_mib=12")
            .unwrap()
            .change("cuda.unknown=2")
            .unwrap()
            .settings()
            .unwrap();
        let (common, tuning) = Backend::settings(&mut settings, true).unwrap();
        assert_eq!(tuning.candidate, Some(Candidate::Attention));
        assert_eq!(tuning.packed_scratch_bytes, Some(0));
        assert_eq!(common.keep_freed_mib, 12);
        assert_eq!(settings.unread(), ["cuda.unknown"]);
    }

    /// Unsupported names cannot silently measure the control.
    #[test]
    fn candidate_names() {
        for (name, choice) in [
            ("control", Candidate::Control),
            ("projections", Candidate::Projections),
            ("rows", Candidate::Rows),
            ("attention", Candidate::Attention),
            ("reductions", Candidate::Reductions),
            ("index", Candidate::Index),
            ("stream", Candidate::Stream),
            ("paired", Candidate::Paired),
        ] {
            let mut settings = Layers::new()
                .change(&format!("cuda.candidate={name}"))
                .unwrap()
                .settings()
                .unwrap();
            let (_, tuning) = Backend::settings(&mut settings, false).unwrap();
            assert_eq!(tuning.candidate, Some(choice));
            assert_eq!(settings.unread(), [] as [String; 0]);
        }

        let mut settings = Layers::new()
            .change("cuda.candidate=unknown")
            .unwrap()
            .settings()
            .unwrap();
        assert!(Backend::settings(&mut settings, false).is_err());
    }
}
