//! `[cuda]`, which tunes [`Cuda`].

use rheon::cuda::{Candidate, Cuda};
use rheon_settings::Section;
use serde::{Deserialize, Serialize};

use super::Mib;

/// The first device, tuned in no way.
const FIRST: Cuda = Cuda::ordinal(0);

/// `[cuda]`.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(default)]
pub struct Tuning {
    /// The family of kernels to compare with the control.
    pub candidate: Candidate,
    /// Temporary F32 storage per packed projection or warp expert call.
    pub packed_scratch_bytes: Option<usize>,
    /// MiB of freed device memory kept for reuse; none for as much as the driver keeps.
    pub freed_kept_mib: Option<Mib>,
}

/// The driver's.
impl Default for Tuning {
    fn default() -> Self {
        Self {
            candidate: FIRST.candidate(),
            packed_scratch_bytes: FIRST.packed_scratch(),
            freed_kept_mib: None,
        }
    }
}

impl Section for Tuning {
    const NAME: &'static str = "cuda";
}

impl Tuning {
    /// The driver of the device `ordinal`, tuned so.
    pub fn driver(self, ordinal: u32) -> Cuda {
        let mut cuda = Cuda::ordinal(ordinal).with_candidate(self.candidate);
        if let Some(scratch) = self.packed_scratch_bytes {
            cuda = cuda.with_packed_scratch(scratch);
        }
        if let Some(kept) = self.freed_kept_mib {
            cuda = cuda.with_freed_kept(kept.bytes());
        }
        cuda
    }
}

#[cfg(test)]
mod tests {
    use rheon_settings::{Layers, Result};

    use super::*;

    /// What `changes` come to, and what of them nobody reads.
    fn read(changes: &[&str]) -> Result<(Cuda, Vec<String>)> {
        let layers = (changes.iter()).try_fold(Layers::new(), |layers, c| layers.change(c))?;
        let mut settings = layers.settings()?;
        let cuda = settings.section::<Tuning>()?.driver(0);
        Ok((cuda, settings.unread()))
    }

    /// Explicit zero is a real budget.
    #[test]
    fn the_driver_is_tuned_as_its_section_says() {
        assert_eq!(read(&[]).unwrap(), (FIRST, vec![]));

        let changes = [
            "cuda.candidate=attention",
            "cuda.packed_scratch_bytes=0",
            "cuda.freed_kept_mib=12",
            "cuda.unknown=2",
        ];
        let (cuda, unread) = read(&changes).unwrap();
        let wanted = FIRST
            .with_candidate(Candidate::Attention)
            .with_packed_scratch(0)
            .with_freed_kept(12 << 20);
        assert_eq!(cuda, wanted);
        assert_eq!(unread, ["cuda.unknown"]);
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
            let (cuda, _) = read(&[&format!("cuda.candidate={name}")]).unwrap();
            assert_eq!(cuda.candidate(), choice);
        }
        assert!(read(&["cuda.candidate=unknown"]).is_err());
    }
}
