//! `[metal]`, which tunes [`Metal`].

use std::{path::PathBuf, time::Duration};

use rheon::metal::Metal;
use rheon_settings::Section;
use serde::{Deserialize, Serialize};

use crate::Mib;

/// `[metal]`.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(default)]
pub struct Tuning {
    /// Microseconds each launch that keeps the GPU awake is meant to take; 0 lets it sleep.
    pub keepalive_us: u64,
    /// A file to write every command buffer's times to, for diagnostics.
    pub gpu_times: Option<PathBuf>,
    /// Rows an expert from which escaped weights are decoded first.
    pub escaped_decoded_from: Option<usize>,
    /// MiB of freed memory kept for reuse; none for as much as the driver keeps.
    pub freed_kept_mib: Option<Mib>,
}

/// The driver's.
impl Default for Tuning {
    fn default() -> Self {
        let metal = Metal::new();
        let keepalive = metal.keepalive().unwrap_or_default();
        Self {
            keepalive_us: u64::try_from(keepalive.as_micros()).unwrap_or(u64::MAX),
            gpu_times: metal.gpu_times().map(Into::into),
            escaped_decoded_from: metal.escaped_decoded_from(),
            freed_kept_mib: None,
        }
    }
}

impl Section for Tuning {
    const NAME: &'static str = "metal";
}

impl Tuning {
    /// The driver, tuned so.
    pub fn driver(self) -> Metal {
        let mut metal = Metal::new();
        if self.keepalive_us > 0 {
            metal = metal.with_keepalive(Duration::from_micros(self.keepalive_us));
        }
        if let Some(path) = self.gpu_times {
            metal = metal.with_gpu_times(path);
        }
        if let Some(rows) = self.escaped_decoded_from {
            metal = metal.with_escaped_decoded_from(rows);
        }
        if let Some(kept) = self.freed_kept_mib {
            metal = metal.with_freed_kept(kept.bytes());
        }
        metal
    }
}

#[cfg(test)]
mod tests {
    use rheon_settings::{Layers, Result};

    use super::*;
    use crate::presets;

    /// What `changes` over `preset` come to, and what of them nobody reads.
    fn read(preset: &'static str, changes: &[&str]) -> Result<(Metal, Vec<String>)> {
        let layers = Layers::new().toml(preset);
        let layers = (changes.iter()).try_fold(layers, |layers, change| layers.change(change))?;
        let mut settings = layers.settings()?;
        let metal = settings.section::<Tuning>()?.driver();
        Ok((metal, settings.unread()))
    }

    #[test]
    fn the_driver_is_tuned_as_its_section_says() {
        assert_eq!(read("", &[]).unwrap(), (Metal::new(), vec![]));

        let changes = [
            "metal.keepalive_us=7",
            "metal.gpu_times=/a/file",
            "metal.escaped_decoded_from=32",
            "metal.freed_kept_mib=0",
            "metal.typo=1",
        ];
        let (metal, unread) = read("", &changes).unwrap();
        let wanted = Metal::new()
            .with_keepalive(Duration::from_micros(7))
            .with_gpu_times("/a/file")
            .with_escaped_decoded_from(32)
            .with_freed_kept(0);
        assert_eq!(metal, wanted);
        assert_eq!(unread, ["metal.typo"]);
    }

    /// Also one of more memory than there can be, which names the setting.
    #[test]
    fn a_wrong_value_is_refused_by_name() {
        for wrong in [
            "metal.keepalive_us=long".to_owned(),
            format!("metal.freed_kept_mib={}", 1_u64 << 44),
        ] {
            let name = wrong.split('=').next().unwrap();
            let refused = read("", &[&wrong]).unwrap_err().to_string();
            assert!(refused.contains(name), "{refused}");
        }
    }

    #[test]
    fn presets_keep_the_gpu_awake_unless_told_otherwise() {
        let awake = Metal::new().with_keepalive(Duration::from_micros(50));
        for (preset, wanted) in [
            (presets::GLM5_FLASH_ON_METAL, awake.clone()),
            (presets::QWEN4_DENSE_ON_METAL, awake.clone()),
            (presets::DEEPSEEK4_ON_METAL, awake.clone()),
            (presets::QWEN4_ON_METAL, awake.with_escaped_decoded_from(32)),
        ] {
            assert_eq!(read(preset, &[]).unwrap(), (wanted, vec![]));
            let (asleep, _) = read(preset, &["metal.keepalive_us=0"]).unwrap();
            assert_eq!(asleep.keepalive(), None);
        }
    }
}
