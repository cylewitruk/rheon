//! `[model]` of Qwen4, with experts and without.

use rheon_arch_qwen4::family::Options;
use rheon_settings::Section;
use serde::{Deserialize, Serialize};

/// `[model]`.
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize)]
#[serde(default)]
pub struct Tuning {
    /// Whether the layer that guesses the token after each step's last runs.
    pub guessing: Guessing,
}

/// Whether the layer that guesses runs.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(untagged)]
pub enum Guessing {
    /// Always (`true`), refused where the checkpoint has no layer that guesses that rheon runs; or never (`false`).
    Set(bool),
    /// Where the checkpoint has a layer that guesses that rheon runs (`"auto"`).
    Auto(Auto),
}

impl Default for Guessing {
    /// Never.
    fn default() -> Self {
        Self::Set(false)
    }
}

/// The word `"auto"`.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Auto {
    /// `"auto"`.
    Auto,
}

impl Section for Tuning {
    const NAME: &'static str = "model";
}

impl Tuning {
    /// The model's options.
    pub fn options(self) -> Options {
        let options = Options::default();
        match self.guessing {
            Guessing::Set(false) => options,
            Guessing::Set(true) => options.with_guessing(),
            Guessing::Auto(Auto::Auto) => options.with_guessing_if_present(),
        }
    }
}

#[cfg(test)]
mod tests {
    use rheon_settings::{Layers, Settings};

    use super::*;
    use crate::{
        presets::{QWEN4, QWEN4_DENSE},
        settings::{engine, guesses, link, migrate, placement, store, tables, testing::read},
    };

    #[test]
    fn its_options_are_as_its_section_says() {
        let options = |changes: &[&str]| read(changes, Settings::section::<Tuning>).options();
        let none = Options::default();
        for (changes, wanted) in [
            (&[][..], none),
            (&["model.guessing=false"], none),
            (&["model.guessing=true"], none.with_guessing()),
            (&["model.guessing=auto"], none.with_guessing_if_present()),
        ] {
            assert_eq!(options(changes), wanted, "{changes:?}");
        }
    }

    #[test]
    fn its_presets_are_read_whole_with_a_hosts_room() {
        let guessing = Options::default().with_guessing_if_present();
        let layers = Layers::new().toml(QWEN4);
        let layers = layers.change("store.gib=24").unwrap();
        let mut settings = layers.settings().unwrap();

        let model: Tuning = settings.section().unwrap();
        assert_eq!(model.options(), guessing);
        assert!(
            settings
                .section::<engine::Tuning>()
                .unwrap()
                .choose_on_device
        );
        let tables: tables::Tuning = settings.section().unwrap();
        assert_eq!(tables.tables(), tables::Tuning::default().tables());
        let store = store::Tuning::read(&mut settings).unwrap();
        assert!(store.load.preload && store.load.stay);
        settings.section::<guesses::Tuning>().unwrap();
        settings.section::<placement::Tuning>().unwrap();
        settings.section::<migrate::Tuning>().unwrap();
        settings.section::<link::Tuning>().unwrap();
        assert_eq!(settings.unread(), [""; 0]);

        let mut dense = Layers::new().toml(QWEN4_DENSE).settings().unwrap();
        assert_eq!(dense.section::<Tuning>().unwrap().options(), guessing);
        dense.section::<engine::Tuning>().unwrap();
        assert_eq!(dense.unread(), [""; 0]);
    }
}
