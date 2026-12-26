//! `[model]` of GLM-5.

use rheon_arch_glm5::family::Options;
use rheon_settings::Section;
use serde::{Deserialize, Serialize};

/// `[model]`.
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize)]
#[serde(default)]
pub struct Tuning {
    /// How its arithmetic rounds.
    pub profile: Profile,
    /// Whether its extra layer guesses the token after each step's last.
    pub drafts: bool,
}

/// How a model's arithmetic rounds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Profile {
    /// rheon's own: as seldom as the model's code, or less.
    #[default]
    Native,
    /// As the engine that runs are replayed from.
    Replay,
}

impl Section for Tuning {
    const NAME: &'static str = "model";
}

impl Tuning {
    /// The model's options.
    pub fn options(self) -> Options {
        let mut options = Options::default();
        if self.profile == Profile::Replay {
            options = options.with_replay_rounding();
        }
        if self.drafts {
            options = options.with_drafts();
        }
        options
    }
}

#[cfg(test)]
mod tests {
    use rheon_settings::{Layers, Settings};

    use super::*;
    use crate::{
        presets::GLM5_FLASH,
        settings::{engine, guesses, link, migrate, placement, store, testing::read},
    };

    #[test]
    fn its_options_are_as_its_section_says() {
        let options = |changes: &[&str]| read(changes, Settings::section::<Tuning>).options();
        assert_eq!(options(&[]), Options::default());

        let told = options(&["model.profile=replay", "model.drafts=true"]);
        let wanted = Options::default().with_replay_rounding().with_drafts();
        assert_eq!(told, wanted);
        // A rounding that doesn't exist is refused.
        let wrong = Layers::new().change("model.profile=fast").unwrap();
        assert!(wrong.settings().unwrap().section::<Tuning>().is_err());
    }

    #[test]
    fn its_preset_is_read_whole_with_a_hosts_room() {
        let layers = Layers::new().toml(GLM5_FLASH);
        let layers = layers.change("store.gib=40").unwrap();
        let mut settings = layers.settings().unwrap();

        let model: Tuning = settings.section().unwrap();
        assert_eq!(model.options(), Options::default().with_drafts());
        assert!(
            settings
                .section::<engine::Tuning>()
                .unwrap()
                .picks_on_device
        );
        let guesses: guesses::Tuning = settings.section().unwrap();
        assert_eq!(guesses.ahead, [8, 6, 4, 2]);
        // Copies are paletted unless the source's matrices are kept.
        let migrate: migrate::Tuning = settings.section().unwrap();
        assert_eq!(migrate.encoding.as_deref(), Some("paletted"));
        settings.section::<placement::Tuning>().unwrap();
        store::Tuning::read(&mut settings).unwrap();
        settings.section::<link::Tuning>().unwrap();
        assert_eq!(settings.unread(), [""; 0]);
    }
}
