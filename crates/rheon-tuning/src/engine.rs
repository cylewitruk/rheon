//! `[engine]`, which says how an engine runs, whatever its model.

use rheon::builder::{Builder, EngineChoices};
use rheon_settings::Section;
use serde::{Deserialize, Serialize};

/// `[engine]`.
#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(default)]
pub struct Tuning {
    /// Tokens a step of a prompt reads at most.
    pub chunk: usize,
    /// Whether the device picks each row's best token.
    pub picks_on_device: bool,
    /// Whether the device chooses sampled and penalized picks, where it can.
    pub choose_on_device: bool,
}

/// The builder's.
impl Default for Tuning {
    fn default() -> Self {
        let EngineChoices {
            prompt_chunk,
            picks_on_device,
            choices_on_device,
            ..
        } = EngineChoices::default();
        Self {
            chunk: prompt_chunk,
            picks_on_device,
            choose_on_device: choices_on_device,
        }
    }
}

impl Section for Tuning {
    const NAME: &'static str = "engine";
}

impl Tuning {
    /// `builder`, told so, whatever it was told of these before.
    pub fn tune<M, T, V, X, E>(self, builder: Builder<M, T, V, X, E>) -> Builder<M, T, V, X, E> {
        let builder = builder.with_prompt_chunk(self.chunk);
        let builder = if self.picks_on_device {
            builder.with_picks_on_device()
        } else {
            builder.without_picks_on_device()
        };
        if self.choose_on_device {
            builder.with_choices_on_device()
        } else {
            builder.without_choices_on_device()
        }
    }
}
