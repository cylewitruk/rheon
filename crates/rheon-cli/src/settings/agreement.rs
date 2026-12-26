//! `[build]`, which says how ranks are held to each other before they run together.

use rheon::builder::{Builder, HasExperts, Kinded, ServedExperts, Validation};
use rheon_settings::Section;
use serde::{Deserialize, Serialize};

/// `[build]`.
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize)]
#[serde(default)]
pub struct Tuning {
    /// How ranks are held to each other; every rank's must be the same.
    pub validation: Validation,
}

impl Section for Tuning {
    const NAME: &'static str = "build";
}

impl Tuning {
    /// `builder`, of a rank that runs the model, told so, whatever it was told before.
    pub fn tune<M, T, V, X, E>(self, builder: Builder<M, T, V, X, E>) -> Builder<M, T, V, X, E>
    where
        M: Kinded<Kind: HasExperts>,
    {
        match self.validation {
            Validation::Strict => builder.with_model_agreement(),
            Validation::Trust => builder.without_model_agreement(),
        }
    }

    /// `experts`, served to a rank that runs the model, told so, whatever it was told before.
    pub fn tune_served<O, S, G>(self, experts: ServedExperts<O, S, G>) -> ServedExperts<O, S, G> {
        match self.validation {
            Validation::Strict => experts.with_model_agreement(),
            Validation::Trust => experts.without_model_agreement(),
        }
    }
}
