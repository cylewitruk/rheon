//! `[guesses]`, which tunes [`Lookahead`].

use rheon::builder::guesser::{GuessRows, Lookahead};
use rheon_settings::Section;
use serde::{Deserialize, Serialize};

/// `[guesses]`.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(default)]
pub struct Tuning {
    /// Experts guessed for each of the next layers; none guesses nothing.
    pub ahead: Vec<usize>,
    /// Which rows of a step are guessed from.
    pub rows: GuessRows,
    /// Rows from which a step asks for all of the next layer's experts instead.
    pub many: usize,
    /// Whether a guess that comes once its layer has asked is held until the next layer asks.
    pub keep_late: bool,
    /// Whether each row's best experts of the next layers are measured against what those layers pick.
    pub measure: bool,
}

/// The guesser's, of no layer.
impl Default for Tuning {
    fn default() -> Self {
        let lookahead = Lookahead::ahead([]);
        Self {
            ahead: lookahead.counts().to_vec(),
            rows: lookahead.rows(),
            many: lookahead.all_from(),
            keep_late: lookahead.keeps_late_guesses(),
            measure: lookahead.measures_accuracy(),
        }
    }
}

impl Section for Tuning {
    const NAME: &'static str = "guesses";
}

impl Tuning {
    /// What makes the guesser, tuned so.
    pub fn guesser(self) -> Lookahead {
        let mut lookahead = Lookahead::ahead(self.ahead)
            .with_rows(self.rows)
            .with_all_from(self.many);
        if !self.keep_late {
            lookahead = lookahead.without_late_guesses();
        }
        if self.measure {
            lookahead = lookahead.with_accuracy();
        }
        lookahead
    }
}

#[cfg(test)]
mod tests {
    use rheon_settings::Settings;

    use super::*;
    use crate::settings::testing::read;

    #[test]
    fn the_guesser_is_tuned_as_its_section_says() {
        let told = |changes: &[&str]| read(changes, Settings::section::<Tuning>);
        assert_eq!(told(&[]).guesser(), Lookahead::ahead([]));

        let tuned = told(&[
            "guesses.ahead=[3,1]",
            "guesses.rows=first",
            "guesses.many=9",
            "guesses.keep_late=false",
            "guesses.measure=true",
        ]);
        let wanted = Lookahead::ahead([3, 1])
            .with_rows(GuessRows::First)
            .with_all_from(9)
            .without_late_guesses()
            .with_accuracy();
        assert_eq!(tuned.guesser(), wanted);
    }
}
