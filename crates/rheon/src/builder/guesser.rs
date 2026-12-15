//! What makes a guesser of the experts that a rank's layers will ask for, for the builder's
//! [`guessed_by`](super::ExpertChoices::guessed_by): [`MakeGuesser`], over any store. [`Lookahead`] is the one a builder takes unless
//! told otherwise, and [`NoGuesses`] makes none.

use std::{collections::BTreeMap, sync::Arc};

use rheon_core::{Backend, ExpertStore, Guesses, Result};
use rheon_layers::moe::{Pick, Score};
use rheon_parallel_expert::Placement;
use rheon_predict::{self as predict, Accuracy, Far, Gate};
use rheon_settings::Sections;

use super::sections::{GuessRows, GuessSettings};

/// What a rank guesses for: its store, and what it runs.
pub struct GuessFor<'a, S> {
    /// Its store.
    pub store: &'a Arc<S>,
    /// Who runs which expert.
    pub placement: &'a Placement,
    /// This rank.
    pub rank: u16,
    /// Whether the experts it runs stay in its store.
    pub stays: bool,
    /// Experts each row picks.
    pub top: usize,
}

/// What makes a guesser over a store `S` on backend `B`, and says of it what a report does.
#[diagnostic::on_unimplemented(
    message = "`{Self}` doesn't make a guesser over the store `{S}` on the backend `{B}`",
    label = "chosen with `guessed_by`",
    note = "a guesser's maker implements `rheon::builder::guesser::MakeGuesser`, as `Lookahead` does; `without_guesses()` takes none"
)]
pub trait MakeGuesser<B: Backend, S: ExpertStore<B> + 'static>: Sized {
    /// What it reads of the settings.
    type Settings: Sections;
    /// The guesser.
    type Guesses: Guesses + 'static;

    /// Makes it for `rank`, with the routers that `routers` reads once they are needed, each layer's; none if there is nothing to
    /// guess.
    fn guesser<R: Score, P: Pick>(
        self,
        rank: &GuessFor<'_, S>,
        routers: impl FnOnce() -> Result<BTreeMap<u16, Gate<R, P>>>,
        settings: &Self::Settings,
    ) -> Result<Option<Self::Guesses>>;

    /// How many experts `guesses` guessed, and how many of them weren't loaded yet. By default none.
    fn counts(guesses: &Self::Guesses) -> [u64; 2] {
        let _ = guesses;
        [0; 2]
    }

    /// What `guesses` measured of its guesses. By default nothing.
    fn accuracy(guesses: &Self::Guesses) -> Accuracy {
        let _ = guesses;
        Accuracy::new()
    }
}

/// Makes the guesser that runs later layers' routers on the rows an earlier layer's saw ([`predict::Lookahead`]).
#[derive(Clone, Copy, Debug, Default)]
pub struct Lookahead;

impl<B: Backend, S: ExpertStore<B> + 'static> MakeGuesser<B, S> for Lookahead {
    type Settings = GuessSettings;
    type Guesses = predict::Lookahead<B, S>;

    /// None if `guesses.ahead` names no layers, or the rank's experts stay, as splitting would land layers that run from the route on
    /// the device.
    fn guesser<R: Score, P: Pick>(
        self,
        rank: &GuessFor<'_, S>,
        routers: impl FnOnce() -> Result<BTreeMap<u16, Gate<R, P>>>,
        settings: &GuessSettings,
    ) -> Result<Option<Self::Guesses>> {
        if rank.stays || settings.ahead.is_empty() {
            return Ok(None);
        }
        let this = rank.rank;
        let far = Far {
            counts: settings.ahead.clone(),
            every_row: settings.rows != GuessRows::First,
            per_row: settings.rows == GuessRows::Each,
            many: settings.many,
            keep_late: settings.keep_late,
            // Measured on the rank that routes, which sees every pick.
            measure: (settings.measure && this == rank.placement.routing()).then_some(rank.top),
        };
        let owns = |key| rank.placement.owner(key) == this;
        predict::Lookahead::new(Arc::clone(rank.store), routers()?, far, owns).map(Some)
    }

    /// Once its thread has taken in what it was told.
    fn counts(guesses: &Self::Guesses) -> [u64; 2] {
        guesses.accuracy();
        guesses.counts()
    }

    fn accuracy(guesses: &Self::Guesses) -> Accuracy {
        guesses.accuracy()
    }
}

/// Makes no guesser.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoGuesses;

impl<B: Backend, S: ExpertStore<B> + 'static> MakeGuesser<B, S> for NoGuesses {
    type Settings = ();
    type Guesses = ();

    fn guesser<R: Score, P: Pick>(
        self,
        _: &GuessFor<'_, S>,
        _: impl FnOnce() -> Result<BTreeMap<u16, Gate<R, P>>>,
        (): &(),
    ) -> Result<Option<()>> {
        Ok(None)
    }
}
