//! What makes a guesser of the experts that a rank's layers will ask for, for the builder's
//! [`guessed_by`](super::ExpertChoices::guessed_by): [`MakeGuesser`], over any store, for any model it reads what it needs of.
//! [`Lookahead`] is the one a builder takes unless told otherwise, and reads the model's [`Routers`]; [`NoGuesses`] makes none.

use std::{collections::BTreeMap, sync::Arc};

use rheon_core::{Backend, ExpertStore, FromFiles, Guesses, Result, TensorSource};
use rheon_layers::moe::{Pick, Score};
use rheon_parallel_expert::Placement;
use rheon_predict::{self as predict, Accuracy, Far, Gate, Order};
use rheon_settings::Sections;

use super::{
    family::ExpertSource,
    sections::{GuessRows, GuessSettings},
};

/// The routers of a model with routed experts, its matrices stored in format `Q`, as a guesser that reads them takes them: those of
/// the layers it may guess, each ranking as the model's route does.
#[diagnostic::on_unimplemented(
    message = "`{Self}` gives a guesser no routers",
    label = "its guesser reads the model's routers",
    note = "`Lookahead` reads the model's routers: a family's model implements `rheon::builder::guesser::Routers`; otherwise choose a guesser that reads none, or `without_guesses()`"
)]
pub trait Routers<Q: FromFiles>: ExpertSource<Q> {
    /// How its routers score.
    type Score: Score;
    /// How they pick.
    type Pick: Pick;

    /// The routers of the layers a guesser may guess, by layer, of the folder as `prepared` read it.
    #[expect(
        clippy::type_complexity,
        reason = "the gates, as the guesser takes them"
    )]
    fn routers<'a, T: TensorSource + 'a>(
        prepared: &Self::Prepared<'a, T>,
    ) -> Result<BTreeMap<u16, Gate<Self::Score, Self::Pick>>>;

    /// The order in which a step runs its layers of experts, by which a guesser counts how far ahead a layer is. By default, by
    /// rising number, each number a place.
    fn order<'a, T: TensorSource + 'a>(prepared: &Self::Prepared<'a, T>) -> Order {
        let _ = prepared;
        Order::numeric()
    }
}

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

/// What makes a guesser over a store `S` on backend `B`, of the experts of model `M` stored in format `Q`, and says of it what a report
/// does. What it reads of the model is its own bound on `M`.
#[diagnostic::on_unimplemented(
    message = "`{Self}` doesn't make a guesser of `{M}` over the store `{S}` on the backend `{B}`",
    label = "chosen with `guessed_by`",
    note = "a guesser's maker implements `rheon::builder::guesser::MakeGuesser`, as `Lookahead` does; `without_guesses()` takes none"
)]
pub trait MakeGuesser<B: Backend, S: ExpertStore<B> + 'static, M: ExpertSource<Q>, Q: FromFiles>:
    Sized
{
    /// What it reads of the settings.
    type Settings: Sections;
    /// The guesser.
    type Guesses: Guesses + 'static;

    /// Makes it for `rank`, of the model's folder as `model` read it; none if there is nothing to guess.
    fn guesser<'a, T: TensorSource + 'a>(
        self,
        rank: &GuessFor<'_, S>,
        model: &M::Prepared<'a, T>,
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

impl<B, S, M, Q> MakeGuesser<B, S, M, Q> for Lookahead
where
    B: Backend,
    S: ExpertStore<B> + 'static,
    M: Routers<Q>,
    Q: FromFiles,
{
    type Settings = GuessSettings;
    type Guesses = predict::Lookahead<B, S>;

    /// None if `guesses.ahead` names no layers, or the rank's experts stay, as splitting would land layers that run from the route on
    /// the device. The routers are read only when it guesses.
    fn guesser<'a, T: TensorSource + 'a>(
        self,
        rank: &GuessFor<'_, S>,
        model: &M::Prepared<'a, T>,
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
        let (store, routers) = (Arc::clone(rank.store), M::routers(model)?);
        predict::Lookahead::in_order(store, routers, far, owns, M::order(model)).map(Some)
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

impl<B, S, M, Q> MakeGuesser<B, S, M, Q> for NoGuesses
where
    B: Backend,
    S: ExpertStore<B> + 'static,
    M: ExpertSource<Q>,
    Q: FromFiles,
{
    type Settings = ();
    type Guesses = ();

    fn guesser<'a, T: TensorSource + 'a>(
        self,
        _: &GuessFor<'_, S>,
        _: &M::Prepared<'a, T>,
        (): &(),
    ) -> Result<Option<()>> {
        Ok(None)
    }
}
