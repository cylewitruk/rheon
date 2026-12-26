//! What makes a guesser of the experts that a rank's layers will ask for, for the builder's
//! [`guessed_by`](super::ExpertChoices::guessed_by): [`MakeGuesser`], over any store, for any model it reads what it needs of.
//! [`Lookahead`] reads the model's [`Routers`]; [`NoGuesses`], which a builder takes unless told otherwise, makes none.

use std::{collections::BTreeMap, sync::Arc};

use rheon_core::{Backend, ExpertStore, FromFiles, Guesses, Result, TensorSource};
use rheon_layers::moe::{Pick, Score};
use rheon_parallel_expert::Placement;
use rheon_predict::{self as predict, Accuracy, Far, Gate, Order};
use serde::{Deserialize, Serialize};

use super::family::ExpertSource;

/// The routers of a model with routed experts, its matrices stored in format `Q`, as a guesser that reads them takes them: those of
/// the layers it may guess, each ranking as the model's route does.
#[diagnostic::on_unimplemented(
    message = "`{Self}` gives a guesser no routers",
    label = "its guesser reads the model's routers",
    note = "`Lookahead` reads the model's routers: a family's model implements `rheon::builder::guesser::Routers`; otherwise choose a guesser that reads none, or none"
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
    fn routers<T: TensorSource>(
        prepared: &Self::Prepared<T>,
    ) -> Result<BTreeMap<u16, Gate<Self::Score, Self::Pick>>>;

    /// The order in which a step runs its layers of experts, by which a guesser counts how far ahead a layer is. By default, by
    /// rising number, each number a place.
    fn order<T: TensorSource>(prepared: &Self::Prepared<T>) -> Order {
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
    note = "a guesser's maker implements `rheon::builder::guesser::MakeGuesser`, as `Lookahead` does; `NoGuesses` makes none"
)]
pub trait MakeGuesser<B: Backend, S: ExpertStore<B> + 'static, M: ExpertSource<Q>, Q: FromFiles>:
    Sized
{
    /// The guesser.
    type Guesses: Guesses + 'static;

    /// Makes it for `rank`, of the model's folder as `model` read it; none if there is nothing to guess.
    fn guesser<T: TensorSource>(
        self,
        rank: &GuessFor<'_, S>,
        model: &M::Prepared<T>,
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

/// Which rows of a step experts are guessed from, and how many for each.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum GuessRows {
    /// The first, with all of the layers' counts.
    First,
    /// Every row, in turns, sharing the counts.
    Turns,
    /// Every row, in turns, each with the counts.
    Each,
}

/// Makes the guesser that runs later layers' routers on the rows an earlier layer's saw ([`predict::Lookahead`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Lookahead {
    counts: Vec<usize>,
    rows: GuessRows,
    all_from: usize,
    late: bool,
    accuracy: bool,
}

impl Lookahead {
    /// Guesses so many experts of each of the next layers, from each row of a step; of no layer, it guesses nothing. A step of 128 rows
    /// or more asks for all of the next layer's instead.
    pub fn ahead(counts: impl IntoIterator<Item = usize>) -> Self {
        Self {
            counts: counts.into_iter().collect(),
            rows: GuessRows::Each,
            all_from: 128,
            late: true,
            accuracy: false,
        }
    }

    /// Guesses from those rows of a step that `rows` says.
    #[must_use]
    pub const fn with_rows(mut self, rows: GuessRows) -> Self {
        self.rows = rows;
        self
    }

    /// Asks for all of the next layer's experts in a step of `rows` rows or more.
    #[must_use]
    pub const fn with_all_from(mut self, rows: usize) -> Self {
        self.all_from = rows;
        self
    }

    /// Gives up a guess that comes once its layer has asked, rather than hold it until the next layer asks.
    #[must_use]
    pub const fn without_late_guesses(mut self) -> Self {
        self.late = false;
        self
    }

    /// Measures each row's best experts of the next layers against what those layers pick, on the rank that runs the model.
    #[must_use]
    pub const fn with_accuracy(mut self) -> Self {
        self.accuracy = true;
        self
    }

    /// Experts guessed for each of the next layers.
    pub fn counts(&self) -> &[usize] {
        &self.counts
    }

    /// The rows of a step that are guessed from.
    pub const fn rows(&self) -> GuessRows {
        self.rows
    }

    /// Rows from which a step asks for all of the next layer's experts.
    pub const fn all_from(&self) -> usize {
        self.all_from
    }

    /// Whether a guess that comes late is held.
    pub const fn keeps_late_guesses(&self) -> bool {
        self.late
    }

    /// Whether its guesses are measured.
    pub const fn measures_accuracy(&self) -> bool {
        self.accuracy
    }
}

impl<B, S, M, Q> MakeGuesser<B, S, M, Q> for Lookahead
where
    B: Backend,
    S: ExpertStore<B> + 'static,
    M: Routers<Q>,
    Q: FromFiles,
{
    type Guesses = predict::Lookahead<B, S>;

    /// None if it guesses of no layer, or the rank's experts stay, as splitting would land layers that run from the route on
    /// the device. The routers are read only when it guesses.
    fn guesser<T: TensorSource>(
        self,
        rank: &GuessFor<'_, S>,
        model: &M::Prepared<T>,
    ) -> Result<Option<Self::Guesses>> {
        if rank.stays || self.counts.is_empty() {
            return Ok(None);
        }
        let this = rank.rank;
        let far = Far {
            counts: self.counts,
            every_row: self.rows != GuessRows::First,
            per_row: self.rows == GuessRows::Each,
            many: self.all_from,
            keep_late: self.late,
            // Measured on the rank that routes, which sees every pick.
            measure: (self.accuracy && this == rank.placement.routing()).then_some(rank.top),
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
    type Guesses = ();

    fn guesser<T: TensorSource>(
        self,
        _: &GuessFor<'_, S>,
        _: &M::Prepared<T>,
    ) -> Result<Option<()>> {
        Ok(None)
    }
}
