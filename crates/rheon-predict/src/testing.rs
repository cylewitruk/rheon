//! What a guesser must do for any model with routed experts, as tests generic over a [`Subject`]: its routers, a store of its
//! experts with room for as many as asked, and a row of its width. A model's tests declare them with
//! [`guesser_suite!`](crate::guesser_suite).

#![allow(clippy::missing_panics_doc, reason = "a test panics where it fails")]

pub mod guesser;

pub use rheon_testing::tests_on;

use std::{collections::BTreeMap, sync::Arc};

use rheon_core::{Backend, ExpertKey, ExpertStore};
use rheon_layers::moe::{Pick, Score};

use crate::{Far, Gate, Lookahead, Order};

/// A model with routed experts that a guesser guesses for.
pub trait Subject {
    /// The backend its experts are on.
    type Backend: Backend;
    /// A store of its experts.
    type Store: ExpertStore<Self::Backend> + Send + Sync + 'static;
    /// How its routers score their experts.
    type Score: Score;
    /// How they pick them.
    type Pick: Pick;

    /// Each layer's router on the host, ranking as its route does. What each suite needs of them, it says.
    fn gates(&self) -> BTreeMap<u16, Gate<Self::Score, Self::Pick>>;

    /// A store of its experts with room for `slots` of them.
    fn store(&self, slots: u32) -> Self::Store;

    /// A row of its width, as a router sees it.
    fn row(&self) -> Vec<f32>;

    /// How many experts a row picks.
    fn top(&self) -> usize;
}

/// The layers with a router, in order, and how many experts each has.
pub fn layers<S: Subject>(subject: &S) -> Vec<(u16, usize)> {
    (subject.gates().iter())
        .map(|(&layer, gate)| (layer, gate.experts()))
        .collect()
}

/// A store with room for every expert of the subject's layers with a router.
fn every_expert<S: Subject>(subject: &S) -> Arc<S::Store> {
    let all: usize = layers(subject).iter().map(|&(_, experts)| experts).sum();
    Arc::new(subject.store(u32::try_from(all).unwrap()))
}

/// What to guess: `counts` for the next layers, every expert of the next one from `many` rows, measuring rows that pick `measure`.
pub const fn far(counts: Vec<usize>, many: usize, measure: Option<usize>) -> Far {
    Far {
        counts,
        per_row: false,
        every_row: true,
        many,
        keep_late: true,
        measure,
    }
}

/// A guesser for `store` with `gates`, as `far` says, of the experts `owns` names.
pub fn lookahead<B, S, R, P>(
    store: Arc<S>,
    gates: BTreeMap<u16, Gate<R, P>>,
    far: Far,
    owns: impl Fn(ExpertKey) -> bool,
) -> Arc<Lookahead<B, S>>
where
    B: Backend,
    S: ExpertStore<B> + Send + Sync + 'static,
    R: Score,
    P: Pick,
{
    lookahead_in(store, gates, far, owns, Order::numeric())
}

/// The same, layers running in `order`.
pub fn lookahead_in<B, S, R, P>(
    store: Arc<S>,
    gates: BTreeMap<u16, Gate<R, P>>,
    far: Far,
    owns: impl Fn(ExpertKey) -> bool,
    order: Order,
) -> Arc<Lookahead<B, S>>
where
    B: Backend,
    S: ExpertStore<B> + Send + Sync + 'static,
    R: Score,
    P: Pick,
{
    Arc::new(Lookahead::in_order(store, gates, far, owns, order).unwrap())
}

/// The bytes of `rows` of the subject's row, of `f32`.
fn rows<S: Subject>(subject: &S, rows: usize) -> Vec<u8> {
    (subject.row().iter())
        .flat_map(|v| v.to_le_bytes())
        .collect::<Vec<_>>()
        .repeat(rows)
}

/// Declares the tests of [`testing::guesser`](crate::testing::guesser) on the [`Subject`](crate::testing::Subject) an expression
/// gives, each with the attributes after it. Its routers must have four layers numbered one after another.
#[macro_export]
macro_rules! guesser_suite {
    ($subject:expr $(, #[$attr:meta])* $(,)?) => {
        $crate::testing::tests_on! {
            [$(#[$attr])*] $subject, [$crate::testing::guesser]:
            a_layer_that_cant_be_guessed_is_passed_over,
            a_prompt_reads_the_nearest_layer_with_a_router,
            routes_by_token_guess_nothing,
            a_nearer_guess_of_nothing_keeps_what_a_farther_one_holds,
            layers_in_an_order_of_their_own_are_guessed_by_place,
            a_guess_is_held_until_its_own_layer_asks_whatever_the_numbers,
        }
    };
}
