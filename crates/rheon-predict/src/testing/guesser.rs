//! A guesser passes over a layer it can't guess, reads a prompt's rows at the nearest layer with a router, guesses nothing of
//! routes by token, and keeps what a farther guess holds when a nearer one guesses nothing of it; layers run in an order of their own
//! are guessed by their places in it, and their guesses held until they ask. Each test needs four layers with a router numbered one
//! after another; a guesser counts its distances by layer number unless it is given an order.

use std::{collections::BTreeMap, sync::Arc};

use rheon_core::{DType, ExpertKey, Guesses as _};
use rheon_layers::moe::{Raw, Table};

use super::{Subject, every_expert, far, layers, lookahead, lookahead_in, rows};
use crate::{Gate, Order};

/// The subject's first four layers with a router numbered one after another, and the most experts one of them has: what a guess of
/// any of them may take, as each takes at most its own.
fn four<S: Subject>(subject: &S) -> ([u16; 4], usize) {
    let layers = layers(subject);
    let run = (layers.windows(4))
        .find(|run| run[3].0.checked_sub(run[0].0) == Some(3))
        .expect("four layers with a router numbered one after another");
    let most = run.iter().map(|&(_, experts)| experts).max().unwrap();
    ([0, 1, 2, 3].map(|at| run[at].0), most)
}

/// A layer that can't be guessed, its router taken out, is passed over: the one after is still guessed.
pub fn a_layer_that_cant_be_guessed_is_passed_over<S: Subject>(subject: &S) {
    let ([first, second, third, fourth], experts) = four(subject);
    let mut gates = subject.gates();
    gates.remove(&third);
    let far = far(vec![experts; 3], 4, Some(subject.top()));
    let guesses = lookahead(every_expert(subject), gates, far, |_| true);
    guesses.saw(first, &rows(subject, 1), DType::F32, 1);
    // Once the guesser has dealt with everything before.
    guesses.accuracy();
    let held = |layer| guesses.holds(ExpertKey { layer, expert: 0 });
    assert_eq!(
        [held(second), held(third), held(fourth)],
        [true, false, true]
    );
}

/// A prompt's rows guess every expert of the nearest layer with a router.
pub fn a_prompt_reads_the_nearest_layer_with_a_router<S: Subject>(subject: &S) {
    let ([first, second, third, _], _) = four(subject);
    let mut gates = subject.gates();
    gates.remove(&second);
    let experts = gates[&third].experts();
    let guesses = lookahead(
        every_expert(subject),
        gates,
        far(vec![1; 3], 4, None),
        |_| true,
    );
    guesses.saw(first, &rows(subject, 4), DType::F32, 4);
    let held = |expert| {
        guesses.holds(ExpertKey {
            layer: third,
            expert,
        })
    };
    assert!((0..u16::try_from(experts).unwrap()).all(held));
}

/// Routes by token guess nothing, of a prompt or of a decoded row: a guesser knows no token.
pub fn routes_by_token_guess_nothing<S: Subject>(subject: &S) {
    let width = subject.row().len();
    let gates: BTreeMap<u16, Gate<Raw, Table>> = (layers(subject).into_iter())
        .map(|(layer, experts)| {
            let table: Arc<[u16]> = (0..u16::try_from(experts).unwrap()).collect();
            let weight = vec![0.5; experts * width];
            (
                layer,
                Gate::new(weight, experts, DType::F32, table).unwrap(),
            )
        })
        .collect();
    let ([first, ..], experts) = four(subject);
    let far = far(vec![experts; 2], 4, Some(subject.top()));
    let guesses = lookahead(every_expert(subject), gates, far, |_| true);
    guesses.saw(first, &rows(subject, 4), DType::F32, 4);
    guesses.saw(first, &rows(subject, 1), DType::F32, 1);
    guesses.accuracy();
    assert_eq!(guesses.counts(), [0, 0]);
}

/// A nearer guess of nothing, or only of an expert another rank runs, keeps what a farther guess holds.
pub fn a_nearer_guess_of_nothing_keeps_what_a_farther_one_holds<S: Subject>(subject: &S) {
    let ([first, second, third, fourth], experts) = four(subject);
    // The second layer's row ranks this expert of the third best; another rank runs it.
    let theirs = subject.gates()[&third].best(&subject.row(), 1)[0];
    let owns = move |key: ExpertKey| key.layer != third || key.expert != theirs;
    for counts in [vec![0, experts], vec![1, experts]] {
        let far = far(counts.clone(), 4, Some(subject.top()));
        let guesses = lookahead(every_expert(subject), subject.gates(), far, owns);
        // The third layer's experts, guessed from the first; then, from the second, none of it, or only one this rank doesn't run.
        guesses.saw(first, &rows(subject, 1), DType::F32, 1);
        guesses.accuracy();
        guesses.asked(second);
        guesses.saw(second, &rows(subject, 1), DType::F32, 1);
        guesses.accuracy();
        let mine = u16::from(theirs == 0);
        let held = |layer, expert| guesses.holds(ExpertKey { layer, expert });
        assert!(held(third, mine), "{counts:?}");
        assert!(held(fourth, 0), "{counts:?}");
    }
}

/// Layers of experts every other number, as a model with experts in some layers has them, are guessed a place ahead in their order,
/// where by number the next has none.
pub fn layers_in_an_order_of_their_own_are_guessed_by_place<S: Subject>(subject: &S) {
    let ([first, second, third, _], experts) = four(subject);
    let held = |order: Order| {
        let mut gates = subject.gates();
        gates.retain(|&layer, _| layer == first || layer == third);
        let far = far(vec![experts], 4, None);
        let guesses = lookahead_in(every_expert(subject), gates, far, |_| true, order);
        guesses.saw(first, &rows(subject, 1), DType::F32, 1);
        guesses.accuracy();
        guesses.holds(ExpertKey {
            layer: third,
            expert: 0,
        })
    };
    assert!(!held(Order::numeric()), "layer {second} has no experts");
    assert!(held(Order::listed(vec![first, third])));
}

/// In an order of falling numbers, a guess of the last layer made at the first is held while the one between asks, and let go once its
/// own layer asks.
pub fn a_guess_is_held_until_its_own_layer_asks_whatever_the_numbers<S: Subject>(subject: &S) {
    let ([first, second, _, fourth], experts) = four(subject);
    let order = Order::listed(vec![fourth, second, first]);
    let far = far(vec![experts; 2], 4, None);
    let guesses = lookahead_in(every_expert(subject), subject.gates(), far, |_| true, order);
    let held = |layer| guesses.holds(ExpertKey { layer, expert: 0 });

    // From the first to run, the two after it.
    guesses.saw(fourth, &rows(subject, 1), DType::F32, 1);
    guesses.accuracy();
    assert_eq!([held(second), held(first)], [true, true]);

    // The one between asks: its own are let go, the last's held, though its number is lower.
    guesses.asked(second);
    assert_eq!([held(second), held(first)], [false, true]);

    // The last asks.
    guesses.asked(first);
    assert!(!held(first));
}
