//! What a request needs of a store gets its room before what a guesser asked for. It needs two layers with a router.

use std::sync::Arc;

use rheon_core::{DType, Guesses as _, PickId, Picks};
use rheon_predict::testing::{Subject, far, layers, lookahead};

/// Guesses give way to what is needed: with room for one expert, which a guess of a prompt took, each of the next layer's experts,
/// needed in turn, waits behind no guess.
pub fn guesses_give_way_to_what_is_needed<S: Subject>(subject: &S) {
    let layers = layers(subject);
    let [(first, _), (next, experts), ..] = layers[..] else {
        panic!("two layers with a router")
    };
    let store = Arc::new(subject.store(1));
    // As far as the next layer with a router, by number.
    let far = far(vec![experts; usize::from(next - first)], 128, None);
    let guesses = lookahead(Arc::clone(&store), subject.gates(), far, |_| true);
    // A prompt's rows at the first layer: the next one's experts are guessed, as many as fit.
    guesses.saw(first, &[], DType::F32, 128);
    // Once the guesser has dealt with it.
    guesses.accuracy();
    assert!(guesses.counts()[0] > 0);
    for expert in 0..u16::try_from(experts).unwrap() {
        let picks = Picks {
            rows: 1,
            picks: vec![(
                PickId {
                    row: 0,
                    position: 0,
                },
                expert,
            )],
            weights: Vec::new(),
        };
        let needed = crate::needed(&*store, &guesses, next, &picks);
        assert_eq!(needed.unwrap().len(), 1, "expert {expert}");
    }
}
