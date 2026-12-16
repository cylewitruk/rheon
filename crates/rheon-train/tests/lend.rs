//! What a step's backward lends: a key no stage takes, or that one takes and doesn't give back, has no gradient, and is refused.

use std::{assert_matches, collections::BTreeMap};

use rheon_core::{Error, ParamKey, ProductKey, params::Lent as _};
use rheon_train::Folds;

fn key(product: &str) -> ParamKey {
    ParamKey::Term(ProductKey::parse(product).unwrap())
}

#[test]
fn a_key_no_stage_takes_is_refused() {
    let (taken, untaken) = (key("parts.0.gate"), key("parts.0.up"));
    let grads = BTreeMap::from([(taken.clone(), 1), (untaken, 2)]);
    let folds: Folds<i32, ()> = Folds::new(grads);
    let lent = folds.take(&taken).unwrap();
    folds.give(&taken, lent + 1);
    let Err(Error::InvalidConfig(why)) = folds.into_grads() else {
        panic!("a key no stage took was given back as a gradient");
    };
    assert!(why.starts_with("parts.0.up"), "{why}");
}

#[test]
fn keys_every_stage_takes_are_given_back() {
    let only = key("ends.head");
    let folds: Folds<i32, ()> = Folds::new(BTreeMap::from([(only.clone(), 1)]));
    let lent = folds.take(&only).unwrap();
    folds.give(&only, lent + 1);
    assert_matches!(folds.into_grads(), Ok(grads) if grads[&only] == 2);
}

#[test]
fn a_key_lent_and_not_given_back_is_refused() {
    let only = key("ends.head");
    let folds: Folds<i32, ()> = Folds::new(BTreeMap::from([(only.clone(), 1)]));
    folds.take(&only).unwrap();
    let Err(Error::InvalidConfig(why)) = folds.into_grads() else {
        panic!("a key lent and not given back was left out of the gradients");
    };
    assert!(why.contains("not given back"), "{why}");
}

#[test]
fn a_key_lent_again_after_it_is_given_back_goes_on_from_what_was_given() {
    // Two stages of one parameter, one after the other, as two parts that run one declaration are.
    let shared = key("declared.0.keys.queries");
    let folds: Folds<Vec<i32>, ()> = Folds::new(BTreeMap::from([(shared.clone(), Vec::new())]));
    for stage in [2, 1] {
        let mut lent = folds.take(&shared).unwrap();
        lent.push(stage);
        folds.give(&shared, lent);
    }
    assert_matches!(folds.into_grads(), Ok(grads) if grads[&shared] == [2, 1]);
}
