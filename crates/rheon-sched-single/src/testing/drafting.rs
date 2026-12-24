//! What the plain engine does over a model that guesses the token after each of its picks: it gives the tokens of the same model
//! without guessing, whatever it chooses with and wherever, and goes back to the points its rounds pair.

use std::assert_matches;

use rheon_core::{
    Drive as _, Error, Sequence, best_token,
    ir::{Scored, StepShape},
};
use rheon_layers::base::Outcome;
use rheon_sample::{Chooser, Limit, Mode, Penalties, Sampling, TokenEngine};
use rheon_testing::steps;

use super::{
    Drafting, Gives, Loaded, On, choose_reply, chunked, engine_of, new_engine, penalized_sampler,
    prompt, sampler, settings,
};
use crate::{Held, Read};

/// An engine of the model that guesses.
fn drafting<S: Drafting>(subject: &S) -> On<S> {
    engine_of::<S, _>(subject.drafting(), settings(), ())
}

/// The same, reading prompts in chunks of `chunk`.
fn drafting_in<S: Drafting>(subject: &S, chunk: usize) -> On<S> {
    engine_of::<S, _>(subject.drafting(), chunked(chunk), ())
}

/// The same model's, without guessing.
fn plain<S: Drafting>(subject: &S) -> On<S> {
    new_engine(subject, settings())
}

/// The same, reading prompts in chunks of `chunk`.
fn plain_in<S: Drafting>(subject: &S, chunk: usize) -> On<S> {
    new_engine(subject, chunked(chunk))
}

/// The picks of a conversation, and how many of the model's own guesses were checked and how many were right.
fn guessed_conversation<S: Drafting>(subject: &S, engine: &mut On<S>) -> (Vec<u32>, [usize; 2]) {
    let tokens = prompt(subject);
    let mut counts = [0, 0];
    let mut decode = |engine: &mut On<S>| {
        let guess = engine.guess();
        let pick = engine.decode().unwrap();
        counts[0] += usize::from(guess.is_some());
        counts[1] += usize::from(guess.is_some() && guess == Some(pick));
        pick
    };
    engine.read(&tokens).unwrap();
    let mut picks: Vec<u32> = (0..6).map(|_| decode(engine)).collect();
    let follow = [&tokens[..], &picks, &[7 % subject.vocab(), 2]].concat();
    engine.read(&follow).unwrap();
    picks.extend((0..6).map(|_| decode(engine)));
    (picks, counts)
}

/// An engine whose model guesses gives the tokens of one that doesn't, and checks its guesses.
pub fn an_engine_whose_model_guesses_gives_the_tokens_of_one_that_doesnt<S: Drafting>(subject: &S) {
    let (want, none) = guessed_conversation(subject, &mut plain(subject));
    assert_eq!(none, [0, 0]);
    let (got, [checked, right]) = guessed_conversation(subject, &mut drafting(subject));
    assert_eq!(got, want);
    assert!(checked > 0, "no guess was checked");
    assert!(right <= checked);
}

/// A model that guesses samples as one that doesn't: no guess is checked.
pub fn a_model_that_guesses_samples_as_one_that_doesnt<S: Drafting>(subject: &S) {
    let tokens = prompt(subject);
    assert_eq!(
        choose_reply(&mut drafting(subject), &tokens, &sampler(3), 6).1,
        choose_reply(&mut plain(subject), &tokens, &sampler(3), 6).1
    );
}

/// A request at a point after an accepted guess, whose state pairs the pick after it, is chosen as a fresh engine's.
pub fn a_request_at_an_accepted_guess_is_chosen_as_fresh<S: Drafting>(subject: &S) {
    let prompt = &prompt(subject)[..5];
    let mut plain = plain(subject);
    plain.read(prompt).unwrap();
    let [first, second] = [(); 2].map(|()| plain.decode().unwrap());
    let mut engine = drafting(subject);
    engine.read(prompt).unwrap();
    engine.decode().unwrap();
    // A right draft: the state pairs the pick after it.
    engine.check(&[second]).unwrap();
    let boundary = [prompt, &[first, second]].concat();
    let chooser = Chooser {
        reply_from: 5,
        ..sampler(9)
    };
    let picks = choose_reply(&mut engine, &boundary, &chooser, 3).1;
    assert_eq!(
        picks,
        choose_reply(&mut drafting(subject), &boundary, &chooser, 3).1
    );
}

/// Choices on the device, in a model whose rounds decide in the step, are read at the landing: the host's, once for each pick;
/// after a prompt in chunks of 4, and in chunks whose last has two rows.
pub fn choices_on_the_device_in_a_model_that_guesses_are_the_host_s<S: Drafting>(subject: &S) {
    let tokens = prompt(subject);
    let top = Chooser {
        mode: Mode::Sampled(Sampling {
            temperature: 0.8,
            top_k: Some(8),
            top_p: 0.9,
            min_p: 0.0,
            seed: 5,
        }),
        reply_from: tokens.len(),
        ..Chooser::greedy()
    };
    let top_penalized = Chooser {
        penalties: Penalties {
            presence: 0.5,
            frequency: 0.5,
        },
        ..top.clone()
    };
    for chooser in [penalized_sampler(3), top, top_penalized] {
        for chunk in [4, tokens.len() - 2] {
            let what = format!("{chooser:?}, chunk {chunk}");
            let want = choose_reply(&mut plain_in(subject, chunk), &tokens, &chooser, 8).1;
            let host = choose_reply(&mut drafting_in(subject, chunk), &tokens, &chooser, 8).1;
            assert_eq!(host, want, "{what}, on the host");
            let on = Gives::default();
            let mut device = drafting_in(subject, chunk).choosing(on.clone());
            let got = choose_reply(&mut device, &tokens, &chooser, 8).1;
            assert_eq!(got, want, "{what}");
            assert!(on.chose() > 0, "{what}");
            assert_eq!(device.device_choices(), [8, 0], "{what}");
        }
    }
}

/// A row that the device leaves to the host at the landing of a round that decides in the step is chosen there.
pub fn a_row_the_device_leaves_to_the_host_at_a_landing_is_chosen_there<S: Drafting>(subject: &S) {
    let tokens = prompt(subject);
    let mut guessing = drafting(subject).choosing(Gives::outcome(Outcome::OnHost));
    assert_eq!(
        choose_reply(&mut guessing, &tokens, &sampler(3), 6).1,
        choose_reply(&mut plain(subject), &tokens, &sampler(3), 6).1
    );
}

/// What the device's choice gives at a landing that decides in the step is checked, before what follows is bound.
pub fn what_the_device_s_choice_gives_at_a_landing_is_checked<S: Drafting>(subject: &S) {
    let tokens = prompt(subject);
    let past = subject.vocab();
    for outcome in [
        Outcome::NotNumbers,
        Outcome::NothingLeft,
        Outcome::Pick(past),
    ] {
        let mut guessing = drafting(subject).choosing(Gives::outcome(outcome));
        let greedy = Chooser::greedy();
        TokenEngine::read(&mut guessing, &tokens, &greedy, &Limit::None).unwrap();
        TokenEngine::decode(&mut guessing, &greedy, &Limit::None).unwrap();
        assert_matches!(
            TokenEngine::decode(&mut guessing, &sampler(1), &Limit::None),
            Err(Error::Contract(_)),
            "{outcome:?}"
        );
    }
}

/// A point whose state pairs the last token read with its pick goes on only with that pick; another is read from the point
/// before, as a fresh read.
pub fn a_point_whose_state_pairs_its_pick_goes_on_only_with_that_pick<S: Drafting>(subject: &S) {
    let prompt = &prompt(subject)[..5];
    // The model's picks after the prompt, from one that doesn't guess.
    let mut plain = plain(subject);
    plain.read(prompt).unwrap();
    let [first, second] = [(); 2].map(|()| plain.decode().unwrap());
    let mut engine = drafting(subject);
    engine.read(prompt).unwrap();
    assert_eq!(engine.decode().unwrap(), first);
    // A right draft: the round decides in the step, and pairs the pick after it in the model's state.
    let kept = engine.check(&[second]).unwrap();
    assert_eq!(kept[0], second);
    let after = *kept.last().unwrap();
    // Another token in place of that pick: read again from the prompt's point, whose last row waits; then the same as a fresh read,
    // picks and guesses alike.
    let other = (after + 1) % subject.vocab();
    let changed = [prompt, &[first, second, other]].concat();
    let want = Read {
        reused: 5,
        read: 3,
        again: 0,
        stopped: false,
    };
    assert_eq!(engine.read(&changed).unwrap(), want);
    let mut fresh = drafting(subject);
    fresh.read(&changed).unwrap();
    for _ in 0..4 {
        assert_eq!(engine.guess(), fresh.guess());
        assert_eq!(engine.decode().unwrap(), fresh.decode().unwrap());
    }
}

/// A pick dropped after a right guess reads again only that round: the round's start is gone on from, not the prompt's.
pub fn a_dropped_pick_after_a_right_guess_reads_again_only_that_round<S: Drafting>(subject: &S) {
    let tokens = prompt(subject);
    let mut engine = drafting(subject);
    engine.read(&tokens).unwrap();
    // Until a round's guess is right: its second pick is held, and paired in the model's state.
    let mut said = vec![engine.decode().unwrap()];
    while !matches!(engine.held(), Held::Ready(_)) {
        said.push(engine.decode().unwrap());
        assert!(said.len() < 40, "no guess was right");
    }
    let Held::Ready(held) = engine.held() else {
        unreachable!()
    };
    // The caller stops before that pick, and goes on with another token.
    let other = (held + 1) % subject.vocab();
    let changed = [&tokens[..], &said, &[other]].concat();
    let read = engine.read(&changed).unwrap();
    assert_eq!(read.read, 3, "{read:?}");
    let mut fresh = drafting(subject);
    fresh.read(&changed).unwrap();
    for _ in 0..4 {
        assert_eq!(engine.decode().unwrap(), fresh.decode().unwrap());
    }
}

/// The model's guess after each of `tokens` but the last, decoded one by one by steps by hand, each read after its step as the
/// tokens have it.
fn guesses_by_hand<S: Drafting>(subject: &S, tokens: &[u32]) -> Vec<u32> {
    let Loaded {
        backend,
        model,
        config,
        state,
    } = subject.drafting();
    let (_, vocab) = model.scores();
    let mut sequence = Sequence::new(state);
    (tokens.windows(2))
        .map(|pair| {
            let next = Some(pair[1]);
            let scores = steps::step(
                &*backend,
                (&model, &config),
                &mut sequence,
                &pair[..1],
                next,
            );
            assert_eq!(
                scores.len(),
                2 * vocab,
                "the trunk's scores, then the guess's"
            );
            best_token(scores[vocab..].iter().copied())
        })
        .collect()
}

/// The engine guesses through a prompt's chunks, and after a check that a wrong guess cut short, as the model does decoding by
/// hand; it gives the tokens of the model without guessing; and the host lands more of its steps.
pub fn the_engine_guesses_through_chunks_and_a_wrong_guess_as_by_hand<S: Drafting>(subject: &S) {
    let tokens = prompt(subject);
    let vocab = subject.vocab();
    let (mut plain, mut guessing) = (plain(subject), drafting(subject));
    // The host decides what a step of the model that guesses keeps.
    for shape in [
        StepShape::Decode { sequences: 1 },
        StepShape::Verify { draft: 1 },
    ] {
        let landings = |engine: &On<S>| engine.landings(shape, Scored::Every).unwrap();
        assert!(
            landings(&guessing) > landings(&plain),
            "{shape:?}: {} {}",
            landings(&guessing),
            landings(&plain)
        );
    }
    plain.read(&tokens).unwrap();
    guessing.read(&tokens).unwrap();
    // Each round's guess, after the tokens read before it.
    let mut rounds = Vec::new();
    let (mut wrong, mut rejected) = (false, 0);
    while guessing.tokens().len() < tokens.len() + 10 {
        match guessing.guess() {
            // Every other guess given wrong, so that a check keeps one row.
            Some(guess) if wrong => {
                let before = guessing.tokens().len();
                guessing.check(&[(guess + 1) % vocab]).unwrap();
                // Unless the wrong guess is what the model picks after all, the check keeps its held row alone.
                rejected += usize::from(guessing.tokens().len() == before + 1);
            }
            _ => {
                guessing.decode().unwrap();
            }
        }
        wrong = !wrong;
        if let Some(guess) = guessing.guess() {
            rounds.push((guessing.tokens().len(), guess));
        }
    }
    assert!(rejected > 0);
    let read = guessing.tokens().to_vec();
    while plain.tokens().len() < read.len() {
        plain.decode().unwrap();
    }
    assert_eq!(&plain.tokens()[..read.len()], &read[..]);
    // As the model guesses decoding the same tokens one by one: after `at` tokens read and the one held, the guess of pair `at - 1`.
    let held = guessing.held().token().unwrap();
    let guesses = guesses_by_hand(subject, &[&read[..], &[held]].concat());
    assert_ne!(rounds, []);
    for (at, guess) in rounds {
        assert_eq!(guess, guesses[at - 1], "{at}");
    }
}
