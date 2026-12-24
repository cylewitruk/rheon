//! What the plain engine does over any model: reading, decoding and checking as steps by hand do; choosing with a request's
//! settings, on the host or the device; saved points, marks, stopped reads, follow-ups, ends and resets.

use std::{
    assert_matches,
    error::Error as _,
    sync::{Arc, atomic::Ordering},
};

use rheon_core::{
    Backend as _, Batch as _, Completion, Drive as _, EngineApi, Error, Signal, Step,
};
use rheon_layers::base::Outcome;
use rheon_sample::{Chooser, Limit, Mode, Penalties, Reading, Sampling, TokenEngine};

use super::{
    Gives, Loaded, On, Subject, by_hand, choose_reply, choosing_engine, chunked, fresh_read,
    fresh_reply, new_engine, penalized_sampler, prompt, sampler, settings, stopped_read,
    stopping_engine, tokens_of,
};
use crate::{Engine, Held, PointError, Read, Settings, SettingsError, StepError, published};

/// Greedy, penalized, from the reply after a prompt of 6.
fn penalized() -> Chooser {
    Chooser {
        penalties: Penalties {
            presence: 2.0,
            frequency: 0.5,
        },
        reply_from: 6,
        ..Chooser::greedy()
    }
}

/// An engine decodes as steps by hand do, whether it picks on the device or the host.
pub fn an_engine_decodes_as_steps_by_hand_do<S: Subject>(subject: &S) {
    let prompt = &prompt(subject)[..6];
    let want = by_hand(subject, prompt, 3);
    for picks_on_device in [true, false] {
        let mut engine = new_engine(
            subject,
            Settings {
                picks_on_device,
                ..settings()
            },
        );
        assert_eq!(engine.read(prompt).unwrap(), fresh_read(6));
        let got: Vec<u32> = (0..4).map(|_| engine.decode().unwrap()).collect();
        assert_eq!(got, want, "{picks_on_device}");
        assert_eq!(engine.tokens(), [prompt, &want[..3]].concat());
        assert_eq!(engine.held(), Held::Returned(want[3]));
    }
}

/// Greedy through the chooser interface picks as the engine's own greedy reads do.
pub fn greedy_through_the_chooser_interface_picks_as_before<S: Subject>(subject: &S) {
    let prompt = &prompt(subject)[..6];
    let want = by_hand(subject, prompt, 3);
    for picks_on_device in [true, false] {
        let mut engine = new_engine(
            subject,
            Settings {
                picks_on_device,
                ..settings()
            },
        );
        let (read, picks) = choose_reply(&mut engine, prompt, &Chooser::greedy(), 4);
        assert_eq!(read, fresh_read(6));
        assert_eq!(tokens_of(&picks), want, "{picks_on_device}");
    }
}

/// Sampled picks follow the seed, not how the prompt was cut or resumed.
pub fn sampled_picks_follow_the_seed_not_how_the_prompt_was_cut_or_resumed<S: Subject>(
    subject: &S,
) {
    let prompt = &prompt(subject)[..6];
    let greedy = by_hand(subject, prompt, 5);
    let (seed, want) = (0..64)
        .map(|seed| (seed, fresh_reply(subject, prompt, &sampler(seed), 6)))
        .find(|(_, reply)| tokens_of(reply) != greedy)
        .expect("a seed whose sample parts from greedy");
    for chunk in [1, 2, 5, 9] {
        let mut engine = new_engine(subject, chunked(chunk));
        let (_, picks) = choose_reply(&mut engine, prompt, &sampler(seed), 6);
        assert_eq!(picks, want, "chunk {chunk}");
    }
    // Resumed: the reply so far read with the prompt, its later tokens drawn at the same positions.
    let mut engine = new_engine(subject, settings());
    let first = choose_reply(&mut engine, prompt, &sampler(seed), 3).1;
    let resumed = [prompt, &tokens_of(&first)].concat();
    let (_, rest) = choose_reply(&mut engine, &resumed, &sampler(seed), 3);
    assert_eq!([first, rest].concat(), want);
}

/// A held pick is chosen again when the request differs, from the kept scores where they were read, each as a fresh engine's.
pub fn a_held_pick_is_chosen_again_when_the_request_differs<S: Subject>(subject: &S) {
    let prompt = &prompt(subject)[..6];
    // A changed-seed retry: chosen again from the kept scores, nothing read again, as a fresh engine.
    let mut engine = new_engine(
        subject,
        Settings {
            picks_on_device: false,
            ..settings()
        },
    );
    choose_reply(&mut engine, prompt, &sampler(1), 2);
    let (read, picks) = choose_reply(&mut engine, prompt, &sampler(2), 4);
    let reused = Read {
        reused: 6,
        ..fresh_read(0)
    };
    assert_eq!(read, reused);
    assert_eq!(picks, fresh_reply(subject, prompt, &sampler(2), 4));
    // A greedy pick, then a sampled request: where the device picked, no scores were kept, so the prompt's last token is read again.
    let mut engine = new_engine(subject, settings());
    choose_reply(&mut engine, prompt, &Chooser::greedy(), 1);
    let (read, picks) = choose_reply(&mut engine, prompt, &sampler(2), 4);
    let picked = engine.model().scoring().picks;
    assert_eq!(read.again > 0, picked, "{read:?}");
    assert_eq!(picks, fresh_reply(subject, prompt, &sampler(2), 4));
    // Then greedy with log probabilities: chosen again from the scores the sampled read kept, with them.
    let logprobs = Chooser {
        logprobs: Some(2),
        ..Chooser::greedy()
    };
    let (read, picks) = choose_reply(&mut engine, prompt, &logprobs, 3);
    assert_eq!(read.again, 0, "{read:?}");
    assert_eq!(tokens_of(&picks), by_hand(subject, prompt, 2));
    assert!((picks.iter()).all(|pick| pick.logprobs.as_ref().is_some_and(|l| l.top.len() == 2)));
    // Two choices of one prompt, each as a fresh engine's.
    let second = Chooser {
        choice: 1,
        ..sampler(2)
    };
    assert_eq!(
        choose_reply(&mut engine, prompt, &second, 4).1,
        fresh_reply(subject, prompt, &second, 4)
    );
    // A penalized request on a pick chosen without penalties: chosen again, then penalized as a fresh engine.
    assert_eq!(
        choose_reply(&mut engine, prompt, &penalized(), 5).1,
        fresh_reply(subject, prompt, &penalized(), 5)
    );
}

/// A pick whose saved point was evicted is read from the start.
pub fn a_pick_whose_point_was_evicted_is_read_from_the_start<S: Subject>(subject: &S) {
    let tokens = prompt(subject);
    let mut engine = new_engine(
        subject,
        Settings {
            points: 1,
            ..settings()
        },
    );
    choose_reply(&mut engine, &tokens[..6], &Chooser::greedy(), 1);
    choose_reply(&mut engine, &tokens[1..7], &Chooser::greedy(), 1);
    let (read, picks) = choose_reply(&mut engine, &tokens[..6], &sampler(4), 3);
    assert_eq!(read, fresh_read(6));
    assert_eq!(picks, fresh_reply(subject, &tokens[..6], &sampler(4), 3));
}

/// A read stopped between chunks leaves an engine that reads on as a fresh one, with saved points and without.
pub fn a_read_stopped_between_chunks_leaves_an_engine_that_reads_on_as_a_fresh_one<S: Subject>(
    subject: &S,
) {
    // Chunks of 4: the prompt of 9 is read as 4, 4, 1; with a mark at 5, as 4, 1, 4.
    let tokens = prompt(subject);
    let other = 7 % subject.vocab();
    let longer = [&tokens[..], &[other, other]].concat();
    let parted = [&tokens[..5], &[other; 3]].concat();
    let greedy = Chooser::greedy();
    for points in [8, 0] {
        let settings = Settings {
            points,
            ..settings()
        };
        for mark in [None, Some(5)] {
            let chunks: &[usize] = if mark.is_some() {
                &[4, 1, 4]
            } else {
                &[4, 4, 1]
            };
            for after in 0..=chunks.len() {
                let what = format!("points {points}, mark {mark:?}, stopped after {after} steps");
                let stopped = || stopped_read(subject, settings.clone(), (&tokens, mark), after);
                let (_, read) = stopped();
                let ended = after == chunks.len();
                let committed: usize = chunks[..after].iter().sum();
                let want = Read {
                    stopped: !ended,
                    ..fresh_read(committed)
                };
                assert_eq!(read, want, "{what}");
                for prompt in [&tokens[..], &longer, &parted] {
                    let (mut engine, _) = stopped();
                    assert_eq!(
                        tokens_of(&choose_reply(&mut engine, prompt, &greedy, 3).1),
                        tokens_of(&fresh_reply(subject, prompt, &greedy, 3)),
                        "{what}, then {prompt:?}"
                    );
                }
                // A conversation that parts at 5 goes on from where a stopped read is, up to the part; after a whole read, only
                // from the mark's saved point.
                if mark.is_some() {
                    let (mut engine, _) = stopped();
                    let reused = choose_reply(&mut engine, &parted, &greedy, 0).0.reused;
                    let want = match (ended, points) {
                        (false, _) => committed.min(5),
                        (true, 0) => 0,
                        (true, _) => 5,
                    };
                    assert_eq!(reused, want, "{what}");
                }
            }
        }
    }
}

/// A read stopped before its first chunk keeps the saved point it went on from.
pub fn a_read_stopped_at_once_keeps_the_point_it_went_on_from<S: Subject>(subject: &S) {
    // A saved point after 4 holds its pick; a read that goes on from it stops before its first chunk.
    let tokens = prompt(subject);
    let greedy = Chooser::greedy();
    let (mut engine, flag) = stopping_engine(subject, settings(), usize::MAX);
    choose_reply(&mut engine, &tokens[..4], &greedy, 0);
    flag.store(true, Ordering::Relaxed);
    let reading = Reading {
        mark: None,
        stop: Some(&flag),
    };
    let read = engine
        .read_with(&tokens, &greedy, &Limit::None, reading)
        .unwrap();
    assert_eq!((read.read, read.stopped), (0, true));
    flag.store(false, Ordering::Relaxed);
    for prompt in [&tokens[..4], &tokens[..]] {
        assert_eq!(
            tokens_of(&choose_reply(&mut engine, prompt, &greedy, 3).1),
            tokens_of(&fresh_reply(subject, prompt, &greedy, 3)),
            "{prompt:?}"
        );
    }
}

/// A marked read saves a point inside it, which a conversation that parts there reuses.
pub fn a_marked_read_saves_a_point_inside_it<S: Subject>(subject: &S) {
    let tokens = prompt(subject);
    let greedy = Chooser::greedy();
    let mut engine = new_engine(subject, settings());
    let reading = Reading {
        mark: Some(5),
        stop: None,
    };
    (engine.read_with(&tokens[..8], &greedy, &Limit::None, reading)).unwrap();
    let other = 7 % subject.vocab();
    let parted = [&tokens[..5], &[other; 3]].concat();
    let read = TokenEngine::read(&mut engine, &parted, &greedy, &Limit::None).unwrap();
    let want = Read {
        reused: 5,
        ..fresh_read(3)
    };
    assert_eq!(read, want);
    assert_eq!(
        fresh_reply(subject, &parted, &greedy, 3),
        choose_reply(&mut engine, &parted, &greedy, 3).1
    );
    // Without the mark, only the start is shared.
    let mut plain = new_engine(subject, settings());
    TokenEngine::read(&mut plain, &tokens[..8], &greedy, &Limit::None).unwrap();
    let read = TokenEngine::read(&mut plain, &parted, &greedy, &Limit::None).unwrap();
    assert_eq!(read.reused, 0);
}

/// Limits narrow the engine's picks: those of a prompt, and those decoded.
pub fn limits_narrow_the_engine_s_picks<S: Subject>(subject: &S) {
    let prompt = &prompt(subject)[..6];
    let best = by_hand(subject, prompt, 0)[0];
    let greedy = Chooser::greedy();
    let mut engine = new_engine(subject, settings());
    let mut limited = |limit: &Limit| {
        TokenEngine::read(&mut engine, prompt, &greedy, limit).unwrap();
        TokenEngine::decode(&mut engine, &greedy, limit)
            .unwrap()
            .token
    };
    assert_ne!(limited(&Limit::Banned(vec![best])), best);
    assert_eq!(limited(&Limit::Forced(best)), best);
    // The limit decode is given is the returned pick's: a held pick chosen under another is chosen again.
    TokenEngine::read(&mut engine, prompt, &greedy, &Limit::Forced(1)).unwrap();
    let pick = TokenEngine::decode(&mut engine, &greedy, &Limit::Forced(2)).unwrap();
    assert_eq!(pick.token, 2);
    // A limit on a decoded pick; a forced id past the vocabulary fails.
    let pick = TokenEngine::decode(&mut engine, &greedy, &Limit::Allowed(vec![0])).unwrap();
    assert_eq!(pick.token, 0);
    let past = Limit::Forced(subject.vocab());
    assert_matches!(
        TokenEngine::decode(&mut engine, &greedy, &past),
        Err(Error::Request(_))
    );
}

/// Penalties count only the reply, whether the prompt is read in chunks, from a kept point or after a mark inside it.
pub fn penalties_count_only_the_reply_whatever_reads_the_prompt<S: Subject>(subject: &S) {
    // A prompt whose greedy first pick is already in it: counting any prompt id would penalize that pick.
    let tokens = &prompt(subject);
    let within = (2..tokens.len())
        .flat_map(|end| (0..end).map(move |start| tokens[start..end].to_vec()))
        .filter(|prompt| prompt.len() > 2);
    let led = (0..subject.vocab()).map(|first| [&[first], &tokens[..5]].concat());
    let (prompt, first) = (within.chain(led))
        .map(|prompt| {
            let first = by_hand(subject, &prompt, 0)[0];
            (prompt, first)
        })
        .find(|(prompt, first)| prompt.contains(first))
        .expect("a prompt that holds its first pick");
    let penalized = Chooser {
        penalties: Penalties {
            presence: 100.0,
            frequency: 0.0,
        },
        reply_from: prompt.len(),
        ..Chooser::greedy()
    };
    for chunk in [1, 2, 3, 9] {
        let mut engine = new_engine(subject, chunked(chunk));
        let (_, picks) = choose_reply(&mut engine, &prompt, &penalized, 1);
        assert_eq!(picks[0].token, first, "chunk {chunk}");
        // Again from the kept point, and from a marked read whose mark is inside the prompt.
        let (_, picks) = choose_reply(&mut engine, &prompt, &penalized, 1);
        assert_eq!(picks[0].token, first, "chunk {chunk}, reused");
        let mut marked = new_engine(subject, chunked(chunk));
        let reading = Reading {
            mark: Some(prompt.len() - 1),
            stop: None,
        };
        (marked.read_with(&prompt, &penalized, &Limit::None, reading)).unwrap();
        let pick = TokenEngine::decode(&mut marked, &penalized, &Limit::None).unwrap();
        assert_eq!(pick.token, first, "chunk {chunk}, marked");
    }
}

/// Choices on the device are the host's, whatever the prompt's chunks, and resumed: once for each pick.
pub fn choices_on_the_device_are_the_host_s<S: Subject>(subject: &S) {
    let prompt = &prompt(subject)[..6];
    let top = Chooser {
        mode: Mode::Sampled(Sampling {
            temperature: 0.7,
            top_k: Some(3),
            top_p: 0.9,
            min_p: 0.05,
            seed: 11,
        }),
        reply_from: 6,
        ..Chooser::greedy()
    };
    let top_penalized = Chooser {
        penalties: Penalties {
            presence: 0.5,
            frequency: 0.5,
        },
        ..top.clone()
    };
    for chooser in [
        sampler(7),
        penalized(),
        penalized_sampler(5),
        top,
        top_penalized,
    ] {
        let want = fresh_reply(subject, prompt, &chooser, 6);
        for chunk in [1, 2, 5, 9] {
            let on = Gives::default();
            let mut engine = choosing_engine(subject, chunk, &on);
            assert_eq!(
                choose_reply(&mut engine, prompt, &chooser, 6).1,
                want,
                "{chooser:?}, chunk {chunk}"
            );
            // The prompt's pick, returned first, and each one after it; none of the chunks before the prompt's last.
            assert_eq!(on.chose(), 6, "{chooser:?}, chunk {chunk}");
            assert_eq!(
                engine.device_choices(),
                [6, 0],
                "{chooser:?}, chunk {chunk}"
            );
        }
        // Resumed from the reply so far.
        let mut engine = choosing_engine(subject, 4, &Gives::default());
        let first = choose_reply(&mut engine, prompt, &chooser, 3).1;
        let resumed = [prompt, &tokens_of(&first)].concat();
        let (_, rest) = choose_reply(&mut engine, &resumed, &chooser, 3);
        assert_eq!([first, rest].concat(), want, "{chooser:?}, resumed");
    }
}

/// Plain greedy picks, limits and log probabilities are not chosen on the device.
pub fn plain_greedy_limits_and_log_probabilities_are_not_chosen_on_the_device<S: Subject>(
    subject: &S,
) {
    let prompt = &prompt(subject)[..6];
    let on = Gives::default();
    let mut engine = choosing_engine(subject, 4, &on);
    let logprobs = Chooser {
        logprobs: Some(2),
        ..sampler(2)
    };
    for chooser in [Chooser::greedy(), logprobs] {
        assert_eq!(
            choose_reply(&mut engine, prompt, &chooser, 3).1,
            fresh_reply(subject, prompt, &chooser, 3)
        );
    }
    TokenEngine::read(&mut engine, prompt, &sampler(2), &Limit::Banned(vec![0])).unwrap();
    TokenEngine::decode(&mut engine, &sampler(2), &Limit::Allowed(vec![1, 2])).unwrap();
    assert_eq!(on.chose(), 0);
}

/// A held pick chosen on the device is chosen again by reading the prompt's last token again: its scores weren't kept.
pub fn a_held_pick_chosen_on_the_device_is_chosen_again_by_reading_again<S: Subject>(subject: &S) {
    let prompt = &prompt(subject)[..6];
    let mut engine = choosing_engine(subject, 4, &Gives::default());
    choose_reply(&mut engine, prompt, &sampler(1), 2);
    let (read, picks) = choose_reply(&mut engine, prompt, &sampler(2), 4);
    assert!(read.again > 0, "{read:?}");
    assert_eq!(picks, fresh_reply(subject, prompt, &sampler(2), 4));
}

/// A row that the device leaves to the host is chosen there, and its scores are kept to choose again from.
pub fn a_row_the_device_leaves_to_the_host_is_chosen_there_and_kept<S: Subject>(subject: &S) {
    let prompt = &prompt(subject)[..6];
    let on = Gives::outcome(Outcome::OnHost);
    let mut engine = choosing_engine(subject, 4, &on);
    assert_eq!(
        choose_reply(&mut engine, prompt, &sampler(1), 4).1,
        fresh_reply(subject, prompt, &sampler(1), 4)
    );
    assert_eq!(on.chose(), 4);
    assert_eq!(engine.device_choices(), [4, 4]);
    // A changed seed at the prompt's point: chosen again from the row read for the host, nothing read again.
    let (read, picks) = choose_reply(&mut engine, prompt, &sampler(2), 4);
    let reused = Read {
        reused: 6,
        ..fresh_read(0)
    };
    assert_eq!(read, reused);
    assert_eq!(picks, fresh_reply(subject, prompt, &sampler(2), 4));
}

/// What the device's choice gives is checked: a score that isn't a number, nothing left or an id past the vocabulary fails.
pub fn what_the_device_s_choice_gives_is_checked<S: Subject>(subject: &S) {
    let prompt = &prompt(subject)[..6];
    let past = subject.vocab();
    for outcome in [
        Outcome::NotNumbers,
        Outcome::NothingLeft,
        Outcome::Pick(past),
    ] {
        let mut engine = choosing_engine(subject, 4, &Gives::outcome(outcome));
        assert_matches!(
            TokenEngine::read(&mut engine, prompt, &sampler(1), &Limit::None),
            Err(Error::Contract(_)),
            "{outcome:?}"
        );
        engine.health().check().unwrap();
        assert_eq!(engine.tokens(), &prompt[..4]);
        let mut engine = engine.choosing(Gives::default());
        assert_eq!(
            choose_reply(&mut engine, prompt, &sampler(1), 2).1,
            fresh_reply(subject, prompt, &sampler(1), 2)
        );
    }
}

/// A failed re-choice must leave the original prompt and held pick available for retry.
pub fn a_failed_rewind_can_be_retried<S: Subject>(subject: &S) {
    let prompt = &prompt(subject)[..6];
    let mut engine = choosing_engine(subject, 4, &Gives::default());
    TokenEngine::read(&mut engine, prompt, &sampler(1), &Limit::None).unwrap();
    let held = engine.held();

    let mut engine = engine.choosing(Gives::outcome(Outcome::NotNumbers));
    let retry = sampler(2);
    assert_matches!(
        TokenEngine::decode(&mut engine, &retry, &Limit::None),
        Err(Error::Contract(_))
    );
    engine.health().check().unwrap();
    assert_eq!(engine.tokens(), prompt);
    assert_eq!(engine.held(), held);

    let mut engine = engine.choosing(Gives::default());
    for expected in fresh_reply(subject, prompt, &retry, 2) {
        assert_eq!(
            TokenEngine::decode(&mut engine, &retry, &Limit::None).unwrap(),
            expected
        );
    }
}

/// A follow-up reads only what it adds: the same prompt again reads nothing, and the pick read with what follows reads only that.
pub fn a_follow_up_reads_only_what_it_adds<S: Subject>(subject: &S) {
    let prompt = &prompt(subject)[..5];
    let vocab = subject.vocab();
    let reused = |read| Read {
        reused: 5,
        ..fresh_read(read)
    };
    let mut engine = new_engine(subject, settings());
    engine.read(prompt).unwrap();
    let pick = engine.decode().unwrap();
    // The same prompt again reads nothing, and its pick comes again.
    assert_eq!(engine.read(prompt).unwrap(), reused(0));
    assert_eq!(engine.decode().unwrap(), pick);
    // The pick, read with a tool's output.
    let follow = [prompt, &[pick], &[7 % vocab, 2]].concat();
    assert_eq!(engine.read(&follow).unwrap(), reused(3));
    let mut fresh = new_engine(subject, settings());
    fresh.read(&follow).unwrap();
    for _ in 0..3 {
        assert_eq!(engine.decode().unwrap(), fresh.decode().unwrap());
    }
    // Another token in place of the pick.
    let changed = [prompt, &[(pick + 1) % vocab]].concat();
    assert_eq!(engine.read(&changed).unwrap(), reused(1));
    let mut fresh = new_engine(subject, settings());
    fresh.read(&changed).unwrap();
    assert_eq!(engine.decode().unwrap(), fresh.decode().unwrap());
}

/// A draft given to check keeps what the model agrees with, and the model's own pick in place of the first it doesn't.
pub fn a_given_draft_keeps_what_the_model_agrees_with<S: Subject>(subject: &S) {
    let prompt = &prompt(subject)[..5];
    let want = by_hand(subject, prompt, 5);
    let mut engine = new_engine(subject, settings());
    engine.read(prompt).unwrap();
    assert_eq!(engine.decode().unwrap(), want[0]);
    // One right, then one wrong: the model's own in its place.
    let wrong = (want[2] + 1) % subject.vocab();
    assert_eq!(engine.check(&[want[1], wrong]).unwrap(), want[1..3]);
    assert_eq!(engine.tokens(), [prompt, &want[..2]].concat());
    assert_eq!(engine.held(), Held::Returned(want[2]));
    // All right.
    assert_eq!(engine.check(&[want[3]]).unwrap(), want[3..5]);
    assert_eq!(engine.decode().unwrap(), want[5]);
}

/// An end token is returned once, and a tool's output after it is read as any follow-up.
pub fn an_end_token_is_returned_once_and_a_tool_goes_on_after_it<S: Subject>(subject: &S) {
    let prompt = &prompt(subject)[..5];
    let end = by_hand(subject, prompt, 0)[0];
    let mut engine = new_engine(
        subject,
        Settings {
            ends: Some(vec![end]),
            ..settings()
        },
    );
    engine.read(prompt).unwrap();
    assert_eq!(engine.decode().unwrap(), end);
    assert_matches!(engine.decode(), Err(Error::Request(_)));
    let tool = [prompt, &[end], &[4 % subject.vocab(); 2]].concat();
    let want = Read {
        reused: 5,
        ..fresh_read(3)
    };
    assert_eq!(engine.read(&tool).unwrap(), want);
    let mut fresh = new_engine(subject, settings());
    fresh.read(&tool).unwrap();
    assert_eq!(engine.decode().unwrap(), fresh.decode().unwrap());
}

/// The least recently used saved point goes first; a marked start is kept like any point.
pub fn the_least_recently_used_point_goes_first<S: Subject>(subject: &S) {
    let tokens = prompt(subject);
    let (first, second) = (&tokens[..4], &tokens[4..8]);
    let mut engine = new_engine(
        subject,
        Settings {
            points: 1,
            ..settings()
        },
    );
    engine.read(first).unwrap();
    engine.read(second).unwrap();
    assert_eq!(engine.read(first).unwrap(), fresh_read(4));
    // A marked start is kept like any point.
    engine.mark().unwrap();
    engine.read(second).unwrap();
    let longer = [first, &[1]].concat();
    assert_eq!(engine.read(&longer).unwrap(), fresh_read(5));
}

/// A reset reuses saved points, and a mark keeps what is held.
pub fn a_reset_reuses_saved_points_and_marks_keep_what_is_held<S: Subject>(subject: &S) {
    let prompt = &prompt(subject)[..5];
    let mut engine = new_engine(subject, settings());
    engine.read(prompt).unwrap();
    let pick = engine.decode().unwrap();
    // Marked after the pick was returned: a point of its own, beside the prompt's end where it wasn't.
    engine.mark().unwrap();
    engine.reset().unwrap();
    let want = Read {
        reused: 5,
        ..fresh_read(0)
    };
    assert_eq!(engine.read(prompt).unwrap(), want);
    assert_eq!(engine.held(), Held::Ready(pick));
    assert_eq!(engine.decode().unwrap(), pick);
    // Nothing more to read changes nothing.
    EngineApi::prefill(&mut engine, &[]).unwrap();
    assert_eq!(
        (engine.tokens(), engine.held()),
        (prompt, Held::Returned(pick))
    );
    EngineApi::prefill(&mut engine, &[3]).unwrap();
    assert_eq!(engine.tokens(), [prompt, &[pick, 3]].concat());
}

/// Hold one abandoned step open until the test resolves its host signal.
fn retiring<S: Subject>(engine: &mut On<S>) -> (impl Signal + use<S>, impl Completion + use<S>) {
    let (signal, gate) = engine.backend().host_completion().unwrap();
    let mut step = Step::new(&engine.queue);
    step.stage(&mut engine.sequence, 1).unwrap();
    step.batch_mut().unwrap().wait(&gate);
    let submitted = step.submit(&engine.queue).unwrap();
    let last = submitted.done().clone();
    drop(submitted);
    (signal, last)
}

/// Fault delivery can race the last retirement, including through a trait adapter.
pub fn a_retired_fault_refuses_every_mutation<S: Subject>(subject: &S) {
    let tokens = prompt(subject);
    let mut engine = new_engine(subject, settings());
    engine.read(&tokens[..4]).unwrap();
    let point = engine.checkpoint();
    let held = engine.held();
    let health = TokenEngine::health(&engine).clone();
    let position = engine.sequence.position();

    // An unpublished step waits on a host producer. Both resets must refuse it.
    let (signal, last) = retiring::<S>(&mut engine);

    assert_matches!(engine.reset(), Err(Error::Busy));
    assert_matches!(EngineApi::reset(&mut engine), Err(Error::Busy));
    assert!(engine.pending.is_none());

    // A failed round can owe a rollback to a nonempty conversation.
    engine.pending = Some(point.clone());
    assert_matches!(engine.reset(), Err(Error::Busy));
    assert_matches!(EngineApi::reset(&mut engine), Err(Error::Busy));
    assert_eq!(engine.pending.as_ref().unwrap().tokens, tokens[..4]);
    engine.mark().unwrap();
    let saved = (engine.points.len(), engine.clock);
    health.check().unwrap();

    signal.complete(Err(Error::WorkerLost));
    assert_matches!(engine.decode(), Err(Error::Busy | Error::Faulted(_)));
    last.wait_host().unwrap_err();
    assert_matches!(health.check(), Err(Error::Faulted(_)));
    assert_matches!(EngineApi::health(&engine).check(), Err(Error::Faulted(_)));

    let chooser = Chooser::greedy();
    let limit = Limit::None;
    assert_matches!(engine.read(&tokens), Err(Error::Faulted(_)));
    assert_matches!(engine.decode(), Err(Error::Faulted(_)));
    assert_matches!(engine.check(&tokens), Err(Error::Faulted(_)));
    let Err(PointError::Faulted { point, cause }) = engine.restore(point) else {
        panic!("a faulted engine must return the caller's point")
    };
    assert_eq!(point.tokens(), &tokens[..4]);
    assert_matches!(cause.as_ref(), Error::WorkerLost);
    assert_matches!(engine.mark(), Err(Error::Faulted(_)));
    assert_matches!(engine.reset(), Err(Error::Faulted(_)));
    assert_matches!(EngineApi::reset(&mut engine), Err(Error::Faulted(_)));
    assert_matches!(EngineApi::prefill(&mut engine, &[]), Err(Error::Faulted(_)));
    assert_matches!(EngineApi::decode(&mut engine), Err(Error::Faulted(_)));
    assert_matches!(
        TokenEngine::read(&mut engine, &tokens, &chooser, &limit),
        Err(Error::Faulted(_))
    );
    assert_matches!(
        TokenEngine::read_with(&mut engine, &tokens, &chooser, &limit, Reading::default()),
        Err(Error::Faulted(_))
    );
    assert_matches!(
        TokenEngine::decode(&mut engine, &chooser, &limit),
        Err(Error::Faulted(_))
    );
    assert_eq!((engine.tokens(), engine.held()), (&tokens[..4], held));
    assert_eq!(engine.pending.as_ref().unwrap().tokens, tokens[..4]);
    assert_eq!((engine.points.len(), engine.clock), saved);
    assert_eq!(engine.sequence.position(), position);

    let mut independent = new_engine(subject, settings());
    independent.read(&tokens[..4]).unwrap();
}

/// An incompatible explicit point is returned. The same failure on a pending rollback is permanent.
pub fn an_incompatible_rollback_is_not_retried<S: Subject>(subject: &S) {
    let tokens = prompt(subject);
    let mut other = new_engine(subject, settings());
    other.read(&tokens[..3]).unwrap();
    let mut engine = new_engine(subject, settings());
    engine.read(&tokens[..4]).unwrap();

    let Err(PointError::Incompatible(point)) = engine.restore(other.checkpoint()) else {
        panic!("a checkpoint from another model should be returned")
    };
    assert_eq!(point.tokens(), &tokens[..3]);
    assert_eq!(point.held(), other.held());
    assert_eq!(engine.tokens(), &tokens[..4]);
    engine.health().check().unwrap();

    engine.pending = Some(*point);
    let failure = engine.decode().unwrap_err();
    assert_matches!(failure.fault(), Some(Error::Integrity(_)));
    assert!(engine.pending.is_none());

    let retained = engine.health().fault().unwrap().clone();
    assert_matches!(
        retained.as_ref(), Error::Integrity(cause)
            if matches!(cause.source().and_then(|e| e.downcast_ref()), Some(StepError::IncompatibleCheckpoint))
    );
    assert_matches!(engine.decode(), Err(Error::Faulted(cause)) if Arc::ptr_eq(&cause, &retained));
}

/// Both reset forms preserve state and the caller can retry an explicit restore after retirement.
pub fn a_refused_restore_preserves_its_point<S: Subject>(subject: &S) {
    let tokens = prompt(subject);
    let mut engine = new_engine(subject, settings());
    engine.read(&tokens[..4]).unwrap();
    let point = engine.checkpoint();
    let held = engine.held();
    let mut fresh = new_engine(subject, settings());
    fresh.read(&tokens[..4]).unwrap();

    let (signal, last) = retiring::<S>(&mut engine);

    let Err(PointError::Busy(point)) = engine.restore(point) else {
        panic!("a retiring sequence should be busy")
    };
    assert_eq!(point.tokens(), &tokens[..4]);
    assert_eq!(point.held(), held);

    let original = engine.rollback_after((*point).clone(), Error::Unassigned(0));
    assert_matches!(original, Error::Unassigned(0));
    assert_matches!(engine.reset(), Err(Error::Busy));
    assert_matches!(EngineApi::reset(&mut engine), Err(Error::Busy));

    assert_eq!(engine.pending.as_ref().unwrap().tokens(), point.tokens());
    signal.complete(Err(Error::Unassigned(0)));
    last.wait_host().unwrap_err();
    // Consume the held pick and run the next step before and after retrying.
    let expected = [fresh.decode().unwrap(), fresh.decode().unwrap()];
    assert_eq!(
        [engine.decode().unwrap(), engine.decode().unwrap()],
        expected
    );

    assert!(engine.restore(*point).is_ok());
    assert_eq!(
        [engine.decode().unwrap(), engine.decode().unwrap()],
        expected
    );
}

/// Configuration, request and execution failures have different types and recovery effects.
pub fn errors_are_scoped_to_construction_requests_and_steps<S: Subject>(subject: &S) {
    let Loaded {
        backend,
        model,
        config,
        state,
    } = subject.model();
    let queue = backend.new_queue().unwrap();
    let invalid = Settings {
        chunk: 0,
        ..settings()
    };
    let made = Engine::new(backend, model, config, state, queue, (), invalid, ());
    assert_matches!(made.err(), Some(SettingsError::ZeroChunk));

    let mut engine = new_engine(subject, settings());
    assert_matches!(engine.decode(), Err(Error::Request(_)));
    engine.read(&prompt(subject)[..4]).unwrap();
    let before = engine.checkpoint();

    // Exercise the defensive post-publication check without a broken backend.
    let error = engine.mutate(|_| published(&[])).unwrap_err();
    assert_matches!(error.fault(), Some(Error::Integrity(_)));
    assert_eq!(engine.tokens(), before.tokens());
    assert_matches!(engine.decode(), Err(Error::Faulted(_)));
}
