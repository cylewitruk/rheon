//! What the plain engine must do for any model, as tests generic over a [`Subject`]: a model to run, loaded anew for each engine,
//! and a prompt for it. A model's tests declare them with [`scheduler_suite!`](crate::scheduler_suite), and those of a model that
//! guesses its next token also with [`drafting_suite!`](crate::drafting_suite), and [`right_guess_suite!`](crate::right_guess_suite)
//! where its guesses come right.

#![allow(clippy::missing_panics_doc, reason = "a test panics where it fails")]

pub mod any;
pub mod drafting;

pub use rheon_testing::tests_on;

use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};

use rheon_core::{
    Architecture, Backend, BufferWriter as _, DType, DeviceBuffer as _, Drive, ReadBack, Result,
    Sequence, SequenceState, best_token,
};
use rheon_layers::base::{
    BestTokens, ChooseTokens, Choosing, ChoosingOn, OnDevice, OnHost, Outcome,
};
use rheon_sample::{Chooser, Limit, Mode, Penalties, Pick, Read, Reading, Sampling, TokenEngine};
use rheon_testing::steps;

use crate::{Engine, Observe, Settings};

/// A model on its backend, of its config, with the state its conversations begin in.
pub struct Loaded<B: Backend, A: Architecture<B>> {
    /// The backend.
    pub backend: Arc<B>,
    /// The model.
    pub model: A,
    /// Its config.
    pub config: A::Config,
    /// The state a conversation begins in.
    pub state: A::State,
}

/// A model that the suites run engines of.
pub trait Subject {
    /// The backend it runs on.
    type Backend: BestTokens + ChooseTokens + ReadBack;
    /// The model.
    type Model: Drive<Self::Backend, Config: Send, State: SequenceState<Checkpoint: Clone>>;

    /// The model, loaded anew.
    fn model(&self) -> Loaded<Self::Backend, Self::Model>;

    /// At least nine tokens that it reads.
    fn prompt(&self) -> Vec<u32>;

    /// How many ids it scores.
    fn vocab(&self) -> u32;
}

/// A model that guesses the token after each of its picks. Its [`model`](Subject::model) is the same without guessing.
pub trait Drafting: Subject {
    /// The model that guesses, loaded anew.
    fn drafting(&self) -> Loaded<Self::Backend, Self::Model>;
}

/// An engine of a subject's model, observed by `O`, choosing on the device by `C`.
type On<S, O = (), C = OnHost> = Engine<
    <S as Subject>::Backend,
    <S as Subject>::Model,
    (),
    <<S as Subject>::Backend as Backend>::Queue,
    O,
    C,
>;

/// Settings that the suites run engines with: prompts read in chunks of 4, and no token that ends a reply.
pub fn settings() -> Settings {
    Settings {
        chunk: 4,
        ends: Some(Vec::new()),
        ..Settings::default()
    }
}

/// The same, reading prompts in chunks of `chunk`.
fn chunked(chunk: usize) -> Settings {
    Settings {
        chunk,
        ..settings()
    }
}

/// An engine of `loaded`, with `settings`, observed by `observe`.
fn engine_of<S: Subject, O: Observe>(
    loaded: Loaded<S::Backend, S::Model>,
    settings: Settings,
    observe: O,
) -> On<S, O> {
    let Loaded {
        backend,
        model,
        config,
        state,
    } = loaded;
    let queue = backend.new_queue().unwrap();
    Engine::new(backend, model, config, state, queue, (), settings, observe).unwrap()
}

/// An engine of the subject's model, with `settings`.
fn new_engine<S: Subject>(subject: &S, settings: Settings) -> On<S> {
    engine_of::<S, _>(subject.model(), settings, ())
}

/// The subject's first nine prompt tokens, which the suites read.
pub fn prompt<S: Subject>(subject: &S) -> Vec<u32> {
    let mut prompt = subject.prompt();
    assert!(prompt.len() >= 9, "a prompt of at least nine tokens");
    prompt.truncate(9);
    prompt
}

/// The picks of reading `prompt`, then decoding `more` tokens one by one, by steps by hand.
fn by_hand<S: Subject>(subject: &S, prompt: &[u32], more: usize) -> Vec<u32> {
    let Loaded {
        backend,
        model,
        config,
        state,
    } = subject.model();
    let (_, vocab) = model.scores();
    assert_eq!(
        u32::try_from(vocab),
        Ok(subject.vocab()),
        "the ids it scores"
    );
    let mut sequence = Sequence::new(state);
    let mut pick = |tokens: &[u32]| {
        let scores = steps::step(&*backend, (&model, &config), &mut sequence, tokens, None);
        best_token(scores[scores.len() - vocab..].iter().copied())
    };
    let mut out = vec![pick(prompt)];
    while out.len() <= more {
        let last = *out.last().unwrap();
        out.push(pick(&[last]));
    }
    out
}

/// A read of `read` tokens, none of them reused or read again, that wasn't stopped.
const fn fresh_read(read: usize) -> Read {
    Read {
        reused: 0,
        read,
        again: 0,
        stopped: false,
    }
}

/// Sampled, with a seed, from the reply after a prompt of 6.
fn sampler(seed: u64) -> Chooser {
    Chooser {
        mode: Mode::Sampled(Sampling {
            temperature: 1.5,
            top_k: None,
            top_p: 1.0,
            min_p: 0.0,
            seed,
        }),
        reply_from: 6,
        ..Chooser::greedy()
    }
}

/// The same, penalized.
fn penalized_sampler(seed: u64) -> Chooser {
    Chooser {
        penalties: Penalties {
            presence: 0.5,
            frequency: 0.25,
        },
        ..sampler(seed)
    }
}

/// Reads `prompt` with `chooser`, and decodes `n` tokens with it.
fn choose_reply(
    engine: &mut impl TokenEngine,
    prompt: &[u32],
    chooser: &Chooser,
    n: usize,
) -> (Read, Vec<Pick>) {
    let read = engine.read(prompt, chooser, &Limit::None).unwrap();
    let picks = (0..n)
        .map(|_| engine.decode(chooser, &Limit::None).unwrap())
        .collect();
    (read, picks)
}

/// The tokens of `picks`.
fn tokens_of(picks: &[Pick]) -> Vec<u32> {
    picks.iter().map(|pick| pick.token).collect()
}

/// A fresh engine's reply to `prompt` with `chooser`.
fn fresh_reply<S: Subject>(subject: &S, prompt: &[u32], chooser: &Chooser, n: usize) -> Vec<Pick> {
    choose_reply(&mut new_engine(subject, settings()), prompt, chooser, n).1
}

/// Sets a stop flag once `after` steps are published.
struct StopAfter {
    flag: Arc<AtomicBool>,
    after: usize,
    published: AtomicUsize,
}

impl Observe for StopAfter {
    fn finished(&self, _kept: usize) {
        if self.published.fetch_add(1, Ordering::Relaxed) + 1 == self.after {
            self.flag.store(true, Ordering::Relaxed);
        }
    }
}

/// An engine whose stop flag is set once `after` steps are published (at once, for 0).
fn stopping_engine<S: Subject>(
    subject: &S,
    settings: Settings,
    after: usize,
) -> (On<S, StopAfter>, Arc<AtomicBool>) {
    let flag = Arc::new(AtomicBool::new(after == 0));
    let observe = StopAfter {
        flag: Arc::clone(&flag),
        after,
        published: AtomicUsize::new(0),
    };
    (engine_of::<S, _>(subject.model(), settings, observe), flag)
}

/// An engine whose read of `prompt`, marked at `mark`, was stopped once `after` steps were published, and that read; its flag is
/// cleared after.
fn stopped_read<S: Subject>(
    subject: &S,
    settings: Settings,
    (prompt, mark): (&[u32], Option<usize>),
    after: usize,
) -> (On<S, StopAfter>, Read) {
    let (mut engine, flag) = stopping_engine(subject, settings, after);
    let reading = Reading {
        mark,
        stop: Some(&flag),
    };
    let read = engine
        .read_with(prompt, &Chooser::greedy(), &Limit::None, reading)
        .unwrap();
    flag.store(false, Ordering::Relaxed);
    (engine, read)
}

/// A slot that chooses on the device as [`OnDevice`] does, or gives `outcome` for every row; and counts its choices.
#[derive(Clone, Default)]
struct Gives {
    outcome: Option<Outcome>,
    chose: Arc<AtomicUsize>,
}

impl Gives {
    fn outcome(outcome: Outcome) -> Self {
        Self {
            outcome: Some(outcome),
            ..Self::default()
        }
    }

    fn chose(&self) -> usize {
        self.chose.load(Ordering::Relaxed)
    }
}

impl<B: ChooseTokens> ChoosingOn<B> for Gives {
    fn chooses(&self, backend: &B, chooser: &Chooser, dtype: DType, width: usize) -> bool {
        OnDevice.chooses(backend, chooser, dtype, width)
    }

    fn choose(
        &self,
        backend: &B,
        batch: &mut B::Batch,
        dtype: DType,
        width: usize,
        scores: &B::Buffer,
        choosing: Choosing<'_>,
        out: &mut B::Buffer,
    ) -> Result<()> {
        self.chose.fetch_add(1, Ordering::Relaxed);
        match self.outcome {
            None => OnDevice.choose(backend, batch, dtype, width, scores, choosing, out),
            Some(outcome) => {
                let bytes: Vec<u8> = (outcome.words().into_iter())
                    .flat_map(u32::to_le_bytes)
                    .collect();
                out.writer().write(0, &bytes)
            }
        }
    }
}

/// An engine of the subject's model, reading prompts in chunks of `chunk`, choosing by `on`.
fn choosing_engine<S: Subject>(subject: &S, chunk: usize, on: &Gives) -> On<S, (), Gives> {
    new_engine(subject, chunked(chunk)).choosing(on.clone())
}

/// Declares the tests of [`testing::any`](crate::testing::any) on the [`Subject`](crate::testing::Subject) an expression gives,
/// each with the attributes after it.
#[macro_export]
macro_rules! scheduler_suite {
    ($subject:expr $(, #[$attr:meta])* $(,)?) => {
        $crate::testing::tests_on! {
            [$(#[$attr])*] $subject, [$crate::testing::any]:
            an_engine_decodes_as_steps_by_hand_do,
            greedy_through_the_chooser_interface_picks_as_before,
            sampled_picks_follow_the_seed_not_how_the_prompt_was_cut_or_resumed,
            a_held_pick_is_chosen_again_when_the_request_differs,
            a_pick_whose_point_was_evicted_is_read_from_the_start,
            a_read_stopped_between_chunks_leaves_an_engine_that_reads_on_as_a_fresh_one,
            a_read_stopped_at_once_keeps_the_point_it_went_on_from,
            a_marked_read_saves_a_point_inside_it,
            limits_narrow_the_engine_s_picks,
            penalties_count_only_the_reply_whatever_reads_the_prompt,
            choices_on_the_device_are_the_host_s,
            plain_greedy_limits_and_log_probabilities_are_not_chosen_on_the_device,
            a_held_pick_chosen_on_the_device_is_chosen_again_by_reading_again,
            a_row_the_device_leaves_to_the_host_is_chosen_there_and_kept,
            what_the_device_s_choice_gives_is_checked,
            a_failed_rewind_can_be_retried,
            a_follow_up_reads_only_what_it_adds,
            a_given_draft_keeps_what_the_model_agrees_with,
            an_end_token_is_returned_once_and_a_tool_goes_on_after_it,
            the_least_recently_used_point_goes_first,
            a_reset_reuses_saved_points_and_marks_keep_what_is_held,
            a_retired_fault_refuses_every_mutation,
            an_incompatible_rollback_is_not_retried,
            a_refused_restore_preserves_its_point,
            errors_are_scoped_to_construction_requests_and_steps,
        }
    };
}

/// Declares the tests of [`testing::drafting`](crate::testing::drafting) on the [`Drafting`](crate::testing::Drafting) subject an
/// expression gives, each with the attributes after it.
#[macro_export]
macro_rules! drafting_suite {
    ($subject:expr $(, #[$attr:meta])* $(,)?) => {
        $crate::testing::tests_on! {
            [$(#[$attr])*] $subject, [$crate::testing::drafting]:
            an_engine_whose_model_guesses_gives_the_tokens_of_one_that_doesnt,
            a_model_that_guesses_samples_as_one_that_doesnt,
            a_request_at_an_accepted_guess_is_chosen_as_fresh,
            choices_on_the_device_in_a_model_that_guesses_are_the_host_s,
            a_row_the_device_leaves_to_the_host_at_a_landing_is_chosen_there,
            what_the_device_s_choice_gives_at_a_landing_is_checked,
            a_point_whose_state_pairs_its_pick_goes_on_only_with_that_pick,
            the_engine_guesses_through_chunks_and_a_wrong_guess_as_by_hand,
        }
    };
}

/// Declares the tests of [`testing::drafting`](crate::testing::drafting) that need a guess of the model to come right within forty
/// picks after its prompt, on the [`Drafting`](crate::testing::Drafting) subject an expression gives, each with the attributes after
/// it.
#[macro_export]
macro_rules! right_guess_suite {
    ($subject:expr $(, #[$attr:meta])* $(,)?) => {
        $crate::testing::tests_on! {
            [$(#[$attr])*] $subject, [$crate::testing::drafting]:
            a_dropped_pick_after_a_right_guess_reads_again_only_that_round,
        }
    };
}
