//! An engine's decoding, timed: [`decode`] reads a prompt and decodes after it; [`Timed`] times any engine as it runs.

use std::time::Instant;

use rheon_core::{
    Backend, Drive, Queue, ReadBack, Result, SequenceState,
    lower::Lower,
    pass::{Pass, Takes},
};
use rheon_layers::base::{BestTokens, ChoosingOn};
use rheon_sample::{Chooser, Health, Limit, Pick, Reading, TokenEngine};
use rheon_sched_single::{Engine, Held};

/// What a run of [`decode`] did.
#[derive(Clone, Debug)]
pub struct Decoded {
    /// Prompt tokens reused from before.
    pub reused: usize,
    /// Prompt tokens read.
    pub read: usize,
    /// Seconds the prompt took.
    pub prompt_s: f64,
    /// The tokens made.
    pub ids: Vec<u32>,
    /// Rounds that computed.
    pub rounds: usize,
    /// Guesses checked.
    pub checked: usize,
    /// Guesses right.
    pub right: usize,
    /// Milliseconds a token after the first eight rounds that compute, over the tokens they made; none if the reply ended before.
    pub ms_after_8: Option<f64>,
    /// The same, a call.
    pub ms_per_call_after_8: Option<f64>,
    /// Each call's milliseconds, in order.
    pub calls_ms: Vec<f64>,
    /// Whether each call ran a round: a pick that was held needs none.
    pub calls_rounds: Vec<bool>,
}

/// Rounds that warm up before a run is timed.
const WARM: usize = 8;

/// Reads `tokens` and decodes `new` more, greedily, or until the reply ends, timing each call.
pub fn decode<B, A, P, Q>(
    engine: &mut Engine<B, A, P, Q, (), impl ChoosingOn<B>>,
    tokens: &[u32],
    new: usize,
) -> Result<Decoded>
where
    B: Backend + BestTokens + ReadBack,
    A: Drive<B>,
    <A::State as SequenceState>::Checkpoint: Clone,
    P: Pass<B>,
    for<'a> P::Lower<'a, A::Experts>: Lower<B, A::State> + Takes<A::Experts>,
    Q: Queue<B>,
{
    decode_with(engine, tokens, new, &Chooser::greedy())
}

/// As [`decode`], choosing with `chooser`.
pub fn decode_with<B, A, P, Q>(
    engine: &mut Engine<B, A, P, Q, (), impl ChoosingOn<B>>,
    tokens: &[u32],
    new: usize,
    chooser: &Chooser,
) -> Result<Decoded>
where
    B: Backend + BestTokens + ReadBack,
    A: Drive<B>,
    <A::State as SequenceState>::Checkpoint: Clone,
    P: Pass<B>,
    for<'a> P::Lower<'a, A::Experts>: Lower<B, A::State> + Takes<A::Experts>,
    Q: Queue<B>,
{
    decode_marked(engine, tokens, new, chooser, || {})
}

/// The same, calling `decoding` once the prompt is read: to mark where decoding starts.
pub fn decode_marked<B, A, P, Q>(
    engine: &mut Engine<B, A, P, Q, (), impl ChoosingOn<B>>,
    tokens: &[u32],
    new: usize,
    chooser: &Chooser,
    decoding: impl FnOnce(),
) -> Result<Decoded>
where
    B: Backend + BestTokens + ReadBack,
    A: Drive<B>,
    <A::State as SequenceState>::Checkpoint: Clone,
    P: Pass<B>,
    for<'a> P::Lower<'a, A::Experts>: Lower<B, A::State> + Takes<A::Experts>,
    Q: Queue<B>,
{
    let mut decoding = Some(decoding);
    let mut timed = Timed::marked(engine, |moment| {
        if moment == Moment::Decoding
            && let Some(decoding) = decoding.take()
        {
            decoding();
        }
    });
    timed.read(tokens, chooser, &Limit::None)?;
    let mut ids = Vec::new();
    for _ in 0..new {
        let pick = timed.decode(chooser, &Limit::None)?.token;
        ids.push(pick);
        if timed.ends().contains(&pick) {
            break;
        }
    }
    Ok(timed.decoded(ids))
}

/// An engine whose decoding can be timed: what it holds, and the guess it checks next.
pub trait Timing: TokenEngine {
    /// What is held after the conversation.
    fn held(&self) -> Held;

    /// The model's own guess of the token after the held one, which the next round checks, if it made one.
    fn guess(&self) -> Option<u32>;
}

impl<B, A, P, Q, C> Timing for Engine<B, A, P, Q, (), C>
where
    B: Backend + BestTokens + ReadBack,
    A: Drive<B>,
    <A::State as SequenceState>::Checkpoint: Clone,
    P: Pass<B>,
    for<'a> P::Lower<'a, A::Experts>: Lower<B, A::State> + Takes<A::Experts>,
    Q: Queue<B>,
    C: ChoosingOn<B>,
{
    fn held(&self) -> Held {
        Engine::held(self)
    }

    fn guess(&self) -> Option<u32> {
        Engine::guess(self)
    }
}

/// A moment that [`Timed`] marks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Moment {
    /// Its first prompt is read: decoding starts.
    Decoding,
    /// A decode call returned its pick: a token kept.
    Token,
}

/// An engine timed as it runs: its last prompt's read, and each decode since, whether it ran a round, and the guesses it checked.
/// It calls `M` with each [`Moment`]: to mark where decoding starts and each token.
pub struct Timed<'e, E, M> {
    engine: &'e mut E,
    read: Option<(rheon_sample::Read, f64)>,
    calls: Vec<(bool, f64)>,
    checked: usize,
    right: usize,
    mark: M,
    /// Whether decoding's start is still to be marked.
    unmarked: bool,
}

impl<'e, E: Timing, M: FnMut(Moment)> Timed<'e, E, M> {
    /// `engine`, timed, calling `mark` once its first prompt is read and as each decode call returns.
    pub const fn marked(engine: &'e mut E, mark: M) -> Self {
        Self {
            engine,
            read: None,
            calls: Vec::new(),
            checked: 0,
            right: 0,
            mark,
            unmarked: true,
        }
    }

    /// What it did, `ids` the tokens made.
    pub fn decoded(self, ids: Vec<u32>) -> Decoded {
        let (reused, read, prompt_s) =
            (self.read).map_or((0, 0, 0.0), |(read, s)| (read.reused, read.read, s));
        let mut rounds = 0;
        let later: Vec<f64> = (self.calls.iter())
            .filter_map(|&(round, ms)| {
                rounds += usize::from(round);
                (rounds > WARM).then_some(ms)
            })
            .collect();
        // The tokens those rounds made: the calls, and a last pick that a right guess left held; none if no call was timed.
        let made = later.len() + usize::from(matches!(self.engine.held(), Held::Ready(_)));
        let spent: f64 = later.iter().sum();
        #[expect(clippy::cast_precision_loss, reason = "a mean for people to read")]
        let (ms_after_8, ms_per_call_after_8) = (
            (!later.is_empty()).then(|| spent / made as f64),
            (!later.is_empty()).then(|| spent / later.len() as f64),
        );
        Decoded {
            reused,
            read,
            prompt_s,
            ids,
            rounds,
            checked: self.checked,
            right: self.right,
            ms_after_8,
            ms_per_call_after_8,
            calls_ms: self.calls.iter().map(|&(_, ms)| ms).collect(),
            calls_rounds: self.calls.iter().map(|&(round, _)| round).collect(),
        }
    }
}

impl<E: Timing, M: FnMut(Moment)> TokenEngine for Timed<'_, E, M> {
    fn health(&self) -> &Health {
        self.engine.health()
    }

    fn read(
        &mut self,
        ids: &[u32],
        chooser: &Chooser,
        limit: &Limit,
    ) -> Result<rheon_sample::Read> {
        self.read_with(ids, chooser, limit, Reading::default())
    }

    fn read_with(
        &mut self,
        ids: &[u32],
        chooser: &Chooser,
        limit: &Limit,
        how: Reading<'_>,
    ) -> Result<rheon_sample::Read> {
        let begun = Instant::now();
        let read = self.engine.read_with(ids, chooser, limit, how)?;
        self.read = Some((read, begun.elapsed().as_secs_f64()));
        self.calls.clear();
        (self.checked, self.right) = (0, 0);
        if self.unmarked {
            self.unmarked = false;
            (self.mark)(Moment::Decoding);
        }
        Ok(read)
    }

    fn decode(&mut self, chooser: &Chooser, limit: &Limit) -> Result<Pick> {
        // Each call's time, and whether it ran a round (a pick that was held needs none); a guess is checked only with a chooser that
        // allows it, under no limit.
        let round = matches!(self.engine.held(), Held::Returned(_));
        let guess =
            (self.engine.guess()).filter(|_| round && chooser.guesses() && *limit == Limit::None);
        let begun = Instant::now();
        let pick = self.engine.decode(chooser, limit)?;
        self.calls
            .push((round, begun.elapsed().as_secs_f64() * 1e3));
        self.checked += usize::from(guess.is_some());
        self.right += usize::from(guess.is_some() && guess == Some(pick.token));
        (self.mark)(Moment::Token);
        Ok(pick)
    }

    fn ends(&self) -> &[u32] {
        self.engine.ends()
    }
}
