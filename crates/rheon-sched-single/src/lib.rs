//! One conversation on one host: the plain engine, and the step driver below it.
//!
//! [`Engine::read`] takes the whole conversation, as an agent sends it, goes back to the longest saved point that it starts with, and
//! reads the rest. [`Engine::decode`] and [`Engine::check`] pick what comes next.

#![forbid(unsafe_code)]

mod error;
#[cfg(feature = "testing")]
pub mod testing;

pub use error::{PointError, RequestError, SettingsError, StepError};

use std::sync::{
    Arc,
    atomic::{self, AtomicBool},
};

use half::{bf16, f16};
use rheon_core::{
    Architecture, Backend, Commit, Completion as _, DType, Draft, Drive, EngineApi, Error, Health,
    NOT_A_NUMBER, Queue, ReadBack, RestoreError, Result, Sequence, SequenceState, Step, Submitted,
    best_token,
    ir::{Bindings, Block, Bound, PlanCtx, Scored, Stage, StepPlan, StepShape, ValueId, ValueKind},
    lower::{Arch, Lower},
    pass::{self, Pass, Takes},
    sequence::Cut,
};
use rheon_layers::base::{
    BestTokens, Choices, Choosing, ChoosingOn, OnHost, Outcome, Picker, load,
};
pub use rheon_sample::Read;
use rheon_sample::{
    ChooseError, Chooser, Limit, Logprobs, Penalties, Pick, Reading, TokenEngine, choose_counted,
    counts,
};

/// Settings of an [`Engine`].
#[derive(Clone, Debug)]
pub struct Settings {
    /// The most tokens a step of a prompt reads.
    pub chunk: usize,
    /// Whether picks are made on the device, where the model can.
    pub picks_on_device: bool,
    /// The most saved points kept, besides the current state.
    pub points: usize,
    /// Tokens that end a reply, in place of the model's.
    pub ends: Option<Vec<u32>>,
}

impl Settings {
    /// The tokens that end a reply of a model whose own are `model`: these settings' if given.
    pub fn ends_for<'a>(&'a self, model: &'a [u32]) -> &'a [u32] {
        self.ends.as_deref().unwrap_or(model)
    }
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            chunk: 512,
            picks_on_device: true,
            points: 8,
            ends: None,
        }
    }
}

/// What the engine holds after the tokens it has read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Held {
    /// Nothing: nothing was read yet, or a read stopped part of the way.
    Nothing,
    /// The pick after a prompt, not returned yet.
    Ready(u32),
    /// A returned pick, not read yet.
    Returned(u32),
}

impl Held {
    /// The pick, if one is held.
    pub const fn token(self) -> Option<u32> {
        match self {
            Self::Ready(token) | Self::Returned(token) => Some(token),
            Self::Nothing => None,
        }
    }
}

/// Hooks that an engine calls as its steps run. `()` does nothing.
pub trait Observe {
    /// A step of `tokens` tokens begins.
    fn begun(&self, shape: StepShape, tokens: usize) {
        let _ = (shape, tokens);
    }
    /// It is submitted.
    fn submitted(&self) {}
    /// It is published, keeping `kept` tokens.
    fn finished(&self, kept: usize) {
        let _ = kept;
    }
}

impl Observe for () {}

/// A point of a conversation: the sequence's state and the engine's, at the same committed place.
#[derive(Clone, Debug)]
pub struct Point<C> {
    checkpoint: C,
    tokens: Vec<u32>,
    held: Held,
    /// The model's own guess of the token after the held one.
    guess: Option<u32>,
    /// Whether the model's state already pairs the last token read with the held one: then only tokens that go on with it fit.
    bound: bool,
    /// How a held pick that wasn't returned was chosen.
    chosen: Option<Chosen>,
    /// The last row's raw scores, if they were read to the host: a held pick is chosen again from them.
    scores: Option<Arc<[f32]>>,
}

impl<C> Point<C> {
    /// The tokens read up to it.
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// What was held there.
    pub const fn held(&self) -> Held {
        self.held
    }
}

/// Whether `tokens` go on from a point that read `read` and holds `held`: they start with what it read and go on, or end there with a
/// pick that wasn't returned; and, if the model's state pairs what it read with the held pick (`bound`), go on with that pick.
fn fits(tokens: &[u32], (read, held, bound): (&[u32], Held, bool)) -> bool {
    let continues =
        tokens.starts_with(read) && (read.len() < tokens.len() || matches!(held, Held::Ready(_)));
    let paired = !bound
        || tokens
            .get(read.len())
            .is_none_or(|&t| Some(t) == held.token());
    continues && paired
}

/// A saved point, and when it was last used.
struct Saved<C> {
    point: Point<C>,
    used: u64,
}

type CheckpointOf<B, A> = <<A as Architecture<B>>::State as SequenceState>::Checkpoint;

/// A refused sequence restore carrying the whole scheduler point.
type ApplyError<B, A> = RestoreError<Box<Point<CheckpointOf<B, A>>>>;

/// A submitted step: its rows' picks, what it decided in the step if it did (rows read, tokens returned), the model's guess after
/// them, and the step.
struct Ran<B: Backend, A: Architecture<B>> {
    picks: Vec<u32>,
    /// The last row's raw scores, where the host read scores rather than the device's picks.
    last: Option<Vec<f32>>,
    decided: Option<(usize, Vec<u32>)>,
    /// The pick decided in the step with a choice other than plain greedy, and its log probabilities.
    chosen: Option<Pick>,
    /// What the device's choice gave, where it chose.
    device: Option<Outcome>,
    guess: Option<u32>,
    submitted: Submitted<A::State, B>,
}

/// One conversation of model `A` on backend `B`, with plan passes `P`, on queue `Q`, observed by `O`, choosing on the device by
/// slot `C` (by default, on the host).
pub struct Engine<B: Backend, A: Drive<B>, P, Q, O = (), C = OnHost> {
    backend: Arc<B>,
    model: A,
    config: A::Config,
    queue: Q,
    passes: P,
    settings: Settings,
    observe: O,
    on: C,
    sequence: Sequence<A::State, B>,
    /// The conversation as it began, for [`reset`](Self::reset).
    start: Point<CheckpointOf<B, A>>,
    tokens: Vec<u32>,
    held: Held,
    guess: Option<u32>,
    bound: bool,
    /// How the current call chooses.
    choice: Choice,
    /// How the held pick was chosen, if it wasn't returned.
    chosen: Option<Chosen>,
    /// The last row's raw scores after the tokens read, if the host read them.
    scores: Option<Arc<[f32]>>,
    /// Where the current read also saves a point, if it reads past it.
    mark: Option<usize>,
    points: Vec<Saved<CheckpointOf<B, A>>>,
    clock: u64,
    /// A point to go back to once the sequence is free: a round that could not be published.
    pending: Option<Point<CheckpointOf<B, A>>>,
    /// Where the last round of several rows began: gone on from if what it decided doesn't fit what comes, so that only its rows
    /// are read again.
    round_start: Option<Point<CheckpointOf<B, A>>>,
    /// How many picks the device's choice gave, and how many of them it left to the host.
    device_choices: [u64; 2],
}

impl<B, A, P, Q, O> Engine<B, A, P, Q, O>
where
    B: Backend + BestTokens + ReadBack,
    A: Drive<B>,
    CheckpointOf<B, A>: Clone,
    P: Pass<B>,
    for<'a> P::Lower<'a, A::Experts>: Lower<B, A::State> + Takes<A::Experts>,
    Q: Queue<B>,
    O: Observe,
{
    /// An engine for `model`, of `config`, with a conversation that begins in `state`, choosing on the host.
    #[expect(
        clippy::too_many_arguments,
        reason = "the parts of an engine, until its builder"
    )]
    pub fn new(
        backend: Arc<B>,
        model: A,
        config: A::Config,
        state: A::State,
        queue: Q,
        passes: P,
        settings: Settings,
        observe: O,
    ) -> Result<Self, SettingsError> {
        if settings.chunk == 0 {
            return Err(SettingsError::ZeroChunk);
        }
        let sequence = Sequence::new(state);
        let start = Point {
            checkpoint: sequence.checkpoint(),
            tokens: Vec::new(),
            held: Held::Nothing,
            guess: None,
            bound: false,
            chosen: None,
            scores: None,
        };
        Ok(Self {
            backend,
            model,
            config,
            queue,
            passes,
            settings,
            observe,
            on: OnHost,
            sequence,
            start,
            tokens: Vec::new(),
            held: Held::Nothing,
            guess: None,
            bound: false,
            choice: Choice::greedy(),
            chosen: None,
            scores: None,
            mark: None,
            points: Vec::new(),
            clock: 0,
            pending: None,
            round_start: None,
            device_choices: [0; 2],
        })
    }
}

impl<B, A, P, Q, O, C> Engine<B, A, P, Q, O, C>
where
    B: Backend + BestTokens + ReadBack,
    A: Drive<B>,
    CheckpointOf<B, A>: Clone,
    P: Pass<B>,
    for<'a> P::Lower<'a, A::Experts>: Lower<B, A::State> + Takes<A::Experts>,
    Q: Queue<B>,
    O: Observe,
    C: ChoosingOn<B>,
{
    /// The same engine, choosing on the device by `on` where it can.
    pub fn choosing<D: ChoosingOn<B>>(self, on: D) -> Engine<B, A, P, Q, O, D> {
        Engine {
            backend: self.backend,
            model: self.model,
            config: self.config,
            queue: self.queue,
            passes: self.passes,
            settings: self.settings,
            observe: self.observe,
            on,
            sequence: self.sequence,
            start: self.start,
            tokens: self.tokens,
            held: self.held,
            guess: self.guess,
            bound: self.bound,
            choice: self.choice,
            chosen: self.chosen,
            scores: self.scores,
            mark: self.mark,
            points: self.points,
            clock: self.clock,
            pending: self.pending,
            round_start: self.round_start,
            device_choices: self.device_choices,
        }
    }

    /// The fault record shared with this engine's outstanding work.
    pub fn health(&self) -> &Health {
        self.sequence.faults().health()
    }

    /// Reap before the last health check. A retired completion publishes its fault
    /// before it can make the sequence available to this operation.
    fn mutate<T>(&mut self, run: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        let busy = self.sequence.is_busy();
        self.health().check()?;
        if busy {
            return Err(Error::Busy);
        }

        let result = run(self);
        self.sequence.faults().observe(result)
    }

    /// The model.
    pub const fn model(&self) -> &A {
        &self.model
    }

    /// The backend it runs on.
    pub fn backend(&self) -> &B {
        &self.backend
    }

    /// The passes that rewrite its steps.
    pub const fn passes(&self) -> &P {
        &self.passes
    }

    /// The tokens read so far: those of a point that waits to be gone back to, if one does.
    pub fn tokens(&self) -> &[u32] {
        self.pending
            .as_ref()
            .map_or(&self.tokens, |point| &point.tokens)
    }

    /// What is held after them.
    pub fn held(&self) -> Held {
        self.pending.as_ref().map_or(self.held, |point| point.held)
    }

    /// The model's own guess of the token after the held one, which the next round checks, if it made one.
    pub fn guess(&self) -> Option<u32> {
        self.pending
            .as_ref()
            .map_or(self.guess, |point| point.guess)
    }

    /// How many picks the device's choice gave, and how many of them it left to the host, which chose them from their rows.
    pub const fn device_choices(&self) -> [u64; 2] {
        self.device_choices
    }

    /// The tokens that end a reply.
    pub fn ends(&self) -> &[u32] {
        self.settings.ends_for(self.model.ends())
    }

    /// Brings the conversation to `tokens`, choosing greedily: [`TokenEngine::read`] with today's greedy chooser.
    pub fn read(&mut self, tokens: &[u32]) -> Result<Read> {
        self.mutate(|engine| {
            engine.choice = Choice::greedy();
            engine.read_tokens(tokens, None)
        })
    }

    /// Goes back to the longest saved point that `tokens` start with, or stays where it is if that is as long, and reads the rest. A
    /// pick that ended a prompt and wasn't returned is kept if `tokens` are that prompt and it fits the current choice, chosen again
    /// if it doesn't, and dropped if `tokens` go on; a returned pick is read with the tokens after it, if they go on with it. Once
    /// `stop` is set, it stops after the chunk in flight.
    fn read_tokens(&mut self, tokens: &[u32], stop: Option<&AtomicBool>) -> Result<Read> {
        self.go_to_pending()?;
        let here = fits(tokens, (&self.tokens, self.held, self.bound)).then_some(self.tokens.len());
        let best = (self.points.iter().enumerate())
            .filter(|(_, saved)| {
                fits(
                    tokens,
                    (&saved.point.tokens, saved.point.held, saved.point.bound),
                )
            })
            .max_by_key(|(_, saved)| saved.point.tokens.len())
            .map(|(at, saved)| (at, saved.point.tokens.len()));
        // The last round's start, if nothing nearer fits: a pick it decided and the caller dropped is read again, not the reply.
        let round = (self.round_start.as_ref())
            .filter(|point| fits(tokens, (&point.tokens, point.held, point.bound)))
            .map(|point| point.tokens.len());
        let nearest = best.map_or(0, |(_, len)| len).max(here.unwrap_or(0));
        if let Some(len) = round.filter(|&len| len > nearest || (here.is_none() && best.is_none()))
            && let Some(point) = self.round_start.take()
        {
            self.go_to(point)?;
            let rest = &tokens[len..];
            if !rest.is_empty() && !self.append(rest, stop)? {
                return Ok(self.stopped(len));
            }
            let again = self.fit_held()?;
            return Ok(Read {
                reused: len - again,
                read: rest.len() + again,
                again,
                stopped: false,
            });
        }
        match (here, best) {
            (Some(here), Some((_, len))) if len <= here => {}
            (_, Some((at, _))) => {
                self.clock += 1;
                self.points[at].used = self.clock;
                self.go_to(self.points[at].point.clone())?;
            }
            (Some(_), None) => {}
            (None, None) => self.go_to(self.start.clone())?,
        }
        let reused = self.tokens.len();
        let rest = &tokens[reused..];
        if !rest.is_empty() && !self.append(rest, stop)? {
            return Ok(self.stopped(reused));
        }
        let again = self.fit_held()?;
        Ok(Read {
            reused: reused - again,
            read: rest.len() + again,
            again,
            stopped: false,
        })
    }

    /// A read that went on from `reused` tokens and stopped where it is.
    const fn stopped(&self, reused: usize) -> Read {
        Read {
            reused,
            read: self.tokens.len() - reused,
            again: 0,
            stopped: true,
        }
    }

    /// Makes a held pick that wasn't returned one the current choice would make: kept if it was chosen the same way (the same
    /// chooser and limit; with log probabilities, if they are asked for); else chosen again from the kept raw scores, if there are
    /// any and no model state is bound to the old pick; else by going back to the nearest point before the last token read (a saved
    /// one, the last round's start, or the start) and reading the rest again with scoring. Returns how many tokens were read again.
    fn fit_held(&mut self) -> Result<usize> {
        if !matches!(self.held, Held::Ready(_)) {
            return Ok(0);
        }
        let same = self.chosen.as_ref().is_some_and(|chosen| {
            chosen.choice == self.choice
                && (self.choice.chooser.logprobs.is_none() || chosen.logprobs.is_some())
        });
        if same {
            return Ok(0);
        }
        if let Some(scores) = self.scores.clone()
            && !self.bound
        {
            let pick = self.picking(&[]).pick(Some(&scores))?;
            self.hold(pick);
            return Ok(0);
        }
        let here = self.checkpoint();
        let target = &here.tokens;
        let before = target.len().saturating_sub(1);
        let eligible = |point: &&Point<CheckpointOf<B, A>>| {
            point.tokens.len() <= before && fits(target, (&point.tokens, point.held, point.bound))
        };
        let point = (self.points.iter().map(|saved| &saved.point))
            .chain(self.round_start.as_ref())
            .filter(eligible)
            .max_by_key(|point| point.tokens.len())
            .map_or_else(|| self.start.clone(), Clone::clone);
        self.go_to(point)?;
        let rest = &target[self.tokens.len()..];
        if let Err(error) = self.append(rest, None) {
            return Err(self.rollback_after(here, error));
        }
        Ok(rest.len())
    }

    /// Holds `pick`, chosen now with the current choice, as the pick after the tokens read.
    fn hold(&mut self, pick: Pick) {
        self.held = Held::Ready(pick.token);
        self.chosen = Some(Chosen {
            choice: self.choice.clone(),
            logprobs: pick.logprobs,
        });
    }

    /// How the next pick is chosen: with the current choice, after the tokens read and `then`.
    /// The reply's own ids are those of the tokens read and `then` from the chooser's reply boundary on.
    /// Only penalties count the reply's ids, so only they read them.
    fn picking(&self, then: &[u32]) -> Picking {
        let total = self.tokens.len() + then.len();
        let counts = if self.choice.chooser.penalties == Penalties::NONE {
            Vec::new()
        } else {
            let from = self.choice.chooser.reply_from.min(total);
            let (read, pending) = (
                from.min(self.tokens.len()),
                from.saturating_sub(self.tokens.len()),
            );
            let reply: Vec<u32> = (self.tokens[read..].iter())
                .chain(&then[pending..])
                .copied()
                .collect();
            counts(&reply)
        };
        Picking {
            choice: self.choice.clone(),
            position: total as u64,
            counts,
            width: self.model.scores().1,
        }
    }

    /// Reads `tokens` after what is read, and holds the pick after them. A mark inside them saves a point there too, with nothing
    /// held, in the same read.
    fn append(&mut self, tokens: &[u32], stop: Option<&AtomicBool>) -> Result<bool> {
        let start = self.tokens.len();
        let end = start + tokens.len();
        let tokens = match self.mark.take().filter(|&mark| mark > start && mark < end) {
            Some(mark) => {
                let (head, rest) = tokens.split_at(mark - start);
                self.prefill(head, false, stop)?;
                if self.tokens.len() < mark {
                    return Ok(false);
                }
                self.save();
                rest
            }
            None => tokens,
        };
        let pick = self.prefill(tokens, true, stop)?;
        if self.tokens.len() < end {
            return Ok(false);
        }
        self.hold(pick.ok_or_else(|| Error::contract(StepError::MissingPromptPick))?);
        self.save();
        Ok(true)
    }

    /// Reads `tokens` in chunks, scoring the last if `scored`, and returns its pick, which is checked before the chunk is published:
    /// the device's or the host's best where the choice is plain greedy, else the current choice's from the last row's raw scores,
    /// which are kept. Once a chunk is published, nothing is held. Once `stop` is set, no further chunk starts.
    fn prefill(
        &mut self,
        tokens: &[u32],
        scored: bool,
        stop: Option<&AtomicBool>,
    ) -> Result<Option<Pick>> {
        let mut pick = None;
        let chunks = tokens.chunks(self.settings.chunk);
        let count = chunks.len();
        for (n, chunk) in chunks.enumerate() {
            if stop.is_some_and(|stop| stop.load(atomic::Ordering::Relaxed)) {
                break;
            }
            let last = scored && n + 1 == count;
            let (scoring, need) = if last {
                (Scored::Last, Need::Last)
            } else {
                (Scored::Nothing, Need::Nothing)
            };
            let shape = StepShape::Prefill {
                tokens: chunk.len(),
            };
            let picking = (last && !self.choice.on_device()).then(|| self.picking(chunk));
            let ran = self.submit(chunk, shape, scoring, need, None, picking.as_ref())?;
            if last {
                let chosen = match &picking {
                    None => Pick {
                        token: valid(ran.picks.last().copied())?,
                        logprobs: None,
                    },
                    Some(picking) => picking.resolve(ran.device, ran.last.as_deref())?,
                };
                pick = Some(chosen);
            }
            let kept_scores = ran.last;
            if self.finish(ran.submitted, chunk.len())? == Commit::Replay {
                return Err(Error::integrity(StepError::UnexpectedReplay));
            }
            self.tokens.extend_from_slice(chunk);
            self.held = Held::Nothing;
            // A prompt's last row waits for the token after it, and guesses nothing; no round is gone back to past it.
            (self.guess, self.bound, self.round_start) = (None, false, None);
            self.scores = kept_scores.map(Arc::from);
        }
        Ok(pick)
    }

    /// One token, chosen greedily: [`TokenEngine::decode`] with today's greedy chooser.
    pub fn decode(&mut self) -> Result<u32> {
        self.mutate(|engine| {
            engine.choice = Choice::greedy();
            engine.next().map(|pick| pick.token)
        })
    }

    /// One token: a pick that is held and wasn't returned, made to fit the current choice; else the next, which it holds. With a
    /// model that guesses and a choice that allows it, a round checks its guess too: a right one gives two picks, the first returned
    /// now and the second held for the next call.
    fn next(&mut self) -> Result<Pick> {
        self.go_to_pending()?;
        match self.held {
            Held::Ready(_) => {
                self.fit_held()?;
                let Held::Ready(token) = self.held else {
                    return Err(Error::contract(StepError::MissingHeldPick));
                };
                self.held = Held::Returned(token);
                Ok(Pick {
                    token,
                    logprobs: self.chosen.take().and_then(|chosen| chosen.logprobs),
                })
            }
            Held::Returned(token) => {
                self.not_ended(token)?;
                // The guess is replaced only once a round is published.
                let draft: Vec<u32> = if self.choice.guesses() {
                    self.guess.into_iter().collect()
                } else {
                    Vec::new()
                };
                let (kept, logprobs) = self.round(token, &draft)?;
                if let [first, .., last] = kept[..] {
                    self.held = Held::Ready(last);
                    self.chosen = Some(Chosen {
                        choice: self.choice.clone(),
                        logprobs: None,
                    });
                    return Ok(Pick {
                        token: first,
                        logprobs: None,
                    });
                }
                let token = kept
                    .first()
                    .copied()
                    .ok_or_else(|| Error::contract(StepError::MissingRoundPick))?;
                Ok(Pick { token, logprobs })
            }
            Held::Nothing => Err(Error::request(RequestError::DecodeBeforeRead)),
        }
    }

    /// Checks a given draft after the held token: returns the part the model agrees with and its pick after that, or up to an end
    /// token; holds the last. A pick after a prompt that wasn't returned comes first. Greedy only.
    pub fn check(&mut self, draft: &[u32]) -> Result<Vec<u32>> {
        self.mutate(|engine| engine.check_draft(draft))
    }

    /// Checks a draft after admission to the sequence.
    fn check_draft(&mut self, draft: &[u32]) -> Result<Vec<u32>> {
        self.go_to_pending()?;
        self.choice = Choice::greedy();
        self.fit_held()?;
        let (mut out, held) = match self.held {
            Held::Ready(pick) => (vec![pick], pick),
            Held::Returned(token) => (Vec::new(), token),
            Held::Nothing => {
                return Err(Error::request(RequestError::CheckBeforeRead));
            }
        };
        if draft.is_empty() || self.ends().contains(&held) {
            if out.is_empty() {
                out.push(self.next()?.token);
            } else {
                self.held = Held::Returned(held);
            }
            return Ok(out);
        }
        // A given draft is checked in place of the model's own guess, which a published round replaces.
        out.extend(self.round(held, draft)?.0);
        Ok(out)
    }

    /// A round: checks `draft` after `held`, and returns the part the model agrees with and its pick after that, or up to an end
    /// token, with the pick's log probabilities if asked for; holds the last as returned. With a model that guesses, it decides in
    /// the step and keeps the model's next guess. A choice other than plain greedy checks no draft and picks from the row's scores.
    fn round(&mut self, held: u32, draft: &[u32]) -> Result<(Vec<u32>, Option<Logprobs>)> {
        let rows: Vec<u32> = std::iter::once(held).chain(draft.iter().copied()).collect();
        // Where the round began, to go back to if it can't be published: only a round of several rows may keep fewer.
        let before = (rows.len() > 1).then(|| self.checkpoint());
        let shape = match draft.len() {
            0 => StepShape::Decode { sequences: 1 },
            drafts => StepShape::Verify { draft: drafts },
        };
        let picking = (!self.choice.on_device()).then(|| self.picking(&[held]));
        let ran = self.submit(
            &rows,
            shape,
            Scored::Every,
            Need::Every,
            Some(draft),
            picking.as_ref(),
        )?;
        // Decided in the step, with the model's guess; or now, from the picks or with the choice.
        let bound = ran.decided.is_some();
        let mut logprobs = ran.chosen.and_then(|pick| pick.logprobs);
        let (read, kept) = match (ran.decided, &picking) {
            (Some(decided), _) => decided,
            (None, None) => decision(draft, &ran.picks, self.ends())?,
            (None, Some(picking)) => {
                let pick = picking.resolve(ran.device, ran.last.as_deref())?;
                logprobs = pick.logprobs;
                (1, vec![pick.token])
            }
        };
        if self.finish(ran.submitted, read)? == Commit::Replay {
            let before = before.ok_or_else(|| Error::integrity(StepError::UnexpectedReplay))?;
            self.rollback(before.clone())?;
            if let Err(error) = self.prefill(&rows[..read], false, None) {
                return Err(self.rollback_after(before, error));
            }
        } else {
            self.scores = None;
            self.tokens.extend_from_slice(&rows[..read]);
            (self.guess, self.bound) = (ran.guess, bound);
            if before.is_some() {
                self.round_start = before;
            }
        }
        self.held = Held::Returned(*kept.last().unwrap_or(&held));
        Ok((kept, logprobs))
    }

    fn not_ended(&self, token: u32) -> Result<()> {
        if self.ends().contains(&token) {
            return Err(Error::request(RequestError::ReplyEnded));
        }
        Ok(())
    }

    /// Plans, stages, encodes and submits a step of `tokens`, and returns the picks of its scored rows once its work has completed.
    /// With a model that guesses, a step of a round (`drafts`, checked after its first token) decides in the step what it keeps, and
    /// the model's guess after it is read.
    fn submit(
        &mut self,
        tokens: &[u32],
        shape: StepShape,
        scored: Scored,
        need: Need,
        drafts: Option<&[u32]>,
        choosing: Option<&Picking>,
    ) -> Result<Ran<B, A>> {
        self.observe.begun(shape, tokens.len());
        let (plan, planned) = self.plan(shape, scored)?;
        let picking = planned.picking;
        let mut values = Bindings::new(&plan);
        let upload = |tokens: &[u32]| load::u32s(&*self.backend, tokens);
        let input =
            (self.model.input(&plan)).ok_or_else(|| Error::contract(StepError::MissingInput))?;
        values.bind(input, Bound::Buffer(upload(tokens)?))?;
        let (head, kept) = self.read_values(&plan, planned, need);
        for value in head.into_iter().chain(kept) {
            values.keep(value);
        }
        let (decide, guess) = self.drafting(&plan, (picking, head), tokens, &mut values)?;
        let (cuts, landings) = self.cuts(&plan, decide.map(|(stage, ..)| stage))?;
        let mut step = Step::new(&self.queue);
        if matches!(shape, StepShape::Verify { .. }) {
            step.stage_checked(&mut self.sequence, tokens.len())?;
        } else {
            step.stage(&mut self.sequence, tokens.len())?;
        }
        // The stages where the host takes part, in order: the model's landings, and the decision.
        let mut lands = landing_stages(&cuts);
        let mut landings = landings.iter();
        let (read, picker) = self.readers(picking, kept);
        let choices = self.choices(choosing);
        let (model, ends) = (&self.model, self.ends());
        let state = self.sequence.state();
        let mut decided = None;
        let mut chosen = None;
        let mut decided_device = None;
        let lowerers = (
            Arch(model),
            pass::lowerer::<B, A, P>(&self.passes, model),
            picker,
            choices,
        );
        let members = [&self.sequence];
        step.encode_segmented(
            &self.queue,
            &plan,
            &lowerers,
            &mut values,
            &members,
            &cuts,
            |at, values| match (lands.next(), decide) {
                (Some(at_stage), Some((decision_at, after, head))) if at_stage == decision_at => {
                    at.wait()?;
                    // A choice other than plain greedy checks no draft: its pick is the round's only token.
                    let picks = Picking::decide(
                        choosing,
                        &read,
                        (values, head),
                        (&mut chosen, &mut decided_device),
                    )?;
                    let (kept, returned) = decision(drafts.unwrap_or(&[]), &picks, ends)?;
                    let next = *returned
                        .last()
                        .ok_or_else(|| Error::contract(StepError::MissingRoundPick))?;
                    let after_rows = model.decided_after(state, tokens, kept, next)?;
                    values.bind(after, Bound::Buffer(upload(&after_rows)?))?;
                    decided = Some((kept, returned));
                    Ok(())
                }
                (Some(at_stage), _) => {
                    let landing = landings.next().ok_or_else(|| {
                        Error::contract(StepError::MissingLanding { stage: at_stage })
                    })?;
                    model.land(at, landing, values)
                }
                (None, _) => Err(Error::contract(StepError::UnexpectedBoundary)),
            },
        )?;
        let submitted = step.submit(&self.queue)?;
        self.observe.submitted();
        for done in submitted.completions() {
            done.wait_host()?;
        }
        // Read at the cut if the step decided there; the last row's raw scores too, where the host has them.
        // A forced id without log probabilities reads nothing.
        let got = match (head, &decided) {
            (Some(head), None) if self.choice.bare().is_none() => {
                read.result(&values, head, need)?
            }
            _ => Got::decided(decided_device),
        };
        let guess = guess
            .map(|guess| read.guess(&values, guess))
            .transpose()?
            .flatten();
        drop(lowerers);
        self.count_choice(got.device);
        Ok(Ran {
            picks: got.picks,
            last: got.last,
            decided,
            chosen,
            device: got.device,
            guess,
            submitted,
        })
    }

    /// How many times a step of `shape`, scoring `scored`, waits for the host: the model's landings, and the decision of a check that
    /// the host decides, as the model and the passes plan them.
    pub fn landings(&self, shape: StepShape, scored: Scored) -> Result<usize> {
        let (plan, planned) = self.plan(shape, scored)?;
        let decide = match self.model.draft(&plan, planned.picking) {
            Some(Draft::Decided { stage, .. }) => Some(stage),
            _ => None,
        };
        let (cuts, _) = self.cuts(&plan, decide)?;
        Ok(landing_stages(&cuts).count())
    }

    /// What the caller of a step of `plan` reads, if it reads anything: the model's result, or the device's choice where it chooses,
    /// with the trunk's scores, kept for a row the device hands back.
    fn read_values(
        &self,
        plan: &StepPlan<B>,
        planned: Planned,
        need: Need,
    ) -> (Option<ValueId>, Option<ValueId>) {
        match (need, planned.chose) {
            (Need::Nothing, _) => (None, None),
            (_, Some((chose, trunk))) => (Some(chose), Some(trunk)),
            (_, None) => (self.model.result(plan, planned.picking), None),
        }
    }

    /// What reads a step's results, and the lowerer of its best tokens, for a plan that picks if `picking`, with the trunk's scores
    /// `kept` where the device chooses.
    fn readers(&self, picking: bool, kept: Option<ValueId>) -> (Reader<'_, B>, Picker<'_, B>) {
        let (dtype, width) = self.model.scores();
        let read = Reader {
            backend: &*self.backend,
            picking,
            dtype,
            width,
            scores: kept,
        };
        let picker = Picker {
            backend: &*self.backend,
            dtype,
            width,
        };
        (read, picker)
    }

    /// Counts what the device's choice gave, if it chose.
    fn count_choice(&mut self, device: Option<Outcome>) {
        if let Some(outcome) = device {
            self.device_choices[0] += 1;
            self.device_choices[1] += u64::from(outcome == Outcome::OnHost);
        }
    }

    /// The lowerer of the device's choice in a step that picks with `choosing`.
    fn choices<'a>(&'a self, choosing: Option<&'a Picking>) -> Choices<'a, B, C> {
        let (dtype, width) = self.model.scores();
        Choices {
            backend: &*self.backend,
            on: &self.on,
            dtype,
            width,
            choosing: choosing.map(|picking| Choosing {
                chooser: &picking.choice.chooser,
                position: picking.position,
                counts: &picking.counts,
            }),
        }
    }

    /// Where `plan` is cut: the model's cuts, and a landing at stage `decide` for the host's decision, if there is one.
    fn cuts(
        &self,
        plan: &StepPlan<B>,
        decide: Option<usize>,
    ) -> Result<(Vec<Cut>, Vec<A::Landing>)> {
        let (mut cuts, landings) = self.model.cuts(plan);
        check_landings(&cuts, landings.len()).map_err(Error::contract)?;
        if let Some(stage) = decide {
            cuts.push(Cut::Land(stage));
            cuts.sort_by_key(|cut| cut.stage());
        }
        Ok((cuts, landings))
    }

    /// The plan of a step of `shape`, scoring as `scored` asks where the model can, rewritten by the passes, with the device's choice
    /// after the trunk's scores where it chooses; and how the device picks.
    fn plan(&self, shape: StepShape, asked: Scored) -> Result<(StepPlan<B>, Planned)> {
        let scoring = self.model.scoring();
        let scored = if scoring.last_only {
            asked
        } else {
            Scored::Every
        };
        let (dtype, width) = self.model.scores();
        // Chosen where the caller reads a pick, though a model that can't score some rows alone scores them all.
        let choosing = asked != Scored::Nothing
            && self.choice.chosen_on_device()
            && (self.on).chooses(&*self.backend, &self.choice.chooser, dtype, width);
        let picking = self.settings.picks_on_device
            && scoring.picks
            && (self.choice.device_picks() || choosing);
        let mut cx = PlanCtx::new(&*self.backend)
            .scoring(scored)
            .picking(picking);
        let mut plan = A::plan(&self.config, shape, &mut cx)?;
        self.passes.run(&mut plan)?;
        let chose = if choosing {
            let trunk = self.model.result(&plan, false);
            trunk.and_then(|trunk| insert_choice(&mut plan, trunk).map(|chose| (chose, trunk)))
        } else {
            None
        };
        Ok((plan, Planned { picking, chose }))
    }

    /// The model's own guessing in `plan`: the tokens after its rows, bound now if they are known; else where the step decides, the
    /// value they are bound to there, and the head it reads (`head`), and the guess to read after it.
    #[expect(clippy::type_complexity, reason = "what a step's decision needs")]
    fn drafting(
        &self,
        plan: &StepPlan<B>,
        (picking, head): (bool, Option<ValueId>),
        tokens: &[u32],
        values: &mut Bindings<B>,
    ) -> Result<(Option<(usize, ValueId, ValueId)>, Option<ValueId>)> {
        match self.model.draft(plan, picking) {
            Some(Draft::Known { after }) => {
                let known = self.model.known_after(self.sequence.state(), tokens)?;
                values.bind(after, Bound::Buffer(load::u32s(&*self.backend, &known)?))?;
                Ok((None, None))
            }
            Some(Draft::Decided {
                stage,
                after,
                guess,
            }) => {
                let head = head.ok_or_else(|| Error::contract(StepError::MissingHead))?;
                values.keep(guess);
                Ok((Some((stage, after, head)), Some(guess)))
            }
            None => Ok((None, None)),
        }
    }

    /// Publishes a submitted step, keeping its first `kept` tokens.
    fn finish(&mut self, submitted: Submitted<A::State, B>, kept: usize) -> Result<Commit> {
        let commits = submitted.finish(&mut [&mut self.sequence], &[kept])?;
        self.observe.finished(kept);
        published(&commits)
    }

    /// The current point of the conversation.
    pub fn checkpoint(&self) -> Point<CheckpointOf<B, A>> {
        if let Some(point) = &self.pending {
            return point.clone();
        }
        Point {
            checkpoint: self.sequence.checkpoint(),
            tokens: self.tokens.clone(),
            held: self.held,
            guess: self.guess,
            bound: self.bound,
            chosen: self.chosen.clone(),
            scores: self.scores.clone(),
        }
    }

    /// Restores a caller's point or returns it intact. Only internal rollback can be deferred.
    pub fn restore(
        &mut self,
        point: Point<CheckpointOf<B, A>>,
    ) -> Result<(), PointError<CheckpointOf<B, A>>> {
        let busy = self.sequence.is_busy();
        if let Some(cause) = self.health().fault() {
            return Err(PointError::Faulted {
                cause: Arc::clone(cause),
                point: Box::new(point),
            });
        }
        if busy {
            return Err(PointError::Busy(Box::new(point)));
        }

        self.apply(point).map_err(|error| match error {
            RestoreError::Busy(point) => PointError::Busy(point),
            RestoreError::Incompatible(point) => PointError::Incompatible(point),
        })?;
        self.pending = None;
        Ok(())
    }

    /// An engine-owned saved point must fit the current sequence.
    fn go_to(&mut self, point: Point<CheckpointOf<B, A>>) -> Result<()> {
        self.apply(point).map_err(|error| match error {
            RestoreError::Busy(_) => Error::Busy,
            RestoreError::Incompatible(_) => Error::contract(StepError::IncompatibleCheckpoint),
        })
    }

    /// Commit scheduler state only after the sequence accepts the checkpoint.
    fn apply(&mut self, mut point: Point<CheckpointOf<B, A>>) -> Result<(), ApplyError<B, A>> {
        match self.sequence.restore(point.checkpoint) {
            Ok(()) => {}
            Err(RestoreError::Busy(checkpoint)) => {
                point.checkpoint = checkpoint;
                return Err(RestoreError::Busy(Box::new(point)));
            }
            Err(RestoreError::Incompatible(checkpoint)) => {
                point.checkpoint = checkpoint;
                return Err(RestoreError::Incompatible(Box::new(point)));
            }
        }
        self.tokens = point.tokens;
        self.held = point.held;
        (self.guess, self.bound) = (point.guess, point.bound);
        (self.chosen, self.scores) = (point.chosen, point.scores);
        // Another branch: the last round's start belongs to the one left.
        self.round_start = None;
        Ok(())
    }

    /// Keeps the current point, for later requests that start the same: a start that the caller marks, such as its instructions.
    pub fn mark(&mut self) -> Result<()> {
        // Saving reads the logical checkpoint, even during pending rollback.
        self.health().check()?;
        self.save();
        Ok(())
    }

    fn save(&mut self) {
        if self.settings.points == 0 {
            return;
        }
        self.clock += 1;
        let point = self.checkpoint();
        let same =
            |saved: &Saved<_>| saved.point.tokens == point.tokens && saved.point.held == point.held;
        self.points.retain(|saved| !same(saved));
        self.points.push(Saved {
            point,
            used: self.clock,
        });
        while self.points.len() > self.settings.points {
            let oldest = (self.points.iter().enumerate())
                .min_by_key(|(_, saved)| saved.used)
                .map(|(at, _)| at);
            if let Some(at) = oldest {
                self.points.remove(at);
            }
        }
    }

    /// Starts a new conversation. Saved points stay.
    pub fn reset(&mut self) -> Result<()> {
        self.mutate(|engine| {
            engine.go_to(engine.start.clone())?;
            (engine.pending, engine.round_start) = (None, None);
            Ok(())
        })
    }

    /// Preserve the step failure even if the rollback itself faults.
    fn rollback_after(&mut self, point: Point<CheckpointOf<B, A>>, error: Error) -> Error {
        match self.rollback(point) {
            Ok(()) => error,
            Err(rollback) => error.followed_by(rollback),
        }
    }

    /// Only busy work can defer rollback. An incompatible rollback leaves
    /// the published state and the conversation out of agreement.
    fn rollback(&mut self, point: Point<CheckpointOf<B, A>>) -> Result<()> {
        match self.apply(point) {
            Ok(()) => Ok(()),
            Err(RestoreError::Busy(point)) => {
                self.pending = Some(*point);
                Err(Error::Busy)
            }
            Err(RestoreError::Incompatible(_)) => {
                Err(Error::integrity(StepError::IncompatibleCheckpoint))
            }
        }
    }

    /// Completes a deferred rollback before the next inference.
    fn go_to_pending(&mut self) -> Result<()> {
        match self.pending.take() {
            Some(point) => self.rollback(point),
            None => Ok(()),
        }
    }
}

/// The stages that require a host callback, in execution order.
fn landing_stages(cuts: &[Cut]) -> impl Iterator<Item = usize> {
    cuts.iter().filter_map(|cut| match cut {
        Cut::Land(stage) => Some(*stage),
        Cut::Submit(_) => None,
    })
}

/// Check model landings before staging work or adding the scheduler's own cut.
fn check_landings(cuts: &[Cut], available: usize) -> Result<(), StepError> {
    match landing_stages(cuts).nth(available) {
        Some(stage) => Err(StepError::MissingLanding { stage }),
        None => Ok(()),
    }
}

/// After publication, an unexpected result leaves the sequence's position uncertain.
fn published(commits: &[Commit]) -> Result<Commit> {
    match commits {
        [commit] => Ok(*commit),
        _ => Err(Error::integrity(StepError::CommitCount(commits.len()))),
    }
}

/// What a step's caller reads of its results.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Need {
    Nothing,
    Last,
    Every,
}

/// How a step's device picks: whether its plan picks each row's best token, and, where it chooses, its choice and the trunk's
/// scores that it reads.
#[derive(Clone, Copy, Debug)]
struct Planned {
    picking: bool,
    chose: Option<(ValueId, ValueId)>,
}

/// What a step gives the host: the picks of its rows, the last row's raw scores if the host has them, and what the device's choice
/// gave, where it chose.
struct Got {
    picks: Vec<u32>,
    last: Option<Vec<f32>>,
    device: Option<Outcome>,
}

impl Got {
    /// What a step that decided at its landing gives: nothing more to read, and what the device's choice gave there.
    const fn decided(device: Option<Outcome>) -> Self {
        Self {
            picks: Vec::new(),
            last: None,
            device,
        }
    }
}

/// Inserts the device's choice of `scores`' last row right after the stage that writes them, and returns what it writes.
fn insert_choice<B: Backend>(plan: &mut StepPlan<B>, scores: ValueId) -> Option<ValueId> {
    let at = plan.producer(scores)?;
    let (lane, origin) = (plan.stages()[at].lane, plan.stages()[at].origin);
    let chose = plan.value(ValueKind::Tokens);
    let stage = Stage::new(
        Block::Choose,
        lane,
        vec![scores],
        vec![chose],
        Vec::new(),
        origin,
    );
    plan.stages_mut().insert(at + 1, stage);
    Some(chose)
}

/// What a round keeps of `drafts`, checked after its first token, from the picks of its rows: how many rows are read, and the tokens
/// returned (the drafts the model agrees with, and its pick after them; or those up to an end token, whose pick after isn't used).
fn decision(drafts: &[u32], picks: &[u32], ends: &[u32]) -> Result<(usize, Vec<u32>)> {
    let right = drafts.iter().zip(picks).take_while(|(d, p)| d == p).count();
    let mut kept = drafts[..right].to_vec();
    match kept.iter().position(|t| ends.contains(t)) {
        Some(end) => kept.truncate(end + 1),
        None => kept.push(valid(picks.get(right).copied())?),
    }
    Ok((kept.len(), kept))
}

/// Reads a step's picks: the ids the device picked, or the best of each row of scores.
struct Reader<'a, B> {
    backend: &'a B,
    picking: bool,
    dtype: DType,
    width: usize,
    /// The trunk's scores, kept where the device chooses, for a row it leaves to the host.
    scores: Option<ValueId>,
}

impl<B: ReadBack> Reader<'_, B> {
    /// The model's guess in `value`; a guess of scores that aren't numbers is no guess, and the next round decodes plainly.
    fn guess(&self, values: &Bindings<B>, value: ValueId) -> Result<Option<u32>> {
        let guess = self.rows(values, value, Need::Last)?.last().copied();
        Ok(guess.filter(|&guess| guess != NOT_A_NUMBER))
    }

    /// A step's result in `value`: the picks of its rows, as `need` says, and the last row's raw scores if the host has them; or,
    /// where the device chose, what its choice gave, and the last row's raw scores if it left the row to the host.
    fn result(&self, values: &Bindings<B>, value: ValueId, need: Need) -> Result<Got> {
        let Some(trunk) = self.scores else {
            let (picks, last) = self.rows_and_last(values, value, need)?;
            return Ok(Got {
                picks,
                last,
                device: None,
            });
        };
        let words = words(&self.backend.read_back(values.buffer(value)?)?);
        let words: [u32; 2] = (words.try_into())
            .map_err(|words: Vec<u32>| Error::contract(StepError::ChoiceWords(words.len())))?;
        let chosen = Outcome::from_words(words)?;
        let last = match chosen {
            Outcome::OnHost => {
                let bytes = self.backend.read_back(values.buffer(trunk)?)?;
                let size = self.width * self.dtype.size_bytes();
                Some(self::scores(
                    &bytes[bytes.len().saturating_sub(size)..],
                    self.dtype,
                )?)
            }
            Outcome::Pick(_) | Outcome::NotNumbers | Outcome::NothingLeft => None,
        };
        Ok(Got {
            picks: Vec::new(),
            last,
            device: Some(chosen),
        })
    }

    /// The picks of `value`'s rows, as `need` says, and the last row's raw scores if the host has them (when it picks).
    fn rows_and_last(
        &self,
        values: &Bindings<B>,
        value: ValueId,
        need: Need,
    ) -> Result<(Vec<u32>, Option<Vec<f32>>)> {
        if self.picking {
            return Ok((self.rows(values, value, need)?, None));
        }
        let bytes = self.backend.read_back(values.buffer(value)?)?;
        let size = self.width * self.dtype.size_bytes();
        let bytes = match need {
            Need::Last if size > 0 => &bytes[bytes.len().saturating_sub(size)..],
            _ => &bytes[..],
        };
        let picks = picks(bytes, self.dtype, self.width)?;
        let last = scores(&bytes[bytes.len().saturating_sub(size)..], self.dtype)?;
        Ok((picks, Some(last)))
    }

    /// The picks of `value`'s rows, as `need` says.
    fn rows(&self, values: &Bindings<B>, value: ValueId, need: Need) -> Result<Vec<u32>> {
        let bytes = self.backend.read_back(values.buffer(value)?)?;
        let size = if self.picking {
            4
        } else {
            self.width * self.dtype.size_bytes()
        };
        // Of a chunk scored at every row, only the last is needed.
        let bytes = match need {
            Need::Last if size > 0 => &bytes[bytes.len().saturating_sub(size)..],
            _ => &bytes[..],
        };
        if self.picking {
            Ok(words(bytes))
        } else {
            picks(bytes, self.dtype, self.width)
        }
    }
}

/// A pick that a decision uses: there, and of scores that are numbers.
fn valid(pick: Option<u32>) -> Result<u32> {
    match pick {
        Some(NOT_A_NUMBER) => Err(Error::contract(StepError::NotNumbers)),
        Some(pick) => Ok(pick),
        None => Err(Error::contract(StepError::MissingPick)),
    }
}

/// Each row's pick, from a step's little-endian `u32` picks.
fn words(bytes: &[u8]) -> Vec<u32> {
    let words = bytes.as_chunks::<4>().0.iter();
    words.map(|word| u32::from_le_bytes(*word)).collect()
}

/// A row's scores of type `dtype`, as `f32`.
fn scores(bytes: &[u8], dtype: DType) -> Result<Vec<f32>> {
    Ok(match dtype {
        DType::F32 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|v| f32::from_le_bytes(*v))
            .collect(),
        DType::BF16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|v| bf16::from_le_bytes(*v).to_f32())
            .collect(),
        DType::F16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|v| f16::from_le_bytes(*v).to_f32())
            .collect(),
        _ => return Err(Error::contract(StepError::ScoreType(dtype))),
    })
}

/// Each row's best token, from its `width` scores of type `dtype`.
fn picks(bytes: &[u8], dtype: DType, width: usize) -> Result<Vec<u32>> {
    let size = dtype.size_bytes();
    let value: fn(&[u8]) -> f32 = match dtype {
        DType::F32 => |v| f32::from_le_bytes([v[0], v[1], v[2], v[3]]),
        DType::BF16 => |v| bf16::from_le_bytes([v[0], v[1]]).to_f32(),
        DType::F16 => |v| f16::from_le_bytes([v[0], v[1]]).to_f32(),
        _ => return Err(Error::contract(StepError::ScoreType(dtype))),
    };
    let row = width * size;
    if row == 0 || !bytes.len().is_multiple_of(row) {
        return Err(Error::contract(StepError::ScoreRows {
            bytes: bytes.len(),
            row,
        }));
    }
    let rows = bytes.chunks_exact(row);
    Ok(rows
        .map(|row| best_token(row.chunks_exact(size).map(value)))
        .collect())
}

/// Choosing with a request's settings.
impl<B, A, P, Q, O, C> TokenEngine for Engine<B, A, P, Q, O, C>
where
    B: Backend + BestTokens + ReadBack,
    A: Drive<B>,
    CheckpointOf<B, A>: Clone,
    P: Pass<B>,
    for<'a> P::Lower<'a, A::Experts>: Lower<B, A::State> + Takes<A::Experts>,
    Q: Queue<B>,
    O: Observe,
    C: ChoosingOn<B>,
{
    fn health(&self) -> &Health {
        Self::health(self)
    }

    fn read(&mut self, ids: &[u32], chooser: &Chooser, limit: &Limit) -> Result<Read> {
        TokenEngine::read_with(self, ids, chooser, limit, Reading::default())
    }

    fn read_with(
        &mut self,
        ids: &[u32],
        chooser: &Chooser,
        limit: &Limit,
        how: Reading<'_>,
    ) -> Result<Read> {
        self.mutate(|engine| {
            engine.choice = Choice {
                chooser: chooser.clone(),
                limit: limit.clone(),
            };
            engine.mark = how.mark;
            let read = engine.read_tokens(ids, how.stop);
            engine.mark = None;
            read
        })
    }

    fn decode(&mut self, chooser: &Chooser, limit: &Limit) -> Result<Pick> {
        self.mutate(|engine| {
            engine.choice = Choice {
                chooser: chooser.clone(),
                limit: limit.clone(),
            };
            engine.next()
        })
    }

    fn ends(&self) -> &[u32] {
        Self::ends(self)
    }
}

/// How a pick is chosen: the reply's chooser and this pick's limit.
#[derive(Clone, Debug, PartialEq)]
struct Choice {
    chooser: Chooser,
    limit: Limit,
}

impl Choice {
    fn greedy() -> Self {
        Self {
            chooser: Chooser::greedy(),
            limit: Limit::None,
        }
    }

    /// Whether the device's best token is the pick: plain greedy, no limit.
    fn on_device(&self) -> bool {
        self.chooser.plain_greedy() && self.limit == Limit::None
    }

    /// Whether the device may choose it, where its backend does: sampled or penalized, with no limit and no log probabilities.
    fn chosen_on_device(&self) -> bool {
        !self.chooser.plain_greedy() && self.chooser.logprobs.is_none() && self.limit == Limit::None
    }

    /// Whether no score row is needed: plain greedy, or a forced id without log probabilities.
    fn device_picks(&self) -> bool {
        self.on_device() || self.bare().is_some()
    }

    /// A forced id that needs no scores: no log probabilities are asked for.
    fn bare(&self) -> Option<u32> {
        match self.limit {
            Limit::Forced(token) if self.chooser.logprobs.is_none() => Some(token),
            _ => None,
        }
    }

    /// Whether guesses are checked: plain greedy, allowed, no limit.
    fn guesses(&self) -> bool {
        self.chooser.guesses() && self.limit == Limit::None
    }
}

/// How a held pick was chosen, and its log probabilities.
#[derive(Clone, Debug, PartialEq)]
struct Chosen {
    choice: Choice,
    logprobs: Option<Logprobs>,
}

/// A pick about to be made: its choice, the reply's distinct ids before it with their counts, and its position in the conversation.
struct Picking {
    choice: Choice,
    counts: Vec<(u32, u32)>,
    position: u64,
    /// The width of a row of scores: the vocabulary a forced id must be in.
    width: usize,
}

impl Picking {
    /// The pick: a forced id that needs no scores, bound without reading any; else chosen from `row`, the raw scores.
    fn pick(&self, row: Option<&[f32]>) -> Result<Pick> {
        if let Some(token) = self.choice.bare() {
            if token as usize >= self.width {
                return Err(Error::request(RequestError::ForcedToken {
                    token,
                    width: self.width,
                }));
            }
            return Ok(Pick {
                token,
                logprobs: None,
            });
        }
        let row = row.ok_or_else(|| Error::contract(StepError::MissingScores))?;
        choose_counted(
            row,
            &self.choice.chooser,
            &self.choice.limit,
            &self.counts,
            self.position,
        )
        .map_err(|error| match error {
            ChooseError::Forced { token, width } => {
                Error::request(RequestError::ForcedToken { token, width })
            }
            ChooseError::NotNumbers => Error::contract(StepError::NotNumbers),
            ChooseError::NothingLeft => Error::contract(StepError::NoChoice),
        })
    }

    /// The pick from what the device's choice gave, if it chose: its pick, checked, or the host's errors; else, or if it left the
    /// row to the host, chosen from `row`.
    fn resolve(&self, device: Option<Outcome>, row: Option<&[f32]>) -> Result<Pick> {
        match device {
            Some(Outcome::Pick(token)) if (token as usize) < self.width => Ok(Pick {
                token,
                logprobs: None,
            }),
            Some(Outcome::Pick(token)) => Err(Error::contract(StepError::InvalidPick {
                token,
                width: self.width,
            })),
            Some(Outcome::NotNumbers) => Err(Error::contract(StepError::NotNumbers)),
            Some(Outcome::NothingLeft) => Err(Error::contract(StepError::NoChoice)),
            Some(Outcome::OnHost) | None => self.pick(row),
        }
    }

    /// A round's picks where it decides in the step: the device's or the host's best of each row; or, with a choice other than plain
    /// greedy (which checks no draft), its pick from the row's scores or the device's choice, kept in `chosen`, with what the
    /// device's choice gave in `device`.
    fn decide<B: ReadBack>(
        choosing: Option<&Self>,
        read: &Reader<'_, B>,
        (values, head): (&Bindings<B>, ValueId),
        (chosen, device): (&mut Option<Pick>, &mut Option<Outcome>),
    ) -> Result<Vec<u32>> {
        let Some(choosing) = choosing else {
            return read.rows(values, head, Need::Every);
        };
        let pick = if choosing.choice.bare().is_some() {
            choosing.pick(None)?
        } else {
            let got = read.result(values, head, Need::Last)?;
            *device = got.device;
            choosing.resolve(got.device, got.last.as_deref())?
        };
        let token = pick.token;
        *chosen = Some(pick);
        Ok(vec![token])
    }
}

/// The plain API, by which a boxed engine is driven: `prefill` goes on with the conversation.
impl<B, A, P, Q, O, C> EngineApi for Engine<B, A, P, Q, O, C>
where
    B: Backend + BestTokens + ReadBack,
    A: Drive<B>,
    CheckpointOf<B, A>: Clone,
    P: Pass<B> + Send,
    for<'a> P::Lower<'a, A::Experts>: Lower<B, A::State> + Takes<A::Experts>,
    Q: Queue<B> + Send,
    O: Observe + Send,
    C: ChoosingOn<B> + Send,
    A::Config: Send,
    Self: Send,
{
    fn health(&self) -> &Health {
        Self::health(self)
    }

    fn prefill(&mut self, tokens: &[u32]) -> Result<()> {
        self.mutate(|engine| {
            engine.go_to_pending()?;
            if tokens.is_empty() {
                return Ok(());
            }
            // A returned pick goes on with them; one that wasn't returned is dropped. Read as the whole conversation, so that a point
            // whose state already pairs a dropped pick isn't gone on from.
            let returned = match engine.held {
                Held::Returned(token) => Some(token),
                Held::Ready(_) | Held::Nothing => None,
            };
            let all: Vec<u32> = (engine.tokens.iter().copied())
                .chain(returned)
                .chain(tokens.iter().copied())
                .collect();
            engine.choice = Choice::greedy();
            engine.read_tokens(&all, None).map(drop)
        })
    }

    fn decode(&mut self) -> Result<u32> {
        Self::decode(self)
    }

    fn reset(&mut self) -> Result<()> {
        Self::reset(self)
    }
}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use super::*;

    #[test]
    fn a_missing_landing_identifies_its_cut_before_publication() {
        let cuts = [Cut::Land(1), Cut::Submit(4), Cut::Land(7)];
        check_landings(&cuts, 2).unwrap();
        let error = check_landings(&cuts, 1).unwrap_err();
        assert_matches!(error, StepError::MissingLanding { stage: 7 });
        assert!(Error::contract(error).fault().is_none());
    }

    #[test]
    fn picks_that_scores_that_are_not_numbers_give_are_refused() {
        assert_eq!(valid(Some(7)).unwrap(), 7);
        assert_matches!(valid(Some(NOT_A_NUMBER)), Err(Error::Contract(_)));
        assert_matches!(valid(None), Err(Error::Contract(_)));
    }

    #[test]
    fn rows_of_scores_give_their_best() {
        let rows: Vec<u8> = [0.5_f32, 2.0, 1.0, 3.0, 3.0, f32::NAN]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        assert_eq!(picks(&rows[..12], DType::F32, 3).unwrap(), [1]);
        assert_eq!(picks(&rows, DType::F32, 3).unwrap(), [1, NOT_A_NUMBER]);
        assert_matches!(picks(&rows[..8], DType::F32, 3), Err(Error::Contract(_)));
        let half: Vec<u8> = [1.0_f32, 4.0]
            .iter()
            .flat_map(|v| bf16::from_f32(*v).to_le_bytes())
            .collect();
        assert_eq!(picks(&half, DType::BF16, 2).unwrap(), [1]);
    }
}
