//! One conversation on one host: the plain engine, and the step driver below it.
//!
//! [`Engine::read`] takes the whole conversation, as an agent sends it, goes back to the longest saved point that it starts with, and
//! reads the rest. [`Engine::decode`] and [`Engine::check`] pick what comes next. See plans 2 and 4.

#![forbid(unsafe_code)]

use std::sync::Arc;

use half::{bf16, f16};
use rheon_core::{
    Architecture, Backend, Commit, Completion as _, DType, Draft, Drive, EngineApi, Error,
    NOT_A_NUMBER, Queue, ReadBack, Result, Sequence, SequenceState, Step, Submitted, TensorDesc,
    TensorView, best_token,
    ir::{Bindings, Bound, PlanCtx, Scored, StepPlan, StepShape, ValueId},
    lower::{Arch, Lower},
    sequence::Cut,
};
use rheon_layers_base::{BestTokens, Picker};
use rheon_plan::{Pass, Takes};
pub use rheon_sample::Read;
use rheon_sample::{Chooser, Limit, Pick, TokenEngine};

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

/// A submitted step: its rows' picks, what it decided in the step if it did (rows read, tokens returned), the model's guess after
/// them, and the step.
struct Ran<B: Backend, A: Architecture<B>> {
    picks: Vec<u32>,
    decided: Option<(usize, Vec<u32>)>,
    guess: Option<u32>,
    submitted: Submitted<A::State, B>,
}

/// One conversation of model `A` on backend `B`, with plan passes `P`, on queue `Q`, observed by `O`.
pub struct Engine<B: Backend, A: Drive<B>, P, Q, O = ()> {
    backend: Arc<B>,
    model: A,
    config: A::Config,
    queue: Q,
    passes: P,
    settings: Settings,
    observe: O,
    sequence: Sequence<A::State, B>,
    /// The conversation as it began, for [`reset`](Self::reset).
    start: Point<CheckpointOf<B, A>>,
    tokens: Vec<u32>,
    held: Held,
    guess: Option<u32>,
    bound: bool,
    points: Vec<Saved<CheckpointOf<B, A>>>,
    clock: u64,
    /// A point to go back to once the sequence is free: a reset, or a round that couldn't be published, asked for while it was busy.
    pending: Option<Point<CheckpointOf<B, A>>>,
    /// Where the last round of several rows began: gone on from if what it decided doesn't fit what comes, so that only its rows
    /// are read again.
    round_start: Option<Point<CheckpointOf<B, A>>>,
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
    /// An engine for `model`, of `config`, with a conversation that begins in `state`.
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
    ) -> Result<Self> {
        if settings.chunk == 0 {
            return Err(Error::InvalidConfig("chunks of no tokens".into()));
        }
        let sequence = Sequence::new(state);
        let start = Point {
            checkpoint: sequence.checkpoint(),
            tokens: Vec::new(),
            held: Held::Nothing,
            guess: None,
            bound: false,
        };
        Ok(Self {
            backend,
            model,
            config,
            queue,
            passes,
            settings,
            observe,
            sequence,
            start,
            tokens: Vec::new(),
            held: Held::Nothing,
            guess: None,
            bound: false,
            points: Vec::new(),
            clock: 0,
            pending: None,
            round_start: None,
        })
    }

    /// The model.
    pub const fn model(&self) -> &A {
        &self.model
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

    /// The tokens that end a reply.
    pub fn ends(&self) -> &[u32] {
        self.settings
            .ends
            .as_deref()
            .unwrap_or_else(|| self.model.ends())
    }

    /// Brings the conversation to `tokens`: goes back to the longest saved point that they start with, or stays where it is if that
    /// is as long, and reads the rest. A pick that ended a prompt and wasn't returned is kept if `tokens` are that prompt, and dropped
    /// if they go on; a returned pick is read with the tokens after it, if they go on with it.
    pub fn read(&mut self, tokens: &[u32]) -> Result<Read> {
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
            if !rest.is_empty() {
                self.append(rest)?;
            }
            return Ok(Read {
                reused: len,
                read: rest.len(),
                again: 0,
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
        if !rest.is_empty() {
            self.append(rest)?;
        }
        Ok(Read {
            reused,
            read: rest.len(),
            again: 0,
        })
    }

    /// Reads `tokens` after what is read, and holds the pick after them.
    fn append(&mut self, tokens: &[u32]) -> Result<()> {
        let pick = self.prefill(tokens, true)?;
        self.held =
            Held::Ready(pick.ok_or_else(|| Error::Shape("a prompt without a pick".into()))?);
        self.save();
        Ok(())
    }

    /// Reads `tokens` in chunks, scoring the last if `scored`, and returns its pick, which is checked before the chunk is published.
    /// Once a chunk is published, nothing is held.
    fn prefill(&mut self, tokens: &[u32], scored: bool) -> Result<Option<u32>> {
        let mut pick = None;
        let chunks = tokens.chunks(self.settings.chunk);
        let count = chunks.len();
        for (n, chunk) in chunks.enumerate() {
            let last = scored && n + 1 == count;
            let (scoring, need) = if last {
                (Scored::Last, Need::Last)
            } else {
                (Scored::Nothing, Need::Nothing)
            };
            let shape = StepShape::Prefill {
                tokens: chunk.len(),
            };
            let ran = self.submit(chunk, shape, scoring, need, None)?;
            if last {
                pick = Some(valid(ran.picks.last().copied())?);
            }
            self.finish(ran.submitted, chunk.len())?;
            self.tokens.extend_from_slice(chunk);
            self.held = Held::Nothing;
            // A prompt's last row waits for the token after it, and guesses nothing; no round is gone back to past it.
            (self.guess, self.bound, self.round_start) = (None, false, None);
        }
        Ok(pick)
    }

    /// One token: a pick that is held and wasn't returned; else the next, which it holds. With a model that guesses, a round checks
    /// its guess too: a right one gives two picks, the first returned now and the second held for the next call.
    pub fn decode(&mut self) -> Result<u32> {
        self.go_to_pending()?;
        match self.held {
            Held::Ready(pick) => {
                self.held = Held::Returned(pick);
                Ok(pick)
            }
            Held::Returned(token) => {
                self.not_ended(token)?;
                // The guess is replaced only once a round is published.
                let draft: Vec<u32> = self.guess.into_iter().collect();
                let kept = self.round(token, &draft)?;
                if let [first, .., last] = kept[..] {
                    self.held = Held::Ready(last);
                    return Ok(first);
                }
                kept.first()
                    .copied()
                    .ok_or_else(|| Error::Shape("a round without a pick".into()))
            }
            Held::Nothing => Err(Error::InvalidConfig(
                "nothing to decode after: read first".into(),
            )),
        }
    }

    /// Checks a given draft after the held token: returns the part the model agrees with and its pick after that, or up to an end
    /// token; holds the last. A pick after a prompt that wasn't returned comes first.
    pub fn check(&mut self, draft: &[u32]) -> Result<Vec<u32>> {
        self.go_to_pending()?;
        let (mut out, held) = match self.held {
            Held::Ready(pick) => (vec![pick], pick),
            Held::Returned(token) => (Vec::new(), token),
            Held::Nothing => {
                return Err(Error::InvalidConfig(
                    "nothing to check after: read first".into(),
                ));
            }
        };
        if draft.is_empty() || self.ends().contains(&held) {
            if out.is_empty() {
                out.push(self.decode()?);
            } else {
                self.held = Held::Returned(held);
            }
            return Ok(out);
        }
        // A given draft is checked in place of the model's own guess, which a published round replaces.
        out.extend(self.round(held, draft)?);
        Ok(out)
    }

    /// A round: checks `draft` after `held`, and returns the part the model agrees with and its pick after that, or up to an end
    /// token; holds the last as returned. With a model that guesses, it decides in the step and keeps the model's next guess.
    fn round(&mut self, held: u32, draft: &[u32]) -> Result<Vec<u32>> {
        let rows: Vec<u32> = std::iter::once(held).chain(draft.iter().copied()).collect();
        // Where the round began, to go back to if it can't be published: only a round of several rows may keep fewer.
        let before = (rows.len() > 1).then(|| self.checkpoint());
        let shape = match draft.len() {
            0 => StepShape::Decode { sequences: 1 },
            drafts => StepShape::Verify { draft: drafts },
        };
        let ran = self.submit(&rows, shape, Scored::Every, Need::Every, Some(draft))?;
        // Decided in the step, with the model's guess; or now, from the picks.
        let bound = ran.decided.is_some();
        let (read, kept) = match ran.decided {
            Some(decided) => decided,
            None => decision(draft, &ran.picks, self.ends())?,
        };
        if self.finish(ran.submitted, read)? == Commit::Replay {
            let before =
                before.ok_or_else(|| Error::InvalidConfig("a round of one row replayed".into()))?;
            let replayed = self.go_to(before.clone());
            if let Err(error) = replayed.and_then(|()| self.prefill(&rows[..read], false)) {
                // The round isn't published: back to before it, now or once the sequence is free.
                if self.go_to(before.clone()).is_err() {
                    self.pending = Some(before);
                }
                return Err(error);
            }
        } else {
            self.tokens.extend_from_slice(&rows[..read]);
            (self.guess, self.bound) = (ran.guess, bound);
            if before.is_some() {
                self.round_start = before;
            }
        }
        self.held = Held::Returned(*kept.last().unwrap_or(&held));
        Ok(kept)
    }

    fn not_ended(&self, token: u32) -> Result<()> {
        if self.ends().contains(&token) {
            return Err(Error::InvalidConfig("the reply has ended".into()));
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
    ) -> Result<Ran<B, A>> {
        self.observe.begun(shape, tokens.len());
        let (plan, picking) = self.plan(shape, scored)?;
        let mut values = Bindings::new(&plan);
        let upload = |tokens: &[u32]| upload(&*self.backend, tokens);
        let input = (self.model.input(&plan))
            .ok_or_else(|| Error::InvalidConfig("a plan without tokens".into()))?;
        values.bind(input, Bound::Buffer(upload(tokens)?))?;
        let head = self
            .model
            .result(&plan, picking)
            .filter(|_| need != Need::Nothing);
        if let Some(head) = head {
            values.keep(head);
        }
        let (decide, guess) = self.drafting(&plan, (picking, head), tokens, &mut values)?;
        let mut step = Step::new(&self.queue);
        if matches!(shape, StepShape::Verify { .. }) {
            step.stage_checked(&mut self.sequence, tokens.len())?;
        } else {
            step.stage(&mut self.sequence, tokens.len())?;
        }
        let (cuts, landings) = self.cuts(&plan, decide.map(|(stage, ..)| stage));
        // The stages where the host takes part, in order: the model's landings, and the decision.
        let mut lands = (cuts.iter()).filter_map(|cut| match cut {
            Cut::Land(stage) => Some(*stage),
            Cut::Submit(_) => None,
        });
        let mut landings = landings.iter();
        let (dtype, width) = self.model.scores();
        let read = Reader {
            backend: &*self.backend,
            picking,
            dtype,
            width,
        };
        let picker = Picker {
            backend: &*self.backend,
            dtype,
            width,
        };
        let (model, ends) = (&self.model, self.ends());
        let state = self.sequence.state();
        let mut decided = None;
        let lowerers = (
            Arch(model),
            rheon_plan::lowerer::<B, A, P>(&self.passes, model),
            picker,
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
                    let picks = read.rows(values, head, Need::Every)?;
                    let (kept, returned) = decision(drafts.unwrap_or(&[]), &picks, ends)?;
                    let next = *returned
                        .last()
                        .ok_or_else(|| Error::Shape("a round without a pick".into()))?;
                    let after_rows = model.decided_after(state, tokens, kept, next)?;
                    values.bind(after, Bound::Buffer(upload(&after_rows)?))?;
                    decided = Some((kept, returned));
                    Ok(())
                }
                _ => {
                    let landing = landings
                        .next()
                        .ok_or_else(|| Error::InvalidConfig("a cut without its landing".into()))?;
                    model.land(at, landing, values)
                }
            },
        )?;
        let submitted = step.submit(&self.queue)?;
        self.observe.submitted();
        for done in submitted.completions() {
            done.wait_host()?;
        }
        // Read at the cut if the step decided there.
        let picks = match (head, &decided) {
            (Some(head), None) => read.rows(&values, head, need)?,
            _ => Vec::new(),
        };
        // A guess of scores that aren't numbers is no guess: the next round decodes plainly.
        let guess = match guess {
            Some(guess) => read.rows(&values, guess, Need::Last)?.last().copied(),
            None => None,
        };
        let guess = guess.filter(|&guess| guess != NOT_A_NUMBER);
        Ok(Ran {
            picks,
            decided,
            guess,
            submitted,
        })
    }

    /// How many times a step of `shape`, scoring `scored`, waits for the host: the model's landings, and the decision of a check that
    /// the host decides, as the model and the passes plan them.
    pub fn landings(&self, shape: StepShape, scored: Scored) -> Result<usize> {
        let (plan, picking) = self.plan(shape, scored)?;
        let decide = match self.model.draft(&plan, picking) {
            Some(Draft::Decided { stage, .. }) => Some(stage),
            _ => None,
        };
        let (cuts, _) = self.cuts(&plan, decide);
        Ok(cuts
            .iter()
            .filter(|cut| matches!(cut, Cut::Land(_)))
            .count())
    }

    /// Where `plan` is cut: the model's cuts, and a landing at stage `decide` for the host's decision, if there is one.
    fn cuts(&self, plan: &StepPlan<B>, decide: Option<usize>) -> (Vec<Cut>, Vec<A::Landing>) {
        let (mut cuts, landings) = self.model.cuts(plan);
        if let Some(stage) = decide {
            cuts.push(Cut::Land(stage));
            cuts.sort_by_key(|cut| cut.stage());
        }
        (cuts, landings)
    }

    /// The plan of a step of `shape`, scoring as `scored` asks where the model can, rewritten by the passes; and whether the device
    /// picks.
    fn plan(&self, shape: StepShape, scored: Scored) -> Result<(StepPlan<B>, bool)> {
        let scoring = self.model.scoring();
        let scored = if scoring.last_only {
            scored
        } else {
            Scored::Every
        };
        let picking = self.settings.picks_on_device && scoring.picks;
        let mut cx = PlanCtx::new(&*self.backend)
            .scoring(scored)
            .picking(picking);
        let mut plan = A::plan(&self.config, shape, &mut cx)?;
        self.passes.run(&mut plan)?;
        Ok((plan, picking))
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
                values.bind(after, Bound::Buffer(upload(&*self.backend, &known)?))?;
                Ok((None, None))
            }
            Some(Draft::Decided {
                stage,
                after,
                guess,
            }) => {
                let head =
                    head.ok_or_else(|| Error::InvalidConfig("a decision without picks".into()))?;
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
        commits
            .first()
            .copied()
            .ok_or_else(|| Error::InvalidConfig("a step of no sequence".into()))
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
        }
    }

    /// Goes back to `point`.
    pub fn restore(&mut self, point: Point<CheckpointOf<B, A>>) -> Result<()> {
        self.go_to(point)?;
        (self.pending, self.round_start) = (None, None);
        Ok(())
    }

    fn go_to(&mut self, point: Point<CheckpointOf<B, A>>) -> Result<()> {
        self.sequence
            .restore(point.checkpoint)
            .map_err(|_| Error::InvalidConfig("a point of another model".into()))?;
        self.tokens = point.tokens;
        self.held = point.held;
        (self.guess, self.bound) = (point.guess, point.bound);
        // Another branch: the last round's start belongs to the one left.
        self.round_start = None;
        Ok(())
    }

    /// Keeps the current point, for later requests that start the same: a start that the caller marks, such as its instructions.
    pub fn mark(&mut self) {
        self.save();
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
        self.go_to(self.start.clone())?;
        (self.pending, self.round_start) = (None, None);
        Ok(())
    }

    /// Goes to the point that waited for the sequence to be free, if one did.
    fn go_to_pending(&mut self) -> Result<()> {
        if let Some(point) = self.pending.take()
            && let Err(error) = self.go_to(point.clone())
        {
            self.pending = Some(point);
            return Err(error);
        }
        Ok(())
    }
}

/// What a step's caller reads of its results.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Need {
    Nothing,
    Last,
    Every,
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
}

impl<B: ReadBack> Reader<'_, B> {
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

/// `tokens` on the device.
fn upload<B: Backend>(backend: &B, tokens: &[u32]) -> Result<B::Buffer> {
    let bytes: Vec<u8> = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
    backend.upload(&TensorView::new(
        TensorDesc::new(DType::U32, [tokens.len()]),
        &bytes,
    )?)
}

/// A pick that a decision uses: there, and of scores that are numbers.
fn valid(pick: Option<u32>) -> Result<u32> {
    match pick {
        Some(NOT_A_NUMBER) => Err(Error::Shape("a pick of scores that aren't numbers".into())),
        Some(pick) => Ok(pick),
        None => Err(Error::Shape("a step without a pick".into())),
    }
}

/// Each row's pick, from a step's little-endian `u32` picks.
fn words(bytes: &[u8]) -> Vec<u32> {
    let words = bytes.as_chunks::<4>().0.iter();
    words.map(|word| u32::from_le_bytes(*word)).collect()
}

/// Each row's best token, from its `width` scores of type `dtype`.
fn picks(bytes: &[u8], dtype: DType, width: usize) -> Result<Vec<u32>> {
    let size = dtype.size_bytes();
    let value: fn(&[u8]) -> f32 = match dtype {
        DType::F32 => |v| f32::from_le_bytes([v[0], v[1], v[2], v[3]]),
        DType::BF16 => |v| bf16::from_le_bytes([v[0], v[1]]).to_f32(),
        DType::F16 => |v| f16::from_le_bytes([v[0], v[1]]).to_f32(),
        _ => return Err(Error::Unsupported("scores of that type")),
    };
    let row = width * size;
    if row == 0 || !bytes.len().is_multiple_of(row) {
        return Err(Error::Shape(format!(
            "{} bytes of rows of {row}",
            bytes.len()
        )));
    }
    let rows = bytes.chunks_exact(row);
    Ok(rows
        .map(|row| best_token(row.chunks_exact(size).map(value)))
        .collect())
}

/// Choosing with a request's settings. Greedy only, for now: the engine's picks as they are.
impl<B, A, P, Q, O> TokenEngine for Engine<B, A, P, Q, O>
where
    B: Backend + BestTokens + ReadBack,
    A: Drive<B>,
    CheckpointOf<B, A>: Clone,
    P: Pass<B>,
    for<'a> P::Lower<'a, A::Experts>: Lower<B, A::State> + Takes<A::Experts>,
    Q: Queue<B>,
    O: Observe,
{
    fn read(&mut self, ids: &[u32], chooser: &Chooser, limit: &Limit) -> Result<Read> {
        greedy_only(chooser, limit)?;
        Self::read(self, ids)
    }

    fn decode(&mut self, chooser: &Chooser, limit: &Limit) -> Result<Pick> {
        greedy_only(chooser, limit)?;
        Ok(Pick {
            token: Self::decode(self)?,
            logprobs: None,
        })
    }

    fn ends(&self) -> &[u32] {
        Self::ends(self)
    }
}

/// Refuses what the engine doesn't choose yet: sampling, penalties, log probabilities and limits. A chooser that only forbids
/// guessing ahead is greedy, too, and its picks are the same.
fn greedy_only(chooser: &Chooser, limit: &Limit) -> Result<()> {
    if !chooser.plain_greedy() {
        return Err(Error::Unsupported(
            "choosing other than plain greedy: sampling, penalties, log probabilities",
        ));
    }
    if *limit != Limit::None {
        return Err(Error::Unsupported("limits on what may be chosen"));
    }
    Ok(())
}

/// The plain API, by which a boxed engine is driven: `prefill` goes on with the conversation.
impl<B, A, P, Q, O> EngineApi for Engine<B, A, P, Q, O>
where
    B: Backend + BestTokens + ReadBack,
    A: Drive<B>,
    CheckpointOf<B, A>: Clone,
    P: Pass<B> + Send,
    for<'a> P::Lower<'a, A::Experts>: Lower<B, A::State> + Takes<A::Experts>,
    Q: Queue<B> + Send,
    O: Observe + Send,
    A::Config: Send,
    Self: Send,
{
    fn prefill(&mut self, tokens: &[u32]) -> Result<()> {
        self.go_to_pending()?;
        if tokens.is_empty() {
            return Ok(());
        }
        // A returned pick goes on with them; one that wasn't returned is dropped. Read as the whole conversation, so that a point
        // whose state already pairs a dropped pick isn't gone on from.
        let returned = match self.held {
            Held::Returned(token) => Some(token),
            Held::Ready(_) | Held::Nothing => None,
        };
        let all: Vec<u32> = (self.tokens.iter().copied())
            .chain(returned)
            .chain(tokens.iter().copied())
            .collect();
        self.read(&all).map(drop)
    }

    fn decode(&mut self) -> Result<u32> {
        Self::decode(self)
    }

    fn reset(&mut self) {
        // A sequence that is still busy goes back once it is free, at the next call.
        if Self::reset(self).is_err() {
            self.pending = Some(self.start.clone());
        }
    }
}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use super::*;

    #[test]
    fn picks_that_scores_that_are_not_numbers_give_are_refused() {
        assert_eq!(valid(Some(7)).unwrap(), 7);
        assert_matches!(valid(Some(NOT_A_NUMBER)), Err(Error::Shape(_)));
        assert_matches!(valid(None), Err(Error::Shape(_)));
    }

    #[test]
    fn rows_of_scores_give_their_best() {
        let rows: Vec<u8> = [0.5_f32, 2.0, 1.0, 3.0, 3.0, f32::NAN]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        assert_eq!(picks(&rows[..12], DType::F32, 3).unwrap(), [1]);
        assert_eq!(picks(&rows, DType::F32, 3).unwrap(), [1, NOT_A_NUMBER]);
        assert_matches!(picks(&rows[..8], DType::F32, 3), Err(Error::Shape(_)));
        let half: Vec<u8> = [1.0_f32, 4.0]
            .iter()
            .flat_map(|v| bf16::from_f32(*v).to_le_bytes())
            .collect();
        assert_eq!(picks(&half, DType::BF16, 2).unwrap(), [1]);
    }
}
