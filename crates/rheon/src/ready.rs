//! Ready-made engines: the parts of rheon put together in the order they need, for any architecture, backend, store and link.
//!
//! [`routing`] is the rank that runs the conversation: it splits the experts with [`ExpertParallel`] over links to the other ranks
//! and tells them the placement. [`serving`] is a rank that runs experts for it. The builder (`builder`) puts them together for a
//! family (`family`) from its folder.

#[cfg(all(feature = "builder", unix))]
pub mod builder;
#[cfg(all(feature = "builder", unix, feature = "deepseek4"))]
pub mod deepseek4;
#[cfg(all(
    feature = "builder",
    unix,
    any(
        feature = "llama",
        all(any(feature = "glm5", feature = "qwen4"), feature = "quant-mlx")
    )
))]
pub mod detect;
#[cfg(all(feature = "builder", unix))]
pub mod family;
#[cfg(all(feature = "builder", unix, feature = "glm5", feature = "quant-mlx"))]
pub mod glm5;
#[cfg(all(feature = "builder", unix, feature = "llama"))]
pub mod llama;
#[cfg(all(feature = "builder", feature = "metal", target_os = "macos"))]
pub mod metal;
#[cfg(all(feature = "builder", unix))]
pub mod parts;
#[cfg(all(feature = "builder", unix, feature = "qwen4", feature = "quant-mlx"))]
pub mod qwen4;
#[cfg(all(feature = "builder", unix))]
pub mod sections;
#[cfg(all(feature = "builder", feature = "chat", unix))]
pub mod text;

use std::{
    collections::BTreeMap,
    sync::Arc,
    thread,
    time::{Duration, Instant},
};

use rheon_core::{
    Architecture, Backend, Drive, Error, ExpertCatalog, ExpertStore, Experts, Guesses, Queue,
    ReadBack, Result, SequenceState, lower::Lower,
};
use rheon_layers_base::{BestTokens, ChoosingOn, OnHost};
use rheon_layers_moe::{MoeCombine, RunsExperts};
use rheon_parallel_expert::{
    Answers, Copied, Exchange, ExpertParallel, ExpertTensors, Marks, Placement, Reads,
};
use rheon_plan::{Pass, Takes};
use rheon_sample::{Chooser, Limit, Pick, Reading, TokenEngine};
use rheon_sched_single::{Engine, Held, Settings};
use rheon_transport::{Requests, Serves};

/// How long stopping waits for the links to be let go of.
const PATIENCE: Duration = Duration::from_secs(10);

/// The engine of a rank that routes, with its experts split by a placement, its replies coming back as `M` says, choosing by slot
/// `C`.
pub type Split<B, A, L, S, G, M = Copied, C = OnHost> = Engine<
    B,
    A,
    ExpertParallel<B, <A as Architecture<B>>::Experts, Arc<L>, Arc<S>, G, M>,
    <B as Backend>::Queue,
    (),
    C,
>;

/// The rank that routes: its engine, the links to the others, and where the exchanges spend their time.
pub struct Routing<B, A, L, S, G, M = Copied, C = OnHost>
where
    B: Backend,
    A: Drive<B>,
    L: Requests,
    M: Exchange<B, Arc<L>>,
{
    engine: Split<B, A, L, S, G, M, C>,
    links: BTreeMap<u16, Arc<L>>,
    marks: Arc<Marks>,
}

/// Puts the rank that routes together: splits `model`'s experts by `placement` over `links`, this rank's from `store`, telling
/// `guesses` what each layer asked for and saw; makes the engine, choosing on the host; then tells each other rank the placement. If
/// one can't be told, the caller stops them all ([`give_up`]).
#[expect(
    clippy::too_many_arguments,
    reason = "the parts of a rank, until the builder"
)]
pub fn routing<B, A, L, S, G, M>(
    backend: Arc<B>,
    model: (A, A::Config, A::State),
    queue: B::Queue,
    placement: Placement,
    links: BTreeMap<u16, Arc<L>>,
    store: Arc<S>,
    guesses: G,
    settings: Settings,
) -> Result<Routing<B, A, L, S, G, M>>
where
    B: Backend + BestTokens + ReadBack + MoeCombine,
    A: Drive<B>,
    <A::State as SequenceState>::Checkpoint: Clone,
    L: Requests + 'static,
    S: ExpertStore<B> + 'static,
    G: Guesses + 'static,
    M: Exchange<B, Arc<L>>,
    <A::Experts as Experts>::By: RunsExperts<B, A::Experts>,
{
    let parts = (placement, links, store, guesses);
    routing_on(backend, model, queue, parts, settings, OnHost)
}

/// As [`routing`], the engine choosing by slot `on`.
pub fn routing_on<B, A, L, S, G, M, C>(
    backend: Arc<B>,
    (model, config, state): (A, A::Config, A::State),
    queue: B::Queue,
    (placement, links, store, guesses): (Placement, BTreeMap<u16, Arc<L>>, Arc<S>, G),
    settings: Settings,
    on: C,
) -> Result<Routing<B, A, L, S, G, M, C>>
where
    B: Backend + BestTokens + ReadBack + MoeCombine,
    C: ChoosingOn<B>,
    A: Drive<B>,
    <A::State as SequenceState>::Checkpoint: Clone,
    L: Requests + 'static,
    S: ExpertStore<B> + 'static,
    G: Guesses + 'static,
    M: Exchange<B, Arc<L>>,
    <A::Experts as Experts>::By: RunsExperts<B, A::Experts>,
{
    let told = placement.clone();
    let pass = ExpertParallel::<B, A::Experts, _, _, (), M>::exchanging(
        Arc::clone(&backend),
        placement,
        links.clone(),
        store,
    )
    .guessing(guesses);
    let marks = pass.marks();
    let engine = Engine::new(backend, model, config, state, queue, pass, settings, ())
        .map(|engine| engine.choosing(on));
    let tell = engine.and_then(|engine| {
        let told = links
            .values()
            .map(|link| rheon_parallel_expert::tell(&**link, &told));
        told.collect::<Result<()>>().map(|()| engine)
    });
    match tell {
        Ok(engine) => Ok(Routing {
            engine,
            links,
            marks,
        }),
        // The caller stops the links, those told already and those not yet ([`give_up`]).
        Err(error) => Err(error),
    }
}

/// Stops every link of `links`, so that the ranks at their other ends return, and closes each with `close` once nothing else holds it,
/// for a rank that routes that failed before it ran. Whatever stopping and closing come to, `error` is returned.
pub fn give_up<L: Requests, T>(
    links: impl IntoIterator<Item = Arc<L>>,
    close: impl Fn(L) -> Result<()>,
    error: Error,
) -> Result<T> {
    let links: Vec<_> = links.into_iter().collect();
    for link in &links {
        drop(link.stop());
    }
    for link in links {
        drop(close_when_free(link, &close));
    }
    Err(error)
}

/// Closes `link` with `close` once nothing else holds it, waiting at most [`PATIENCE`].
fn close_when_free<L>(mut link: Arc<L>, close: impl Fn(L) -> Result<()>) -> Result<()> {
    let until = Instant::now() + PATIENCE;
    loop {
        match Arc::try_unwrap(link) {
            Ok(owned) => return close(owned),
            Err(_) if Instant::now() >= until => {
                return Err(Error::Backend("a link that is still used".into()));
            }
            Err(shared) => {
                link = shared;
                thread::sleep(Duration::from_millis(10));
            }
        }
    }
}

impl<B, A, L, S, G, M, C> Routing<B, A, L, S, G, M, C>
where
    B: Backend,
    A: Drive<B>,
    L: Requests,
    M: Exchange<B, Arc<L>>,
{
    /// The engine.
    pub const fn engine(&mut self) -> &mut Split<B, A, L, S, G, M, C> {
        &mut self.engine
    }

    /// Where the exchanges spent their time, as they go on.
    pub fn marks(&self) -> &Marks {
        &self.marks
    }

    /// Ends the rank after a run that came to `outcome`: tells every other rank that no more requests come, and closes each link
    /// with `close` once the engine has let go of it. Every step is tried; the first failure is returned, the run's first, then the
    /// stop's, then the closes'.
    pub fn finish<T>(self, outcome: Result<T>, close: impl Fn(L) -> Result<()>) -> Result<T> {
        let Self { engine, links, .. } = self;
        let stopped = (links.values())
            .map(Requests::stop)
            .fold(Ok(()), Result::and);
        // The pass's threads that wait for replies let go of the links once the engine is gone.
        drop(engine);
        let closed = (links.into_values())
            .map(|link| close_when_free(link, &close))
            .fold(Ok(()), Result::and);
        let outcome = outcome?;
        stopped?;
        closed.map(|()| outcome)
    }
}

/// A rank that serves: answers the hello on `link` with `answers`, making its guesser with `guesses` before it acknowledges the
/// placement, then answers requests with `store`'s experts of `catalog` until the rank that routes stops. Returns how many it
/// answered, and the guesser.
pub fn serving<R, B, X, S, V, G>(
    link: &V,
    (backend, queue): (&B, &B::Queue),
    (catalog, store): (&ExpertCatalog<X>, &S),
    answers: impl Answers,
    guesses: impl FnOnce(&Placement) -> Result<G>,
    marks: Option<&Marks>,
) -> Result<(usize, G)>
where
    B: MoeCombine + ReadBack,
    X: Experts,
    X::By: RunsExperts<B, X>,
    S: ExpertStore<B>,
    V: Serves,
    G: Guesses,
    R: Reads<B, V>,
{
    let mut ready = Guessing {
        answers,
        guesses: Some(guesses),
        made: None,
    };
    rheon_parallel_expert::hear(link, &mut ready)?
        .ok_or_else(|| Error::InvalidConfig("the rank that routes stopped first".into()))?;
    let guesses = (ready.made).ok_or_else(|| Error::InvalidConfig("no guesser".into()))?;
    let served = rheon_parallel_expert::serve_by::<R, _, _, _, _, _>(
        link,
        (backend, queue),
        catalog,
        store,
        (marks, &guesses),
    )?;
    Ok((served, guesses))
}

/// `answers`, which makes its guesser with `guesses` once ready for a placement.
struct Guessing<A, F, G> {
    answers: A,
    guesses: Option<F>,
    made: Option<G>,
}

impl<A: Answers, F: FnOnce(&Placement) -> Result<G>, G> Answers for Guessing<A, F, G> {
    fn agree(&self, agreed: &[u8]) -> Result<()> {
        self.answers.agree(agreed)
    }

    fn ask(&self, layer: u16, experts: &[u16]) -> Result<Option<Vec<ExpertTensors>>> {
        self.answers.ask(layer, experts)
    }

    fn ready(&mut self, placement: &Placement) -> Result<()> {
        self.answers.ready(placement)?;
        let guesses =
            (self.guesses.take()).ok_or_else(|| Error::InvalidConfig("told twice".into()))?;
        self.made = Some(guesses(placement)?);
        Ok(())
    }
}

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
    let mut timed = Timed::marked(engine, decoding);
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

/// An engine timed as it runs: its last prompt's read, and each decode since, whether it ran a round, and the guesses it checked.
/// It calls `M` once its first prompt is read: to mark where decoding starts.
pub struct Timed<'e, E, M = fn()> {
    engine: &'e mut E,
    read: Option<(rheon_sample::Read, f64)>,
    calls: Vec<(bool, f64)>,
    checked: usize,
    right: usize,
    decoding: Option<M>,
}

impl<'e, E: Timing> Timed<'e, E> {
    /// `engine`, timed.
    pub fn new(engine: &'e mut E) -> Self {
        Timed::marked(engine, || {})
    }
}

impl<'e, E: Timing, M: FnOnce()> Timed<'e, E, M> {
    /// `engine`, timed, calling `decoding` once its first prompt is read.
    pub const fn marked(engine: &'e mut E, decoding: M) -> Self {
        Self {
            engine,
            read: None,
            calls: Vec::new(),
            checked: 0,
            right: 0,
            decoding: Some(decoding),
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

impl<E: Timing, M: FnOnce()> TokenEngine for Timed<'_, E, M> {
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
        if let Some(decoding) = self.decoding.take() {
            decoding();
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
        Ok(pick)
    }

    fn ends(&self) -> &[u32] {
        self.engine.ends()
    }
}
