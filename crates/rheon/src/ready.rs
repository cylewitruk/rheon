//! Ready-made engines: the parts of rheon put together in the order they need, for any architecture, backend, store and link.
//!
//! [`routing`] is the rank that runs the conversation: it splits the experts with [`ExpertParallel`] over links to the other ranks
//! and tells them the placement. [`serving`] is a rank that runs experts for it. `glm5_flash` is the first target.

#[cfg(all(feature = "ready-glm5", target_os = "macos"))]
pub mod glm5_flash;
#[cfg(all(
    any(feature = "ready-glm5", feature = "ready-qwen4"),
    target_os = "macos"
))]
mod metal;
#[cfg(all(feature = "ready-qwen4", target_os = "macos"))]
pub mod qwen4;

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
use rheon_layers_base::BestTokens;
use rheon_layers_moe::{MoeCombine, RunsExperts};
use rheon_parallel_expert::{ExpertParallel, Marks, Placement};
use rheon_plan::{Pass, Takes};
use rheon_sched_single::{Engine, Held, Settings};
use rheon_transport::{Requests, Serves};

/// How long stopping waits for the links to be let go of.
const PATIENCE: Duration = Duration::from_secs(10);

/// The engine of a rank that routes, with its experts split by a placement.
pub type Split<B, A, L, S, G> = Engine<
    B,
    A,
    ExpertParallel<B, <A as Architecture<B>>::Experts, Arc<L>, Arc<S>, G>,
    <B as Backend>::Queue,
>;

/// The rank that routes: its engine, the links to the others, and where the exchanges spend their time.
pub struct Routing<B, A, L, S, G>
where
    B: Backend,
    A: Drive<B>,
    L: Requests,
{
    engine: Split<B, A, L, S, G>,
    links: BTreeMap<u16, Arc<L>>,
    marks: Arc<Marks>,
}

/// Puts the rank that routes together: splits `model`'s experts by `placement` over `links`, this rank's from `store`, telling
/// `guesses` what each layer asked for and saw; makes the engine; then tells each other rank the placement. If one can't be told,
/// all are told to stop.
#[expect(
    clippy::too_many_arguments,
    reason = "the parts of a rank, until the builder"
)]
pub fn routing<B, A, L, S, G>(
    backend: Arc<B>,
    (model, config, state): (A, A::Config, A::State),
    queue: B::Queue,
    placement: Placement,
    links: BTreeMap<u16, Arc<L>>,
    store: Arc<S>,
    guesses: G,
    settings: Settings,
) -> Result<Routing<B, A, L, S, G>>
where
    B: Backend + BestTokens + ReadBack + MoeCombine,
    A: Drive<B>,
    <A::State as SequenceState>::Checkpoint: Clone,
    L: Requests + 'static,
    S: ExpertStore<B> + 'static,
    G: Guesses + 'static,
    <A::Experts as Experts>::By: RunsExperts<B, A::Experts>,
{
    let told = placement.clone();
    let pass = ExpertParallel::<B, A::Experts, _, _>::new(
        Arc::clone(&backend),
        placement,
        links.clone(),
        store,
    )
    .guessing(guesses);
    let marks = pass.marks();
    let engine = Engine::new(backend, model, config, state, queue, pass, settings, ());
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
        Err(error) => {
            // Those told already, and those not yet, stop waiting.
            for link in links.values() {
                drop(link.stop());
            }
            Err(error)
        }
    }
}

impl<B, A, L, S, G> Routing<B, A, L, S, G>
where
    B: Backend,
    A: Drive<B>,
    L: Requests,
{
    /// The engine.
    pub const fn engine(&mut self) -> &mut Split<B, A, L, S, G> {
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
        let until = Instant::now() + PATIENCE;
        let mut closed = Ok(());
        for mut link in links.into_values() {
            let owned = loop {
                match Arc::try_unwrap(link) {
                    Ok(owned) => break Some(owned),
                    Err(_) if Instant::now() >= until => break None,
                    Err(shared) => {
                        link = shared;
                        thread::sleep(Duration::from_millis(10));
                    }
                }
            };
            let done = owned.map_or_else(
                || Err(Error::Backend("a link that is still used".into())),
                &close,
            );
            closed = closed.and(done);
        }
        let outcome = outcome?;
        stopped?;
        closed.map(|()| outcome)
    }
}

/// A rank that serves: hears the placement on `link`, makes its guesser with `guesses`, and answers requests with `store`'s experts
/// of `catalog` until the rank that routes stops. Returns how many it answered, and the guesser.
pub fn serving<B, X, S, V, G>(
    link: &V,
    (backend, queue): (&B, &B::Queue),
    (catalog, store): (&ExpertCatalog<X>, &S),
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
{
    let placement = rheon_parallel_expert::hear(link)?
        .ok_or_else(|| Error::InvalidConfig("the rank that routes stopped first".into()))?;
    let guesses = guesses(&placement)?;
    let served = rheon_parallel_expert::serve_with(
        link,
        (backend, queue),
        catalog,
        store,
        (marks, &guesses),
    )?;
    Ok((served, guesses))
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
}

/// Rounds that warm up before a run is timed.
const WARM: usize = 8;

/// Reads `tokens` and decodes `new` more, or until the reply ends, timing each call.
pub fn decode<B, A, P, Q>(
    engine: &mut Engine<B, A, P, Q>,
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
    let begun = Instant::now();
    let read = engine.read(tokens)?;
    let prompt_s = begun.elapsed().as_secs_f64();
    // Each call's time, and whether it ran a round (a pick that was held needs none).
    let (mut ids, mut calls, mut checked, mut right) = (Vec::new(), Vec::new(), 0, 0);
    for _ in 0..new {
        let round = matches!(engine.held(), Held::Returned(_));
        let guess = engine.guess().filter(|_| round);
        let begun = Instant::now();
        let pick = engine.decode()?;
        calls.push((round, begun.elapsed().as_secs_f64() * 1e3));
        checked += usize::from(guess.is_some());
        right += usize::from(guess.is_some() && guess == Some(pick));
        ids.push(pick);
        if engine.ends().contains(&pick) {
            break;
        }
    }
    let mut rounds = 0;
    let later: Vec<f64> = (calls.iter())
        .filter_map(|&(round, ms)| {
            rounds += usize::from(round);
            (rounds > WARM).then_some(ms)
        })
        .collect();
    // The tokens those rounds made: the calls, and a last pick that a right guess left held.
    let made = later.len() + usize::from(matches!(engine.held(), Held::Ready(_)));
    let spent: f64 = later.iter().sum();
    #[expect(clippy::cast_precision_loss, reason = "a mean for people to read")]
    let (ms_after_8, ms_per_call_after_8) = (
        (made > 0).then(|| spent / made as f64),
        (!later.is_empty()).then(|| spent / later.len() as f64),
    );
    Ok(Decoded {
        reused: read.reused,
        read: read.read,
        prompt_s,
        ids,
        rounds,
        checked,
        right,
        ms_after_8,
        ms_per_call_after_8,
        calls_ms: calls.iter().map(|&(_, ms)| ms).collect(),
    })
}
