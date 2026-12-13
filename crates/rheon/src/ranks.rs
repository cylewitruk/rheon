//! Ranks, for any architecture, backend, store and link: [`routing`] is the rank that runs the conversation, which splits the experts
//! with [`ExpertParallel`] over links to the other ranks and tells them the placement; [`serving`] is a rank that runs experts for it.

use std::{
    collections::BTreeMap,
    sync::Arc,
    thread,
    time::{Duration, Instant},
};

use rheon_core::{
    Architecture, Backend, Drive, Error, ExpertCatalog, ExpertStore, Experts, Guesses, ReadBack,
    Result, SequenceState,
};
use rheon_layers::{
    base::{BestTokens, ChoosingOn, OnHost},
    moe::{MoeCombine, RunsExperts},
};
use rheon_parallel_expert::{
    Answers, Copied, Exchange, ExpertParallel, ExpertTensors, Marks, Placement, Reads,
};
use rheon_sched_single::{Engine, Settings};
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
