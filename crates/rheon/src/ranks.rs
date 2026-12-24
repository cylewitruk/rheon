//! Ranks, for any architecture, backend, store and link: [`routing`] is the rank that runs the conversation, which splits the experts
//! with [`ExpertParallel`] over links to the other ranks and tells them the placement; [`serving`] is a rank that runs experts for it.
//! There may be any number of these.

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
    time::{Duration, Instant},
};

use rheon_core::{
    Architecture, Backend, Drive, Error, Expert as _, ExpertCatalog, ExpertStore, Experts, Guesses,
    ReadBack, Result, SequenceState, TransportError,
    error::Cause,
    ir::{Scored, StepShape},
    observed_by,
};
use rheon_layers::{
    base::{BestTokens, ChoosingOn, OnHost},
    moe::{MoeCombine, RunsExperts},
};
use rheon_parallel_expert::{
    Acknowledged, Answers, Copied, Exchange, ExpertParallel, ExpertTensors, Has, Marks, Peers,
    Placement, Reads, Told,
};
use rheon_sched_single::{Engine, Settings, SettingsError};
use rheon_transport::{Requests, Serves, once_free};

/// Configuration or execution failure while starting a routing rank.
#[derive(Debug, thiserror::Error)]
pub enum RoutingError {
    /// Invalid scheduler settings.
    #[error("{0}")]
    Scheduler(#[from] SettingsError),
    /// Placement, observation or landing failed.
    #[error("{0}")]
    Component(#[from] Error),
}

/// Failures setting up or releasing an expert rank.
#[derive(Debug, thiserror::Error)]
pub enum RankError {
    /// A link remained in use through its close deadline.
    #[error("a link still used when it was to close")]
    Held,
    /// Routing stopped before placement.
    #[error("the rank that routes stopped first")]
    Stopped,
    /// Placement did not supply a store.
    #[error("no store")]
    Store,
    /// Placement was announced twice.
    #[error("told twice")]
    Repeated,
}

/// How long a rank's shutdown may take: stopping its links, waiting for them to be let go of, and closing them.
pub const SHUTDOWN: Duration = Duration::from_secs(60);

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
    /// Set once the peers have been notified, independently of closing links.
    released: bool,
}

/// Construction of a routing rank, before it can serve requests.
pub type RoutingResult<T> = std::result::Result<T, RoutingError>;

/// Puts the rank that routes together: splits `model`'s experts by `placement` over `links`, this rank's from `store`, telling
/// `guesses` what each layer asked for and saw; makes the engine, choosing on the host; then tells each other rank its number, that of
/// its link, and the placement. If it fails, the caller gives every link up ([`give_up`]).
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
) -> RoutingResult<Routing<B, A, L, S, G, M>>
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
) -> RoutingResult<Routing<B, A, L, S, G, M, C>>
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
    let engine = Engine::new(backend, model, config, state, queue, pass, settings, ())?;
    let acknowledged = rheon_parallel_expert::tell(&links, &told)?;
    let engine = engine.choosing(on);

    // Each plan's layers are checked against what the others' guessers observe and the rows each layer's experts read: once now,
    // as a step that decodes a token plans them, then as each step does.
    let rows = (engine.model().experts().into_iter())
        .flat_map(ExpertCatalog::layers)
        .map(|(layer, experts)| {
            let rows = <A::Experts as Experts>::Kind::activations(experts.params());
            (layer, rows)
        })
        .collect();
    engine.passes().told(Peers { acknowledged, rows })?;
    engine.landings(StepShape::Decode { sequences: 1 }, Scored::Every)?;

    Ok(Routing {
        released: false,
        engine,
        links,
        marks,
    })
}

/// Aborts every link of `links` for `error` and stops each that isn't stopped yet, so that the ranks at their other ends return at
/// once, and closes each with `close` once nothing else holds it, for a rank that routes that failed before it ran. Whatever that
/// comes to, `error` is returned.
pub fn give_up<L: Requests, T, E: std::fmt::Display>(
    links: impl IntoIterator<Item = Arc<L>>,
    close: impl Fn(L, Option<Instant>) -> Result<()>,
    error: E,
) -> Result<T, E> {
    let until = Instant::now() + SHUTDOWN;
    let links: Vec<_> = links.into_iter().collect();
    let why = error.to_string();
    for link in &links {
        link.abort(&why);
    }
    for link in &links {
        drop(link.stop(Some(until)));
    }
    for link in links {
        drop(close_when_free(link, until, &close));
    }
    Err(error)
}

/// Closes `link` with `close` by `until`, once nothing else holds it.
fn close_when_free<L: Requests>(
    link: Arc<L>,
    until: Instant,
    close: impl Fn(L, Option<Instant>) -> Result<()>,
) -> Result<()> {
    let owned = once_free(link, Some(until)).map_err(|held| {
        // Still held, so not closed: what shares its fate mustn't wait for it.
        let why = RankError::Held;
        held.abort(&why.to_string());
        Error::Transport(TransportError::DeadlineLost(Cause::new(why)))
    })?;
    close(owned, Some(until))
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

    /// Abort and stop the peers while the engine remains available for inspection.
    pub fn release_peers(&mut self, cause: &Error) {
        // The original execution failure takes precedence over a failed stop.
        drop(self.stop(Some(cause), Instant::now() + SHUTDOWN));
    }

    /// Notify every peer at most once, sharing the deadline across links.
    fn stop(&mut self, failure: Option<&Error>, until: Instant) -> Result<()> {
        if self.released {
            return Ok(());
        }
        self.released = true;
        if let Some(error) = failure {
            let why = error.to_string();
            for link in self.links.values() {
                link.abort(&why);
            }
        }
        self.links
            .values()
            .map(|link| link.stop(Some(until)))
            .fold(Ok(()), Result::and)
    }

    /// Ends the rank after a run that came to `outcome`: aborts every link first if the run failed, so that no other rank waits for
    /// it; tells every other rank that no more requests come, and closes each link with `close` once the engine has let go of it, all by
    /// one deadline. Every step is tried; the first failure is returned, the run's first, then the stop's, then the closes'.
    pub fn finish<T>(
        mut self,
        outcome: Result<T>,
        close: impl Fn(L, Option<Instant>) -> Result<()>,
    ) -> Result<T> {
        let until = Instant::now() + SHUTDOWN;
        let stopped = self.stop(outcome.as_ref().err(), until);
        let Self { engine, links, .. } = self;
        // The pass's threads that wait for replies let go of the links once the engine is gone.
        drop(engine);
        let closed = (links.into_values())
            .map(|link| close_when_free(link, until, &close))
            .fold(Ok(()), Result::and);
        let outcome = outcome?;
        stopped?;
        closed.map(|()| outcome)
    }
}

/// A rank that serves: answers the hello on `link` with `answers`, making its store and its guesser with `make` once it is told its number
/// and the placement and before it acknowledges them, then answers requests with the store's experts of `catalog` until the rank that routes stops.
/// Returns how many it answered, and the guesser.
pub fn serving<R, B, X, S, V, G>(
    link: &V,
    (backend, queue): (&B, &B::Queue),
    catalog: &ExpertCatalog<X>,
    answers: impl Answers,
    make: impl FnOnce(&Told) -> Result<(S, G)>,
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
    let mut ready = Making {
        answers,
        make: Some(|told: &Told| {
            let (store, guesses) = make(told)?;
            let acknowledged = acknowledged(&guesses, catalog, told)?;
            Ok(((store, guesses), acknowledged))
        }),
        made: None,
    };
    rheon_parallel_expert::hear(link, &mut ready)?
        .ok_or_else(|| Error::contract(RankError::Stopped))?;
    let (store, guesses) = (ready.made).ok_or_else(|| Error::contract(RankError::Store))?;
    let served = rheon_parallel_expert::serve_by::<R, _, _, _, _, _>(
        link,
        (backend, queue),
        catalog,
        &store,
        (marks, &guesses),
    )?;
    Ok((served, guesses))
}

/// What `guesses`, made for the experts that `told` gives this rank of `catalog`, acknowledges: what it observes, and where it observes
/// the router's rows, the layers whose experts' rows it can't score, which are what the requests carry.
fn acknowledged<X: Experts>(
    guesses: &impl Guesses,
    catalog: &ExpertCatalog<X>,
    told: &Told,
) -> Result<Acknowledged> {
    let observing = observed_by(guesses);
    let mut refused = BTreeSet::new();
    if observing.router_input {
        for layer in told.placement.layers_of(told.rank) {
            let rows = X::Kind::activations(catalog.layer(layer)?.params());
            if guesses.accepts(layer, rows).is_err() {
                refused.insert(layer);
            }
        }
    }
    Ok(Acknowledged { observing, refused })
}

/// `answers`, which makes what the rank runs experts with, `T`, with `make` once ready for what it is told, and acknowledges what that
/// makes.
struct Making<A, F, T> {
    answers: A,
    make: Option<F>,
    made: Option<T>,
}

impl<A: Answers, F: FnOnce(&Told) -> Result<(T, Acknowledged)>, T> Answers for Making<A, F, T> {
    fn agree(&self, agreed: &[u8]) -> Result<()> {
        self.answers.agree(agreed)
    }

    fn has(&self) -> Result<Has> {
        self.answers.has()
    }

    fn ask(&self, layer: u16, experts: &[u16]) -> Result<Vec<ExpertTensors>> {
        self.answers.ask(layer, experts)
    }

    fn ready(&mut self, told: &Told) -> Result<Acknowledged> {
        self.answers.ready(told)?;
        let make = (self.make.take()).ok_or_else(|| Error::contract(RankError::Repeated))?;
        let (parts, acknowledged) = make(told)?;
        self.made = Some(parts);
        Ok(acknowledged)
    }
}
