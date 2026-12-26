//! Ranks, for any architecture, backend, store and link: [`routing`] is the rank that runs the conversation, which splits the experts
//! with [`ExpertParallel`] over what provides the others' and tells it the placement; [`serving`] is a rank that runs experts for it over
//! a link. There may be any number of these.

use std::{
    collections::BTreeSet,
    sync::Arc,
    time::{Duration, Instant},
};

use rheon_core::{
    Architecture, Backend, Drive, Error, Expert as _, ExpertCatalog, ExpertStore, Experts, Guesses,
    ReadBack, Result, SequenceState,
    ir::{Scored, StepShape},
    observed_by,
};
use rheon_layers::{
    base::{BestTokens, ChoosingOn, OnHost},
    moe::{MoeCombine, RunsExperts},
};
use rheon_parallel_expert::{
    Acknowledged, Answers, ExpertParallel, ExpertTensors, Has, Marks, Peers, Placement, Provides,
    Reads, Told, finish_when_free,
};
use rheon_sched_single::{Engine, Settings, SettingsError};
use rheon_transport::Serves;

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

/// The engine of a rank that routes, with its experts split by a placement, those that aren't its own provided by `P`, choosing by slot
/// `C`.
pub type Split<B, A, P, S, G, C = OnHost> = Engine<
    B,
    A,
    ExpertParallel<B, <A as Architecture<B>>::Experts, P, Arc<S>, G>,
    <B as Backend>::Queue,
    (),
    C,
>;

/// The rank that routes: its engine, what provides the experts it doesn't run, and where the exchanges spend their time.
pub struct Routing<B, A, P, S, G, C = OnHost>
where
    B: Backend,
    A: Drive<B>,
    P: Provides<B>,
{
    engine: Split<B, A, P, S, G, C>,
    provider: Arc<P>,
    marks: Arc<Marks>,
    /// Set once the provider has been told to stop, independently of its end.
    released: bool,
}

/// Construction of a routing rank, before it can serve requests.
pub type RoutingResult<T> = std::result::Result<T, RoutingError>;

/// Puts the rank that routes together: splits `model`'s experts by `placement`, this rank's from `store`, the others' by `provider`,
/// telling `guesses` what each layer asked for and saw; makes the engine, choosing on the host; then has `provider` tell the placement. If
/// it fails, the caller gives the provider up ([`give_up`]).
#[expect(
    clippy::too_many_arguments,
    reason = "the parts of a rank, until the builder"
)]
pub fn routing<B, A, P, S, G>(
    backend: Arc<B>,
    model: (A, A::Config, A::State),
    queue: B::Queue,
    placement: Placement,
    provider: Arc<P>,
    store: Arc<S>,
    guesses: G,
    settings: Settings,
) -> RoutingResult<Routing<B, A, P, S, G>>
where
    B: Backend + BestTokens + ReadBack + MoeCombine,
    A: Drive<B>,
    <A::State as SequenceState>::Checkpoint: Clone,
    P: Provides<B>,
    S: ExpertStore<B> + 'static,
    G: Guesses + 'static,
    <A::Experts as Experts>::By: RunsExperts<B, A::Experts>,
{
    let parts = (placement, provider, store, guesses);
    routing_on(backend, model, queue, parts, settings, OnHost)
}

/// As [`routing`], the engine choosing by slot `on`.
pub fn routing_on<B, A, P, S, G, C>(
    backend: Arc<B>,
    (model, config, state): (A, A::Config, A::State),
    queue: B::Queue,
    (placement, provider, store, guesses): (Placement, Arc<P>, Arc<S>, G),
    settings: Settings,
    on: C,
) -> RoutingResult<Routing<B, A, P, S, G, C>>
where
    B: Backend + BestTokens + ReadBack + MoeCombine,
    C: ChoosingOn<B>,
    A: Drive<B>,
    <A::State as SequenceState>::Checkpoint: Clone,
    P: Provides<B>,
    S: ExpertStore<B> + 'static,
    G: Guesses + 'static,
    <A::Experts as Experts>::By: RunsExperts<B, A::Experts>,
{
    let told = placement.clone();
    let pass = ExpertParallel::<B, A::Experts, _, _>::new(
        Arc::clone(&backend),
        placement,
        Arc::clone(&provider),
        store,
    )
    .guessing(guesses);
    let marks = pass.marks();
    let engine = Engine::new(backend, model, config, state, queue, pass, settings, ())?;
    let acknowledged = provider.placed(&told)?;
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
        provider,
        marks,
    })
}

/// Gives `provider` up for `error`, for a rank that routes that failed before it ran, so that whoever waits for it returns at once, and
/// ends it. Whatever that comes to, `error` is returned.
pub fn give_up<B: Backend, P: Provides<B>, T, E: std::fmt::Display>(
    provider: Arc<P>,
    error: E,
) -> Result<T, E> {
    rheon_parallel_expert::give_up(provider, &error.to_string(), SHUTDOWN);
    Err(error)
}

impl<B, A, P, S, G, C> Routing<B, A, P, S, G, C>
where
    B: Backend,
    A: Drive<B>,
    P: Provides<B>,
{
    /// The engine.
    pub const fn engine(&mut self) -> &mut Split<B, A, P, S, G, C> {
        &mut self.engine
    }

    /// Where the exchanges spent their time, as they go on.
    pub fn marks(&self) -> &Marks {
        &self.marks
    }

    /// What provides the experts that aren't this rank's own.
    pub fn provider(&self) -> &P {
        &self.provider
    }

    /// Abort and stop the peers while the engine remains available for inspection.
    pub fn release_peers(&mut self, cause: &Error) {
        // The original execution failure takes precedence over a failed stop.
        drop(self.stop(Some(cause), Instant::now() + SHUTDOWN));
    }

    /// Notify every peer at most once, sharing the deadline across them.
    fn stop(&mut self, failure: Option<&Error>, until: Instant) -> Result<()> {
        if self.released {
            return Ok(());
        }
        self.released = true;
        if let Some(error) = failure {
            self.provider.abort(&error.to_string());
        }
        self.provider.stop(Some(until))
    }

    /// Ends the rank after a run that came to `outcome`: has the provider fail what waits for this rank first if the run failed, tells it
    /// that no more requests come, and ends it once the engine has let go of it, all by one deadline. Every step is tried; the first
    /// failure is returned, the run's first, then the stop's, then the end's.
    pub fn finish<T>(mut self, outcome: Result<T>) -> Result<T> {
        let until = Instant::now() + SHUTDOWN;
        let stopped = self.stop(outcome.as_ref().err(), until);
        let Self {
            engine, provider, ..
        } = self;
        drop(engine);
        let ended = finish_when_free(provider, until);
        let outcome = outcome?;
        stopped?;
        ended.map(|()| outcome)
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
pub fn acknowledged<X: Experts>(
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

    fn offer(&self) -> Result<Has> {
        self.answers.offer()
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
