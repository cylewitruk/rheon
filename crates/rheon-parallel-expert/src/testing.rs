//! What the expert-parallel pass must do for any model with routed experts, as tests generic over a [`Routed`] subject and the
//! [`Links`] its ranks talk over, in one process: ranks give one rank's tokens, whoever runs which expert and however their replies
//! come; experts guessed ahead change no tokens; and every trained stage of a prompt has a backward on any count of ranks. A model's
//! tests declare them with [`ranks_suite!`](crate::ranks_suite), [`drafting_ranks_suite!`](crate::drafting_ranks_suite),
//! [`backward_suite!`](crate::backward_suite), [`landing_suite!`](crate::landing_suite) and, over a guesser's subject,
//! [`needed_suite!`](crate::needed_suite).

#![allow(clippy::missing_panics_doc, reason = "a test panics where it fails")]

pub mod backward;
pub mod drafting;
pub mod failing;
pub mod landing;
pub mod needed;
pub mod ranks;

pub use rheon_sched_single::testing::tests_on;

use std::{
    collections::BTreeMap,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

use rheon_core::{
    Backend, Drive, Error, ExpertCatalog, ExpertKey, ExpertStore, Experts, Guesses, Result,
    SequenceState,
};
use rheon_layers::moe::{MoeCombine, Pick, RunsExperts, Score};
use rheon_predict::{Far, Gate, Lookahead};
use rheon_sample::{Chooser, Limit, TokenEngine};
use rheon_sched_single::{
    Engine, Settings,
    testing::{Drafting, Loaded, Subject, prompt, settings},
};
use rheon_transport::{
    Request as _, Requests, Serves,
    inproc::{self, Requester, Server},
};

use crate::{Copied, Exchange, ExpertParallel, Linked, Placement, Provides};

/// An invalid test placement.
#[derive(Debug, thiserror::Error)]
pub enum PlacementError {
    /// The expert belongs to another rank.
    #[error("an expert of another rank")]
    Owner,
}

/// A model with routed experts, whose rank that routes asks others for theirs.
pub trait Routed: Subject<Backend: MoeCombine> {
    /// Its experts.
    type Experts: Experts<By: RunsExperts<Self::Backend, Self::Experts>>;
    /// A store of them.
    type Store: ExpertStore<Self::Backend> + Send + Sync + 'static;
    /// The model whose store the rank that routes shares with the pass.
    type Shared: Drive<
            Self::Backend,
            Experts = Self::Experts,
            Config: Send,
            State: SequenceState<Checkpoint: Clone>,
        >;
    /// How its routers score their experts.
    type Score: Score;
    /// How they pick them.
    type Pick: Pick;

    /// A backend for a rank that serves.
    fn backend(&self) -> Self::Backend;

    /// The catalog of its experts.
    fn catalog(&self) -> Arc<ExpertCatalog<Self::Experts>>;

    /// A store of its experts, for a rank that serves.
    fn store(&self) -> Self::Store;

    /// The model, loaded anew, and the store that it shares.
    fn shared(&self) -> Sharing<Self>;

    /// Each layer's router on the host, ranking as its route does.
    fn gates(&self) -> BTreeMap<u16, Gate<Self::Score, Self::Pick>>;

    /// How many experts a row picks.
    fn top(&self) -> usize;

    /// What tells, by the subject's own reckoning, whether the route's pick of a row at a layer is clear of the next best: then a
    /// gate must pick the same, of most rows. `None`, by default, holds every row clear.
    fn clearance(&self) -> Option<impl Fn(u16, &[f32]) -> bool> {
        None::<fn(u16, &[f32]) -> bool>
    }
}

/// A model whose prompts' backwards the suite derives, and what its plans have.
pub trait Trained: Subject {
    /// Whether its plans have blocks of experts.
    const EXPERTS: bool;
    /// Whether they have a layer that guesses the next token.
    const DRAFTS: bool;
}

/// A subject's model whose store the rank that routes shares with the pass, loaded, and that store.
pub type Sharing<S> = (
    Loaded<<S as Subject>::Backend, <S as Routed>::Shared>,
    Arc<<S as Routed>::Store>,
);

/// A model with routed experts that guesses the token after each of its picks.
pub trait RoutedDrafting: Routed + Drafting {
    /// The model that guesses, loaded anew, and the store that it shares.
    fn shared_drafting(&self) -> Sharing<Self>;
}

/// Links in one process between the rank that routes and a rank that serves.
pub trait Links<B: Backend> {
    /// The routing rank's end.
    type Link: Requests + 'static;
    /// The serving rank's end.
    type Served: Serves + 'static;

    /// A link, both ends.
    fn link(&self) -> (Self::Link, Self::Served);
}

/// Links over channels in one process.
pub struct InProcess;

impl<B: Backend> Links<B> for InProcess {
    type Link = Requester;
    type Served = Server;

    fn link(&self) -> (Requester, Server) {
        inproc::link()
    }
}

/// A subject, over links that `K` makes.
pub struct Over<S, K = InProcess>(pub S, pub K);

/// The plain engine of the subject's model, alone.
fn plain_engine<S: Subject>(
    subject: &S,
) -> Engine<S::Backend, S::Model, (), <S::Backend as Backend>::Queue> {
    plain_engine_with(subject, settings())
}

/// The same, with `settings`.
fn plain_engine_with<S: Subject>(
    subject: &S,
    settings: Settings,
) -> Engine<S::Backend, S::Model, (), <S::Backend as Backend>::Queue> {
    let Loaded {
        backend,
        model,
        config,
        state,
    } = subject.model();
    let queue = backend.new_queue().unwrap();
    Engine::new(backend, model, config, state, queue, (), settings, ()).unwrap()
}

/// An engine whose experts are split by a pass over links `L`, guessed by `G`, its replies coming back as `M` says.
type Split<S, L, G = (), M = Copied> = SplitOver<S, Linked<<S as Subject>::Backend, L, M>, G>;

/// An engine whose experts are split by a pass over the provider `P`, guessed by `G`.
type SplitOver<S, P, G = ()> = Engine<
    <S as Subject>::Backend,
    <S as Routed>::Shared,
    ExpertParallel<
        <S as Subject>::Backend,
        <S as Routed>::Experts,
        P,
        Arc<<S as Routed>::Store>,
        G,
    >,
    <<S as Subject>::Backend as Backend>::Queue,
>;

/// An engine of `sharing` on the rank that routes, whose experts `placement` gives to `provider`'s targets.
fn engine_over<S: Routed, P: Provides<S::Backend>>(
    sharing: Sharing<S>,
    placement: &Placement,
    provider: P,
) -> SplitOver<S, P> {
    let parts = (placement, Arc::new(provider));
    engine_guessing::<S, P, ()>(sharing, parts, |_| (), settings())
}

/// The same, guessed by what `guesses` makes of its store, with `settings`.
fn engine_guessing<S: Routed, P: Provides<S::Backend>, G: Guesses + 'static>(
    (loaded, store): Sharing<S>,
    (placement, provider): (&Placement, Arc<P>),
    guesses: impl FnOnce(Arc<S::Store>) -> G,
    settings: Settings,
) -> SplitOver<S, P, G> {
    let Loaded {
        backend,
        model,
        config,
        state,
    } = loaded;
    let guesses = guesses(Arc::clone(&store));
    let pass = ExpertParallel::new(Arc::clone(&backend), placement.clone(), provider, store)
        .guessing(guesses);
    let queue = backend.new_queue().unwrap();
    Engine::new(backend, model, config, state, queue, pass, settings, ()).unwrap()
}

/// An engine of `shared` on the rank that routes, whose experts `placement` splits over `links`, guessed by what `guesses` makes
/// of its store, its replies coming back as `M` says.
fn split<S, L, G, M>(
    sharing: Sharing<S>,
    placement: &Placement,
    links: BTreeMap<u16, L>,
    guesses: impl FnOnce(Arc<S::Store>) -> G,
) -> Split<S, L, G, M>
where
    S: Routed,
    L: Requests + 'static,
    G: Guesses + 'static,
    M: Exchange<S::Backend, L>,
{
    split_with::<S, L, G, M>(sharing, (placement, links), guesses, settings())
}

/// The same, with `settings`.
fn split_with<S, L, G, M>(
    sharing: Sharing<S>,
    (placement, links): (&Placement, BTreeMap<u16, L>),
    guesses: impl FnOnce(Arc<S::Store>) -> G,
    settings: Settings,
) -> Split<S, L, G, M>
where
    S: Routed,
    L: Requests + 'static,
    G: Guesses + 'static,
    M: Exchange<S::Backend, L>,
{
    let parts = (placement, Arc::new(Linked::exchanging(links)));
    engine_guessing::<S, _, G>(sharing, parts, guesses, settings)
}

/// The same, as a token engine.
fn plain<S: Subject>(subject: &S) -> impl TokenEngine {
    plain_engine(subject)
}

/// Each layer of `catalog`, and how many experts it has.
fn layers<X: Experts>(catalog: &ExpertCatalog<X>) -> Vec<(u16, usize)> {
    (catalog.layers())
        .map(|(layer, experts)| (layer, experts.count()))
        .collect()
}

/// Every expert of the subject's catalog where `rule` says, the routing rank 0.
fn placed<S: Routed>(subject: &S, rule: impl Fn(ExpertKey) -> u16) -> Placement {
    Placement::by_rule(0, layers(&subject.catalog()), rule)
}

/// How many experts a layer of the subject's has.
fn experts<S: Routed>(subject: &S) -> usize {
    layers(&subject.catalog())[0].1
}

/// `n` greedy picks of `engine`, each after `before` looks at it.
fn decoded<E: TokenEngine>(engine: &mut E, n: usize, before: &mut impl FnMut(&E)) -> Vec<u32> {
    (0..n)
        .map(|_| {
            before(engine);
            let pick = engine.decode(&Chooser::greedy(), &Limit::None).unwrap();
            pick.token
        })
        .collect()
}

/// The picks of reading the subject's prompt and decoding, then of a follow-up and more decoding.
fn conversation<S: Subject>(subject: &S, engine: &mut impl TokenEngine) -> Vec<u32> {
    conversation_with(subject, engine, |_| ())
}

/// The same, `before` looking at the engine before each pick.
fn conversation_with<S: Subject, E: TokenEngine>(
    subject: &S,
    engine: &mut E,
    mut before: impl FnMut(&E),
) -> Vec<u32> {
    let tokens = prompt(subject);
    let greedy = Chooser::greedy();
    engine.read(&tokens, &greedy, &Limit::None).unwrap();
    let mut picks = decoded(engine, 3, &mut before);
    let follow = [&tokens[..], &picks, &[7 % subject.vocab(), 2]].concat();
    engine.read(&follow, &greedy, &Limit::None).unwrap();
    picks.extend(decoded(engine, 3, &mut before));
    picks
}

/// The picks of reading the subject's whole prompt in one step, then decoding six tokens.
fn whole_prompt<S: Subject>(subject: &S, engine: &mut impl TokenEngine) -> Vec<u32> {
    whole_prompt_with(subject, engine, |_| ())
}

/// The same, `before` looking at the engine before each pick.
fn whole_prompt_with<S: Subject, E: TokenEngine>(
    subject: &S,
    engine: &mut E,
    mut before: impl FnMut(&E),
) -> Vec<u32> {
    let greedy = Chooser::greedy();
    engine
        .read(&subject.prompt(), &greedy, &Limit::None)
        .unwrap();
    decoded(engine, 6, &mut before)
}

/// How a suite talks to an engine: a conversation, its prompt read in chunks of 4, then a follow-up; or the subject's whole prompt
/// in one step, then six tokens decoded one after another.
#[derive(Clone, Copy, Debug)]
enum Talk {
    Conversation,
    WholePrompt,
}

impl Talk {
    /// Both.
    const BOTH: [Self; 2] = [Self::Conversation, Self::WholePrompt];

    /// The settings its engines read with.
    fn settings<S: Subject>(self, subject: &S) -> Settings {
        match self {
            Self::Conversation => settings(),
            Self::WholePrompt => one_step(subject),
        }
    }

    /// Its picks of `engine`, `before` looking at the engine before each.
    fn picks<S: Subject, E: TokenEngine>(
        self,
        subject: &S,
        engine: &mut E,
        before: impl FnMut(&E),
    ) -> Vec<u32> {
        match self {
            Self::Conversation => conversation_with(subject, engine, before),
            Self::WholePrompt => whole_prompt_with(subject, engine, before),
        }
    }

    /// The plain engine's picks.
    fn plain<S: Subject>(self, subject: &S) -> Vec<u32> {
        let mut engine = plain_engine_with(subject, self.settings(subject));
        self.picks(subject, &mut engine, |_| ())
    }
}

/// Settings that read a prompt of the subject's in one step.
fn one_step<S: Subject>(subject: &S) -> Settings {
    Settings {
        chunk: subject.prompt().len(),
        ..settings()
    }
}

/// The next layers' experts, the next one's all from a prompt, measuring rows that pick `top`.
fn near(experts: usize, top: usize) -> Far {
    Far {
        counts: vec![experts, 2],
        per_row: false,
        every_row: true,
        many: 4,
        keep_late: true,
        measure: Some(top),
    }
}

/// How serving ranks behave.
#[derive(Clone, Copy, Default)]
struct How {
    /// Replies wait, the more the lower the rank, so they come back in reverse order.
    late: bool,
    /// Each rank fails its first request.
    fail_first: bool,
}

/// A serving rank: answers only for the experts that the placement gives it.
struct Serving<V> {
    link: V,
    rank: u16,
    placement: Placement,
    delay: Duration,
    fail_first: AtomicBool,
}

impl<V: Serves> Serves for Serving<V> {
    type Request = V::Request;

    fn next(&self, until: Option<Instant>) -> Result<Option<Self::Request>> {
        let Some(request) = self.link.next(until)? else {
            return Ok(None);
        };
        let asked = crate::unpack(request.bytes()).unwrap();
        let theirs = |&(_, expert): &(_, u16)| {
            let key = ExpertKey {
                layer: asked.layer,
                expert,
            };
            self.placement.owner(key) != self.rank
        };
        if asked.picks.picks.iter().any(theirs) {
            let error = PlacementError::Owner;
            self.link.fail(request, &error.to_string())?;
            return Err(Error::request(error));
        }
        Ok(Some(request))
    }

    fn reply(&self, request: Self::Request, reply: &[u8]) -> Result<()> {
        thread::sleep(self.delay);
        if self.fail_first.swap(false, Ordering::Relaxed) {
            return self.link.fail(request, "on purpose");
        }
        self.link.reply(request, reply)
    }

    fn fail(&self, request: Self::Request, why: &str) -> Result<()> {
        self.link.fail(request, why)
    }

    fn abort(&self, why: &str) {
        self.link.abort(why);
    }

    fn lost(&self) -> Option<Error> {
        self.link.lost()
    }
}

/// Ranks `1..ranks`, each serving the experts `placement` gives it from a store of its own, told of what it serves by `guesses` if
/// it makes a guesser: the links to ask them over, and each's count of requests it answered and what its guesser counted.
#[expect(clippy::type_complexity, reason = "links to ranks, and how each went")]
fn serving<S, K, G>(
    Over(subject, links): &Over<S, K>,
    (ranks, placement, how): (u16, &Placement, How),
    guesses: impl Fn(Arc<S::Store>, u16) -> Option<G>,
) -> (
    BTreeMap<u16, Arc<K::Link>>,
    Vec<thread::JoinHandle<(usize, Option<[u64; 2]>)>>,
)
where
    S: Routed,
    K: Links<S::Backend>,
    G: Guesses + Counts + Send + 'static,
{
    (1..ranks)
        .map(|rank| {
            let (link, answering) = links.link();
            let late = if how.late { ranks - rank } else { 0 };
            let serving = Serving {
                link: answering,
                rank,
                placement: placement.clone(),
                delay: Duration::from_millis(2 * u64::from(late)),
                fail_first: AtomicBool::new(how.fail_first),
            };
            let (backend, catalog, store) = (subject.backend(), subject.catalog(), subject.store());
            let store = Arc::new(store);
            let guesses = guesses(Arc::clone(&store), rank);
            let server = thread::spawn(move || {
                let queue = backend.new_queue().unwrap();
                let on = (&backend, &queue);
                let answered = match &guesses {
                    None => crate::serve_with(&serving, on, &catalog, &*store, (None, &())),
                    Some(guesses) => {
                        crate::serve_with(&serving, on, &catalog, &*store, (None, guesses))
                    }
                };
                (answered.unwrap(), guesses.map(|g| g.counted()))
            });
            ((rank, Arc::new(link)), server)
        })
        .unzip()
}

/// What a guesser counts, once it has dealt with everything it heard: what it guessed, and how much of that wasn't loaded yet.
trait Counts {
    fn counted(&self) -> [u64; 2];
}

impl<B: Backend, S> Counts for Arc<Lookahead<B, S>>
where
    S: ExpertStore<B> + Send + Sync + 'static,
{
    fn counted(&self) -> [u64; 2] {
        self.accuracy();
        self.counts()
    }
}

impl Counts for () {
    fn counted(&self) -> [u64; 2] {
        [0, 0]
    }
}

/// What each serving rank answered and counted, once `links` are stopped.
fn answered<L: Requests, T>(
    links: &BTreeMap<u16, Arc<L>>,
    servers: Vec<thread::JoinHandle<T>>,
) -> Vec<T> {
    for link in links.values() {
        link.stop(None).unwrap();
    }
    servers.into_iter().map(|s| s.join().unwrap()).collect()
}

/// A guesser of the subject's experts for `store`, of those that `rank` runs by `placement`, as `far` says.
fn lookahead<S: Routed>(
    subject: &S,
    store: Arc<S::Store>,
    (placement, rank): (&Placement, u16),
    far: Far,
) -> Arc<Lookahead<S::Backend, S::Store>> {
    let placement = placement.clone();
    let owns = move |key| placement.owner(key) == rank;
    Arc::new(Lookahead::new(store, subject.gates(), far, owns).unwrap())
}

/// All of the next layer's experts, of `experts`, from every row of a step, a prompt's at most 128 rows.
fn all_of_the_next(experts: usize) -> Far {
    Far {
        counts: vec![experts],
        per_row: false,
        every_row: true,
        many: 128,
        keep_late: true,
        measure: None,
    }
}

/// Declares the tests of [`testing::ranks`](crate::testing::ranks) on the [`Routed`](crate::testing::Routed) subject an
/// expression gives, its ranks linked in one process, each with the attributes after it.
#[macro_export]
macro_rules! ranks_suite {
    ($subject:expr $(, #[$attr:meta])* $(,)?) => {
        $crate::links_suite!($subject, $crate::testing::InProcess $(, #[$attr])*);
    };
}

/// Declares the tests of [`testing::ranks`](crate::testing::ranks) on the [`Routed`](crate::testing::Routed) subject an
/// expression gives, its ranks linked by the [`Links`](crate::testing::Links) another gives, each with the attributes after them.
#[macro_export]
macro_rules! links_suite {
    ($subject:expr, $links:expr $(, #[$attr:meta])* $(,)?) => {
        $crate::testing::tests_on! {
            [$(#[$attr])*] $crate::testing::Over($subject, $links), [$crate::testing::ranks]:
            experts_split_between_ranks_give_the_single_ranks_tokens,
            a_whole_prompt_then_decoding_split_over_ranks_gives_one_ranks_tokens,
            replies_that_come_late_are_waited_for,
            a_failed_reply_fails_the_read_and_a_retry_gives_the_same,
            a_step_that_fails_after_sending_leaves_nothing_behind,
            one_rank_without_a_guesser_plans_as_the_plain_engine,
            each_layers_gate_picks_what_its_route_picks,
            experts_guessed_ahead_on_both_ranks_change_no_tokens,
            experts_guessed_on_one_rank_change_no_tokens,
            a_guesser_of_nothing_only_splits,
        }
    };
}

/// Declares the tests of [`testing::drafting`](crate::testing::drafting) on the
/// [`RoutedDrafting`](crate::testing::RoutedDrafting) subject an expression gives, its ranks linked in one process, each with the
/// attributes after it.
#[macro_export]
macro_rules! drafting_ranks_suite {
    ($subject:expr $(, #[$attr:meta])* $(,)?) => {
        $crate::testing::tests_on! {
            [$(#[$attr])*] $crate::testing::Over($subject, $crate::testing::InProcess),
            [$crate::testing::drafting]:
            both_guesses_on_both_ranks_change_no_tokens,
            both_guesses_on_one_rank_change_no_tokens,
        }
    };
}

/// Declares the tests of [`testing::needed`](crate::testing::needed) on the [`rheon_predict::testing::Subject`] an expression
/// gives, each with the attributes after it. Its routers must have two layers.
#[macro_export]
macro_rules! needed_suite {
    ($subject:expr $(, #[$attr:meta])* $(,)?) => {
        $crate::testing::tests_on! {
            [$(#[$attr])*] $subject, [$crate::testing::needed]:
            guesses_give_way_to_what_is_needed,
        }
    };
}

/// Declares the tests of [`testing::backward`](crate::testing::backward) on the [`Trained`](crate::testing::Trained) subject an
/// expression gives, each with the attributes after it.
#[macro_export]
macro_rules! backward_suite {
    ($subject:expr $(, #[$attr:meta])* $(,)?) => {
        $crate::testing::tests_on! {
            [$(#[$attr])*] $subject, [$crate::testing::backward]:
            every_trained_stage_of_a_prompt_has_a_backward_on_one_rank_and_several,
        }
    };
}

/// Declares the tests of [`testing::landing`](crate::testing::landing) on the [`Routed`](crate::testing::Routed) subject an
/// expression gives, its ranks linked by the [`Landed`](crate::testing::landing::Landed) links another gives, each with the
/// attributes after them.
#[macro_export]
macro_rules! landing_suite {
    ($subject:expr, $links:expr $(, #[$attr:meta])* $(,)?) => {
        $crate::testing::tests_on! {
            [$(#[$attr])*] $crate::testing::Over($subject, $links), [$crate::testing::landing]:
            replies_that_land_give_the_single_ranks_tokens,
            a_step_that_fails_after_sending_leaves_no_reply_that_lands_behind,
        }
    };
}
