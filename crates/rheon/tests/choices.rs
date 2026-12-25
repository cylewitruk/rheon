//! Each part of an engine that the builder takes a choice of, chosen otherwise than by default: the store's rule, its reader and the
//! store itself, the guesser and what assigns experts. Over the made-up family, alone and with two ranks in one process, each gives the
//! tokens of the builder's own choices. What is defined here uses only what another crate could.

#![cfg(unix)]

use rheon::{
    builder::{
        BuildError, LinkedExperts,
        placement::{CannotRun, PlacementError},
    },
    parallel_expert::ObservationError,
    ranks::RankError,
    settings::Error as SettingsError,
    testing::cores,
};
use rheon_testing::cause;
use std::{
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    thread,
};

use rheon::{
    Activations, Backend, DType, Dense, Engine, Error, ExpertCatalog, ExpertKey, ExpertStore,
    Experts, FromFiles, Guesses, Lease, Need, Observing, Priority, Result, Routing, TensorSource,
    builder::{
        guesser::{GuessFor, MakeGuesser, NoGuesses},
        placement::{AssignExperts, HelperShare, Offer, Owners},
        sections::SourceSettings,
        store::{Disks, ExpertFiles, Faded, Made, MakeReader, MakeStore, OnDemand},
    },
    experts_ssd as ssd,
    experts_store::{Fading, Hosted, Most, Popular, Popularity, Reader as _, Recent, Resident},
    family::{ExpertSource, Tensors},
    safetensors::Checkpoint,
    settings::{Layers, Section, Settings},
    testing::{
        Config, MadeUpRouted, MadeUpStaying, ROUTED, ROUTED_PRESET, WithoutRouters, folder_of,
        picks,
    },
    transport::inproc,
};
use serde::{Deserialize, Serialize};

/// Failure produced by this test fixture.
#[derive(Debug, thiserror::Error)]
enum FixtureError {
    /// Too many resident experts.
    #[error("{actual} experts, of at most {limit} resident")]
    Capacity {
        /// Observed value.
        actual: usize,
        /// Upper bound.
        limit: usize,
    },
    /// The gate refused this layer.
    #[error("no gate fits layer {layer}'s rows")]
    Gate {
        /// Layer index.
        layer: u16,
    },
}

/// The prompt every run reads.
const PROMPT: [u32; 10] = [1, 70, 33, 202, 8, 104, 6, 1, 33, 250];
/// Tokens decoded after it, at most.
const NEW: usize = 12;

/// `preset` with each of `changes`.
fn settings_of(preset: &'static str, changes: &[&str]) -> Settings {
    let layers = (changes.iter()).try_fold(Layers::new().toml(preset), |layers, change| {
        layers.change(change)
    });
    layers.unwrap().settings().unwrap()
}

/// The made-up family's preset with each of `changes`.
fn settings(changes: &[&str]) -> Settings {
    settings_of(ROUTED_PRESET, changes)
}

/// The model `$model` in `$dir` alone, with `$settings` and what `$choose` chooses: its picks.
macro_rules! alone {
    ($model:ty, $dir:expr, $settings:expr, $choose:expr) => {{
        let tensors = Checkpoint::read($dir).unwrap();
        let mut ready = Engine::for_model::<$model>()
            .with_tensors(Tensors::new($dir, &tensors).stored_as::<Dense>())
            .on(&cores())
            .with_experts($choose)
            .with_settings($settings)
            .build()
            .unwrap();
        let got = picks(ready.engine(), &PROMPT, NEW);
        ready.finish(Ok(())).unwrap();
        got
    }};
}

/// Two ranks over the folders `$lead` and `$helper`, both with `$settings` and what `$choose` chooses, and who runs what as `$place`
/// says: the routing rank's picks, and what the serving rank did, or why each failed.
macro_rules! two_ranks {
    (($lead:expr, $helper:expr), $settings:expr, $choose:expr, $place:expr) => {
        two_ranks!(MadeUpRouted: ($lead, $helper), $settings, $choose, $place)
    };
    ($model:ty: ($lead:expr, $helper:expr), $settings:expr, $choose:expr, $place:expr) => {{
        let (asks, answers) = inproc::link();
        let (lead, helper): (&Path, &Path) = ($lead, $helper);
        let (tensors, theirs) = (
            Checkpoint::read(lead).unwrap(),
            Checkpoint::read(helper).unwrap(),
        );
        thread::scope(|scope| {
            let serving = scope.spawn(|| {
                Engine::for_model::<$model>()
                    .with_tensors(Tensors::new(helper, &theirs).stored_as::<Dense>())
                    .on(&cores())
                    .with_experts($choose)
                    .serving_over(answers)
                    .with_settings($settings)
                    .serve_experts()
            });
            let routing = Engine::for_model::<$model>()
                .with_tensors(Tensors::new(lead, &tensors).stored_as::<Dense>())
                .on(&cores())
                .with_experts($choose)
                .with_experts(|experts| experts.provided_by(LinkedExperts::over(asks).placed_by($place)))
                .with_settings($settings)
                .build()
                .and_then(|mut ready| {
                    let got = picks(ready.engine(), &PROMPT, NEW);
                    ready.finish(Ok(got)).map_err(Into::into)
                });
            (routing, serving.join().unwrap())
        })
    }};
}

/// The picks of the builder's own choices.
fn by_default(dir: &Path) -> Vec<u8> {
    alone!(MadeUpRouted, dir, settings(&[]), |experts| experts)
}

/// Checks that `$choose`'s choices give the tokens of the builder's own, alone and over two ranks that each run half of the experts,
/// with `$settings`.
macro_rules! same_tokens {
    ($settings:expr, $choose:expr) => {{
        let made = MadeUpRouted::folder();
        let want = by_default(&made.0);
        let got = alone!(MadeUpRouted, &made.0, $settings, $choose);
        assert_eq!(got, want);
        let (got, served) = two_ranks!((&made.0, &made.0), $settings, $choose, HelperShare);
        assert_eq!(got.unwrap(), want);
        let served = served.unwrap();
        assert!(served.answered > 0, "{served:?}");
        served
    }};
}

/// A rule that keeps the two experts used most, and among the others `K`'s.
fn popular() -> Popular<Recent> {
    let by = Popularity {
        most: Most::Experts(2),
        fading: Fading {
            half_lives: [8.0, 32.0],
            weight: 0.2,
        },
        every: 2,
        margin: 1.5,
        ready: false,
    };
    Popular::new(by, Recent::default()).unwrap()
}

#[test]
fn a_store_keeps_by_the_rule_it_is_given() {
    // Room for a layer's experts, so that what is kept matters.
    let short = || settings(&["store.slots=6", "store.fading=[8.0, 32.0, 0.2]"]);
    same_tokens!(short(), |experts| experts
        .cached_in(OnDemand::keeping(Faded)));
    same_tokens!(short(), |experts| experts
        .cached_in(OnDemand::keeping(Recent::default())));
    let served = same_tokens!(short(), |experts| experts
        .cached_in(OnDemand::keeping(popular()))
        .without_guesses());
    assert_eq!(served.guessed, None);
    assert_eq!(served.room[0], 6);
}

/// Keeps so many bytes of records in host memory, between the store and the disks.
struct InMemory(usize);

impl<X: Experts, T> MakeReader<X, T> for InMemory {
    type Settings = SourceSettings;
    type Reader = Hosted<ssd::Disks<X>>;

    fn open(self, files: ExpertFiles<'_, X, T>, settings: &SourceSettings) -> Result<Self::Reader> {
        let disks = Disks.open(files, settings)?;
        Ok(Hosted::new(disks, self.0))
    }
}

#[test]
fn a_store_reads_with_the_reader_it_is_given() {
    let short = || settings(&["store.slots=6"]);
    let served = same_tokens!(short(), |experts| experts
        .cached_in(OnDemand::keeping(Faded).reading(InMemory(1 << 20))));
    // It doesn't say what it read.
    assert_eq!(served.read, [0; 0]);
}

/// Holds every expert its rank runs for good: as many as `resident.most`.
struct Every;

#[derive(Clone, Debug, Deserialize, Serialize)]
struct EverySettings {
    /// The most experts it holds.
    most: usize,
}

impl Section for EverySettings {
    const NAME: &'static str = "resident";
}

/// The store that [`Every`] makes, and its room.
struct EveryStore<B: Backend>(Resident<B>, [usize; 2]);

impl<B: Backend> ExpertStore<B> for EveryStore<B> {
    fn request(&self, layer: u16, ids: &[u16], prio: Priority) -> Result<Vec<Lease<B>>> {
        self.0.request(layer, ids, prio)
    }

    fn stay(&self, layer: u16) -> Result<Vec<Lease<B>>> {
        self.0.stay(layer)
    }
}

impl<B: Backend, X: Experts, T> MakeStore<B, X, T> for Every {
    type Settings = EverySettings;
    type Opened = ssd::Disks<X>;
    type Store = EveryStore<B>;

    fn open(self, files: ExpertFiles<'_, X, T>, _: &EverySettings) -> Result<ssd::Disks<X>> {
        Disks.open(files, &SourceSettings::default())
    }

    fn has(opened: &ssd::Disks<X>, key: ExpertKey) -> bool {
        opened.has(key)
    }

    fn size(opened: &ssd::Disks<X>, owned: &[ExpertKey], _: &EverySettings) -> Result<[usize; 2]> {
        Ok([owned.len(), opened.size()])
    }

    fn make(
        opened: ssd::Disks<X>,
        backend: &Arc<B>,
        owned: &[ExpertKey],
        settings: &EverySettings,
    ) -> Result<Made<EveryStore<B>>> {
        if owned.len() > settings.most {
            return Err(Error::request(FixtureError::Capacity {
                actual: owned.len(),
                limit: settings.most,
            }));
        }
        let room = [owned.len(), opened.size()];
        let resident = Resident::load(&**backend, &opened, owned.iter().copied())?;
        Ok(Made {
            store: Arc::new(EveryStore(resident, room)),
            stays: true,
            saved: None,
        })
    }

    fn room(store: &EveryStore<B>) -> [usize; 2] {
        store.1
    }
}

#[test]
fn a_store_of_its_own_is_told_what_its_rank_runs_and_reads_its_own_settings() {
    // No `[store]`: nothing reads one.
    let resident = || {
        settings_of(
            "[resident]\nmost = 12\n[placement]\nhelper_share = 0.5",
            &[],
        )
    };
    let served = same_tokens!(resident(), |experts| experts.cached_in(Every));
    // The serving rank holds what the placement gives it, and no more.
    assert!((1..12).contains(&served.room[0]), "{served:?}");
    // Its experts stay: where the backend routes on the device, no route lands; and none is guessed.
    let made = MadeUpStaying::folder();
    let want = alone!(MadeUpStaying, &made.0, settings(&[]), |experts| experts);
    let guessing = settings_of("[resident]\nmost = 12\n[guesses]\nahead = [3]", &[]);
    let tensors = Checkpoint::read(&made.0).unwrap();
    let mut ready = Engine::for_model::<MadeUpStaying>()
        .with_tensors(Tensors::new(&made.0, &tensors).stored_as::<Dense>())
        .on(&cores())
        .with_experts(|experts| experts.cached_in(Every))
        .with_settings(guessing)
        .build()
        .unwrap();
    assert_eq!(picks(ready.engine(), &PROMPT, NEW), want);
    assert_eq!((ready.room()[0], ready.guessed()), (12, None));
    assert_eq!(ready.landings().unwrap()[0], 0);
    ready.finish(Ok(())).unwrap();
    // Its settings are read before anything else is, and what it refuses fails the build.
    let build = |given: &'static str| {
        let refused = Engine::for_model::<MadeUpStaying>()
            .with_tensors(Tensors::new(&made.0, &tensors).stored_as::<Dense>())
            .on(&cores())
            .with_experts(|experts| experts.cached_in(Every))
            .with_settings(settings_of(given, &[]))
            .build()
            .map(drop);
        refused.unwrap_err()
    };
    std::assert_matches!(
        build(""),
        BuildError::Settings(SettingsError::Setting { path, .. })
            if path == "resident"
    );
    let error = build("[resident]\nmost = 11");
    std::assert_matches!(
        cause(&error),
        FixtureError::Capacity {
            actual: 12,
            limit: 11
        }
    );
}

/// Makes a guesser that guesses nothing, and counts the layers that asked for their experts.
struct Watch;

/// The layers that asked.
#[derive(Default)]
struct Watching(AtomicU64);

/// It reads nothing.
impl Guesses for Watching {
    fn observing(&self) -> Observing {
        Observing::NOTHING
    }

    fn asked(&self, _: u16) {
        self.0.fetch_add(1, Ordering::Relaxed);
    }
}

/// For any model: it reads nothing of it.
impl<B, S, M, Q> MakeGuesser<B, S, M, Q> for Watch
where
    B: Backend,
    S: ExpertStore<B> + 'static,
    M: ExpertSource<Q>,
    Q: FromFiles,
{
    type Settings = ();
    type Guesses = Watching;

    fn guesser<'a, T: TensorSource + 'a>(
        self,
        _: &GuessFor<'_, S>,
        _: &M::Prepared<'a, T>,
        (): &(),
    ) -> Result<Option<Watching>> {
        Ok(Some(Watching::default()))
    }

    fn counts(guesses: &Watching) -> [u64; 2] {
        [guesses.0.load(Ordering::Relaxed), 0]
    }
}

#[test]
#[expect(
    clippy::redundant_closure_for_method_calls,
    reason = "as a caller writes it"
)]
fn a_rank_guesses_with_what_it_is_given_or_not_at_all() {
    let guessing = || settings(&["guesses.ahead=[3]", "guesses.many=1"]);
    let served = same_tokens!(guessing(), |experts| experts.guessed_by(Watch));
    let [asked, _] = served.guessed.expect("a guesser");
    assert_eq!(
        asked, served.answered as u64,
        "a request asks for a layer's"
    );
    // It is told to guess ahead, and isn't asked to.
    let served = same_tokens!(guessing(), |experts| experts.without_guesses());
    assert_eq!(served.guessed, None);
}

#[test]
fn a_guesser_that_reads_no_router_guesses_for_a_model_without_routers() {
    let guessing = || settings(&["guesses.ahead=[3]", "guesses.many=1"]);
    let made = MadeUpRouted::folder();
    let want = by_default(&made.0);

    // Alone: it is told of each layer that asks.
    let tensors = Checkpoint::read(&made.0).unwrap();
    let mut ready = Engine::for_model::<WithoutRouters<MadeUpRouted>>()
        .with_tensors(Tensors::new(&made.0, &tensors).stored_as::<Dense>())
        .on(&cores())
        .with_experts(|experts| experts.guessed_by(Watch))
        .with_settings(guessing())
        .build()
        .unwrap();
    let got = picks(ready.engine(), &PROMPT, NEW);
    let [asked, _] = ready.guessed().expect("a guesser");
    ready.finish(Ok(())).unwrap();
    assert_eq!(got, want);
    assert!(asked > 0, "no layer asked");

    let (got, served) = two_ranks!(
        WithoutRouters<MadeUpRouted>: (&made.0, &made.0),
        guessing(),
        |experts| experts.guessed_by(Watch),
        HelperShare
    );
    assert_eq!(got.unwrap(), want);
    // Over two ranks: on the rank that serves, of each request.
    let served = served.unwrap();
    assert!(served.answered > 0, "{served:?}");
    let [asked, _] = served.guessed.expect("a guesser");
    assert_eq!(
        asked, served.answered as u64,
        "a request asks for a layer's"
    );
}

/// Makes a guesser that guesses if `on`, observes as it says, counts the routes it is shown and the layers that ask, and, if it
/// refuses, can't score any layer's router rows. It fails a run that shows it what it doesn't observe.
#[derive(Clone, Copy)]
struct Observe {
    on: bool,
    observing: Observing,
    refuses: bool,
}

/// What such a guesser does.
struct Observer {
    made: Observe,
    picked: AtomicU64,
    asked: AtomicU64,
}

impl Guesses for Observer {
    fn on(&self) -> bool {
        self.made.on
    }

    fn observing(&self) -> Observing {
        self.made.observing
    }

    fn asked(&self, _: u16) {
        self.asked.fetch_add(1, Ordering::Relaxed);
    }

    fn saw(&self, layer: u16, _: &[u8], _: DType, _: usize) {
        assert!(
            self.made.on && self.made.observing.router_input,
            "shown layer {layer}'s router rows unasked"
        );
    }

    fn accepts(&self, layer: u16, _: Activations) -> Result<()> {
        if self.made.refuses {
            return Err(Error::request(FixtureError::Gate { layer }));
        }
        Ok(())
    }

    fn picked(&self, layer: u16, _: &Routing) {
        assert!(
            self.made.on && self.made.observing.picks != Need::No,
            "shown layer {layer}'s route unasked"
        );
        self.picked.fetch_add(1, Ordering::Relaxed);
    }
}

impl<B, S, M, Q> MakeGuesser<B, S, M, Q> for Observe
where
    B: Backend,
    S: ExpertStore<B> + 'static,
    M: ExpertSource<Q>,
    Q: FromFiles,
{
    type Settings = ();
    type Guesses = Observer;

    fn guesser<'a, T: TensorSource + 'a>(
        self,
        _: &GuessFor<'_, S>,
        _: &M::Prepared<'a, T>,
        (): &(),
    ) -> Result<Option<Observer>> {
        Ok(Some(Observer {
            made: self,
            picked: AtomicU64::new(0),
            asked: AtomicU64::new(0),
        }))
    }

    /// The routes it was shown, and the layers that asked.
    fn counts(guesses: &Observer) -> [u64; 2] {
        let count = |counted: &AtomicU64| counted.load(Ordering::Relaxed);
        [count(&guesses.picked), count(&guesses.asked)]
    }
}

/// The router's rows, of which it can score none.
const REFUSING: Observe = Observe {
    on: true,
    observing: Observing {
        router_input: true,
        picks: Need::No,
    },
    refuses: true,
};

/// The same, guessing nothing.
const OFF: Observe = Observe {
    on: false,
    ..REFUSING
};

/// Each layer's whole route, as `picks` says.
const fn routes(picks: Need) -> Observe {
    Observe {
        on: true,
        observing: Observing {
            router_input: false,
            picks,
        },
        refuses: false,
    }
}

/// Two ranks over the made-up model's folder, the rank that routes guessing as `$lead` makes it and the one that serves as `$helper`
/// does: what the rank that routes was shown, or why it failed, and what the one that serves did.
macro_rules! guessed_on_two {
    ($lead:expr, $helper:expr) => {{
        let made = MadeUpRouted::folder();
        let (asks, answers) = inproc::link();
        let tensors = Checkpoint::read(&made.0).unwrap();
        let folder = || Tensors::new(&made.0, &tensors).stored_as::<Dense>();
        thread::scope(|scope| {
            let serving = scope.spawn(|| {
                Engine::for_model::<MadeUpRouted>()
                    .with_tensors(folder())
                    .on(&cores())
                    .with_experts(|experts| experts.guessed_by($helper))
                    .serving_over(answers)
                    .with_settings(settings(&[]))
                    .serve_experts()
            });
            let routing = Engine::for_model::<MadeUpRouted>()
                .with_tensors(folder())
                .on(&cores())
                .with_experts(|experts| experts.guessed_by($lead))
                .with_experts(|experts| experts.provided_by(LinkedExperts::over(asks)))
                .with_settings(settings(&[]))
                .build()
                .and_then(|mut ready| {
                    picks(ready.engine(), &PROMPT, NEW);
                    let shown = ready.guessed();
                    ready.finish(Ok(shown)).map_err(Into::into)
                });
            (routing, serving.join().unwrap())
        })
    }};
}

#[test]
fn a_guesser_whose_gates_dont_fit_the_routers_rows_is_refused_when_built_unless_it_guesses_nothing()
{
    // On the rank that routes, alone.
    let made = MadeUpRouted::folder();
    let tensors = Checkpoint::read(&made.0).unwrap();
    let built = Engine::for_model::<MadeUpRouted>()
        .with_tensors(Tensors::new(&made.0, &tensors).stored_as::<Dense>())
        .on(&cores())
        .with_experts(|experts| experts.guessed_by(REFUSING))
        .with_settings(settings(&[]))
        .build();
    std::assert_matches!(
        cause(&built.map(drop).unwrap_err()),
        FixtureError::Gate { layer: 0 }
    );

    // On the rank that serves: the rank that routes is refused, naming it and the layer.
    let (routing, _) = guessed_on_two!(NoGuesses, REFUSING);
    std::assert_matches!(
        cause(&routing.unwrap_err()),
        ObservationError::Score {
            peer: 1,
            layer: 0,
            ..
        }
    );

    // One that guesses nothing is held to nothing, on either rank.
    let (routing, served) = guessed_on_two!(OFF, OFF);
    assert_eq!(routing.unwrap(), Some([0, 0]));
    assert_eq!(served.unwrap().guessed, Some([0, 0]));
}

#[test]
fn whole_routes_are_shown_on_the_rank_that_routes_and_optional_elsewhere() {
    // Required on the rank that routes: shown each layer's, and no rows.
    let (routing, served) = guessed_on_two!(routes(Need::Required), NoGuesses);
    let [shown, asked] = routing.unwrap().expect("a guesser");
    assert!(shown > 0 && asked > 0);
    assert!(served.unwrap().answered > 0);

    // Observing nothing on either: told which layers ask, and shown nothing.
    let (routing, served) = guessed_on_two!(routes(Need::No), routes(Need::No));
    let [shown, asked] = routing.unwrap().expect("a guesser");
    assert_eq!(shown, 0);
    assert!(asked > 0);
    let [shown, asked] = served.unwrap().guessed.expect("a guesser");
    assert_eq!(shown, 0);
    assert!(asked > 0);

    // Optional on the rank that serves: it serves, and is shown no route and no rows.
    let (routing, served) = guessed_on_two!(NoGuesses, routes(Need::Optional));
    routing.unwrap();
    let served = served.unwrap();
    assert!(served.answered > 0, "{served:?}");
    let [shown, asked] = served.guessed.expect("a guesser");
    assert_eq!(shown, 0);
    assert_eq!(asked, served.answered as u64);

    // Required there: refused.
    let (routing, _) = guessed_on_two!(NoGuesses, routes(Need::Required));
    std::assert_matches!(
        cause(&routing.unwrap_err()),
        ObservationError::Whole { peer: 1 }
    );
}

/// A placement written out.
#[derive(Clone)]
struct Written(Owners);

impl AssignExperts for Written {
    type Settings = ();

    fn assign<X: Experts>(self, _: &ExpertCatalog<X>, _: &[Offer], (): &()) -> Result<Owners> {
        Ok(self.0)
    }
}

#[test]
fn experts_run_where_a_placement_written_out_says() {
    let made = MadeUpRouted::folder();
    let want = by_default(&made.0);
    let written = |owners: [Vec<u16>; 2]| Written((0..).zip(owners).collect());
    let uneven = written([vec![0, 1, 1, 0, 1, 0], vec![1; 6]]);
    let (got, served) = two_ranks!(
        (&made.0, &made.0),
        settings(&[]),
        |experts| experts,
        uneven.clone()
    );
    assert_eq!(got.unwrap(), want);
    assert!(served.unwrap().answered > 0);
    // Refused on the rank that routes, which lets the other go: a rank that isn't there, an expert left out, and one given to the
    // rank that routes, whose disks lack it.
    let lacks = |name: &str| name.starts_with("layers.0.experts.2.");
    let part = folder_of(&Config::routed(), ROUTED, lacks);
    let invalid = |lead: &Path, owners| {
        let placed = written(owners);
        let (got, served) = two_ranks!(
            (lead, &made.0),
            settings(&[]),
            |experts| experts,
            placed.clone()
        );
        std::assert_matches!(cause(&served.unwrap_err()), RankError::Stopped);
        got.unwrap_err()
    };
    std::assert_matches!(
        invalid(&made.0, [vec![0, 1, 2, 0, 1, 0], vec![1; 6]]),
        BuildError::Placement(PlacementError::Unknown {
            layer: 0,
            expert: 2,
            rank: 2,
            ranks: 2
        })
    );
    std::assert_matches!(
        invalid(&made.0, [vec![0; 6], vec![1; 5]]),
        BuildError::Placement(PlacementError::Unassigned {
            layer: 1,
            expert: 5
        })
    );
    std::assert_matches!(
        invalid(&part.0, [vec![0; 6], vec![1; 6]]),
        BuildError::Placement(PlacementError::CannotRun(CannotRun::Missing {
            target: 0,
            ..
        }))
    );
}
