//! Each part of an engine that the builder takes a choice of, chosen otherwise than by default: a cache's layout, its rule, its reader and
//! how it loads, the store itself, the guesser and what assigns experts. Over the made-up family, alone and with two ranks in one process, each gives the
//! tokens of the builder's own choices. What is defined here uses only what another crate could.

#![cfg(unix)]

use rheon::{
    builder::{
        BuildError, LinkedExperts, ServedExperts,
        placement::{CannotRun, PlacementError},
    },
    parallel_expert::ObservationError,
    testing::{chosen, cores, worker},
};
use rheon_testing::cause;
use std::{
    borrow::Cow,
    collections::BTreeSet,
    fs, io,
    ops::Range,
    path::Path,
    sync::{
        Arc, Mutex, PoisonError,
        atomic::{AtomicU64, AtomicUsize, Ordering},
    },
    thread,
};

use rheon::{
    Activations, Backend, Completion as _, DType, Dense, Engine, Error, ExpertCatalog, ExpertKey,
    ExpertStore, Experts, FromFiles, Guesses, Lease, Need, Observing, Priority, Result, Routing,
    TensorSource,
    builder::{
        guesser::{GuessFor, GuessRows, Lookahead, MakeGuesser, NoGuesses},
        placement::{AssignExperts, HelperShare, Owners, Target},
        store::{
            Arena, Disks, ExpertFiles, Faded, LoadingStrategy, Made, MakeReader, MakeStore,
            OnDemand, SizedSlots,
        },
    },
    cluster::gib,
    experts_ssd as ssd,
    experts_store::{
        self as experts, Fading, Hosted, Keep, Most, Popular, Popularity, Reader, Recent, Resident,
        Room, SlotSize,
    },
    family::{ExpertSource, Tensors},
    safetensors::Checkpoint,
    testing::{
        Config, MadeUpRouted, MadeUpStaying, ROUTED, WithoutRouters, folder_of, let_go, picks,
        slots,
    },
    transport::inproc,
};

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

/// Slots for every expert.
const EVERY: u32 = 12;

/// The model `$model` in `$dir` alone, with what `$choose` chooses: its picks.
macro_rules! alone {
    ($model:ty, $dir:expr, $choose:expr) => {{
        let tensors = Checkpoint::read($dir).unwrap();
        let mut ready = Engine::for_model::<$model>()
            .with_tensors(Tensors::new($dir, &tensors).stored_as::<Dense>())
            .on(&cores())
            .with_experts($choose)
            .build()
            .unwrap();
        let got = picks(ready.engine(), &PROMPT, NEW);
        ready.finish(Ok(())).unwrap();
        got
    }};
}

/// Two ranks over the folders `$lead` and `$helper`, both with what `$choose` chooses, and who runs what as `$place` says: the routing rank's picks, and what the serving rank did, or why each failed.
macro_rules! two_ranks {
    (($lead:expr, $helper:expr), $choose:expr, $place:expr) => {
        two_ranks!(MadeUpRouted: ($lead, $helper), $choose, $place)
    };
    ($model:ty: ($lead:expr, $helper:expr), $choose:expr, $place:expr) => {{
        let (asks, answers) = inproc::link();
        let (lead, helper): (&Path, &Path) = ($lead, $helper);
        let (tensors, theirs) = (
            Checkpoint::read(lead).unwrap(),
            Checkpoint::read(helper).unwrap(),
        );
        thread::scope(|scope| {
            let serving = scope.spawn(|| {
                let tensors = Tensors::new(helper, &theirs).stored_as::<Dense>();
                let experts = chosen(ServedExperts::of_model::<$model>(tensors), $choose);
                worker(&cores(), experts).run_over(answers)
            });
            let routing = Engine::for_model::<$model>()
                .with_tensors(Tensors::new(lead, &tensors).stored_as::<Dense>())
                .on(&cores())
                .with_experts($choose)
                .with_experts(|experts| experts.provided_by(LinkedExperts::over(asks).placed_by($place)))
                .build()
                .and_then(|mut ready| {
                    let got = picks(ready.engine(), &PROMPT, NEW);
                    ready.finish(Ok(got)).map_err(Into::into)
                });
            (routing, serving.join().unwrap())
        })
    }};
}

/// The picks with room for every expert and the builder's own choices otherwise.
fn by_default(dir: &Path) -> Vec<u8> {
    alone!(MadeUpRouted, dir, |experts| experts.cached_in(slots(EVERY)))
}

/// Checks that `$choose`'s choices give the tokens of the builder's own, alone and over two ranks that each run half of the experts.
macro_rules! same_tokens {
    ($choose:expr) => {{
        let made = MadeUpRouted::folder();
        let want = by_default(&made.0);
        let got = alone!(MadeUpRouted, &made.0, $choose);
        assert_eq!(got, want);
        let (got, served) = two_ranks!((&made.0, &made.0), $choose, HelperShare::of(0.5));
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
    let faded = || {
        Faded::new()
            .with_half_lives(4.0, 16.0)
            .with_slow_weight(0.5)
    };
    same_tokens!(|experts| experts.cached_in(slots(6).evicted_by(faded())));
    same_tokens!(|experts| experts.cached_in(slots(6).evicted_by(Recent::default())));
    let served = same_tokens!(|experts| experts.cached_in(slots(6).evicted_by(popular())));
    assert_eq!(served.guessed, None);
    assert_eq!(served.room[0], 6);
}

/// Keeps so many bytes of records in host memory, between the store and the disks.
#[derive(Clone)]
struct InMemory(usize);

impl<X: Experts, T> MakeReader<X, T> for InMemory {
    type Reader = Hosted<ssd::Disks<X>>;

    fn open(self, files: ExpertFiles<'_, X, T>) -> Result<Self::Reader> {
        let disks = Disks::default().open(files)?;
        Ok(Hosted::new(disks, self.0))
    }
}

#[test]
fn a_store_reads_with_the_reader_it_is_given() {
    let served = same_tokens!(|experts| experts.cached_in(slots(6).read_by(InMemory(1 << 20))));
    // It doesn't say what it read.
    assert_eq!(served.read, [0; 0]);
}

/// Loads each expert in the request that needs it, one after another: the cache as it is.
#[derive(Clone, Default)]
struct InTurn;

impl<B: Backend> LoadingStrategy<B> for InTurn {
    type Store<R: Reader + 'static, K: Keep + 'static, L: Room<B> + 'static> =
        experts::OnDemand<B, R, K, L>;

    fn start<R: Reader + 'static, K: Keep + 'static, L: Room<B> + 'static>(
        self,
        cache: experts::OnDemand<B, R, K, L>,
        _: &[ExpertKey],
    ) -> Result<Self::Store<R, K, L>> {
        Ok(cache)
    }

    fn cache<R: Reader + 'static, K: Keep + 'static, L: Room<B> + 'static>(
        store: &Self::Store<R, K, L>,
    ) -> &experts::OnDemand<B, R, K, L> {
        store
    }
}

/// Loads the experts beside those that are needed too, of those the rank runs, on two threads, and counts those that it was given.
#[derive(Clone)]
struct WithNeighbours(Arc<AtomicUsize>);

/// The store that it makes, which holds what it loaded beside the last request.
struct Neighbours<B: Backend, R, K, L> {
    cache: experts::OnDemand<B, R, K, L>,
    owned: BTreeSet<ExpertKey>,
    beside: Mutex<Vec<Lease<B>>>,
    count: Arc<AtomicUsize>,
}

impl<B: Backend, R: Reader, K: Keep, L: Room<B>> ExpertStore<B> for Neighbours<B, R, K, L> {
    fn request(&self, layer: u16, ids: &[u16], prio: Priority) -> Result<Vec<Lease<B>>> {
        self.request_for(layer, ids, 1, &vec![1; ids.len()], prio)
    }

    fn request_for(
        &self,
        layer: u16,
        ids: &[u16],
        rows: usize,
        used: &[usize],
        prio: Priority,
    ) -> Result<Vec<Lease<B>>> {
        let mut held = self.beside.lock().unwrap_or_else(PoisonError::into_inner);
        held.clear();
        let leases = self.cache.request_for(layer, ids, rows, used, prio)?;

        let runs = |&expert: &u16| self.owned.contains(&ExpertKey { layer, expert });
        let beside: Vec<u16> = ids.iter().map(|id| id ^ 1).filter(runs).collect();
        *held = self.cache.request(layer, &beside, Priority::Prefetch)?;
        self.count.fetch_add(held.len(), Ordering::Relaxed);
        Ok(leases)
    }

    fn stay(&self, layer: u16) -> Result<Vec<Lease<B>>> {
        self.cache.stay(layer)
    }

    fn kept(&self, layer: u16, need: usize) -> Result<Vec<Lease<B>>> {
        self.cache.kept(layer, need)
    }
}

impl<B: Backend> LoadingStrategy<B> for WithNeighbours {
    type Store<R: Reader + 'static, K: Keep + 'static, L: Room<B> + 'static> =
        Neighbours<B, R, K, L>;

    fn start<R: Reader + 'static, K: Keep + 'static, L: Room<B> + 'static>(
        self,
        cache: experts::OnDemand<B, R, K, L>,
        owned: &[ExpertKey],
    ) -> Result<Self::Store<R, K, L>> {
        Ok(Neighbours {
            cache: cache.with_workers(2)?,
            owned: owned.iter().copied().collect(),
            beside: Mutex::default(),
            count: self.0,
        })
    }

    fn cache<R: Reader + 'static, K: Keep + 'static, L: Room<B> + 'static>(
        store: &Self::Store<R, K, L>,
    ) -> &experts::OnDemand<B, R, K, L> {
        &store.cache
    }
}

/// Loads every expert that the rank runs before it starts, one after another, and holds them all: so many at the most.
#[derive(Clone)]
struct AllFirst(usize);

/// The store that it makes, which nothing leaves.
struct Loaded<B: Backend, R, K, L> {
    cache: experts::OnDemand<B, R, K, L>,
    _all: Vec<Lease<B>>,
}

impl<B: Backend, R: Reader, K: Keep, L: Room<B>> ExpertStore<B> for Loaded<B, R, K, L> {
    fn request(&self, layer: u16, ids: &[u16], prio: Priority) -> Result<Vec<Lease<B>>> {
        self.cache.request(layer, ids, prio)
    }

    fn request_for(
        &self,
        layer: u16,
        ids: &[u16],
        rows: usize,
        used: &[usize],
        prio: Priority,
    ) -> Result<Vec<Lease<B>>> {
        self.cache.request_for(layer, ids, rows, used, prio)
    }

    fn stay(&self, layer: u16) -> Result<Vec<Lease<B>>> {
        self.cache.stay(layer)
    }

    fn kept(&self, layer: u16, need: usize) -> Result<Vec<Lease<B>>> {
        self.cache.kept(layer, need)
    }
}

impl<B: Backend> LoadingStrategy<B> for AllFirst {
    type Store<R: Reader + 'static, K: Keep + 'static, L: Room<B> + 'static> = Loaded<B, R, K, L>;

    fn start<R: Reader + 'static, K: Keep + 'static, L: Room<B> + 'static>(
        self,
        cache: experts::OnDemand<B, R, K, L>,
        owned: &[ExpertKey],
    ) -> Result<Self::Store<R, K, L>> {
        let Self(most) = self;
        if owned.len() > most {
            return Err(Error::request(FixtureError::Capacity {
                actual: owned.len(),
                limit: most,
            }));
        }
        let mut all = Vec::new();
        for key in owned {
            let leases = cache.request(key.layer, &[key.expert], Priority::Demand)?;
            // A lease on a load that failed would hold its slot for good.
            for lease in &leases {
                lease.loaded().wait_host()?;
            }
            all.extend(leases);
        }
        Ok(Loaded { cache, _all: all })
    }

    fn cache<R: Reader + 'static, K: Keep + 'static, L: Room<B> + 'static>(
        store: &Self::Store<R, K, L>,
    ) -> &experts::OnDemand<B, R, K, L> {
        &store.cache
    }
}

/// Drops the least recently used, and notes the most rows of a step that it was told of.
#[derive(Clone)]
struct SeesRows(Recent, Arc<AtomicUsize>);

impl Keep for SeesRows {
    fn used(&mut self, layer: u16, ids: &[u16], priority: Priority) -> bool {
        self.0.used(layer, ids, priority)
    }

    fn used_by(
        &mut self,
        layer: u16,
        rows: usize,
        uses: &[(u16, usize)],
        priority: Priority,
    ) -> bool {
        self.1.fetch_max(rows, Ordering::Relaxed);
        self.0.used_by(layer, rows, uses, priority)
    }

    fn next_to_drop(&mut self, held: &[ExpertKey]) -> usize {
        self.0.next_to_drop(held)
    }
}

/// Opens a reader that has every expert, and reads none.
#[derive(Default)]
struct Broken;

struct ReadsNone<X: Experts>(ssd::Disks<X>);

impl<X: Experts, T> MakeReader<X, T> for Broken {
    type Reader = ReadsNone<X>;

    fn open(self, files: ExpertFiles<'_, X, T>) -> Result<Self::Reader> {
        Disks::default().open(files).map(ReadsNone)
    }
}

impl<X: Experts> Reader for ReadsNone<X> {
    fn size(&self) -> usize {
        self.0.size()
    }

    fn parts(&self, key: ExpertKey) -> Result<Vec<Range<usize>>> {
        self.0.parts(key)
    }

    fn read(&self, _: ExpertKey, _: usize) -> Result<Cow<'_, [u8]>> {
        Err(Error::Io(io::ErrorKind::UnexpectedEof.into()))
    }
}

/// Strategies as unlike as can be fit in any layout: one that adds nothing to the cache, one with a store around it that asks for more, and
/// one that is done before the engine starts.
#[test]
fn a_cache_loads_by_the_strategy_it_is_given() {
    same_tokens!(|experts| experts.cached_in(slots(6).loaded_using::<InTurn>()));
    same_tokens!(|experts| experts.cached_in(Arena::with_slots(6).loaded_by(InTurn)));

    let count = Arc::new(AtomicUsize::new(0));
    same_tokens!(|experts| experts
        .cached_in(Arena::with_slots(6).loaded_by(WithNeighbours(Arc::clone(&count)))));
    assert!(count.load(Ordering::Relaxed) > 0);

    // It tells the rule how many rows use an expert, as the cache alone would.
    let rows = Arc::new(AtomicUsize::new(0));
    same_tokens!(|experts| experts.cached_in(
        slots(6)
            .evicted_by(SeesRows(Recent::default(), Arc::clone(&rows)))
            .loaded_by(WithNeighbours(Arc::clone(&count)))
    ));
    assert!(rows.load(Ordering::Relaxed) > 1);

    let served = same_tokens!(|experts| experts.cached_in(slots(EVERY).loaded_by(AllFirst(12))));
    assert!(served.read[0] > 0);

    // What it loaded first stays, so where the backend routes on the device no route lands.
    let made = MadeUpStaying::folder();
    let want = alone!(MadeUpStaying, &made.0, |experts| experts
        .cached_in(slots(EVERY)));
    let tensors = Checkpoint::read(&made.0).unwrap();
    let mut ready = Engine::for_model::<MadeUpStaying>()
        .with_tensors(Tensors::new(&made.0, &tensors).stored_as::<Dense>())
        .on(&cores())
        .with_experts(|experts| {
            let arena = Arena::with_room(gib(1)).with_experts_staying();
            experts.cached_in(arena.loaded_by(AllFirst(12)))
        })
        .build()
        .unwrap();
    assert_eq!(picks(ready.engine(), &PROMPT, NEW), want);
    assert_eq!(ready.landings().unwrap()[0], 0);
    ready.finish(Ok(())).unwrap();
}

/// A strategy may refuse what it is asked for, and what it can't load fails the build, which leaves a recording that is there as it
/// was.
#[test]
fn a_strategy_that_fails_fails_the_build() {
    let made = MadeUpRouted::folder();
    let tensors = Checkpoint::read(&made.0).unwrap();
    let record = made.0.join("store.jsonl");
    fs::write(&record, "of before").unwrap();
    let failure = |most, broken: bool| {
        let engine = Engine::for_model::<MadeUpRouted>()
            .with_tensors(Tensors::new(&made.0, &tensors).stored_as::<Dense>())
            .on(&cores());
        let cache = slots(EVERY)
            .loaded_by(AllFirst(most))
            .with_recording(&record);
        let built = if broken {
            let cache = cache.read_using::<Broken>();
            let engine = engine.with_experts(|experts| experts.cached_in(cache));
            engine.build().map(drop)
        } else {
            let engine = engine.with_experts(|experts| experts.cached_in(cache));
            engine.build().map(drop)
        };
        assert_eq!(
            fs::read_to_string(made.0.join("store.jsonl")).unwrap(),
            "of before"
        );
        built.unwrap_err()
    };

    std::assert_matches!(
        cause(&failure(11, false)),
        FixtureError::Capacity {
            actual: 12,
            limit: 11
        }
    );
    let unread = failure(12, true);
    let unread: &io::Error = cause(&unread);
    assert_eq!(unread.kind(), io::ErrorKind::UnexpectedEof);
}

/// A rank that has others run every expert holds none, in slots of a few sizes too.
#[test]
fn a_rank_without_experts_has_no_slots() {
    let made = MadeUpRouted::folder();
    let want = by_default(&made.0);
    let sizes = || {
        SizedSlots::of([SlotSize {
            bytes: 1 << 20,
            slots: 12,
        }])
    };
    let (got, served) = two_ranks!(
        (&made.0, &made.0),
        |experts| experts.cached_in(sizes()),
        HelperShare::of(1.0)
    );
    assert_eq!(got.unwrap(), want);
    assert_eq!(served.unwrap().room, [1, 12 << 20]);
}

/// Every layout gives the same, whether its parts are given or named.
#[test]
fn a_cache_lies_as_its_name_says() {
    same_tokens!(|experts| experts.cached_in(Arena::with_slots(6)));
    same_tokens!(|experts| experts.cached_in(
        Arena::with_slots(6)
            .evicted_using::<Faded>()
            .read_using::<Disks>()
            .loaded_using::<OnDemand>()
    ));

    let sizes = [(1 << 20, 6), (1 << 10, 0)].map(|(bytes, slots)| SlotSize { bytes, slots });
    let served = same_tokens!(|experts| experts.cached_in(SizedSlots::of(sizes)));
    assert_eq!(served.room, [1, 6 << 20]);
}

/// Holds every expert its rank runs for good: so many at the most.
#[derive(Clone)]
struct Every(usize);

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
    type Opened = (ssd::Disks<X>, Self);
    type Store = EveryStore<B>;

    fn open(self, files: ExpertFiles<'_, X, T>) -> Result<Self::Opened> {
        Ok((Disks::default().open(files)?, self))
    }

    fn has((opened, _): &Self::Opened, key: ExpertKey) -> bool {
        opened.has(key)
    }

    fn size((opened, _): &Self::Opened, owned: &[ExpertKey]) -> Result<[usize; 2]> {
        Ok([owned.len(), opened.size()])
    }

    fn make(
        (opened, Self(most)): Self::Opened,
        backend: &Arc<B>,
        owned: &[ExpertKey],
    ) -> Result<Made<EveryStore<B>>> {
        if owned.len() > most {
            return Err(Error::request(FixtureError::Capacity {
                actual: owned.len(),
                limit: most,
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
fn a_store_of_ones_own_is_told_what_its_rank_runs() {
    let served = same_tokens!(|experts| experts.cached_in(Every(12)));
    // The serving rank holds what the placement gives it, and no more.
    assert!((1..12).contains(&served.room[0]), "{served:?}");
    // Its experts stay: where the backend routes on the device, no route lands; and none is guessed.
    let made = MadeUpStaying::folder();
    let want = alone!(MadeUpStaying, &made.0, |experts| experts
        .cached_in(slots(EVERY)));
    let tensors = Checkpoint::read(&made.0).unwrap();
    let mut ready = Engine::for_model::<MadeUpStaying>()
        .with_tensors(Tensors::new(&made.0, &tensors).stored_as::<Dense>())
        .on(&cores())
        .with_experts(|experts| (experts.cached_in(Every(12))).guessed_by(Lookahead::ahead([3])))
        .build()
        .unwrap();
    assert_eq!(picks(ready.engine(), &PROMPT, NEW), want);
    assert_eq!((ready.room()[0], ready.guessed()), (12, None));
    assert_eq!(ready.landings().unwrap()[0], 0);
    ready.finish(Ok(())).unwrap();
    // What it refuses fails the build.
    let refused = Engine::for_model::<MadeUpStaying>()
        .with_tensors(Tensors::new(&made.0, &tensors).stored_as::<Dense>())
        .on(&cores())
        .with_experts(|experts| experts.cached_in(Every(11)))
        .build();
    let error = refused.map(drop).unwrap_err();
    std::assert_matches!(
        cause(&error),
        FixtureError::Capacity {
            actual: 12,
            limit: 11
        }
    );
}

/// Makes a guesser that guesses nothing, and counts the layers that asked for their experts.
#[derive(Clone)]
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
    type Guesses = Watching;

    fn guesser<T: TensorSource>(
        self,
        _: &GuessFor<'_, S>,
        _: &M::Prepared<T>,
    ) -> Result<Option<Watching>> {
        Ok(Some(Watching::default()))
    }

    fn counts(guesses: &Watching) -> [u64; 2] {
        [guesses.0.load(Ordering::Relaxed), 0]
    }
}

#[test]
fn a_rank_guesses_with_what_it_is_given_or_not_at_all() {
    let served = same_tokens!(|experts| experts.cached_in(slots(EVERY)).guessed_by(Watch));
    let [asked, _] = served.guessed.expect("a guesser");
    assert_eq!(
        asked, served.answered as u64,
        "a request asks for a layer's"
    );

    // It guesses ahead if it is told to, whichever rows it goes by, and by default not at all.
    for rows in [GuessRows::First, GuessRows::Turns, GuessRows::Each] {
        let ahead = || {
            Lookahead::ahead([3])
                .with_rows(rows)
                .without_late_guesses()
                .with_accuracy()
        };
        let served = same_tokens!(|experts| experts.cached_in(slots(EVERY)).guessed_by(ahead()));
        assert!(served.guessed.is_some(), "{rows:?}");
    }
    let served = same_tokens!(|experts| experts.cached_in(slots(EVERY)));
    assert_eq!(served.guessed, None);
}

#[test]
fn a_guesser_that_reads_no_router_guesses_for_a_model_without_routers() {
    let made = MadeUpRouted::folder();
    let want = by_default(&made.0);

    // Alone: it is told of each layer that asks.
    let tensors = Checkpoint::read(&made.0).unwrap();
    let mut ready = Engine::for_model::<WithoutRouters<MadeUpRouted>>()
        .with_tensors(Tensors::new(&made.0, &tensors).stored_as::<Dense>())
        .on(&cores())
        .with_experts(|experts| experts.cached_in(slots(EVERY)).guessed_by(Watch))
        .build()
        .unwrap();
    let got = picks(ready.engine(), &PROMPT, NEW);
    let [asked, _] = ready.guessed().expect("a guesser");
    ready.finish(Ok(())).unwrap();
    assert_eq!(got, want);
    assert!(asked > 0, "no layer asked");

    let (got, served) = two_ranks!(
        WithoutRouters<MadeUpRouted>: (&made.0, &made.0),
        |experts| experts.cached_in(slots(EVERY)).guessed_by(Watch),
        HelperShare::of(0.5)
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
    type Guesses = Observer;

    fn guesser<T: TensorSource>(
        self,
        _: &GuessFor<'_, S>,
        _: &M::Prepared<T>,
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
                let experts = ServedExperts::of_model::<MadeUpRouted>(folder());
                let experts = experts.cached_in(slots(EVERY)).guessed_by($helper);
                worker(&cores(), experts).run_over(answers)
            });
            let routing = Engine::for_model::<MadeUpRouted>()
                .with_tensors(folder())
                .on(&cores())
                .with_experts(|experts| {
                    let linked = LinkedExperts::over(asks).placed_by(HelperShare::of(0.5));
                    (experts.cached_in(slots(EVERY)).guessed_by($lead)).provided_by(linked)
                })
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
        .with_experts(|experts| experts.cached_in(slots(EVERY)).guessed_by(REFUSING))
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
    fn assign<X: Experts>(self, _: &ExpertCatalog<X>, _: &[Target<'_>]) -> Result<Owners> {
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
        |experts| experts.cached_in(slots(EVERY)),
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
            |experts| experts.cached_in(slots(EVERY)),
            placed.clone()
        );
        let_go(served);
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
