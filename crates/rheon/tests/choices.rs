//! Each part of an engine that the builder takes a choice of, chosen otherwise than by default: the store's rule, its reader and the
//! store itself, the guesser and what assigns experts. Over the made-up family, alone and with two ranks in one process, each gives the
//! tokens of the builder's own choices. What is defined here uses only what another crate could.

#![cfg(unix)]

use std::{
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    thread,
};

use rheon::{
    Backend, Dense, Engine, Error, ExpertCatalog, ExpertKey, ExpertStore, Experts, FromFiles,
    Guesses, Lease, Priority, Result, TensorSource,
    builder::{
        guesser::{GuessFor, MakeGuesser},
        placement::{AssignExperts, Held, Owners},
        sections::SourceSettings,
        store::{Disks, ExpertFiles, Faded, Made, MakeReader, MakeStore, OnDemand},
    },
    cpu, experts_ssd as ssd,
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
            .using_backend(cpu::Backend::new())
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
                    .using_backend(cpu::Backend::new())
                    .with_experts($choose)
                    .serving_over(answers)
                    .with_settings($settings)
                    .serve_experts()
            });
            let routing = Engine::for_model::<$model>()
                .with_tensors(Tensors::new(lead, &tensors).stored_as::<Dense>())
                .using_backend(cpu::Backend::new())
                .with_experts($choose)
                .routing_over(asks, $place)
                .with_settings($settings)
                .build()
                .and_then(|mut ready| {
                    let got = picks(ready.engine(), &PROMPT, NEW);
                    ready.finish(Ok(got))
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
        let (got, served) = two_ranks!((&made.0, &made.0), $settings, $choose, |ranks| ranks);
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

impl<X: Experts> MakeReader<X> for InMemory {
    type Settings = SourceSettings;
    type Reader = Hosted<ssd::Disks<X>>;

    fn open(self, files: ExpertFiles<'_, X>, settings: &SourceSettings) -> Result<Self::Reader> {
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

impl<B: Backend, X: Experts> MakeStore<B, X> for Every {
    type Settings = EverySettings;
    type Opened = ssd::Disks<X>;
    type Store = EveryStore<B>;

    fn open(self, files: ExpertFiles<'_, X>, _: &EverySettings) -> Result<ssd::Disks<X>> {
        Disks.open(files, &SourceSettings::default())
    }

    fn has(opened: &ssd::Disks<X>, key: ExpertKey) -> bool {
        opened.has(key)
    }

    fn make(
        opened: ssd::Disks<X>,
        backend: &Arc<B>,
        owned: &[ExpertKey],
        settings: &EverySettings,
    ) -> Result<Made<EveryStore<B>>> {
        if owned.len() > settings.most {
            return Err(Error::InvalidConfig(format!(
                "{} experts, of at most {} resident",
                owned.len(),
                settings.most
            )));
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
        .using_backend(cpu::Backend::new())
        .with_experts(|experts| experts.cached_in(Every))
        .with_settings(guessing)
        .build()
        .unwrap();
    assert_eq!(picks(ready.engine(), &PROMPT, NEW), want);
    assert_eq!((ready.room()[0], ready.guessed()), (12, None));
    assert_eq!(ready.landings().unwrap()[0], 0);
    ready.finish(Ok(())).unwrap();
    // Its settings are read before anything else is, and what it refuses fails the build.
    for (given, why) in [
        ("", "most"),
        ("[resident]\nmost = 11", "12 experts, of at most 11"),
    ] {
        let refused = Engine::for_model::<MadeUpStaying>()
            .with_tensors(Tensors::new(&made.0, &tensors).stored_as::<Dense>())
            .using_backend(cpu::Backend::new())
            .with_experts(|experts| experts.cached_in(Every))
            .with_settings(settings_of(given, &[]))
            .build()
            .map(drop);
        let refused = refused.unwrap_err().to_string();
        assert!(refused.contains(why), "{refused}");
    }
}

/// Makes a guesser that guesses nothing, and counts the layers that asked for their experts.
struct Watch;

/// The layers that asked.
#[derive(Default)]
struct Watching(AtomicU64);

impl Guesses for Watching {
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
        .using_backend(cpu::Backend::new())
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
        |ranks| ranks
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

/// A placement written out.
#[derive(Clone)]
struct Written(Owners);

impl AssignExperts for Written {
    type Settings = ();

    fn assign<X: Experts>(self, _: &ExpertCatalog<X>, _: &[Held], (): &()) -> Result<Owners> {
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
        |ranks| ranks.placed_by(uneven.clone())
    );
    assert_eq!(got.unwrap(), want);
    assert!(served.unwrap().answered > 0);
    // Refused on the rank that routes, which lets the other go: a rank that isn't there, an expert left out, and one given to the
    // rank that routes, whose disks lack it.
    let lacks = |name: &str| name.starts_with("layers.0.experts.2.");
    let part = folder_of(&Config::routed(), ROUTED, lacks);
    for (lead, owners, why) in [
        (
            &made.0,
            [vec![0, 1, 2, 0, 1, 0], vec![1; 6]],
            "layer 0's expert 2 to rank 2, of 2 ranks",
        ),
        (
            &made.0,
            [vec![0; 6], vec![1; 5]],
            "layer 1's expert 5 to no rank",
        ),
        (&part.0, [vec![0; 6], vec![1; 6]], "isn't on rank 0's disks"),
    ] {
        let placed = written(owners);
        let (got, served) =
            two_ranks!((lead, &made.0), settings(&[]), |experts| experts, |ranks| {
                ranks.placed_by(placed.clone())
            });
        let (got, served) = (
            got.unwrap_err().to_string(),
            served.unwrap_err().to_string(),
        );
        assert!(got.contains(why), "{got}");
        assert!(served.contains("stopped first"), "{served}");
    }
}
