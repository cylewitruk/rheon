//! The builder on the CPU over the made-up family with routed experts, which is no model's: its engine gives the bytes of one made
//! by hand, whatever its store's room, what it loads first and what it guesses; layers whose experts stay run without landing,
//! where the backend routes on the device; two ranks over a link in one process give one rank's
//! bytes, of uneven budgets and with the routing rank holding part of its experts; ranks that don't run the same model fail, both of
//! them; a routing rank that fails once linked lets the other go; and conversations go through the family's chat format.

#![cfg(unix)]

use rheon::testing::rejection;
use rheon::{
    builder::{
        BuildError, LinkedExperts, ModelError, ServedExperts, TextError,
        parts::AgreementError,
        placement::{CannotRun, HelperShare, PlacementError},
    },
    records::RecordError,
    settings::Error as SettingsError,
    testing::{cores, worker},
};
use rheon_testing::cause;
use std::{
    collections::BTreeMap,
    fs,
    path::Path,
    sync::{Arc, atomic::Ordering},
    thread,
};

use rheon::{
    Architecture, Backend as _, Dense, Engine, Error, ExpertKey, ExpertStore, Guesses, Need,
    Observing, Sequence,
    builder::{
        BuildResult, Ready, Served,
        guesser::Lookahead,
        link::MakeLink,
        sections::RoutedSettings,
        store::{Disks, EqualSlots, Given, OnDemand},
    },
    chat::{
        Choosing, Content, Conversation, Finish, Format as _, Message, Request,
        testing::{self as made, Scripted},
    },
    cpu::Backend,
    experts_ssd::contiguous::{self, Writing},
    experts_store::{Resident, SourceReader, Ways},
    family::Tensors,
    ir::{Block, Observed, PlanCtx, StepPlan, StepShape},
    parallel_expert::{ExpertParallel, Linked, Placement},
    pass::Pass as _,
    safetensors::Checkpoint,
    sample::{Chooser, Limit, TokenEngine, checkpoint_ends},
    sched_single::{self, Settings as EngineSettings},
    settings::Settings,
    states::KeptPaired,
    testing::{
        self, Config, Lands, MadeUpRelease, MadeUpRouted, MadeUpStaying, ROUTED, Routing, Seen,
        Stays, Watched, let_go, picks, settings, slots,
    },
    transport::inproc,
};
use rheon_testing::{folder::Folder as Made, steps::step};
use serde_json::{Value, json};

/// The prompt every run reads.
const PROMPT: [u32; 10] = [1, 70, 33, 202, 8, 104, 6, 1, 33, 250];
/// Tokens decoded after it, at most.
const NEW: usize = 12;
/// Bytes of an expert's record: three matrices of `f32`.
const RECORD: usize = 3 * 24 * 16 * 4;

/// Slots for every expert.
const EVERY: u32 = 12;

/// A store with `count` slots, whose experts are loaded first.
fn preloaded(count: u32) -> EqualSlots {
    slots(count).loaded_by(OnDemand::new().with_readers(2).with_preload())
}

/// The model in `dir` through the builder alone, with `settings`, its experts in `store`, guessed `ahead`.
fn alone_as(dir: &Path, settings: Settings, store: EqualSlots, ahead: &[usize]) -> Vec<u8> {
    let tensors = Checkpoint::read(dir).unwrap();
    let lookahead = Lookahead::ahead(ahead.iter().copied());
    let mut ready = Engine::for_model::<MadeUpRouted>()
        .with_tensors(Tensors::new(dir, &tensors).stored_as::<Dense>())
        .on(&cores())
        .with_settings(settings)
        .with_experts(|experts| experts.cached_in(store).guessed_by(lookahead))
        .build()
        .unwrap();
    let got = picks(ready.engine(), &PROMPT, NEW);
    ready.finish(Ok(())).unwrap();
    got
}

/// The same, with room for every expert, guessing none.
fn alone(dir: &Path, changes: &[&str]) -> Vec<u8> {
    alone_as(dir, settings(changes), slots(EVERY), &[])
}

/// The model in `dir` through the builder alone, of `tensors`, its experts read from those tensors into `store`, and not from the
/// folder's files, and guessed `ahead`: its picks, and how many experts it guessed, if it guesses.
fn given(
    dir: &Path,
    tensors: &Arc<Checkpoint<Vec<u8>>>,
    store: EqualSlots,
    ahead: &[usize],
) -> (Vec<u8>, Option<u64>) {
    let lookahead = Lookahead::ahead(ahead.iter().copied());
    let mut ready = Engine::for_model::<MadeUpRouted>()
        .with_tensors(Tensors::new(dir, Arc::clone(tensors)).stored_as::<Dense>())
        .on(&cores())
        .with_experts(|experts| {
            experts
                .cached_in(store.read_by(Given))
                .guessed_by(lookahead)
        })
        .build()
        .unwrap();
    let got = picks(ready.engine(), &PROMPT, NEW);
    let guessed = ready.guessed().map(|[guessed, _]| guessed);
    ready.finish(Ok(())).unwrap();
    (got, guessed)
}

/// The rows a sequence keeps, by where they start and how many they are, as bytes.
type Kept = Vec<(usize, usize, Vec<u8>)>;

/// The bits of the scores of every row of `model`, and what its sequence keeps, after each step: a prompt in two pieces, then
/// decodes.
fn steps<S: ExpertStore<Backend> + Send + Sync + 'static>(
    model: &testing::RoutedModel<Backend, Arc<S>, Lands, Dense>,
) -> Vec<(Vec<u32>, Kept)> {
    let (backend, config) = (Backend::new(), model.config());
    let mut sequence = Sequence::new(model.state().unwrap());
    let mut steps = Vec::new();
    for tokens in [&PROMPT[..6], &PROMPT[6..], &[44], &[7]] {
        let scores = step(&backend, (model, config), &mut sequence, tokens, None);
        let mut kept = Vec::new();
        for layer in 0..Config::routed().layers {
            let Some(KeptPaired::Plain(rows)) = sequence.state().kept(layer) else {
                unreachable!("a layer's rows")
            };
            for tensor in [0, 1] {
                let cached = rows.tensor(tensor);
                kept.extend(
                    cached.map(|cached| (cached.start, cached.rows, cached.buffer.to_bytes())),
                );
            }
        }
        steps.push((scores.into_iter().map(f32::to_bits).collect(), kept));
    }
    steps
}

/// The model in `dir` made by hand, routed as `W` says: every expert loaded, on one rank with no pass.
fn by_hand<W: Routing<Backend>>(dir: &Path) -> Vec<u8> {
    let tensors = Checkpoint::read(dir).unwrap();
    let config = Config::routed();
    let backend = Arc::new(Backend::new());
    let catalog = Arc::new(testing::catalog(&config, &Dense, &tensors).unwrap());
    let keys = (0..config.layers).flat_map(|layer| {
        (0..config.experts).map(move |expert| ExpertKey {
            layer: u16::try_from(layer).unwrap(),
            expert: u16::try_from(expert).unwrap(),
        })
    });
    let reader = SourceReader::new(Arc::clone(&catalog), &tensors);
    let store = Resident::load(&*backend, &reader, keys).unwrap();
    let parts = (catalog, store);
    let model =
        testing::load_routed::<W, _, _, _>(Arc::clone(&backend), config, &Dense, &tensors, parts)
            .unwrap();
    let (config, state) = (model.config().clone(), model.state().unwrap());
    let queue = backend.new_queue().unwrap();
    let settings = EngineSettings {
        chunk: 512,
        picks_on_device: false,
        points: 8,
        ends: checkpoint_ends(dir).unwrap(),
    };
    let mut engine =
        sched_single::Engine::new(backend, model, config, state, queue, (), settings, ()).unwrap();
    picks(&mut engine, &PROMPT, NEW)
}

#[test]
fn a_model_with_experts_through_the_builder_is_the_model_made_by_hand() {
    let made = MadeUpRouted::folder();
    let want = by_hand::<Lands>(&made.0);
    assert!(want.len() > 4 * 40, "{} bytes", want.len());
    // Room for every expert; for a layer's; loaded first; guessed ahead; read in small steps.
    for (changes, store, ahead) in [
        (&[][..], slots(EVERY), &[][..]),
        (&[], slots(6), &[]),
        (&[], preloaded(EVERY), &[]),
        (&[], slots(7), &[3]),
        (&["engine.chunk=3"], slots(6), &[]),
    ] {
        let said = format!("{changes:?} {store:?} {ahead:?}");
        let got = alone_as(&made.0, settings(changes), store, ahead);
        assert_eq!(got, want, "{said}");
    }
}

/// The picks of the model in `dir` whose layers run from the route on the device where their experts stay, alone with its experts in
/// `store`; and how often a step that decodes lands.
fn staying(dir: &Path, store: EqualSlots) -> (Vec<u8>, usize) {
    let tensors = Checkpoint::read(dir).unwrap();
    let mut ready = Engine::for_model::<MadeUpStaying>()
        .with_tensors(Tensors::new(dir, &tensors).stored_as::<Dense>())
        .on(&cores())
        .with_experts(|experts| experts.cached_in(store))
        .build()
        .unwrap();
    let got = picks(ready.engine(), &PROMPT, NEW);
    let [decode, _] = ready.landings().unwrap();
    ready.finish(Ok(())).unwrap();
    (got, decode)
}

#[test]
fn experts_read_from_the_tensors_given_are_those_read_from_its_files() {
    let made = MadeUpRouted::folder();
    let want = alone(&made.0, &[]);
    let tensors = Arc::new(Checkpoint::read(&made.0).unwrap());

    // The same scores, and the same rows kept, step by step, with room for a layer's experts and a half.
    let mut disks = Engine::for_model::<MadeUpRouted>()
        .with_tensors(Tensors::new(&made.0, &tensors).stored_as::<Dense>())
        .on(&cores())
        .with_experts(|experts| experts.cached_in(slots(9)))
        .build()
        .unwrap();
    let mut held = Engine::for_model::<MadeUpRouted>()
        .with_tensors(Tensors::new(&made.0, tensors.clone()).stored_as::<Dense>())
        .on(&cores())
        .with_experts(|experts| experts.cached_in(slots(9).read_by(Given)))
        .build()
        .unwrap();
    let stepped = steps(disks.engine().model());
    assert!(stepped.iter().all(|(_, kept)| !kept.is_empty()));
    assert_eq!(steps(held.engine().model()), stepped);
    disks.finish(Ok(())).unwrap();
    held.finish(Ok(())).unwrap();

    // Its weights' file gone, the tensors read before it went are all there is: they are read, and the folder's files can't be.
    fs::remove_file(made.0.join("model.safetensors")).unwrap();
    let from_files = Engine::for_model::<MadeUpRouted>()
        .with_tensors(Tensors::new(&made.0, &tensors).stored_as::<Dense>())
        .on(&cores())
        .with_experts(|experts| experts.cached_in(slots(EVERY)))
        .build();
    assert!(from_files.is_err());
    // Room for every expert, for a layer's and a half, all loaded first, and guessed.
    for (store, ahead) in [
        (slots(EVERY), &[][..]),
        (slots(9), &[]),
        (preloaded(EVERY), &[]),
        (slots(9), &[1]),
    ] {
        let said = format!("{store:?} {ahead:?}");
        let (got, guessed) = given(&made.0, &tensors, store, ahead);
        assert_eq!(got, want, "{said}");
        assert_eq!(
            guessed.is_some_and(|guessed| guessed > 0),
            !ahead.is_empty(),
            "{said}: {guessed:?}"
        );
    }
}

#[test]
fn layers_whose_experts_stay_run_without_landing() {
    let made = MadeUpStaying::folder();
    let want = by_hand::<Stays>(&made.0);
    let layers = Config::routed().layers;
    // Loaded first and held for good, with room for every one: no route lands, and no byte changes.
    let held = || preloaded(EVERY).with_experts_staying();
    assert_eq!(staying(&made.0, held()), (want.clone(), 0));
    // Not held for good, or not loaded when the model is made, or without the room: every layer's route lands.
    for store in [
        preloaded(EVERY),
        slots(EVERY).with_experts_staying(),
        preloaded(7).with_experts_staying(),
    ] {
        let said = format!("{store:?}");
        assert_eq!(staying(&made.0, store), (want.clone(), layers), "{said}");
    }
}

/// The model in `made` built alone, its experts in `$store`, and guessed by `$guesser` if there is one.
macro_rules! built {
    ($made:expr, $tensors:ident, $store:expr $(, $guesser:expr)?) => {
        Engine::for_model::<MadeUpRouted>()
            .with_tensors(Tensors::new(&$made.0, &$tensors).stored_as::<Dense>())
            .on(&cores())
            .with_experts(|experts| experts.cached_in($store)$(.guessed_by($guesser))?)
            .build()
    };
}

/// Experts are read from the folder's files by the store itself, so the tensors go before the engine runs.
#[test]
fn tensors_go_once_an_engine_that_reads_its_folder_is_built() {
    let made = MadeUpRouted::folder();
    let tensors = Checkpoint::read(&made.0).unwrap();
    let mut lent = built!(made, tensors, slots(EVERY)).unwrap();
    let want = picks(lent.engine(), &PROMPT, NEW);
    lent.finish(Ok(())).unwrap();

    let tensors = Tensors::new(&made.0, tensors).stored_as::<Dense>();
    let held = Arc::downgrade(&tensors.source);
    let mut ready = Engine::for_model::<MadeUpRouted>()
        .with_tensors(tensors)
        .on(&cores())
        .with_experts(|experts| experts.cached_in(slots(EVERY)))
        .build()
        .unwrap();
    assert_eq!(held.strong_count(), 0);
    assert_eq!(picks(ready.engine(), &PROMPT, NEW), want);
    ready.finish(Ok(())).unwrap();
}

#[test]
fn the_store_is_as_it_is_told_to_be() {
    let made = MadeUpRouted::folder();
    let tensors = Checkpoint::read(&made.0).unwrap();
    let every = 12 * RECORD as u64;
    // Its room is the slots asked for, each as large as a record; nothing is read until a route asks.
    let mut ready = built!(made, tensors, slots(7)).unwrap();
    assert_eq!(ready.room(), [7, RECORD]);
    assert_eq!(ready.read(), [0]);
    assert_eq!(ready.guessed(), None);
    picks(ready.engine(), &PROMPT, NEW);
    let read: u64 = ready.read().iter().sum();
    assert!(read >= 2 * RECORD as u64, "{read} bytes");
    ready.finish(Ok(())).unwrap();
    // Loaded first, every expert is read before the first step.
    let ready = built!(made, tensors, preloaded(EVERY)).unwrap();
    assert_eq!(ready.read(), [every]);
    ready.finish(Ok(())).unwrap();
    // Sources named are read in place of the folder: a copy that holds layer 1's experts alone doesn't hold what the rank runs.
    let copies = Made::new("copies");
    let copy = copies.0.join("layer-1");
    let catalog = Arc::new(testing::catalog(&Config::routed(), &Dense, &tensors).unwrap());
    let layer_1 = (0..6).map(|expert| ExpertKey { layer: 1, expert });
    let writing = Writing {
        experts: Some(layer_1.collect()),
        ..Writing::default()
    };
    contiguous::write(&catalog, &made.0, &Ways::default(), &copy, &writing).unwrap();
    let refused = built!(made, tensors, slots(EVERY).read_by(Disks::of([&copy]))).map(drop);
    std::assert_matches!(
        refused,
        Err(BuildError::Placement(PlacementError::CannotRun(
            CannotRun::Missing { target: 0, .. }
        )))
    );
    // With the folder after it, each is read: layer 0's experts from the folder, which alone holds them, and layer 1's from the
    // copy, the first that holds them, one reader reading one at a time.
    let both = EqualSlots::with_slots(EVERY)
        .read_by(Disks::of([&copy, &made.0]))
        .loaded_by(OnDemand::new().with_readers(1).with_preload());
    let ready = built!(made, tensors, both).unwrap();
    assert_eq!(ready.read(), [every / 2, every / 2]);
    ready.finish(Ok(())).unwrap();
    // Its recording is saved where it was told, once it ends.
    let out = Made::new("recording");
    let file = out.0.join("store.jsonl");
    let recorded = slots(EVERY).with_recording(&file);
    let mut ready = built!(made, tensors, recorded).unwrap();
    assert!(ready.recording().is_some());
    picks(ready.engine(), &PROMPT, NEW);
    ready.finish(Ok(())).unwrap();
    assert!(fs::metadata(&file).unwrap().len() > 0);
}

#[test]
fn experts_are_guessed_only_where_they_dont_stay() {
    let made = MadeUpRouted::folder();
    let tensors = Checkpoint::read(&made.0).unwrap();
    // From every step's rows, all of the next layer's: asked of the store as the step runs, on its thread.
    let guessing = || Lookahead::ahead([3]).with_all_from(1);
    let mut ready = built!(made, tensors, slots(EVERY), guessing()).unwrap();
    assert_eq!(ready.guessed(), Some([0, 0]));
    picks(ready.engine(), &PROMPT, NEW);
    let [guessed, new] = ready.guessed().expect("a guesser");
    assert!(
        guessed > 0 && new <= guessed,
        "{guessed} guessed, {new} new"
    );
    ready.finish(Ok(())).unwrap();
    // Held for good, with room for every one, none is guessed: there is no guesser.
    let staying = slots(EVERY).with_experts_staying();
    let ready = built!(made, tensors, staying, guessing()).unwrap();
    assert!(ready.stays());
    assert_eq!(ready.guessed(), None);
    ready.finish(Ok(())).unwrap();
    // Without the room they don't stay, and there is one.
    let short = slots(7).with_experts_staying();
    let ready = built!(made, tensors, short, Lookahead::ahead([3])).unwrap();
    assert!(!ready.stays());
    assert_eq!(ready.guessed(), Some([0, 0]));
    ready.finish(Ok(())).unwrap();
}

/// Everything but the store has a default, and the steps may come in another order.
#[test]
fn a_store_is_all_that_a_builder_has_to_be_told() {
    let made = MadeUpRouted::folder();
    let tensors = Checkpoint::read(&made.0).unwrap();
    let mut ready = Engine::for_model::<MadeUpRouted>()
        .with_experts(|experts| experts.cached_in(EqualSlots::with_slots(EVERY)))
        .with_text()
        .on(&cores())
        .with_tensors(Tensors::new(&made.0, &tensors).stored_as::<Dense>())
        .build()
        .unwrap();
    assert_eq!(ready.room(), [12, RECORD]);
    assert_eq!(ready.guessed(), None);
    assert_eq!(picks(ready.engine(), &PROMPT, NEW), alone(&made.0, &[]));
    ready.finish(Ok(())).unwrap();
}

#[test]
fn what_a_build_reads_is_told_and_a_setting_that_is_gone_is_refused() {
    let mut given = settings(&["engine.typo=1", "model.clamp=0.5", "migrate.weights=true"]);
    let read = RoutedSettings::<MadeUpRouted>::read(&mut given).unwrap();
    assert_eq!(read.options.clamp, Some(0.5));
    assert_eq!(given.unread(), ["engine.typo", "migrate"]);
    // Every section, with the defaults of what wasn't given.
    let told = given.as_read();
    assert_eq!(told["build"], json!({"validation": "strict"}));
    for section in ["engine", "model"] {
        assert!(told[section].is_object(), "{section}: {told}");
    }
    let mut gone = settings(&["migrate.palette=true"]);
    let gone = RoutedSettings::<MadeUpRouted>::read(&mut gone).map(drop);
    std::assert_matches!(
        gone,
        Err(BuildError::Settings(SettingsError::Removed {
            path: "migrate.palette",
            ..
        }))
    );
}

#[test]
fn a_release_is_its_model_and_refuses_other_sizes() {
    let made = MadeUpRouted::folder();
    let tensors = Checkpoint::read(&made.0).unwrap();
    let mut ready = Engine::for_model::<MadeUpRelease>()
        .with_tensors(Tensors::new(&made.0, &tensors).stored_as::<Dense>())
        .on(&cores())
        .with_experts(|experts| experts.cached_in(slots(EVERY)))
        .with_text()
        .build()
        .unwrap();
    let want = alone(&made.0, &[]);
    assert_eq!(picks(ready.engine(), &PROMPT, NEW), want);
    ready.finish(Ok(())).unwrap();
    // Two sizes differ: the first is named. The model itself opens it.
    let other = Config {
        experts: 5,
        top: 3,
        ..Config::routed()
    };
    let other = testing::folder_of(&other, ROUTED, |_| false);
    let tensors = Checkpoint::read(&other.0).unwrap();
    let refused = Engine::for_model::<MadeUpRelease>()
        .with_tensors(Tensors::new(&other.0, &tensors).stored_as::<Dense>())
        .on(&cores())
        .with_experts(|experts| experts.cached_in(slots(EVERY)))
        .build()
        .map(drop)
        .unwrap_err();
    std::assert_matches!(
        cause(cause::<Error>(&refused)),
        ModelError::Size {
            model: "Made-Up-6x2",
            name: "experts",
            release: 6,
            config: 5
        }
    );
    alone(&other.0, &[]);
}

/// How a rank is told to run.
struct Told {
    settings: Settings,
    store: EqualSlots,
    guesser: Lookahead,
}

/// With room for every expert, guessing none, and the settings that `changes` say.
fn told(changes: &[&str]) -> Told {
    Told {
        settings: settings(changes),
        store: slots(EVERY),
        guesser: Lookahead::ahead([]),
    }
}

/// The same, with its experts in `store`.
fn told_store(store: EqualSlots) -> Told {
    Told { store, ..told(&[]) }
}

/// Runs the rank that routes over `lead`'s folder and a rank that serves over `helper`'s, each as it is told, in one process, the other
/// running `share` of the experts: the routing rank's picks, and what the serving rank did, or why each failed.
fn two_ranks(
    (lead, leads): (&Path, Told),
    (helper, helps): (&Path, Told),
    share: f64,
) -> (BuildResult<Vec<u8>>, BuildResult<Served>) {
    let (requester, server) = inproc::link();
    let (lead_tensors, helper_tensors) = (
        Checkpoint::read(lead).unwrap(),
        Checkpoint::read(helper).unwrap(),
    );
    thread::scope(|scope| {
        let serving = scope.spawn(|| {
            worker(
                &cores(),
                ServedExperts::of_model::<MadeUpRouted>(
                    Tensors::new(helper, &helper_tensors).stored_as::<Dense>(),
                )
                .cached_in(helps.store)
                .guessed_by(helps.guesser),
            )
            .with_settings(helps.settings)
            .run_over(server)
        });
        let routing = Engine::for_model::<MadeUpRouted>()
            .with_tensors(Tensors::new(lead, &lead_tensors).stored_as::<Dense>())
            .on(&cores())
            .with_settings(leads.settings)
            .with_experts(|experts| {
                let share = HelperShare::of(share);
                (experts.cached_in(leads.store).guessed_by(leads.guesser))
                    .provided_by(LinkedExperts::over(requester).placed_by(share))
            })
            .build()
            .and_then(|mut ready| {
                let got = picks(ready.engine(), &PROMPT, NEW);
                ready.finish(Ok(got)).map_err(Into::into)
            });
        (routing, serving.join().unwrap())
    })
}

#[test]
fn two_ranks_in_one_process_are_one() {
    let made = MadeUpRouted::folder();
    let want = alone(&made.0, &[]);
    // Even budgets; a serving rank with room for a layer's experts only; one that runs every expert, and one that runs none.
    for (share, helper, answers) in [
        (0.5, slots(EVERY), true),
        (0.5, slots(6), true),
        (1.0, preloaded(EVERY), true),
        (0.0, slots(EVERY), false),
    ] {
        let said = format!("{share} {helper:?}");
        let (leads, helps) = ((&*made.0, told(&[])), (&*made.0, told_store(helper)));
        let (got, served) = two_ranks(leads, helps, share);
        assert_eq!(got.unwrap(), want, "{said}");
        // It stopped once the routing rank did, having answered what it was asked.
        let served = served.unwrap();
        assert_eq!(served.answered > 0, answers, "{said}: {served:?}");
    }
}

#[test]
fn a_routing_rank_holding_part_of_its_experts_takes_the_rest_from_the_other() {
    let made = MadeUpRouted::folder();
    let want = alone(&made.0, &[]);
    // Layer 0's first four experts aren't on the routing rank's disks, and it would run every one it holds.
    let lacks = |name: &str| (0..4).any(|e| name.starts_with(&format!("layers.0.experts.{e}.")));
    let part = testing::folder_of(&Config::routed(), ROUTED, lacks);
    let (got, served) = two_ranks((&part.0, told(&[])), (&made.0, told(&[])), 0.0);
    assert_eq!(got.unwrap(), want);
    assert!(served.unwrap().answered > 0);
    // The other way round, the serving rank runs only what it holds.
    let (got, served) = two_ranks((&made.0, told(&[])), (&part.0, told(&[])), 0.5);
    assert_eq!(got.unwrap(), want);
    assert!(served.unwrap().answered > 0);
    // What neither holds is named, and the routing rank lets the other go.
    let (got, served) = two_ranks((&part.0, told(&[])), (&part.0, told(&[])), 0.5);
    std::assert_matches!(
        cause(&got.unwrap_err()),
        RecordError::Gap { layer: 0, expert: 0, matrices }
            if matrices[0] == "layers.0.experts.0.gate"
    );
    let_go(served);
}

#[test]
fn ranks_that_dont_run_the_same_model_both_fail() {
    let made = MadeUpRouted::folder();
    // Another model: its rows pick three experts.
    let other = Config {
        top: 3,
        ..Config::routed()
    };
    let other = testing::folder_of(&other, ROUTED, |_| false);
    let (got, served) = two_ranks((&made.0, told(&[])), (&other.0, told(&[])), 0.5);
    let local = rejection((got, served));
    std::assert_matches!(cause(&local), AgreementError::Model);
    // The same model, run as other settings say.
    let (got, served) = two_ranks(
        (&made.0, told(&[])),
        (&made.0, told(&["model.clamp=0.25"])),
        0.5,
    );
    let local = rejection((got, served));
    std::assert_matches!(cause(&local), AgreementError::Setting { key, .. } if key == "model");
    // Shared, it changes what both run, and they are one again.
    let clamp = ["model.clamp=0.25"];
    let want = alone(&made.0, &clamp);
    assert_ne!(want, alone(&made.0, &[]));
    let (got, served) = two_ranks((&made.0, told(&clamp)), (&made.0, told(&clamp)), 0.5);
    assert_eq!(got.unwrap(), want);
    assert!(served.unwrap().answered > 0);
}

#[test]
fn two_ranks_guessing_ahead_are_one() {
    let made = MadeUpRouted::folder();
    let want = alone(&made.0, &[]);
    // The serving rank runs every expert, and guesses all of the next layer's from each request's rows, as it answers it.
    let guessing = || Told {
        guesser: Lookahead::ahead([3]).with_all_from(1),
        ..told(&[])
    };
    let (got, served) = two_ranks((&made.0, guessing()), (&made.0, guessing()), 1.0);
    assert_eq!(got.unwrap(), want);
    let served = served.unwrap();
    let [guessed, _] = served.guessed.expect("a guesser");
    assert!(served.answered > 0 && guessed > 0, "{served:?}");
    assert_eq!(served.room, [12, RECORD]);
}

/// Experts over `link`, half of them.
fn linked<L: MakeLink>(link: L) -> LinkedExperts<L> {
    LinkedExperts::over(link).placed_by(HelperShare::of(0.5))
}

/// Runs a rank that serves experts from the folder `helper`, and a routing rank of `lead`, reading its text files from `text` if
/// given, that fails: it has linked first, tells the other rank to stop, then closes the link. Why it failed.
fn fails_after_linking(
    helper: &Path,
    lead: &Tensors<&Checkpoint<Vec<u8>>>,
    text: Option<&Path>,
) -> BuildError {
    let (asks, answers) = inproc::link();
    let seen = Arc::new(Seen::default());
    let tensors = Checkpoint::read(helper).unwrap();
    let (got, served) = thread::scope(|scope| {
        let serving = scope.spawn(|| {
            worker(
                &cores(),
                ServedExperts::of_model::<MadeUpRouted>(
                    Tensors::new(helper, &tensors).stored_as::<Dense>(),
                )
                .cached_in(slots(EVERY)),
            )
            .run_over(answers)
        });
        let link = Watched(asks, Arc::clone(&seen));
        let builder = Engine::for_model::<MadeUpRouted>()
            .with_tensors(lead.clone().stored_as::<Dense>())
            .on(&cores())
            .with_experts(|experts| experts.cached_in(slots(EVERY)));
        let routing = match text {
            Some(text) => (builder
                .with_text_from(text)
                .with_experts(|experts| experts.provided_by(linked(link)))
                .build())
            .map(drop),
            None => builder
                .with_experts(|experts| experts.provided_by(linked(link)))
                .build()
                .map(drop),
        };
        (routing, serving.join().unwrap())
    });
    let flags = [&seen.made, &seen.stopped, &seen.closed].map(|flag| flag.load(Ordering::Relaxed));
    assert_eq!(flags, [true; 3]);
    let got = got.unwrap_err();
    // Aborted first, for the routing rank's own failure, which the other is told.
    let aborted = seen.aborted.lock().unwrap().clone();
    assert_eq!(aborted, Some(got.to_string()));
    let why = let_go(served);
    assert!(why.contains(&got.to_string()), "{why}");
    got
}

#[test]
fn a_fault_releases_the_peer_before_closing_the_link() {
    let made = MadeUpRouted::folder();
    let tensors = Checkpoint::read(&made.0).unwrap();
    let (asks, answers) = inproc::link();
    let seen = Arc::new(Seen::default());
    thread::scope(|scope| {
        let serving = scope.spawn(|| {
            worker(
                &cores(),
                ServedExperts::of_model::<MadeUpRouted>(
                    Tensors::new(&made.0, &tensors).stored_as::<Dense>(),
                )
                .cached_in(slots(EVERY)),
            )
            .run_over(answers)
        });
        let mut ready = Engine::for_model::<MadeUpRouted>()
            .with_tensors(Tensors::new(&made.0, &tensors).stored_as::<Dense>())
            .on(&cores())
            .with_experts(|experts| experts.cached_in(slots(EVERY)))
            .with_experts(|experts| experts.provided_by(linked(Watched(asks, Arc::clone(&seen)))))
            .build()
            .unwrap();

        let cause = Error::WorkerLost;
        ready.release_peers(&cause);
        let why = let_go(serving.join().unwrap());
        assert!(why.contains(&cause.to_string()), "{why}");
        assert!(seen.stopped.load(Ordering::Relaxed));
        assert!(!seen.closed.load(Ordering::Relaxed));
        assert_eq!(*seen.aborted.lock().unwrap(), Some(cause.to_string()));

        // A repeated notification and failed finalization cannot abort again.
        ready.release_peers(&Error::UnpinPanic);
        let result = ready.finish::<()>(Err(Error::UnpinPanic));
        std::assert_matches!(result, Err(Error::UnpinPanic));
        assert_eq!(*seen.aborted.lock().unwrap(), Some(cause.to_string()));
        assert!(seen.closed.load(Ordering::Relaxed));
    });
}

#[test]
fn a_routing_rank_that_fails_once_linked_lets_the_other_go() {
    let made = MadeUpRouted::folder();
    let tensors = Checkpoint::read(&made.0).unwrap();
    // Its folder can't be read.
    let broken = MadeUpRouted::folder();
    fs::write(broken.0.join("config.json"), "{ not json").unwrap();
    fails_after_linking(&made.0, &Tensors::new(&broken.0, &tensors), None);
    // It is given a folder of experts, which the family doesn't read.
    let own = Tensors::new(&made.0, &tensors).experts_from(&made.0, &tensors);
    let got = fails_after_linking(&made.0, &own, None);
    std::assert_matches!(cause(&got), ModelError::ExpertFolder("made-up-routed"));
    // Its text files end at other ids than its engine, which it finds once its model is loaded.
    let text = Made::new("other-ends");
    made::write_tokens(&text.0);
    let other = json!({"eos_token_id": [7]}).to_string();
    fs::write(text.0.join("generation_config.json"), other).unwrap();
    let got = fails_after_linking(&made.0, &Tensors::new(&made.0, &tensors), Some(&text.0));
    std::assert_matches!(got, BuildError::Text(TextError::Ends { format, .. }) if format == [7]);
}

/// A request for the most likely reply to `prompt`, of at most [`NEW`] ids.
fn request(prompt: &str) -> Request {
    Request {
        conversation: Conversation {
            messages: vec![Message::User(Content::Text(prompt.to_owned()))],
            ..Conversation::default()
        },
        choosing: Choosing {
            temperature: Some(0.0),
            ..Choosing::default()
        },
        max_tokens: Some(NEW),
        ..Request::default()
    }
}

/// [`NEW`] greedy picks of `engine` after `prompt`.
fn greedy(engine: &mut impl TokenEngine, prompt: &[u32]) -> Vec<u32> {
    let chooser = Chooser::greedy();
    engine.read(prompt, &chooser, &Limit::None).unwrap();
    (0..NEW)
        .map(|_| engine.decode(&chooser, &Limit::None).unwrap().token)
        .collect()
}

#[test]
fn a_conversation_goes_in_and_its_reply_comes_out() {
    let made = MadeUpRouted::folder();
    let tensors = Checkpoint::read(&made.0).unwrap();
    let mut ready = Engine::for_model::<MadeUpRouted>()
        .with_tensors(Tensors::new(&made.0, &tensors).stored_as::<Dense>())
        .on(&cores())
        .with_experts(|experts| experts.cached_in(slots(EVERY)))
        .with_text()
        .build()
        .unwrap();
    // The prompt is the conversation as the family's format encodes it.
    let request = request("Say hello.");
    let format = ready.text().format();
    let encoded = format
        .encode(&request.conversation, &request.settings)
        .unwrap();
    let mut events = 0;
    let report = ready.run(&request, |_| events += 1).unwrap();
    assert_eq!(report.prompt, encoded.ids);
    assert_eq!(report.reply.len(), NEW);
    assert_eq!(report.finish, Finish::Limit);
    assert!(events > 0);
    // The reply is what the engine gives for those ids, with no text files.
    let mut ids = built!(made, tensors, slots(EVERY)).unwrap();
    assert_eq!(greedy(ids.engine(), &report.prompt), report.reply);
    // A reply with no limit ends where the model does: here at its first id, every id being an end.
    let every: Vec<u32> = (0..=made::END).collect();
    let ends = json!({"eos_token_id": every}).to_string();
    fs::write(made.0.join("generation_config.json"), ends).unwrap();
    let mut ending = Engine::for_model::<MadeUpRouted>()
        .with_tensors(Tensors::new(&made.0, &tensors).stored_as::<Dense>())
        .on(&cores())
        .with_experts(|experts| experts.cached_in(slots(EVERY)))
        .with_text()
        .build()
        .unwrap();
    let answer = ending.reply_to("Say hello.").unwrap();
    assert_eq!(answer.report.prompt, report.prompt);
    assert_eq!(answer.report.reply, report.reply[..1]);
    assert_eq!(answer.report.finish, Finish::End(report.reply[0]));
}

#[test]
fn a_reply_comes_apart_as_the_familys_format_reads_it() {
    let made = MadeUpRouted::folder();
    let tensors = Checkpoint::read(&made.0).unwrap();
    let ready = Engine::for_model::<MadeUpRouted>()
        .with_tensors(Tensors::new(&made.0, &tensors).stored_as::<Dense>())
        .on(&cores())
        .with_experts(|experts| experts.cached_in(slots(EVERY)))
        .with_text()
        .build()
        .unwrap();
    // A model that writes its reasoning, then its reply, then ends.
    let mut model = Scripted::new(made::script("Hmm.</think>Bonjour."));
    let answer = (ready.text())
        .reply_to(&mut model, "Say hello in French.")
        .unwrap();
    assert_eq!(answer.reply.reasoning().as_deref(), Some("Hmm."));
    assert_eq!(answer.reply.content().as_deref(), Some("Bonjour."));
    assert_eq!(answer.report.finish, Finish::End(made::END));
}

#[test]
fn text_files_are_the_folders_or_another_and_must_end_as_the_engine_does() {
    let made = MadeUpRouted::folder();
    let tensors = Checkpoint::read(&made.0).unwrap();
    let from = |text: &Path| {
        Engine::for_model::<MadeUpRouted>()
            .with_tensors(Tensors::new(&made.0, &tensors).stored_as::<Dense>())
            .on(&cores())
            .with_experts(|experts| experts.cached_in(slots(EVERY)))
            .with_text_from(text)
            .build()
    };
    // Another folder's, which name no ends: the format's own, which are the model's.
    let text = Made::new("text");
    made::write_tokens(&text.0);
    let ready = from(&text.0).unwrap();
    assert_eq!(ready.text().format().defaults().end_ids(), [made::END]);
    ready.finish(Ok(())).unwrap();
    // Ends that aren't the engine's are refused, naming both.
    let other = json!({"eos_token_id": [7]}).to_string();
    fs::write(text.0.join("generation_config.json"), other).unwrap();
    std::assert_matches!(
        from(&text.0).map(drop),
        Err(BuildError::Text(TextError::Ends { engine, format, .. }))
            if engine == [made::END] && format == [7]
    );
    // The model's folder ending there too, they agree: its generation settings are the engine's and the format's.
    fs::copy(
        text.0.join("generation_config.json"),
        made.0.join("generation_config.json"),
    )
    .unwrap();
    let mut ready = from(&text.0).unwrap();
    assert_eq!(ready.engine().ends(), [7]);
    ready.finish(Ok(())).unwrap();
    // A folder without text files has no chat format: the refusal names the family, the folder and the raw path.
    let none = Made::new("no-text");
    std::assert_matches!(
        from(&none.0).map(drop),
        Err(BuildError::Text(TextError::Format { model: "made-up-routed", path, .. }))
            if path == none.0
    );
}

#[test]
fn ranks_take_text_on_the_rank_that_routes() {
    let made = MadeUpRouted::folder();
    let tensors = Checkpoint::read(&made.0).unwrap();
    let mut alone = Engine::for_model::<MadeUpRouted>()
        .with_tensors(Tensors::new(&made.0, &tensors).stored_as::<Dense>())
        .on(&cores())
        .with_experts(|experts| experts.cached_in(slots(EVERY)))
        .with_text()
        .build()
        .unwrap();
    let want = alone.run(&request("Say hello."), |_| {}).unwrap();
    let (asks, answers) = inproc::link();
    let (reply, served) = thread::scope(|scope| {
        let serving = scope.spawn(|| {
            worker(
                &cores(),
                ServedExperts::of_model::<MadeUpRouted>(
                    Tensors::new(&made.0, &tensors).stored_as::<Dense>(),
                )
                .cached_in(slots(EVERY)),
            )
            .run_over(answers)
        });
        let mut ready = Engine::for_model::<MadeUpRouted>()
            .with_tensors(Tensors::new(&made.0, &tensors).stored_as::<Dense>())
            .on(&cores())
            .with_experts(|experts| experts.cached_in(slots(EVERY)))
            .with_text()
            .with_experts(|experts| experts.provided_by(linked(asks)))
            .build()
            .unwrap();
        let report = ready.run(&request("Say hello."), |_| {}).unwrap();
        ready.finish(Ok(())).unwrap();
        (report.reply, serving.join().unwrap())
    });
    assert_eq!(reply, want.reply);
    assert!(served.unwrap().answered > 0);
}

#[test]
fn what_a_rank_built_reports_and_ends_as_any_does() {
    let made = MadeUpRouted::folder();
    let tensors = Checkpoint::read(&made.0).unwrap();
    let mut ready = built!(made, tensors, slots(EVERY)).unwrap();
    picks(Ready::engine(&mut ready), &PROMPT, NEW);
    // A step that decodes lands once for each layer's route.
    let [decode, _] = ready.landings().unwrap();
    assert_eq!(decode, Config::routed().layers);
    let report = Ready::report(&mut ready).unwrap();
    for key in [
        "read_bytes",
        "reads",
        "marks_count_us",
        "tables",
        "accuracy",
    ] {
        assert!(!report[key].is_null(), "{key}: {report}");
    }
    assert_eq!(report["room"], json!([12, RECORD]));
    assert_eq!(report["guessed_new"], Value::Null);
    assert_eq!(
        report["landings_per_decode_and_check"][0],
        json!(Config::routed().layers)
    );
    // Alone, it has no link to count.
    let (outcome, link) = Ready::finish(ready, Ok(5)).unwrap();
    assert_eq!(outcome, 5);
    assert_eq!(link, json!({"exchanges": {"copied_by_policy": 0}}));
}

/// A guesser shown the rows each layer's router read.
struct Shown;

impl Guesses for Shown {
    fn observing(&self) -> Observing {
        Observing {
            router_input: true,
            picks: Need::No,
        }
    }
}

/// The made-up model's routers read its experts' own rows: a guesser shown them adds no operand, so each step's values live as long
/// as with no guesser.
#[test]
fn a_guesser_is_shown_the_made_up_models_router_rows_with_no_operand_of_their_own() {
    let (backend, config) = (Backend::new(), Config::routed());
    let layers = (0..u16::try_from(config.layers).unwrap()).map(|layer| (layer, config.experts));
    let placement = Placement::by_rule(0, layers, |key| key.expert % 2);
    for shape in [
        StepShape::Decode { sequences: 1 },
        StepShape::Prefill { tokens: 5 },
    ] {
        let plan = || {
            let mut cx = PlanCtx::new(&backend);
            <testing::RoutedModel<Backend, Arc<Resident<Backend>>> as Architecture<Backend>>::plan(
                &config, shape, &mut cx,
            )
            .unwrap()
        };
        let split = |plan: &mut StepPlan<Backend>, shown: bool| {
            let links = BTreeMap::from([(1, inproc::link().0)]);
            let pass = ExpertParallel::<Backend, testing::Experts, _, ()>::new(
                Arc::new(Backend::new()),
                placement.clone(),
                Arc::new(Linked::new(links)),
                (),
            );
            if shown {
                pass.guessing(Shown).run(plan).unwrap();
            } else {
                pass.run(plan).unwrap();
            }
        };
        let (mut shown, mut without) = (plan(), plan());
        split(&mut shown, true);
        split(&mut without, false);

        let locals = (shown.stages().iter()).filter_map(|stage| match stage.block {
            Block::MoeLocal { observed, .. } => Some(observed),
            _ => None,
        });
        let observed: Vec<_> = locals.collect();
        assert_eq!(observed.len(), config.layers, "{shape:?}");
        assert!(
            observed.iter().all(|o| matches!(o, Observed::X(_))),
            "{shape:?}"
        );
        for (with, other) in shown.stages().iter().zip(without.stages()) {
            assert_eq!(with.inputs, other.inputs, "{shape:?}");
        }
    }
}
