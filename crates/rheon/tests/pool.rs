//! Experts shared by the devices of one host: wherever each runs, a model says what it says on one device, and what goes wrong on a
//! device beside the model's fails the step, or the build, and ends.

#![cfg(unix)]

use std::{
    assert_matches,
    borrow::Cow,
    fs,
    ops::Range,
    path::Path,
    sync::{
        Arc, Condvar, Mutex, PoisonError,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

use rheon::{
    Backend, Dense, Engine, Error, ExpertKey, Experts, Resource, Result, Sequence,
    builder::{
        BuildError, ExpertPool, LinkedExperts, LocalExperts, Ready, ServedExperts,
        placement::{ByUse, CannotRun, HelperShare, PlacementError},
        provider::ProviderError,
        sections::SourceSettings,
        store::{
            Arena, Disks, EqualSlots, ExpertFiles, LoadingStrategy, Made, MakeReader, MakeStore,
        },
    },
    cluster::{Device, Host, InMemory, Local},
    cpu::Cpu,
    experts_ssd as ssd,
    experts_store::{self as experts, Keep, Reader, Recent, Room},
    family::Tensors,
    safetensors::Checkpoint,
    settings::{Error as SettingsError, Layers, Section, Settings},
    testing::{Config, MadeUpRouted, Written, picks, routed_settings, worker},
    transport::inproc,
};
use rheon_devices::DevicesError;
use rheon_testing::{cause, steps::step_passed};
use serde::{Deserialize, Serialize};
use serde_json::json;

/// The prompt every run reads.
const PROMPT: [u32; 10] = [1, 70, 33, 202, 8, 104, 6, 1, 33, 250];
/// Tokens decoded after it, at most.
const NEW: usize = 12;

type Cores = Device<Cpu, InMemory>;

/// Devices called `names` of `host`, each its cores.
fn of<const N: usize>(host: &Host<Local>, names: [&str; N]) -> [Cores; N] {
    names.map(|name| host.device(name).driven_by(Cpu).host_memory())
}

/// A builder of the made-up model of the folder `$dir` on `$device`, of `$settings`, its experts chosen as `$choose` says.
macro_rules! built {
    ($dir:expr, $device:expr, $settings:expr, $choose:expr) => {{
        let dir: &Path = $dir;
        let tensors = Checkpoint::read(dir).unwrap();
        Engine::for_model::<MadeUpRouted>()
            .with_tensors(Tensors::new(dir, tensors).stored_as::<Dense>())
            .on($device)
            .with_experts($choose)
            .with_settings($settings)
            .build()
    }};
}

/// What a built engine says: the bits of every logit of a step that reads the prompt and of one that decodes a token, and what it picks
/// after the prompt, with log probabilities. And its report.
macro_rules! said {
    ($built:expr) => {{
        let mut ready = $built.unwrap();
        let engine = ready.engine();
        let model = (engine.model(), engine.model().config());
        let mut sequence = Sequence::new(engine.model().state().unwrap());
        let logits: Vec<Vec<u32>> = [&PROMPT[..], &[4]]
            .map(|tokens| {
                let passes = engine.passes();
                let logits = step_passed(engine.backend(), model, passes, &mut sequence, tokens);
                logits.iter().map(|logit| logit.to_bits()).collect()
            })
            .into();
        assert_eq!(logits[0].len(), PROMPT.len() * Config::routed().vocab);
        drop(sequence);
        let got = (logits, picks(ready.engine(), &PROMPT, NEW));
        Ready::finish(ready, Ok(got)).unwrap()
    }};
}

#[test]
fn experts_shared_by_two_devices_give_one_devices_bytes() {
    let made = MadeUpRouted::folder();
    let dir = &made.0;
    let desk = Host::local("desk");
    let [gpu, cores] = of(&desk, ["gpu", "cores"]);
    let (want, _) = said!(built!(dir, &gpu, routed_settings(&[]), |experts| experts));

    // All on the model's device, some on each, and all on the other; the model's device listed first and last.
    for share in ["0.0", "0.5", "1.0"] {
        let settings = || routed_settings(&[&format!("placement.helper_share={share}")]);
        let (got, _) = said!(built!(dir, &gpu, settings(), |experts| {
            experts.provided_by(ExpertPool::over(&gpu).and(&cores))
        }));
        assert_eq!(got, want, "{share}");
        let (got, _) = said!(built!(dir, &gpu, settings(), |experts| {
            experts.provided_by(ExpertPool::over(&cores).and(&gpu).placed_by(HelperShare))
        }));
        assert_eq!(got, want, "{share}");
        // Alone, without a pool.
        let (got, _) = said!(built!(dir, &gpu, settings(), |experts| experts.provided_by(&cores)));
        assert_eq!(got, want, "{share}");
    }

    // Three devices, and the model's own not among them.
    let [arc] = of(&desk, ["arc"]);
    let weights = "placement.weights={\"desk.cores\": 1.0, \"desk.arc\": 2.0}";
    let settings = || routed_settings(&["placement.helper_share=0.6", weights]);
    let (got, _) = said!(built!(dir, &gpu, settings(), |experts| {
        experts.provided_by(ExpertPool::over(&cores).and(&gpu).and(&arc))
    }));
    assert_eq!(got, want);
    let (got, _) = said!(built!(dir, &gpu, settings(), |experts| {
        experts.provided_by(ExpertPool::over(&cores).and(&arc))
    }));
    assert_eq!(got, want);
}

/// Of a pool of the model's device alone, or of one beside it that is given nothing, nothing is asked of anyone.
#[test]
fn a_pool_of_the_models_device_alone_is_an_engine_without_one() {
    let made = MadeUpRouted::folder();
    let dir = &made.0;
    let desk = Host::local("desk");
    let [gpu, cores] = of(&desk, ["gpu", "cores"]);

    let mut plain = built!(dir, &gpu, routed_settings(&[]), |experts| experts).unwrap();
    let want = (
        plain.landings().unwrap(),
        plain.room(),
        picks(plain.engine(), &PROMPT, NEW),
    );
    plain.finish(Ok(())).unwrap();

    let mut alone = built!(dir, &gpu, routed_settings(&[]), |experts| {
        experts.provided_by(ExpertPool::over(&gpu))
    })
    .unwrap();
    let got = (
        alone.landings().unwrap(),
        alone.room(),
        picks(alone.engine(), &PROMPT, NEW),
    );
    assert_eq!(got, want);
    assert!(alone.marks().answers().kept.is_empty());
    alone.finish(Ok(())).unwrap();

    // One with nothing to run takes no room, though its settings give it some.
    let settings = routed_settings(&["placement.helper_share=0.0"]);
    let mut idle = built!(dir, &gpu, settings, |experts| {
        experts.provided_by(ExpertPool::over(&gpu).and(&cores))
    })
    .unwrap();
    assert_eq!(picks(idle.engine(), &PROMPT, NEW), want.2);
    let ((), report) = Ready::finish(idle, Ok(())).unwrap();
    let cores_did = &report["exchanges"]["desk.cores"];
    assert_eq!(
        (&cores_did["room"][0], &cores_did["answered"]),
        (&json!(0), &json!(0))
    );
}

/// Each device's own settings and choices are its own, and what it did is reported by its name.
#[test]
fn a_device_has_a_store_and_a_guesser_of_its_own() {
    let made = MadeUpRouted::folder();
    let dir = &made.0;
    let desk = Host::local("desk");
    let [gpu, cores] = of(&desk, ["gpu", "cores"]);
    let (want, _) = said!(built!(dir, &gpu, routed_settings(&[]), |experts| experts));

    let copied = MadeUpRouted::folder();
    let sources = format!(
        "devices.cores.store.sources=[{:?}, {:?}]",
        dir.to_str().unwrap(),
        copied.0.to_str().unwrap(),
    );
    let settings = || {
        routed_settings(&[
            "placement.helper_share=0.5",
            "guesses.ahead=[2]",
            "store.slots=7",
            "devices.cores.store.slots=9",
            &sources,
        ])
    };
    let mut ready = built!(dir, &gpu, settings(), |experts| {
        experts.provided_by(ExpertPool::over(&gpu).and(&cores))
    })
    .unwrap();
    assert_eq!(ready.room()[0], 7);
    let got = picks(ready.engine(), &PROMPT, NEW);
    assert_eq!(got, want.1);
    let answers = ready.marks().answers().kept;
    let rows: usize = answers.iter().map(|answer| answer.rows).sum();
    assert!(rows > PROMPT.len() && answers.iter().all(|answer| answer.peer == 1));
    let ((), report) = Ready::finish(ready, Ok(())).unwrap();
    let cores_did = &report["exchanges"]["desk.cores"];
    assert_eq!(cores_did["room"][0], 9);
    assert_eq!(cores_did["read_bytes"].as_array().unwrap().len(), 2);
    assert!(cores_did["guessed_new"].is_array() && cores_did["answered"].as_u64() > Some(0));

    let local =
        || LocalExperts::on(&cores).cached_in(EqualSlots::default().evicted_by(Recent::default()));
    let (got, report) = said!(built!(dir, &gpu, settings(), |experts| {
        experts.provided_by(ExpertPool::over(&gpu).and(local().without_guesses()))
    }));
    assert_eq!(got, want);
    assert!(report["exchanges"]["desk.cores"]["guessed_new"].is_null());
}

/// A pool takes anything that provides experts: ranks over links beside devices.
#[test]
fn a_pool_has_ranks_beside_devices() {
    let made = MadeUpRouted::folder();
    let dir = &made.0;
    let desk = Host::local("desk");
    let [gpu, cores, far] = of(&desk, ["gpu", "cores", "far"]);
    let (want, _) = said!(built!(dir, &gpu, routed_settings(&[]), |experts| experts));

    for first in [true, false] {
        let (asks, answers) = inproc::link();
        let tensors = Checkpoint::read(dir).unwrap();
        let (got, answered) = thread::scope(|scope| {
            let serving = scope.spawn(|| {
                worker(
                    &far,
                    ServedExperts::of_model::<MadeUpRouted>(
                        Tensors::new(dir, &tensors).stored_as::<Dense>(),
                    ),
                )
                .with_settings(routed_settings(&[]))
                .run_over(answers)
            });
            // A link is called by its target's number.
            let link = if first { "link.1" } else { "link.2" };
            let weights = format!("placement.weights={{\"desk.cores\": 1, {link:?}: 1}}");
            let settings = routed_settings(&["placement.helper_share=0.7", &weights]);
            let linked = LinkedExperts::over(asks);
            let (got, _) = if first {
                let pool = ExpertPool::over(linked).and(&cores).and(&gpu);
                said!(built!(dir, &gpu, settings, |e| e.provided_by(pool)))
            } else {
                let pool = ExpertPool::over(&gpu).and(&cores).and(linked);
                said!(built!(dir, &gpu, settings, |e| e.provided_by(pool)))
            };
            (got, serving.join().unwrap().unwrap().answered)
        });
        assert_eq!(got, want);
        assert!(answered > 0);
    }
}

/// What can't work is refused by name, before anything is loaded.
#[test]
fn pools_that_cannot_work_are_refused() {
    let made = MadeUpRouted::folder();
    let dir = &made.0;
    let desk = Host::local("desk");
    let [gpu, cores] = of(&desk, ["gpu", "cores"]);
    let settings = || routed_settings(&[]);

    macro_rules! refused {
        ($settings:expr, $pool:expr) => {
            built!(dir, &gpu, $settings, |experts| experts.provided_by($pool))
                .map(drop)
                .unwrap_err()
        };
    }

    let twice = refused!(settings(), ExpertPool::over(&cores).and(&gpu).and(&cores));
    assert_eq!(
        cause::<ProviderError>(&twice),
        &ProviderError::Twice("desk.cores".into())
    );
    let twice = refused!(settings(), ExpertPool::over(&gpu).and(&gpu));
    assert_eq!(
        cause::<ProviderError>(&twice),
        &ProviderError::Twice("desk.gpu".into())
    );
    let chosen = refused!(
        settings(),
        ExpertPool::over(LocalExperts::on(&gpu).without_guesses())
    );
    assert_eq!(
        cause::<ProviderError>(&chosen),
        &ProviderError::Chosen("desk.gpu".into())
    );
    let nested = refused!(
        settings(),
        ExpertPool::over(&gpu).and(ExpertPool::over(&cores))
    );
    assert_eq!(cause::<ProviderError>(&nested), &ProviderError::Pooled);

    // A device of another host, though its name is the same.
    let [far] = of(&Host::local("desk"), ["far"]);
    let other = refused!(settings(), ExpertPool::over(&gpu).and(&far));
    assert_matches!(cause(&other), DevicesError::Host { device, .. } if device == "far");

    // Weights for a device that isn't there.
    let named = refused!(
        routed_settings(&["placement.weights={\"desk.arc\": 1}"]),
        ExpertPool::over(&gpu).and(&cores)
    );
    assert_matches!(
        named,
        BuildError::Settings(SettingsError::Named { name, .. }) if name == "desk.arc"
    );

    // Nor is there a name for the model's device in a pool without it.
    let named = refused!(
        routed_settings(&["placement.rooms={\"desk.gpu\": 1}"]),
        ExpertPool::over(&cores)
    );
    assert_matches!(named, BuildError::Settings(SettingsError::Named { .. }));

    // Two stores that would record in one file.
    let record = format!("store.record={:?}", made.0.join("record"));
    let recorded = refused!(
        routed_settings(&["placement.helper_share=0.5", &record]),
        ExpertPool::over(&gpu).and(&cores)
    );
    assert_matches!(cause(&recorded), ProviderError::Recorded { other, .. } if other == "desk.cores");

    // Without the model's device, somebody else has to run every expert.
    let left = Written(vec![vec![0; 4]; 8]);
    let left = built!(dir, &gpu, settings(), |experts| {
        experts.provided_by(ExpertPool::over(&cores).placed_by(left))
    });
    let left = left.map(drop).unwrap_err();
    assert_matches!(cause(&left), PlacementError::Unassigned { .. });
}

/// The settings of a model's device of `own` slots and of one beside it, `desk.cores`, of `beside`, with each of `changes`.
fn slots([own, beside]: [usize; 2], changes: &[&str]) -> Settings {
    let own = format!("store.slots={own}");
    let beside = format!("devices.cores.store.slots={beside}");
    let changes = [&[own.as_str(), &beside], changes].concat();
    routed_settings(&changes)
}

/// Each device of a pool needs a slot for every expert of a layer that it runs, as one step may ask for them all. A model's device without
/// a pool may have fewer.
#[test]
fn a_device_with_fewer_slots_than_it_runs_of_a_layer_is_refused() {
    let made = MadeUpRouted::folder();
    let dir = &made.0;
    let desk = Host::local("desk");
    let [gpu, cores] = of(&desk, ["gpu", "cores"]);
    // Three of the first layer's experts on each, and four of the second's on the cores.
    let placed = || Written(vec![vec![0, 1, 0, 1, 0, 1], vec![1, 1, 0, 1, 0, 1]]);
    let refused = |room| {
        let built = built!(dir, &gpu, slots(room, &[]), |experts| {
            experts.provided_by(ExpertPool::over(&gpu).and(&cores).placed_by(placed()))
        });
        let error = built.map(drop).unwrap_err();
        cause::<ProviderError>(&error).clone()
    };

    let cannot = |called: &str, target, [layer, experts, slots]: [usize; 3]| {
        let layer = u16::try_from(layer).unwrap();
        ProviderError::CannotRun {
            target: called.into(),
            source: CannotRun::Slots {
                layer,
                target,
                experts,
                slots,
            },
        }
    };
    assert_eq!(refused([3, 3]), cannot("desk.cores", 1, [1, 4, 3]));
    assert_eq!(refused([2, 4]), cannot("desk.gpu", 0, [0, 3, 2]));

    // Without a pool that is found when a step asks for more.
    let mut alone = built!(dir, &gpu, slots([1, 1], &[]), |experts| experts).unwrap();
    let failed = alone.engine().read(&PROMPT).map(drop);
    let error = failed.as_ref().unwrap_err();
    assert_matches!(error.primary(), Error::Pinned(Resource::ExpertStore));
    assert!(alone.finish(failed).is_err());
}

/// What a device that is given nothing says of its store is asked of nobody, without a pool and of a model's device that isn't in one.
#[test]
fn a_store_that_nobody_needs_may_be_set_to_anything() {
    let made = MadeUpRouted::folder();
    let dir = &made.0;
    let desk = Host::local("desk");
    let [gpu, cores] = of(&desk, ["gpu", "cores"]);
    // More GiB than there are bytes to count them in.
    let settings = || {
        let layers = Layers::new().toml(
            "[store]\ngib = 9000000000000000000\n[devices.cores.store]\nslots = 12\n[placement]\nhelper_share = 1.0",
        );
        layers.settings().unwrap()
    };
    let alone = built!(dir, &gpu, settings(), |experts| experts.provided_by(&cores));
    alone.unwrap().finish(Ok(())).unwrap();
    let pooled = built!(dir, &gpu, settings(), |experts| {
        experts.provided_by(ExpertPool::over(&cores))
    });
    pooled.unwrap().finish(Ok(())).unwrap();
}

/// With just as many slots as a layer asks for, no layer finds them held by the one before it, whichever of the two is split over the
/// devices, and whether either of them guesses.
#[test]
fn as_many_slots_as_a_layer_asks_for_are_enough() {
    let made = MadeUpRouted::folder();
    let dir = &made.0;
    let desk = Host::local("desk");
    let [gpu, cores] = of(&desk, ["gpu", "cores"]);
    let (want, _) = said!(built!(dir, &gpu, routed_settings(&[]), |experts| experts));

    let (whole, split) = (vec![0; 6], vec![0, 1, 0, 1, 0, 1]);
    let (most, others) = (vec![0, 0, 0, 0, 1, 1], vec![1, 1, 1, 1, 0, 0]);
    let mut guessed = [0, 0];
    for (layers, room) in [
        ([split.clone(), whole.clone()], [6, 3]),
        ([whole.clone(), split.clone()], [6, 3]),
        ([split.clone(), split], [3, 3]),
        ([most, others], [4, 4]),
        ([whole.clone(), vec![1; 6]], [6, 6]),
        ([whole.clone(), whole], [6, 0]),
    ] {
        for ahead in ["guesses.ahead=[]", "guesses.ahead=[1]"] {
            let settings = || slots(room, &["load.preload=false", ahead]);
            let pool = || {
                let placed = Written(layers.to_vec());
                ExpertPool::over(&gpu).and(&cores).placed_by(placed)
            };
            let ready = built!(dir, &gpu, settings(), |e| e.provided_by(pool()));
            let mut ready = ready.unwrap();
            let got = picks(ready.engine(), &PROMPT, NEW);
            assert_eq!(got, want.1, "{layers:?} {ahead}");
            let own = ready.guessed().map_or(0, |[guessed, _]| guessed);
            let ((), report) = Ready::finish(ready, Ok(())).unwrap();
            let beside = &report["exchanges"]["desk.cores"]["guessed_new"][0];
            guessed[0] += own;
            guessed[1] += beside.as_u64().unwrap_or(0);

            // The model's device guessing nothing, a layer that is whole there isn't split for the guesser.
            let (got, _) = said!(built!(dir, &gpu, settings(), |experts| {
                experts.without_guesses().provided_by(pool())
            }));
            assert_eq!(got, want, "{layers:?} {ahead}, the model's device without");
        }
    }
    assert!(guessed.iter().all(|&count| count > 0), "{guessed:?}");
}

/// Without `placement.rooms`, each device of a pool is given as many of the most used experts as it has slots.
#[test]
fn a_pool_gives_each_device_as_many_of_the_most_used_as_it_has_slots() {
    let made = MadeUpRouted::folder();
    let dir = &made.0;
    let desk = Host::local("desk");
    let [gpu, cores] = of(&desk, ["gpu", "cores"]);
    let (want, _) = said!(built!(dir, &gpu, routed_settings(&[]), |experts| experts));

    // The second layer's are used the most: the model's device has slots for them alone, though its share is none.
    let path = made.0.join("uses.json");
    let uses = (0..2).flat_map(|layer| (0..6).map(move |expert| [layer, expert, 1 + layer]));
    fs::write(&path, json!(uses.collect::<Vec<_>>()).to_string()).unwrap();
    let uses = format!("placement.uses={path:?}");
    let asked = |rooms: &[&str]| {
        let changes = [&["placement.helper_share=1.0", uses.as_str()], rooms].concat();
        let (got, report) = said!(built!(dir, &gpu, slots([6, 12], &changes), |experts| {
            experts.provided_by(ExpertPool::over(&gpu).and(&cores).placed_by(ByUse))
        }));
        assert_eq!(got, want, "{rooms:?}");
        let layers = &report["exchanges"]["desk.cores"]["layers_asked_ready_late"];
        let layers = layers.as_array().unwrap().iter();
        layers.map(|of| of[0].clone()).collect::<Vec<_>>()
    };
    assert_eq!(asked(&[]), [json!(0)]);
    // As the settings say, where they do: also that nobody is given any.
    for rooms in ["{\"desk.cores\": 12}", "{}", "[]"] {
        let rooms = format!("placement.rooms={rooms}");
        assert_eq!(asked(&[&rooms]), [json!(0), json!(1)], "{rooms}");
    }
}

/// Loads as the cache does by itself, and says that one of its slots is its own.
#[derive(Default)]
struct KeepsOne;

impl<B: Backend> LoadingStrategy<B> for KeepsOne {
    type Settings = ();
    type Store<R: Reader + 'static, K: Keep + 'static, L: Room<B> + 'static> =
        experts::OnDemand<B, R, K, L>;

    fn slots(&self, slots: usize, (): &()) -> Option<usize> {
        slots.checked_sub(1)
    }

    fn start<R: Reader + 'static, K: Keep + 'static, L: Room<B> + 'static>(
        self,
        cache: experts::OnDemand<B, R, K, L>,
        _: &[ExpertKey],
        (): &(),
    ) -> Result<Self::Store<R, K, L>> {
        Ok(cache)
    }

    fn cache<R: Reader + 'static, K: Keep + 'static, L: Room<B> + 'static>(
        store: &Self::Store<R, K, L>,
    ) -> &experts::OnDemand<B, R, K, L> {
        store
    }
}

/// A pool counts on the slots that a device's cache leaves for any expert. One with others says of none, so that it is refused nothing for
/// them, and is given the most used only as the settings say.
#[test]
fn a_pool_counts_on_what_a_cache_offers() {
    let made = MadeUpRouted::folder();
    let dir = &made.0;
    let desk = Host::local("desk");
    let [gpu, cores] = of(&desk, ["gpu", "cores"]);

    // Four experts of a layer on the cores, whose four slots are enough unless one is its loading's own.
    let placed = || Written(vec![vec![0, 1, 0, 1, 0, 1], vec![1, 1, 0, 1, 0, 1]]);
    let keeps = EqualSlots::default().loaded_using::<KeepsOne>();
    let refused = built!(dir, &gpu, slots([6, 4], &[]), |experts| {
        let beside = LocalExperts::on(&cores).cached_in(keeps);
        experts.provided_by(ExpertPool::over(&gpu).and(beside).placed_by(placed()))
    });
    let error = refused.map(drop).unwrap_err();
    assert_matches!(
        cause::<ProviderError>(&error),
        ProviderError::CannotRun {
            target,
            source: CannotRun::Slots {
                experts: 4,
                slots: 3,
                ..
            }
        } if target == "desk.cores"
    );
    let arena = built!(dir, &gpu, slots([6, 3], &[]), |experts| {
        let beside = LocalExperts::on(&cores).cached_using::<Arena>();
        experts.provided_by(ExpertPool::over(&gpu).and(beside).placed_by(placed()))
    });
    arena.unwrap().finish(Ok(())).unwrap();

    // The model's device offers no slots of its arena, so the cores run all, unless the settings say what room it has.
    let (want, _) = said!(built!(dir, &gpu, routed_settings(&[]), |experts| experts));
    let path = made.0.join("uses.json");
    let uses = (0..2).flat_map(|layer| (0..6).map(move |expert| [layer, expert, 1 + layer]));
    fs::write(&path, json!(uses.collect::<Vec<_>>()).to_string()).unwrap();
    let uses = format!("placement.uses={path:?}");
    for (rooms, layers) in [(&[][..], 2), (&["placement.rooms={\"desk.gpu\": 6}"], 1)] {
        let changes = [&["placement.helper_share=1.0", uses.as_str()], rooms].concat();
        let (got, report) = said!(built!(dir, &gpu, slots([6, 12], &changes), |experts| {
            let pool = ExpertPool::over(&gpu).and(&cores).placed_by(ByUse);
            experts.cached_using::<Arena>().provided_by(pool)
        }));
        assert_eq!(got, want, "{rooms:?}");
        let asked = &report["exchanges"]["desk.cores"]["layers_asked_ready_late"];
        assert_eq!(asked.as_array().unwrap().len(), layers, "{rooms:?}");
    }
}

/// Makes the store that a builder makes unless told otherwise, and says that it will take what `sized.bytes` says.
#[derive(Clone)]
struct Sized(Arc<AtomicBool>);

#[derive(Debug, Deserialize, Serialize)]
struct SizedSettings {
    bytes: usize,
}

impl Section for SizedSettings {
    const NAME: &'static str = "sized";
}

type Plain<B, X, T> = <EqualSlots as MakeStore<B, X, T>>::Settings;

impl<B: Backend, X: Experts, T> MakeStore<B, X, T> for Sized {
    type Settings = (Plain<B, X, T>, SizedSettings);
    type Opened = (<EqualSlots as MakeStore<B, X, T>>::Opened, Arc<AtomicBool>);
    type Store = <EqualSlots as MakeStore<B, X, T>>::Store;

    fn open(self, files: ExpertFiles<'_, X, T>, settings: &Self::Settings) -> Result<Self::Opened> {
        let opened = MakeStore::<B, X, T>::open(EqualSlots::default(), files, &settings.0)?;
        Ok((opened, self.0))
    }

    fn has((opened, _): &Self::Opened, key: ExpertKey) -> bool {
        <EqualSlots as MakeStore<B, X, T>>::has(opened, key)
    }

    fn size(_: &Self::Opened, _: &[ExpertKey], settings: &Self::Settings) -> Result<[usize; 2]> {
        Ok([1, settings.1.bytes])
    }

    fn make(
        (opened, made): Self::Opened,
        backend: &Arc<B>,
        owned: &[ExpertKey],
        settings: &Self::Settings,
    ) -> Result<Made<Self::Store>> {
        made.store(true, Ordering::Relaxed);
        <EqualSlots as MakeStore<B, X, T>>::make(opened, backend, owned, &settings.0)
    }

    fn room(store: &Self::Store) -> [usize; 2] {
        <EqualSlots as MakeStore<B, X, T>>::room(store)
    }
}

/// Two stores, and the rows copied between, may take exactly what their host says. With one byte more no store is made.
#[test]
fn the_hosts_memory_is_counted_once_over_its_devices() {
    let folder = MadeUpRouted::folder();
    let dir = &folder.0;
    let run = |own: usize, beside: usize| {
        let desk = Host::local("desk").memory_gib(1);
        let [gpu, cores] = of(&desk, ["gpu", "cores"]);
        let made = Arc::new(AtomicBool::new(false));
        let settings = routed_settings(&[
            "placement.helper_share=0.5",
            &format!("sized.bytes={own}"),
            &format!("devices.cores.sized.bytes={beside}"),
        ]);
        let built = built!(dir, &gpu, settings, |experts| {
            let local = LocalExperts::on(&cores).cached_in(Sized(Arc::clone(&made)));
            experts
                .cached_in(Sized(Arc::clone(&made)))
                .provided_by(ExpertPool::over(&gpu).and(local))
        });
        let ran = built.map(|ready| ready.finish(Ok(())).unwrap());
        (ran, made.load(Ordering::Relaxed))
    };

    // What is copied is what is missing where the stores alone take it all.
    let gib = 1 << 30;
    let (over, made) = run(1000, gib - 1000);
    let over = over.unwrap_err();
    let ProviderError::Memory {
        host,
        has,
        needs,
        of,
    } = cause(&over)
    else {
        panic!("{over}");
    };
    assert_eq!((host.as_str(), *has, made), ("desk", 1 << 30, false));
    assert!(of.contains("desk.gpu 1000, desk.cores "), "{of}");
    let copied = usize::try_from(needs - has).unwrap();
    assert!(copied > 0);

    let (ran, made) = run(1000, gib - 1000 - copied);
    ran.unwrap();
    assert!(made);
    let (over, made) = run(1001, gib - 1000 - copied);
    assert!(over.is_err() && !made);
}

/// A device takes no more of its own memory than it says that it may, whatever its host says, alone as in a pool: its store, and the rows
/// that it is sent and makes. With one byte more no store is made.
#[test]
fn a_devices_own_memory_is_held_to_what_it_says() {
    let folder = MadeUpRouted::folder();
    let dir = &folder.0;
    let desk = Host::local("desk");
    let [gpu] = of(&desk, ["gpu"]);
    let card = desk.device("card").driven_by(Cpu).own_memory_gib(1);
    let settings = |bytes: usize| {
        let bytes = format!("devices.card.sized.bytes={bytes}");
        routed_settings(&["placement.helper_share=0.5", "sized.bytes=1", &bytes])
    };
    let run = |pooled, bytes| {
        let made = Arc::new(AtomicBool::new(false));
        let sized = || Sized(Arc::clone(&made));
        let beside = LocalExperts::on(&card).cached_in(sized());
        let settings = settings(bytes);
        let ran = if pooled {
            let pool = ExpertPool::over(&gpu).and(beside);
            let built = built!(dir, &gpu, settings, |experts| {
                experts.cached_in(sized()).provided_by(pool)
            });
            built.map(|ready| ready.finish(Ok(())).unwrap())
        } else {
            let built = built!(dir, &gpu, settings, |experts| {
                experts.cached_in(sized()).provided_by(beside)
            });
            built.map(|ready| ready.finish(Ok(())).unwrap())
        };
        (ran, made.load(Ordering::Relaxed))
    };

    let gib = 1 << 30;
    for pooled in [true, false] {
        // The rows are what is missing where the store alone takes it all.
        let (over, made) = run(pooled, gib);
        let over = over.unwrap_err();
        let ProviderError::OwnMemory {
            device,
            has,
            needs,
            of,
        } = cause(&over)
        else {
            panic!("{over}");
        };
        assert_eq!((device.as_str(), *has, made), ("desk.card", 1 << 30, false));
        assert_eq!(*of, format!("desk.card {needs}"));
        let rows = usize::try_from(needs - has).unwrap();
        assert!(rows > 0);

        let (ran, made) = run(pooled, gib - rows);
        ran.unwrap();
        assert!(made);
        let (over, made) = run(pooled, gib - rows + 1);
        assert!(over.is_err() && !made);
    }

    // A rank that serves over a link: its store.
    let far = Host::local("far");
    let run = |name: &str, bytes: usize| {
        let card = far.device(name).driven_by(Cpu).own_memory_gib(1);
        let (asks, answers) = inproc::link();
        let tensors = Checkpoint::read(dir).unwrap();
        thread::scope(|scope| {
            let serving = scope.spawn(|| {
                worker(
                    &card,
                    ServedExperts::of_model::<MadeUpRouted>(
                        Tensors::new(dir, &tensors).stored_as::<Dense>(),
                    )
                    .cached_in(Sized(Arc::default())),
                )
                .with_settings(routed_settings(&[&format!("sized.bytes={bytes}")]))
                .run_over(answers)
            });
            let linked = LinkedExperts::over(asks);
            let routing = built!(dir, &gpu, routed_settings(&[]), |e| e.provided_by(linked));
            let routed = routing.map(|ready| ready.finish(Ok(())).unwrap());
            (routed, serving.join().unwrap())
        })
    };
    let (routed, served) = run("card", gib);
    routed.unwrap();
    served.unwrap();
    let (routed, served) = run("smaller", gib + 1);
    assert!(routed.is_err());
    let over = served.unwrap_err();
    assert_matches!(cause(&over), ProviderError::OwnMemory { device, .. } if device == "far.smaller");

    // The model's own device, which nothing is provided for.
    let card = desk.device("own").driven_by(Cpu).own_memory_gib(1);
    let run = |bytes: usize| {
        let settings = routed_settings(&[&format!("sized.bytes={bytes}")]);
        let sized = Sized(Arc::default());
        let built = built!(dir, &card, settings, |experts| experts.cached_in(sized));
        built.map(|ready| ready.finish(Ok(())).unwrap())
    };
    run(gib).unwrap();
    let over = run(gib + 1).unwrap_err();
    assert_matches!(cause(&over), ProviderError::OwnMemory { device, .. } if device == "desk.own");
}

/// How a reader is held up, or made to fail.
#[derive(Clone, Default)]
struct Gate(Arc<(Mutex<bool>, Condvar)>, Arc<AtomicBool>);

impl Gate {
    fn shut(&self, shut: bool) {
        *self.0.0.lock().unwrap() = shut;
        self.0.1.notify_all();
    }

    fn passed(&self) -> Result<()> {
        let mut shut = self.0.0.lock().unwrap_or_else(PoisonError::into_inner);
        while *shut {
            shut = self.0.1.wait(shut).unwrap_or_else(PoisonError::into_inner);
        }
        if self.1.load(Ordering::Relaxed) {
            return Err(Error::Abandoned);
        }
        Ok(())
    }
}

/// Reads as the disks do, once its gate lets it.
struct Gated(Gate);

struct GatedReader<R>(R, Gate);

impl<X: Experts, T> MakeReader<X, T> for Gated {
    type Settings = SourceSettings;
    type Reader = GatedReader<ssd::Disks<X>>;

    fn open(self, files: ExpertFiles<'_, X, T>, settings: &SourceSettings) -> Result<Self::Reader> {
        Ok(GatedReader(Disks.open(files, settings)?, self.0))
    }
}

impl<R: Reader> Reader for GatedReader<R> {
    fn size(&self) -> usize {
        self.0.size()
    }

    fn parts(&self, key: ExpertKey) -> Result<Vec<Range<usize>>> {
        self.0.parts(key)
    }

    fn read(&self, key: ExpertKey, part: usize) -> Result<Cow<'_, [u8]>> {
        self.1.passed()?;
        self.0.read(key, part)
    }
}

/// The model's step waits for a device that is slow; one that fails fails the step, and what it read before stands; and an engine whose
/// device is still busy as it ends waits for it.
#[test]
fn a_device_beside_may_be_slow_or_fail() {
    let made = MadeUpRouted::folder();
    let dir = &made.0;
    let desk = Host::local("desk");
    let [gpu, cores] = of(&desk, ["gpu", "cores"]);
    let mut plain = built!(dir, &gpu, routed_settings(&[]), |experts| experts).unwrap();
    let want = picks(plain.engine(), &PROMPT, NEW);
    plain.finish(Ok(())).unwrap();

    let gate = Gate::default();
    let pool = || {
        let beside = LocalExperts::on(&cores).without_guesses();
        let beside = beside.cached_in(EqualSlots::default().read_by(Gated(gate.clone())));
        ExpertPool::over(&gpu).and(beside)
    };
    let settings = || routed_settings(&["placement.helper_share=0.5", "load.preload=false"]);

    // Slow: opened a while after the step has begun.
    gate.shut(true);
    let mut ready = built!(dir, &gpu, settings(), |experts| experts.provided_by(pool())).unwrap();
    let opens = gate.clone();
    let late = thread::spawn(move || {
        thread::sleep(Duration::from_millis(100));
        opens.shut(false);
    });
    assert_eq!(picks(ready.engine(), &PROMPT, NEW), want);
    late.join().unwrap();
    ready.finish(Ok(())).unwrap();

    // Failing: the read of a prompt fails, saying whose, and the engine ends.
    gate.1.store(true, Ordering::Relaxed);
    let mut ready = built!(dir, &gpu, settings(), |experts| experts.provided_by(pool())).unwrap();
    let begun = Instant::now();
    let failed = ready.engine().read(&PROMPT).map(drop);
    assert!(failed.is_err());
    let ended = ready.finish(failed);
    assert!(ended.is_err());
    assert!(begun.elapsed() < Duration::from_secs(30));
    gate.1.store(false, Ordering::Relaxed);
}

/// A step that fails on one device leaves another's reads under way: the engine's end waits for them.
#[test]
fn an_engine_ends_after_a_device_that_is_still_busy() {
    let made = MadeUpRouted::folder();
    let dir = &made.0;
    let desk = Host::local("desk");
    let [gpu, busy, failing] = of(&desk, ["gpu", "busy", "failing"]);
    let (shut, fails) = (Gate::default(), Gate::default());
    shut.shut(true);
    fails.1.store(true, Ordering::Relaxed);
    let on = |device, gate: &Gate| {
        let store = EqualSlots::default().read_by(Gated(gate.clone()));
        LocalExperts::on(device).cached_in(store).without_guesses()
    };
    let settings = routed_settings(&["placement.helper_share=0.8", "load.preload=false"]);
    let mut ready = built!(dir, &gpu, settings, |experts| {
        let pool = ExpertPool::over(&gpu).and(on(&busy, &shut));
        experts.provided_by(pool.and(on(&failing, &fails)))
    })
    .unwrap();

    let failed = ready.engine().read(&PROMPT).map(drop);
    assert!(failed.is_err());
    let (opens, open) = (shut.clone(), Arc::new(AtomicBool::new(false)));
    let opened = Arc::clone(&open);
    let late = thread::spawn(move || {
        thread::sleep(Duration::from_millis(200));
        opened.store(true, Ordering::Relaxed);
        opens.shut(false);
    });
    assert!(ready.finish(failed).is_err());
    assert!(open.load(Ordering::Relaxed));
    late.join().unwrap();
}

/// The experts of a model on Metal that the CPU runs beside it are the CPU's own, as a rank on the CPU gives them. What Metal alone says
/// may differ: its experts round otherwise.
#[cfg(all(feature = "backend-metal", target_os = "macos"))]
#[test]
fn the_cpu_beside_metal_gives_its_own_bytes() {
    use rheon::metal::Metal;

    let made = MadeUpRouted::folder();
    let dir = &made.0;
    let desk = Host::local("desk");
    let gpu = desk
        .device("gpu")
        .driven_by(Metal::new().with_freed_kept(0))
        .host_memory();
    let [cores, far] = of(&desk, ["cores", "far"]);

    for share in ["placement.helper_share=1.0", "placement.helper_share=0.4"] {
        let settings = || routed_settings(&[share]);
        let (asks, answers) = inproc::link();
        let tensors = Checkpoint::read(dir).unwrap();
        let want = thread::scope(|scope| {
            let serving = scope.spawn(|| {
                worker(
                    &far,
                    ServedExperts::of_model::<MadeUpRouted>(
                        Tensors::new(dir, &tensors).stored_as::<Dense>(),
                    ),
                )
                .with_settings(settings())
                .run_over(answers)
            });
            let linked = LinkedExperts::over(asks);
            let (want, _) = said!(built!(dir, &gpu, settings(), |e| e.provided_by(linked)));
            serving.join().unwrap().unwrap();
            want
        });

        let (got, report) = said!(built!(dir, &gpu, settings(), |experts| {
            experts.provided_by(ExpertPool::over(&gpu).and(&cores))
        }));
        assert_eq!(got, want, "{share}");
        assert!(report["exchanges"]["desk.cores"]["answered"].as_u64() > Some(0));
    }
}
