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
        BuildError, DevicesError, ExpertPool, GpuChoice, GpuInfo, GpuKind, LinkedExperts,
        LocalExperts, Opens, Purpose, Ready, ServedExperts,
        guesser::{Lookahead, NoGuesses},
        placement::{ByUse, CannotRun, HelperShare, PlacementError, Who},
        provider::{OwnDevice, ProviderError},
        store::{
            Arena, Disks, EqualSlots, ExpertFiles, LoadingStrategy, Made, MakeReader, MakeStore,
            OnDemand,
        },
    },
    cluster::{Device, Driver, Host, InMemory, Local, gib},
    cpu::Cpu,
    experts_ssd as ssd,
    experts_store::{self as experts, Keep, Reader, Recent, Room},
    family::Tensors,
    safetensors::Checkpoint,
    testing::{Config, MadeUpRouted, Written, picks, slots, worker},
    transport::inproc,
};
use rheon_testing::{cause, steps::step_passed};
use serde_json::{Value, json};

/// The prompt every run reads.
const PROMPT: [u32; 10] = [1, 70, 33, 202, 8, 104, 6, 1, 33, 250];
/// Tokens decoded after it, at most.
const NEW: usize = 12;

type Cores = Device<Cpu, InMemory>;

/// Devices called `names` of `host`, each its cores.
fn of<const N: usize>(host: &Host<Local>, names: [&str; N]) -> [Cores; N] {
    names.map(|name| host.device(Cpu).named(name).host_memory())
}

/// Slots for every expert.
const EVERY: u32 = 12;

/// The experts that `device` runs beside the model's, with room for every one.
fn beside(device: &Cores) -> LocalExperts<Cpu, EqualSlots> {
    LocalExperts::on(device).cached_in(slots(EVERY))
}

/// A builder of the made-up model of the folder `$dir` on `$device`, its experts in `$store`, and otherwise chosen as `$choose` says.
macro_rules! built {
    ($dir:expr, $device:expr, $store:expr, $choose:expr) => {{
        let dir: &Path = $dir;
        let tensors = Checkpoint::read(dir).unwrap();
        Engine::for_model::<MadeUpRouted>()
            .with_tensors(Tensors::new(dir, tensors).stored_as::<Dense>())
            .on($device)
            .with_experts(|experts| experts.cached_in($store))
            .with_experts($choose)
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
    let (want, _) = said!(built!(dir, &gpu, slots(EVERY), |experts| experts));

    // All on the model's device, some on each, and all on the other; the model's device listed first and last.
    for share in [0.0, 0.5, 1.0] {
        let share = || HelperShare::of(share);
        let (got, _) = said!(built!(dir, &gpu, slots(EVERY), |experts| {
            let pool = ExpertPool::over(OwnDevice).and(beside(&cores));
            experts.provided_by(pool.placed_by(share()))
        }));
        assert_eq!(got, want, "{:?}", share());
        let (got, _) = said!(built!(dir, &gpu, slots(EVERY), |experts| {
            let pool = ExpertPool::over(beside(&cores)).and(OwnDevice);
            experts.provided_by(pool.placed_by(share()))
        }));
        assert_eq!(got, want, "{:?}", share());
    }
    // Beside the model's device without a pool, which runs all that it holds.
    let (got, report) = said!(built!(dir, &gpu, slots(EVERY), |experts| {
        experts.provided_by(beside(&cores))
    }));
    assert_eq!(got, want);
    assert_eq!(report["exchanges"]["desk.cores"]["answered"], 0);

    // Three devices, and the model's own not among them.
    let [arc] = of(&desk, ["arc"]);
    let weighted = || {
        HelperShare::of(0.6)
            .with_weight(&cores, 1.0)
            .with_weight(&arc, 2.0)
    };
    let (got, _) = said!(built!(dir, &gpu, slots(EVERY), |experts| {
        let pool = ExpertPool::over(beside(&cores)).and(OwnDevice);
        experts.provided_by(pool.and(beside(&arc)).placed_by(weighted()))
    }));
    assert_eq!(got, want);
    let (got, report) = said!(built!(dir, &gpu, slots(EVERY), |experts| {
        let pool = ExpertPool::over(beside(&cores)).and(beside(&arc));
        experts.provided_by(pool.placed_by(weighted()))
    }));
    assert_eq!(got, want);

    // One with a weight, of which the other then has none: it runs what both hold.
    assert!(report["exchanges"]["desk.arc"]["answered"].as_u64() > Some(0));
    let (got, report) = said!(built!(dir, &gpu, slots(EVERY), |experts| {
        let pool = ExpertPool::over(OwnDevice).and(beside(&cores));
        let share = HelperShare::of(0.6).with_weight(&cores, 1.0);
        experts.provided_by(pool.and(beside(&arc)).placed_by(share))
    }));
    assert_eq!(got, want);
    assert_eq!(report["exchanges"]["desk.arc"]["answered"], 0);
    assert!(report["exchanges"]["desk.cores"]["answered"].as_u64() > Some(0));
}

/// A list of providers of one type is one, whatever its length: each has the targets, the store and the report that it has when it is named.
#[test]
fn a_list_of_devices_is_as_each_of_them_named() {
    let made = MadeUpRouted::folder();
    let dir = &made.0;
    let desk = Host::local("desk");
    let [gpu, cores, arc, far] = of(&desk, ["gpu", "cores", "arc", "far"]);
    let weighted = || {
        HelperShare::of(0.7)
            .with_weight(&cores, 1.0)
            .with_weight(&arc, 2.0)
            .with_weight(&far, 1.0)
    };
    let answered = |report: &Value| {
        ["desk.cores", "desk.arc", "desk.far"]
            .map(|name| report["exchanges"][name]["answered"].as_u64())
    };
    let (want, report) = said!(built!(dir, &gpu, slots(EVERY), |experts| {
        let pool = ExpertPool::over(OwnDevice)
            .and(beside(&cores))
            .and(beside(&arc));
        experts.provided_by(pool.and(beside(&far)).placed_by(weighted()))
    }));
    let want_answered = answered(&report);
    assert!(want_answered.iter().all(|answered| *answered > Some(0)));

    // Whatever comes before a list or after it.
    let (got, report) = said!(built!(dir, &gpu, slots(EVERY), |experts| {
        let pool = ExpertPool::over(vec![OwnDevice]).and(vec![beside(&cores), beside(&arc)]);
        experts.provided_by(pool.and(vec![beside(&far)]).placed_by(weighted()))
    }));
    assert_eq!((got, answered(&report)), (want.clone(), want_answered));
    let (got, report) = said!(built!(dir, &gpu, slots(EVERY), |experts| {
        let pool = ExpertPool::over(beside(&cores)).and(vec![beside(&arc), beside(&far)]);
        experts.provided_by(pool.and(vec![OwnDevice]).placed_by(weighted()))
    }));
    assert_eq!((got, answered(&report)), (want.clone(), want_answered));

    // Empty lists have no target, in a pool or alone.
    let nobody = Vec::<LocalExperts<Cpu, EqualSlots>>::new;
    let (got, _) = said!(built!(dir, &gpu, slots(EVERY), |experts| {
        experts.provided_by(ExpertPool::over(OwnDevice).and(nobody()))
    }));
    assert_eq!(got, want);
    let (got, _) = said!(built!(dir, &gpu, slots(EVERY), |experts| {
        experts.provided_by(nobody())
    }));
    assert_eq!(got, want);

    // Without a pool each runs what those before it lack: the model's device nothing, nor the first.
    let made_one = Arc::new(AtomicBool::new(false));
    let store = |holds| Sized {
        holds,
        ..Sized::of(&made_one)
    };
    let (got, report) = said!(built!(dir, &gpu, store(false), |experts| {
        let on = |device, holds| LocalExperts::on(device).cached_in(store(holds));
        experts.provided_by(vec![on(&cores, false), on(&arc, true)])
    }));
    assert_eq!(got, want);
    assert_eq!(report["exchanges"]["desk.cores"]["answered"], 0);
    assert!(report["exchanges"]["desk.arc"]["answered"].as_u64() > Some(0));

    let (got, _) = said!(built!(dir, &gpu, slots(0), |experts| {
        let pool = ExpertPool::over(Vec::<OwnDevice>::new()).and(vec![beside(&cores)]);
        experts.provided_by(pool.placed_by(HelperShare::of(1.0)))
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

    let mut plain = built!(dir, &gpu, slots(EVERY), |experts| experts).unwrap();
    let want = (
        plain.landings().unwrap(),
        plain.room(),
        picks(plain.engine(), &PROMPT, NEW),
    );
    plain.finish(Ok(())).unwrap();

    let mut alone = built!(dir, &gpu, slots(EVERY), |experts| {
        experts.provided_by(ExpertPool::over(OwnDevice))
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

    // One with nothing to run takes no room, though it is told that there is some.
    let mut idle = built!(dir, &gpu, slots(EVERY), |experts| {
        experts.provided_by(ExpertPool::over(OwnDevice).and(beside(&cores)))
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

/// What each device is told is its own, and what it did is reported by its name.
#[test]
fn a_device_has_a_store_and_a_guesser_of_its_own() {
    let made = MadeUpRouted::folder();
    let dir = &made.0;
    let desk = Host::local("desk");
    let [gpu, cores] = of(&desk, ["gpu", "cores"]);
    let (want, _) = said!(built!(dir, &gpu, slots(EVERY), |experts| experts));

    let copied = MadeUpRouted::folder();
    let sources = || slots(9).read_by(Disks::of([dir, &copied.0]));
    let mut ready = built!(dir, &gpu, slots(7), |experts| {
        let beside = LocalExperts::on(&cores)
            .cached_in(sources())
            .guessed_by(Lookahead::ahead([2]));
        let pool = ExpertPool::over(OwnDevice).and(beside);
        (experts.guessed_by(Lookahead::ahead([2])))
            .provided_by(pool.placed_by(HelperShare::of(0.5)))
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
    assert_eq!(cores_did["stays"], false);
    assert_eq!(cores_did["read_bytes"].as_array().unwrap().len(), 2);
    assert!(cores_did["guessed_new"].is_array() && cores_did["answered"].as_u64() > Some(0));

    let (got, report) = said!(built!(dir, &gpu, slots(7), |experts| {
        let store = sources().evicted_by(Recent::default());
        let pool = ExpertPool::over(OwnDevice).and(LocalExperts::on(&cores).cached_in(store));
        (experts.guessed_by(Lookahead::ahead([2])))
            .provided_by(pool.placed_by(HelperShare::of(0.5)))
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
    let (want, _) = said!(built!(dir, &gpu, slots(EVERY), |experts| experts));

    for first in [true, false] {
        let (asks, answers) = inproc::link();
        let tensors = Checkpoint::read(dir).unwrap();
        let (got, report, answered) = thread::scope(|scope| {
            let serving = scope.spawn(|| {
                worker(
                    &far,
                    ServedExperts::of_model::<MadeUpRouted>(
                        Tensors::new(dir, &tensors).stored_as::<Dense>(),
                    )
                    .cached_in(slots(EVERY)),
                )
                .run_over(answers)
            });
            // A rank is known by its target's number.
            let rank = Who::Rank(if first { 1 } else { 2 });
            let share = HelperShare::of(0.7)
                .with_weight(&cores, 1.0)
                .with_weight(rank, 1.0);
            let linked = LinkedExperts::over(asks);
            let (got, report) = if first {
                let pool = ExpertPool::over(linked).and(beside(&cores)).and(OwnDevice);
                let pool = pool.placed_by(share);
                said!(built!(dir, &gpu, slots(EVERY), |e| e.provided_by(pool)))
            } else {
                let pool = ExpertPool::over(OwnDevice).and(beside(&cores)).and(linked);
                let pool = pool.placed_by(share);
                said!(built!(dir, &gpu, slots(EVERY), |e| e.provided_by(pool)))
            };
            (got, report, serving.join().unwrap().unwrap().answered)
        });
        assert_eq!(got, want);
        assert!(answered > 0);

        // The links' count goes by its own name wherever they are listed: the model's device has none.
        let did = report["exchanges"].as_object().unwrap();
        let counts = did
            .keys()
            .filter(|name| name.starts_with("copied_by_policy"));
        assert_eq!(counts.collect::<Vec<_>>(), ["copied_by_policy"]);
    }
}

/// What can't work is refused by name, before anything is loaded.
#[test]
fn pools_that_cannot_work_are_refused() {
    let made = MadeUpRouted::folder();
    let dir = &made.0;
    let desk = Host::local("desk");
    let [gpu, cores] = of(&desk, ["gpu", "cores"]);

    macro_rules! refused {
        ($pool:expr) => {
            built!(dir, &gpu, slots(EVERY), |experts| experts
                .provided_by($pool))
            .map(drop)
            .unwrap_err()
        };
    }

    let own = || ExpertPool::over(OwnDevice);
    let twice = refused!(own().and(beside(&cores)).and(beside(&cores)));
    assert_eq!(
        cause::<ProviderError>(&twice),
        &ProviderError::Twice("desk.cores".into())
    );
    let twice = refused!(own().and(OwnDevice));
    assert_eq!(
        cause::<ProviderError>(&twice),
        &ProviderError::Twice("desk.gpu".into())
    );
    // The model's device has the engine's store: a second one on it is refused, in a pool or not.
    for chosen in [
        refused!(ExpertPool::over(beside(&gpu))),
        refused!(beside(&gpu)),
    ] {
        assert_eq!(
            cause::<ProviderError>(&chosen),
            &ProviderError::Own("desk.gpu".into())
        );
    }
    let nested = refused!(own().and(ExpertPool::over(beside(&cores))));
    assert_eq!(cause::<ProviderError>(&nested), &ProviderError::Pooled);

    // A device of another host, though its name is the same.
    let [far] = of(&Host::local("desk"), ["far"]);
    let other = refused!(own().and(beside(&far)));
    assert_matches!(cause(&other), DevicesError::Host { device, .. } if device == "far");

    // A weight for a device that isn't there, whatever it is called; nor is the model's device there in a pool without it.
    let [another] = of(&Host::local("desk"), ["cores"]);
    let no_target = |refused: BuildError, name: &str| {
        assert_matches!(cause(&refused), PlacementError::NoTarget(who) if who == name);
    };
    let weighted = HelperShare::default().with_weight(&another, 1.0);
    let named = refused!(own().and(beside(&cores)).placed_by(weighted));
    no_target(named, "desk.cores");
    let roomy = || ByUse::read_from("nowhere").with_room_on(&gpu, 1);
    let named = refused!(ExpertPool::over(beside(&cores)).placed_by(roomy()));
    no_target(named, "desk.gpu");

    // Two stores that would record in one file.
    let recording = || slots(EVERY).with_recording(made.0.join("record"));
    let recorded = built!(dir, &gpu, recording(), |experts| {
        let beside = LocalExperts::on(&cores).cached_in(recording());
        experts.provided_by(own().and(beside).placed_by(HelperShare::of(0.5)))
    });
    let recorded = recorded.map(drop).unwrap_err();
    assert_matches!(cause(&recorded), ProviderError::Recorded { other, .. } if other == "desk.cores");

    // Without the model's device, somebody else has to run every expert.
    let left = Written(vec![vec![0; 4]; 8]);
    let left = built!(dir, &gpu, slots(EVERY), |experts| {
        experts.provided_by(ExpertPool::over(beside(&cores)).placed_by(left))
    });
    let left = left.map(drop).unwrap_err();
    assert_matches!(cause(&left), PlacementError::Unassigned { .. });
}

/// Runs on the cores, once its choice is one of the GPUs that it lists.
#[derive(Clone)]
struct Lists(GpuChoice, Vec<GpuInfo>);

impl Driver for Lists {
    const NAME: &'static str = "lists";
}

impl Opens for Lists {
    type Backend = <Cpu as Opens>::Backend;
    type Hold = <Cpu as Opens>::Hold;

    fn open(&self, purpose: Purpose) -> Result<(Arc<Self::Backend>, Self::Hold)> {
        let chosen = self.0.among(self.1.clone());
        chosen.map_err(Error::request)?;
        Cpu.open(purpose)
    }
}

/// A caller matches the error, and has the GPUs that are there, whatever the device was to run.
#[test]
fn a_gpu_that_isnt_the_only_match_is_told_with_those_that_are_there() {
    let made = MadeUpRouted::folder();
    let dir = &made.0;
    let desk = Host::local("desk");
    let [cores] = of(&desk, ["cores"]);
    let found = [GpuKind::Integrated, GpuKind::Discrete, GpuKind::Discrete];
    let found: Vec<_> = (found.into_iter().enumerate())
        .map(|(ordinal, kind)| GpuInfo {
            ordinal,
            name: format!("GPU {ordinal}"),
            kind: Some(kind),
            uuid: None,
            driver: "made up".to_owned(),
        })
        .collect();
    let lists = |name: &str, choice| {
        let driver = Lists(choice, found.clone());
        desk.device(driver).named(name).host_memory()
    };

    // The model's device.
    let gone = lists("gone", 3.into());
    let refused = built!(dir, &gone, slots(EVERY), |experts| experts).map(drop);
    assert_matches!(refused, Err(BuildError::Device(DevicesError::NotFound {
        device, choice: GpuChoice::Ordinal(3), found: listed,
    })) if device == "gone" && listed == found);

    // One beside it, which runs experts.
    let either = lists("either", GpuChoice::Kind(GpuKind::Discrete));
    let refused = built!(dir, &cores, slots(EVERY), |experts| {
        let beside = LocalExperts::on(&either).cached_in(slots(EVERY));
        experts.provided_by(ExpertPool::over(OwnDevice).and(beside))
    });
    assert_matches!(refused.map(drop), Err(BuildError::Device(DevicesError::Ambiguous {
        device, matching, ..
    })) if device == "either" && matching == found[1..]);

    // A worker's.
    let tensors = Checkpoint::read(dir).unwrap();
    let tensors = Tensors::new(dir, tensors).stored_as::<Dense>();
    let experts = ServedExperts::of_model::<MadeUpRouted>(tensors).cached_in(slots(EVERY));
    let (_, answers) = inproc::link();
    let served = worker(&gone, experts).run_over(answers).map(drop);
    assert_matches!(served, Err(BuildError::Device(DevicesError::NotFound { device, .. })) if device == "gone");

    // The only one of its kind is opened.
    let arc = lists("arc", GpuChoice::Kind(GpuKind::Integrated));
    built!(dir, &arc, slots(EVERY), |experts| experts).unwrap();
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
    let refused = |[own, other]: [u32; 2]| {
        let built = built!(dir, &gpu, slots(own), |experts| {
            let beside = LocalExperts::on(&cores).cached_in(slots(other));
            experts.provided_by(ExpertPool::over(OwnDevice).and(beside).placed_by(placed()))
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
    let mut alone = built!(dir, &gpu, slots(1), |experts| experts).unwrap();
    let failed = alone.engine().read(&PROMPT).map(drop);
    let error = failed.as_ref().unwrap_err();
    assert_matches!(error.primary(), Error::Pinned(Resource::ExpertStore));
    assert!(alone.finish(failed).is_err());
}

/// What a device that is given nothing is told of its store is asked of nobody.
#[test]
fn a_store_that_nobody_needs_may_be_told_anything() {
    let made = MadeUpRouted::folder();
    let dir = &made.0;
    let desk = Host::local("desk");
    let [gpu, cores] = of(&desk, ["gpu", "cores"]);
    let pooled = built!(dir, &gpu, EqualSlots::with_room(gib(u32::MAX)), |experts| {
        experts.provided_by(ExpertPool::over(beside(&cores)))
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
    let (want, _) = said!(built!(dir, &gpu, slots(EVERY), |experts| experts));

    let (whole, split) = (vec![0; 6], vec![0, 1, 0, 1, 0, 1]);
    let (most, others) = (vec![0, 0, 0, 0, 1, 1], vec![1, 1, 1, 1, 0, 0]);
    let mut guessed = [0_u64, 0];
    for (layers, room) in [
        ([split.clone(), whole.clone()], [6, 3]),
        ([whole.clone(), split.clone()], [6, 3]),
        ([split.clone(), split], [3, 3]),
        ([most, others], [4, 4]),
        ([whole.clone(), vec![1; 6]], [6, 6]),
        ([whole.clone(), whole], [6, 0]),
    ] {
        for ahead in [&[][..], &[1]] {
            let [own, other] = room;
            let lookahead = || Lookahead::ahead(ahead.iter().copied());
            let pool = || {
                let beside = LocalExperts::on(&cores).cached_in(slots(other));
                (ExpertPool::over(OwnDevice).and(beside.guessed_by(lookahead())))
                    .placed_by(Written(layers.to_vec()))
            };
            let ready = built!(dir, &gpu, slots(own), |experts| {
                experts.guessed_by(lookahead()).provided_by(pool())
            });
            let mut ready = ready.unwrap();
            let got = picks(ready.engine(), &PROMPT, NEW);
            assert_eq!(got, want.1, "{layers:?} {ahead:?}");
            let here = ready.guessed().map_or(0, |[guessed, _]| guessed);
            let ((), report) = Ready::finish(ready, Ok(())).unwrap();
            let beside = &report["exchanges"]["desk.cores"]["guessed_new"][0];
            guessed[0] += here;
            guessed[1] += beside.as_u64().unwrap_or(0);

            // The model's device guessing nothing, a layer that is whole there isn't split for the guesser.
            let (got, _) = said!(built!(dir, &gpu, slots(own), |experts| {
                experts.guessed_by(NoGuesses).provided_by(pool())
            }));
            assert_eq!(
                got, want,
                "{layers:?} {ahead:?}, the model's device without"
            );
        }
    }
    assert!(guessed.iter().all(|&count| count > 0), "{guessed:?}");
}

/// Without rooms, each device of a pool is given as many of the most used experts as it has slots.
#[test]
fn a_pool_gives_each_device_as_many_of_the_most_used_as_it_has_slots() {
    let made = MadeUpRouted::folder();
    let dir = &made.0;
    let desk = Host::local("desk");
    let [gpu, cores] = of(&desk, ["gpu", "cores"]);
    let (want, _) = said!(built!(dir, &gpu, slots(EVERY), |experts| experts));

    // The second layer's are used the most: the model's device has slots for them alone, though its share is none.
    let path = made.0.join("uses.json");
    let uses = (0..2).flat_map(|layer| (0..6).map(move |expert| [layer, expert, 1 + layer]));
    fs::write(&path, json!(uses.collect::<Vec<_>>()).to_string()).unwrap();
    let by_use = || ByUse::read_from(&path).otherwise(HelperShare::of(1.0));
    let asked = |by_use: ByUse| {
        let said = format!("{by_use:?}");
        let (got, report) = said!(built!(dir, &gpu, slots(6), |experts| {
            let pool = ExpertPool::over(OwnDevice).and(beside(&cores));
            experts.provided_by(pool.placed_by(by_use))
        }));
        assert_eq!(got, want, "{said}");
        let layers = &report["exchanges"]["desk.cores"]["layers_asked_ready_late"];
        let layers = layers.as_array().unwrap().iter();
        layers.map(|of| of[0].clone()).collect::<Vec<_>>()
    };
    assert_eq!(asked(by_use()), [json!(0)]);
    // As many as it is told, where one is: the other then has room for none.
    for roomy in [
        by_use().with_room_on(&cores, 12),
        by_use().with_room_on(&gpu, 0),
    ] {
        assert_eq!(asked(roomy), [json!(0), json!(1)]);
    }
    assert_eq!(asked(by_use().with_room_on(&gpu, 6)), [json!(0)]);
}

/// Loads as the cache does by itself, and says that one of its slots is its own.
#[derive(Default)]
struct KeepsOne;

impl<B: Backend> LoadingStrategy<B> for KeepsOne {
    type Store<R: Reader + 'static, K: Keep + 'static, L: Room<B> + 'static> =
        experts::OnDemand<B, R, K, L>;

    fn slots(&self, slots: usize) -> Option<usize> {
        slots.checked_sub(1)
    }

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

/// A pool counts on the slots that a device's cache leaves for any expert. One with others says of none, so that it is refused nothing for
/// them, and is given the most used only as it is told.
#[test]
fn a_pool_counts_on_what_a_cache_offers() {
    let made = MadeUpRouted::folder();
    let dir = &made.0;
    let desk = Host::local("desk");
    let [gpu, cores] = of(&desk, ["gpu", "cores"]);

    // Four experts of a layer on the cores, whose four slots are enough unless one is its loading's own.
    let placed = || Written(vec![vec![0, 1, 0, 1, 0, 1], vec![1, 1, 0, 1, 0, 1]]);
    let refused = built!(dir, &gpu, slots(6), |experts| {
        let keeps = EqualSlots::with_slots(4).loaded_using::<KeepsOne>();
        let beside = LocalExperts::on(&cores).cached_in(keeps);
        experts.provided_by(ExpertPool::over(OwnDevice).and(beside).placed_by(placed()))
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
    let arena = built!(dir, &gpu, slots(6), |experts| {
        let beside = LocalExperts::on(&cores).cached_in(Arena::with_slots(3));
        experts.provided_by(ExpertPool::over(OwnDevice).and(beside).placed_by(placed()))
    });
    arena.unwrap().finish(Ok(())).unwrap();

    // The model's device offers no slots of its arena, so the cores run all, unless it is told what room it has.
    let (want, _) = said!(built!(dir, &gpu, slots(EVERY), |experts| experts));
    let path = made.0.join("uses.json");
    let uses = (0..2).flat_map(|layer| (0..6).map(move |expert| [layer, expert, 1 + layer]));
    fs::write(&path, json!(uses.collect::<Vec<_>>()).to_string()).unwrap();
    let by_use = || ByUse::read_from(&path).otherwise(HelperShare::of(1.0));
    for (by_use, layers) in [(by_use(), 2), (by_use().with_room_on(&gpu, 6), 1)] {
        let rooms = format!("{by_use:?}");
        let (got, report) = said!(built!(dir, &gpu, Arena::with_slots(6), |experts| {
            let pool = ExpertPool::over(OwnDevice).and(beside(&cores));
            experts.provided_by(pool.placed_by(by_use))
        }));
        assert_eq!(got, want, "{rooms}");
        let asked = &report["exchanges"]["desk.cores"]["layers_asked_ready_late"];
        assert_eq!(asked.as_array().unwrap().len(), layers, "{rooms}");
    }
}

/// Makes a store with room for every expert, and says that it will take so many bytes.
#[derive(Clone)]
struct Sized {
    bytes: usize,
    /// Whether it says that it has the experts.
    holds: bool,
    /// Whether it was made.
    made: Arc<AtomicBool>,
}

impl Sized {
    /// Of no bytes, which tells `made` once it is.
    fn of(made: &Arc<AtomicBool>) -> Self {
        Self {
            bytes: 0,
            holds: true,
            made: Arc::clone(made),
        }
    }
}

/// What it opened, with what it is made of.
struct SizedOpened<O> {
    opened: O,
    of: Sized,
}

impl<B: Backend, X: Experts, T> MakeStore<B, X, T> for Sized {
    type Opened = SizedOpened<<EqualSlots as MakeStore<B, X, T>>::Opened>;
    type Store = <EqualSlots as MakeStore<B, X, T>>::Store;

    fn open(self, files: ExpertFiles<'_, X, T>) -> Result<Self::Opened> {
        let opened = MakeStore::<B, X, T>::open(slots(EVERY), files)?;
        Ok(SizedOpened { opened, of: self })
    }

    fn has(opened: &Self::Opened, key: ExpertKey) -> bool {
        opened.of.holds && <EqualSlots as MakeStore<B, X, T>>::has(&opened.opened, key)
    }

    fn size(opened: &Self::Opened, _: &[ExpertKey]) -> Result<[usize; 2]> {
        Ok([1, opened.of.bytes])
    }

    fn make(
        opened: Self::Opened,
        backend: &Arc<B>,
        owned: &[ExpertKey],
    ) -> Result<Made<Self::Store>> {
        opened.of.made.store(true, Ordering::Relaxed);
        <EqualSlots as MakeStore<B, X, T>>::make(opened.opened, backend, owned)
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
        let sized = |bytes| Sized {
            bytes,
            ..Sized::of(&made)
        };
        let built = built!(dir, &gpu, sized(own), |experts| {
            let local = LocalExperts::on(&cores).cached_in(sized(beside));
            let pool = ExpertPool::over(OwnDevice).and(local);
            experts.provided_by(pool.placed_by(HelperShare::of(0.5)))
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
    let card = desk.device(Cpu).named("card").own_memory_gib(1);
    let run = |pooled, bytes| {
        let made = Arc::new(AtomicBool::new(false));
        let sized = |bytes| Sized {
            bytes,
            ..Sized::of(&made)
        };
        let beside = LocalExperts::on(&card).cached_in(sized(bytes));
        let ran = if pooled {
            let pool = ExpertPool::over(OwnDevice).and(beside);
            let built = built!(dir, &gpu, sized(1), |experts| {
                experts.provided_by(pool.placed_by(HelperShare::of(0.5)))
            });
            built.map(|ready| ready.finish(Ok(())).unwrap())
        } else {
            // It runs what the model's device lacks: here all.
            let lacking = Sized {
                holds: false,
                ..sized(1)
            };
            let built = built!(dir, &gpu, lacking, |experts| experts.provided_by(beside));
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
        let card = far.device(Cpu).named(name).own_memory_gib(1);
        let (asks, answers) = inproc::link();
        let tensors = Checkpoint::read(dir).unwrap();
        thread::scope(|scope| {
            let serving = scope.spawn(|| {
                worker(
                    &card,
                    ServedExperts::of_model::<MadeUpRouted>(
                        Tensors::new(dir, &tensors).stored_as::<Dense>(),
                    )
                    .cached_in(Sized {
                        bytes,
                        ..Sized::of(&Arc::default())
                    }),
                )
                .run_over(answers)
            });
            let linked = LinkedExperts::over(asks).placed_by(HelperShare::of(0.5));
            let routing = built!(dir, &gpu, slots(EVERY), |e| e.provided_by(linked));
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
    let card = desk.device(Cpu).named("own").own_memory_gib(1);
    let run = |bytes: usize| {
        let sized = Sized {
            bytes,
            ..Sized::of(&Arc::default())
        };
        let built = built!(dir, &card, sized, |experts| experts);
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
    type Reader = GatedReader<ssd::Disks<X>>;

    fn open(self, files: ExpertFiles<'_, X, T>) -> Result<Self::Reader> {
        Ok(GatedReader(Disks::default().open(files)?, self.0))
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
    let mut plain = built!(dir, &gpu, slots(EVERY), |experts| experts).unwrap();
    let want = picks(plain.engine(), &PROMPT, NEW);
    plain.finish(Ok(())).unwrap();

    let gate = Gate::default();
    let pool = || {
        let store = slots(EVERY).read_by(Gated(gate.clone()));
        let pool = ExpertPool::over(OwnDevice).and(LocalExperts::on(&cores).cached_in(store));
        pool.placed_by(HelperShare::of(0.5))
    };

    // Slow: opened a while after the step has begun.
    gate.shut(true);
    let mut ready = built!(dir, &gpu, slots(EVERY), |experts| experts
        .provided_by(pool()))
    .unwrap();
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
    let mut ready = built!(dir, &gpu, slots(EVERY), |experts| experts
        .provided_by(pool()))
    .unwrap();
    let begun = Instant::now();
    let failed = ready.engine().read(&PROMPT).map(drop);
    assert!(failed.is_err());
    let ended = ready.finish(failed);
    assert!(ended.is_err());
    assert!(begun.elapsed() < Duration::from_secs(30));
    gate.1.store(false, Ordering::Relaxed);
}

/// One of a list that fails, as it starts, as it makes its store or in a step, lets the others go.
#[test]
fn a_device_of_a_list_may_fail() {
    let made = MadeUpRouted::folder();
    let dir = &made.0;
    let desk = Host::local("desk");
    let [gpu, first, last] = of(&desk, ["gpu", "first", "last"]);
    let (sound, fails) = (Gate::default(), Gate::default());
    fails.1.store(true, Ordering::Relaxed);
    let on = |device, gate: &Gate| {
        LocalExperts::on(device).cached_in(slots(EVERY).read_by(Gated(gate.clone())))
    };
    let begun = Instant::now();

    // The last is the model's own device, which has a store.
    let chosen = vec![on(&first, &sound), on(&gpu, &sound)];
    let built = built!(dir, &gpu, slots(EVERY), |experts| {
        experts.provided_by(ExpertPool::over(chosen).placed_by(HelperShare::of(0.5)))
    });
    assert_eq!(
        cause::<ProviderError>(&built.map(drop).unwrap_err()),
        &ProviderError::Own("desk.gpu".into())
    );

    for gates in [[&fails, &sound], [&sound, &fails]] {
        let chosen = vec![on(&first, gates[0]), on(&last, gates[1])];
        let mut ready = built!(dir, &gpu, slots(EVERY), |experts| {
            let pool = ExpertPool::over(OwnDevice).and(chosen);
            experts.provided_by(pool.placed_by(HelperShare::of(0.8)))
        })
        .unwrap();
        let failed = ready.engine().read(&PROMPT).map(drop);
        assert!(failed.is_err());
        assert!(ready.finish(failed).is_err());
    }

    // While they load what they run, one can't.
    let preloads = |device, gate: &Gate| {
        let store = slots(EVERY).read_by(Gated(gate.clone()));
        LocalExperts::on(device).cached_in(store.loaded_by(OnDemand::new().with_preload()))
    };
    let chosen = vec![preloads(&first, &sound), preloads(&last, &fails)];
    let built = built!(dir, &gpu, slots(EVERY), |experts| {
        let pool = ExpertPool::over(OwnDevice).and(chosen);
        experts.provided_by(pool.placed_by(HelperShare::of(0.8)))
    });
    assert!(built.is_err());
    assert!(begun.elapsed() < Duration::from_secs(30));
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
        LocalExperts::on(device).cached_in(slots(EVERY).read_by(Gated(gate.clone())))
    };
    let mut ready = built!(dir, &gpu, slots(EVERY), |experts| {
        let pool = ExpertPool::over(OwnDevice).and(on(&busy, &shut));
        let pool = pool.and(on(&failing, &fails));
        experts.provided_by(pool.placed_by(HelperShare::of(0.8)))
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
        .device(Metal::new().with_freed_kept(0))
        .named("gpu")
        .host_memory();
    let [cores, far] = of(&desk, ["cores", "far"]);

    for share in [1.0, 0.4] {
        let (asks, answers) = inproc::link();
        let tensors = Checkpoint::read(dir).unwrap();
        let want = thread::scope(|scope| {
            let serving = scope.spawn(|| {
                worker(
                    &far,
                    ServedExperts::of_model::<MadeUpRouted>(
                        Tensors::new(dir, &tensors).stored_as::<Dense>(),
                    )
                    .cached_in(slots(EVERY)),
                )
                .run_over(answers)
            });
            let linked = LinkedExperts::over(asks).placed_by(HelperShare::of(share));
            let (want, _) = said!(built!(dir, &gpu, slots(EVERY), |e| e.provided_by(linked)));
            serving.join().unwrap().unwrap();
            want
        });

        let (got, report) = said!(built!(dir, &gpu, slots(EVERY), |experts| {
            let pool = ExpertPool::over(OwnDevice).and(beside(&cores));
            experts.provided_by(pool.placed_by(HelperShare::of(share)))
        }));
        assert_eq!(got, want, "{share}");
        assert!(report["exchanges"]["desk.cores"]["answered"].as_u64() > Some(0));
    }
}
