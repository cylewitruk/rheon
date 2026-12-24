//! Experts shared by the devices of one host: wherever each runs, a model says what it says on one device, and what goes wrong on a
//! device beside the model's fails the step, or the build, and ends.

#![cfg(unix)]

use std::{
    assert_matches,
    borrow::Cow,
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
    Backend, Dense, Engine, Error, ExpertKey, Experts, Result, Sequence,
    builder::{
        BuildError, ExpertPool, LinkedExperts, LocalExperts, Ready,
        placement::{HelperShare, PlacementError},
        provider::ProviderError,
        sections::SourceSettings,
        store::{Disks, ExpertFiles, Faded, Made, MakeReader, MakeStore, OnDemand},
    },
    cluster::{Cpu, Device, Host, InMemory, Local},
    experts_ssd as ssd,
    experts_store::{Reader, Recent},
    family::Tensors,
    safetensors::Checkpoint,
    settings::{Error as SettingsError, Section},
    testing::{Config, MadeUpRouted, Written, picks, routed_settings},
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
            .with_tensors(Tensors::new(dir, &tensors).stored_as::<Dense>())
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

    let local = || LocalExperts::on(&cores).cached_in(OnDemand::keeping(Recent::default()));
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
                Engine::for_model::<MadeUpRouted>()
                    .with_tensors(Tensors::new(dir, &tensors).stored_as::<Dense>())
                    .on(&far)
                    .serving_over(answers)
                    .with_settings(routed_settings(&[]))
                    .serve_experts()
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

/// Makes the store that a builder makes unless told otherwise, and says that it will take what `sized.bytes` says.
struct Sized(Arc<AtomicBool>);

#[derive(Debug, Deserialize, Serialize)]
struct SizedSettings {
    bytes: usize,
}

impl Section for SizedSettings {
    const NAME: &'static str = "sized";
}

type Plain<B, X, T> = <OnDemand as MakeStore<B, X, T>>::Settings;

impl<B: Backend, X: Experts, T> MakeStore<B, X, T> for Sized {
    type Settings = (Plain<B, X, T>, SizedSettings);
    type Opened = (<OnDemand as MakeStore<B, X, T>>::Opened, Arc<AtomicBool>);
    type Store = <OnDemand as MakeStore<B, X, T>>::Store;

    fn open(self, files: ExpertFiles<'_, X, T>, settings: &Self::Settings) -> Result<Self::Opened> {
        let opened = MakeStore::<B, X, T>::open(OnDemand::default(), files, &settings.0)?;
        Ok((opened, self.0))
    }

    fn has((opened, _): &Self::Opened, key: ExpertKey) -> bool {
        <OnDemand as MakeStore<B, X, T>>::has(opened, key)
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
        <OnDemand as MakeStore<B, X, T>>::make(opened, backend, owned, &settings.0)
    }

    fn room(store: &Self::Store) -> [usize; 2] {
        <OnDemand as MakeStore<B, X, T>>::room(store)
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
        let beside = beside.cached_in(OnDemand::keeping(Faded).reading(Gated(gate.clone())));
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
        let store = OnDemand::keeping(Faded).reading(Gated(gate.clone()));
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
    use rheon::cluster::Metal;

    let made = MadeUpRouted::folder();
    let dir = &made.0;
    let desk = Host::local("desk");
    let gpu = desk.device("gpu").driven_by(Metal).host_memory();
    let [cores, far] = of(&desk, ["cores", "far"]);

    for share in ["placement.helper_share=1.0", "placement.helper_share=0.4"] {
        let settings = || routed_settings(&[share]);
        let (asks, answers) = inproc::link();
        let tensors = Checkpoint::read(dir).unwrap();
        let want = thread::scope(|scope| {
            let serving = scope.spawn(|| {
                Engine::for_model::<MadeUpRouted>()
                    .with_tensors(Tensors::new(dir, &tensors).stored_as::<Dense>())
                    .on(&far)
                    .serving_over(answers)
                    .with_settings(settings())
                    .serve_experts()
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
