//! Parts that run on another device of the host, their states there: whichever layers they are of, a model says what it says on one
//! device, also after going back and after checks that keep a part; the devices are opened once, for what is done there first, whoever else
//! uses them; and what can't be is refused by name.

use std::{
    assert_matches, fmt,
    panic::{self, AssertUnwindSafe},
    sync::Mutex,
    thread,
    time::{Duration, Instant},
};

use rheon::{
    Architecture, Batch as _, DeviceBuffer as _, Error, Profile, Result, Signal as _, Step,
    WeightArithmetic,
    builder::{
        ExpertPool, LocalExperts, Purpose, Ready, placement::HelperShare, provider::OwnDevice,
        store::OnDemand,
    },
    cluster::{self, Device, Host, Local},
    cpu::{Batch, Buffer, Cpu},
    decoder::Work,
    decoder::spec::{
        ComparedChoices as _, GatedDeltaNames, GatedDeltaSpec, LayerLoadError, LoadCx, LoadOn,
        LoadTokenMixer, Named,
    },
    elsewhere::{Beside as _, Elsewhere, Sent},
    ir::{Bindings, Bound, Passing, PlanCtx, StateUse, StepPlan, StepShape},
    layers::{
        base::{
            Binary, CopyRows as _, Elementwise as _, NoTerm, Term,
            load::{Loader, u32s},
        },
        ssm::{GatedDeltaArithmetic, OutputGate},
    },
    lower::Arch,
    mixers::{self, AttentionTerms, TokenMixer, TokenMixerLayer, UsedStates},
    sched_single::Held,
    states::State,
    testing::Telling,
};
use rheon_devices::{Devices, DevicesError};
use rheon_testing::{cause, steps};

#[cfg(all(feature = "backend-metal", target_os = "macos"))]
use rheon::{
    Completion as _, Queue as _, ReadBack,
    builder::Hold as _,
    states::{self, Access, Place},
};
#[cfg(all(feature = "backend-metal", target_os = "macos"))]
use rheon_testing::device;

use super::*;

type Cores = Device<Cpu, cluster::InMemory>;

/// Two devices of one host, each its cores.
fn desk() -> [Cores; 2] {
    of(&Host::local("desk"), ["gpu", "cores"])
}

fn of<const N: usize>(host: &Host<Local>, names: [&str; N]) -> [Cores; N] {
    names.map(|name| host.device(name).driven_by(Cpu).host_memory())
}

/// The model of `$spec` through the builder over `$file` on `$device`, of `$settings`.
macro_rules! on {
    ($device:expr, $spec:expr, $file:expr, $settings:expr) => {
        Engine::composed($spec)
            .with_tensors(Tensors::of($file).stored_as::<Dense>())
            .on($device)
            .with_settings($settings)
            .build()
    };
    ($device:expr, $spec:expr, $file:expr) => {
        on!($device, $spec, $file, Settings::default())
    };
}

/// The same, of a model with experts, all of which its store has room for and loads first.
macro_rules! on_routed {
    ($device:expr, $spec:expr, $file:expr) => {
        Engine::composed($spec)
            .with_tensors(Tensors::of($file).stored_as::<Dense>())
            .on($device)
            .with_experts(|experts| experts.cached_in(preloaded().read_by(Given)))
            .build()
    };
}

/// Room for every expert of [`routed`]'s model, all loaded first.
fn preloaded() -> EqualSlots {
    EqualSlots::with_slots(8).loaded_by(OnDemand::new().with_preload())
}

/// What `model`, of `config`, says from a state that `start` makes: the bits of every row's scores, of a prompt read in pieces and tokens
/// decoded; then of a check that keeps two of four rows and what is decoded after it; then of the same again, from before the check; then of
/// checks that keep no row, and all. And a check that keeps one row leaves what reading that row does.
fn says<A: Drive<Backend>>(
    model: &A,
    config: &A::Config,
    start: impl Fn(&A) -> A::State,
    guesses: bool,
) -> Vec<Vec<u32>> {
    let backend = Backend::new();
    let on = (model, config);
    let mut sequence = Sequence::new(start(model));
    let mut said = Vec::new();
    let mut read = |sequence: &mut _, tokens: &[u32], next, kept| {
        let scores = steps::step_as(&backend, on, sequence, tokens, Some(next), kept);
        said.push(scores.into_iter().map(f32::to_bits).collect::<Vec<_>>());
    };

    read(&mut sequence, &PROMPT[..5], PROMPT[5], None);
    read(&mut sequence, &PROMPT[5..], 9, None);
    read(&mut sequence, &[9], 4, None);
    for _ in 0..2 {
        let before = sequence.checkpoint();
        read(&mut sequence, &[4, 11, 30, 2], 17, Some(2));
        read(&mut sequence, &[17], 3, None);
        let restored = sequence.restore(before);
        assert!(restored.is_ok(), "a checkpoint of the model");
    }

    // Checks that keep none of their rows, as a model that guesses can't, and all.
    if !guesses {
        read(&mut sequence, &[4, 11], 30, Some(0));
    }
    read(&mut sequence, &[4, 11, 30], 2, Some(3));
    read(&mut sequence, &[2], 17, None);

    // What is said the second time is what was said the first.
    assert_eq!(said[3..5], said[5..7]);
    steps::after_a_check(start, &backend, on, &PROMPT, (4, 3));
    said
}

/// What a built engine says, and what it picks after the prompt. It is ended then.
macro_rules! said {
    ($built:expr) => {
        said!($built, false)
    };
    ($built:expr, $guesses:expr) => {{
        let mut ready = $built.unwrap();
        let model = ready.engine().model();
        let start = |model: &_| rheon::decoder::Decoder::state(model).unwrap();
        let said = says(model, model.config(), start, $guesses);
        let picked = picks(ready.engine(), &PROMPT, NEW);
        ready.finish(Ok(())).unwrap();
        (said, picked)
    }};
}

/// Has a step of the engine that `$ready` makes go wrong in each way, in the part that is `$due` to: it publishes nothing, and what is read
/// next is `$want`. If the device is lost, the engine says so from then on.
macro_rules! publishes_nothing {
    ($ready:expr, $due:expr, $want:expr) => {
        for fault in [Fault::Refuses, Fault::Panics, Fault::Fails] {
            let mut ready = $ready;
            let engine = ready.engine();
            $due.set(fault);
            let failed = panic::catch_unwind(AssertUnwindSafe(|| engine.read(&PROMPT).map(drop)));
            match (fault, failed) {
                (Fault::Panics, Err(panic)) => {
                    assert_eq!(panic.downcast_ref(), Some(&TOLD));
                }
                (Fault::Refuses, Ok(Err(error))) => {
                    assert_matches!(error.primary(), Error::Abandoned);
                }
                (Fault::Fails, Ok(Err(error))) => {
                    assert_matches!(error.primary(), Error::Operation(_));
                    assert_matches!(cause(&error), SettingsError::ZeroChunk);
                }
                (_, other) => panic!("{fault:?}: {other:?}"),
            }
            assert!($due.take().is_none(), "{fault:?}: it wasn't due where it failed");
            assert_eq!(engine.held(), Held::Nothing, "{fault:?}");
            assert_eq!(engine.tokens(), &[0_u32; 0], "{fault:?}");

            // What the step had committed before it went wrong may still be running, and keeps the sequence busy.
            let until = Instant::now() + Duration::from_secs(30);
            loop {
                match engine.read(&PROMPT) {
                    Ok(_) => break,
                    Err(Error::Busy) => thread::yield_now(),
                    Err(error) => panic!("{fault:?}: {error}"),
                }
                assert!(Instant::now() < until, "{fault:?}: it never ended");
            }
            assert_eq!(picks(engine, &PROMPT, NEW), $want, "{fault:?}");
            ready.finish(Ok(())).unwrap();
        }

        let mut ready = $ready;
        $due.set(Fault::Loses);
        let lost = ready.engine().read(&PROMPT).map(drop);
        assert_matches!(&lost, Err(error) if matches!(error.primary(), Error::DeviceLost(_)));
        assert_matches!(cause(lost.as_ref().unwrap_err()), SettingsError::ZeroChunk);
        assert!($due.take().is_none(), "it wasn't due where it failed");
        let after = ready.engine().read(&PROMPT).map(drop);
        assert_matches!(after, Err(Error::Faulted(_)));
        ready.finish(lost).unwrap_err();
    };
}

mod parts;

/// Layers of the mixer that `mixer` describes of each, by number, named as it says, and a gated feed.
fn layers<M>(mixer: impl Fn(usize) -> (Desc<M>, &'static str)) -> Spec<Composed<M>>
where
    M: Describe,
{
    let mut layers = 0..;
    let feed = GatedSpec::new(INNER, SwigluArithmetic::DEFAULT);
    bare(&[]).layers(LAYERS, |layer| {
        let (mixer, name) = mixer(layers.next().unwrap());
        layer.token_mixer(mixer, name).after("input_layernorm");
        layer
            .feed(feed.clone(), "mlp")
            .after("post_attention_layernorm");
    })
}

#[test]
fn attention_on_another_device_gives_one_devices_bytes() {
    let [gpu, cores] = desk();
    let file = weights();
    let want = said!(on!(&gpu, spec(&[]), &file));

    // In every layer, on the other device and on the model's own.
    for device in [&cores, &gpu] {
        let all =
            || layers::<Elsewhere<Cpu, Attention>>(|_| (attention(true).on(device), "self_attn"));
        assert_eq!(said!(on!(&gpu, all(), &file)), want);
    }

    // In the first or the last.
    for there in 0..LAYERS {
        let some = layers::<Either<Attention, Elsewhere<Cpu, Attention>>>(|layer| {
            let mixer = if layer == there {
                Or::Second(attention(true).on(&cores))
            } else {
                Or::First(attention(true))
            };
            (mixer, "self_attn")
        });
        assert_eq!(said!(on!(&gpu, some, &file)), want);
    }

    // On two others, and on one within another.
    let [arc] = of(&Host::local("other"), ["arc"]);
    let nested = layers::<Elsewhere<Cpu, Elsewhere<Cpu, Attention>>>(|_| {
        (attention(true).on(&gpu).on(&cores), "self_attn")
    });
    assert_eq!(said!(on!(&gpu, nested, &file)), want);
    let nested = layers::<Elsewhere<Cpu, Elsewhere<Cpu, Attention>>>(|_| {
        (attention(true).on(&cores).on(&cores), "self_attn")
    });
    assert_eq!(said!(on!(&gpu, nested, &file)), want);
    let far = layers::<Elsewhere<Cpu, Attention>>(|_| (attention(true).on(&arc), "self_attn"));
    let far = on!(&gpu, far, &file).map(drop).unwrap_err();
    assert_matches!(cause(&far), DevicesError::Host { device, .. } if device == "arc");
}

/// Gated delta attention, small.
fn delta() -> GatedDeltaSpec {
    let stored = WeightArithmetic::Stored;
    GatedDeltaSpec {
        key_heads: 1,
        value_heads: 2,
        key_dim: 4,
        value_dim: 4,
        taps: 3,
        norm_eps: 1e-6,
        gate: OutputGate::Silu,
        arithmetic: GatedDeltaArithmetic {
            profile: Profile::Native,
            qkv: stored,
            z: stored,
            b: stored,
            a: stored,
            o: stored,
        },
        names: GatedDeltaNames::default(),
    }
}

/// [`weights`], the first layer's attention gated delta attention.
fn delta_weights() -> TensorFile {
    let mut file = weights();
    let first = "model.layers.0.linear_attn";
    let (channels, values) = (16, 8);
    for (part, shape) in [
        ("in_proj_qkv", &[channels, HIDDEN][..]),
        ("in_proj_z", &[values, HIDDEN]),
        ("in_proj_b", &[2, HIDDEN]),
        ("in_proj_a", &[2, HIDDEN]),
        ("out_proj", &[HIDDEN, values]),
        ("conv1d", &[channels, 3, 1]),
        ("norm", &[4]),
    ] {
        add(&mut file, &format!("{first}.{part}"), shape);
    }
    for part in ["A_log", "dt_bias"] {
        let desc = TensorDesc::new(DType::F32, [2]);
        let bytes = values::bytes(DType::F32, &[0.5, 0.25]);
        file.insert(format!("{first}.{part}"), desc, bytes).unwrap();
    }
    file
}

/// Two kinds of mixers, whose states keep any row and the last alone: both there, or either.
#[test]
fn delta_attention_beside_attention_gives_one_devices_bytes() {
    type Kinds = Either<GatedDelta, Attention>;
    let [gpu, cores] = desk();
    let file = delta_weights();
    let kind = |layer| match layer {
        0 => (Or::First(delta()), "linear_attn"),
        _ => (Or::Second(attention(true)), "self_attn"),
    };
    let want = said!(on!(&gpu, layers::<Kinds>(kind), &file));

    let both = layers::<Elsewhere<Cpu, Kinds>>(|layer| {
        let (mixer, name) = kind(layer);
        (mixer.on(&cores), name)
    });
    assert_eq!(said!(on!(&gpu, both, &file)), want);

    let first = layers::<Either<Elsewhere<Cpu, GatedDelta>, Attention>>(|layer| match layer {
        0 => (Or::First(delta().on(&cores)), "linear_attn"),
        _ => (Or::Second(attention(true)), "self_attn"),
    });
    assert_eq!(said!(on!(&gpu, first, &file)), want);

    let second = layers::<Either<GatedDelta, Elsewhere<Cpu, Attention>>>(|layer| match layer {
        0 => (Or::First(delta()), "linear_attn"),
        _ => (Or::Second(attention(true).on(&cores)), "self_attn"),
    });
    assert_eq!(said!(on!(&gpu, second, &file)), want);
}

/// N-grams keep a state of their own on the model's device, though every mixer is elsewhere.
#[test]
fn ngrams_keep_theirs_where_every_mixer_is_elsewhere() {
    type Mixer = Elsewhere<Cpu, Attention>;
    let [gpu, cores] = desk();
    let file = tokened_weights();
    let want = said!(on!(&gpu, tokened(), &file));

    let feed = GatedSpec::new(INNER, SwigluArithmetic::DEFAULT);
    let mut layers = 0..;
    let spec = bare::<Composed<Mixer, Gated, Plain, Table, NGrams>>(&[]).layers(LAYERS, |layer| {
        if layers.next() == Some(LAYERS - 1) {
            layer.tokens(ngrams(), "ple");
        }
        layer
            .token_mixer(attention(true).on(&cores), "self_attn")
            .after("input_layernorm");
        layer
            .feed(feed.clone(), "mlp")
            .after("post_attention_layernorm");
    });
    assert_eq!(said!(on!(&gpu, spec, &file)), want);
}

/// A layer that guesses, its mixer elsewhere as the others'.
#[test]
fn a_layer_that_guesses_elsewhere_gives_one_devices_bytes() {
    let [gpu, cores] = desk();
    let file = guessing_weights();
    let want = said!(on!(&gpu, guessing(), &file), true);

    let there = guessing_of::<Elsewhere<Cpu, Attention>>(|| attention(true).on(&cores));
    assert_eq!(said!(on!(&gpu, there, &file), true), want);
}

/// Layers that read another's keys do so where these are. One on another device is refused, naming both.
#[test]
fn layers_share_a_state_on_one_device() {
    type Kinds = Either<Attention, Elsewhere<Cpu, Attention>>;
    let [gpu, cores] = desk();
    let file = weights();
    let want = said!(on!(&gpu, sharing(), &file));

    let there = sharing_of::<Elsewhere<Cpu, Attention>>(|keyed| attention(keyed).on(&cores));
    assert_eq!(said!(on!(&gpu, there, &file)), want);

    for writes_there in [true, false] {
        let apart = sharing_of::<Kinds>(|keyed| {
            if keyed == writes_there {
                Or::Second(attention(keyed).on(&cores))
            } else {
                Or::First(attention(keyed))
            }
        });
        let refused = on!(&gpu, apart, &file).map(drop).unwrap_err();
        let LayerLoadError::Device {
            reader,
            here,
            writer,
            there,
        } = cause(&refused)
        else {
            panic!("{refused}");
        };
        assert_eq!(
            (&**reader, &**writer),
            ("layers.1.self_attn", "layers.0.self_attn")
        );
        let own = "the model's device";
        let want = if writes_there {
            [own, "cores"]
        } else {
            ["cores", own]
        };
        assert_eq!([&**here, &**there], want);
    }
}

/// A device beside the model's may keep what experts it runs, too: it is opened once.
#[test]
fn a_device_runs_experts_and_a_mixer() {
    let [gpu, cores] = desk();
    let file = routed_weights();
    let want = said!(on_routed!(&gpu, routed(), file.clone()));

    let there = || routed_of::<Elsewhere<Cpu, Attention>>(|| attention(true).on(&cores));
    assert_eq!(said!(on_routed!(&gpu, there(), file.clone())), want);

    // Experts on two devices are read from a folder.
    let made = Made::new("composed-elsewhere");
    save(&made.0, &file);
    let checkpoint = Arc::new(Checkpoint::read(&made.0).unwrap());
    let mut ready = Engine::composed(there())
        .with_tensors(Tensors::new(&made.0, checkpoint).stored_as::<Dense>())
        .on(&gpu)
        .with_experts(|experts| {
            let beside = LocalExperts::on(&cores).cached_in(preloaded());
            let pool = ExpertPool::over(OwnDevice).and(beside);
            (experts.cached_in(preloaded())).provided_by(pool.placed_by(HelperShare::of(0.5)))
        })
        .build()
        .unwrap();
    assert_eq!(picks(ready.engine(), &PROMPT, NEW), want.1);

    // A checkpoint that is still there keeps nothing from ending.
    let kept = Sequence::<_, Backend>::new(ready.engine().model().state().unwrap()).checkpoint();
    let ((), report) = Ready::finish(ready, Ok(())).unwrap();
    assert!(report["exchanges"]["desk.cores"]["answered"].as_u64() > Some(0));
    drop(kept);
}

/// Ranks compare what a mixer is: neither where it runs, nor which of two kinds a layer has it as.
#[test]
fn ranks_agree_wherever_a_mixer_runs() {
    type Some = Either<Attention, Elsewhere<Cpu, Attention>>;
    let [_, cores] = desk();
    let plain = Composed::compared(&spec(&[]).resolve().unwrap());
    let there = layers::<Elsewhere<Cpu, Attention>>(|_| (attention(true).on(&cores), "self_attn"));
    let some = layers::<Some>(|layer| match layer {
        0 => (Or::First(attention(true)), "self_attn"),
        _ => (Or::Second(attention(true).on(&cores)), "self_attn"),
    });
    spec::agree(&plain, &Composed::compared(&there.resolve().unwrap())).unwrap();
    spec::agree(&plain, &Composed::compared(&some.resolve().unwrap())).unwrap();

    // Two mixers that differ still do.
    let kinds = layers::<Either<GatedDelta, Attention>>(|layer| match layer {
        0 => (Or::First(delta()), "linear_attn"),
        _ => (Or::Second(attention(true)), "self_attn"),
    });
    spec::agree(&plain, &Composed::compared(&kinds.resolve().unwrap())).unwrap_err();
}

/// What several layers there read is made once there, and one way leads there for all of them.
#[test]
fn layers_on_one_device_share_what_they_read() {
    let [gpu, cores] = desk();
    let file = weights();
    let there = layers::<Elsewhere<Cpu, Attention>>(|_| (attention(true).on(&cores), "self_attn"));
    let mut ready = on!(&gpu, there, &file).unwrap();
    let parts = &ready.engine().model().loaded().parts;
    let mixers = parts.iter().filter_map(|part| match &part.work {
        Work::TokenMixer((_, _, weights)) => Some(&weights.rotation),
        _ => None,
    });
    let tables: Vec<_> = mixers.collect();
    assert_eq!(tables.len(), LAYERS);
    assert!(tables.iter().all(|table| Arc::ptr_eq(table, tables[0])));
}

/// Each device is opened once, for what is done there first: experts, which are provided before a model's pieces ask for their devices, or a
/// piece alone.
#[test]
fn devices_are_opened_once_for_what_they_do() {
    let drivers = || [Telling::default(), Telling::default()];
    let devices = |[gpu, cores]: &[Telling; 2]| {
        let desk = Host::local("desk");
        [("gpu", gpu), ("cores", cores)]
            .map(|(name, driver)| desk.device(name).driven_by(driver.clone()).host_memory())
    };

    // A dense model, a layer's piece of which is elsewhere.
    let told = drivers();
    let [gpu, cores] = devices(&told);
    let there =
        layers::<Elsewhere<Telling, Attention>>(|_| (attention(true).on(&cores), "self_attn"));
    drop(on!(&gpu, there, &weights()).unwrap());
    assert_eq!(told.map(|driver| driver.told()), [[Purpose::Model]; 2]);

    // One that routes to experts, some of which the device of its pieces runs, too.
    let told = drivers();
    let [gpu, cores] = devices(&told);
    let made = Made::new("composed-elsewhere-purposes");
    save(&made.0, &routed_weights());
    let checkpoint = Arc::new(Checkpoint::read(&made.0).unwrap());
    let there = routed_of::<Elsewhere<Telling, Attention>>(|| attention(true).on(&cores));
    let ready = Engine::composed(there)
        .with_tensors(Tensors::new(&made.0, checkpoint).stored_as::<Dense>())
        .on(&gpu)
        .with_experts(|experts| {
            let store = || EqualSlots::with_slots(8);
            let beside = LocalExperts::on(&cores).cached_in(store());
            (experts.cached_in(store())).provided_by(ExpertPool::over(OwnDevice).and(beside))
        })
        .build();
    drop(ready.unwrap());
    assert_eq!(told.map(|driver| driver.told()), [[Purpose::Experts]; 2]);
}

/// A piece whose device nobody opened is refused.
#[test]
fn a_piece_names_a_device_that_has_to_be_open() {
    let [_, cores] = desk();
    let file = weights();
    let there =
        || layers::<Elsewhere<Cpu, Attention>>(|_| (attention(true).on(&cores), "self_attn"));

    let mut named = Vec::new();
    attention(true).on(&cores).devices(&mut named).unwrap();
    assert_eq!(named, [cores.reference().id().clone()]);
    let resolved = Arc::new(there().resolve().unwrap().typed(&Dense, &file).unwrap());
    let devices = Devices::new();
    for on in [
        LoadOn::from(Arc::new(Backend::new())),
        LoadOn::from(Arc::new(Backend::new())).beside(&devices),
    ] {
        let resolved = Arc::clone(&resolved);
        let built = spec::build_shared(resolved, on, &Dense, &file, (), &InMemory);
        let refused = built.map(drop).unwrap_err();
        assert_matches!(cause(&refused), DevicesError::Closed(name) if name == "cores");
    }
}

/// What goes wrong in a layer elsewhere, once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fault {
    /// It can't be recorded.
    Refuses,
    /// It panics as it is recorded.
    Panics,
    /// What was recorded fails there.
    Fails,
    /// Its device is lost.
    Loses,
    /// What was recorded waits there until it is told to go on.
    Stalls,
}

/// What a part that [panics](Fault::Panics) says.
const TOLD: &str = "as it was told to";

/// The next fault, if one is due: shared by a test and the mixer that it describes.
#[derive(Clone, Debug, Default)]
struct Due(Arc<Mutex<Option<Fault>>>, Arc<Stalled>);

/// What tells a layer that [stalls](Fault::Stalls) to go on.
#[derive(Default)]
struct Stalled(Mutex<Option<Signal>>);

type Signal = <Backend as rheon::Backend>::Signal;

impl fmt::Debug for Stalled {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Stalled")
    }
}

impl PartialEq for Due {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Due {
    fn set(&self, fault: Fault) {
        *self.0.lock().unwrap() = Some(fault);
    }

    fn take(&self) -> Option<Fault> {
        self.0.lock().unwrap().take()
    }

    fn stall(&self, signal: Signal) {
        *self.1.0.lock().unwrap() = Some(signal);
    }

    /// Has what `batch` records go wrong, if it is due.
    fn go_wrong(&self, backend: Backend, batch: &mut Batch) -> Result<()> {
        let Some(fault) = self.take() else {
            return Ok(());
        };
        let (signal, waited) = backend.host_completion()?;
        let fails = match fault {
            Fault::Stalls => {
                batch.wait(&waited);
                self.stall(signal);
                return Ok(());
            }
            Fault::Refuses => return Err(Error::Abandoned),
            Fault::Panics => panic::panic_any(TOLD),
            Fault::Fails => Error::backend(SettingsError::ZeroChunk),
            Fault::Loses => Error::device_lost(SettingsError::ZeroChunk),
        };
        batch.wait(&waited);
        signal.complete(Err(fails));
        Ok(())
    }

    /// Has what stalls go on.
    fn go_on(&self) {
        let signal = self.1.0.lock().unwrap().take();
        signal.unwrap().complete(Ok(()));
    }
}

/// Attention that goes wrong when it is due.
struct Faulty;

impl Describe for Faulty {
    type Description = FaultySpec;
}

#[derive(Clone, Debug, PartialEq)]
struct FaultySpec(Desc<Attention>, Due);

impl Named for FaultySpec {
    fn names(&self, under: Option<&str>) -> Vec<String> {
        self.0.names(under)
    }
}

/// What attention is, on the CPU over `Dense`.
type Plainly = <Attention as TokenMixer<Backend, Dense>>::Params;
type Kept = <Attention as TokenMixer<Backend, Dense>>::State;
type KeptParams = <Kept as State<Backend>>::Params;
type Weights = <Attention as TokenMixer<Backend, Dense>>::Weights;

impl TokenMixer<Backend, Dense> for Faulty {
    type Params = (Plainly, Due);
    type State = Kept;
    type Weights = Weights;
    type Terms<R: Send + Sync> = ();

    fn borrow<R: Send + Sync>((): &()) {}

    fn check_terms<T: Term<Backend>>(
        _: &Backend,
        _: (&Self::Params, &Weights),
        (): &(),
        _: &[Effect],
    ) -> Result<()> {
        Ok(())
    }

    fn check(
        (params, _): &Self::Params,
        weights: &Weights,
        states: &[(&KeptParams, Effect)],
        passing: Passing,
    ) -> Result<()> {
        <Attention as TokenMixer<Backend, Dense>>::check(params, weights, states, passing)
    }

    fn encode<T: Term<Backend>>(
        backend: &Backend,
        batch: &mut Batch,
        (params, due): &Self::Params,
        (weights, (), _): TokenMixerLayer<'_, '_, '_, Backend, Dense, Self, T>,
        shape: StepShape,
        x: &Buffer,
        states: UsedStates<'_, '_, Backend, Kept>,
        passed: &mut mixers::Passed<'_, Backend>,
        out: &mut Buffer,
    ) -> Result<()> {
        let terms = AttentionTerms::default();
        let layer = (weights, &terms, None);
        <Attention as TokenMixer<Backend, Dense>>::encode::<NoTerm>(
            backend, batch, params, layer, shape, x, states, passed, out,
        )?;

        due.go_wrong(*backend, batch)
    }
}

impl LoadTokenMixer<Backend, Dense, Faulty> for FaultySpec {
    fn states<T: TensorSource>(
        &self,
        cx: &LoadCx<'_, Backend, Dense, T>,
        uses: &[StateUse],
    ) -> Result<Vec<KeptParams>> {
        LoadTokenMixer::<Backend, Dense, Attention>::states(&self.0, cx, uses)
    }

    fn load<T: TensorSource>(
        &self,
        cx: &mut LoadCx<'_, Backend, Dense, T>,
        name: &str,
    ) -> Result<((Plainly, Due), Weights)> {
        let (params, weights) =
            LoadTokenMixer::<Backend, Dense, Attention>::load(&self.0, cx, name)?;
        Ok(((params, self.1.clone()), weights))
    }
}

/// A model whose attention is all on `cores`, and goes wrong in the last layer when it is `due`.
fn faulty(due: &Due, cores: &Cores) -> Spec<Composed<Elsewhere<Cpu, Faulty>>> {
    layers(|layer| {
        let own = if layer + 1 == LAYERS {
            due.clone()
        } else {
            Due::default()
        };
        (FaultySpec(attention(true), own).on(cores), "self_attn")
    })
}

/// A step abandoned while the other device is still at it leaves its sequence busy until that has ended, and nothing of it is kept.
#[test]
fn a_step_abandoned_while_it_is_out_keeps_its_sequence_busy() {
    let [gpu, cores] = desk();
    let file = weights();
    let due = Due::default();
    let mut ready = on!(&gpu, faulty(&due, &cores), &file).unwrap();
    let model = ready.engine().model();
    let on = (model, model.config());
    let backend = Backend::new();
    let mut sequence = Sequence::new(model.state().unwrap());
    let shape = StepShape::Prefill {
        tokens: PROMPT.len(),
    };
    let plan = plan_of(on, shape, &mut PlanCtx::new(&backend));
    let queue = backend.new_queue().unwrap();
    let start = |sequence: &mut Sequence<_, _>| {
        let mut step = Step::new(&queue);
        step.stage(sequence, PROMPT.len()).unwrap();
        let mut values = Bindings::new(&plan);
        let tokens = Bound::Buffer(u32s(&backend, &PROMPT).unwrap());
        values.bind(plan.inputs()[0], tokens).unwrap();
        step.encode(&plan, &Arch(model), &mut values, &[&*sequence])
            .unwrap();
        step.submit(&queue).unwrap()
    };

    due.set(Fault::Stalls);
    drop(start(&mut sequence));
    thread::sleep(Duration::from_millis(5));
    assert!(sequence.is_busy());
    due.go_on();
    let until = Instant::now() + Duration::from_secs(30);
    while sequence.is_busy() {
        assert!(Instant::now() < until, "it never ended");
        thread::yield_now();
    }

    // As if it had never been taken.
    assert_eq!(sequence.position(), 0);
    let done = start(&mut sequence);
    done.finish(&mut [&mut sequence], &[PROMPT.len()]).unwrap();
    let mut other = Sequence::new(model.state().unwrap());
    steps::step(&backend, on, &mut other, &PROMPT, None);
    let [after, want] = [&mut sequence, &mut other].map(|sequence| {
        let scores = steps::step(&backend, on, sequence, &[4], None);
        scores.into_iter().map(f32::to_bits).collect::<Vec<_>>()
    });
    assert_eq!(after, want);
    drop((sequence, other));
    ready.finish(Ok(())).unwrap();
}

/// Steps of several sequences are submitted in another order than they were recorded in, and one never: each gives what it does alone.
#[test]
fn steps_may_be_submitted_in_another_order() {
    let [gpu, cores] = desk();
    let file = weights();
    let mut ready = on!(&gpu, faulty(&Due::default(), &cores), &file).unwrap();
    let model = ready.engine().model();
    let on = (model, model.config());
    let backend = Backend::new();
    let prompts: [&[u32]; 3] = [&PROMPT[..4], &PROMPT[4..], &PROMPT[2..6]];
    let plan = plan_of(
        on,
        StepShape::Prefill { tokens: 4 },
        &mut PlanCtx::new(&backend),
    );
    let queue = backend.new_queue().unwrap();
    let mut sequences = [(); 3].map(|()| Sequence::new(model.state().unwrap()));

    let recorded = sequences.iter_mut().zip(prompts).map(|(sequence, prompt)| {
        let mut step = Step::new(&queue);
        step.stage(sequence, prompt.len()).unwrap();
        let mut values = Bindings::new(&plan);
        let tokens = Bound::Buffer(u32s(&backend, prompt).unwrap());
        values.bind(plan.inputs()[0], tokens).unwrap();
        step.encode(&plan, &Arch(model), &mut values, &[&*sequence])
            .unwrap();
        step
    });
    let [first, never, last] = recorded.collect::<Vec<_>>().try_into().ok().unwrap();
    let last = last.submit(&queue).unwrap();
    let first = first.submit(&queue).unwrap();
    drop(never);
    let [one, two, three] = &mut sequences;
    last.finish(&mut [three], &[4]).unwrap();
    first.finish(&mut [one], &[4]).unwrap();
    assert_eq!(
        (one.position(), two.position(), three.position()),
        (4, 0, 4)
    );

    for (sequence, prompt) in sequences.iter_mut().zip(prompts) {
        if sequence.position() == 0 {
            steps::step(&backend, on, sequence, prompt, None);
        }
        let mut alone = Sequence::new(model.state().unwrap());
        steps::step(&backend, on, &mut alone, prompt, None);
        let [got, want] = [sequence, &mut alone].map(|sequence| {
            let scores = steps::step(&backend, on, sequence, &[4], None);
            scores.into_iter().map(f32::to_bits).collect::<Vec<_>>()
        });
        assert_eq!(got, want);
    }
    drop(sequences);
    ready.finish(Ok(())).unwrap();
}

/// The plan of a step of `shape` of `model`, of `config`.
fn plan_of<A: Architecture<Backend>>(
    (_, config): (&A, &A::Config),
    shape: StepShape,
    cx: &mut PlanCtx<'_, Backend>,
) -> StepPlan<Backend> {
    A::plan(config, shape, cx).unwrap()
}

/// A step that goes wrong elsewhere, whether as it is recorded, after the first layer's part was, or as it runs, publishes nothing: the
/// next goes on from what was there before. If the device is lost, the engine says so from then on.
#[test]
fn a_step_that_fails_elsewhere_publishes_nothing() {
    let [gpu, cores] = desk();
    let file = weights();
    let (_, want) = said!(on!(&gpu, spec(&[]), &file));

    let due = Due::default();
    publishes_nothing!(on!(&gpu, faulty(&due, &cores), &file).unwrap(), due, want);
}

/// The bits of the rows that the mixer `M` which `spec` describes makes on `on` of made-up rows, read in pieces of a sequence, its weights
/// those of the first layer in `file`.
#[cfg(all(feature = "backend-metal", target_os = "macos"))]
fn rows<B, M>(on: &LoadOn<'_, B>, spec: &Desc<M>, file: &TensorFile) -> Vec<u32>
where
    B: ReadBack,
    M: TokenMixer<B, Dense> + Describe,
    Desc<M>: LoadTokenMixer<B, Dense, M>,
{
    let backend = &*on.backend;
    let loader = Loader {
        backend,
        format: &Dense,
        source: file,
    };
    let mut cx = LoadCx::new(loader, DType::F32, HIDDEN).beside(on);
    let used = StateUse {
        state: 0,
        effect: Effect::Writes,
    };
    let states = spec.states(&cx, &[used]).unwrap();
    let [state] = &states[..] else {
        panic!("one state");
    };
    let (params, weights) = spec.load(&mut cx, "model.layers.0.self_attn").unwrap();

    let queue = backend.new_queue().unwrap();
    let mut kept = M::State::empty(backend, state).unwrap();
    let mut start = 0;
    let mut all = Vec::new();
    for count in [5, 1, 3] {
        let x = values::around(count * HIDDEN, 17 + start, 0.5);
        let x = device::upload(backend, DType::F32, &x);
        let mut out = device::f32s(backend, count * HIDDEN);
        let at = Place { start, rows: count };
        let mut step = M::State::stage(backend, state, &kept, at).unwrap();

        let mut batch = queue.batch();
        let held = states::Held {
            params: state,
            kept: &kept,
            step: Access::Write(&mut step),
            at,
        };
        let (terms, shape) = (Default::default(), StepShape::Prefill { tokens: count });
        M::encode::<NoTerm>(
            backend,
            &mut batch,
            &params,
            (&weights, &terms, None),
            shape,
            &x,
            &mut [vec![held]],
            &mut mixers::Passed::none(),
            &mut out,
        )
        .unwrap();
        queue.commit(batch).wait_host().unwrap();

        kept = M::State::kept(backend, state, kept, step, at, count);
        start += count;
        let made = device::read(backend, DType::F32, &out);
        all.extend(made.into_iter().map(f32::to_bits));
    }
    all
}

/// A GPU and its host's cores, either way round: the part's rows are those that its device alone gives, and a model of both runs.
#[cfg(all(feature = "backend-metal", target_os = "macos"))]
#[test]
fn a_gpu_and_its_hosts_cores_run_parts_for_each_other() {
    use rheon::metal::Metal;

    let desk = Host::local("desk");
    let gpu = desk.device("gpu").driven_by(Metal::new()).host_memory();
    let [cores] = of(&desk, ["cores"]);
    let file = weights();
    let mut devices = Devices::new();
    let on_gpu = devices.open(&gpu.reference(), Purpose::Model).unwrap();
    let on_cores = devices.open(&cores.reference(), Purpose::Model).unwrap();

    let on_gpu = LoadOn::from(on_gpu).beside(&devices);
    let on_cores = LoadOn::from(on_cores).beside(&devices);
    let plain = attention(true);
    let alone = rows::<_, Attention>(&on_cores, &plain, &file);
    let there = plain.clone().on(&cores);
    assert_eq!(
        rows::<_, Elsewhere<Cpu, Attention>>(&on_gpu, &there, &file),
        alone
    );

    let alone = rows::<_, Attention>(&on_gpu, &plain, &file);
    let there = plain.on(&gpu);
    assert_eq!(
        rows::<_, Elsewhere<Metal, Attention>>(&on_cores, &there, &file),
        alone
    );
    drop((on_gpu, on_cores));
    devices.finish().unwrap();

    // Whichever the model runs on, it says the same twice.
    let some = || {
        layers::<Either<Attention, Elsewhere<Cpu, Attention>>>(|layer| match layer {
            0 => (Or::First(attention(true)), "self_attn"),
            _ => (Or::Second(attention(true).on(&cores)), "self_attn"),
        })
    };
    let [first, again] = [(); 2].map(|()| {
        let mut ready = on!(&gpu, some(), &file).unwrap();
        let picked = picks(ready.engine(), &PROMPT, NEW);
        ready.finish(Ok(())).unwrap();
        picked
    });
    assert_eq!(first, again);
}

/// Attention that hands its rows to a later layer, or adds those that an earlier one handed it.
struct Handing;

impl Describe for Handing {
    type Description = HandingSpec;
}

/// Its attention, and whether it hands its rows on.
#[derive(Clone, Debug, PartialEq)]
struct HandingSpec(Desc<Attention>, bool);

impl Named for HandingSpec {
    fn names(&self, under: Option<&str>) -> Vec<String> {
        self.0.names(under)
    }
}

impl TokenMixer<Backend, Dense> for Handing {
    type Params = (Plainly, bool);
    type State = Kept;
    type Weights = Weights;
    type Terms<R: Send + Sync> = ();

    fn borrow<R: Send + Sync>((): &()) {}

    fn check_terms<T: Term<Backend>>(
        _: &Backend,
        _: (&Self::Params, &Weights),
        (): &(),
        _: &[Effect],
    ) -> Result<()> {
        Ok(())
    }

    fn check(
        (params, hands): &Self::Params,
        weights: &Weights,
        states: &[(&KeptParams, Effect)],
        passing: Passing,
    ) -> Result<()> {
        let own = Passing {
            reads: usize::from(!hands),
            writes: usize::from(*hands),
        };
        assert_eq!(passing, own);
        <Attention as TokenMixer<Backend, Dense>>::check(params, weights, states, Passing::NONE)
    }

    fn encode<T: Term<Backend>>(
        backend: &Backend,
        batch: &mut Batch,
        (params, hands): &Self::Params,
        (weights, (), _): TokenMixerLayer<'_, '_, '_, Backend, Dense, Self, T>,
        shape: StepShape,
        x: &Buffer,
        states: UsedStates<'_, '_, Backend, Kept>,
        passed: &mut mixers::Passed<'_, Backend>,
        out: &mut Buffer,
    ) -> Result<()> {
        let terms = AttentionTerms::default();
        let layer = (weights, &terms, None);
        let room = || backend.alloc_unset(&TensorDesc::new(DType::U8, [x.byte_len()]));
        let mut made = room()?;
        let none = &mut mixers::Passed::none();
        <Attention as TokenMixer<Backend, Dense>>::encode::<NoTerm>(
            backend, batch, params, layer, shape, x, states, none, &mut made,
        )?;

        if *hands {
            let mut rows = room()?;
            let all = Sent::<Backend>::whole(x);
            backend.copy_rows(batch, all.width, &all.rows, &mut rows)?;
            passed.writes.push(rows);
        }
        let add = passed.reads.first().copied().unwrap_or(x);
        backend.binary(batch, DType::F32, Binary::Add, &made, add, out)
    }
}

impl LoadTokenMixer<Backend, Dense, Handing> for HandingSpec {
    fn states<T: TensorSource>(
        &self,
        cx: &LoadCx<'_, Backend, Dense, T>,
        uses: &[StateUse],
    ) -> Result<Vec<KeptParams>> {
        LoadTokenMixer::<Backend, Dense, Attention>::states(&self.0, cx, uses)
    }

    fn load<T: TensorSource>(
        &self,
        cx: &mut LoadCx<'_, Backend, Dense, T>,
        name: &str,
    ) -> Result<((Plainly, bool), Weights)> {
        let (params, weights) =
            LoadTokenMixer::<Backend, Dense, Attention>::load(&self.0, cx, name)?;
        Ok(((params, self.1), weights))
    }
}

/// Values of a step that layers pass on cross with their rows, from a layer elsewhere to one here, the other way, and between two there.
#[test]
fn values_of_a_step_cross() {
    let [gpu, cores] = desk();
    let file = weights();
    let handing = |mixer: &dyn Fn(usize, HandingSpec) -> Desc<Either<Handing, There>>| {
        let feed = GatedSpec::new(INNER, SwigluArithmetic::DEFAULT);
        let mut layers = 0..;
        bare::<Composed<Either<Handing, There>>>(&[]).layers(LAYERS, |layer| {
            let at = layers.next().unwrap();
            let (rows, first) = (vec!["rows".to_owned()], at == 0);
            let mixer = mixer(at, HandingSpec(attention(true), first));
            layer
                .token_mixer(mixer, "self_attn")
                .after("input_layernorm");
            layer.passes(if first {
                Passed {
                    writes: rows,
                    ..Passed::default()
                }
            } else {
                Passed {
                    reads: rows,
                    ..Passed::default()
                }
            });
            layer
                .feed(feed.clone(), "mlp")
                .after("post_attention_layernorm");
        })
    };

    let want = said!(on!(&gpu, handing(&|_, own| Or::First(own)), &file));
    for there in [vec![0], vec![1], vec![0, 1]] {
        let spec = handing(&|at, own| {
            if there.contains(&at) {
                Or::Second(own.on(&cores))
            } else {
                Or::First(own)
            }
        });
        assert_eq!(said!(on!(&gpu, spec, &file)), want, "{there:?}");
    }
}

/// [`Handing`], on another device.
type There = Elsewhere<Cpu, Handing>;

/// The same with an NVIDIA GPU as either device. It compiles; nothing here runs on one.
#[cfg(feature = "backend-cuda")]
const _: () = {
    use rheon::cuda::{self, Cuda};

    const fn runs<B: rheon::Backend, M: TokenMixer<B, Dense>>() {}

    runs::<cuda::Backend, Elsewhere<Cpu, Attention>>();
    runs::<Backend, Elsewhere<Cuda, Attention>>();
};
