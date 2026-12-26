//! The made-up GLM-5 run otherwise than by its fused route on the host, bitwise, on each backend: in every form and profile, guessing
//! or not, its route in parts, and its experts found or started early on the device, where the backend can; and a single pick in both
//! profiles, refused where a backend refuses it. After each step, each step's logits and guesses, every state each part writes and the
//! row that waits; with a check kept in part, and a fork restored from a checkpoint that reads on otherwise. Each gives the bytes of
//! the fused route on the host, which `tests/devices.rs` and `tests/baselines.rs` hold to their recordings; where nothing else holds
//! them, to bytes its hand loader recorded: the route in parts on Metal, which doesn't give the fused route's there, a single pick by
//! either route, and on the CPU, layers that guess of a dense layer and without shared experts.

use std::sync::Arc;

use rheon_arch_glm5::{
    AttentionKind, Config, FeedForwardKind,
    spec::Glm5Choices,
    testing::{
        Decoded, Waiting,
        steps::{
            self as made, Engine, Format, LAYERS, Made, Packed, PartedRoute, Runs, Seq, engine,
        },
    },
};
use rheon_core::{
    Cut, DType, Error, ExpertCatalog, Profile,
    Profile::{Native, Replay},
    Result,
};
use rheon_experts::Resident;
use rheon_layers::moe::{Early, Fused, Listed, MoeEarly, OnHost, Swiglu};
use rheon_quant_mlx::Affine;
use rheon_testing::baselines::{self, Named, Read};

/// The forms the model is made in: its matrices' type, and how they are stored.
const FORMS: [(DType, Format); 6] = [
    (DType::F32, Format::Dense),
    (DType::BF16, Format::Dense),
    (DType::F32, Format::FourBit),
    (DType::BF16, Format::FourBit),
    (DType::F32, Format::Mixed),
    (DType::BF16, Format::Mixed),
];

/// The experts a store holds at once: one layer's and a half, so some are evicted.
const SLOTS: u32 = 12;

/// A backend, the profiles it runs, and those in which it refuses a single pick of the fused route.
struct Device<B> {
    open: fn() -> B,
    profiles: &'static [Profile],
    refuses_one_fused: &'static [Profile],
    /// Whether an error is that refusal.
    refusal: fn(&Error) -> bool,
    /// Whether its route in parts gives the fused route's bytes; where it doesn't, they are recorded.
    parted_is_fused: bool,
    /// What checks bytes against those its hand loader recorded on it under a name, where it recorded any.
    recorded: Option<fn(&str, &[u8])>,
}

impl<B> Device<B> {
    fn backend(&self) -> Arc<B> {
        Arc::new((self.open)())
    }

    /// Each form, profile and whether it guesses that the backend runs: the form, and the model's settings.
    fn kinds(&self) -> impl Iterator<Item = ((DType, Format), Config)> + '_ {
        FORMS.into_iter().flat_map(move |(dtype, format)| {
            (self.profiles.iter()).flat_map(move |&profile| {
                [false, true].map(|guessing| ((dtype, format), settings(dtype, profile, guessing)))
            })
        })
    }
}

/// The model's settings of `dtype` in `profile`, with its layer that guesses, guessing or not.
fn settings(dtype: DType, profile: Profile, guessing: bool) -> Config {
    Config {
        guessing,
        ..made::drafting(dtype).with_profile(profile)
    }
}

/// What a model keeps over its steps: the recorded guesses' where it guesses ([`made::guessing_steps`]), else steps without them
/// ([`made::plain_steps`]); and a fork after the first step that reads a prompt of its own, then the same steps.
fn record<B: Runs, A: Decoded<B, Config: Waiting>>(engine: &Engine<B, A>) -> Named {
    if engine.config().guessing {
        let t = made::tokens(24);
        let steps = made::guessing_steps(&t).map(made::read);
        let mut forked = steps;
        forked[1] = made::read((&t[13..20], 7, None));
        made::kept(engine, &steps, &forked[1..])
    } else {
        let t = made::tokens(26);
        let steps = made::plain_steps(&t);
        let mut forked = steps;
        forked[1] = Read::of(&t[13..20]);
        made::kept(engine, &steps, &forked[1..])
    }
}

/// Fails unless `got` is `want`, the fused route's on the host, name by name and byte by byte.
fn same(what: &str, got: &Named, want: &Named) {
    let names = |named: &Named| {
        named
            .iter()
            .map(|(name, _)| name.clone())
            .collect::<Vec<_>>()
    };
    assert_eq!(names(got), names(want), "{what}");
    for ((name, got), (_, want)) in got.iter().zip(want) {
        assert!(got == want, "{what}: {name}");
    }
}

/// The name of a kind of the model, of `form`.
fn kind((dtype, format): (DType, Format), config: &Config) -> String {
    let guessing = if config.guessing {
        "guessing"
    } else {
        "not guessing"
    };
    format!("{dtype:?}, {format:?}, {:?}, {guessing}", config.profile)
}

/// The model built of its spec, routed by `R`, its experts from a store that loads them as they are asked for.
type Spec<B, R> = made::Spec<B, made::OnDemandStore<B>, Glm5Choices<R>>;

/// The model of `config`, its route fused, its experts run from routes on the host, from a store of [`SLOTS`].
fn fused<B: Runs>(backend: &Arc<B>, config: &Config, made: &Made) -> Engine<B, Spec<B, Fused>> {
    let store = made.on_demand(Arc::clone(backend), config, SLOTS);
    engine::<Fused, OnHost, _, _>(Arc::clone(backend), config.clone(), made, store)
}

/// The same, its route in parts.
fn parted<B: Runs>(
    backend: &Arc<B>,
    config: &Config,
    made: &Made,
) -> Engine<B, Spec<B, PartedRoute>> {
    let store = made.on_demand(Arc::clone(backend), config, SLOTS);
    engine::<PartedRoute, OnHost, _, _>(Arc::clone(backend), config.clone(), made, store)
}

/// `named`, its names after `what`, a kind's name.
fn under(what: &str, named: Named) -> Named {
    let what = what.replace(", ", ".").replace(' ', "_");
    (named.into_iter())
        .map(|(name, bytes)| (format!("{what}.{name}"), bytes))
        .collect()
}

/// Experts run from routes on the host, the route in parts: the fused route's bytes, or those recorded.
fn the_route_in_parts_keeps_its_bytes<B: Runs>(device: &Device<B>) {
    let mut recorded = Named::new();
    for ((dtype, format), config) in device.kinds() {
        let (what, made) = (kind((dtype, format), &config), Made::new(dtype, format));
        let backend = device.backend();
        let got = record(&parted(&backend, &config, &made));
        if device.parted_is_fused {
            let want = record(&fused(&backend, &config, &made));
            same(&format!("{what}, in parts"), &got, &want);
        } else {
            recorded.extend(under(&what, got));
        }
    }
    if !device.parted_is_fused {
        let check = device
            .recorded
            .expect("bytes recorded of the route in parts");
        check("glm5_parted", &baselines::file(&recorded));
    }
}

/// Experts that the device finds, every one of the catalog resident, the layer that guesses' among them; and experts some of which
/// stay, with which a layer starts early: the bytes of those run from routes on the host, and the device runs its experts.
fn experts_run_on_the_device_are_those_run_from_the_host<B>(device: &Device<B>)
where
    B: Runs + MoeEarly<Swiglu, Affine>,
{
    for ((dtype, format), config) in device.kinds() {
        let (what, made) = (kind((dtype, format), &config), Made::new(dtype, format));
        let backend = device.backend();
        let want = record(&fused(&backend, &config, &made));

        // Every expert of the catalog resident.
        let resident = |catalog: Arc<ExpertCatalog<Packed>>, reader| {
            Resident::load(&*backend, &reader, catalog.keys()).unwrap()
        };
        let listed = engine::<Fused, Listed, _, _>(
            Arc::clone(&backend),
            config.clone(),
            &made,
            resident(made.catalog(&config), made.reader(&config)),
        );
        same(&format!("{what}, listed"), &record(&listed), &want);

        // The device finds every layer's experts, the active layer that guesses' too: a batch is submitted after each layer of them,
        // and no route comes to the host.
        let (cuts, lands) = listed.cuts(made::shape(1));
        let routed = LAYERS - 1 + usize::from(config.guessing);
        assert_eq!(cuts.len(), routed, "{what}");
        assert!(
            cuts.iter().all(|cut| matches!(cut, Cut::Submit(_))),
            "{what}"
        );
        assert!(lands.is_empty(), "{what}");

        // Experts below the fourth stay, and layers start early with them.
        let keeping = || made.keeping(Arc::clone(&backend), &config, 3, SLOTS);
        let early =
            engine::<Fused, Early, _, _>(Arc::clone(&backend), config.clone(), &made, keeping());
        same(&format!("{what}, early"), &record(&early), &want);
        let on_host =
            engine::<Fused, OnHost, _, _>(Arc::clone(&backend), config.clone(), &made, keeping());
        assert!(
            segments(&early) > segments(&on_host),
            "{what}: no layer started early"
        );
    }
}

/// How many batches a prompt and three decoded tokens commit, each guessing the token after it where the model guesses.
fn segments<B: Runs, A: Decoded<B, Config: Waiting>>(engine: &Engine<B, A>) -> usize {
    let t = made::tokens(21);
    let mut sequence: Seq<B> = engine.start();
    let mut segments = 0;
    for (piece, next) in [
        (&t[..17], None),
        (&t[17..18], Some(t[18])),
        (&t[18..19], Some(t[19])),
        (&t[19..20], Some(t[20])),
    ] {
        let ran = if engine.config().guessing {
            engine.guess(&mut sequence, piece, piece.len(), next)
        } else {
            let tokens = &[piece][..];
            engine.step(
                made::shape(piece.len()),
                &mut [&mut sequence],
                tokens,
                &[piece.len()],
            )
        };
        segments += ran.unwrap().segments;
    }
    segments
}

/// What a model keeps over its steps ([`record`]), or why its first step, a prompt, failed: guessing the token after it where the
/// model guesses.
fn outcome<B: Runs, A: Decoded<B, Config: Waiting>>(engine: &Engine<B, A>) -> Result<Named> {
    let t = made::tokens(24);
    let mut sequence = engine.start();
    if engine.config().guessing {
        engine.guess(&mut sequence, &t[..9], 9, None)?;
    } else {
        engine.run(made::shape(9), &mut sequence, &t[..9])?;
    }
    Ok(record(engine))
}

/// Of a single pick, which the native profile divides by its weight and replays don't, by either route: the bytes recorded, or where
/// none are, the route in parts gives the fused route's. Where the backend refuses a fused single pick, the fused route is refused as
/// unsupported; elsewhere it runs.
fn a_single_pick_keeps_its_bytes<B: Runs>(device: &Device<B>) {
    let mut recorded = Named::new();
    for &profile in device.profiles {
        for guessing in [false, true] {
            let mut config = settings(DType::BF16, profile, guessing);
            config.router.top = 1;
            let form = (DType::BF16, Format::FourBit);
            let (what, made) = (kind(form, &config), Made::new(form.0, form.1));
            let backend = device.backend();

            let parted = outcome(&parted(&backend, &config, &made)).unwrap();
            let fused = outcome(&fused(&backend, &config, &made));
            let fused = if device.refuses_one_fused.contains(&profile) {
                let Err(error) = fused else {
                    panic!("{what}, fused: not refused");
                };
                assert!((device.refusal)(&error), "{what}, fused: {error}");
                None
            } else {
                Some(fused.unwrap())
            };

            match (device.recorded, fused) {
                (Some(_), fused) => {
                    recorded.extend(under(&format!("{what}, in parts"), parted));
                    recorded.extend(
                        fused
                            .into_iter()
                            .flat_map(|f| under(&format!("{what}, fused"), f)),
                    );
                }
                (None, Some(fused)) => same(&format!("{what}, in parts"), &parted, &fused),
                (None, None) => unreachable!("{what}: in parts, held to nothing"),
            }
        }
    }
    if let Some(check) = device.recorded {
        check("glm5_one_pick", &baselines::file(&recorded));
    }
}

/// With a layer that guesses of a dense layer, and without shared experts, guessing in both profiles: the bytes recorded.
fn other_layers_that_guess_keep_their_bytes<B: Runs>(device: &Device<B>) {
    let dense = |config: Config| Config {
        drafts: vec![(AttentionKind::Latent, FeedForwardKind::Dense)],
        ..config
    };
    let unshared = |config: Config| Config {
        shared_experts: 0,
        ..config
    };
    let mut recorded = Named::new();
    for (dtype, format) in [(DType::F32, Format::Dense), (DType::BF16, Format::FourBit)] {
        for &profile in device.profiles {
            let made = Made::new(dtype, format);
            for (other, config) in [
                ("dense", dense(settings(dtype, profile, true))),
                ("unshared", unshared(settings(dtype, profile, true))),
            ] {
                let what = format!("{}, {other}", kind((dtype, format), &config));
                let got = record(&fused(&device.backend(), &config, &made));
                recorded.extend(under(&what, got));
            }
        }
    }
    let check = device
        .recorded
        .expect("bytes recorded of other layers that guess");
    check("glm5_other_drafts", &baselines::file(&recorded));
}

mod cpu {
    use rheon_backend_cpu::Backend;

    use super::{Device, Native, Replay};

    fn cpu() -> Device<Backend> {
        Device {
            open: Backend::new,
            profiles: &[Replay, Native],
            refuses_one_fused: &[],
            refusal: |_| false,
            parted_is_fused: true,
            recorded: Some(on_cpu),
        }
    }

    /// Checks bytes against those recorded on the CPU under a name, which hold anywhere.
    fn on_cpu(name: &str, got: &[u8]) {
        rheon_testing::recorded!().check_tensors(&format!("{name}_cpu"), got);
    }

    rheon_testing::tests_on! {
        [] cpu(), [super]:
        the_route_in_parts_keeps_its_bytes,
        experts_run_on_the_device_are_those_run_from_the_host,
        a_single_pick_keeps_its_bytes,
        other_layers_that_guess_keep_their_bytes,
    }
}

#[cfg(target_os = "macos")]
mod metal {
    use std::assert_matches;

    use rheon_backend_metal::{Backend, ExpertError, architecture};
    use rheon_testing::cause;

    use super::{Device, Native, Replay};

    fn metal() -> Device<Backend> {
        Device {
            open: || Backend::new().unwrap(),
            profiles: &[Replay, Native],
            refuses_one_fused: &[Native],
            refusal: |error| {
                assert_matches!(cause(error), ExpertError::Normalize);
                true
            },
            parted_is_fused: false,
            recorded: Some(on_metal),
        }
    }

    /// Checks bytes against those recorded on Metal under a name, on the kind of GPU they were recorded on.
    fn on_metal(name: &str, got: &[u8]) {
        let gpu = architecture().unwrap();
        rheon_testing::recorded!().check_gpu_tensors(&gpu, &format!("{name}_metal"), got);
    }

    rheon_testing::tests_on! {
        [] metal(), [super]:
        the_route_in_parts_keeps_its_bytes,
        experts_run_on_the_device_are_those_run_from_the_host,
        a_single_pick_keeps_its_bytes,
    }
}

mod cuda {
    use rheon_backend_cuda::Backend;

    use super::{Device, Native};

    /// CUDA, in its one profile, its experts run from routes on the host.
    fn cuda() -> Device<Backend> {
        Device {
            open: || Backend::new().unwrap(),
            profiles: &[Native],
            refuses_one_fused: &[],
            refusal: |_| false,
            parted_is_fused: true,
            recorded: None,
        }
    }

    rheon_testing::tests_on! {
        [#[ignore = "needs a CUDA device"]] cuda(), [super]:
        the_route_in_parts_keeps_its_bytes,
        a_single_pick_keeps_its_bytes,
    }
}
