//! The made-up GLM-5 built of its spec against the model of its hand loader, bitwise, on each backend: in every form and profile,
//! guessing or not, its experts run from routes on the host and, where the backend can, found or started early on the device. After
//! each step, each step's logits and guesses, every state each part writes and the row that waits; with a check kept in part, and a
//! fork restored from a checkpoint that reads on otherwise. Its route fused or in parts, each against the hand model's own; a single
//! pick in both profiles, refused alike where a backend refuses it; and on the CPU, layers that guess of a dense layer and without
//! shared experts. Each model is built of its own catalog, and its experts read by it.

use std::sync::Arc;

use rheon_arch_glm5::{
    AttentionKind, Config, FeedForwardKind, Preset,
    testing::{
        Decoded, Waiting,
        steps::{
            self as made, Apart, Engine, Format, LAYERS, Made, Packed, PartedRoute, Runs, Seq,
            engine, hand_engine,
        },
    },
};
use rheon_core::{
    Cut, DType, Error, ExpertCatalog, Profile,
    Profile::{Native, Replay},
    Result,
};
use rheon_experts::Resident;
use rheon_layers::moe::{Early, Fused, Kept, Listed, Lists, MoeEarly, OnHost, Swiglu};
use rheon_quant_mlx::Affine;
use rheon_testing::baselines::{Named, Read};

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

/// Fails unless `got`, the spec's model's, is `want`, the hand model's, name by name and byte by byte.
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

/// Experts run from routes on the host, the route fused or in parts: the spec's model gives the hand model's bytes.
fn the_spec_is_the_hand_model_with_routes_on_the_host<B: Runs>(device: &Device<B>) {
    for ((dtype, format), config) in device.kinds() {
        let (what, made) = (kind((dtype, format), &config), Made::new(dtype, format));
        let backend = device.backend();
        let store = || made.on_demand(Arc::clone(&backend), &config, SLOTS);

        let fused =
            engine::<Fused, OnHost, _, _>(Arc::clone(&backend), config.clone(), &made, store());
        let hand = Engine::hand_on_demand(Arc::clone(&backend), config.clone(), &made, SLOTS);
        same(&format!("{what}, fused"), &record(&fused), &record(&hand));

        let parted = engine::<PartedRoute, OnHost, _, _>(
            Arc::clone(&backend),
            config.clone(),
            &made,
            store(),
        );
        let routed = |_: &B, _: &_, _: &_| Ok(OnHost);
        let hand_store = made.hand_on_demand(Arc::clone(&backend), &config, SLOTS);
        let hand = hand_engine::<Apart, _, _, _>(
            Arc::clone(&backend),
            config.clone(),
            &made,
            hand_store,
            routed,
        );
        same(
            &format!("{what}, in parts"),
            &record(&parted),
            &record(&hand),
        );
    }
}

/// Experts that the device finds, every one of the catalog resident, the layer that guesses' among them; and experts some of which
/// stay, with which a layer starts early: the spec's model gives the hand model's bytes, and runs its experts on the device.
fn the_spec_is_the_hand_model_with_routes_on_the_device<B>(device: &Device<B>)
where
    B: Runs + MoeEarly<Swiglu, Affine>,
{
    for ((dtype, format), config) in device.kinds() {
        let (what, made) = (kind((dtype, format), &config), Made::new(dtype, format));
        let backend = device.backend();

        // Every expert of each catalog resident, read by that catalog: the spec's of its own.
        let resident = |catalog: Arc<ExpertCatalog<Packed>>, reader| {
            Resident::load(&*backend, &reader, catalog.keys()).unwrap()
        };
        let listed = engine::<Fused, Listed, _, _>(
            Arc::clone(&backend),
            config.clone(),
            &made,
            resident(made.catalog(&config), made.reader(&config)),
        );
        let store = resident(made.hand_catalog(&config), made.hand_reader(&config));
        let hand = hand_engine::<Preset<Affine>, _, _, _>(
            Arc::clone(&backend),
            config.clone(),
            &made,
            store,
            Lists::new,
        );
        same(&format!("{what}, listed"), &record(&listed), &record(&hand));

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
        let hand_keeping = made.hand_keeping(Arc::clone(&backend), &config, 3, SLOTS);
        let hand = hand_engine::<Preset<Affine>, _, _, _>(
            Arc::clone(&backend),
            config.clone(),
            &made,
            hand_keeping,
            Kept::new,
        );
        same(&format!("{what}, early"), &record(&early), &record(&hand));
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

/// Of a single pick, which the native profile divides by its weight and replays don't, the route fused or in parts: the spec's
/// model gives the hand model's bytes; where the backend refuses a fused single pick, both refuse it as unsupported.
fn a_single_pick_is_the_hand_models<B: Runs>(device: &Device<B>) {
    for &profile in device.profiles {
        for guessing in [false, true] {
            let mut config = settings(DType::BF16, profile, guessing);
            config.router.top = 1;
            let form = (DType::BF16, Format::FourBit);
            let (what, made) = (kind(form, &config), Made::new(form.0, form.1));
            let backend = device.backend();

            let fused = engine::<Fused, OnHost, _, _>(
                Arc::clone(&backend),
                config.clone(),
                &made,
                made.on_demand(Arc::clone(&backend), &config, SLOTS),
            );
            let hand = Engine::hand_on_demand(Arc::clone(&backend), config.clone(), &made, SLOTS);
            let (got, want) = (outcome(&fused), outcome(&hand));
            if device.refuses_one_fused.contains(&profile) {
                for refused in [got, want] {
                    let Err(error) = refused else {
                        panic!("{what}, fused: not refused");
                    };
                    assert!((device.refusal)(&error), "{what}, fused: {error}");
                }
            } else {
                same(&format!("{what}, fused"), &got.unwrap(), &want.unwrap());
            }

            let parted = engine::<PartedRoute, OnHost, _, _>(
                Arc::clone(&backend),
                config.clone(),
                &made,
                made.on_demand(Arc::clone(&backend), &config, SLOTS),
            );
            let routed = |_: &B, _: &_, _: &_| Ok(OnHost);
            let hand = hand_engine::<Apart, _, _, _>(
                Arc::clone(&backend),
                config.clone(),
                &made,
                made.hand_on_demand(Arc::clone(&backend), &config, SLOTS),
                routed,
            );
            let (got, want) = (outcome(&parted).unwrap(), outcome(&hand).unwrap());
            same(&format!("{what}, in parts"), &got, &want);
        }
    }
}

/// With a layer that guesses of a dense layer, and without shared experts, guessing in both profiles: the spec's model gives the
/// hand model's bytes.
fn other_layers_that_guess_are_the_hand_models<B: Runs>(device: &Device<B>) {
    let dense = |config: Config| Config {
        drafts: vec![(AttentionKind::Latent, FeedForwardKind::Dense)],
        ..config
    };
    let unshared = |config: Config| Config {
        shared_experts: 0,
        ..config
    };
    for (dtype, format) in [(DType::F32, Format::Dense), (DType::BF16, Format::FourBit)] {
        for &profile in device.profiles {
            let made = Made::new(dtype, format);
            for (other, config) in [
                ("dense", dense(settings(dtype, profile, true))),
                ("unshared", unshared(settings(dtype, profile, true))),
            ] {
                let what = format!("{}, {other}", kind((dtype, format), &config));
                let backend = device.backend();
                let store = made.on_demand(Arc::clone(&backend), &config, SLOTS);
                let spec = engine::<Fused, OnHost, _, _>(
                    Arc::clone(&backend),
                    config.clone(),
                    &made,
                    store,
                );
                let hand = Engine::hand_on_demand(Arc::clone(&backend), config, &made, SLOTS);
                same(&what, &record(&spec), &record(&hand));
            }
        }
    }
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
        }
    }

    rheon_testing::tests_on! {
        [] cpu(), [super]:
        the_spec_is_the_hand_model_with_routes_on_the_host,
        the_spec_is_the_hand_model_with_routes_on_the_device,
        a_single_pick_is_the_hand_models,
        other_layers_that_guess_are_the_hand_models,
    }
}

#[cfg(target_os = "macos")]
mod metal {
    use std::assert_matches;

    use rheon_backend_metal::{Backend, ExpertError};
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
        }
    }

    rheon_testing::tests_on! {
        [] metal(), [super]:
        the_spec_is_the_hand_model_with_routes_on_the_host,
        the_spec_is_the_hand_model_with_routes_on_the_device,
        a_single_pick_is_the_hand_models,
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
        }
    }

    rheon_testing::tests_on! {
        [#[ignore = "needs a CUDA device"]] cuda(), [super]:
        the_spec_is_the_hand_model_with_routes_on_the_host,
        a_single_pick_is_the_hand_models,
    }
}
