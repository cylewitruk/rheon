//! GLM-5 through the builder on the CPU: experts loaded first, and those that stay, change no byte; and, two ranks in one process, a
//! routing rank that fails once it has linked, for a folder of experts it doesn't read or for text files that end at other ids than
//! its engine, lets the other rank go; and three and four ranks that hold parts of its experts, or two devices of one host that share
//! them, give one rank's bytes. Given its config in code, it holds to the tensors it reads, and ends as its folder's files say of a
//! config that is theirs.

#![cfg(unix)]

use std::{
    collections::BTreeMap,
    fs,
    path::Path,
    sync::{Arc, atomic::Ordering},
    thread,
};

use rheon::{
    Completion as _, Engine, ExpertCatalog, ExpertKey, ExpertStore as _, Experts, Priority, Result,
    builder::{
        BuildError, BuildResult, ExpertPool, LinkedExperts, LocalExperts, ModelError, Ready,
        Served, ServedExperts, TextError,
        guesser::Lookahead,
        placement::{AssignExperts, CannotRun, HelperShare, Owners, Target},
        provider::{OwnDevice, ProviderError},
        store::{EqualSlots, OnDemand},
    },
    cluster::Host,
    cpu::{Backend, Cpu},
    decoder::spec::Difference,
    family::{ConfigSource, Model as _, Tensors, cataloged},
    quant_mlx::Affine,
    records::RecordError,
    safetensors::{Checkpoint, Safetensors, write},
    settings::{Layers, Settings},
    testing::{
        Seen, Watched, cores,
        given::{Configs, holds_given_config, sourced, stepped, without_config},
        let_go, picks, rejection, slots, worker,
    },
    transport::inproc,
};
use rheon_arch_glm5::{
    Config,
    family::{Glm5, REFERENCE, stored},
    testing::{
        TEXT_FILES, folder as glm5_folder, guessing_folder, lacks, text_folder as glm5_text_folder,
    },
};
use rheon_testing::{cause, fixtures, folder::Folder};

/// Slots for every expert.
const EVERY: u32 = 15;

/// Guesses ahead as the reference's tuning says.
pub fn reference_guesses() -> Lookahead {
    Lookahead::ahead([8, 6, 4, 2])
}

/// What a store loads first and holds is every routed model's to say: GLM-5's routes land all the same, over experts that are there.
#[test]
fn experts_loaded_first_or_held_for_good_change_no_byte() {
    let glm5 = glm5_folder();
    let tensors = Checkpoint::read(&glm5.0).unwrap();
    let run = |store: EqualSlots| {
        let mut ready = Engine::for_model::<Glm5>()
            .with_tensors(Tensors::new(&glm5.0, &tensors).stored_as::<Affine>())
            .on(&cores())
            .with_settings(given_settings(&[]))
            .with_experts(|experts| experts.cached_in(store).guessed_by(reference_guesses()))
            .build()
            .unwrap();
        let guesses = ready.guessed().is_some();
        let [lands, _] = ready.landings().unwrap();
        let got = picks(ready.engine(), &[1, 7, 3, 2, 8, 4], 8);
        ready.finish(Ok(())).unwrap();
        (got, guesses, lands)
    };
    let first = || slots(EVERY).loaded_by(OnDemand::new().with_preload());
    let (want, guesses, lands) = run(slots(EVERY));
    assert!(guesses && lands > 0);
    let (preloaded, ..) = run(first());
    assert_eq!(preloaded, want);
    let stay = run(first().with_experts_staying());
    assert_eq!(stay, (want, false, lands));
}

/// Runs a rank that serves experts from the folder `helper`, and a routing rank of `lead`, reading its text files from `text` if
/// given, that fails: it has linked first, tells the other rank to stop, then closes the link. Why
/// it failed.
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
                ServedExperts::of_model::<Glm5>(
                    Tensors::new(helper, &tensors).stored_as::<Affine>(),
                )
                .cached_in(slots(EVERY)),
            )
            .with_settings(given_settings(&[]))
            .run_over(answers)
        });
        let link = Watched(asks, Arc::clone(&seen));
        let builder = Engine::for_model::<Glm5>()
            .with_tensors(lead.clone().stored_as::<Affine>())
            .on(&cores())
            .with_settings(given_settings(&[]))
            .with_experts(|experts| {
                experts
                    .cached_in(slots(EVERY))
                    .guessed_by(reference_guesses())
            });
        let routing = match text {
            Some(text) => (builder
                .with_text_from(text)
                .with_experts(|experts| {
                    experts.provided_by(LinkedExperts::over(link).placed_by(HelperShare::of(0.5)))
                })
                .build())
            .map(drop),
            None => builder
                .with_experts(|experts| {
                    experts.provided_by(LinkedExperts::over(link).placed_by(HelperShare::of(0.5)))
                })
                .build()
                .map(drop),
        };
        (routing, serving.join().unwrap())
    });
    let flags = [&seen.made, &seen.stopped, &seen.closed].map(|flag| flag.load(Ordering::Relaxed));
    assert_eq!(flags, [true; 3]);
    let_go(served);
    got.unwrap_err()
}

/// A folder of experts that GLM-5 doesn't read is refused once the routing rank has linked.
#[test]
fn a_routing_rank_refusing_its_folder_lets_the_other_go() {
    let glm5 = glm5_folder();
    let tensors = Checkpoint::read(&glm5.0).unwrap();
    let lead = Tensors::new(&glm5.0, &tensors).experts_from(&glm5.0, &tensors);
    // Its folder has no layer that guesses, which both ranks validate before they read it.
    let got = fails_after_linking(&glm5.0, &lead, None);
    std::assert_matches!(cause(&got), ModelError::ExpertFolder("glm5"));
}

/// A routing rank whose text files end at other ids than its engine fails once it has loaded its model, and lets the other go.
#[test]
fn a_routing_rank_whose_ends_differ_lets_the_other_go() {
    let fixtures = fixtures!().path("text");
    let glm5 = glm5_text_folder(&fixtures, &TEXT_FILES);
    let text = glm5_text_folder(&fixtures, &TEXT_FILES);
    // `<|endoftext|>` alone, where the folder's generation settings end at three.
    fs::write(
        text.0.join("generation_config.json"),
        r#"{"eos_token_id": [259]}"#,
    )
    .unwrap();
    let tensors = Checkpoint::read(&glm5.0).unwrap();
    let lead = Tensors::new(&glm5.0, &tensors);
    let got = fails_after_linking(&glm5.0, &lead, Some(&text.0));
    std::assert_matches!(got, BuildError::Text(TextError::Ends { .. }));
}

/// GLM-5's folder, whose model has a layer that guesses further ahead, without the tensors that `lacks` names.
fn part(lacks: impl Fn(&str) -> bool) -> Folder {
    let folder = guessing_folder();
    let path = folder.0.join("model.safetensors");
    let file = Safetensors::read(&path).unwrap();
    let kept = file.names().filter(|name| !lacks(name));
    let kept = kept.map(|name| (name, file.get(name).unwrap()));
    fs::write(&path, write(kept, &BTreeMap::new()).unwrap()).unwrap();
    folder
}

/// What a routing rank of `lead` says that serving ranks of `helpers` run experts for, each rank guessing tokens if `drafts`, and what
/// each of these did, or why each failed. Alone if there are none.
fn ranks(
    lead: &Path,
    helpers: &[&Path],
    drafts: bool,
) -> (BuildResult<Vec<u8>>, Vec<BuildResult<Served>>) {
    let drafts = format!("model.drafts={drafts}");
    let settings = || given_settings(&[&drafts]);
    let tensors = Checkpoint::read(lead).unwrap();
    let routing = || {
        Engine::for_model::<Glm5>()
            .with_tensors(Tensors::new(lead, &tensors).stored_as::<Affine>())
            .on(&cores())
            .with_settings(settings())
            .with_experts(|experts| {
                experts
                    .cached_in(slots(EVERY))
                    .guessed_by(reference_guesses())
            })
    };
    let prompt = [1, 7, 3, 2, 8, 4];
    if helpers.is_empty() {
        let got = routing().build().and_then(|mut ready| {
            let got = picks(ready.engine(), &prompt, 8);
            ready.finish(Ok(got)).map_err(Into::into)
        });
        return (got, Vec::new());
    }
    let (asks, answers): (Vec<_>, Vec<_>) = helpers.iter().map(|_| inproc::link()).unzip();
    thread::scope(|scope| {
        let serving: Vec<_> = (helpers.iter().zip(answers))
            .map(|(dir, link)| {
                scope.spawn(move || {
                    let tensors = Checkpoint::read(dir).unwrap();
                    worker(
                        &cores(),
                        ServedExperts::of_model::<Glm5>(
                            Tensors::new(dir, &tensors).stored_as::<Affine>(),
                        )
                        .cached_in(slots(EVERY))
                        .guessed_by(reference_guesses()),
                    )
                    .with_settings(settings())
                    .run_over(link)
                })
            })
            .collect();
        let got = routing()
            .with_experts(|experts| {
                experts.provided_by(LinkedExperts::over(asks).placed_by(HelperShare::of(0.3)))
            })
            .build();
        let got = got.and_then(|mut ready| {
            let got = picks(ready.engine(), &prompt, 8);
            ready.finish(Ok(got)).map_err(Into::into)
        });
        let served = serving.into_iter().map(|rank| rank.join().unwrap());
        (got, served.collect())
    })
}

/// Three and four ranks of which none holds every expert give one rank's bytes. The layer that guesses, which a checkpoint may lack, is
/// there if the ranks have all of it between them, whoever has its first expert; or if none has it, isn't; and a part of it is refused.
#[test]
fn ranks_that_hold_parts_are_one_and_have_the_extra_layer_between_them() {
    let whole = part(|_| false);
    let (want, _) = ranks(&whole.0, &[], true);
    let want = want.unwrap();
    // The routing rank has the extra layer's other weights, and one of its experts, not the first.
    let lead = part(|name| lacks(name, 1, &[0, 4]) || lacks(name, 2, &[]) || lacks(name, 3, &[2]));
    let first = part(|name| lacks(name, 1, &[1, 2, 3]) || lacks(name, 3, &[0, 1]));
    let second =
        part(|name| lacks(name, 1, &[]) || lacks(name, 2, &[0, 3]) || lacks(name, 3, &[3, 4]));
    for helpers in [
        &[&first, &second][..],
        &[&second, &first],
        &[&first, &whole, &second],
    ] {
        let dirs: Vec<&Path> = helpers.iter().map(|folder| &*folder.0).collect();
        for drafts in [true, false] {
            let (got, served) = ranks(&lead.0, &dirs, drafts);
            assert_eq!(got.unwrap(), want, "{drafts}");
            let served: Vec<Served> = served.into_iter().map(Result::unwrap).collect();
            assert!(served[0].answered > 0);
            let mut guessed = served.iter().filter_map(|served| served.guessed);
            assert!(guessed.any(|[all, _]| all > 0));
            // The extra layer's experts run on the others only if it guesses.
            let mut layers = served.iter().flat_map(|served| &served.layers);
            assert_eq!(layers.any(|(layer, ..)| *layer == 3), drafts);
        }
    }
    // Nobody has the extra layer: the model runs without.
    let without = |held: &'static [usize]| {
        part(move |name| name.contains("layers.3.") || lacks(name, 1, held))
    };
    let [lead, first, second] = [without(&[0]), without(&[1, 2]), without(&[2, 3, 4])];
    let (got, _) = ranks(&lead.0, &[&first.0, &second.0], false);
    assert_eq!(got.unwrap(), want);
    // One expert of it isn't anywhere.
    let some = part(|name| lacks(name, 3, &[1, 2, 4]));
    let (got, served) = ranks(&some.0, &[&lead.0, &some.0], false);
    std::assert_matches!(
        cause(&got.unwrap_err()),
        RecordError::Gap {
            layer: 3,
            expert: 0,
            ..
        }
    );
    for served in served {
        let_go(served);
    }
}

/// The store of a folder that has some of the experts has those, each loaded whole; whoever needs every one of them still refuses it.
#[test]
fn a_store_of_part_of_the_experts_has_those() {
    let held = [1, 2, 3];
    let folder = part(|name| lacks(name, 1, &held) || lacks(name, 3, &[]));
    let checkpoint = Checkpoint::read(&folder.0).unwrap();
    let tensors = Tensors::new(&folder.0, &checkpoint).stored_as::<Affine>();
    let options = <Glm5>::options(&mut given_settings(&["model.drafts=true"])).unwrap();

    let backend = Arc::new(Backend);
    let stored = stored(backend, &tensors, &options, slots(EVERY)).unwrap();

    let keys: Vec<ExpertKey> = stored.catalog.keys().collect();
    let of = |layer: u16| keys.iter().filter(move |key| key.layer == layer);
    assert!(of(1).map(|key| usize::from(key.expert)).eq(held));
    assert_eq!(of(3).count(), 0);
    for key in &keys {
        let request = stored
            .store
            .request(key.layer, &[key.expert], Priority::Demand);
        request.unwrap()[0].loaded().wait_host().unwrap();
    }

    let whole = cataloged::<Glm5, Affine, _>(&tensors, &options);
    std::assert_matches!(
        cause(&whole.err().unwrap()),
        RecordError::Gap { layer: 1, .. }
    );
}

/// Two devices of one host that share its experts, the extra layer's among them where it guesses, give one device's bytes.
#[test]
fn devices_of_one_host_that_share_experts_give_one_devices_bytes() {
    let folder = guessing_folder();
    let tensors = Checkpoint::read(&folder.0).unwrap();
    let desk = Host::local("desk");
    let [gpu, beside] = ["gpu", "cores"].map(|name| desk.device(name).driven_by(Cpu).host_memory());
    let builder = |changes: &[&str]| {
        Engine::for_model::<Glm5>()
            .with_tensors(Tensors::new(&folder.0, &tensors).stored_as::<Affine>())
            .on(&gpu)
            .with_settings(given_settings(changes))
            .with_experts(|experts| {
                experts
                    .cached_in(slots(EVERY))
                    .guessed_by(reference_guesses())
            })
    };
    let prompt = [1, 7, 3, 2, 8, 4];

    let mut alone = builder(&[]).build().unwrap();
    let want = picks(alone.engine(), &prompt, 8);
    alone.finish(Ok(())).unwrap();

    for drafts in ["model.drafts=true", "model.drafts=false"] {
        for share in [0.5, 1.0] {
            let mut shared = builder(&[drafts])
                .with_experts(|experts| {
                    let beside = LocalExperts::on(&beside)
                        .cached_in(slots(EVERY))
                        .guessed_by(reference_guesses());
                    let pool = ExpertPool::over(OwnDevice).and(beside);
                    experts.provided_by(pool.placed_by(HelperShare::of(share)))
                })
                .build()
                .unwrap();
            let got = picks(shared.engine(), &prompt, 8);
            let ((), report) = Ready::finish(shared, Ok(())).unwrap();

            assert_eq!(got, want, "{drafts} {share}");
            let beside = &report["exchanges"]["desk.cores"];
            assert!(beside["answered"].as_u64().unwrap() > 0, "{drafts} {share}");
            assert!(
                beside["guessed_new"][0].as_u64().unwrap() > 0,
                "{drafts} {share}"
            );
        }
    }
}

/// Has a pool's second target run the layer that guesses, and the first all else.
struct ExtraBeside;

impl AssignExperts for ExtraBeside {
    fn assign<X: Experts>(self, catalog: &ExpertCatalog<X>, _: &[Target<'_>]) -> Result<Owners> {
        let layers = catalog.layers();
        Ok(layers
            .map(|(layer, experts)| (layer, vec![u16::from(layer == 3); experts.count()]))
            .collect())
    }
}

/// No rows are counted for a device whose experts are only described, as those of a layer that guesses are where the model doesn't: it
/// takes its store alone.
#[test]
fn experts_that_a_model_does_not_run_are_sent_no_rows() {
    let folder = guessing_folder();
    let tensors = Checkpoint::read(&folder.0).unwrap();
    // Bytes that the device beside the model's takes with `slots` slots, more than its host has.
    let takes = |drafts: bool, room: u32| {
        let desk = Host::local("desk").memory_gib(1);
        let [gpu, beside] =
            ["gpu", "cores"].map(|name| desk.device(name).driven_by(Cpu).host_memory());
        let drafts = format!("model.drafts={drafts}");
        let built = Engine::for_model::<Glm5>()
            .with_tensors(Tensors::new(&folder.0, &tensors).stored_as::<Affine>())
            .on(&gpu)
            .with_settings(given_settings(&[&drafts]))
            .with_experts(|experts| {
                let beside = LocalExperts::on(&beside).cached_in(slots(room));
                let pool = ExpertPool::over(OwnDevice).and(beside);
                (experts.cached_in(slots(EVERY))).provided_by(pool.placed_by(ExtraBeside))
            })
            .build();
        let refused = built.map(drop).unwrap_err();
        let ProviderError::Memory { of, .. } = cause(&refused) else {
            panic!("{refused}");
        };
        let (_, bytes) = of.rsplit_once("desk.cores ").unwrap();
        bytes.parse::<u64>().unwrap()
    };

    let room = 1 << 24;
    assert_eq!(takes(false, 2 * room), 2 * takes(false, room));
    assert!(takes(true, room) > takes(false, room));
}

/// Experts that a model only describes need a device that holds them, and no slots there: only a layer that runs is held to those.
#[test]
fn experts_that_a_model_does_not_run_take_no_slots() {
    let folder = guessing_folder();
    let tensors = Checkpoint::read(&folder.0).unwrap();
    let desk = Host::local("desk");
    let [gpu, beside] = ["gpu", "cores"].map(|name| desk.device(name).driven_by(Cpu).host_memory());
    let build = |drafts| {
        Engine::for_model::<Glm5>()
            .with_tensors(Tensors::new(&folder.0, &tensors).stored_as::<Affine>())
            .on(&gpu)
            .with_settings(given_settings(&[drafts]))
            .with_experts(|experts| {
                let beside = LocalExperts::on(&beside).cached_in(slots(1));
                let pool = ExpertPool::over(OwnDevice).and(beside);
                (experts.cached_in(slots(EVERY))).provided_by(pool.placed_by(ExtraBeside))
            })
            .build()
    };

    build("model.drafts=false").unwrap().finish(Ok(())).unwrap();
    let refused = build("model.drafts=true").map(drop).unwrap_err();
    std::assert_matches!(
        cause(&refused),
        ProviderError::CannotRun {
            target,
            source: CannotRun::Slots { layer: 3, target: 1, slots: 1, .. },
        } if target == "desk.cores"
    );
}

/// Ranks whose models round otherwise are refused once they have linked: the spec that each serves computes otherwise.
#[test]
fn ranks_of_other_profiles_are_refused() {
    let glm5 = glm5_folder();
    let tensors = Checkpoint::read(&glm5.0).unwrap();
    let (asks, answers) = inproc::link();
    let (got, served) = thread::scope(|scope| {
        let serving = scope.spawn(|| {
            worker(
                &cores(),
                ServedExperts::of_model::<Glm5>(
                    Tensors::new(&glm5.0, &tensors).stored_as::<Affine>(),
                )
                .cached_in(slots(EVERY)),
            )
            .with_settings(given_settings(&["model.profile=replay"]))
            .run_over(answers)
        });
        let routing = Engine::for_model::<Glm5>()
            .with_tensors(Tensors::new(&glm5.0, &tensors).stored_as::<Affine>())
            .on(&cores())
            .with_settings(given_settings(&["model.profile=native"]))
            .with_experts(|experts| {
                experts
                    .cached_in(slots(EVERY))
                    .guessed_by(reference_guesses())
            })
            .with_experts(|experts| {
                experts.provided_by(LinkedExperts::over(asks).placed_by(HelperShare::of(0.5)))
            })
            .build()
            .map(drop);
        (routing, serving.join().unwrap())
    });
    // Ranks compare their specs before the settings they share: the profile is told apart there.
    let refused = rejection((got, served));
    std::assert_matches!(cause(&refused), Difference { path, .. } if path == "routes.route.settings.weigh.settings.normalize");
}

/// The reference's tuning, none of its layers guessing, and each of `changes`.
fn given_settings(changes: &[&str]) -> Settings {
    let layers = (["model.drafts=false"].iter().chain(changes))
        .fold(Layers::new().toml(REFERENCE), |layers, change| {
            layers.change(change).unwrap()
        });
    layers.settings().unwrap()
}

/// GLM-5 of `dir` alone, with the settings of `changes`, its config taken as `source` says: what it scores and keeps of `prompt`, and
/// apart, what it picks after it.
fn given(
    dir: &Path,
    changes: &[&str],
    prompt: &[u32],
    source: ConfigSource<Config>,
) -> BuildResult<(Vec<u8>, Vec<u8>)> {
    let tensors = Checkpoint::read(dir)?;
    let builder = Engine::for_model::<Glm5>()
        .with_tensors(Tensors::new(dir, &tensors).stored_as::<Affine>())
        .on(&cores())
        .with_settings(given_settings(changes))
        .with_experts(|experts| {
            experts
                .cached_in(slots(EVERY))
                .guessed_by(reference_guesses())
        });
    let mut ready = sourced(builder, source).build()?;
    let model = ready.engine().model();
    let kept = stepped(
        &Backend::new(),
        (model, model.config()),
        model.state()?,
        prompt,
    );
    let picked = picks(ready.engine(), prompt, 8);
    ready.finish(Ok((kept, picked))).map_err(Into::into)
}

/// The config that the folder `dir`'s `config.json` reads as.
fn read(dir: &Path) -> Config {
    serde_json::from_str(&fs::read_to_string(dir.join("config.json")).unwrap()).unwrap()
}

/// A prompt longer than a step that keeps each row's arithmetic.
const LONG: [u32; 20] = [1, 7, 3, 2, 8, 4, 6, 1, 3, 5, 9, 10, 2, 4, 6, 8, 1, 3, 5, 7];

#[test]
fn glm5_given_its_config_holds_to_the_tensors_it_reads() {
    let glm5 = glm5_folder();
    let read = read(&glm5.0);
    let configs = Configs {
        allowed: Config {
            norm_eps: 0.25,
            ..read.clone()
        },
        shape: Config {
            expert_intermediate: 4,
            ..read.clone()
        },
        tensor: "experts.0.",
        read,
    };
    holds_given_config(&glm5.0, &configs, |dir, source| {
        given(dir, &[], &LONG, source)
    });
}

#[test]
fn a_config_given_as_its_folder_reads_ends_as_the_folders_files_say() {
    let glm5 = glm5_folder();
    // Its outer end tokens, which the files' order takes, and its text model's, which its parser does.
    let path = glm5.0.join("config.json");
    let mut document: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
    document["eos_token_id"] = serde_json::json!([7]);
    document["text_config"]["eos_token_id"] = serde_json::json!([3]);
    fs::write(&path, document.to_string()).unwrap();
    let tensors = Checkpoint::read(&glm5.0).unwrap();
    let ends = |source| {
        let builder = Engine::for_model::<Glm5>()
            .with_tensors(Tensors::new(&glm5.0, &tensors).stored_as::<Affine>())
            .on(&cores())
            .with_settings(given_settings(&[]))
            .with_experts(|experts| {
                experts
                    .cached_in(slots(EVERY))
                    .guessed_by(reference_guesses())
            });
        let mut ready = sourced(builder, source).build().unwrap();
        let ends = ready.engine().ends().to_vec();
        ready.finish(Ok(ends)).unwrap()
    };
    let read = read(&glm5.0);
    assert_eq!(read.ends, [3]);
    assert_eq!(ends(ConfigSource::Read), [7]);
    assert_eq!(ends(ConfigSource::Given(read.clone())), [7]);
    assert_eq!(ends(ConfigSource::Overridden(read)), [3]);
}

#[test]
fn ranks_rounding_natively_agree_on_the_configs_they_read() {
    let glm5 = glm5_folder();
    let bare = without_config(&glm5.0);
    let (_, want) = given(&glm5.0, &[], &LONG, ConfigSource::Read).unwrap();
    let (lead, helper) = (
        Checkpoint::read(&glm5.0).unwrap(),
        Checkpoint::read(&bare.0).unwrap(),
    );
    let (asks, answers) = inproc::link();
    let read = read(&glm5.0);
    let (got, served) = thread::scope(|scope| {
        let served = scope.spawn(|| {
            let tensors = Tensors::new(&bare.0, &helper).stored_as::<Affine>();
            let experts = ServedExperts::of_model::<Glm5>(tensors)
                .cached_in(slots(EVERY))
                .guessed_by(reference_guesses())
                .with_config(read.clone());
            worker(&cores(), experts)
                .with_settings(given_settings(&[]))
                .run_over(answers)
        });
        let ready = Engine::for_model::<Glm5>()
            .with_tensors(Tensors::new(&glm5.0, &lead).stored_as::<Affine>())
            .on(&cores())
            .with_settings(given_settings(&[]))
            .with_experts(|experts| {
                experts
                    .cached_in(slots(EVERY))
                    .guessed_by(reference_guesses())
            })
            .with_experts(|experts| {
                experts.provided_by(LinkedExperts::over(asks).placed_by(HelperShare::of(0.5)))
            })
            .build();
        let got = ready.and_then(|mut ready| {
            let got = picks(ready.engine(), &LONG, 8);
            ready.finish(Ok(got)).map_err(Into::into)
        });
        (got, served.join().unwrap())
    });
    assert_eq!(got.unwrap(), want);
    assert!(served.unwrap().answered > 0);
}
