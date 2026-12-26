//! Qwen4 through the builder on the CPU: a made-up folder through it gives the bytes of its engine made by hand; two Qwen4 ranks in one
//! process, of uneven budgets and with the routing rank holding part of its experts, give one rank's; ranks that don't run the same
//! model fail, both of them, before descriptions are taken; one without experts builds from its preset. Given its config in code, each
//! holds to the tensors it reads, guesses as its options say, and a release to its sizes.

#![cfg(unix)]

use rheon::Error;
use rheon::{
    builder::{LinkedExperts, ModelError, ServedExperts},
    decoder::spec::Difference,
    testing::{cores, rejection, worker},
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
    Backend as _, DType, Drive as _, Engine, ExpertKey, Result, TensorDesc, TensorView,
    builder::{
        BuildError, BuildResult, Served,
        guesser::Lookahead,
        placement::HelperShare,
        store::{EqualSlots, Given, OnDemand},
    },
    cpu::Backend,
    decoder::spec::{InMemory, build_shared},
    experts_ssd::DiskRows,
    experts_store::{Resident, SourceReader, Stacked},
    family::{ConfigSource, Family as _, Model as _, Specced as _, Tensors},
    layers::{attn::Frequencies, base::OnDevice},
    quant_mlx::Affine,
    safetensors::{Checkpoint, Safetensors, write},
    sample::{Chooser, Limit, TokenEngine, checkpoint_ends},
    sched_single::{self, Settings as EngineSettings},
    settings::{Layers, Settings},
    testing::{
        Seen, Watched,
        given::{Configs, holds_given_config, sourced, stepped},
        let_go, picks, slots,
    },
    transport::inproc,
};
use rheon_arch_qwen4::{
    Config, DenseChoices, FeedKind, Qwen4Choices, catalog,
    family::{DENSE, Qwen4, Qwen4_35B_A3B, Qwen4Family, Qwen4Moe, TUNING},
    names, spec, stacks,
    testing::{folder as qwen4_folder, folder_of as qwen4_folder_of},
};
use rheon_testing::folder::Folder as Made;

/// The prompt every run reads.
const PROMPT: [u32; 10] = [1, 7, 3, 2, 8, 4, 6, 1, 3, 5];
/// Tokens decoded after it, at most.
const NEW: usize = 12;

/// Qwen4's tuning with each of `changes`.
fn qwen4_settings(changes: &[&str]) -> Settings {
    let layers = Layers::new().toml(TUNING);
    let layers = (changes.iter()).fold(layers, |layers, change| layers.change(change).unwrap());
    layers.settings().unwrap()
}

/// Room for `room` experts, as many as it has room for loaded first.
pub fn few(room: u32) -> EqualSlots {
    slots(room).loaded_by(OnDemand::new().with_preload())
}

/// Every expert loaded first and held for good, as the tuning has them where there is room.
pub fn held() -> EqualSlots {
    few(40).with_experts_staying()
}

/// Guesses `ahead` experts of the next layers.
fn guessing(ahead: &[usize]) -> Lookahead {
    Lookahead::ahead(ahead.iter().copied())
}

/// The engine's settings as the builder makes them of a family's `engine` section, with the ends of the checkpoint in `dir`.
fn engine_settings(dir: &Path, chunk: usize) -> EngineSettings {
    EngineSettings {
        chunk,
        picks_on_device: false,
        points: 8,
        ends: checkpoint_ends(dir).unwrap(),
    }
}

/// The made-up Qwen4 made by hand: every expert resident, its tables in memory, on one rank with no pass.
fn qwen4_by_hand(dir: &Path, tensors: &Checkpoint<Vec<u8>>) -> Vec<u8> {
    let mut config: Config =
        serde_json::from_str(&fs::read_to_string(dir.join("config.json")).unwrap()).unwrap();
    config.guessing = true;
    let tensors = Stacked {
        source: tensors,
        stacks: stacks(),
    };
    let format = Affine {
        default: None,
        overrides: BTreeMap::new(),
    };
    let backend = Arc::new(Backend::new());
    let catalog = Arc::new(catalog(&config, &format, &tensors).unwrap());
    let FeedKind::Experts { experts, .. } = config.feed else {
        panic!("experts")
    };
    let layers = config.layers.len() + 1;
    let keys = (0..layers).flat_map(|layer| {
        (0..experts).map(move |expert| ExpertKey {
            layer: u16::try_from(layer).unwrap(),
            expert: u16::try_from(expert).unwrap(),
        })
    });
    let reader = SourceReader::new(Arc::clone(&catalog), &tensors);
    let store = Resident::load(&*backend, &reader, keys).unwrap();
    let home = names::<Affine>(&tensors).unwrap();
    let resolved = spec::<Qwen4Choices>(&config, home)
        .unwrap()
        .resolve()
        .unwrap();
    let resolved = Arc::new(resolved.typed(&format, &tensors).unwrap());
    let in_memory = None::<&fn(&[String]) -> Result<DiskRows>>;
    let held = (catalog, store);
    let model = build_shared(
        resolved,
        Arc::clone(&backend),
        &format,
        &tensors,
        held,
        &in_memory,
    )
    .unwrap();
    let (config, state) = (model.config().clone(), model.state().unwrap());
    let queue = backend.new_queue().unwrap();
    let settings = engine_settings(dir, 512);
    let mut engine =
        sched_single::Engine::new(backend, model, config, state, queue, (), settings, ())
            .unwrap()
            .choosing(Some(OnDevice));
    picks(&mut engine, &PROMPT, NEW)
}

/// Qwen4 through the builder alone, its experts in `store` and guessed `ahead`.
fn qwen4_alone(
    dir: &Path,
    tensors: &Checkpoint<Vec<u8>>,
    (store, ahead): (EqualSlots, &[usize]),
) -> Vec<u8> {
    let mut ready = Engine::for_model::<Qwen4Moe>()
        .with_tensors(Tensors::new(dir, tensors).stored_as::<Affine>())
        .on(&cores())
        .with_settings(qwen4_settings(&[]))
        .with_experts(|experts| experts.cached_in(store).guessed_by(guessing(ahead)))
        .build()
        .unwrap();
    let got = picks(ready.engine(), &PROMPT, NEW);
    ready.finish(Ok(())).unwrap();
    got
}

#[test]
fn a_qwen4_through_the_builder_is_the_qwen4_made_by_hand() {
    let made = qwen4_folder();
    let tensors = Checkpoint::read(&made.0).unwrap();
    let want = qwen4_by_hand(&made.0, &tensors);
    assert!(want.len() > 4 * 40, "{} bytes", want.len());
    // Every expert held, then room for a few that land, guessed ahead; its tables read from disk.
    for (store, ahead) in [(held(), &[][..]), (few(12), &[4, 2])] {
        let said = format!("{store:?} {ahead:?}");
        let got = qwen4_alone(&made.0, &tensors, (store, ahead));
        assert_eq!(got, want, "{said}");
    }
}

/// The store of a rank, and how many experts it guesses of each of the next layers.
type Keeps<'a> = (EqualSlots, &'a [usize]);

/// Runs the rank that routes over `lead`'s folder and a rank that serves over `helper`'s, each with its store, in one process, the other
/// running `share` of the experts: the routing rank's picks, and what the serving rank did, or why each failed.
fn two_ranks(
    (lead, lead_keeps): (&Path, Keeps<'_>),
    (helper, helper_keeps): (&Path, Keeps<'_>),
    share: f64,
) -> (BuildResult<Vec<u8>>, BuildResult<Served>) {
    two_ranks_reading((lead, None, lead_keeps), (helper, helper_keeps), share)
}

/// As [`two_ranks`], the routing rank reading its experts from `experts` if given.
fn two_ranks_reading(
    (lead, experts, (lead_store, lead_ahead)): (&Path, Option<&Path>, Keeps<'_>),
    (helper, (helper_store, helper_ahead)): (&Path, Keeps<'_>),
    share: f64,
) -> (BuildResult<Vec<u8>>, BuildResult<Served>) {
    let (requester, server) = inproc::link();
    let (lead_tensors, helper_tensors) = (
        Checkpoint::read(lead).unwrap(),
        Checkpoint::read(helper).unwrap(),
    );
    let lead_folder = Tensors::new(lead, lead_tensors);
    let lead_folder = match experts {
        Some(dir) => lead_folder.experts_from(dir, Checkpoint::read(dir).unwrap()),
        None => lead_folder,
    };
    thread::scope(|scope| {
        let serving = scope.spawn(|| {
            worker(
                &cores(),
                ServedExperts::of_model::<Qwen4Moe>(
                    Tensors::new(helper, &helper_tensors).stored_as::<Affine>(),
                )
                .cached_in(helper_store)
                .guessed_by(guessing(helper_ahead)),
            )
            .with_settings(qwen4_settings(&[]))
            .run_over(server)
        });
        let routing = Engine::for_model::<Qwen4Moe>()
            .with_tensors(lead_folder.stored_as::<Affine>())
            .on(&cores())
            .with_settings(qwen4_settings(&[]))
            .with_experts(|experts| {
                let share = HelperShare::of(share);
                (experts
                    .cached_in(lead_store)
                    .guessed_by(guessing(lead_ahead)))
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
fn two_qwen4_ranks_in_one_process_are_one() {
    let made = qwen4_folder();
    let tensors = Checkpoint::read(&made.0).unwrap();
    let want = qwen4_alone(&made.0, &tensors, (held(), &[]));
    // Even budgets, then uneven ones, the serving rank's too small to hold what it runs.
    for helper in [held(), few(12)] {
        let said = format!("{helper:?}");
        let (got, served) = two_ranks((&made.0, (held(), &[])), (&made.0, (helper, &[])), 0.5);
        assert_eq!(got.unwrap(), want, "{said}");
        // It stopped once the routing rank did, having answered its requests.
        assert!(served.unwrap().answered > 0, "{said}");
    }
}

#[test]
fn a_routing_rank_holding_part_of_its_experts_takes_the_rest_from_the_other() {
    let made = qwen4_folder();
    let tensors = Checkpoint::read(&made.0).unwrap();
    let want = qwen4_alone(&made.0, &tensors, (held(), &[]));
    // Layer 0's first four experts aren't on the routing rank's disks.
    let lacks =
        |name: &str| (0..4).any(|e| name.starts_with(&format!("model.layers.0.mlp.experts.{e}.")));
    let part = qwen4_folder_of("moe", lacks);
    let (got, served) = two_ranks((&part.0, (held(), &[])), (&made.0, (held(), &[])), 0.0);
    assert_eq!(got.unwrap(), want);
    assert!(served.unwrap().answered > 0);
}

#[test]
fn ranks_that_dont_run_the_same_model_both_fail() {
    let made = qwen4_folder();
    // Another model: its norms' epsilon differs.
    let other = qwen4_folder();
    let path = other.0.join("config.json");
    let document = fs::read_to_string(&path).unwrap().replace("1e-06", "1e-05");
    fs::write(&path, document).unwrap();
    let (got, served) = two_ranks((&made.0, (held(), &[])), (&other.0, (held(), &[])), 0.5);
    std::assert_matches!(
        cause(&rejection((got, served))),
        Difference { path, .. }
            if path == "joins.settings.eps"
    );
}

/// Its release builds over ranks, each held to its sizes: the made-up folder's are refused on both.
#[test]
fn its_release_over_ranks_is_held_to_its_sizes_on_each() {
    let made = qwen4_folder();
    let tensors = Checkpoint::read(&made.0).unwrap();
    let tensors = || Tensors::new(&made.0, &tensors).stored_as::<Affine>();
    let (requester, server) = inproc::link();
    let (routing, serving) = thread::scope(|scope| {
        let serving = scope.spawn(|| {
            worker(
                &cores(),
                ServedExperts::of_model::<Qwen4_35B_A3B>(tensors()).cached_in(held()),
            )
            .with_settings(qwen4_settings(&[]))
            .run_over(server)
            .map(drop)
        });
        let routing = (Engine::for_model::<Qwen4_35B_A3B>()
            .with_tensors(tensors())
            .on(&cores())
            .with_settings(qwen4_settings(&[]))
            .with_experts(|experts| {
                (experts.cached_in(held())).provided_by(LinkedExperts::over(requester))
            })
            .build())
        .and_then(|ready| ready.finish(Ok(())).map_err(Into::into));
        (routing, serving.join().unwrap())
    });
    for got in [routing, serving] {
        std::assert_matches!(
            cause(cause::<Error>(&got.unwrap_err())),
            ModelError::Size {
                model: "Qwen4-35B-A3B",
                ..
            }
        );
    }
}

#[test]
fn a_qwen4_without_experts_builds_from_its_preset() {
    let made = qwen4_folder_of("dense", |_| false);
    let tensors = Checkpoint::read(&made.0).unwrap();
    let mut built = Engine::for_model::<Qwen4>()
        .with_tensors(Tensors::new(&made.0, &tensors).stored_as::<Affine>())
        .on(&cores())
        .with_settings(Layers::new().toml(DENSE).settings().unwrap())
        .build()
        .unwrap();
    let config: Config =
        serde_json::from_str(&fs::read_to_string(made.0.join("config.json")).unwrap()).unwrap();
    let tensors = Stacked {
        source: &tensors,
        stacks: stacks(),
    };
    let format = Affine {
        default: None,
        overrides: BTreeMap::new(),
    };
    let backend = Arc::new(Backend::new());
    let home = names::<Affine>(&tensors).unwrap();
    let resolved = spec::<DenseChoices>(&config, home)
        .unwrap()
        .resolve()
        .unwrap();
    let resolved = Arc::new(resolved.typed(&format, &tensors).unwrap());
    let model = build_shared(
        resolved,
        Arc::clone(&backend),
        &format,
        &tensors,
        (),
        &InMemory,
    )
    .unwrap();
    let (config, state) = (model.config().clone(), model.state().unwrap());
    let queue = backend.new_queue().unwrap();
    let settings = engine_settings(&made.0, 512);
    let mut by_hand =
        sched_single::Engine::new(backend, model, config, state, queue, (), settings, ())
            .unwrap()
            .choosing(Some(OnDevice));
    let want = picks(&mut by_hand, &PROMPT, NEW);
    assert!(want.len() > 4 * 40, "{} bytes", want.len());
    assert_eq!(picks(built.engine(), &PROMPT, NEW), want);
}

/// Runs a rank that serves experts from the folder `helper`, and a routing rank of the folder `lead` that fails: it has linked
/// first, tells the other rank to stop, then closes the link.
fn fails_after_linking(helper: &Path, lead: &Path) {
    let (asks, answers) = inproc::link();
    let seen = Arc::new(Seen::default());
    let (lead_tensors, tensors) = (
        Checkpoint::read(lead).unwrap(),
        Checkpoint::read(helper).unwrap(),
    );
    let (got, served) = thread::scope(|scope| {
        let serving = scope.spawn(|| {
            worker(
                &cores(),
                ServedExperts::of_model::<Qwen4Moe>(
                    Tensors::new(helper, &tensors).stored_as::<Affine>(),
                )
                .cached_in(held()),
            )
            .with_settings(qwen4_settings(&[]))
            .run_over(answers)
        });
        let routing = Engine::for_model::<Qwen4Moe>()
            .with_tensors(Tensors::new(lead, &lead_tensors).stored_as::<Affine>())
            .on(&cores())
            .with_settings(qwen4_settings(&[]))
            .with_experts(|experts| {
                let linked = LinkedExperts::over(Watched(asks, Arc::clone(&seen)));
                experts.cached_in(held()).provided_by(linked)
            })
            .build();
        (routing.map(drop), serving.join().unwrap())
    });
    let flags = [&seen.made, &seen.stopped, &seen.closed].map(|flag| flag.load(Ordering::Relaxed));
    assert_eq!(flags, [true; 3]);
    let_go(served);
    got.unwrap_err();
}

#[test]
fn a_routing_rank_whose_folder_fails_lets_the_other_go() {
    let made = qwen4_folder();
    let broken = qwen4_folder();
    fs::write(broken.0.join("config.json"), "{ not json").unwrap();
    fails_after_linking(&made.0, &broken.0);
}

#[test]
fn ranks_whose_activations_differ_fail_before_descriptions() {
    // Neither config says the activations' type: each rank takes its embedding's, and the serving rank's is `f32`.
    let unsaid = |made: &Made| {
        let path = made.0.join("config.json");
        let document = fs::read_to_string(&path)
            .unwrap()
            .replace("\"dtype\": \"bfloat16\",", "");
        fs::write(&path, document).unwrap();
    };
    let lead = qwen4_folder();
    unsaid(&lead);
    let helper = Made::new("f32-embedding");
    fs::copy(lead.0.join("config.json"), helper.0.join("config.json")).unwrap();
    let file = Safetensors::read(&lead.0.join("model.safetensors")).unwrap();
    let embedding = "model.embed_tokens.weight";
    let view = file.get(embedding).unwrap();
    let widened: Vec<u8> = (view.bytes().as_chunks::<2>().0.iter())
        .flat_map(|&b| f32::from_bits(u32::from(u16::from_le_bytes(b)) << 16).to_le_bytes())
        .collect();
    let desc = TensorDesc::new(DType::F32, view.desc().shape.clone());
    let wide = TensorView::new(desc, &widened).unwrap();
    let tensors = (file.names()).map(|name| {
        (
            name,
            if name == embedding {
                wide.clone()
            } else {
                file.get(name).unwrap()
            },
        )
    });
    fs::write(
        helper.0.join("model.safetensors"),
        write(tensors, &BTreeMap::new()).unwrap(),
    )
    .unwrap();
    let (got, served) = two_ranks((&lead.0, (held(), &[])), (&helper.0, (held(), &[])), 0.5);
    std::assert_matches!(cause(&rejection((got, served))), Difference { path, .. } if path == "rows");
}

/// A routing rank whose folder of experts holds none of them takes how they are stored from the other's descriptions: plain, so that no
/// quantization is ever looked for.
#[test]
fn a_routing_rank_holding_no_expert_quantizes_none_it_cant() {
    let made = qwen4_folder();
    let tensors = Checkpoint::read(&made.0).unwrap();
    let want = qwen4_alone(&made.0, &tensors, (held(), &[]));
    let lead = qwen4_folder_of("moe", |name| name.contains(".experts."));
    let none = Made::new("no-experts");
    fs::write(
        none.0.join("model.safetensors"),
        write([], &BTreeMap::new()).unwrap(),
    )
    .unwrap();
    let lead = (&*lead.0, Some(&*none.0), (held(), &[][..]));
    let (got, served) = two_ranks_reading(lead, (&made.0, (held(), &[])), 0.5);
    assert_eq!(got.unwrap(), want);
    assert!(served.unwrap().answered > 0);
}

#[test]
fn two_qwen4_ranks_guessing_ahead_are_one() {
    let made = qwen4_folder();
    let tensors = Checkpoint::read(&made.0).unwrap();
    let want = qwen4_alone(&made.0, &tensors, (held(), &[]));
    let keeps = || (few(16), &[4, 2][..]);
    let (got, served) = two_ranks((&made.0, keeps()), (&made.0, keeps()), 0.5);
    assert_eq!(got.unwrap(), want);
    let served = served.unwrap();
    assert!(
        served.answered > 0 && served.guessed.is_some(),
        "{served:?}"
    );
}

/// Three ranks, of uneven budgets and each guessing ahead, none of which has every expert, give one rank's bytes.
#[test]
fn three_qwen4_ranks_that_hold_parts_are_one() {
    let made = qwen4_folder();
    let tensors = Checkpoint::read(&made.0).unwrap();
    let want = qwen4_alone(&made.0, &tensors, (held(), &[]));
    // Of each layer's experts, by number, those that a rank lacks: each of them is on one or two others.
    let lacking = |lacked: &'static [usize]| {
        qwen4_folder_of("moe", move |name| {
            let expert = name.split_once(".mlp.experts.");
            let expert = expert.and_then(|(_, rest)| rest.split_once('.'));
            expert.is_some_and(|(expert, _)| lacked.contains(&expert.parse().unwrap()))
        })
    };
    let lead = lacking(&[0, 3, 4, 5, 6, 7]);
    let helpers = [lacking(&[1, 2, 5, 6]), lacking(&[0, 1, 4, 7])];
    let budgets = [12, 16];
    let (asks, answers): (Vec<_>, Vec<_>) = helpers.iter().map(|_| inproc::link()).unzip();
    let (got, served) = thread::scope(|scope| {
        let serving: Vec<_> = (helpers.iter().zip(answers).zip(budgets))
            .map(|((folder, link), room)| {
                scope.spawn(move || {
                    let tensors = Checkpoint::read(&folder.0).unwrap();
                    worker(
                        &cores(),
                        ServedExperts::of_model::<Qwen4Moe>(
                            Tensors::new(&folder.0, &tensors).stored_as::<Affine>(),
                        )
                        .cached_in(few(room))
                        .guessed_by(guessing(&[4, 2])),
                    )
                    .with_settings(qwen4_settings(&[]))
                    .run_over(link)
                })
            })
            .collect();
        let tensors = Checkpoint::read(&lead.0).unwrap();
        let routing = Engine::for_model::<Qwen4Moe>()
            .with_tensors(Tensors::new(&lead.0, &tensors).stored_as::<Affine>())
            .on(&cores())
            .with_settings(qwen4_settings(&[]))
            .with_experts(|experts| {
                experts
                    .cached_in(held())
                    .provided_by(LinkedExperts::over(asks))
            })
            .build()
            .and_then(|mut ready| {
                let got = picks(ready.engine(), &PROMPT, NEW);
                ready.finish(Ok(got)).map_err(Into::into)
            });
        let served = serving.into_iter().map(|rank| rank.join().unwrap());
        (routing, served.collect::<Vec<_>>())
    });
    assert_eq!(got.unwrap(), want);
    for served in served {
        let served = served.unwrap();
        assert!(
            served.answered > 0 && served.guessed.is_some(),
            "{served:?}"
        );
    }
}

/// Greedy picks of `new` tokens after `prompt`, with no log probabilities, so that the device may pick them.
fn greedy(engine: &mut impl TokenEngine, prompt: &[u32], new: usize) -> Vec<u32> {
    let chooser = Chooser::greedy();
    engine.read(prompt, &chooser, &Limit::None).unwrap();
    let mut tokens = Vec::new();
    for _ in 0..new {
        let token = engine.decode(&chooser, &Limit::None).unwrap().token;
        tokens.push(token);
        if engine.ends().contains(&token) {
            break;
        }
    }
    tokens
}

#[test]
fn a_qwen4_whose_device_picks_its_heads_best_tokens_reads_what_the_host_picks() {
    let made = qwen4_folder();
    let tensors = Checkpoint::read(&made.0).unwrap();
    // With its layer that guesses: the trunk's head and the guess's are picked alike.
    let run = |picks: &str| {
        let changes = [
            picks,
            "engine.choose_on_device=false",
            "model.guessing=true",
        ];
        let mut ready = Engine::for_model::<Qwen4Moe>()
            .with_tensors(Tensors::new(&made.0, &tensors).stored_as::<Affine>())
            .on(&cores())
            .with_settings(qwen4_settings(&changes))
            .with_experts(|experts| experts.cached_in(held()))
            .build()
            .unwrap();
        // The model's plans can pick: else both runs would be the host's.
        assert!(ready.engine().model().scoring().picks);
        let got = greedy(ready.engine(), &PROMPT, NEW);
        ready.finish(Ok(())).unwrap();
        got
    };
    let on_host = run("engine.picks_on_device=false");
    assert!(on_host.len() > 4, "{on_host:?}");
    assert_eq!(run("engine.picks_on_device=true"), on_host);
}

/// The configs of the suite of a config given in code, of the folder `dir`.
fn given_configs(dir: &Path) -> Configs<'static, Config> {
    let read: Config =
        serde_json::from_str(&fs::read_to_string(dir.join("config.json")).unwrap()).unwrap();
    Configs {
        allowed: Config {
            frequencies: Frequencies {
                theta: 500.0,
                ..read.frequencies
            },
            ..read.clone()
        },
        shape: Config {
            hidden: read.hidden + 8,
            ..read.clone()
        },
        // Whichever of layer 0's matrices is read first.
        tensor: "model.layers.0.",
        read,
    }
}

/// Qwen4 `$model` of `$dir` alone, with `$settings`, its config taken as `$source` says: what it scores and keeps of a prompt, and
/// decodes after it. `$with` takes any other step of the builder.
macro_rules! given {
    ($model:ty, $dir:expr, $settings:expr, $source:expr) => {
        given!($model, $dir, $settings, $source, |builder| builder)
    };
    ($model:ty, $dir:expr, $settings:expr, $source:expr, |$builder:ident| $with:expr) => {{
        let tensors = Checkpoint::read($dir)?;
        let $builder = Engine::for_model::<$model>()
            .with_tensors(Tensors::new($dir, &tensors).stored_as::<Affine>())
            .on(&cores())
            .with_settings($settings);
        let builder = $with;
        let mut ready = sourced(builder, $source).build()?;
        let model = ready.engine().model();
        let (config, state) = (model.config(), model.state()?);
        let mut got = stepped(&Backend::new(), (model, config), state, &PROMPT);
        got.extend(picks(ready.engine(), &PROMPT, NEW));
        ready.finish(Ok(got)).map_err(BuildError::from)
    }};
}

#[test]
fn qwen4_given_its_config_holds_to_the_tensors_it_reads_and_guesses_as_its_options_say() {
    let made = qwen4_folder();
    let routed = |changes: &'static [&str]| {
        move |dir: &Path, source| {
            given!(Qwen4Moe, dir, qwen4_settings(changes), source, |builder| {
                builder.with_experts(|experts| experts.cached_in(held()))
            })
        }
    };
    let configs = given_configs(&made.0);
    let taken = holds_given_config(&made.0, &configs, routed(&[]));

    // What it takes is its spec of that config, composed in code.
    let mut settings = qwen4_settings(&[]);
    let options = <Qwen4Moe>::options(&mut settings).unwrap();
    let running = Qwen4Family::running(configs.allowed.clone(), &options);
    // Its experts read from the tensors given, which it shares.
    let tensors = Arc::new(Checkpoint::read(&made.0).unwrap());
    let stacked = Stacked {
        source: &*tensors,
        stacks: stacks(),
    };
    let home = names::<Affine>(&stacked).unwrap();
    let spec = <Qwen4Moe>::spec(&running, &options, home, None).unwrap();
    let mut ready = Engine::composed(spec)
        .with_tensors(Tensors::new(&made.0, tensors).stored_as::<Affine>())
        .on(&cores())
        .with_settings(qwen4_settings(&[]))
        .with_experts(|experts| experts.cached_in(held().read_by(Given)))
        .build()
        .unwrap();
    let model = ready.engine().model();
    let (config, state) = (model.config(), model.state().unwrap());
    let mut composed = stepped(&Backend::new(), (model, config), state, &PROMPT);
    composed.extend(picks(ready.engine(), &PROMPT, NEW));
    ready.finish(Ok(())).unwrap();
    assert_eq!(composed, taken);

    // The options say whether it guesses, whatever the config does.
    let read = given_configs(&made.0).read;
    let insisting = Config {
        guessing: true,
        ..read.clone()
    };
    let tensors = Checkpoint::read(&made.0).unwrap();
    let drafts = |guessing: &str| {
        let changes = [format!("model.guessing={guessing}")];
        let changes: Vec<&str> = changes.iter().map(String::as_str).collect();
        let mut ready = Engine::for_model::<Qwen4Moe>()
            .with_tensors(Tensors::new(&made.0, &tensors).stored_as::<Affine>())
            .on(&cores())
            .with_settings(qwen4_settings(&changes))
            .with_experts(|experts| experts.cached_in(held()))
            .override_config(insisting.clone())
            .build()
            .unwrap();
        let draft = ready.engine().model().config().resolved().draft().is_some();
        ready.finish(Ok(draft)).unwrap()
    };
    assert!(!drafts("false"));
    assert!(drafts("true"));

    // A release of other sizes is refused, its config overridden or not.
    let release = |source| {
        given!(
            Qwen4_35B_A3B,
            &made.0,
            qwen4_settings(&[]),
            source,
            |builder| builder.with_experts(|experts| experts.cached_in(held()))
        )
    };
    for source in [ConfigSource::Read, ConfigSource::Overridden(read)] {
        std::assert_matches!(
            cause(cause::<Error>(&release(source).unwrap_err())),
            ModelError::Size {
                model: "Qwen4-35B-A3B",
                ..
            }
        );
    }
}

#[test]
fn qwen4_without_experts_given_its_config_holds_to_the_tensors_it_reads() {
    let made = qwen4_folder_of("dense", |_| false);
    let dense = |dir: &Path, source| {
        given!(
            Qwen4,
            dir,
            Layers::new().toml(DENSE).settings().unwrap(),
            source
        )
    };
    holds_given_config(&made.0, &given_configs(&made.0), dense);
}
