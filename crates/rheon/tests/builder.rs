//! The builder on the CPU: made-up Llama and Qwen4 folders through it give the bytes of their engines made by hand; two Qwen4 ranks in
//! one process, of uneven budgets and with the routing rank holding part of its experts, give one rank's; ranks that don't run the
//! same model fail, both of them, before descriptions are taken; settings read as each family's root says.

#![cfg(all(
    unix,
    feature = "builder",
    feature = "cpu",
    feature = "inproc",
    feature = "llama",
    feature = "qwen4",
    feature = "quant-mlx"
))]

use std::{
    collections::BTreeMap,
    fs,
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::Instant,
};

use rheon::{
    Backend as _, Dense, Engine, ExpertKey, Result,
    base::OnDevice,
    cpu::Backend,
    experts_store::{Resident, SourceReader, Stacked},
    family::{Family as _, Folder},
    quant_mlx::Affine,
    qwen4::{Config, FeedKind},
    ready::{
        builder::Requesting,
        llama::Llama,
        qwen4::{Qwen4, Qwen4Dense, Route, Settings},
    },
    safetensors::{Checkpoint, Safetensors, write},
    sample::{Chooser, Limit, TokenEngine},
    sched_single::{self, Settings as EngineSettings},
    transport_inproc,
};
use rheon_arch_qwen4::testing::{folder as qwen4_folder, folder_of as qwen4_folder_of};
use rheon_parallel_expert::Copied;
use rheon_testing::{fixtures::Fixtures, folder::Folder as Made};
use rheon_transport::Requests;
#[cfg(all(feature = "glm5", feature = "chat"))]
use {
    rheon::ready::glm5::Glm5,
    rheon_arch_glm5::testing::{TEXT_FILES, text_folder as glm5_text_folder},
    rheon_testing::fixtures,
};

/// The prompt every run reads.
const PROMPT: [u32; 10] = [1, 7, 3, 2, 8, 4, 6, 1, 3, 5];
/// Tokens decoded after it, at most.
const NEW: usize = 12;
/// The most likely tokens reported with each pick.
const TOP: u8 = 4;

/// The made-up Llama of the `plain_f32` fixture, as a checkpoint's folder.
fn llama_folder() -> Made {
    let made = Made::new("llama");
    let file = Safetensors::read(
        &Fixtures::of_crate("rheon-arch-llama").path("model_plain_f32.safetensors"),
    )
    .unwrap();
    fs::write(made.0.join("config.json"), &file.metadata()["config"]).unwrap();
    let weights =
        (file.names()).filter_map(|name| Some((name.strip_prefix("w.")?, file.get(name).unwrap())));
    let bytes = write(weights, &BTreeMap::new()).unwrap();
    fs::write(made.0.join("model.safetensors"), bytes).unwrap();
    made
}

/// Each pick of a greedy run of `engine` over [`PROMPT`], with its log probabilities, as bytes.
fn picks(engine: &mut impl TokenEngine) -> Vec<u8> {
    let chooser = Chooser {
        logprobs: Some(TOP),
        ..Chooser::greedy()
    };
    let mut bytes = Vec::new();
    engine.read(&PROMPT, &chooser, &Limit::None).unwrap();
    for _ in 0..NEW {
        let pick = engine.decode(&chooser, &Limit::None).unwrap();
        bytes.extend(pick.token.to_le_bytes());
        let logprobs = pick.logprobs.expect("log probabilities");
        bytes.extend(logprobs.chosen.to_bits().to_le_bytes());
        for likely in &logprobs.top {
            bytes.extend(likely.token.to_le_bytes());
            bytes.extend(likely.logprob.to_bits().to_le_bytes());
        }
        if engine.ends().contains(&pick.token) {
            break;
        }
    }
    bytes
}

/// Qwen4's tuning with each of `changes`: room for every expert unless they say.
fn qwen4_settings(changes: &[&str]) -> Settings {
    let mut layers = Qwen4::layers()
        .change("store.gib=1")
        .unwrap()
        .change("store.slots=40")
        .unwrap();
    for change in changes {
        layers = layers.change(change).unwrap();
    }
    Qwen4::settings(layers).unwrap().settings
}

/// The engine's settings as the builder makes them of a family's `engine` section, with the ends of the checkpoint in `dir`.
fn engine_settings(dir: &Path, chunk: usize) -> EngineSettings {
    EngineSettings {
        chunk,
        picks_on_device: false,
        points: 8,
        ends: rheon::sample::checkpoint_ends(dir).unwrap(),
    }
}

#[test]
fn a_llama_through_the_builder_is_the_llama_made_by_hand() {
    let made = llama_folder();
    let tensors = Checkpoint::read(&made.0).unwrap();
    let mut built = Engine::builder()
        .with_backend(Backend::new())
        .with_model::<Llama, _>(Folder::new(&made.0, &tensors))
        .build()
        .unwrap();
    let config = serde_json::from_str(&fs::read_to_string(made.0.join("config.json")).unwrap());
    let backend = Arc::new(Backend::new());
    let model =
        rheon::llama::load(Arc::clone(&backend), config.unwrap(), &Dense, &tensors).unwrap();
    let (config, state) = (model.config().clone(), model.state().unwrap());
    let queue = backend.new_queue().unwrap();
    let settings = engine_settings(&made.0, 512);
    let mut by_hand =
        sched_single::Engine::new(backend, model, config, state, queue, (), settings, ()).unwrap();
    let want = picks(&mut by_hand);
    assert!(want.len() > 4 * 40, "{} bytes", want.len());
    assert_eq!(picks(built.engine()), want);
    built.finish(Ok(())).unwrap();
}

/// The made-up Qwen4 made by hand: every expert resident, its tables in memory, on one rank with no pass.
fn qwen4_by_hand(dir: &Path, tensors: &Checkpoint<Vec<u8>>) -> Vec<u8> {
    let mut config: Config =
        serde_json::from_str(&fs::read_to_string(dir.join("config.json")).unwrap()).unwrap();
    config.guessing = true;
    let tensors = Stacked {
        source: tensors,
        stacks: rheon::qwen4::stacks(),
    };
    let format = Affine {
        default: None,
        overrides: BTreeMap::new(),
    };
    let backend = Arc::new(Backend::new());
    let catalog = Arc::new(rheon::qwen4::catalog(&config, &format, &tensors).unwrap());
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
    let model = rheon::qwen4::load_with_rows::<_, _, _, _, Route, rheon::experts_ssd::DiskRows>(
        Arc::clone(&backend),
        &config,
        &format,
        &tensors,
        (catalog, store),
        rheon::moe::Lists::new,
        None::<&fn(&[String]) -> Result<rheon::experts_ssd::DiskRows>>,
    )
    .unwrap();
    let (config, state) = (model.config().clone(), model.state().unwrap());
    let queue = backend.new_queue().unwrap();
    let settings = engine_settings(dir, 512);
    let mut engine =
        sched_single::Engine::new(backend, model, config, state, queue, (), settings, ())
            .unwrap()
            .choosing(Some(OnDevice));
    picks(&mut engine)
}

/// Qwen4 through the builder alone, with `settings`.
fn qwen4_alone(dir: &Path, tensors: &Checkpoint<Vec<u8>>, settings: Settings) -> Vec<u8> {
    let mut ready = Engine::builder()
        .with_backend(Backend::new())
        .with_model::<Qwen4, _>(Folder::new(dir, tensors))
        .with_settings(settings)
        .build()
        .unwrap();
    let got = picks(ready.engine());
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
    for changes in [
        &[][..],
        &["store.slots=12", "load.stay=false", "guesses.ahead=[4, 2]"],
    ] {
        let got = qwen4_alone(&made.0, &tensors, qwen4_settings(changes));
        assert_eq!(got, want, "{changes:?}");
    }
}

/// Runs the rank that routes over `lead`'s folder with `lead_settings` and a rank that serves over `helper`'s with
/// `helper_settings`, in one process: the routing rank's picks, and what the serving rank did, or why each failed.
fn two_ranks(
    (lead, lead_settings): (&Path, Settings),
    (helper, helper_settings): (&Path, Settings),
) -> (Result<Vec<u8>>, Result<rheon::ready::builder::Served>) {
    two_ranks_reading((lead, None, lead_settings), (helper, helper_settings))
}

/// As [`two_ranks`], the routing rank reading its experts from `experts` if given.
fn two_ranks_reading(
    (lead, experts, lead_settings): (&Path, Option<&Path>, Settings),
    (helper, helper_settings): (&Path, Settings),
) -> (Result<Vec<u8>>, Result<rheon::ready::builder::Served>) {
    let (requester, server) = transport_inproc::link();
    let (lead_tensors, helper_tensors) = (
        Checkpoint::read(lead).unwrap(),
        Checkpoint::read(helper).unwrap(),
    );
    let experts = experts.map(|dir| (dir, Checkpoint::read(dir).unwrap()));
    let lead_folder = Folder {
        experts: experts.as_ref().map(|(dir, tensors)| (*dir, tensors)),
        ..Folder::new(lead, &lead_tensors)
    };
    thread::scope(|scope| {
        let serving = scope.spawn(|| {
            Engine::builder()
                .with_backend(Backend::new())
                .with_model::<Qwen4, _>(Folder::new(helper, &helper_tensors))
                .with_settings(helper_settings)
                .serving(move |_: &_, _: &_| Ok(server))
                .serve_experts()
        });
        let routing = Engine::builder()
            .with_backend(Backend::new())
            .with_model::<Qwen4, _>(lead_folder)
            .with_settings(lead_settings)
            .routing(move |_: &_, _: &_| Ok(requester))
            .build()
            .and_then(|mut ready| {
                let got = picks(ready.engine());
                ready.finish(Ok(got))
            });
        (routing, serving.join().unwrap())
    })
}

#[test]
fn two_qwen4_ranks_in_one_process_are_one() {
    let made = qwen4_folder();
    let tensors = Checkpoint::read(&made.0).unwrap();
    let want = qwen4_alone(&made.0, &tensors, qwen4_settings(&[]));
    // Even budgets, then uneven ones, the serving rank's too small to hold what it runs.
    for helper in [&[][..], &["store.slots=12", "load.stay=false"]] {
        let (got, served) = two_ranks(
            (&made.0, qwen4_settings(&[])),
            (&made.0, qwen4_settings(helper)),
        );
        assert_eq!(got.unwrap(), want, "{helper:?}");
        // It stopped once the routing rank did, having answered its requests.
        assert!(served.unwrap().answered > 0, "{helper:?}");
    }
}

#[test]
fn a_routing_rank_holding_part_of_its_experts_takes_the_rest_from_the_other() {
    let made = qwen4_folder();
    let tensors = Checkpoint::read(&made.0).unwrap();
    let want = qwen4_alone(&made.0, &tensors, qwen4_settings(&[]));
    // Layer 0's first four experts aren't on the routing rank's disks.
    let lacks =
        |name: &str| (0..4).any(|e| name.starts_with(&format!("model.layers.0.mlp.experts.{e}.")));
    let part = qwen4_folder_of("moe", lacks);
    let (got, served) = two_ranks(
        (&part.0, qwen4_settings(&["placement.helper_share=0.0"])),
        (&made.0, qwen4_settings(&["placement.helper_share=0.0"])),
    );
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
    let (got, served) = two_ranks(
        (&made.0, qwen4_settings(&[])),
        (&other.0, qwen4_settings(&[])),
    );
    let (got, served) = (
        got.unwrap_err().to_string(),
        served.unwrap_err().to_string(),
    );
    assert!(got.contains("model settings differ"), "{got}");
    assert!(served.contains("model settings differ"), "{served}");
    // The same model, its routed experts read in another quantization: refused at the hello, before descriptions are taken.
    let (got, served) = two_ranks(
        (&made.0, qwen4_settings(&[])),
        (&made.0, qwen4_settings(&["model.bits=8"])),
    );
    let (got, served) = (
        got.unwrap_err().to_string(),
        served.unwrap_err().to_string(),
    );
    assert!(got.contains("model differ"), "{got}");
    assert!(served.contains("model differ"), "{served}");
}

#[test]
fn settings_read_as_the_familys_root_says() {
    let made = Made::new("settings");
    let host = made.0.join("host.toml");
    fs::write(&host, "[store]\ngib = 24\nslots = 12\n").unwrap();
    let read = Qwen4::settings(Qwen4::layers().file(&host)).unwrap();
    assert_eq!(
        (read.settings.store.gib, read.settings.store.slots),
        (24, Some(12))
    );
    assert!(read.unread.is_empty(), "{:?}", read.unread);
    // A typo is read as nothing, and named.
    let typo =
        Qwen4::settings(Qwen4::layers().file(&host).change("store.slotz=3").unwrap()).unwrap();
    assert_eq!(typo.unread, ["store.slotz"]);
    // A wrong type, and a setting that is gone, fail.
    let wrong = Qwen4::layers()
        .file(&host)
        .change("store.slots=\"many\"")
        .unwrap();
    assert!(Qwen4::settings(wrong).is_err());
    let gone = Qwen4::layers()
        .file(&host)
        .change("migrate.palette=true")
        .unwrap();
    let error = Qwen4::settings(gone).unwrap_err().to_string();
    assert!(error.contains("migrate.encoding"), "{error}");
    // A family without a host's room has none to read, and builds with its preset.
    Llama::settings(Llama::layers()).unwrap();
}

#[test]
fn a_folder_of_experts_is_refused_by_a_family_that_reads_none() {
    let made = llama_folder();
    let tensors = Checkpoint::read(&made.0).unwrap();
    let folder = Folder {
        experts: Some((made.0.as_path(), &tensors)),
        ..Folder::new(&made.0, &tensors)
    };
    let got = Engine::builder()
        .with_backend(Backend::new())
        .with_model::<Llama, _>(folder)
        .build();
    let error = got.err().expect("refused").to_string();
    assert!(
        error.contains("llama reads no folder of experts"),
        "{error}"
    );
}

#[test]
fn a_qwen4_without_experts_builds_from_its_preset() {
    let made = qwen4_folder_of("dense", |_| false);
    let tensors = Checkpoint::read(&made.0).unwrap();
    let mut built = Engine::builder()
        .with_backend(Backend::new())
        .with_model::<Qwen4Dense, _>(Folder::new(&made.0, &tensors))
        .build()
        .unwrap();
    let config: Config =
        serde_json::from_str(&fs::read_to_string(made.0.join("config.json")).unwrap()).unwrap();
    let tensors = Stacked {
        source: &tensors,
        stacks: rheon::qwen4::stacks(),
    };
    let format = Affine {
        default: None,
        overrides: BTreeMap::new(),
    };
    let backend = Arc::new(Backend::new());
    let model = rheon::qwen4::load_dense(Arc::clone(&backend), &config, &format, &tensors).unwrap();
    let (config, state) = (model.config().clone(), model.state().unwrap());
    let queue = backend.new_queue().unwrap();
    let settings = engine_settings(&made.0, 512);
    let mut by_hand =
        sched_single::Engine::new(backend, model, config, state, queue, (), settings, ())
            .unwrap()
            .choosing(Some(OnDevice));
    let want = picks(&mut by_hand);
    assert!(want.len() > 4 * 40, "{} bytes", want.len());
    assert_eq!(picks(built.engine()), want);
}

/// What was done with a [`Watched`] link.
#[derive(Default)]
struct Seen {
    made: AtomicBool,
    stopped: AtomicBool,
    closed: AtomicBool,
}

/// A link to a rank in the same process that tells what was done with it.
struct Watched(transport_inproc::Requester, Arc<Seen>);

impl Requests for Watched {
    type Ticket = <transport_inproc::Requester as Requests>::Ticket;

    fn submit(
        &self,
        tag: u64,
        request: &[u8],
        reply: usize,
        until: Option<Instant>,
    ) -> Result<Self::Ticket> {
        self.0.submit(tag, request, reply, until)
    }

    fn wait(&self, ticket: Self::Ticket, into: &mut [u8], until: Option<Instant>) -> Result<usize> {
        self.0.wait(ticket, into, until)
    }

    fn stop(&self) -> Result<()> {
        self.1.stopped.store(true, Ordering::Relaxed);
        self.0.stop()
    }
}

impl Requesting<Backend> for Watched {
    type Exchange = Copied;
    type Counts = ();

    fn counts(&self) -> Option<Arc<()>> {
        None
    }

    fn close(self) -> Result<()> {
        self.1.closed.store(true, Ordering::Relaxed);
        Ok(())
    }
}

/// Runs a rank of family `$family` that serves experts from the folder `$helper`, and a routing rank of the folder `$lead`, with any
/// further steps, that fails: it has linked first, and tells the other rank to stop, then closes the link.
macro_rules! fails_after_linking {
    ($family:ty, $settings:expr, $helper:expr, $lead:expr $(, $step:ident($($arg:expr),*))*) => {{
        let (asks, answers) = transport_inproc::link();
        let seen = Arc::new(Seen::default());
        let (lead_tensors, tensors) = (
            Checkpoint::read($lead.dir).unwrap(),
            Checkpoint::read($helper).unwrap(),
        );
        let lead = Folder {
            experts: $lead.experts.map(|dir| (dir, &lead_tensors)),
            ..Folder::new($lead.dir, &lead_tensors)
        };
        let (got, served) = thread::scope(|scope| {
            let serving = scope.spawn(|| {
                Engine::builder()
                    .with_backend(Backend::new())
                    .with_model::<$family, _>(Folder::new($helper, &tensors))
                    .with_settings($settings)
                    .serving(move |_: &_, _: &_| Ok(answers))
                    .serve_experts()
            });
            let watched = Arc::clone(&seen);
            let routing = Engine::builder()
                .with_backend(Backend::new())
                .with_model::<$family, _>(lead)
                .with_settings($settings)
                $(.$step($($arg),*))*
                .routing(move |_: &_, _: &_| {
                    watched.made.store(true, Ordering::Relaxed);
                    Ok(Watched(asks, watched))
                })
                .build();
            (routing.map(drop), serving.join().unwrap())
        });
        let flags =
            [&seen.made, &seen.stopped, &seen.closed].map(|flag| flag.load(Ordering::Relaxed));
        assert_eq!(flags, [true; 3]);
        let served = served.unwrap_err().to_string();
        assert!(served.contains("stopped first"), "{served}");
        got.unwrap_err().to_string()
    }};
}

/// A routing rank's folder, and a folder of experts beside it.
struct Lead<'a> {
    dir: &'a Path,
    experts: Option<&'a Path>,
}

#[test]
fn a_routing_rank_whose_folder_fails_lets_the_other_go() {
    let made = qwen4_folder();
    let broken = qwen4_folder();
    fs::write(broken.0.join("config.json"), "{ not json").unwrap();
    let lead = Lead {
        dir: &broken.0,
        experts: None,
    };
    fails_after_linking!(Qwen4, qwen4_settings(&[]), &made.0, lead);
}

/// A folder of experts that GLM-5 doesn't read is refused once the routing rank has linked.
#[cfg(feature = "glm5")]
#[test]
fn a_routing_rank_refusing_its_folder_lets_the_other_go() {
    use rheon::ready::glm5::Glm5;
    use rheon_arch_glm5::testing::folder as glm5_folder;

    let glm5 = glm5_folder();
    let lead = Lead {
        dir: &glm5.0,
        experts: Some(&glm5.0),
    };
    let settings = || {
        let layers = Glm5::layers().change("store.slots=15").unwrap();
        Glm5::settings(layers.change("store.gib=1").unwrap())
            .unwrap()
            .settings
    };
    let got = fails_after_linking!(Glm5, settings(), &glm5.0, lead);
    assert!(got.contains("glm5 reads no folder of experts"), "{got}");
}

/// A routing rank whose text files end at other ids than its engine fails once it has loaded its model, and lets the other go.
#[cfg(all(feature = "glm5", feature = "chat"))]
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
    let lead = Lead {
        dir: &glm5.0,
        experts: None,
    };
    let settings = || {
        let mut layers = Glm5::layers();
        for change in ["store.gib=1", "store.slots=15", "model.drafts=false"] {
            layers = layers.change(change).unwrap();
        }
        Glm5::settings(layers).unwrap().settings
    };
    let got = fails_after_linking!(Glm5, settings(), &glm5.0, lead, with_text_from(&text.0));
    assert!(got.contains("the engine ends at"), "{got}");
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
    let desc = rheon::TensorDesc::new(rheon::DType::F32, view.desc().shape.clone());
    let wide = rheon::TensorView::new(desc, &widened).unwrap();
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
    let (got, served) = two_ranks(
        (&lead.0, qwen4_settings(&[])),
        (&helper.0, qwen4_settings(&[])),
    );
    let (got, served) = (
        got.unwrap_err().to_string(),
        served.unwrap_err().to_string(),
    );
    assert!(got.contains("activations differ"), "{got}");
    assert!(served.contains("activations differ"), "{served}");
}

/// A routing rank whose folder of experts holds none of them takes how they are stored from the other's descriptions: plain, so a
/// quantization its settings can't make is never made.
#[test]
fn a_routing_rank_holding_no_expert_quantizes_none_it_cant() {
    let made = qwen4_folder();
    let tensors = Checkpoint::read(&made.0).unwrap();
    let want = qwen4_alone(&made.0, &tensors, qwen4_settings(&[]));
    let lead = qwen4_folder_of("moe", |name| name.contains(".experts."));
    let none = Made::new("no-experts");
    fs::write(
        none.0.join("model.safetensors"),
        write([], &BTreeMap::new()).unwrap(),
    )
    .unwrap();
    // A group size that quantizes nothing; both ranks share their model settings.
    let settings = || qwen4_settings(&["model.group_size=7"]);
    let (got, served) =
        two_ranks_reading((&lead.0, Some(&none.0), settings()), (&made.0, settings()));
    assert_eq!(got.unwrap(), want);
    assert!(served.unwrap().answered > 0);
}

#[test]
fn two_qwen4_ranks_guessing_ahead_are_one() {
    let made = qwen4_folder();
    let tensors = Checkpoint::read(&made.0).unwrap();
    let want = qwen4_alone(&made.0, &tensors, qwen4_settings(&[]));
    let guessing = ["store.slots=16", "load.stay=false", "guesses.ahead=[4, 2]"];
    let (got, served) = two_ranks(
        (&made.0, qwen4_settings(&guessing)),
        (&made.0, qwen4_settings(&guessing)),
    );
    assert_eq!(got.unwrap(), want);
    let served = served.unwrap();
    assert!(
        served.answered > 0 && served.guessed.is_some(),
        "{served:?}"
    );
}
