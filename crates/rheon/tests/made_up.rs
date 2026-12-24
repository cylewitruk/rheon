//! The builder on the CPU over the made-up dense family, which is no model's: its engine gives the bytes of one made by hand; its
//! settings are read in layers, and name what nobody reads; what it can't build it refuses, saying why; raw text goes through the
//! family's tokenizer; and what it built reports and ends as any does.

#![cfg(unix)]

use rheon::{builder::TextError, tensor::TensorError, testing::cores};
use std::{assert_matches, fs, sync::Arc};

use rheon::{
    Backend as _, Dense, Engine, Error, Result,
    builder::{BuildError, BuildResult, ModelError, Ready, sections::DenseSettings},
    chat::{
        Choosing, Finish,
        testing::{self as made, Scripted},
    },
    cpu::Backend,
    family::Tensors,
    safetensors::Checkpoint,
    sample::{
        Chooser, Limit, Mode, Penalties, Sampling, SettingsFileError, TokenEngine, checkpoint_ends,
    },
    sched_single::{self, Settings as EngineSettings},
    settings::{Error as SettingsError, Layers, Settings},
    testing::{self, Config, DENSE, MadeUp, picks},
    timed,
    tokens::Specials,
};
use rheon_testing::{cause, folder::Folder as Made};
use serde_json::{Value, json};

/// The prompt every run reads.
const PROMPT: [u32; 10] = [1, 70, 33, 202, 8, 104, 6, 1, 33, 250];
/// Tokens decoded after it, at most.
const NEW: usize = 12;

/// The settings of `changes`.
fn settings(changes: &[&str]) -> Settings {
    let mut layers = Layers::new();
    for change in changes {
        layers = layers.change(change).unwrap();
    }
    layers.settings().unwrap()
}

/// The picks of the model in `made` through the builder, with `settings`.
fn built(made: &Made, settings: Settings) -> Vec<u8> {
    let tensors = Checkpoint::read(&made.0).unwrap();
    let mut ready = Engine::for_model::<MadeUp>()
        .with_tensors(Tensors::new(&made.0, &tensors).stored_as::<Dense>())
        .on(&cores())
        .with_settings(settings)
        .build()
        .unwrap();
    let got = picks(ready.engine(), &PROMPT, NEW);
    ready.finish(Ok(())).unwrap();
    got
}

/// Why the builder refuses the model in `made`.
fn refused(made: &Made) -> BuildError {
    let tensors = Checkpoint::read(&made.0).unwrap();
    let got = Engine::for_model::<MadeUp>()
        .with_tensors(Tensors::new(&made.0, &tensors).stored_as::<Dense>())
        .on(&cores())
        .build();
    got.err().expect("refused")
}

/// A construction failure belongs to the attempted build alone.
#[test]
fn bad_settings_leave_a_running_engine_ready() {
    let made = MadeUp::folder();
    let tensors = Checkpoint::read(&made.0).unwrap();
    let build = |settings| {
        Engine::for_model::<MadeUp>()
            .with_tensors(Tensors::new(&made.0, &tensors).stored_as::<Dense>())
            .on(&cores())
            .with_settings(settings)
            .build()
    };

    let mut ready = build(Settings::default()).unwrap();
    let failed = build(settings(&["engine.chunk=\"many\""])).map(drop);
    assert_matches!(failed, Err(BuildError::Settings(SettingsError::Setting {path,..})) if path == "engine.chunk");

    assert!(ready.engine().health().fault().is_none());
    assert_eq!(
        picks(ready.engine(), &PROMPT, NEW),
        built(&made, Settings::default())
    );
    ready.finish(Ok(())).unwrap();
}

#[test]
fn a_model_through_the_builder_is_the_model_made_by_hand() {
    let made = MadeUp::folder();
    let tensors = Checkpoint::read(&made.0).unwrap();
    let backend = Arc::new(Backend::new());
    let model =
        testing::load_dense(Arc::clone(&backend), Config::dense(), &Dense, &tensors).unwrap();
    let (config, state) = (model.config().clone(), model.state().unwrap());
    let queue = backend.new_queue().unwrap();
    let by_hand = EngineSettings {
        chunk: 512,
        picks_on_device: false,
        points: 8,
        ends: checkpoint_ends(&made.0).unwrap(),
    };
    let mut engine =
        sched_single::Engine::new(backend, model, config, state, queue, (), by_hand, ()).unwrap();
    let want = picks(&mut engine, &PROMPT, NEW);
    assert!(want.len() > 4 * 40, "{} bytes", want.len());
    // With no settings given, each part's defaults.
    let mut ready = Engine::for_model::<MadeUp>()
        .with_tensors(Tensors::new(&made.0, &tensors).stored_as::<Dense>())
        .on(&cores())
        .build()
        .unwrap();
    assert_eq!(picks(ready.engine(), &PROMPT, NEW), want);
    ready.finish(Ok(())).unwrap();
    // Read in small steps, it gives the same bytes.
    assert_eq!(built(&made, settings(&["engine.chunk=3"])), want);
}

/// [`NEW`] picks of the model in `made` after [`PROMPT`], with `settings`, chosen by `chooser`; and how many of them the device's
/// choice gave, and how many of those it left to the host.
fn chosen(made: &Made, settings: Settings, chooser: &Chooser) -> (Vec<u32>, [u64; 2]) {
    let tensors = Checkpoint::read(&made.0).unwrap();
    let mut ready = Engine::for_model::<MadeUp>()
        .with_tensors(Tensors::new(&made.0, &tensors).stored_as::<Dense>())
        .on(&cores())
        .with_settings(settings)
        .build()
        .unwrap();
    let engine = Ready::engine(&mut ready);
    TokenEngine::read(engine, &PROMPT, chooser, &Limit::None).unwrap();
    let decode = |_| TokenEngine::decode(engine, chooser, &Limit::None).map(|pick| pick.token);
    let tokens = (0..NEW).map(decode).collect::<Result<_>>().unwrap();
    (tokens, engine.device_choices())
}

#[test]
fn choosing_on_the_device_changes_no_token() {
    let made = MadeUp::folder();
    // Sampled and penalized, without log probabilities: what the device chooses, where the settings say so.
    let sampled = Chooser {
        mode: Mode::Sampled(Sampling {
            temperature: 0.9,
            top_k: Some(40),
            top_p: 0.95,
            min_p: 0.0,
            seed: 7,
        }),
        penalties: Penalties {
            presence: 0.5,
            frequency: 0.25,
        },
        ..Chooser::greedy()
    };
    let (on_host, none) = chosen(&made, settings(&[]), &sampled);
    assert_eq!(none, [0, 0]);
    let device = settings(&["engine.choose_on_device=true"]);
    let (on_device, given) = chosen(&made, device, &sampled);
    assert_eq!(on_device, on_host);
    // Every pick is the device's own: none is left to the host.
    assert_eq!(given, [NEW as u64, 0]);
    // The chooser decides: the most likely tokens are others.
    let (greedy, _) = chosen(&made, settings(&[]), &Chooser::greedy());
    assert_ne!(on_host, greedy);
}

/// What the build reads of `layers`, and what it leaves unread; or why it fails.
fn read(layers: Layers) -> BuildResult<(DenseSettings<Backend, MadeUp>, Vec<String>)> {
    let mut settings = layers.settings()?;
    let read = DenseSettings::read(&mut settings, cores().reference().id())?;
    Ok((read, settings.unread()))
}

/// The device's own settings are over the host's, and another device's aren't read.
#[test]
fn a_backend_reads_its_devices_settings_over_the_hosts() {
    let layers = Layers::new().toml(
        "[host]\nawake_launch_us = 7\n[devices.cores.host]\nawake = true\n[devices.gpu.host]\nawake = false",
    );
    let (read, unread) = read(layers).unwrap();
    assert!(read.backend.host.awake);
    assert_eq!(read.backend.host.awake_launch_us, 7);
    assert_eq!(unread, ["devices.gpu"]);
}

#[test]
fn settings_are_read_in_layers_and_what_nobody_reads_is_named() {
    let made = Made::new("settings");
    let host = made.0.join("host.toml");
    fs::write(&host, "[engine]\nchunk = 7\n").unwrap();
    // The defaults, then a host's file, then a change.
    let (defaults, unread) = read(Layers::new()).unwrap();
    assert_eq!(defaults.engine.chunk, 512);
    assert_eq!(unread, [""; 0]);
    let layers = || Layers::new().file(&host);
    let (file, _) = read(layers()).unwrap();
    assert_eq!(file.engine.chunk, 7);
    assert!(!file.engine.choose_on_device);
    let (changed, _) = read(layers().change("engine.chunk=3").unwrap()).unwrap();
    assert_eq!(changed.engine.chunk, 3);
    // A name nobody reads is read as nothing, and listed.
    let (typo, unread) = read(layers().change("engine.chunkz=3").unwrap()).unwrap();
    assert_eq!(unread, ["engine.chunkz"]);
    assert_eq!(typo.engine.chunk, 7);
    // A section nobody reads is listed whole.
    let (_, unread) = read(layers().change("store.gib=1").unwrap()).unwrap();
    assert_eq!(unread, ["store"]);
    // A wrong type fails.
    let wrong = read(layers().change("engine.chunk=\"many\"").unwrap()).map(drop);
    assert_matches!(
        wrong,
        Err(BuildError::Settings(SettingsError::Setting { path, .. }))
            if path == "engine.chunk"
    );
    // A setting that is gone is refused, naming what replaced it, though the model migrates nothing.
    let gone = read(layers().change("migrate.palette=true").unwrap()).map(drop);
    assert_matches!(
        gone,
        Err(BuildError::Settings(SettingsError::Removed {
            path: "migrate.palette",
            ..
        }))
    );
}

#[test]
fn a_folder_of_experts_is_refused_by_a_family_that_reads_none() {
    let made = MadeUp::folder();
    let tensors = Checkpoint::read(&made.0).unwrap();
    let folder = Tensors::new(&made.0, &tensors).experts_from(&made.0, &tensors);
    let got = Engine::for_model::<MadeUp>()
        .with_tensors(folder.stored_as::<Dense>())
        .on(&cores())
        .build();
    let error = got.err().expect("refused");
    assert_matches!(
        cause::<ModelError>(&error),
        ModelError::ExpertFolder("made-up")
    );
}

#[test]
fn a_folder_the_family_cant_load_is_refused_saying_why() {
    // A config that isn't JSON.
    let broken = MadeUp::folder();
    fs::write(broken.0.join("config.json"), "{ not json").unwrap();
    refused(&broken);
    // One the family's parser doesn't read: it names the family.
    let unread = MadeUp::folder();
    fs::write(unread.0.join("config.json"), r#"{"vocab": "many"}"#).unwrap();
    let error = refused(&unread);
    assert_matches!(
        error,
        BuildError::Model(ModelError::Family {
            family: "made-up",
            ..
        })
    );
    // Sizes that don't fit each other, or no heads at all.
    for heads in [3, 0] {
        let odd = Config {
            heads,
            ..Config::dense()
        };
        let error = refused(&testing::folder_of(&odd, DENSE, |_| false));
        assert_matches!(cause(&error), testing::ModelError::Configuration { config } if config.heads == heads);
    }
    // A tensor the model reads that the folder lacks is named.
    let lacking = testing::folder_of(&Config::dense(), DENSE, |name| name == "norm.weight");
    let error = refused(&lacking);
    assert_matches!(cause(&error), TensorError::Missing { name } if name == "norm.weight");
}

/// The engine's end ids of the model in `made`.
fn ends(made: &Made) -> Vec<u32> {
    let tensors = Checkpoint::read(&made.0).unwrap();
    let mut ready = Engine::for_model::<MadeUp>()
        .with_tensors(Tensors::new(&made.0, &tensors).stored_as::<Dense>())
        .on(&cores())
        .build()
        .unwrap();
    ready.engine().ends().to_vec()
}

#[test]
fn the_engine_ends_where_the_checkpoint_says() {
    // The model's own, from its config.
    let made = MadeUp::folder();
    assert_eq!(ends(&made), [made::END]);
    // The checkpoint's generation settings, if it has them, in their place.
    fs::write(
        made.0.join("generation_config.json"),
        json!({"eos_token_id": [7, 9]}).to_string(),
    )
    .unwrap();
    assert_eq!(ends(&made), [7, 9]);
    // Ends that aren't ids fail.
    fs::write(
        made.0.join("generation_config.json"),
        json!({"eos_token_id": "</s>"}).to_string(),
    )
    .unwrap();
    let error = refused(&made);
    assert_matches!(
        cause::<SettingsFileError>(&error),
        SettingsFileError::EndToken { document: "generation_config.json", value } if **value == "</s>"
    );
}

/// `new` greedy picks of `engine` after `prompt`, or as many as come before it ends.
fn greedy(engine: &mut impl TokenEngine, prompt: &[u32], new: usize) -> Vec<u32> {
    let chooser = Chooser::greedy();
    engine.read(prompt, &chooser, &Limit::None).unwrap();
    let mut ids = Vec::new();
    for _ in 0..new {
        let pick = engine.decode(&chooser, &Limit::None).unwrap().token;
        ids.push(pick);
        if engine.ends().contains(&pick) {
            break;
        }
    }
    ids
}

/// A request for the most likely token each time.
fn most_likely() -> Choosing {
    Choosing {
        temperature: Some(0.0),
        ..Choosing::default()
    }
}

#[test]
fn raw_text_goes_through_the_familys_tokenizer() {
    let made = MadeUp::folder();
    let tensors = Checkpoint::read(&made.0).unwrap();
    let mut ready = Engine::for_model::<MadeUp>()
        .with_tensors(Tensors::new(&made.0, &tensors).stored_as::<Dense>())
        .on(&cores())
        .with_tokenizer()
        .build()
        .unwrap();
    let text = "The made-up model reads this.";
    let prompt = (ready.text().tokens())
        .encode(text, Specials::Plain)
        .unwrap();
    assert_eq!(prompt, text.bytes().map(u32::from).collect::<Vec<_>>());
    let completion = ready.complete(text, &most_likely(), Some(NEW)).unwrap();
    assert_eq!(completion.prompt, prompt);
    // The ids are those the engine gives for the prompt's ids, with no text files.
    let mut ids = Engine::for_model::<MadeUp>()
        .with_tensors(Tensors::new(&made.0, &tensors).stored_as::<Dense>())
        .on(&cores())
        .build()
        .unwrap();
    let want = greedy(ids.engine(), &prompt, NEW);
    assert_eq!(completion.reply, want);
    let ended = want.last().is_some_and(|last| *last == made::END);
    let shown = &want[..want.len() - usize::from(ended)];
    let tokens = ready.text().tokens();
    assert_eq!(completion.text, tokens.decode_kept(shown).unwrap());
    let finish = if ended {
        Finish::End(made::END)
    } else {
        Finish::Limit
    };
    assert_eq!(completion.finish, finish);
}

#[test]
fn a_tokenizer_is_read_from_the_folder_named_and_refused_where_there_is_none() {
    let made = MadeUp::folder();
    let tensors = Checkpoint::read(&made.0).unwrap();
    // The model's folder without its tokenizer's file.
    fs::remove_file(made.0.join(made::RANKS)).unwrap();
    let refused = Engine::for_model::<MadeUp>()
        .with_tensors(Tensors::new(&made.0, &tensors).stored_as::<Dense>())
        .on(&cores())
        .with_tokenizer()
        .build()
        .map(drop)
        .unwrap_err();
    assert_matches!(
        refused,
        BuildError::Text(TextError::Tokenizer { model: "made-up", path, .. })
            if path == made.0
    );
    // Another folder's, then.
    let text = Made::new("text");
    made::write_tokens(&text.0);
    let ready = Engine::for_model::<MadeUp>()
        .with_tensors(Tensors::new(&made.0, &tensors).stored_as::<Dense>())
        .on(&cores())
        .with_tokenizer_from(&text.0)
        .build()
        .unwrap();
    let ids = ready.text().tokens().encode("Hi", Specials::Plain).unwrap();
    assert_eq!(ids, [u32::from(b'H'), u32::from(b'i')]);
}

#[test]
fn raw_text_ends_as_its_engine_says() {
    let made = MadeUp::folder();
    let tensors = Checkpoint::read(&made.0).unwrap();
    let ready = Engine::for_model::<MadeUp>()
        .with_tensors(Tensors::new(&made.0, &tensors).stored_as::<Dense>())
        .on(&cores())
        .with_tokenizer()
        .build()
        .unwrap();
    let raw = ready.text();
    let written = "Hi <think>there";
    let script = raw.tokens().encode(written, Specials::Allowed).unwrap();
    // A model that writes `written`, then its end token: the ids keep it, the text doesn't.
    let ended = raw
        .complete(
            &mut Scripted::new(script.clone()),
            "Say hi.",
            &most_likely(),
            None,
        )
        .unwrap();
    let mut ids = script.clone();
    ids.push(made::END);
    assert_eq!(ended.reply, ids);
    assert_eq!(ended.text, written);
    assert_eq!(ended.finish, Finish::End(made::END));
    // No ids asked for: none decoded.
    let none = raw
        .complete(
            &mut Scripted::new(script),
            "Say hi.",
            &most_likely(),
            Some(0),
        )
        .unwrap();
    assert_eq!(
        (none.reply.len(), none.text.as_str(), none.finish),
        (0, "", Finish::Limit)
    );
}

#[test]
fn what_is_built_reports_and_ends_as_any_does() {
    let made = MadeUp::folder();
    let tensors = Checkpoint::read(&made.0).unwrap();
    let build = || {
        Engine::for_model::<MadeUp>()
            .with_tensors(Tensors::new(&made.0, &tensors).stored_as::<Dense>())
            .on(&cores())
            .build()
            .unwrap()
    };
    // Timed, it gives the same tokens, and says what it read.
    let mut ready = build();
    let want = greedy(ready.engine(), &PROMPT, NEW);
    let mut ready = build();
    let decoded = timed::decode(Ready::engine(&mut ready), &PROMPT, NEW).unwrap();
    assert_eq!(decoded.ids, want);
    assert_eq!((decoded.reused, decoded.read), (0, PROMPT.len()));
    assert_eq!(decoded.calls_ms.len(), want.len());
    // A dense model reads no tables and has no link: its report says so, and it ends with what its run came to.
    let report = Ready::report(&mut ready).unwrap();
    assert_eq!(report["tables"]["gathers"], 0, "{report}");
    let (outcome, link) = Ready::finish(ready, Ok(5)).unwrap();
    assert_eq!((outcome, link), (5, Value::Null));
    let failed = Ready::finish(build(), Err::<(), _>(Error::Busy));
    assert_matches!(failed, Err(Error::Busy));
}
