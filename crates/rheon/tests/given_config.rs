//! The made-up models given their config in code, on the CPU: the same config from a file and from code runs alike, a setting the
//! tensors allow is taken by `override_config` alone, and a shape they don't have by neither; a
//! `config.json` that isn't JSON is refused and one the family can't read is overridden; a reply ends at `generation_config.json`'s end
//! tokens, else at the given config's, in the engine and the chat format alike; and ranks agree on the config each selected.

#![cfg(unix)]

use rheon::Error;
use rheon::builder::parts::AgreementError;
use rheon::testing::rejection;
use rheon_testing::cause;
use std::{assert_matches, fs, path::Path, thread};

use rheon::{
    Dense, Engine,
    builder::{BuildError, BuildResult, ExpertChoices, LinkedExperts, ModelError, Served},
    chat::{Format as _, testing as made},
    cpu::Backend,
    family::{ConfigSource, Tensors},
    safetensors::Checkpoint,
    settings::{Layers, Settings},
    testing::{
        Config, MadeUp, MadeUpRelease, MadeUpRouted, ROUTED_PRESET,
        given::{Configs, holds_given_config, sourced, stepped, without_config},
        picks,
    },
    transport::inproc,
};
use rheon_testing::folder::Folder as Made;
use serde_json::json;

/// The prompt every run reads.
const PROMPT: [u32; 10] = [1, 70, 33, 202, 8, 104, 6, 1, 33, 250];
/// Tokens decoded after it, at most.
const NEW: usize = 12;

/// The routed model's preset.
fn preset() -> Settings {
    Layers::new().toml(ROUTED_PRESET).settings().unwrap()
}

/// The dense model of `dir`, its config taken as `source` says: what it scores and keeps of a prompt, and decodes after it.
fn dense(dir: &Path, source: ConfigSource<Config>) -> BuildResult<Vec<u8>> {
    let tensors = Checkpoint::read(dir)?;
    let builder = Engine::for_model::<MadeUp>()
        .with_tensors(Tensors::new(dir, &tensors).stored_as::<Dense>())
        .using_backend(Backend::new());
    let mut ready = sourced(builder, source).build()?;
    let model = ready.engine().model();
    let mut got = stepped(
        &Backend::new(),
        (model, model.config()),
        model.state()?,
        &PROMPT,
    );
    got.extend(picks(ready.engine(), &PROMPT, NEW));
    ready.finish(Ok(got)).map_err(Into::into)
}

/// The routed model of `dir` alone, its config taken as `source` says once its experts are chosen for: what it scores and keeps of a
/// prompt, and apart, what it picks after it.
fn routed(dir: &Path, source: ConfigSource<Config>) -> BuildResult<(Vec<u8>, Vec<u8>)> {
    let tensors = Checkpoint::read(dir)?;
    let builder = Engine::for_model::<MadeUpRouted>()
        .with_tensors(Tensors::new(dir, &tensors).stored_as::<Dense>())
        .using_backend(Backend::new())
        .with_settings(preset())
        .with_experts(ExpertChoices::without_guesses);
    let mut ready = sourced(builder, source).build()?;
    let model = ready.engine().model();
    let kept = stepped(
        &Backend::new(),
        (model, model.config()),
        model.state()?,
        &PROMPT,
    );
    let picked = picks(ready.engine(), &PROMPT, NEW);
    ready.finish(Ok((kept, picked))).map_err(Into::into)
}

#[test]
fn the_dense_model_holds_to_a_config_given_in_code() {
    let made = MadeUp::folder();
    let read = Config::dense();
    let configs = Configs {
        allowed: Config {
            clamp: Some(0.25),
            ..read.clone()
        },
        shape: Config {
            inner: 32,
            ..read.clone()
        },
        tensor: "layers.0.feed.gate",
        read,
    };
    holds_given_config(&made.0, &configs, dense);
}

#[test]
fn the_routed_model_holds_to_a_config_given_in_code_after_its_experts_are_chosen() {
    let made = MadeUpRouted::folder();
    let read = Config::routed();
    let configs = Configs {
        allowed: Config {
            clamp: Some(0.25),
            ..read.clone()
        },
        shape: Config {
            inner: 32,
            ..read.clone()
        },
        tensor: "layers.0.experts.0.gate",
        read: read.clone(),
    };
    holds_given_config(&made.0, &configs, routed);

    // Rows that pick three: a setting the tensors allow too.
    let three = Config { top: 3, ..read };
    let refused = routed(&made.0, ConfigSource::Given(three.clone())).unwrap_err();
    assert_matches!(refused, BuildError::Model(ModelError::Conflict(path)) if path == made.0);
    let want = routed(&made.0, ConfigSource::Read).unwrap();
    assert_ne!(
        routed(&made.0, ConfigSource::Overridden(three)).unwrap(),
        want
    );

    // Given before its experts are chosen for, it is the same.
    let tensors = Checkpoint::read(&made.0).unwrap();
    let mut ready = Engine::for_model::<MadeUpRouted>()
        .with_tensors(Tensors::new(&made.0, &tensors).stored_as::<Dense>())
        .using_backend(Backend::new())
        .with_settings(preset())
        .with_config(Config::routed())
        .with_experts(ExpertChoices::without_guesses)
        .build()
        .unwrap();
    assert_eq!(picks(ready.engine(), &PROMPT, NEW), want.1);
    ready.finish(Ok(())).unwrap();
}

#[test]
fn a_release_given_its_config_is_held_to_its_sizes() {
    let made = MadeUpRouted::folder();
    let tensors = Checkpoint::read(&made.0).unwrap();
    let built = |config: Config| {
        Engine::for_model::<MadeUpRelease>()
            .with_tensors(Tensors::new(&made.0, &tensors).stored_as::<Dense>())
            .using_backend(Backend::new())
            .with_settings(preset())
            .override_config(config)
            .build()
            .and_then(|ready| ready.finish(Ok(())).map_err(Into::into))
    };
    built(Config::routed()).unwrap();
    let three = Config {
        top: 3,
        ..Config::routed()
    };
    let error = built(three).unwrap_err();
    assert_matches!(
        cause(cause::<Error>(&error)),
        ModelError::Size {
            model: "Made-Up-6x2",
            ..
        }
    );
}

#[test]
fn a_config_json_is_json_and_one_the_family_cant_read_is_overridden() {
    let made = MadeUp::folder();
    let want = dense(&made.0, ConfigSource::Read).unwrap();
    let read = Config::dense();

    // Not JSON: refused by both, as the format reads it for quantization.
    fs::write(made.0.join("config.json"), "not json").unwrap();
    for source in [
        ConfigSource::Given(read.clone()),
        ConfigSource::Overridden(read.clone()),
    ] {
        assert_matches!(
            dense(&made.0, source).map(drop),
            Err(BuildError::Model(ModelError::Document(_)))
        );
    }

    // JSON the family can't read: given, refused; overridden, taken.
    fs::write(
        made.0.join("config.json"),
        json!({"model_type": "made_up"}).to_string(),
    )
    .unwrap();
    let refused = dense(&made.0, ConfigSource::Given(read.clone())).unwrap_err();
    assert_matches!(refused, BuildError::Model(ModelError::Given(source))
        if matches!(*source, ModelError::Family { ref path, .. } if path == &made.0.join("config.json")));
    assert_eq!(
        dense(&made.0, ConfigSource::Overridden(read)).unwrap(),
        want
    );
}

/// What the routed model of `dir`, its config taken as `source` says, ends at: the engine's end tokens and its chat format's, read
/// from `text`'s folder if given.
fn ends(dir: &Path, text: Option<&Path>, source: ConfigSource<Config>) -> (Vec<u32>, Vec<u32>) {
    let tensors = Checkpoint::read(dir).unwrap();
    let builder = Engine::for_model::<MadeUpRouted>()
        .with_tensors(Tensors::new(dir, &tensors).stored_as::<Dense>())
        .using_backend(Backend::new())
        .with_settings(preset());
    let ready = sourced(builder.with_text_from(text.unwrap_or(dir)), source).build();
    let mut ready = ready.unwrap();
    let engine = ready.engine().ends().to_vec();
    let format = ready.text().format().defaults().end_ids().to_vec();
    ready.finish(Ok(())).unwrap();
    (engine, format)
}

#[test]
fn a_reply_ends_at_generation_configs_ends_else_the_given_configs() {
    let made = MadeUpRouted::folder();
    let generation = made.0.join("generation_config.json");
    let ending = |ids: &[u32]| Config {
        ends: ids.to_vec(),
        ..Config::routed()
    };
    let at = |id: u32| (vec![id], vec![id]);

    // Read, or given as read: config.json's.
    assert_eq!(ends(&made.0, None, ConfigSource::Read), at(made::END));
    let read = ConfigSource::Given(Config::routed());
    assert_eq!(ends(&made.0, None, read), at(made::END));

    // Overridden: the given config's over config.json's, generation_config.json's over both.
    assert_eq!(
        ends(&made.0, None, ConfigSource::Overridden(ending(&[9]))),
        at(9)
    );
    fs::write(&generation, json!({"eos_token_id": [7]}).to_string()).unwrap();
    assert_eq!(
        ends(&made.0, None, ConfigSource::Overridden(ending(&[9]))),
        at(7)
    );

    // Given without a config.json: the given config's.
    fs::remove_file(&generation).unwrap();
    let bare = without_config(&made.0);
    assert_eq!(
        ends(&bare.0, None, ConfigSource::Given(ending(&[9]))),
        at(9)
    );

    // A text folder of its own, with no settings, ends as the given config.
    let text = Made::new("text");
    made::write_tokens(&text.0);
    let overridden = ConfigSource::Overridden(ending(&[9]));
    assert_eq!(ends(&made.0, Some(&text.0), overridden), at(9));

    // Empty ends end nowhere, said in generation_config.json or by the config; absent, the chat format's own are said.
    fs::write(&generation, json!({"eos_token_id": []}).to_string()).unwrap();
    assert_eq!(ends(&made.0, None, ConfigSource::Read), (vec![], vec![]));
    fs::remove_file(&generation).unwrap();
    let none = ConfigSource::Overridden(ending(&[]));
    assert_eq!(ends(&made.0, None, none), (vec![], vec![]));
    assert_eq!(
        ends(&made.0, Some(&text.0), ConfigSource::Read),
        at(made::END)
    );
}

#[test]
fn raw_texts_defaults_end_as_the_engine_does() {
    let made = MadeUpRouted::folder();
    let tensors = Checkpoint::read(&made.0).unwrap();
    let ready = Engine::for_model::<MadeUpRouted>()
        .with_tensors(Tensors::new(&made.0, &tensors).stored_as::<Dense>())
        .using_backend(Backend::new())
        .with_settings(preset())
        .with_tokenizer()
        .override_config(Config {
            ends: vec![9],
            ..Config::routed()
        })
        .build();
    let mut ready = ready.unwrap();
    assert_eq!(ready.engine().ends(), [9]);
    assert_eq!(ready.text().defaults().ends, Some(vec![9]));
    ready.finish(Ok(())).unwrap();
}

/// The rank that routes over `lead`'s folder and a rank that serves over `helper`'s, each of the config its source selects, in one
/// process: the routing rank's picks, and what the serving rank did, or why each failed.
fn two_ranks(
    (lead, lead_config): (&Path, ConfigSource<Config>),
    (helper, helper_config): (&Path, ConfigSource<Config>),
) -> (BuildResult<Vec<u8>>, BuildResult<Served>) {
    let (requester, server) = inproc::link();
    let (lead_tensors, helper_tensors) = (
        Checkpoint::read(lead).unwrap(),
        Checkpoint::read(helper).unwrap(),
    );
    thread::scope(|scope| {
        let serving = scope.spawn(|| {
            let builder = Engine::for_model::<MadeUpRouted>()
                .with_tensors(Tensors::new(helper, &helper_tensors).stored_as::<Dense>())
                .using_backend(Backend::new())
                .with_settings(preset());
            sourced(builder, helper_config)
                .serving_over(server)
                .serve_experts()
        });
        let builder = Engine::for_model::<MadeUpRouted>()
            .with_tensors(Tensors::new(lead, &lead_tensors).stored_as::<Dense>())
            .using_backend(Backend::new())
            .with_settings(preset());
        let routing = sourced(builder, lead_config)
            .with_experts(|experts| experts.provided_by(LinkedExperts::over(requester)))
            .build()
            .and_then(|mut ready| {
                let got = picks(ready.engine(), &PROMPT, NEW);
                ready.finish(Ok(got)).map_err(Into::into)
            });
        (routing, serving.join().unwrap())
    })
}

#[test]
fn ranks_agree_on_the_config_each_selected() {
    let made = MadeUpRouted::folder();
    let bare = without_config(&made.0);
    // What the model alone picks.
    let (_, want) = routed(&made.0, ConfigSource::Read).unwrap();
    let read = Config::routed();
    let clamped = Config {
        clamp: Some(0.25),
        ..read.clone()
    };

    // Read, given or overridden as the file reads, and a serving rank without a file: one rank's bytes.
    for (lead, helper) in [
        (
            ConfigSource::Given(read.clone()),
            (&made, ConfigSource::Read),
        ),
        (
            ConfigSource::Overridden(read.clone()),
            (&bare, ConfigSource::Given(read.clone())),
        ),
        (
            ConfigSource::Read,
            (&made, ConfigSource::Overridden(read.clone())),
        ),
    ] {
        let (got, served) = two_ranks((&made.0, lead), (&helper.0.0, helper.1));
        assert_eq!(got.unwrap(), want);
        served.unwrap();
    }

    // The rank that routes has no file to tell of a config that differs from it.
    let (got, served) = two_ranks(
        (&made.0, ConfigSource::Overridden(clamped.clone())),
        (&made.0, ConfigSource::Overridden(clamped.clone())),
    );
    assert_matches!(cause(&got.unwrap_err()), AgreementError::Different);
    assert!(served.is_err());

    // One that serves another config is refused by both.
    let (got, served) = two_ranks(
        (&made.0, ConfigSource::Read),
        (&made.0, ConfigSource::Overridden(clamped)),
    );
    let local = rejection((got, served));
    assert_matches!(cause(&local), AgreementError::Model);
}
