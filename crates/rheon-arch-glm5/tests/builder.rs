//! GLM-5 through the builder on the CPU: experts loaded first, and those that stay, change no byte; and, two ranks in one process, a
//! routing rank that fails once it has linked, for a folder of experts it doesn't read or for text files that end at other ids than
//! its engine, lets the other rank go; and three and four ranks that hold parts of its experts give one rank's bytes.

#![cfg(unix)]

use std::{
    collections::BTreeMap,
    fs,
    path::Path,
    sync::{Arc, atomic::Ordering},
    thread,
};

use rheon::{
    Engine, Result,
    builder::Served,
    cpu::Backend,
    family::Tensors,
    quant_mlx::Affine,
    safetensors::{Checkpoint, Safetensors, write},
    settings::{Layers, Settings},
    testing::{Seen, Watched, picks},
    transport::inproc,
};
use rheon_arch_glm5::{
    family::{Glm5, REFERENCE},
    testing::{TEXT_FILES, folder as glm5_folder, text_folder as glm5_text_folder},
};
use rheon_testing::{fixtures, folder::Folder};
use serde_json::Value;

/// `load`'s settings are every routed model's: GLM-5's routes land all the same, over experts that are there.
#[test]
fn experts_loaded_first_or_held_for_good_change_no_byte() {
    let glm5 = glm5_folder();
    let tensors = Checkpoint::read(&glm5.0).unwrap();
    let run = |changes: &[&str]| {
        let mut layers = Layers::new().toml(REFERENCE);
        for change in ["store.gib=1", "store.slots=15", "model.drafts=false"]
            .iter()
            .chain(changes)
        {
            layers = layers.change(change).unwrap();
        }
        let mut ready = Engine::for_model::<Glm5>()
            .with_tensors(Tensors::new(&glm5.0, &tensors).stored_as::<Affine>())
            .using_backend(Backend::new())
            .with_settings(layers.settings().unwrap())
            .build()
            .unwrap();
        let guesses = ready.guessed().is_some();
        let [lands, _] = ready.landings().unwrap();
        let got = picks(ready.engine(), &[1, 7, 3, 2, 8, 4], 8);
        ready.finish(Ok(())).unwrap();
        (got, guesses, lands)
    };
    let (want, guesses, lands) = run(&[]);
    assert!(guesses && lands > 0);
    let (preloaded, ..) = run(&["load.preload=true"]);
    assert_eq!(preloaded, want);
    let stay = run(&["load.preload=true", "load.stay=true"]);
    assert_eq!(stay, (want, false, lands));
}

/// Runs a rank that serves experts from the folder `helper`, and a routing rank of `lead`, reading its text files from `text` if
/// given, each with what `settings` gives, that fails: it has linked first, tells the other rank to stop, then closes the link. Why
/// it failed.
fn fails_after_linking(
    helper: &Path,
    lead: &Tensors<'_, Checkpoint<Vec<u8>>>,
    text: Option<&Path>,
    settings: impl Fn() -> Settings + Sync,
) -> String {
    let (asks, answers) = inproc::link();
    let seen = Arc::new(Seen::default());
    let tensors = Checkpoint::read(helper).unwrap();
    let (got, served) = thread::scope(|scope| {
        let serving = scope.spawn(|| {
            Engine::for_model::<Glm5>()
                .with_tensors(Tensors::new(helper, &tensors).stored_as::<Affine>())
                .using_backend(Backend::new())
                .with_settings(settings())
                .serving_over(answers)
                .serve_experts()
        });
        let link = Watched(asks, Arc::clone(&seen));
        let builder = Engine::for_model::<Glm5>()
            .with_tensors(lead.stored_as::<Affine>())
            .using_backend(Backend::new())
            .with_settings(settings());
        let routing = match text {
            Some(text) => (builder
                .with_text_from(text)
                .routing_over(link, |ranks| ranks)
                .build())
            .map(drop),
            None => builder.routing_over(link, |ranks| ranks).build().map(drop),
        };
        (routing, serving.join().unwrap())
    });
    let flags = [&seen.made, &seen.stopped, &seen.closed].map(|flag| flag.load(Ordering::Relaxed));
    assert_eq!(flags, [true; 3]);
    let served = served.unwrap_err().to_string();
    assert!(served.contains("stopped first"), "{served}");
    got.unwrap_err().to_string()
}

/// A folder of experts that GLM-5 doesn't read is refused once the routing rank has linked.
#[test]
fn a_routing_rank_refusing_its_folder_lets_the_other_go() {
    let glm5 = glm5_folder();
    let tensors = Checkpoint::read(&glm5.0).unwrap();
    let lead = Tensors::new(&glm5.0, &tensors).experts_from(&glm5.0, &tensors);
    let settings = || {
        let room = "[store]\ngib = 1\nslots = 15";
        let layers = Layers::new().toml(REFERENCE).toml(room);
        layers.settings().unwrap()
    };
    let got = fails_after_linking(&glm5.0, &lead, None, settings);
    assert!(got.contains("glm5 reads no folder of experts"), "{got}");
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
    let settings = || {
        let mut layers = Layers::new().toml(REFERENCE);
        for change in ["store.gib=1", "store.slots=15", "model.drafts=false"] {
            layers = layers.change(change).unwrap();
        }
        layers.settings().unwrap()
    };
    let lead = Tensors::new(&glm5.0, &tensors);
    let got = fails_after_linking(&glm5.0, &lead, Some(&text.0), settings);
    assert!(got.contains("the engine ends at"), "{got}");
}

/// GLM-5's folder, whose model has a layer that guesses further ahead, without the tensors that `lacks` names.
fn part(lacks: impl Fn(&str) -> bool) -> Folder {
    let folder = glm5_folder();
    let path = folder.0.join("config.json");
    let mut config: Value = serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
    config["text_config"]["num_nextn_predict_layers"] = 1.into();
    fs::write(&path, config.to_string()).unwrap();
    let path = folder.0.join("model.safetensors");
    let file = Safetensors::read(&path).unwrap();
    let kept = file.names().filter(|name| !lacks(name));
    let kept = kept.map(|name| (name, file.get(name).unwrap()));
    fs::write(&path, write(kept, &BTreeMap::new()).unwrap()).unwrap();
    folder
}

/// Whether `name` is of an expert of layer `layer`, and of one that `held` doesn't name.
fn lacks(name: &str, layer: usize, held: &[usize]) -> bool {
    let of = format!("layers.{layer}.mlp.experts.");
    let expert = name
        .split_once(&of)
        .and_then(|(_, rest)| rest.split_once('.'));
    expert.is_some_and(|(expert, _)| !held.contains(&expert.parse().unwrap()))
}

/// What a routing rank of `lead` says that serving ranks of `helpers` run experts for, each rank guessing tokens if `drafts`, and what
/// each of these did, or why each failed. Alone if there are none.
fn ranks(lead: &Path, helpers: &[&Path], drafts: bool) -> (Result<Vec<u8>>, Vec<Result<Served>>) {
    let settings = || {
        let drafts = format!("model.drafts={drafts}");
        let changes = [
            "store.gib=1",
            "store.slots=15",
            "placement.helper_share=0.3",
            &drafts,
        ];
        let layers = (changes.iter()).try_fold(Layers::new().toml(REFERENCE), |layers, change| {
            layers.change(change)
        });
        layers.unwrap().settings().unwrap()
    };
    let tensors = Checkpoint::read(lead).unwrap();
    let routing = || {
        Engine::for_model::<Glm5>()
            .with_tensors(Tensors::new(lead, &tensors).stored_as::<Affine>())
            .using_backend(Backend::new())
            .with_settings(settings())
    };
    let prompt = [1, 7, 3, 2, 8, 4];
    if helpers.is_empty() {
        let got = routing().build().and_then(|mut ready| {
            let got = picks(ready.engine(), &prompt, 8);
            ready.finish(Ok(got))
        });
        return (got, Vec::new());
    }
    let (asks, answers): (Vec<_>, Vec<_>) = helpers.iter().map(|_| inproc::link()).unzip();
    thread::scope(|scope| {
        let serving: Vec<_> = (helpers.iter().zip(answers))
            .map(|(dir, link)| {
                scope.spawn(move || {
                    let tensors = Checkpoint::read(dir).unwrap();
                    Engine::for_model::<Glm5>()
                        .with_tensors(Tensors::new(dir, &tensors).stored_as::<Affine>())
                        .using_backend(Backend::new())
                        .with_settings(settings())
                        .serving_over(link)
                        .serve_experts()
                })
            })
            .collect();
        let got = routing().routing_over(asks, |ranks| ranks).build();
        let got = got.and_then(|mut ready| {
            let got = picks(ready.engine(), &prompt, 8);
            ready.finish(Ok(got))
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
    let why = got.unwrap_err().to_string();
    assert!(why.contains("layer 3's expert 0"), "{why}");
    for served in served {
        let why = served.unwrap_err().to_string();
        assert!(why.contains("stopped first"), "{why}");
    }
}
