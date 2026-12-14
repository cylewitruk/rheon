//! GLM-5 through the builder on the CPU, two ranks in one process: a routing rank that fails once it has linked, for a folder of
//! experts it doesn't read or for text files that end at other ids than its engine, lets the other rank go.

#![cfg(unix)]

use std::{
    fs,
    path::Path,
    sync::{Arc, atomic::Ordering},
    thread,
};

use rheon::{
    Engine,
    cpu::Backend,
    family::{Family as _, Folder},
    safetensors::Checkpoint,
    testing::{Seen, Watched},
    transport::inproc,
};
use rheon_arch_glm5::{
    family::{Glm5, Settings},
    testing::{TEXT_FILES, folder as glm5_folder, text_folder as glm5_text_folder},
};
use rheon_testing::fixtures;

/// Runs a rank that serves experts from the folder `helper`, and a routing rank of `lead`, reading its text files from `text` if
/// given, each with what `settings` gives, that fails: it has linked first, tells the other rank to stop, then closes the link. Why
/// it failed.
fn fails_after_linking(
    helper: &Path,
    lead: &Folder<'_, Checkpoint<Vec<u8>>>,
    text: Option<&Path>,
    settings: impl Fn() -> Settings + Sync,
) -> String {
    let (asks, answers) = inproc::link();
    let seen = Arc::new(Seen::default());
    let tensors = Checkpoint::read(helper).unwrap();
    let (got, served) = thread::scope(|scope| {
        let serving = scope.spawn(|| {
            Engine::builder()
                .with_backend(Backend::new())
                .with_model::<Glm5, _>(Folder::new(helper, &tensors))
                .with_settings(settings())
                .serving(move |_: &_, _: &_| Ok(answers))
                .serve_experts()
        });
        let watched = Arc::clone(&seen);
        let connect = move |_: &_, _: &_| {
            watched.made.store(true, Ordering::Relaxed);
            Ok(Watched(asks, watched))
        };
        let builder = Engine::builder()
            .with_backend(Backend::new())
            .with_model::<Glm5, _>(Folder { ..*lead })
            .with_settings(settings());
        let routing = match text {
            Some(text) => (builder.with_text_from(text).routing(connect).build()).map(drop),
            None => builder.routing(connect).build().map(drop),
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
    let lead = Folder {
        experts: Some((glm5.0.as_path(), &tensors)),
        ..Folder::new(&glm5.0, &tensors)
    };
    let settings = || {
        let layers = Glm5::layers().change("store.slots=15").unwrap();
        Glm5::settings(layers.change("store.gib=1").unwrap())
            .unwrap()
            .settings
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
        let mut layers = Glm5::layers();
        for change in ["store.gib=1", "store.slots=15", "model.drafts=false"] {
            layers = layers.change(change).unwrap();
        }
        Glm5::settings(layers).unwrap().settings
    };
    let lead = Folder::new(&glm5.0, &tensors);
    let got = fails_after_linking(&glm5.0, &lead, Some(&text.0), settings);
    assert!(got.contains("the engine ends at"), "{got}");
}
