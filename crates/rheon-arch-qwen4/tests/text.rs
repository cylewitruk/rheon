//! Text through the builder on the CPU: with Qwen4's text files in the cache, its conversations' ids are those its authors' code
//! gives. Qwen4 without experts, made up, takes the checkpoint's text files: its authors' encoder, which needs their tokenizer's
//! whole vocabulary, so the ids are past the made-up model's and aren't run.

#![cfg(unix)]

use std::{fs, path::Path};

use rheon::{
    Engine,
    chat::{Conversation, Format as _, Settings},
    cpu::Backend,
    family::Tensors,
    quant_mlx::Affine,
    safetensors::Checkpoint,
    tokens,
};
use rheon_arch_qwen4::{family::Qwen4, testing::folder_of as qwen4_folder_of};
use rheon_testing::{fixtures, fixtures::Fixtures};
use serde_json::Value;

/// Each case of the shared conversations with the ids Qwen4's authors' code gives it (none where it refuses it), its thinking
/// settings mapped as their generator passes them.
fn cases(fixture_ids: &Value) -> Vec<(String, Conversation, Settings, Option<Vec<u32>>)> {
    let all = read(&Fixtures::of_crate("rheon-chat").path("conversations.json"));
    let tools = all["tools"].as_object().unwrap();
    (all["cases"].as_array().unwrap().iter())
        .map(|case| {
            let name = case["name"].as_str().unwrap();
            let ids = (fixture_ids[name].get("ids"))
                .map(|ids| serde_json::from_value(ids.clone()).unwrap());
            let tools = case["tools"]
                .as_str()
                .map_or(&[][..], |name| tools[name].as_array().unwrap());
            let conversation =
                Conversation::from_openai(case["messages"].as_array().unwrap(), tools).unwrap();
            let given = &case["settings"];
            let settings = Settings {
                thinking: given["enable_thinking"].as_bool(),
                reasoning_effort: given["reasoning_effort"].as_str().map(str::to_owned),
                keep_reasoning: given["preserve_thinking"].as_bool(),
                ..Settings::default()
            };
            (name.to_owned(), conversation, settings, ids)
        })
        .collect()
}

#[test]
#[ignore = "needs Qwen4's text files in the Hugging Face cache"]
fn a_conversations_ids_are_those_its_authors_code_gives() {
    let authors = read(&fixtures!().path("chat/chat.json"));
    let text = tokens::cached(
        authors["repo"].as_str().unwrap(),
        authors["revision"].as_str().unwrap(),
    );
    let made = qwen4_folder_of("dense", |_| false);
    // The made-up model's own ends are its; the checkpoint's generation settings give the engine the format's.
    fs::copy(
        text.join("generation_config.json"),
        made.0.join("generation_config.json"),
    )
    .unwrap();
    let tensors = Checkpoint::read(&made.0).unwrap();
    let ready = Engine::for_model::<Qwen4>()
        .with_tensors(Tensors::new(&made.0, &tensors).stored_as::<Affine>())
        .using_backend(Backend::new())
        .with_text_from(&text)
        .build()
        .unwrap();
    let format = ready.text().format();
    for (name, conversation, settings, ids) in cases(&authors["cases"]) {
        // A case without ids is one the authors' encoder refuses.
        let encoded = format
            .encode(&conversation, &settings)
            .map(|encoded| encoded.ids);
        match (encoded, ids) {
            (Ok(got), Some(ids)) => assert_eq!(got, ids, "{name}"),
            (Err(_), None) => assert!(authors["cases"][&name].get("error").is_some(), "{name}"),
            (got, ids) => panic!("{name}: {got:?} against {ids:?}"),
        }
    }
}

fn read(path: &Path) -> Value {
    serde_json::from_str(&fs::read_to_string(path).unwrap()).unwrap()
}
