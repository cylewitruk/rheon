//! Text through the builder on the CPU, with the made-up GLM-5 and a tokenizer written for the test (`fixtures/text`, from its
//! `generate.py`) beside GLM-5's template: a conversation's ids are those transformers gives; a reply comes apart as GLM-5's reader
//! reads it; the raw path reads the rendered text without a template and replies as the chat path does; with no text files the
//! engine takes ids and replies the same; the engine's end ids must be the format's. With Qwen4's text files in the cache, its
//! conversations' ids are those its authors' code gives.

#![cfg(all(
    unix,
    feature = "builder",
    feature = "chat",
    feature = "cpu",
    feature = "glm5",
    feature = "quant-mlx"
))]

use std::{
    assert_matches, fs,
    path::{Path, PathBuf},
};

use rheon::{
    Engine,
    chat::{Choosing, Conversation, Finish, Format as _, Reply, Request, Settings},
    cpu::Backend,
    family::{Family as _, Folder},
    glm5::chat,
    ready::{
        builder::ReadyAlone,
        glm5::{Glm5, Settings as Glm5Settings},
        text::Chat,
    },
    safetensors::Checkpoint,
    sample::{Chooser, Limit, TokenEngine},
    tokens::Specials,
};
use rheon_arch_glm5::testing::{TEXT_FILES as ALL, text_folder};
use rheon_chat::testing::{self as made, Scripted};
use rheon_testing::{fixtures, fixtures::Fixtures, folder::Folder as Made};
use serde_json::{Value, json};

/// Ids decoded after each prompt, at most.
const NEW: usize = 8;

fn read(path: &Path) -> Value {
    serde_json::from_str(&fs::read_to_string(path).unwrap()).unwrap()
}

/// The file `name` of the text fixtures.
fn text_fixture(name: &str) -> PathBuf {
    fixtures!().path("text").join(name)
}

/// The made-up GLM-5 with the text files `files`.
fn folder(files: &[&str]) -> Made {
    text_folder(&fixtures!().path("text"), files)
}

/// What transformers made of each conversation with the tokenizer written for the test.
fn expected() -> Value {
    read(&text_fixture("text.json"))
}

/// The reference's tuning, with room for every expert, without its extra layer.
fn settings() -> Glm5Settings {
    let mut layers = Glm5::layers();
    for change in ["store.gib=1", "store.slots=15", "model.drafts=false"] {
        layers = layers.change(change).unwrap();
    }
    Glm5::settings(layers).unwrap().settings
}

/// Each conversation of `rheon-chat`'s shared cases, its settings passed as template arguments, as the generator passes them.
fn cases() -> Vec<(String, Conversation, Settings)> {
    let all = read(&Fixtures::of_crate("rheon-chat").path("conversations.json"));
    let tools = all["tools"].as_object().unwrap();
    (all["cases"].as_array().unwrap().iter())
        .map(|case| {
            let tools = case["tools"]
                .as_str()
                .map_or(&[][..], |name| tools[name].as_array().unwrap());
            let conversation =
                Conversation::from_openai(case["messages"].as_array().unwrap(), tools).unwrap();
            let settings = Settings {
                template_args: case["settings"].as_object().cloned().unwrap_or_default(),
                ..Settings::default()
            };
            (
                case["name"].as_str().unwrap().to_owned(),
                conversation,
                settings,
            )
        })
        .collect()
}

/// A greedy request of `conversation` with `settings`, at most [`NEW`] ids.
fn request(conversation: Conversation, settings: Settings) -> Request {
    Request {
        conversation,
        settings,
        choosing: Choosing {
            temperature: Some(0.0),
            ..Choosing::default()
        },
        max_tokens: Some(NEW),
        ..Request::default()
    }
}

/// The case named `name`.
fn case(name: &str) -> (Conversation, Settings) {
    let (_, conversation, settings) = cases().into_iter().find(|(n, ..)| n == name).unwrap();
    (conversation, settings)
}

#[test]
fn a_conversations_ids_are_those_transformers_gives() {
    let made = folder(&ALL);
    let tensors = Checkpoint::read(&made.0).unwrap();
    let mut ready = Engine::builder()
        .with_backend(Backend::new())
        .with_model::<Glm5, _>(Folder::new(&made.0, &tensors))
        .with_settings(settings())
        .with_text()
        .build()
        .unwrap();
    let expected = expected();
    for (name, conversation, settings) in cases() {
        let want = &expected["cases"][&name];
        let mut request = request(conversation, settings);
        request.max_tokens = Some(1);
        match (ready.run(&request, |_| {}), want.get("error")) {
            (Ok(report), None) => {
                // A developer message, which the template doesn't render, is sent as a system one.
                let ids = want.get("as_system").unwrap_or(&want["ids"]);
                let ids: Vec<u32> = serde_json::from_value(ids.clone()).unwrap();
                assert_eq!(report.prompt, ids, "{name}");
            }
            (Err(error), Some(_)) => {
                assert!(error.to_string().contains("template"), "{name}: {error}");
            }
            (got, _) => panic!("{name}: {got:?} against {want}"),
        }
    }
}

/// GLM-5 made up with every text file, through the chat path.
fn chatting(
    made: &Made,
    tensors: &Checkpoint<Vec<u8>>,
) -> ReadyAlone<Backend, Glm5, Chat<chat::Glm5>> {
    Engine::builder()
        .with_backend(Backend::new())
        .with_model::<Glm5, _>(Folder::new(&made.0, tensors))
        .with_settings(settings())
        .with_text()
        .build()
        .unwrap()
}

#[test]
fn a_reply_comes_apart_as_glm5s_reader_reads_it() {
    let made = folder(&ALL);
    let tensors = Checkpoint::read(&made.0).unwrap();
    let ready = chatting(&made, &tensors);
    let text = ready.text();
    let tokens = text.format().tokens();
    let written = "Let me check.</think>Sure.<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call>";
    let script = tokens.encode(written, Specials::Allowed).unwrap();
    // A model that writes `written`, then ends.
    let mut model = Scripted::new(script);
    let (conversation, settings) = case("tools_offered");
    let request = Request {
        max_tokens: None,
        ..request(conversation, settings)
    };
    let mut events = Vec::new();
    let report = (text.run(&mut model, &request, |event| events.push(event))).unwrap();
    // Parallel calls are off: the reply ends at its first.
    assert_matches!(report.finish, Finish::FirstCall);
    let reply = Reply::from_events(events);
    assert_eq!(reply.reasoning().as_deref(), Some("Let me check."));
    assert_eq!(reply.content().as_deref(), Some("Sure."));
    let calls: Vec<_> = reply
        .calls()
        .map(|call| (call.name.as_str(), &call.arguments, &call.problems))
        .collect();
    let arguments = json!({"city": "Paris"});
    assert_eq!(
        calls,
        [(
            "get_weather",
            arguments.as_object().unwrap(),
            &Vec::<String>::new()
        )]
    );

    let mut model = Scripted::new(
        tokens
            .encode("Hmm.</think>Bonjour.", Specials::Allowed)
            .unwrap(),
    );
    let answer = text.reply_to(&mut model, "Say hello in French.").unwrap();
    assert_eq!(answer.reply.reasoning().as_deref(), Some("Hmm."));
    assert_eq!(answer.reply.content().as_deref(), Some("Bonjour."));
    assert_eq!(answer.report.finish, Finish::End(made::END));
}

/// The greedy reply of the chat path to the case named `name`, and its prompt's ids.
fn chat_reply(name: &str) -> (Vec<u32>, Vec<u32>) {
    let made = folder(&ALL);
    let tensors = Checkpoint::read(&made.0).unwrap();
    let mut ready = chatting(&made, &tensors);
    let (conversation, settings) = case(name);
    let report = ready.run(&request(conversation, settings), |_| {}).unwrap();
    assert_eq!(report.reply.len(), NEW);
    (report.prompt, report.reply)
}

#[test]
fn raw_text_takes_no_template_and_replies_as_chat_does() {
    let made = folder(&ALL[..3]);
    let tensors = Checkpoint::read(&made.0).unwrap();
    let refused = Engine::builder()
        .with_backend(Backend::new())
        .with_model::<Glm5, _>(Folder::new(&made.0, &tensors))
        .with_settings(settings())
        .with_text()
        .build()
        .map(drop)
        .unwrap_err()
        .to_string();
    assert!(refused.contains("no single chat template"), "{refused}");
    assert!(refused.contains("raw path (`with_tokenizer`)"), "{refused}");

    let mut ready = Engine::builder()
        .with_backend(Backend::new())
        .with_model::<Glm5, _>(Folder::new(&made.0, &tensors))
        .with_settings(settings())
        .with_tokenizer()
        .build()
        .unwrap();
    let want = &expected()["cases"]["plain"];
    let raw: Vec<u32> = serde_json::from_value(want["raw"].clone()).unwrap();
    let tokens = ready.text().tokens();
    assert_eq!(
        tokens.decode_kept(&raw).unwrap(),
        want["decoded"].as_str().unwrap()
    );
    let greedy = Choosing {
        temperature: Some(0.0),
        ..Choosing::default()
    };
    let completion = ready
        .complete(want["text"].as_str().unwrap(), &greedy, Some(NEW))
        .unwrap();
    assert_eq!(completion.prompt, raw);
    let (prompt, reply) = chat_reply("plain");
    assert_eq!(completion.prompt, prompt);
    assert_eq!(completion.reply, reply);
    assert_eq!(completion.finish, Finish::Limit);
    let text = ready.text().tokens().decode_kept(&reply).unwrap();
    assert_eq!(completion.text, text);
}

#[test]
fn raw_text_ends_as_the_engine_says() {
    let made = folder(&ALL);
    let tensors = Checkpoint::read(&made.0).unwrap();
    let ready = Engine::builder()
        .with_backend(Backend::new())
        .with_model::<Glm5, _>(Folder::new(&made.0, &tensors))
        .with_settings(settings())
        .with_tokenizer()
        .build()
        .unwrap();
    let raw = ready.text();
    let written = "Hi <think>there";
    let script = raw.tokens().encode(written, Specials::Allowed).unwrap();
    let greedy = Choosing {
        temperature: Some(0.0),
        ..Choosing::default()
    };
    // A model that writes `written`, then its end token: the ids keep it, the text doesn't.
    let ended =
        (raw.complete(&mut Scripted::new(script.clone()), "Say hi.", &greedy, None)).unwrap();
    let mut ids = script.clone();
    ids.push(made::END);
    assert_eq!(ended.reply, ids);
    assert_eq!(ended.text, written);
    assert_eq!(ended.finish, Finish::End(made::END));

    let none = (raw.complete(
        &mut Scripted::new(script.clone()),
        "Say hi.",
        &greedy,
        Some(0),
    ))
    .unwrap();
    assert_eq!(
        (none.reply.len(), none.text.as_str(), none.finish),
        (0, "", Finish::Limit)
    );

    // A read stopped when asked takes no decode.
    let mut stopping = Scripted::new(script).stopping_after(0);
    let stopped = (raw.complete(&mut stopping, "Say hi.", &greedy, None)).unwrap();
    assert_eq!(
        (stopped.reply.len(), stopped.finish),
        (0, Finish::Cancelled)
    );
}

#[test]
fn ids_take_no_text_files_and_reply_as_chat_does() {
    let made = folder(&[]);
    let tensors = Checkpoint::read(&made.0).unwrap();
    let mut ready = Engine::builder()
        .with_backend(Backend::new())
        .with_model::<Glm5, _>(Folder::new(&made.0, &tensors))
        .with_settings(settings())
        .build()
        .unwrap();
    let (prompt, want) = chat_reply("plain");
    assert_eq!(greedy(ready.engine(), &prompt), want);
}

/// [`NEW`] greedy picks of `engine` after `prompt`.
fn greedy(engine: &mut impl TokenEngine, prompt: &[u32]) -> Vec<u32> {
    let greedy = Chooser::greedy();
    engine.read(prompt, &greedy, &Limit::None).unwrap();
    (0..NEW)
        .map(|_| engine.decode(&greedy, &Limit::None).unwrap().token)
        .collect()
}

/// The made-up GLM-5's config with `ends` as its end ids.
fn ending(made: &Made, ends: &[u32]) {
    let path = made.0.join("config.json");
    let mut document = read(&path);
    document["text_config"]["eos_token_id"] = json!(ends);
    fs::write(&path, document.to_string()).unwrap();
}

/// The id of the added token `spelling`.
fn id(spelling: &str) -> u32 {
    let tokens =
        rheon::tokens::Tokens::from_tokenizer_json(text_fixture("tokenizer.json")).unwrap();
    tokens.added(spelling).unwrap()
}

#[test]
fn ends_from_generation_settings_override_the_models() {
    // The model ends at `<|endoftext|>` alone; its generation settings, which the engine and the format both take, at three.
    let made = folder(&ALL);
    ending(&made, &[id("<|endoftext|>")]);
    let tensors = Checkpoint::read(&made.0).unwrap();
    let mut ready = chatting(&made, &tensors);
    let mut ends = ready.engine().ends().to_vec();
    ends.sort_unstable();
    let generation = read(&text_fixture("generation_config.json"));
    let want: Vec<u32> = serde_json::from_value(generation["eos_token_id"].clone()).unwrap();
    assert_eq!(ends, want);
}

#[test]
fn ends_from_the_text_models_config_are_the_formats_too() {
    // No generation settings: the engine takes the model's, from its text model's config, and so does the format.
    let made = folder(&[ALL[0], ALL[1], ALL[3]]);
    let want = [id("<|endoftext|>"), id("<|user|>")];
    ending(&made, &want);
    let tensors = Checkpoint::read(&made.0).unwrap();
    let mut ready = chatting(&made, &tensors);
    assert_eq!(ready.engine().ends(), want);
    assert_eq!(ready.text().format().defaults().ends, want);
}

#[test]
fn text_files_with_other_ends_are_refused() {
    let made = folder(&ALL);
    let tensors = Checkpoint::read(&made.0).unwrap();
    let text = folder(&ALL);
    fs::write(
        text.0.join("generation_config.json"),
        json!({"eos_token_id": id("<|user|>")}).to_string(),
    )
    .unwrap();
    let refused = Engine::builder()
        .with_backend(Backend::new())
        .with_model::<Glm5, _>(Folder::new(&made.0, &tensors))
        .with_settings(settings())
        .with_text_from(&text.0)
        .build()
        .map(drop)
        .unwrap_err()
        .to_string();
    let user = id("<|user|>");
    assert!(refused.contains(&format!("at [{user}]")), "{refused}");
}

/// Qwen4 without experts, made up, with the checkpoint's text files: its authors' encoder, which needs their tokenizer's whole
/// vocabulary, so the ids are past the made-up model's and aren't run.
#[cfg(feature = "qwen4")]
mod qwen4 {
    use std::fs;

    use rheon::{
        Engine,
        chat::{Conversation, Format as _, Settings},
        cpu::Backend,
        family::Folder,
        ready::qwen4::Qwen4Dense,
        safetensors::Checkpoint,
        tokens,
    };
    use serde_json::Value;

    use rheon_testing::fixtures::Fixtures;

    use rheon_arch_qwen4::testing::folder_of as qwen4_folder_of;

    use super::read;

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
        let authors = read(&Fixtures::of_crate("rheon-arch-qwen4").path("chat/chat.json"));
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
        let ready = Engine::builder()
            .with_backend(Backend::new())
            .with_model::<Qwen4Dense, _>(Folder::new(&made.0, &tensors))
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
}
