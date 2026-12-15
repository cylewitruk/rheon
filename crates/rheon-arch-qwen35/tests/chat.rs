//! Qwen3.5's template against transformers (`fixtures/chat/chat.json`, from `fixtures/chat/generate.py`): the rendered text of
//! every conversation in `rheon-chat`'s `conversations.json`, and, with the checkpoint's tokenizer in the Hugging Face cache,
//! its ids.

use std::{assert_matches, fs, path::Path};

use rheon_arch_qwen35::chat;
use rheon_chat::{
    Conversation, DeveloperAs, Format as _, Settings, Template, Templated, special_tokens,
};
use serde_json::{Map, Value};

fn read(path: &Path) -> Value {
    serde_json::from_str(&fs::read_to_string(path).unwrap()).unwrap()
}

fn here() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
}

/// Each case of the shared conversations, with its settings passed through as template arguments, as the generator passes them.
fn cases() -> Vec<(String, Conversation, Settings)> {
    let all = read(&here().join("../rheon-chat/tests/fixtures/conversations.json"));
    let tools = all["tools"].as_object().unwrap();
    all["cases"]
        .as_array()
        .unwrap()
        .iter()
        .map(|case| {
            let tools = case["tools"]
                .as_str()
                .map_or(&[][..], |name| tools[name].as_array().unwrap());
            let conversation =
                Conversation::from_openai(case["messages"].as_array().unwrap(), tools).unwrap();
            let template_args: Map<String, Value> = case
                .get("settings")
                .and_then(Value::as_object)
                .cloned()
                .unwrap_or_default();
            let settings = Settings {
                template_args,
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

/// The checkpoint's template as the generator saved it, seeing a developer message as transformers does (as it is).
fn template() -> Template {
    let source =
        fs::read_to_string(here().join("tests/fixtures/chat/chat_template.jinja")).unwrap();
    let special = read(&here().join("tests/fixtures/chat/special_tokens.json"))
        .as_object()
        .unwrap()
        .clone();
    Template::new(&source, special, chat::args, DeveloperAs::Developer).unwrap()
}

#[test]
fn every_conversation_renders_as_transformers_renders_it() {
    let fixture = read(&here().join("tests/fixtures/chat/chat.json"));
    let template = template();
    for (name, conversation, settings) in cases() {
        let want = &fixture["cases"][&name];
        match (
            template.render(&conversation, &settings, true),
            want.get("error"),
        ) {
            (Ok(text), None) => assert_eq!(text, want["text"].as_str().unwrap(), "{name}"),
            (Err(error), Some(message)) => {
                assert!(
                    error.to_string().contains(message.as_str().unwrap()),
                    "{name}: {error}"
                );
            }
            (got, _) => panic!("{name}: {got:?} against {want}"),
        }
    }
}

#[test]
#[ignore = "needs Qwen3.5's tokenizer files in the Hugging Face cache"]
fn every_conversation_encodes_to_transformers_ids() {
    let fixture = read(&here().join("tests/fixtures/chat/chat.json"));
    let folder = rheon_tokens::cached(
        fixture["repo"].as_str().unwrap(),
        fixture["revision"].as_str().unwrap(),
    );
    let config = read(&folder.join("tokenizer_config.json"));
    let saved = read(&here().join("tests/fixtures/chat/special_tokens.json"));
    assert_eq!(Value::Object(special_tokens(&config)), saved);
    let tokens = rheon_tokens::Tokens::from_tokenizer_json(folder.join("tokenizer.json")).unwrap();
    let format = chat::Qwen35::new(
        Templated {
            template: template(),
            tokens,
        },
        rheon_chat::Defaults::default(),
    )
    .unwrap();
    for (name, conversation, settings) in cases() {
        let want = &fixture["cases"][&name];
        let Some(ids) = want.get("ids") else { continue };
        let encoded = format.encode(&conversation, &settings).unwrap();
        let ids: Vec<u32> = ids
            .as_array()
            .unwrap()
            .iter()
            .map(|id| u32::try_from(id.as_u64().unwrap()).unwrap())
            .collect();
        assert_eq!(encoded.ids, ids, "{name}");
        assert!(encoded.prefix < encoded.ids.len(), "{name}");
    }
}

#[test]
#[ignore = "needs Qwen3.5's tokenizer files in the Hugging Face cache"]
fn replies_read_as_transformers_fallback_reads_them() {
    use rheon_chat::{Cause, Encoded, Event, Format as _, Reader as _, Reply};
    let fixture = read(&here().join("tests/fixtures/chat/chat.json"));
    let folder = rheon_tokens::cached(
        fixture["repo"].as_str().unwrap(),
        fixture["revision"].as_str().unwrap(),
    );
    let format = chat::format(&folder).unwrap();
    let all = read(&here().join("../rheon-chat/tests/fixtures/conversations.json"));
    let tools = Conversation::from_openai(&[], all["tools"]["weather"].as_array().unwrap())
        .unwrap()
        .tools;
    let end = format.tokens().added("<|im_end|>").unwrap();
    let ids = |v: &Value| -> Vec<u32> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|id| u32::try_from(id.as_u64().unwrap()).unwrap())
            .collect()
    };
    for (name, case) in fixture["replies"].as_object().unwrap() {
        let encoded = Encoded {
            ids: ids(&case["prompt"]),
            prefix: 0,
        };
        let mut reader = format.reply(&encoded, &tools).unwrap();
        let reply_ids = ids(&case["ids"]);
        let (body, cause) = match reply_ids.split_last() {
            Some((&last, body)) if last == end => (body, Cause::End(last)),
            _ => (&reply_ids[..], Cause::Limit),
        };
        let mut events: Vec<_> = body.iter().flat_map(|&id| reader.push(id)).collect();
        events.extend(reader.end(cause));
        let reply = Reply::from_events(events);
        let want = &case["parsed"];
        assert_eq!(
            reply.reasoning(),
            want["reasoning_content"].as_str().map(str::to_owned),
            "{name}"
        );
        // transformers keeps only the last region; rheon joins them, on purpose. The last region is theirs.
        let last = reply.parts.iter().rev().find_map(|e| match e {
            Event::Content(text) => Some(text.clone()),
            _ => None,
        });
        assert_eq!(last, want["content"].as_str().map(str::to_owned), "{name}");
        let calls: Vec<Value> = reply
            .calls()
            .map(|c| serde_json::json!({"type": "function", "function": {"name": c.name, "arguments": c.arguments}}))
            .collect();
        assert_eq!(
            Value::from(calls),
            want.get("tool_calls")
                .cloned()
                .unwrap_or(Value::Array(vec![])),
            "{name}"
        );
        if name == "two_calls_and_text" {
            assert_eq!(reply.content().as_deref(), Some("Before.Between."));
        }
    }
}

/// A reply held to a call of one name is held to the ids the template itself writes for that call's header.
#[test]
#[ignore = "needs Qwen3.5's tokenizer files in the Hugging Face cache"]
fn a_held_calls_header_is_the_templates_own() {
    use rheon_chat::ToolChoice;
    use rheon_sample::Limit;
    let fixture = read(&here().join("tests/fixtures/chat/chat.json"));
    let folder = rheon_tokens::cached(
        fixture["repo"].as_str().unwrap(),
        fixture["revision"].as_str().unwrap(),
    );
    let format = chat::format(&folder).unwrap();
    let all = read(&here().join("../rheon-chat/tests/fixtures/conversations.json"));
    let defined = all["tools"]["weather"].as_array().unwrap();
    let ask = serde_json::json!({"role": "user", "content": "Weather in Paris?"});
    let asked = Conversation::from_openai(std::slice::from_ref(&ask), defined).unwrap();
    let name = asked.tools[0].name.clone();
    let settings = Settings {
        thinking: Some(false),
        ..Settings::default()
    };
    // The template's own encoding of a call to `name`, from its opener on.
    let call = serde_json::json!({"role": "assistant", "content": "", "tool_calls": [
        {"id": "call_1", "type": "function", "function": {"name": name, "arguments": {"city": "Paris"}}}
    ]});
    let called = Conversation::from_openai(&[ask, call], defined).unwrap();
    let written = format.encode(&called, &settings).unwrap().ids;
    let opener = format.tokens().added("<tool_call>").unwrap();
    let from = written.iter().rposition(|&id| id == opener).unwrap();
    let prompt = format.encode(&asked, &settings).unwrap();
    let mut limits = format
        .limits(
            &prompt,
            &ToolChoice::Named(name.clone()),
            &asked.tools,
            true,
        )
        .unwrap()
        .unwrap();
    // Held id by id through the header; then the call's body is free but for the end.
    let mut held = 0;
    for &id in &written[from..] {
        match limits.limit() {
            Limit::None | Limit::Banned(_) => break,
            Limit::Forced(only) => assert_eq!(id, only, "after {held} ids"),
            Limit::Allowed(ids) => assert!(ids.contains(&id), "after {held} ids"),
        }
        limits.push(id);
        held += 1;
    }
    let header = format.tokens().decode(&written[from..from + held]);
    assert_eq!(header, format!("<tool_call>\n<function={name}>\n"));
}

#[test]
fn a_reasoning_effort_is_refused_by_name() {
    let settings = Settings {
        reasoning_effort: Some("high".into()),
        ..Settings::default()
    };
    assert_matches!(
        chat::args(&settings),
        Err(rheon_chat::Error::Unsupported {
            field: "reasoning_effort",
            ..
        })
    );
}
