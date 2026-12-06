//! GLM-5.3-Flash's template against transformers (`fixtures/chat/chat.json`, from `fixtures/chat/generate.py`): the rendered text of
//! every conversation in `rheon-chat`'s `conversations.json`, and, with the checkpoint's tokenizer in the Hugging Face cache,
//! its ids.

use std::assert_matches;

use std::{fs, path::Path};

use rheon_arch_glm5::chat;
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
#[ignore = "needs GLM-5.3-Flash's tokenizer files in the Hugging Face cache"]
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
    let format = chat::Glm5::new(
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

/// Reads the reply `text` (as the model writes it after the prompt's `<think>`) whole, against the shared weather tools.
fn read_reply(format: &chat::Glm5, text: &str) -> rheon_chat::Reply {
    use rheon_chat::{Cause, Encoded, Format as _, Reader as _, Reply};
    use rheon_tokens::Specials;
    let all = read(&here().join("../rheon-chat/tests/fixtures/conversations.json"));
    let tools = Conversation::from_openai(&[], all["tools"]["weather"].as_array().unwrap())
        .unwrap()
        .tools;
    let tokens = format.tokens();
    let prompt = Encoded {
        ids: tokens
            .encode("<|assistant|><think>", Specials::Allowed)
            .unwrap(),
        prefix: 0,
    };
    let mut reader = format.reply(&prompt, &tools).unwrap();
    let mut events: Vec<_> = tokens
        .encode(text, Specials::Allowed)
        .unwrap()
        .into_iter()
        .flat_map(|id| reader.push(id))
        .collect();
    events.extend(reader.end(Cause::End(tokens.added("<|user|>").unwrap())));
    Reply::from_events(events)
}

#[test]
#[ignore = "needs GLM-5.3-Flash's tokenizer files in the Hugging Face cache"]
fn calls_read_back_as_the_template_writes_them() {
    use rheon_chat::Event;
    use serde_json::json;
    let fixture = read(&here().join("tests/fixtures/chat/chat.json"));
    let folder = rheon_tokens::cached(
        fixture["repo"].as_str().unwrap(),
        fixture["revision"].as_str().unwrap(),
    );
    let format = chat::format(&folder).unwrap();
    // Unambiguous: text as it is, anything else as JSON, as the template writes them.
    let reply = read_reply(
        &format,
        " Let me check.\n</think>\n Checking. <tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value>\
         <arg_key>days</arg_key><arg_value>3</arg_value><arg_key>where</arg_key><arg_value>{\"lat\": 48.85, \"lon\": 2.35}</arg_value>\
         <arg_key>detailed</arg_key><arg_value>true</arg_value></tool_call>",
    );
    assert_eq!(reply.reasoning().as_deref(), Some(" Let me check.\n"));
    assert_eq!(reply.content().as_deref(), Some("Checking."));
    let call = reply.calls().next().unwrap();
    assert_eq!(
        Value::Object(call.arguments.clone()),
        json!({"city": "Paris", "days": 3, "where": {"lat": 48.85, "lon": 2.35}, "detailed": true})
    );
    assert_eq!(call.problems, Vec::<String>::new());
    // Ambiguous: a string "1" and the integer 1 are written alike; without a string schema it reads as the integer.
    let reply = read_reply(
        &format,
        "</think><tool_call>search.web-v2<arg_key>query</arg_key><arg_value>1</arg_value><arg_key>limit</arg_key><arg_value>1</arg_value></tool_call>",
    );
    let call = reply.calls().next().unwrap();
    assert_eq!(
        Value::Object(call.arguments.clone()),
        json!({"query": "1", "limit": 1})
    );
    let reply = read_reply(
        &format,
        "</think><tool_call>unknown_tool<arg_key>q</arg_key><arg_value>1</arg_value></tool_call>",
    );
    let call = reply.calls().next().unwrap();
    assert_eq!(Value::Object(call.arguments.clone()), json!({"q": 1}));
    assert!(
        call.problems[0].contains("no tool named"),
        "{:?}",
        call.problems
    );
    // A string value holding `</arg_value>` is tokenized with that token, so the value ends there and the rest is malformed.
    let reply = read_reply(
        &format,
        "</think><tool_call>get_weather<arg_key>city</arg_key><arg_value>a</arg_value>b</arg_value></tool_call>",
    );
    assert_matches!(
        reply.parts.last(),
        Some(Event::Malformed { .. }),
        "{:?}",
        reply.parts
    );
    // A call the reply ended inside is given once, raw.
    let reply = read_reply(&format, "</think>Text<tool_call>get_weather<arg_key>ci");
    assert_eq!(
        reply.parts.last(),
        Some(&Event::Unfinished(
            "<tool_call>get_weather<arg_key>ci".into()
        ))
    );
}

#[test]
fn a_developer_message_is_kept_as_a_system_one() {
    // The template renders nothing for a developer message; the format renders it as a system message instead.
    let source =
        fs::read_to_string(here().join("tests/fixtures/chat/chat_template.jinja")).unwrap();
    let special = read(&here().join("tests/fixtures/chat/special_tokens.json"))
        .as_object()
        .unwrap()
        .clone();
    let template = Template::new(&source, special, chat::args, DeveloperAs::System).unwrap();
    let developer = serde_json::json!([{"role": "developer", "content": "Answer in French."}, {"role": "user", "content": "Hi"}]);
    let conversation = Conversation::from_openai(developer.as_array().unwrap(), &[]).unwrap();
    let text = template
        .render(&conversation, &Settings::default(), true)
        .unwrap();
    assert!(text.contains("<|system|>Answer in French."), "{text}");
}
