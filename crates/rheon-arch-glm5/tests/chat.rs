//! GLM-5.3-Flash's template against transformers (`fixtures/chat/chat.json`, from `fixtures/chat/generate.py`): the rendered text of
//! every conversation in `rheon-chat`'s `conversations.json`, and, with the checkpoint's tokenizer in the Hugging Face cache,
//! its ids.

use std::assert_matches;

use rheon_arch_glm5::chat;
use rheon_chat::{
    Conversation, Defaults, DeveloperAs, Event, Fallback, Format as _, Reply, Settings, Template,
    Templated,
    testing::{self, Fixture},
};
use rheon_tokens::{Specials, Tokens};
use serde_json::{Value, json};

fn fixture() -> Fixture {
    Fixture::of(env!("CARGO_MANIFEST_DIR"))
}

/// The checkpoint's template as the generator saved it, seeing a developer message as transformers does (as it is).
fn template(fixture: &Fixture) -> Template {
    fixture.template(chat::args, DeveloperAs::Developer)
}

#[test]
fn every_conversation_renders_as_transformers_renders_it() {
    let fixture = fixture();
    let template = template(&fixture);
    let cases = testing::cases(testing::template_args);
    fixture.check(cases, "text", |conversation, settings| {
        Ok(template.render(conversation, settings, true)?.into())
    });
}

#[test]
#[ignore = "needs GLM-5.3-Flash's tokenizer files in the Hugging Face cache"]
fn every_conversation_encodes_to_transformers_ids() {
    let fixture = fixture();
    fixture.check_special_tokens();
    let tokens = Tokens::from_tokenizer_json(fixture.checkpoint().join("tokenizer.json")).unwrap();
    let templated = Templated {
        template: template(&fixture),
        tokens,
    };
    let format = chat::Glm5::new(templated, Defaults::default()).unwrap();

    let cases = testing::cases(testing::template_args);
    fixture.check(cases, "ids", |conversation, settings| {
        let encoded = format.encode(conversation, settings)?;
        assert!(encoded.prefix < encoded.ids.len());
        Ok(encoded.ids.into())
    });
}

/// Reads the reply `text` (as the model writes it after the prompt's `<think>`) whole, ended by `<|user|>`, against the shared
/// weather tools.
fn read_reply(format: &chat::Glm5, text: &str) -> Reply {
    let tokens = format.tokens();
    let end = tokens.added("<|user|>").unwrap();
    let prompt = tokens
        .encode("<|assistant|><think>", Specials::Allowed)
        .unwrap();
    let mut ids = tokens.encode(text, Specials::Allowed).unwrap();
    ids.push(end);
    testing::read_whole(format, &prompt, &ids, &testing::tools("weather"), end)
}

#[test]
#[ignore = "needs GLM-5.3-Flash's tokenizer files in the Hugging Face cache"]
fn a_calls_numbers_are_the_ones_written_or_its_text() {
    let format = chat::format(&fixture().checkpoint(), Fallback::ConfigJson).unwrap();
    let reply = read_reply(
        &format,
        "</think><tool_call>get_weather<arg_key>city</arg_key><arg_value>99999999999999999999</arg_value>\
         <arg_key>days</arg_key><arg_value>99999999999999999999</arg_value><arg_key>where</arg_key>\
         <arg_value>{\"lat\": 907.3038322028689, \"lon\": -9223372036854775808}</arg_value></tool_call>",
    );
    let call = reply.calls().next().unwrap();

    // A string keeps its text; past 64 bits where JSON is read stays text, and the call says so.
    let (big, lat) = ("99999999999999999999", 907.303_832_202_868_9);
    assert_eq!(
        Value::Object(call.arguments.clone()),
        json!({"city": big, "days": big, "where": {"lat": lat, "lon": i64::MIN}})
    );
    let refused = |key: &str| {
        let argument = format!("argument {key:?}: ");
        (call.problems.iter()).any(|p| p.starts_with(&argument) && p.contains("whole number"))
    };
    assert!(refused("days") && !refused("city"), "{:?}", call.problems);
}

#[test]
#[ignore = "needs GLM-5.3-Flash's tokenizer files in the Hugging Face cache"]
fn calls_read_back_as_the_template_writes_them() {
    let format = chat::format(&fixture().checkpoint(), Fallback::ConfigJson).unwrap();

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
    let template = fixture().template(chat::args, DeveloperAs::System);
    let developer = json!([{"role": "developer", "content": "Answer in French."}, {"role": "user", "content": "Hi"}]);
    let conversation = Conversation::from_openai(developer.as_array().unwrap(), &[]).unwrap();
    let text = template
        .render(&conversation, &Settings::default(), true)
        .unwrap();
    assert!(text.contains("<|system|>Answer in French."), "{text}");
}
