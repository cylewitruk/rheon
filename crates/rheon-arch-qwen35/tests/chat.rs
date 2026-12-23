//! Qwen3.5's template against transformers (`fixtures/chat/chat.json`, from `fixtures/chat/generate.py`): the rendered text of
//! every conversation in `rheon-chat`'s `conversations.json`, and, with the checkpoint's tokenizer in the Hugging Face cache,
//! its ids.

use std::assert_matches;

use rheon_arch_qwen35::chat;
use rheon_chat::{
    Conversation, Defaults, DeveloperAs, Event, Format as _, Settings, Template, Templated,
    ToolChoice,
    testing::{self, Fixture},
};
use rheon_sample::Limit;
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
#[ignore = "needs Qwen3.5's tokenizer files in the Hugging Face cache"]
fn every_conversation_encodes_to_transformers_ids() {
    let fixture = fixture();
    fixture.check_special_tokens();
    let tokens = Tokens::from_tokenizer_json(fixture.checkpoint().join("tokenizer.json")).unwrap();
    let templated = Templated {
        template: template(&fixture),
        tokens,
    };
    let format = chat::Qwen35::new(templated, Defaults::default()).unwrap();

    let cases = testing::cases(testing::template_args);
    fixture.check(cases, "ids", |conversation, settings| {
        let encoded = format.encode(conversation, settings)?;
        assert!(encoded.prefix < encoded.ids.len());
        Ok(encoded.ids.into())
    });
}

#[test]
#[ignore = "needs Qwen3.5's tokenizer files in the Hugging Face cache"]
fn a_calls_values_are_read_by_their_schemas_types() {
    let format = chat::format(&fixture().checkpoint()).unwrap();
    let tokens = format.tokens();
    let end = tokens.added("<|im_end|>").unwrap();
    let prompt = tokens.encode("<think>\n", Specials::Allowed).unwrap();
    let text = "</think>\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\n2024-01-02\n</parameter>\n\
                <parameter=days>\n-5\n</parameter>\n<parameter=precision>\n907.3038322028689\n</parameter>\n\
                <parameter=where>\n{\"lat\": 1, \"lon\": 99999999999999999999}\n</parameter>\n</function>\n</tool_call>";
    let mut ids = tokens.encode(text, Specials::Allowed).unwrap();
    ids.push(end);
    // A city that may be an integer too, as the first type the text is tried as.
    let mut tools = testing::tools("weather");
    tools[0].function["parameters"]["properties"]["city"]["type"] = json!(["integer", "string"]);
    let reply = testing::read_whole(&format, &prompt, &ids, &tools, end);
    let call = reply.calls().next().unwrap();

    // Text, a signed integer and a float as written; an object past 64 bits stays text, and the call says so.
    let (precision, place) = (
        907.303_832_202_868_9,
        r#"{"lat": 1, "lon": 99999999999999999999}"#,
    );
    assert_eq!(
        Value::Object(call.arguments.clone()),
        json!({"city": "2024-01-02", "days": -5, "precision": precision, "where": place})
    );
    let refused = |key: &str| {
        let argument = format!("argument {key:?}: ");
        (call.problems.iter()).any(|p| p.starts_with(&argument) && p.contains("whole number"))
    };
    assert!(
        refused("where") && !refused("city") && !refused("days"),
        "{:?}",
        call.problems
    );
}

#[test]
#[ignore = "needs Qwen3.5's tokenizer files in the Hugging Face cache"]
fn replies_read_as_transformers_fallback_reads_them() {
    let fixture = fixture();
    let format = chat::format(&fixture.checkpoint()).unwrap();
    let tools = testing::tools("weather");
    let end = format.tokens().added("<|im_end|>").unwrap();

    for (name, case) in fixture.json["replies"].as_object().unwrap() {
        let ids = testing::ids(&case["ids"]);
        let reply = testing::read_whole(&format, &testing::ids(&case["prompt"]), &ids, &tools, end);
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
            .map(|c| json!({"type": "function", "function": {"name": c.name, "arguments": c.arguments}}))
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
    let format = chat::format(&fixture().checkpoint()).unwrap();
    let all = testing::conversations();
    let defined = all["tools"]["weather"].as_array().unwrap();
    let ask = json!({"role": "user", "content": "Weather in Paris?"});
    let asked = Conversation::from_openai(std::slice::from_ref(&ask), defined).unwrap();
    let name = asked.tools[0].name.clone();
    let settings = Settings {
        thinking: Some(false),
        ..Settings::default()
    };

    // The template's own encoding of a call to `name`, from its opener on.
    let call = json!({"role": "assistant", "content": "", "tool_calls": [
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
