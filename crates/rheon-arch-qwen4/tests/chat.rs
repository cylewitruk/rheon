//! Qwen4's encoder against its authors' (`fixtures/chat/chat.json`, from `fixtures/chat/generate.py`): the segments of every
//! conversation in `rheon-chat`'s `conversations.json`, and, with the checkpoint's tokenizer in the Hugging Face cache, its ids.

use std::assert_matches;

use rheon_arch_qwen4::chat::Qwen4;
use rheon_chat::{
    Conversation, Event, Fallback, Format as _, Settings,
    testing::{self, Case, Fixture},
};
use rheon_tokens::Specials;
use serde_json::{Value, json};

fn fixture() -> Fixture {
    Fixture::of(env!("CARGO_MANIFEST_DIR"))
}

/// Each case of the shared conversations, its thinking settings mapped as the generator passes them to the encoder.
fn cases() -> Vec<Case> {
    testing::cases(|given| Settings {
        thinking: given["enable_thinking"].as_bool(),
        reasoning_effort: given["reasoning_effort"].as_str().map(str::to_owned),
        keep_reasoning: given["preserve_thinking"].as_bool(),
        ..Settings::default()
    })
}

#[test]
fn every_conversation_is_written_in_its_authors_segments() {
    fixture().check(cases(), "segments", |conversation, settings| {
        let segments = Qwen4::segments(conversation, settings)?;
        Ok(segments
            .into_iter()
            .map(|s| json!([s.text, s.special]))
            .collect())
    });
}

#[test]
#[ignore = "needs Qwen4's tokenizer files in the Hugging Face cache"]
fn every_conversation_encodes_to_its_authors_ids() {
    let fixture = fixture();
    let format = Qwen4::from_folder(&fixture.checkpoint(), Fallback::ConfigJson).unwrap();
    let start = format
        .tokens()
        .encode("<|im_start|>", Specials::Allowed)
        .unwrap();

    fixture.check(cases(), "ids", |conversation, settings| {
        let encoded = format.encode(conversation, settings)?;
        assert_eq!(&encoded.ids[encoded.prefix..=encoded.prefix], &start[..]);
        Ok(encoded.ids.into())
    });
}

#[test]
#[ignore = "needs Qwen4's tokenizer files in the Hugging Face cache"]
fn replies_read_as_its_authors_parser_reads_them() {
    let fixture = fixture();
    let format = Qwen4::from_folder(&fixture.checkpoint(), Fallback::ConfigJson).unwrap();
    // Calls are recognised only when tools are offered.
    let tools = testing::tools("weather");
    let end = format.tokens().added("<|im_end|>").unwrap();

    for (name, case) in fixture.json["replies"].as_object().unwrap() {
        // The prompt ends with the prefilled `<think>`, the first id.
        let ids = testing::ids(&case["ids"]);
        let reply = testing::read_whole(&format, &ids[..1], &ids[1..], &tools, end);
        let want = &case["parsed"];

        if let Some(error) = want.get("error").and_then(Value::as_str) {
            let last = reply.parts.last();
            match error {
                e if e.contains("</think>") => {
                    assert_eq!(last, Some(&Event::ReasoningCut), "{name}");
                }
                e if e.contains("</tool_call>") => {
                    assert_matches!(last, Some(Event::Unfinished(_)), "{name}: {last:?}");
                }
                _ => assert_matches!(
                    last,
                    Some(Event::Malformed { reason, .. }) if reason == error,
                    "{name}: {last:?}"
                ),
            }
            continue;
        }

        assert_eq!(
            reply.reasoning().unwrap_or_default(),
            want["reasoning_content"].as_str().unwrap_or_default(),
            "{name}"
        );
        // The authors keep the text before the first call; rheon keeps every region, joined. The first region is theirs.
        let first = reply.parts.iter().find_map(|e| match e {
            Event::Content(text) => Some(text.as_str()),
            Event::Call(_) => Some(""),
            _ => None,
        });
        assert_eq!(
            first.unwrap_or_default(),
            want["content"].as_str().unwrap_or_default(),
            "{name}"
        );
        let calls: Vec<Value> = reply
            .calls()
            .map(|c| json!({"name": c.name, "arguments": c.arguments}))
            .collect();
        assert_eq!(Value::from(calls), want["tool_calls"], "{name}");
        if name == "two_calls_and_text" {
            assert_eq!(
                reply.content().as_deref(),
                Some("Before.\nBetween."),
                "rheon joins the regions on purpose"
            );
        }
    }
}

#[test]
#[ignore = "needs Qwen4's tokenizer files in the Hugging Face cache"]
fn a_calls_numbers_are_the_ones_written_or_its_text() {
    let format = Qwen4::from_folder(&fixture().checkpoint(), Fallback::ConfigJson).unwrap();
    let tokens = format.tokens();
    let end = tokens.added("<|im_end|>").unwrap();
    let prompt = tokens.encode("<think>", Specials::Allowed).unwrap();
    let text = "</think>\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\n99999999999999999999\n</parameter>\n\
                <parameter=days>\n99999999999999999999\n</parameter>\n<parameter=where>\n{\"lat\": 907.3038322028689}\n\
                </parameter>\n</function>\n</tool_call>";
    let mut ids = tokens.encode(text, Specials::Allowed).unwrap();
    ids.push(end);
    let reply = testing::read_whole(&format, &prompt, &ids, &testing::tools("weather"), end);
    let call = reply.calls().next().unwrap();

    // Past 64 bits stays text whatever the schema says, as the authors' parser reads JSON without one; the call says so.
    let big = "99999999999999999999";
    assert_eq!(
        Value::Object(call.arguments.clone()),
        json!({"city": big, "days": big, "where": {"lat": 907.303_832_202_868_9}})
    );
    for key in ["city", "days"] {
        let argument = format!("argument {key:?}: ");
        let refused =
            (call.problems.iter()).any(|p| p.starts_with(&argument) && p.contains("whole number"));
        assert!(refused, "{key}: {:?}", call.problems);
    }
}

#[test]
fn openai_s_none_effort_is_the_authors_off() {
    let conversation =
        Conversation::from_openai(&[json!({"role": "user", "content": "hi"})], &[]).unwrap();
    let with = |effort: &str| Settings {
        reasoning_effort: Some(effort.to_owned()),
        ..Settings::default()
    };
    let segments = |settings: &Settings| {
        Qwen4::segments(&conversation, settings)
            .unwrap()
            .into_iter()
            .map(|segment| segment.text)
            .collect::<Vec<_>>()
    };
    assert_eq!(segments(&with("none")), segments(&with("off")));
    assert_ne!(segments(&with("none")), segments(&with("high")));
}
