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
