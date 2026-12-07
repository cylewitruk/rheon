//! Qwen4's encoder against its authors' (`fixtures/chat/chat.json`, from `fixtures/chat/generate.py`): the segments of every
//! conversation in `rheon-chat`'s `conversations.json`, and, with the checkpoint's tokenizer in the Hugging Face cache, its ids.

use std::assert_matches;

use std::{fs, path::Path};

use rheon_arch_qwen4::chat::Qwen4;
use rheon_chat::{Conversation, Format as _, Settings};
use serde_json::Value;

fn read(path: &Path) -> Value {
    serde_json::from_str(&fs::read_to_string(path).unwrap()).unwrap()
}

fn here() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
}

/// Each case of the shared conversations, its thinking settings mapped as the generator passes them to the encoder.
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
            let given = &case["settings"];
            let settings = Settings {
                thinking: given["enable_thinking"].as_bool(),
                reasoning_effort: given["reasoning_effort"].as_str().map(str::to_owned),
                keep_reasoning: given["preserve_thinking"].as_bool(),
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

#[test]
fn every_conversation_is_written_in_its_authors_segments() {
    let fixture = read(&here().join("tests/fixtures/chat/chat.json"));
    for (name, conversation, settings) in cases() {
        let want = &fixture["cases"][&name];
        match (Qwen4::segments(&conversation, &settings), want.get("error")) {
            (Ok(segments), None) => {
                let got: Vec<Value> = segments
                    .iter()
                    .map(|s| Value::from(vec![Value::from(s.text.clone()), Value::from(s.special)]))
                    .collect();
                assert_eq!(Value::from(got), want["segments"], "{name}");
            }
            (Err(error), Some(message)) => assert!(
                error.to_string().contains(message.as_str().unwrap()),
                "{name}: {error}"
            ),
            (got, _) => panic!("{name}: {got:?} against {want}"),
        }
    }
}

#[test]
#[ignore = "needs Qwen4's tokenizer files in the Hugging Face cache"]
fn every_conversation_encodes_to_its_authors_ids() {
    let fixture = read(&here().join("tests/fixtures/chat/chat.json"));
    let folder = rheon_tokens::cached(
        fixture["repo"].as_str().unwrap(),
        fixture["revision"].as_str().unwrap(),
    );
    let format = Qwen4::from_folder(&folder).unwrap();
    for (name, conversation, settings) in cases() {
        let Some(ids) = fixture["cases"][&name].get("ids") else {
            continue;
        };
        let ids: Vec<u32> = ids
            .as_array()
            .unwrap()
            .iter()
            .map(|id| u32::try_from(id.as_u64().unwrap()).unwrap())
            .collect();
        let encoded = format.encode(&conversation, &settings).unwrap();
        assert_eq!(encoded.ids, ids, "{name}");
        assert_eq!(
            &encoded.ids[encoded.prefix..=encoded.prefix],
            &format
                .tokens()
                .encode("<|im_start|>", rheon_tokens::Specials::Allowed)
                .unwrap()[..],
            "{name}"
        );
    }
}

/// Reads `ids` (after the prefilled `<think>`) whole, ending with the end token if the last id is one.
fn read_reply(format: &Qwen4, prompt: &[u32], ids: &[u32]) -> rheon_chat::Reply {
    use rheon_chat::{Cause, Encoded, Reader as _};
    let end = format.tokens().added("<|im_end|>").unwrap();
    let encoded = Encoded {
        ids: prompt.to_vec(),
        prefix: 0,
    };
    // Calls are recognised only when tools are offered.
    let all = read(&here().join("../rheon-chat/tests/fixtures/conversations.json"));
    let tools = Conversation::from_openai(&[], all["tools"]["weather"].as_array().unwrap())
        .unwrap()
        .tools;
    let mut reader = format.reply(&encoded, &tools).unwrap();
    let (body, cause) = match ids.split_last() {
        Some((&last, body)) if last == end => (body, Cause::End(last)),
        _ => (ids, Cause::Limit),
    };
    let mut events: Vec<_> = body.iter().flat_map(|&id| reader.push(id)).collect();
    events.extend(reader.end(cause));
    rheon_chat::Reply::from_events(events)
}

#[test]
#[ignore = "needs Qwen4's tokenizer files in the Hugging Face cache"]
fn replies_read_as_its_authors_parser_reads_them() {
    use rheon_chat::Event;
    let fixture = read(&here().join("tests/fixtures/chat/chat.json"));
    let folder = rheon_tokens::cached(
        fixture["repo"].as_str().unwrap(),
        fixture["revision"].as_str().unwrap(),
    );
    let format = Qwen4::from_folder(&folder).unwrap();
    for (name, case) in fixture["replies"].as_object().unwrap() {
        let ids: Vec<u32> = case["ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|id| u32::try_from(id.as_u64().unwrap()).unwrap())
            .collect();
        // The prompt ends with the prefilled `<think>`, the first id.
        let reply = read_reply(&format, &ids[..1], &ids[1..]);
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
                _ => assert_matches!(last, Some(Event::Malformed { .. }), "{name}: {last:?}"),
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
            .map(|c| serde_json::json!({"name": c.name, "arguments": c.arguments}))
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
        Conversation::from_openai(&[serde_json::json!({"role": "user", "content": "hi"})], &[])
            .unwrap();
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
