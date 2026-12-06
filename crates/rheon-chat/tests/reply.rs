//! The tagged reader on a small made-up tokenizer: boundaries by id, whitespace rules, calls, validation and cut replies.

use std::assert_matches;

use std::{env, fs};

use base64::{Engine as _, engine::general_purpose::STANDARD};
use rheon_chat::{
    Call, Cause, Conversation, Event, Grammar, Reader as _, Reply, Tagged, Tags, Trim,
};
use rheon_tokens::{Specials, Tokens};
use serde_json::{Value, json};

/// Every byte, and the tags after them as specials.
fn tokens() -> Tokens {
    let dir = env::temp_dir().join(format!("rheon-chat-reply-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let path = dir.join("ranks.model");
    let lines: Vec<String> = (0..=255_u8)
        .map(|b| format!("{} {b}", STANDARD.encode([b])))
        .collect();
    fs::write(&path, lines.join("\n")).unwrap();
    let specials = ["<think>", "</think>", "<call>", "</call>", "<end>"]
        .iter()
        .zip(256..)
        .map(|(s, id)| ((*s).to_owned(), id));
    let tokens = Tokens::from_ranks(&path, r"[^\s]+|\s+", specials).unwrap();
    fs::remove_dir_all(&dir).unwrap();
    tokens
}

const TAGS: Tags = Tags {
    think: Some((256, 257)),
    call: (258, 259),
};
const END: u32 = 260;

/// `name key=value key=value`, values JSON if they read as JSON.
struct Simple;

impl Grammar for Simple {
    fn parse(
        &self,
        tokens: &Tokens,
        ids: &[u32],
    ) -> Result<(String, Vec<(String, String)>), String> {
        let text = tokens.decode(ids);
        let mut words = text.split_whitespace();
        let name = words.next().ok_or("no name")?.to_owned();
        let arguments = words
            .map(|word| {
                word.split_once('=')
                    .map(|(k, v)| (k.to_owned(), v.to_owned()))
                    .ok_or_else(|| format!("not key=value: {word}"))
            })
            .collect::<Result<_, _>>()?;
        Ok((name, arguments))
    }

    fn convert(&self, raw: &str, _schema: Option<&Value>) -> Result<Value, String> {
        serde_json::from_str(raw).map_err(|_| "not JSON".to_owned())
    }
}

fn tools() -> Vec<rheon_chat::Tool> {
    let tools = [
        json!({"type": "function", "function": {"name": "f", "parameters": {
        "type": "object", "properties": {"n": {"type": "integer"}, "s": {"type": "string"}}, "required": ["n"]}}}),
    ];
    Conversation::from_openai(&[], &tools).unwrap().tools
}

/// Reads `text` (its tags' spellings as their tokens) after a prompt ending with `<think>`, one id at a time, ending as `cause`
/// says; returns the events.
fn read(text: &str, trim: Trim, cause: Cause) -> Vec<Event> {
    read_ids(
        &tokens().encode(text, Specials::Allowed).unwrap(),
        trim,
        cause,
    )
}

fn read_ids(ids: &[u32], trim: Trim, cause: Cause) -> Vec<Event> {
    let tokens = tokens();
    let tools = tools();
    let mut reader = Tagged::new(&tokens, TAGS, Simple, trim, &tools, &[256]);
    let mut events: Vec<Event> = ids.iter().flat_map(|&id| reader.push(id)).collect();
    events.extend(reader.end(cause));
    events
}

const EXACT: Trim = Trim {
    reasoning: false,
    content: false,
};
const STRIP: Trim = Trim {
    reasoning: true,
    content: true,
};

#[test]
fn parts_are_bounded_by_ids_and_spelled_tags_are_content() {
    let tokens = tokens();
    // The tags spelled in ordinary tokens, as data encodes them.
    let mut ids = tokens.encode(" why </think>", Specials::Allowed).unwrap();
    ids.extend(
        tokens
            .encode(" Text <think> <call> stays text.", Specials::Plain)
            .unwrap(),
    );
    let reply = Reply::from_events(read_ids(&ids, EXACT, Cause::End(END)));
    assert_eq!(reply.reasoning().as_deref(), Some(" why "));
    assert_eq!(
        reply.content().as_deref(),
        Some(" Text <think> <call> stays text.")
    );
}

#[test]
fn trimmed_parts_drop_their_edges_but_keep_inner_whitespace() {
    let events = read(
        "\n  why\n\n</think>\n\n Before  inner \n<call>f n=1</call>\n After \n",
        STRIP,
        Cause::End(END),
    );
    let reply = Reply::from_events(events);
    assert_eq!(reply.reasoning().as_deref(), Some("why"));
    assert_eq!(reply.content().as_deref(), Some("Before  innerAfter"));
}

#[test]
fn calls_are_read_converted_and_validated() {
    let reply = Reply::from_events(read(
        "</think><call>f n=1 s=\"x\"</call><call>f s=2</call><call>g</call>",
        EXACT,
        Cause::End(END),
    ));
    let calls: Vec<&Call> = reply.calls().collect();
    assert_eq!(
        Value::Object(calls[0].arguments.clone()),
        json!({"n": 1, "s": "x"})
    );
    assert_eq!(calls[0].arguments_json(), r#"{"n": 1, "s": "x"}"#);
    assert_eq!(calls[0].problems, Vec::<String>::new());
    // A value against its schema, a missing required argument, and an unknown name are reported; the calls are kept.
    assert!(
        calls[1]
            .problems
            .iter()
            .any(|p| p.contains("isn't of type string")),
        "{:?}",
        calls[1].problems
    );
    assert!(
        calls[1]
            .problems
            .iter()
            .any(|p| p.contains("missing required")),
        "{:?}",
        calls[1].problems
    );
    assert!(
        calls[2]
            .problems
            .iter()
            .any(|p| p.contains("no tool named")),
        "{:?}",
        calls[2].problems
    );
    // A value that doesn't convert keeps its raw text and says so.
    let reply = Reply::from_events(read("</think><call>f n=x</call>", EXACT, Cause::End(END)));
    let call = reply.calls().next().unwrap();
    assert_eq!(call.arguments["n"], json!("x"));
    assert!(call.problems.iter().any(|p| p.contains("not JSON")));
}

#[test]
fn cut_replies_say_what_they_were_cut_in() {
    let reply = Reply::from_events(read("still thinking", EXACT, Cause::Limit));
    assert_eq!(
        reply.parts,
        [
            Event::Reasoning("still thinking".into()),
            Event::ReasoningCut
        ]
    );
    let events = read("</think>Text<call>f n=", EXACT, Cause::Stop);
    assert_eq!(events.last(), Some(&Event::Unfinished("<call>f n=".into())));
    let events = read("</think><call>f broken</call>", EXACT, Cause::End(END));
    assert_matches!(events.last(), Some(Event::Malformed { raw, .. }) if raw == "<call>f broken</call>"
    );
}

#[test]
fn streamed_events_joined_equal_the_whole_reply() {
    let text = "Mul\u{e9}ti\u{2014}byte </think> c\u{f6}ntent <call>f n=1</call> more";
    for trim in [EXACT, STRIP] {
        let events = read(text, trim, Cause::End(END));
        // Text is released one character at a time at most once whole: no event holds half a character.
        let joined = Reply::from_events(events.clone());
        let again = Reply::from_events(events.into_iter().flat_map(|event| {
            match event {
                Event::Content(text) => text
                    .chars()
                    .map(|c| Event::Content(c.to_string()))
                    .collect::<Vec<_>>(),
                other => vec![other],
            }
        }));
        assert_eq!(joined, again);
    }
}
