//! The contracts held against families unlike the first three, on made-up formats:
//! one whose calls are JSON objects in plain text with no call token (a synthetic shape, near Llama's), and one whose call names sit
//! in an id-bounded header before the arguments and whose end token closes the call (gpt-oss's shape). Each runs through the runner,
//! and its reply, re-encoded as history, gives the ids the reply was.

use std::assert_matches;

use std::{
    env, fs,
    sync::atomic::{AtomicBool, Ordering},
};

use base64::{Engine as _, engine::general_purpose::STANDARD};
use rheon_chat::{
    Arguments, Call, Cause, Content, Conversation, Defaults, Encoded, Event, Finish, Format,
    Limits, Listen, Message, Phase, Piece, Reader, Region, Reply, Request, Result, Settings, Tool,
    ToolCall, ToolChoice, json::dumps, prepare, run, run_prepared,
};
use rheon_core::Result as EngineResult;
use rheon_sample::{Chooser, Health, Limit, Pick, Read, TokenEngine};
use rheon_tokens::{Decoder, Specials, Tokens};
use serde_json::{Map, Value, json};

/// Every byte, then the specials named here.
fn tokens(specials: &[&str]) -> Tokens {
    let dir = env::temp_dir().join(format!(
        "rheon-chat-unlike-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    fs::create_dir_all(&dir).unwrap();
    let path = dir.join("ranks.model");
    let lines: Vec<String> = (0..=255_u8)
        .map(|b| format!("{} {b}", STANDARD.encode([b])))
        .collect();
    fs::write(&path, lines.join("\n")).unwrap();
    let specials = specials
        .iter()
        .zip(256..)
        .map(|(s, id)| ((*s).to_owned(), id));
    let tokens = Tokens::from_ranks(&path, r"[^\s]+|\s+", specials).unwrap();
    fs::remove_dir_all(&dir).unwrap();
    tokens
}

/// No limits: these formats take `auto` only.
#[derive(Clone)]
struct NoLimits;

impl Limits for NoLimits {
    fn limit(&self) -> Limit {
        Limit::None
    }
    fn push(&mut self, _id: u32) {}
    fn met(&mut self) {}
    fn requires(&self) -> bool {
        false
    }
}

fn call_of(name: &str, arguments: Map<String, Value>) -> Event {
    Event::Call(Call {
        id: None,
        name: name.to_owned(),
        arguments,
        raw: Vec::new(),
        problems: Vec::new(),
    })
}

// ---- A format whose calls are JSON text ------------------------------------------------------------------------------------

/// `<turn>` ends a turn; an assistant's call is `{"name": …, "parameters": {…}}` as its whole text.
struct JsonText {
    tokens: Tokens,
    defaults: Defaults,
}

const TURN: u32 = 256;

impl JsonText {
    fn new() -> Self {
        Self {
            tokens: tokens(&["<turn>"]),
            defaults: Defaults {
                ends: Some(vec![TURN]),
                ..Defaults::default()
            },
        }
    }
}

/// Holds the reply's start until it can't be a call; a reply that is one JSON object naming a function is a call.
struct JsonReader<'a> {
    decoder: Decoder<'a>,
    held: String,
    deciding: bool,
    /// The ids of the held text, unsettled.
    pending: usize,
    settled: Vec<Region>,
}

impl Reader for JsonReader<'_> {
    fn push(&mut self, id: u32) -> Vec<Event> {
        let text = self.decoder.push(id);
        if !self.deciding {
            self.settled.push(Region::Text);
            return if text.is_empty() {
                Vec::new()
            } else {
                vec![Event::Content(text)]
            };
        }
        self.held.push_str(&text);
        self.pending += 1;
        if self.held.trim_start().is_empty() || self.held.trim_start().starts_with('{') {
            return Vec::new();
        }
        self.deciding = false;
        self.settle_pending(Region::Text);
        vec![Event::Content(std::mem::take(&mut self.held))]
    }

    fn end(&mut self, _cause: Cause) -> Vec<Event> {
        self.held.push_str(&self.decoder.finish());
        let held = std::mem::take(&mut self.held);
        if self.deciding
            && let Ok(Value::Object(mut call)) = serde_json::from_str::<Value>(&held)
            && let Some(Value::String(name)) = call.remove("name")
        {
            let arguments = call
                .remove("parameters")
                .and_then(|p| p.as_object().cloned())
                .unwrap_or_default();
            self.settle_pending(Region::Markup);
            return vec![call_of(&name, arguments)];
        }
        self.settle_pending(Region::Text);
        if held.is_empty() {
            Vec::new()
        } else {
            vec![Event::Content(held)]
        }
    }

    fn settle(&mut self) -> Vec<Region> {
        std::mem::take(&mut self.settled)
    }
}

impl JsonReader<'_> {
    /// Settles the held ids as `region`.
    fn settle_pending(&mut self, region: Region) {
        let pending = std::mem::take(&mut self.pending);
        self.settled.extend(std::iter::repeat_n(region, pending));
    }
}

impl Format for JsonText {
    type Reader<'a> = JsonReader<'a>;
    type Limits = NoLimits;

    fn encode(&self, conversation: &Conversation, _settings: &Settings) -> Result<Encoded> {
        let mut ids = Vec::new();
        let text = |ids: &mut Vec<u32>, text: &str| {
            ids.extend(self.tokens.encode(text, Specials::Plain).unwrap());
        };
        for message in &conversation.messages {
            match message {
                Message::User(content) | Message::Tool(rheon_chat::ToolResult { content, .. }) => {
                    text(&mut ids, &content.text().unwrap_or_default());
                }
                Message::Assistant(turn) => {
                    let call = turn.calls().next();
                    match call {
                        Some(ToolCall {
                            name,
                            arguments: Arguments::Json(arguments),
                            ..
                        }) => {
                            text(
                                &mut ids,
                                &dumps(
                                    &json!({"name": name, "parameters": arguments}),
                                    false,
                                    None,
                                ),
                            );
                        }
                        _ => text(&mut ids, &turn.content().unwrap_or_default()),
                    }
                }
                _ => {}
            }
            ids.push(TURN);
        }
        Ok(Encoded {
            prefix: ids.len(),
            ids,
        })
    }

    fn reply<'a>(&'a self, _encoded: &Encoded, _tools: &'a [Tool]) -> Result<Self::Reader<'a>> {
        Ok(JsonReader {
            decoder: self.tokens.decoder(),
            held: String::new(),
            deciding: true,
            pending: 0,
            settled: Vec::new(),
        })
    }

    fn holds(&self, choice: &ToolChoice, _parallel: bool) -> bool {
        *choice == ToolChoice::Auto
    }

    fn limits(
        &self,
        _encoded: &Encoded,
        _choice: &ToolChoice,
        _tools: &[Tool],
        _parallel: bool,
    ) -> Result<Option<NoLimits>> {
        Ok(None)
    }

    fn defaults(&self) -> &Defaults {
        &self.defaults
    }

    fn tokens(&self) -> &Tokens {
        &self.tokens
    }
}

// ---- A format of messages with headers, whose end token closes a call --------------------------------------------------------

const START: u32 = 256;
const CHANNEL: u32 = 257;
const MESSAGE: u32 = 258;
const END: u32 = 259;
const CALL: u32 = 260;
const RETURN: u32 = 261;

/// `<start>assistant<channel>analysis<message>…<end>` for reasoning, `…commentary to=functions.NAME<message>{…}<call>` for a call,
/// `…final<message>…<return>` for the answer. `<call>` and `<return>` end a reply.
struct Headed {
    tokens: Tokens,
    defaults: Defaults,
}

impl Headed {
    fn new() -> Self {
        Self {
            tokens: tokens(&[
                "<start>",
                "<channel>",
                "<message>",
                "<end>",
                "<call>",
                "<return>",
            ]),
            defaults: Defaults {
                ends: Some(vec![CALL, RETURN]),
                ..Defaults::default()
            },
        }
    }
}

enum Where {
    /// A header: its text before `<channel>`, and the channel's text once it began.
    Header(String, Option<String>),
    Body {
        channel: String,
        recipient: Option<String>,
    },
}

/// Reads headers by their ids; a message's channel says what its body is; the end id says what it closes.
struct HeadedReader<'a> {
    tokens: &'a Tokens,
    place: Where,
    body: Vec<u32>,
    settled: Vec<Region>,
}

/// The channel's name, and a recipient written before or after it.
fn header(before: &str, channel: &str) -> (String, Option<String>) {
    let name = channel
        .split_whitespace()
        .next()
        .unwrap_or_default()
        .to_owned();
    let recipient = (before.split_whitespace().chain(channel.split_whitespace()))
        .find_map(|w| w.strip_prefix("to=functions."))
        .map(str::to_owned);
    (name, recipient)
}

impl Reader for HeadedReader<'_> {
    fn push(&mut self, id: u32) -> Vec<Event> {
        let markers = [START, END, CHANNEL, MESSAGE];
        self.settled.push(match &self.place {
            Where::Body { channel, .. } if channel == "analysis" => Region::Reasoning,
            Where::Body {
                recipient: None, ..
            } if !markers.contains(&id) => Region::Text,
            _ => Region::Markup,
        });
        let mut out = Vec::new();
        match id {
            START | END => self.place = Where::Header(String::new(), None),
            CHANNEL => {
                if let Where::Header(_, channel) = &mut self.place {
                    *channel = Some(String::new());
                }
            }
            MESSAGE => {
                if let Where::Header(before, channel) = &self.place {
                    let (channel, recipient) =
                        header(before, channel.as_deref().unwrap_or_default());
                    // Visible text says its phase: commentary (a preamble) or the final answer.
                    match (channel.as_str(), &recipient) {
                        ("commentary", None) => out.push(Event::Phase(Phase::Commentary)),
                        ("final", None) => out.push(Event::Phase(Phase::Final)),
                        _ => {}
                    }
                    self.place = Where::Body { channel, recipient };
                }
            }
            _ => match &mut self.place {
                Where::Header(_, Some(channel)) => channel.push_str(&self.tokens.decode(&[id])),
                Where::Header(before, None) => before.push_str(&self.tokens.decode(&[id])),
                Where::Body {
                    channel,
                    recipient: None,
                } => {
                    let text = self.tokens.decode(&[id]);
                    out.push(if channel == "analysis" {
                        Event::Reasoning(text)
                    } else {
                        Event::Content(text)
                    });
                }
                Where::Body { .. } => self.body.push(id),
            },
        }
        out
    }

    fn end(&mut self, cause: Cause) -> Vec<Event> {
        let Where::Body {
            recipient: Some(name),
            ..
        } = &self.place
        else {
            return Vec::new();
        };
        let text = self.tokens.decode(&self.body);
        match (cause, serde_json::from_str::<Value>(&text)) {
            // The end id itself closes the call: complete arguments make a call, cut ones an unfinished one.
            (Cause::End(CALL), Ok(Value::Object(arguments))) => vec![call_of(name, arguments)],
            _ => vec![Event::Unfinished(format!(
                "to=functions.{name}<message>{text}"
            ))],
        }
    }

    fn settle(&mut self) -> Vec<Region> {
        std::mem::take(&mut self.settled)
    }
}

impl Format for Headed {
    type Reader<'a> = HeadedReader<'a>;
    type Limits = NoLimits;

    fn encode(&self, conversation: &Conversation, _settings: &Settings) -> Result<Encoded> {
        let mut ids = Vec::new();
        let message = |ids: &mut Vec<u32>, header: &str, body: &str, end: u32| {
            ids.push(START);
            match header.split_once("<channel>") {
                Some((before, channel)) => {
                    ids.extend(self.tokens.encode(before, Specials::Plain).unwrap());
                    ids.push(CHANNEL);
                    ids.extend(self.tokens.encode(channel, Specials::Plain).unwrap());
                }
                None => ids.extend(self.tokens.encode(header, Specials::Plain).unwrap()),
            }
            ids.push(MESSAGE);
            ids.extend(self.tokens.encode(body, Specials::Plain).unwrap());
            ids.push(end);
        };
        for item in &conversation.messages {
            match item {
                Message::User(content) => {
                    message(&mut ids, "user", &content.text().unwrap_or_default(), END);
                }
                Message::Tool(result) => message(
                    &mut ids,
                    "tool",
                    &result.content.text().unwrap_or_default(),
                    END,
                ),
                Message::Assistant(turn) => {
                    for piece in &turn.parts {
                        match piece {
                            Piece::Reasoning(text) => {
                                message(&mut ids, "assistant<channel>analysis", text, END);
                            }
                            Piece::Text {
                                text,
                                phase: Some(Phase::Commentary),
                            } => {
                                message(&mut ids, "assistant<channel>commentary", text, END);
                            }
                            Piece::Text { text, .. } => {
                                message(&mut ids, "assistant<channel>final", text, RETURN);
                            }
                            Piece::Call(ToolCall {
                                name,
                                arguments: Arguments::Json(arguments),
                                ..
                            }) => {
                                let header =
                                    format!("assistant<channel>commentary to=functions.{name}");
                                message(&mut ids, &header, &dumps(arguments, false, None), CALL);
                            }
                            Piece::Call(_) => {}
                        }
                    }
                }
                _ => {}
            }
        }
        let prefix = ids.len();
        ids.push(START);
        ids.extend(
            self.tokens
                .encode("assistant", Specials::Plain)
                .map_err(rheon_chat::Error::Tokens)?,
        );
        Ok(Encoded { ids, prefix })
    }

    fn reply<'a>(&'a self, _encoded: &Encoded, _tools: &'a [Tool]) -> Result<Self::Reader<'a>> {
        Ok(HeadedReader {
            tokens: &self.tokens,
            place: Where::Header("assistant".into(), None),
            body: Vec::new(),
            settled: Vec::new(),
        })
    }

    fn holds(&self, choice: &ToolChoice, _parallel: bool) -> bool {
        *choice == ToolChoice::Auto
    }

    fn limits(
        &self,
        _encoded: &Encoded,
        _choice: &ToolChoice,
        _tools: &[Tool],
        _parallel: bool,
    ) -> Result<Option<NoLimits>> {
        Ok(None)
    }

    fn defaults(&self) -> &Defaults {
        &self.defaults
    }

    fn tokens(&self) -> &Tokens {
        &self.tokens
    }
}

// ---- An engine that writes a script ------------------------------------------------------------------------------------

struct Scripted {
    health: Health,
    script: Vec<u32>,
    at: usize,
    ends: Vec<u32>,
}

impl TokenEngine for Scripted {
    fn health(&self) -> &Health {
        &self.health
    }

    fn read(&mut self, ids: &[u32], _chooser: &Chooser, _limit: &Limit) -> EngineResult<Read> {
        Ok(Read {
            reused: 0,
            read: ids.len(),
            again: 0,
            stopped: false,
        })
    }

    fn decode(&mut self, _chooser: &Chooser, _limit: &Limit) -> EngineResult<Pick> {
        let token = self.script.get(self.at).copied().unwrap_or(u32::MAX);
        self.at += 1;
        Ok(Pick {
            token,
            logprobs: None,
        })
    }

    fn ends(&self) -> &[u32] {
        &self.ends
    }
}

fn tools() -> Vec<Tool> {
    Conversation::from_openai(
        &[],
        &[json!({"type": "function", "function": {"name": "find"}})],
    )
    .unwrap()
    .tools
}

/// Runs `script` (the reply's ids) on `format`; the events, the report, and the request with the reply added as history.
fn talk<F: Format>(
    format: &F,
    script: Vec<u32>,
    tool_choice: ToolChoice,
) -> (Vec<Event>, rheon_chat::Report, Request) {
    let user = json!({"role": "user", "content": "find x"});
    let mut request = Request {
        conversation: Conversation {
            tools: tools(),
            ..Conversation::from_openai(&[user], &[]).unwrap()
        },
        tool_choice,
        parallel_tool_calls: true,
        max_tokens: Some(script.len() + 1),
        ..Request::default()
    };
    let mut events = Vec::new();
    let mut engine = Scripted {
        health: Health::default(),
        script,
        at: 0,
        ends: format.defaults().end_ids().to_vec(),
    };
    let report = run(format, &mut engine, &request, |e| events.push(e)).unwrap();
    let assistant = Reply::from_events(events.clone()).assistant(|n| format!("call_{n}"));
    request
        .conversation
        .messages
        .push(Message::Assistant(assistant));
    (events, report, request)
}

#[test]
fn a_call_written_as_plain_json_is_read_at_the_end_and_encodes_back() {
    let format = JsonText::new();
    let reply = r#"{"name": "find", "parameters": {"q": "x"}}"#;
    let mut script = format.tokens.encode(reply, Specials::Plain).unwrap();
    script.push(TURN);
    let (events, report, history) = talk(&format, script.clone(), ToolChoice::Auto);
    assert_eq!(
        events,
        [call_of(
            "find",
            json!({"q": "x"}).as_object().unwrap().clone()
        )]
    );
    assert_eq!(report.finish, Finish::End(TURN));
    // The reply, re-encoded as history, is the ids it was.
    let encoded = format
        .encode(&history.conversation, &Settings::default())
        .unwrap();
    assert_eq!(&encoded.ids[report.prompt.len()..], &script[..]);
    // Text that can't be a call is released once it can't, and a limited choice is refused.
    let mut text = format
        .tokens
        .encode("plain answer", Specials::Plain)
        .unwrap();
    text.push(TURN);
    let (events, ..) = talk(&format, text, ToolChoice::Auto);
    assert_eq!(
        Reply::from_events(events).content().as_deref(),
        Some("plain answer")
    );
    let user = json!({"role": "user", "content": "x"});
    let request = Request {
        conversation: Conversation {
            tools: tools(),
            ..Conversation::from_openai(&[user], &[]).unwrap()
        },
        tool_choice: ToolChoice::Required,
        max_tokens: Some(4),
        ..Request::default()
    };
    let mut engine = Scripted {
        health: Health::default(),
        script: vec![TURN],
        at: 0,
        ends: vec![TURN],
    };
    assert!(run(&format, &mut engine, &request, |_| {}).is_err());
}

#[test]
fn a_header_call_closed_by_its_end_id_keeps_its_parts_in_order() {
    let format = Headed::new();
    let mut script = vec![CHANNEL];
    let words = |text: &str| format.tokens.encode(text, Specials::Plain).unwrap();
    script.extend(words("analysis"));
    script.push(MESSAGE);
    script.extend(words("think"));
    script.push(END);
    // A visible preamble on the commentary channel.
    script.push(START);
    script.extend(words("assistant"));
    script.push(CHANNEL);
    script.extend(words("commentary"));
    script.push(MESSAGE);
    script.extend(words("Let me look."));
    script.push(END);
    script.push(START);
    script.extend(words("assistant"));
    script.push(CHANNEL);
    script.extend(words("commentary to=functions.find"));
    script.push(MESSAGE);
    script.extend(words(r#"{"q": "x"}"#));
    script.push(CALL);
    let (events, report, history) = talk(&format, script.clone(), ToolChoice::Auto);
    let reply = Reply::from_events(events);
    assert_eq!(reply.reasoning().as_deref(), Some("think"));
    assert_eq!(
        reply.calls().map(|c| c.name.as_str()).collect::<Vec<_>>(),
        ["find"]
    );
    assert_eq!(report.finish, Finish::End(CALL));
    // Reasoning counts in its message only, its closing id included.
    assert_eq!(report.reasoning, words("think").len() + 1);
    assert!(reply.parts.contains(&Event::Phase(Phase::Commentary)));
    // The history re-encodes to exactly the prompt and the reply, before its own generation prompt.
    let encoded = format
        .encode(&history.conversation, &Settings::default())
        .unwrap();
    assert_eq!(
        encoded.ids[..encoded.prefix],
        [report.prompt.clone(), script.clone()].concat()
    );
    // Cut short before the end id: the call is unfinished.
    let cut = script[..script.len() - 3].to_vec();
    let (events, report, _) = talk(&format, cut.clone(), ToolChoice::Auto);
    assert_eq!(report.finish, Finish::Limit);
    assert_matches!(events.last(), Some(Event::Unfinished(_)), "{events:?}");
    let _ = Content::None;
}

#[test]
fn a_call_found_at_the_reader_s_end_ends_a_limited_reply_as_a_call() {
    // Parallel calls off, the budget spent as the JSON closes: the reader finds the call at its end, and the reply ends as one.
    let format = JsonText::new();
    let script = format
        .tokens
        .encode(r#"{"name": "find", "parameters": {}}"#, Specials::Plain)
        .unwrap();
    let user = json!({"role": "user", "content": "find"});
    let request = Request {
        conversation: Conversation {
            tools: tools(),
            ..Conversation::from_openai(&[user], &[]).unwrap()
        },
        parallel_tool_calls: false,
        max_tokens: Some(script.len()),
        ..Request::default()
    };
    let mut events = Vec::new();
    let mut engine = Scripted {
        health: Health::default(),
        script,
        at: 0,
        ends: vec![TURN],
    };
    let report = run(&format, &mut engine, &request, |e| events.push(e)).unwrap();
    assert_eq!(report.finish, Finish::FirstCall);
    assert_eq!(Reply::from_events(events).calls().count(), 1);
}

/// Records the picks settled as visible text.
#[derive(Default)]
struct Settled(Vec<u32>);

impl Listen for Settled {
    fn event(&mut self, _: Event) {}

    fn text(&mut self, pick: &Pick) {
        self.0.push(pick.token);
    }
}

#[test]
fn a_candidate_call_s_ids_settle_at_the_end_as_markup_or_text() {
    let format = JsonText::new();
    let user = json!({"role": "user", "content": "find x"});
    let request = Request {
        conversation: Conversation {
            tools: tools(),
            ..Conversation::from_openai(&[user], &[]).unwrap()
        },
        parallel_tool_calls: true,
        max_tokens: Some(64),
        ..Request::default()
    };
    let prepared = prepare(&format, &request).unwrap();
    for (reply, text) in [
        (r#"{"name": "find", "parameters": {"q": "x"}}"#, false),
        (r#"{"q": 1} ok"#, true),
    ] {
        let ids = format.tokens.encode(reply, Specials::Plain).unwrap();
        let mut engine = Scripted {
            health: Health::default(),
            script: [&ids[..], &[TURN]].concat(),
            at: 0,
            ends: format.defaults().end_ids().to_vec(),
        };
        let mut settled = Settled::default();
        run_prepared(
            &format,
            &mut engine,
            &prepared,
            0,
            &AtomicBool::new(false),
            &mut settled,
        )
        .unwrap();
        assert_eq!(settled.0, if text { ids } else { Vec::new() }, "{reply}");
    }
}

/// Sets a stop flag at its first pick of visible text, and records the events after it.
struct StopsAtText<'a> {
    stop: &'a AtomicBool,
    after: Vec<Event>,
}

impl Listen for StopsAtText<'_> {
    fn event(&mut self, event: Event) {
        if self.stop.load(Ordering::Relaxed) {
            self.after.push(event);
        }
    }

    fn text(&mut self, _: &Pick) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

#[test]
fn a_run_stopped_as_its_reader_settles_at_the_end_releases_nothing() {
    // Plain JSON text, held until the end as a candidate call, then settled as text: the flag set there cancels the run.
    let format = JsonText::new();
    let user = json!({"role": "user", "content": "find x"});
    let request = Request {
        conversation: Conversation {
            tools: tools(),
            ..Conversation::from_openai(&[user], &[]).unwrap()
        },
        parallel_tool_calls: true,
        max_tokens: Some(64),
        ..Request::default()
    };
    let prepared = prepare(&format, &request).unwrap();
    let ids = format
        .tokens
        .encode(r#"{"q": 1} ok"#, Specials::Plain)
        .unwrap();
    let mut engine = Scripted {
        health: Health::default(),
        script: [&ids[..], &[TURN]].concat(),
        at: 0,
        ends: format.defaults().end_ids().to_vec(),
    };
    let stop = AtomicBool::new(false);
    let mut listen = StopsAtText {
        stop: &stop,
        after: Vec::new(),
    };
    let report = run_prepared(&format, &mut engine, &prepared, 0, &stop, &mut listen).unwrap();
    assert_eq!(report.finish, Finish::Cancelled);
    assert_eq!(listen.after, Vec::<Event>::new());
}
