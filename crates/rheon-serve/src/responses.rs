//! Responses: a request's items to the runner's conversation, and the reply to output items and named events.

use std::collections::HashSet;

use rheon_chat::{
    Arguments, Assistant, Call, Choosing, Content, Conversation, Defaults, Event, Finish, Format,
    Message, Part, Phase, Piece, Request, Settings, Tool, ToolCall, ToolResult,
};
use rheon_sample::Pick;
use serde_json::{Map, Value, json};

use crate::{
    ApiError, Config, Stamps,
    chat::{self, Spelling},
    fields::{self, Fields, not, sampling},
    seal::{SealError, Sealer},
    store::Store,
};

/// Published fields that don't change the reply: accepted and ignored, some of them echoed.
const IGNORED: &[&str] = &[
    "metadata",
    "user",
    "safety_identifier",
    "prompt_cache_key",
    "prompt_cache_retention",
    "service_tier",
    "max_tool_calls",
];

/// Published fields that change the reply and that rheon doesn't support: refused by name when set.
const REFUSED: &[&str] = &["background", "conversation", "prompt", "context_management"];

/// Fields this module reads.
const READ: &[&str] = &[
    "model",
    "instructions",
    "input",
    "previous_response_id",
    "store",
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "reasoning",
    "max_output_tokens",
    "include",
    "top_logprobs",
    "text",
    "truncation",
    "stream",
    "stream_options",
];

/// What a reply includes besides its text.
#[derive(Clone, Copy, Debug)]
pub struct Include {
    /// Reasoning items carry `encrypted_content`.
    pub sealed: bool,
    /// Message text carries log probabilities.
    pub logprobs: bool,
}

/// What `include` may ask for.
const INCLUDE_REASONING: &str = "reasoning.encrypted_content";
const INCLUDE_LOGPROBS: &str = "message.output_text.logprobs";

/// The most alternatives a log probability may list, as the reference says.
const MOST_TOP_LOGPROBS: u8 = 20;

/// A Responses request read.
#[derive(Debug)]
pub struct Parsed {
    /// The runner's request.
    pub request: Request,
    /// Whether the reply is streamed.
    pub stream: bool,
    /// Whether the response is held for `previous_response_id`.
    pub store: bool,
    /// What the reply includes.
    pub include: Include,
    /// The history this response goes on from and this request's input, as items: what is held with its output.
    pub history: Vec<Value>,
    /// The request's settings as the response echoes them.
    pub echo: Map<String, Value>,
}

/// The names of a request body's fields that aren't published, which are ignored.
pub fn unknown(body: &Value) -> Vec<String> {
    fields::unknown(body, &[READ, IGNORED, REFUSED])
}

/// What reading a request needs besides its body: the served model, the held responses, the sealer, and the checkpoint's choosing
/// defaults.
pub struct Reading<'a> {
    /// The server's settings.
    pub config: &'a Config,
    /// The held responses.
    pub store: &'a Store,
    /// What seals reasoning.
    pub sealer: &'a Sealer,
    /// The checkpoint's choosing defaults.
    pub defaults: &'a Defaults,
}

/// Reads a Responses request body.
pub fn parse(body: &Value, reading: &Reading<'_>) -> Result<Parsed, ApiError> {
    let object = body
        .as_object()
        .ok_or_else(|| ApiError::invalid(None, "the body must be a JSON object"))?;
    let fields = Fields(object);
    let model = fields
        .str("model")?
        .ok_or_else(|| ApiError::invalid(Some("model"), "`model` is required"))?;
    if !reading.config.serves(model) {
        return Err(ApiError::model_not_found(model));
    }
    refuse(&fields)?;
    let previous = fields.str("previous_response_id")?;
    let mut history = match previous {
        Some(id) => reading
            .store
            .get(id)
            .ok_or_else(|| {
                ApiError::invalid(
                    Some("previous_response_id"),
                    format!("no response `{id}` is held"),
                )
            })?
            .to_vec(),
        None => Vec::new(),
    };
    let held = history.len();
    match fields.get("input") {
        Some(Value::String(text)) => {
            history.push(json!({"type": "message", "role": "user", "content": text}));
        }
        Some(Value::Array(items)) => history.extend(items.iter().cloned()),
        Some(_) => return Err(not("input", "a string or a list of items")),
        None => return Err(ApiError::invalid(Some("input"), "`input` is required")),
    }
    let mut messages = Vec::new();
    if let Some(instructions) = fields.str("instructions")? {
        messages.push(Message::System(Content::Text(instructions.to_owned())));
    }
    messages.extend(turns(&history, held, reading.sealer)?);
    let tools = tools(fields.get("tools"))?;
    let tool_choice = chat::tool_choice(fields.get("tool_choice"), &tools, Spelling::Responses)?;
    let include = include(fields.get("include"))?;
    let logprobs = include.contains(&INCLUDE_LOGPROBS);
    let top_logprobs = top_logprobs(&fields)?;
    let effort = reasoning(&fields)?;
    let request = Request {
        conversation: Conversation { messages, tools },
        settings: Settings {
            reasoning_effort: effort.map(str::to_owned),
            ..Settings::default()
        },
        choosing: sampling(
            &fields,
            &Choosing {
                logprobs: logprobs.then_some(top_logprobs),
                ..Choosing::default()
            },
        )?,
        tool_choice,
        parallel_tool_calls: fields.bool("parallel_tool_calls")?.unwrap_or(true),
        stop: Vec::new(),
        max_tokens: fields
            .uint("max_output_tokens")?
            .map(|limit| usize::try_from(limit).map_err(|_| not("max_output_tokens", "smaller")))
            .transpose()?,
        context: reading.config.context,
        mark_prefix: reading.config.mark_prefix,
    };
    let stream = fields.bool("stream")?.unwrap_or(false);
    stream_options(&fields, stream)?;
    let store = fields.bool("store")?.unwrap_or(true);
    let echo = echo(&fields, reading.defaults, top_logprobs)?;
    Ok(Parsed {
        request,
        stream,
        store,
        include: Include {
            sealed: include.contains(&INCLUDE_REASONING),
            logprobs,
        },
        history,
        echo,
    })
}

/// Refuses the published fields rheon doesn't serve, and values of others it doesn't.
fn refuse(fields: &Fields<'_>) -> Result<(), ApiError> {
    if let Some(&name) = REFUSED.iter().find(|name| fields.get(name).is_some()) {
        return Err(ApiError::unsupported(name));
    }
    if let Some(text) = fields.get("text") {
        let text = text.as_object().ok_or_else(|| not("text", "an object"))?;
        if text
            .get("verbosity")
            .is_some_and(|verbosity| !verbosity.is_null())
        {
            return Err(ApiError::unsupported("text.verbosity"));
        }
        match text.get("format") {
            None | Some(Value::Null) => {}
            Some(format) if format.get("type").and_then(Value::as_str) == Some("text") => {}
            Some(_) => {
                return Err(ApiError::unsupported_value(
                    "text.format",
                    "only `{\"type\": \"text\"}`: the JSON formats need constrained decoding",
                ));
            }
        }
    }
    match fields.str("truncation")? {
        None | Some("disabled") => Ok(()),
        Some(_) => Err(ApiError::unsupported_value(
            "truncation",
            "only `disabled`: `auto` changes what the model sees",
        )),
    }
}

/// The reasoning effort; a summary other than `auto` is refused, as rheon has no summarizer.
fn reasoning<'a>(fields: &Fields<'a>) -> Result<Option<&'a str>, ApiError> {
    let Some(reasoning) = fields.get("reasoning") else {
        return Ok(None);
    };
    let reasoning = reasoning
        .as_object()
        .ok_or_else(|| not("reasoning", "an object"))?;
    let field = |key: &str| reasoning.get(key).filter(|value| !value.is_null());
    match field("summary").map(Value::as_str) {
        None | Some(Some("auto")) => {}
        Some(Some(other)) => {
            return Err(ApiError::unsupported_value(
                "reasoning.summary",
                format!("a summary `{other}`: rheon has no summarizer"),
            ));
        }
        Some(None) => return Err(not("reasoning.summary", "a string")),
    }
    field("effort")
        .map(|effort| {
            effort
                .as_str()
                .ok_or_else(|| not("reasoning.effort", "a string"))
        })
        .transpose()
}

/// What `include` asks for, each of `reasoning.encrypted_content` and `message.output_text.logprobs`; anything else is refused.
fn include(given: Option<&Value>) -> Result<Vec<&'static str>, ApiError> {
    let Some(given) = given else {
        return Ok(Vec::new());
    };
    given
        .as_array()
        .ok_or_else(|| not("include", "a list"))?
        .iter()
        .map(|item| match item.as_str() {
            Some(INCLUDE_REASONING) => Ok(INCLUDE_REASONING),
            Some(INCLUDE_LOGPROBS) => Ok(INCLUDE_LOGPROBS),
            Some(other) => Err(ApiError::unsupported_value(
                "include",
                format!("`{other}` isn't served"),
            )),
            None => Err(not("include", "a list of strings")),
        })
        .collect()
}

/// How many alternatives each log probability lists, from 0 to 20.
fn top_logprobs(fields: &Fields<'_>) -> Result<u8, ApiError> {
    fields.uint("top_logprobs")?.map_or(Ok(0), |n| {
        u8::try_from(n)
            .ok()
            .filter(|&n| n <= MOST_TOP_LOGPROBS)
            .ok_or_else(|| not("top_logprobs", &format!("from 0 to {MOST_TOP_LOGPROBS}")))
    })
}

/// `stream_options` only with `stream: true`; `include_obfuscation` is accepted and changes nothing.
fn stream_options(fields: &Fields<'_>, stream: bool) -> Result<(), ApiError> {
    let Some(options) = fields.get("stream_options") else {
        return Ok(());
    };
    if !stream {
        return Err(ApiError::invalid(
            Some("stream_options"),
            "`stream_options` is only allowed with `stream: true`",
        ));
    }
    let options = options
        .as_object()
        .ok_or_else(|| not("stream_options", "an object"))?;
    match options.get("include_obfuscation") {
        None | Some(Value::Null | Value::Bool(_)) => Ok(()),
        Some(_) => Err(not("stream_options.include_obfuscation", "a boolean")),
    }
}

/// The function tools offered; other types are refused by type, and `strict: true` as it needs constrained decoding.
fn tools(given: Option<&Value>) -> Result<Vec<Tool>, ApiError> {
    let tools = match given {
        None => return Ok(Vec::new()),
        Some(Value::Array(tools)) => tools,
        Some(_) => return Err(not("tools", "a list of tools")),
    };
    tools
        .iter()
        .enumerate()
        .map(|(i, tool)| {
            let at = format!("tools[{i}]");
            let mut function = tool
                .as_object()
                .cloned()
                .ok_or_else(|| not(&at, "an object"))?;
            // Removed in place, so the definition keeps its keys' order, as Chat Completions gives it.
            match function
                .shift_remove("type")
                .as_ref()
                .and_then(Value::as_str)
            {
                Some("function") => {}
                Some(other) => {
                    return Err(ApiError::unsupported_value(
                        &format!("{at}.type"),
                        format!("tools of type `{other}` aren't served: only functions"),
                    ));
                }
                None => return Err(not(&format!("{at}.type"), "a string")),
            }
            let name = function
                .get("name")
                .and_then(Value::as_str)
                .ok_or_else(|| not(&format!("{at}.name"), "a string"))?
                .to_owned();
            // What is echoed must read back as the reference types it.
            if function
                .get("description")
                .is_some_and(|text| !text.is_null() && !text.is_string())
            {
                return Err(not(&format!("{at}.description"), "a string"));
            }
            if function
                .get("parameters")
                .is_some_and(|schema| !schema.is_null() && !schema.is_object())
            {
                return Err(not(&format!("{at}.parameters"), "an object"));
            }
            match function.get("strict") {
                None | Some(Value::Null | Value::Bool(false)) => {}
                Some(Value::Bool(true)) => {
                    return Err(ApiError::unsupported_value(
                        &format!("{at}.strict"),
                        "`strict: true` needs constrained decoding, which rheon doesn't have",
                    ));
                }
                Some(_) => return Err(not(&format!("{at}.strict"), "a boolean")),
            }
            Ok(Tool { name, function })
        })
        .collect()
}

/// The request's settings as the response echoes them: as given, else the reference's values; `temperature` and `top_p` as given,
/// else the checkpoint's.
fn echo(
    fields: &Fields<'_>,
    defaults: &Defaults,
    top_logprobs: u8,
) -> Result<Map<String, Value>, ApiError> {
    let given = |key: &str| fields.get(key).cloned().unwrap_or(Value::Null);
    let or = |key: &str, default: Value| fields.get(key).cloned().unwrap_or(default);
    let tools: Vec<Value> = (fields
        .get("tools")
        .and_then(Value::as_array)
        .into_iter()
        .flatten())
    .map(|tool| {
        let mut tool = tool.clone();
        tool["strict"] = json!(false);
        tool
    })
    .collect();
    let reasoning = fields.get("reasoning");
    let reasoning_field = |key: &str| {
        reasoning
            .and_then(|reasoning| reasoning.get(key))
            .cloned()
            .unwrap_or(Value::Null)
    };
    // Echoed fields that aren't read are still checked, so the response reads back.
    for key in ["user", "safety_identifier", "prompt_cache_key"] {
        fields.str(key)?;
    }
    fields.uint("max_tool_calls")?;
    if let Some(metadata) = fields.get("metadata")
        && !metadata
            .as_object()
            .is_some_and(|metadata| metadata.values().all(Value::is_string))
    {
        return Err(not("metadata", "an object of strings"));
    }
    // Numbers as given, unrounded; else the checkpoint's.
    let greedy = !defaults.do_sample;
    let default_temperature = if greedy { 0.0 } else { defaults.temperature };
    let temperature = or("temperature", json!(f64::from(default_temperature)));
    let top_p = or("top_p", json!(f64::from(defaults.top_p)));
    let mut echo = Map::new();
    for (key, value) in [
        ("background", json!(false)),
        ("instructions", given("instructions")),
        ("max_output_tokens", given("max_output_tokens")),
        ("max_tool_calls", given("max_tool_calls")),
        ("metadata", or("metadata", json!({}))),
        (
            "parallel_tool_calls",
            or("parallel_tool_calls", json!(true)),
        ),
        ("previous_response_id", given("previous_response_id")),
        ("prompt_cache_key", given("prompt_cache_key")),
        (
            "reasoning",
            json!({"effort": reasoning_field("effort"), "summary": reasoning_field("summary")}),
        ),
        ("safety_identifier", given("safety_identifier")),
        ("store", or("store", json!(true))),
        ("temperature", temperature),
        ("text", json!({"format": {"type": "text"}})),
        ("tool_choice", or("tool_choice", json!("auto"))),
        ("tools", Value::Array(tools)),
        ("top_logprobs", json!(top_logprobs)),
        ("top_p", top_p),
        ("truncation", json!("disabled")),
        ("user", given("user")),
    ] {
        echo.insert(key.to_owned(), value);
    }
    Ok(echo)
}

/// The messages of `items`, in order: system, developer and user messages as they are, a run of assistant-side items as one
/// assistant turn with its parts in the items' order, and each call's output as a tool result linked to an earlier call. The first
/// `held` items come from a held response; refusals name the input's item by its place after them.
fn turns(items: &[Value], held: usize, sealer: &Sealer) -> Result<Vec<Message>, ApiError> {
    let mut messages = Vec::new();
    let mut turn: Option<Assistant> = None;
    let mut calls = HashSet::new();
    for (i, item) in items.iter().enumerate() {
        let at = if i < held {
            "previous_response_id".to_owned()
        } else {
            format!("input[{}]", i - held)
        };
        let kind = item
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or("message");
        let role = item.get("role").and_then(Value::as_str);
        let piece = match (kind, role) {
            ("message", Some("assistant")) => Some(assistant_text(item, &at)?),
            ("reasoning", _) => reasoning_item(item, &at, sealer)?,
            ("function_call", _) => {
                let call = call(item, &at)?;
                calls.extend(call.id.clone());
                Some(Piece::Call(call))
            }
            _ => None,
        };
        // An assistant-side item goes on the turn; a reasoning item with a summary alone carries nothing, and ends no turn.
        if piece.is_some() || kind == "reasoning" {
            if let Some(piece) = piece {
                turn.get_or_insert_with(Assistant::default)
                    .parts
                    .push(piece);
            }
            continue;
        }
        messages.extend(turn.take().map(Message::Assistant));
        messages.push(match (kind, role) {
            ("message", Some(role)) => {
                let content = content(item.get("content"), &format!("{at}.content"))?;
                match role {
                    "system" => Message::System(content),
                    "developer" => Message::Developer(content),
                    "user" => Message::User(content),
                    other => {
                        return Err(ApiError::invalid(
                            Some(&format!("{at}.role")),
                            format!("a role rheon doesn't take: `{other}`"),
                        ));
                    }
                }
            }
            ("message", None) => return Err(not(&format!("{at}.role"), "a string")),
            ("function_call_output", _) => {
                let call_id = text(item, "call_id", &at)?;
                if !calls.contains(&call_id) {
                    return Err(ApiError::invalid(
                        Some(&format!("{at}.call_id")),
                        format!("no call `{call_id}` earlier in the history"),
                    ));
                }
                Message::Tool(ToolResult {
                    call_id: Some(call_id),
                    content: content(item.get("output"), &format!("{at}.output"))?,
                })
            }
            (other, _) => {
                return Err(ApiError::unsupported_value(
                    &format!("{at}.type"),
                    format!("items of type `{other}` aren't served"),
                ));
            }
        });
    }
    messages.extend(turn.map(Message::Assistant));
    Ok(messages)
}

/// A string field of `item`.
fn text(item: &Value, key: &str, at: &str) -> Result<String, ApiError> {
    item.get(key)
        .and_then(Value::as_str)
        .map(str::to_owned)
        .ok_or_else(|| not(&format!("{at}.{key}"), "a string"))
}

/// A message's content, or a call's output, at `at`: a string, or text parts (`input_text`, `output_text`); others are refused.
fn content(given: Option<&Value>, at: &str) -> Result<Content, ApiError> {
    match given {
        Some(Value::String(text)) => Ok(Content::Text(text.clone())),
        Some(Value::Array(parts)) => parts
            .iter()
            .enumerate()
            .map(|(j, part)| {
                let at = format!("{at}[{j}]");
                match part.get("type").and_then(Value::as_str) {
                    Some("input_text" | "output_text") => text(part, "text", &at).map(Part::Text),
                    Some(other) => Err(ApiError::unsupported_value(
                        &format!("{at}.type"),
                        format!("content parts of type `{other}` aren't served"),
                    )),
                    None => Err(not(&format!("{at}.type"), "a string")),
                }
            })
            .collect::<Result<_, _>>()
            .map(Content::Parts),
        _ => Err(not(at, "a string or a list of text parts")),
    }
}

/// An assistant message's text, with its phase.
fn assistant_text(item: &Value, at: &str) -> Result<Piece, ApiError> {
    let phase = match item.get("phase").and_then(Value::as_str) {
        None => None,
        Some("commentary") => Some(Phase::Commentary),
        Some("final_answer") => Some(Phase::Final),
        Some(_) => {
            return Err(not(
                &format!("{at}.phase"),
                "`commentary` or `final_answer`",
            ));
        }
    };
    let text = content(item.get("content"), &format!("{at}.content"))?
        .text()
        .unwrap_or_default();
    Ok(Piece::Text { text, phase })
}

/// Whether `item` is a reasoning item that carries `encrypted_content`.
fn sealed(item: &Value) -> bool {
    item["type"] == "reasoning"
        && item
            .get("encrypted_content")
            .is_some_and(|value| !value.is_null())
}

/// Whether a request's prompt depends on what this server holds or sealed: it names a previous response, or a reasoning item of its
/// input carries `encrypted_content`.
pub fn resolved(body: &Value) -> bool {
    body.get("previous_response_id")
        .is_some_and(|id| !id.is_null())
        || body["input"]
            .as_array()
            .is_some_and(|items| items.iter().any(sealed))
}

/// `history` as resolved, for a trace: each reasoning item that carries `encrypted_content` with its text in plain `content` instead.
pub fn plain(history: &[Value], sealer: &Sealer) -> Vec<Value> {
    let opened = |item: &Value| {
        if !sealed(item) {
            return None;
        }
        let envelope = item.get("encrypted_content")?.as_str()?;
        let text = sealer.open(envelope)?;
        let mut item = item.clone();
        let fields = item.as_object_mut()?;
        fields.remove("encrypted_content");
        fields.insert(
            "content".into(),
            json!([{"type": "reasoning_text", "text": text}]),
        );
        Some(item)
    };
    (history.iter())
        .map(|item| opened(item).unwrap_or_else(|| item.clone()))
        .collect()
}

/// A reasoning item's reasoning: from `encrypted_content` when it has one, which must open, else from `content`; none from a
/// summary alone.
fn reasoning_item(item: &Value, at: &str, sealer: &Sealer) -> Result<Option<Piece>, ApiError> {
    if let Some(sealed) = item
        .get("encrypted_content")
        .filter(|value| !value.is_null())
    {
        let at = format!("{at}.encrypted_content");
        let envelope = sealed.as_str().ok_or_else(|| not(&at, "a string"))?;
        let text = sealer.open(envelope).ok_or_else(|| {
            ApiError::invalid(
                Some(&at),
                "reasoning that doesn't open: sealed by another server's key or for another model",
            )
        })?;
        return Ok(Some(Piece::Reasoning(text)));
    }
    let parts = match item.get("content") {
        None | Some(Value::Null) => return Ok(None),
        Some(Value::Array(parts)) => parts,
        Some(_) => {
            return Err(not(
                &format!("{at}.content"),
                "a list of reasoning text parts",
            ));
        }
    };
    let text = parts
        .iter()
        .enumerate()
        .map(|(j, part)| match part.get("type").and_then(Value::as_str) {
            Some("reasoning_text") => text(part, "text", &format!("{at}.content[{j}]")),
            _ => Err(not(&format!("{at}.content[{j}].type"), "`reasoning_text`")),
        })
        .collect::<Result<String, _>>()?;
    Ok(Some(Piece::Reasoning(text)))
}

/// A `function_call` item as a call: its `call_id`, name and arguments as a JSON string.
fn call(item: &Value, at: &str) -> Result<ToolCall, ApiError> {
    Ok(ToolCall {
        id: Some(text(item, "call_id", at)?),
        name: text(item, "name", at)?,
        arguments: Arguments::from_text(&text(item, "arguments", at)?),
    })
}

/// One named event of a streamed response, before its sequence number.
pub struct Named {
    /// Its type.
    pub kind: &'static str,
    /// Its fields, `type` included.
    pub body: Value,
}

impl Named {
    /// An event of type `kind` with `body`.
    pub fn new(kind: &'static str, mut body: Value) -> Self {
        body["type"] = json!(kind);
        Self { kind, body }
    }
}

/// What makes a response's ids and seals its reasoning.
pub struct Make<'a> {
    /// Ids.
    pub stamps: &'a Stamps,
    /// Sealing.
    pub sealer: &'a Sealer,
}

/// The item being written.
enum Open {
    Reasoning {
        id: String,
        text: String,
        cut: bool,
    },
    Message {
        id: String,
        text: String,
        phase: Option<Phase>,
        entries: Vec<Value>,
    },
}

/// A response's output as it is made: the runner's events become output items and the events that stream them, so the whole
/// response is what the events build. A run of reasoning is one item, a run of visible text of one phase one message, each closed
/// call its own item; an unfinished call's text is a message at the end.
pub struct Outputs {
    sealed: bool,
    logprobs: bool,
    items: Vec<Value>,
    open: Option<Open>,
    phase: Option<Phase>,
    /// Log probability entries waiting for a message's text.
    waiting: Vec<Value>,
    unfinished: String,
}

impl Outputs {
    /// The output of a response whose reasoning is sealed when `sealed`, with log probabilities when `logprobs`.
    pub const fn new(sealed: bool, logprobs: bool) -> Self {
        Self {
            sealed,
            logprobs,
            items: Vec::new(),
            open: None,
            phase: None,
            waiting: Vec::new(),
            unfinished: String::new(),
        }
    }

    /// The output items so far, closed ones only.
    pub fn items(&self) -> &[Value] {
        &self.items
    }

    /// A pick of visible text: its entry waits for a message's text.
    pub fn text<F: Format>(&mut self, format: &F, pick: &Pick) {
        if self.logprobs {
            self.waiting.push(chat::entry(format, pick));
        }
    }

    /// The events of `event`.
    pub fn event(&mut self, make: &Make<'_>, event: Event) -> Result<Vec<Named>, SealError> {
        let mut out = Vec::new();
        match event {
            Event::Reasoning(text) if !text.is_empty() => {
                if !matches!(self.open, Some(Open::Reasoning { .. })) {
                    self.close(make, false, &mut out)?;
                    self.open_reasoning(make, &mut out);
                }
                if let Some(Open::Reasoning { id, text: all, .. }) = &mut self.open {
                    all.push_str(&text);
                    out.push(Named::new(
                        "response.reasoning_text.delta",
                        json!({"item_id": id, "output_index": self.items.len(), "content_index": 0, "delta": text}),
                    ));
                }
            }
            Event::Content(text) | Event::Malformed { raw: text, .. } if !text.is_empty() => {
                self.message_text(make, &text, &mut out)?;
            }
            Event::Phase(phase) => {
                if matches!(&self.open, Some(Open::Message { phase: open, .. }) if *open != Some(phase))
                {
                    self.close(make, false, &mut out)?;
                }
                self.phase = Some(phase);
            }
            Event::Call(call) => {
                self.close(make, false, &mut out)?;
                self.call(make, &call, &mut out);
                // Text after a call has no phase until one is given, as the reply's history reads it.
                self.phase = None;
            }
            Event::Unfinished(raw) => self.unfinished.push_str(&raw),
            Event::ReasoningCut => {
                if let Some(Open::Reasoning { cut, .. }) = &mut self.open {
                    *cut = true;
                }
            }
            _ => {}
        }
        Ok(out)
    }

    /// The last events once the reply ended as `finish`: an unfinished call's text, then every open item closed, incomplete if
    /// the limit cut it: a message being written, or reasoning the reader says was cut.
    pub fn end(&mut self, make: &Make<'_>, finish: Finish) -> Result<Vec<Named>, SealError> {
        let mut out = Vec::new();
        if self.unfinished.is_empty() {
            // Reasoning is cut only where the reader says so; a message open at the limit is cut.
            let cut = finish == Finish::Limit && matches!(self.open, Some(Open::Message { .. }));
            self.close(make, cut, &mut out)?;
        } else {
            // The reply was cut inside a call: what came before it is whole; the call's text, in its phase, is not.
            let text = std::mem::take(&mut self.unfinished);
            self.close(make, false, &mut out)?;
            self.message_text(make, &text, &mut out)?;
            self.close(make, true, &mut out)?;
        }
        Ok(out)
    }

    /// Closes what is open as incomplete, for a response that failed.
    pub fn fail(&mut self, make: &Make<'_>) -> Vec<Named> {
        let mut out = Vec::new();
        if self.close(make, true, &mut out).is_err() {
            // Reasoning that couldn't be sealed is still what was sent.
            self.sealed = false;
            let _ = self.close(make, true, &mut out);
        }
        out
    }

    fn open_reasoning(&mut self, make: &Make<'_>, out: &mut Vec<Named>) {
        let id = make.stamps.id("rs_");
        let index = self.items.len();
        out.push(Named::new(
            "response.output_item.added",
            json!({"output_index": index, "item": {"id": id, "type": "reasoning", "status": "in_progress", "summary": [], "content": []}}),
        ));
        out.push(Named::new(
            "response.content_part.added",
            json!({"item_id": id, "output_index": index, "content_index": 0, "part": {"type": "reasoning_text", "text": ""}}),
        ));
        self.open = Some(Open::Reasoning {
            id,
            text: String::new(),
            cut: false,
        });
    }

    /// Visible text, in the open message, or a new one.
    fn message_text(
        &mut self,
        make: &Make<'_>,
        text: &str,
        out: &mut Vec<Named>,
    ) -> Result<(), SealError> {
        if !matches!(self.open, Some(Open::Message { .. })) {
            self.close(make, false, out)?;
            let id = make.stamps.id("msg_");
            let index = self.items.len();
            let mut item = json!({"id": id, "type": "message", "role": "assistant", "status": "in_progress", "content": []});
            if let Some(phase) = self.phase {
                item["phase"] = phase_name(phase);
            }
            out.push(Named::new(
                "response.output_item.added",
                json!({"output_index": index, "item": item}),
            ));
            out.push(Named::new(
                "response.content_part.added",
                json!({"item_id": id, "output_index": index, "content_index": 0,
                    "part": {"type": "output_text", "text": "", "annotations": [], "logprobs": []}}),
            ));
            self.open = Some(Open::Message {
                id,
                text: String::new(),
                phase: self.phase,
                entries: Vec::new(),
            });
        }
        let waiting = std::mem::take(&mut self.waiting);
        if let Some(Open::Message {
            id,
            text: all,
            entries,
            ..
        }) = &mut self.open
        {
            all.push_str(text);
            let lite: Vec<Value> = waiting.iter().map(without_bytes).collect();
            entries.extend(waiting);
            out.push(Named::new(
                "response.output_text.delta",
                json!({"item_id": id, "output_index": self.items.len(), "content_index": 0, "delta": text, "logprobs": lite}),
            ));
        }
        Ok(())
    }

    /// A closed call, as its own item, released whole.
    fn call(&mut self, make: &Make<'_>, call: &Call, out: &mut Vec<Named>) {
        let id = make.stamps.id("fc_");
        let call_id = call.id.clone().unwrap_or_else(|| make.stamps.id("call_"));
        let index = self.items.len();
        let arguments = call.arguments_json();
        let item = |status: &str, arguments: &str| json!({"id": id, "type": "function_call", "status": status, "call_id": call_id, "name": call.name, "arguments": arguments});
        out.push(Named::new(
            "response.output_item.added",
            json!({"output_index": index, "item": item("in_progress", "")}),
        ));
        out.push(Named::new(
            "response.function_call_arguments.delta",
            json!({"item_id": id, "output_index": index, "delta": arguments}),
        ));
        out.push(Named::new(
            "response.function_call_arguments.done",
            json!({"item_id": id, "output_index": index, "name": call.name, "arguments": arguments}),
        ));
        let done = item("completed", &arguments);
        out.push(Named::new(
            "response.output_item.done",
            json!({"output_index": index, "item": done}),
        ));
        self.items.push(done);
    }

    /// Closes the open item, `incomplete` if `cut`.
    fn close(&mut self, make: &Make<'_>, cut: bool, out: &mut Vec<Named>) -> Result<(), SealError> {
        // Sealed before anything is taken, so an item that can't be sealed stays open.
        let sealed = match &self.open {
            Some(Open::Reasoning { text, .. }) if self.sealed => Some(make.sealer.seal(text)?),
            _ => None,
        };
        let Some(open) = self.open.take() else {
            return Ok(());
        };
        let index = self.items.len();
        let item = match open {
            Open::Reasoning {
                id,
                text,
                cut: inside,
            } => {
                let status = if cut || inside {
                    "incomplete"
                } else {
                    "completed"
                };
                let part = json!({"type": "reasoning_text", "text": text});
                out.push(Named::new(
                    "response.reasoning_text.done",
                    json!({"item_id": id, "output_index": index, "content_index": 0, "text": text}),
                ));
                out.push(Named::new(
                    "response.content_part.done",
                    json!({"item_id": id, "output_index": index, "content_index": 0, "part": part}),
                ));
                let mut item = json!({"id": id, "type": "reasoning", "status": status, "summary": [], "content": [part]});
                if let Some(sealed) = sealed {
                    item["encrypted_content"] = json!(sealed);
                }
                item
            }
            Open::Message {
                id,
                text,
                phase,
                mut entries,
            } => {
                // Entries still waiting at a message's end (its trimmed edge) are its own.
                entries.append(&mut self.waiting);
                let status = if cut { "incomplete" } else { "completed" };
                let part = json!({"type": "output_text", "text": text, "annotations": [], "logprobs": entries});
                let lite: Vec<Value> = entries.iter().map(without_bytes).collect();
                out.push(Named::new(
                    "response.output_text.done",
                    json!({"item_id": id, "output_index": index, "content_index": 0, "text": text, "logprobs": lite}),
                ));
                out.push(Named::new(
                    "response.content_part.done",
                    json!({"item_id": id, "output_index": index, "content_index": 0, "part": part}),
                ));
                let mut item = json!({"id": id, "type": "message", "role": "assistant", "status": status, "content": [part]});
                if let Some(phase) = phase {
                    item["phase"] = phase_name(phase);
                }
                item
            }
        };
        out.push(Named::new(
            "response.output_item.done",
            json!({"output_index": index, "item": item}),
        ));
        self.items.push(item);
        Ok(())
    }
}

/// A phase as the wire names it.
fn phase_name(phase: Phase) -> Value {
    json!(match phase {
        Phase::Commentary => "commentary",
        Phase::Final => "final_answer",
    })
}

/// A log probability entry as delta and done events give it: without `bytes`.
fn without_bytes(entry: &Value) -> Value {
    let mut entry = entry.clone();
    if let Some(entry) = entry.as_object_mut() {
        entry.remove("bytes");
        for top in entry
            .get_mut("top_logprobs")
            .and_then(Value::as_array_mut)
            .into_iter()
            .flatten()
        {
            top.as_object_mut().map(|top| top.remove("bytes"));
        }
    }
    entry
}

/// What every response object of a request says of it.
pub struct Head {
    /// The response's id.
    pub id: String,
    /// When it was made, in Unix seconds.
    pub created: u64,
    /// The model's id.
    pub model: String,
    /// The request's settings, echoed.
    pub echo: Map<String, Value>,
}

impl Head {
    /// The response object with `status`, `output` and `usage`; `error` and `incomplete_details` where they apply, and
    /// `completed_at` once completed.
    pub fn response(
        &self,
        status: &str,
        output: &[Value],
        usage: &Value,
        error: &Value,
        completed_at: Option<u64>,
    ) -> Value {
        let incomplete = if status == "incomplete" {
            json!({"reason": "max_output_tokens"})
        } else {
            Value::Null
        };
        let mut response = json!({
            "id": self.id,
            "object": "response",
            "created_at": self.created,
            "status": status,
            "completed_at": completed_at,
            "error": error,
            "incomplete_details": incomplete,
            "model": self.model,
            "output": output,
            "usage": usage,
        });
        if let Some(response) = response.as_object_mut() {
            response.extend(self.echo.clone());
        }
        response
    }
}

/// The response's usage, counted as Chat Completions counts it.
pub fn usage(counts: &chat::Counts) -> Value {
    json!({
        "input_tokens": counts.prompt,
        "input_tokens_details": {"cached_tokens": counts.reused},
        "output_tokens": counts.reply,
        "output_tokens_details": {"reasoning_tokens": counts.reasoning},
        "total_tokens": counts.prompt + counts.reply,
    })
}

/// `error` with the field it names spelled as Responses spells it: the conversation is `input`, the reasoning effort
/// `reasoning.effort`.
pub fn respelled(mut error: ApiError) -> ApiError {
    error.param = error.param.map(|param| match param.as_str() {
        "messages" => "input".to_owned(),
        "reasoning_effort" => "reasoning.effort".to_owned(),
        _ => param,
    });
    error
}

#[cfg(test)]
mod tests {
    use rheon_chat::testing::Made;
    use rheon_sample::{Likely, Logprobs, Pick};

    use super::*;
    use crate::Stamps;

    fn pick(token: u8, logprob: f32) -> Pick {
        Pick {
            token: u32::from(token),
            logprobs: Some(Logprobs {
                chosen: logprob,
                top: vec![Likely {
                    token: u32::from(token),
                    logprob,
                }],
            }),
        }
    }

    #[test]
    fn items_and_tools_read_into_the_conversation_chat_completions_reads() {
        let config = Config::new("made");
        let store = Store::new(0);
        let sealer = Sealer::new(None, "made").unwrap();
        let defaults = Defaults::default();
        let reading = Reading {
            config: &config,
            store: &store,
            sealer: &sealer,
            defaults: &defaults,
        };
        let parameters = json!({"type": "object", "properties": {"q": {"type": "string"}}});
        let body = json!({
            "model": "made",
            "instructions": "be brief",
            "input": [
                {"role": "user", "content": [{"type": "input_text", "text": "find x"}]},
                {"type": "reasoning", "summary": [], "content": [{"type": "reasoning_text", "text": "look"}]},
                {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Looking."}]},
                {"type": "function_call", "call_id": "c1", "name": "find", "arguments": "{\"q\": \"x\"}"},
                {"type": "function_call_output", "call_id": "c1", "output": "one"},
            ],
            "tools": [{"type": "function", "name": "find", "description": "Finds.", "parameters": parameters}],
        });
        let parsed = parse(&body, &reading).unwrap();
        let chat = Conversation::from_openai(
            &[
                json!({"role": "system", "content": "be brief"}),
                json!({"role": "user", "content": [{"type": "text", "text": "find x"}]}),
                json!({"role": "assistant", "reasoning_content": "look", "content": "Looking.", "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "find", "arguments": "{\"q\": \"x\"}"}},
                ]}),
                json!({"role": "tool", "tool_call_id": "c1", "content": "one"}),
            ],
            &[json!({"type": "function", "function": {"name": "find", "description": "Finds.", "parameters": parameters}})],
        )
        .unwrap();
        assert_eq!(parsed.request.conversation, chat);
        // In the same order too, as an encoding writes a definition's keys as they come.
        let keys = |tool: &Tool| tool.function.keys().cloned().collect::<Vec<_>>();
        assert_eq!(
            keys(&parsed.request.conversation.tools[0]),
            keys(&chat.tools[0])
        );
        assert_eq!(keys(&chat.tools[0]), ["name", "description", "parameters"]);
    }

    /// A call to `find`, with no arguments.
    fn call() -> Call {
        Call {
            id: None,
            name: "find".into(),
            arguments: Map::new(),
            raw: Vec::new(),
            problems: Vec::new(),
        }
    }

    /// The output of `events`, ended as `finish`: each item's type, status, phase and text.
    fn run(events: Vec<Event>, finish: Finish) -> Vec<(String, String, Value, Value)> {
        let stamps = Stamps::counted(0);
        let sealer = Sealer::new(None, "made").unwrap();
        let make = Make {
            stamps: &stamps,
            sealer: &sealer,
        };
        let mut outputs = Outputs::new(false, false);
        for event in events {
            outputs.event(&make, event).unwrap();
        }
        outputs.end(&make, finish).unwrap();
        (outputs.items().iter())
            .map(|item| {
                let text = |key: &str| item[key].as_str().unwrap().to_owned();
                (
                    text("type"),
                    text("status"),
                    item["phase"].clone(),
                    item["content"][0]["text"].clone(),
                )
            })
            .collect()
    }

    #[test]
    fn a_call_ends_a_phase_and_a_cut_call_keeps_it_and_what_came_before_is_whole() {
        let commentary = || Event::Phase(Phase::Commentary);
        let items = run(
            vec![
                commentary(),
                Event::Content("a".into()),
                Event::Call(call()),
                Event::Content("b".into()),
            ],
            Finish::End(0),
        );
        let message = |status: &str, phase: Value, text: &str| {
            ("message".to_owned(), status.to_owned(), phase, json!(text))
        };
        assert_eq!(
            items,
            [
                message("completed", json!("commentary"), "a"),
                (
                    "function_call".to_owned(),
                    "completed".to_owned(),
                    Value::Null,
                    Value::Null
                ),
                message("completed", Value::Null, "b"),
            ]
        );
        let items = run(
            vec![
                commentary(),
                Event::Content("a".into()),
                Event::Unfinished("<call>find".into()),
            ],
            Finish::Limit,
        );
        assert_eq!(
            items,
            [
                message("completed", json!("commentary"), "a"),
                message("incomplete", json!("commentary"), "<call>find"),
            ]
        );
    }

    #[test]
    fn reasoning_that_can_t_be_sealed_fails_with_what_was_sent() {
        let stamps = Stamps::counted(0);
        let sealer = Sealer::failing();
        let make = Make {
            stamps: &stamps,
            sealer: &sealer,
        };
        let mut outputs = Outputs::new(true, false);
        outputs
            .event(&make, Event::Reasoning("why".into()))
            .unwrap();
        std::assert_matches!(
            outputs.event(&make, Event::Content("a".into())).err(),
            Some(SealError::MissingNonce)
        );
        outputs.fail(&make);
        let item = &outputs.items()[0];
        assert_eq!(
            (
                &item["status"],
                &item["content"][0]["text"],
                item.get("encrypted_content")
            ),
            (&json!("incomplete"), &json!("why"), None)
        );
        let error = respelled(ApiError::unsupported_value("reasoning_effort", "x"));
        assert_eq!(error.param.as_deref(), Some("reasoning.effort"));
    }

    #[test]
    fn entries_held_at_a_message_s_edge_are_its_own_and_done_has_them_all() {
        let (format, stamps) = (Made::new(), Stamps::counted(0));
        let sealer = Sealer::new(None, "made").unwrap();
        let make = Make {
            stamps: &stamps,
            sealer: &sealer,
        };
        let mut outputs = Outputs::new(false, true);
        let mut named = Vec::new();
        // Two text deltas, then an id of visible text whose text a trimmed edge held, then a call.
        for (token, logprob) in [(b'a', -0.5), (b'b', -1.0)] {
            outputs.text(&format, &pick(token, logprob));
            named.extend(
                outputs
                    .event(&make, Event::Content(char::from(token).to_string()))
                    .unwrap(),
            );
        }
        outputs.text(&format, &pick(b' ', -1.5));
        let call = rheon_chat::Call {
            id: None,
            name: "find".into(),
            arguments: Map::new(),
            raw: Vec::new(),
            problems: Vec::new(),
        };
        named.extend(outputs.event(&make, Event::Call(call)).unwrap());
        named.extend(outputs.end(&make, Finish::End(0)).unwrap());
        let tokens = |entries: &Value| -> Vec<String> {
            (entries.as_array().into_iter().flatten())
                .map(|entry| entry["token"].as_str().unwrap().to_owned())
                .collect()
        };
        let of = |kind: &str| -> Vec<&Value> {
            named
                .iter()
                .filter(|event| event.kind == kind)
                .map(|event| &event.body)
                .collect()
        };
        let deltas: Vec<Vec<String>> = of("response.output_text.delta")
            .iter()
            .map(|delta| tokens(&delta["logprobs"]))
            .collect();
        assert_eq!(deltas, [vec!["a".to_owned()], vec!["b".to_owned()]]);
        let done = of("response.output_text.done");
        assert_eq!(tokens(&done[0]["logprobs"]), ["a", "b", " "]);
        assert!(done[0]["logprobs"][0].get("bytes").is_none());
        let message = &outputs.items()[0];
        assert_eq!(tokens(&message["content"][0]["logprobs"]), ["a", "b", " "]);
        assert_eq!(message["content"][0]["logprobs"][0]["bytes"], json!([b'a']));
        assert_eq!(outputs.items()[1]["type"], "function_call");
        assert_eq!(format.bytes(u32::from(b'a')), b"a");
    }
}
