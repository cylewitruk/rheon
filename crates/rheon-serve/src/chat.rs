//! Chat Completions: a request to the runner's, and its choices to the reply.

use std::mem;

use rheon_chat::{
    Choosing, Conversation, Event, Finish, Format, Report, Request, Settings, Tool, ToolChoice,
    permitted,
};
use rheon_sample::{Penalties, Pick};
use serde_json::{Map, Value, json};

use crate::{ApiError, Config, Stamps};

/// Published fields that don't change the reply: accepted and ignored.
const IGNORED: &[&str] = &["user", "metadata", "service_tier"];

/// Published fields that change the reply and that rheon doesn't support: refused by name when set.
const REFUSED: &[&str] = &[
    "audio",
    "prediction",
    "web_search_options",
    "verbosity",
    "functions",
    "function_call",
    "moderation",
];

/// Fields that may not be null.
const NOT_NULL: &[&str] = &[
    "model",
    "messages",
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "response_format",
];

/// Fields this module reads.
const READ: &[&str] = &[
    "model",
    "messages",
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "seed",
    "presence_penalty",
    "frequency_penalty",
    "reasoning_effort",
    "chat_template_kwargs",
    "max_completion_tokens",
    "max_tokens",
    "stop",
    "n",
    "stream",
    "stream_options",
    "logprobs",
    "top_logprobs",
    "response_format",
    "store",
    "logit_bias",
    "modalities",
];

/// The most choices a request may ask for, as the reference says.
const MOST_CHOICES: u64 = 128;

/// The most alternatives a log probability may list, as the reference says.
const MOST_TOP_LOGPROBS: u8 = 20;

/// A request read: the runner's request, the number of choices and how the reply is sent.
#[derive(Debug)]
pub struct Parsed {
    /// The runner's request.
    pub request: Request,
    /// How many choices.
    pub n: u32,
    /// Whether the reply is streamed.
    pub stream: bool,
    /// Whether a streamed reply ends with a usage chunk.
    pub include_usage: bool,
}

/// The names of a request body's fields that aren't published, which are ignored.
pub fn unknown(body: &Value) -> Vec<String> {
    body.as_object()
        .into_iter()
        .flat_map(|object| object.keys())
        .filter(|key| {
            [READ, IGNORED, REFUSED]
                .iter()
                .all(|known| !known.contains(&key.as_str()))
        })
        .cloned()
        .collect()
}

/// A request body's fields: null is as if absent.
struct Fields<'a>(&'a Map<String, Value>);

impl<'a> Fields<'a> {
    fn get(&self, key: &str) -> Option<&'a Value> {
        self.0.get(key).filter(|value| !value.is_null())
    }

    fn bool(&self, key: &str) -> Result<Option<bool>, ApiError> {
        self.get(key)
            .map(|value| value.as_bool().ok_or_else(|| not(key, "a boolean")))
            .transpose()
    }

    fn str(&self, key: &str) -> Result<Option<&'a str>, ApiError> {
        self.get(key)
            .map(|value| value.as_str().ok_or_else(|| not(key, "a string")))
            .transpose()
    }

    fn uint(&self, key: &str) -> Result<Option<u64>, ApiError> {
        self.get(key)
            .map(|value| {
                value
                    .as_u64()
                    .ok_or_else(|| not(key, "a non-negative integer"))
            })
            .transpose()
    }

    /// A number within `low..=high`, checked before it is rounded to `f32`.
    fn number(&self, key: &str, low: f64, high: f64) -> Result<Option<f32>, ApiError> {
        self.get(key)
            .map(|value| {
                let number = value.as_f64().filter(|x| (low..=high).contains(x));
                #[expect(clippy::cast_possible_truncation, reason = "sampling settings in f32")]
                number
                    .map(|x| x as f32)
                    .ok_or_else(|| not(key, &format!("a number from {low} to {high}")))
            })
            .transpose()
    }
}

fn not(key: &str, what: &str) -> ApiError {
    ApiError::invalid(Some(key), format!("`{key}` must be {what}"))
}

/// Reads a Chat Completions request body for `config`'s model.
pub fn parse(body: &Value, config: &Config) -> Result<Parsed, ApiError> {
    let object = body
        .as_object()
        .ok_or_else(|| ApiError::invalid(None, "the body must be a JSON object"))?;
    if let Some(key) = NOT_NULL
        .iter()
        .find(|key| object.get(**key).is_some_and(Value::is_null))
    {
        return Err(not(key, "set, not null"));
    }
    let fields = Fields(object);
    let model = fields
        .str("model")?
        .ok_or_else(|| ApiError::invalid(Some("model"), "`model` is required"))?;
    if !config.serves(model) {
        return Err(ApiError::model_not_found(model));
    }
    refuse(&fields)?;
    let messages = fields
        .get("messages")
        .and_then(Value::as_array)
        .filter(|messages| !messages.is_empty())
        .ok_or_else(|| not("messages", "a non-empty list of messages"))?;
    for (i, message) in messages.iter().enumerate() {
        check_message(i, message)?;
    }
    let tools = match fields.get("tools") {
        Some(Value::Array(tools)) => tools.as_slice(),
        Some(_) => return Err(not("tools", "a list of tools")),
        None => &[],
    };
    for (i, tool) in tools.iter().enumerate() {
        check_tool(i, tool)?;
    }
    let conversation = Conversation::from_openai(messages, tools)
        .map_err(|error| ApiError::invalid(Some("messages"), error.to_string()))?;
    let tool_choice = tool_choice(fields.get("tool_choice"), &conversation.tools)?;
    let stream = fields.bool("stream")?.unwrap_or(false);
    let include_usage = stream_options(&fields, stream)?;
    let logprobs = fields.bool("logprobs")?.unwrap_or(false);
    let top_logprobs = match fields.uint("top_logprobs")? {
        Some(_) if !logprobs => {
            return Err(ApiError::invalid(
                Some("top_logprobs"),
                "`top_logprobs` is only allowed with `logprobs: true`",
            ));
        }
        Some(n) => u8::try_from(n)
            .ok()
            .filter(|&n| n <= MOST_TOP_LOGPROBS)
            .ok_or_else(|| not("top_logprobs", &format!("from 0 to {MOST_TOP_LOGPROBS}")))?,
        None => 0,
    };
    let n = fields.uint("n")?.unwrap_or(1);
    if !(1..=MOST_CHOICES).contains(&n) {
        return Err(not("n", &format!("from 1 to {MOST_CHOICES}")));
    }
    let request = Request {
        conversation,
        settings: settings(&fields)?,
        choosing: Choosing {
            logprobs: logprobs.then_some(top_logprobs),
            ..choosing(&fields)?
        },
        tool_choice,
        parallel_tool_calls: fields.bool("parallel_tool_calls")?.unwrap_or(true),
        stop: stop(fields.get("stop"))?,
        max_tokens: max_tokens(&fields)?,
        context: config.context,
        mark_prefix: config.mark_prefix,
    };
    Ok(Parsed {
        request,
        n: u32::try_from(n).unwrap_or(1),
        stream,
        include_usage,
    })
}

/// Whether a streamed reply ends with a usage chunk: `stream_options.include_usage`, only with `stream: true`.
/// `include_obfuscation` is accepted and changes nothing: nothing is padded.
fn stream_options(fields: &Fields<'_>, stream: bool) -> Result<bool, ApiError> {
    let Some(options) = fields.get("stream_options") else {
        return Ok(false);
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
    let flag = |key: &str| {
        options
            .get(key)
            .filter(|value| !value.is_null())
            .map(|value| {
                value
                    .as_bool()
                    .ok_or_else(|| not(&format!("stream_options.{key}"), "a boolean"))
            })
            .transpose()
    };
    flag("include_obfuscation")?;
    Ok(flag("include_usage")?.unwrap_or(false))
}

/// Refuses the published fields rheon doesn't support, by name.
fn refuse(fields: &Fields<'_>) -> Result<(), ApiError> {
    if let Some(&name) = REFUSED.iter().find(|name| fields.get(name).is_some()) {
        return Err(ApiError::unsupported(name));
    }
    if fields
        .get("logit_bias")
        .is_some_and(|bias| bias.as_object().is_none_or(|bias| !bias.is_empty()))
    {
        return Err(ApiError::unsupported("logit_bias"));
    }
    if fields
        .get("modalities")
        .is_some_and(|modalities| modalities != &json!(["text"]))
    {
        return Err(ApiError::unsupported_value(
            "modalities",
            "only text is served",
        ));
    }
    if fields.bool("store")? == Some(true) {
        return Err(ApiError::unsupported_value(
            "store",
            "stored completions aren't served",
        ));
    }
    match fields.get("response_format") {
        None => Ok(()),
        Some(format) if format.get("type").and_then(Value::as_str) == Some("text") => Ok(()),
        Some(_) => Err(ApiError::unsupported_value(
            "response_format",
            "only `{\"type\": \"text\"}`: the JSON modes need constrained decoding",
        )),
    }
}

/// Checks message `i`: its role, its content, an assistant's calls, and no field that would change the prompt unseen.
fn check_message(i: usize, message: &Value) -> Result<(), ApiError> {
    let at = format!("messages[{i}]");
    let message = message.as_object().ok_or_else(|| not(&at, "an object"))?;
    let role = message
        .get("role")
        .and_then(Value::as_str)
        .ok_or_else(|| not(&format!("{at}.role"), "a string"))?;
    if !["system", "developer", "user", "assistant", "tool"].contains(&role) {
        return Err(ApiError::unsupported_value(
            &format!("{at}.role"),
            format!("a role rheon doesn't take: `{role}`"),
        ));
    }
    let set = |field: &str| message.get(field).is_some_and(|value| !value.is_null());
    // A participant's name and an assistant's refusal reach no encoding.
    for field in ["name", "audio", "function_call", "refusal"] {
        if set(field) {
            return Err(ApiError::unsupported(&format!("{at}.{field}")));
        }
    }
    if role == "tool" && !message.get("tool_call_id").is_some_and(Value::is_string) {
        return Err(not(&format!("{at}.tool_call_id"), "a string"));
    }
    for field in ["reasoning_content", "reasoning"] {
        if set(field) && !message.get(field).is_some_and(Value::is_string) {
            return Err(not(&format!("{at}.{field}"), "a string"));
        }
    }
    let calls = if role == "assistant" {
        check_calls(&at, message.get("tool_calls"))?
    } else {
        0
    };
    let content = message.get("content").filter(|content| !content.is_null());
    match content {
        Some(content) => check_content(&format!("{at}.content"), content),
        // An assistant's turn may be calls alone, or reasoning alone (rheon's), but not nothing.
        None if role == "assistant"
            && (calls > 0 || set("reasoning_content") || set("reasoning")) =>
        {
            Ok(())
        }
        None => Err(not(&format!("{at}.content"), "text or text parts")),
    }
}

/// Checks content at `at`: text, or text parts.
fn check_content(at: &str, content: &Value) -> Result<(), ApiError> {
    match content {
        Value::String(_) => Ok(()),
        Value::Array(parts) if parts.is_empty() => Err(not(at, "text or at least one text part")),
        Value::Array(parts) => {
            for (j, part) in parts.iter().enumerate() {
                let at = format!("{at}[{j}]");
                match part.get("type").and_then(Value::as_str) {
                    Some("text") if part.get("text").is_some_and(Value::is_string) => {}
                    Some("text") => return Err(not(&format!("{at}.text"), "a string")),
                    Some(other) => {
                        return Err(ApiError::unsupported_value(
                            &format!("{at}.type"),
                            format!("content parts of type `{other}` aren't served: only text"),
                        ));
                    }
                    None => return Err(not(&format!("{at}.type"), "a string")),
                }
            }
            Ok(())
        }
        _ => Err(not(at, "text or text parts")),
    }
}

/// Checks an assistant's `tool_calls` under message `at`: each a function call with an id, a name and arguments as a string. Returns
/// how many there are.
fn check_calls(at: &str, calls: Option<&Value>) -> Result<usize, ApiError> {
    let calls = match calls {
        None | Some(Value::Null) => return Ok(0),
        Some(Value::Array(calls)) => calls,
        Some(_) => return Err(not(&format!("{at}.tool_calls"), "a list of calls")),
    };
    for (j, call) in calls.iter().enumerate() {
        let at = format!("{at}.tool_calls[{j}]");
        let string = |path: &[&str]| {
            path.iter()
                .try_fold(call, |value, key| value.get(key))
                .is_some_and(Value::is_string)
        };
        if !string(&["id"]) {
            return Err(not(&format!("{at}.id"), "a string"));
        }
        match call.get("type").and_then(Value::as_str) {
            Some("function") => {}
            Some(other) => {
                return Err(ApiError::unsupported_value(
                    &format!("{at}.type"),
                    format!("calls of type `{other}` aren't served: only functions"),
                ));
            }
            None => return Err(not(&format!("{at}.type"), "a string")),
        }
        for field in ["name", "arguments"] {
            if !string(&["function", field]) {
                return Err(not(&format!("{at}.function.{field}"), "a string"));
            }
        }
    }
    Ok(calls.len())
}

/// Checks tool `i`: a function with a name, not strict.
fn check_tool(i: usize, tool: &Value) -> Result<(), ApiError> {
    let at = format!("tools[{i}]");
    match tool.get("type").and_then(Value::as_str) {
        Some("function") => {}
        Some(other) => {
            return Err(ApiError::unsupported_value(
                &format!("{at}.type"),
                format!("tools of type `{other}` aren't served: only functions"),
            ));
        }
        None => return Err(not(&format!("{at}.type"), "a string")),
    }
    let function = tool
        .get("function")
        .and_then(Value::as_object)
        .ok_or_else(|| not(&format!("{at}.function"), "an object"))?;
    if !function.get("name").is_some_and(Value::is_string) {
        return Err(not(&format!("{at}.function.name"), "a string"));
    }
    let strict = format!("{at}.function.strict");
    match function.get("strict") {
        None | Some(Value::Null | Value::Bool(false)) => {}
        Some(Value::Bool(true)) => {
            return Err(ApiError::unsupported_value(
                &strict,
                "`strict: true` needs constrained decoding, which rheon doesn't have",
            ));
        }
        Some(_) => return Err(not(&strict, "a boolean")),
    }
    Ok(())
}

/// The tool choice, checked against the offered `tools`: absent is `auto` with tools and `none` without.
fn tool_choice(given: Option<&Value>, tools: &[Tool]) -> Result<ToolChoice, ApiError> {
    let param = "tool_choice";
    let function_name = |choice: &Value, at: &str| {
        choice
            .get("function")
            .and_then(|function| function.get("name"))
            .and_then(Value::as_str)
            .map(str::to_owned)
            .ok_or_else(|| not(at, "a function with a name"))
    };
    let choice = match given {
        None if tools.is_empty() => return Ok(ToolChoice::None),
        None => return Ok(ToolChoice::Auto),
        Some(Value::String(mode)) => match mode.as_str() {
            "none" => ToolChoice::None,
            "auto" => ToolChoice::Auto,
            "required" => ToolChoice::Required,
            other => {
                return Err(ApiError::unsupported_value(
                    param,
                    format!("a tool choice `{other}`"),
                ));
            }
        },
        Some(choice) => match choice.get("type").and_then(Value::as_str) {
            Some("function") => ToolChoice::Named(function_name(choice, param)?),
            Some("allowed_tools") => {
                let at = "tool_choice.allowed_tools";
                let allowed = choice
                    .get("allowed_tools")
                    .ok_or_else(|| not(at, "an object"))?;
                let required = match allowed.get("mode").and_then(Value::as_str) {
                    Some("auto") => false,
                    Some("required") => true,
                    _ => return Err(not(&format!("{at}.mode"), "`auto` or `required`")),
                };
                let at = "tool_choice.allowed_tools.tools";
                let names = allowed
                    .get("tools")
                    .and_then(Value::as_array)
                    .ok_or_else(|| not(at, "a list of tools"))?
                    .iter()
                    .map(|tool| match tool.get("type").and_then(Value::as_str) {
                        Some("function") => function_name(tool, at),
                        _ => Err(ApiError::unsupported_value(
                            at,
                            "only function tools are served",
                        )),
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                if required && names.is_empty() {
                    return Err(not(at, "at least one tool when a call is required"));
                }
                ToolChoice::Allowed { names, required }
            }
            _ => {
                return Err(ApiError::unsupported_value(
                    param,
                    "only `none`, `auto`, `required`, a named function and allowed tools",
                ));
            }
        },
    };
    if tools.is_empty() && choice != ToolChoice::None {
        return Err(ApiError::invalid(
            Some(param),
            "a tool choice other than `none` needs tools",
        ));
    }
    permitted(&choice, tools).map_err(|error| ApiError::invalid(Some(param), error.to_string()))?;
    Ok(choice)
}

/// How to encode.
fn settings(fields: &Fields<'_>) -> Result<Settings, ApiError> {
    let template_args = match fields.get("chat_template_kwargs") {
        Some(Value::Object(args)) => args.clone(),
        Some(_) => return Err(not("chat_template_kwargs", "an object")),
        None => Map::new(),
    };
    Ok(Settings {
        reasoning_effort: fields.str("reasoning_effort")?.map(str::to_owned),
        template_args,
        ..Settings::default()
    })
}

/// How to choose.
fn choosing(fields: &Fields<'_>) -> Result<Choosing, ApiError> {
    let seed = fields
        .get("seed")
        .map(|seed| {
            seed.as_i64()
                .map(i64::cast_unsigned)
                .ok_or_else(|| not("seed", "a 64-bit signed integer"))
        })
        .transpose()?;
    Ok(Choosing {
        temperature: fields.number("temperature", 0.0, 2.0)?,
        top_p: fields.number("top_p", 0.0, 1.0)?,
        top_k: fields
            .uint("top_k")?
            .map(|k| u32::try_from(k).map_err(|_| not("top_k", "a 32-bit integer")))
            .transpose()?,
        min_p: fields.number("min_p", 0.0, 1.0)?,
        seed,
        choice: 0,
        penalties: Penalties {
            presence: fields.number("presence_penalty", -2.0, 2.0)?.unwrap_or(0.0),
            frequency: fields
                .number("frequency_penalty", -2.0, 2.0)?
                .unwrap_or(0.0),
        },
        logprobs: None,
    })
}

/// Up to four stop strings.
fn stop(given: Option<&Value>) -> Result<Vec<String>, ApiError> {
    let stops = match given {
        None => Vec::new(),
        Some(Value::String(stop)) => vec![stop.clone()],
        Some(Value::Array(stops)) => stops
            .iter()
            .map(|stop| stop.as_str().map(str::to_owned))
            .collect::<Option<_>>()
            .ok_or_else(|| not("stop", "a string or a list of strings"))?,
        Some(_) => return Err(not("stop", "a string or a list of strings")),
    };
    if stops.is_empty() && given.is_some() || stops.len() > 4 {
        return Err(not("stop", "one to four strings"));
    }
    Ok(stops)
}

/// The reply's limit: `max_completion_tokens`, or the deprecated `max_tokens`; both, only if equal.
fn max_tokens(fields: &Fields<'_>) -> Result<Option<usize>, ApiError> {
    let limit = match (
        fields.uint("max_completion_tokens")?,
        fields.uint("max_tokens")?,
    ) {
        (Some(a), Some(b)) if a != b => {
            return Err(ApiError::invalid(
                Some("max_tokens"),
                "`max_tokens` and `max_completion_tokens` differ",
            ));
        }
        (a, b) => a.or(b),
    };
    limit
        .map(|limit| usize::try_from(limit).map_err(|_| not("max_completion_tokens", "smaller")))
        .transpose()
}

/// One delta of a choice, with the log probabilities that go with it, and, last, its finish reason.
pub struct Delta {
    /// The delta object.
    pub object: Value,
    /// Log probability entries.
    pub entries: Vec<Value>,
    /// The finish reason, on the choice's last delta.
    pub finish: Option<&'static str>,
}

/// A choice as it is made: its events and picks of visible text become deltas, so what a stream sends and what the whole reply
/// holds are the same deltas. Text goes in place, an unreadable call's raw text as content, a closed call as one entry with its
/// index; an unfinished call's text is held and sent last, as content; a choice that showed nothing sends empty content.
#[derive(Default)]
pub struct Shaping {
    calls: usize,
    unfinished: String,
    shown: bool,
    entries: Vec<Value>,
}

impl Shaping {
    /// A pick of visible text, its ids spelled by `format`: its entry waits for the next content.
    pub fn text<F: Format>(&mut self, format: &F, pick: &Pick) {
        self.entries.push(entry(format, pick));
    }

    /// The delta of `event`, if it has one; a call without an id of its own gets one from `stamps`.
    pub fn event(&mut self, stamps: &Stamps, event: Event) -> Option<Delta> {
        let delta = match event {
            Event::Content(text) | Event::Malformed { raw: text, .. } if !text.is_empty() => {
                return Some(self.content(&text));
            }
            Event::Reasoning(text) if !text.is_empty() => json!({"reasoning_content": text}),
            Event::Call(call) => {
                let index = self.calls;
                self.calls += 1;
                json!({"tool_calls": [{
                    "index": index,
                    "id": call.id.clone().unwrap_or_else(|| stamps.id("call_")),
                    "type": "function",
                    "function": {"name": call.name, "arguments": call.arguments_json()},
                }]})
            }
            Event::Unfinished(raw) => {
                self.unfinished.push_str(&raw);
                return None;
            }
            _ => return None,
        };
        self.shown = true;
        Some(Delta {
            object: delta,
            entries: Vec::new(),
            finish: None,
        })
    }

    /// Content, with the entries waiting.
    fn content(&mut self, text: &str) -> Delta {
        self.shown = true;
        Delta {
            object: json!({"content": text}),
            entries: mem::take(&mut self.entries),
            finish: None,
        }
    }

    /// The choice's last deltas, once it ended as `finish`: held text, and the finish reason with the entries left. A cancelled
    /// choice isn't ended.
    pub fn end(&mut self, finish: Finish) -> Vec<Delta> {
        let mut out = Vec::new();
        let unfinished = !self.unfinished.is_empty();
        if unfinished || !self.shown {
            let text = mem::take(&mut self.unfinished);
            out.push(self.content(&text));
        }
        let reason = match finish {
            Finish::Limit | Finish::Cancelled => "length",
            Finish::FirstCall => "tool_calls",
            Finish::End(_) if !unfinished && self.calls > 0 => "tool_calls",
            Finish::Stop | Finish::End(_) => "stop",
        };
        out.push(Delta {
            object: json!({}),
            entries: mem::take(&mut self.entries),
            finish: Some(reason),
        });
        out
    }
}

/// A pick's log probability entry: its bytes, as text too, its log probability and its alternatives'.
fn entry<F: Format>(format: &F, pick: &Pick) -> Value {
    let likely = |token: u32, logprob: f32| {
        let bytes = format.bytes(token);
        json!({"token": String::from_utf8_lossy(bytes), "bytes": bytes, "logprob": finite(logprob)})
    };
    let (chosen, top) = pick
        .logprobs
        .as_ref()
        .map_or((f32::NEG_INFINITY, &[][..]), |logprobs| {
            (logprobs.chosen, logprobs.top.as_slice())
        });
    let mut entry = likely(pick.token, chosen);
    entry["top_logprobs"] = top
        .iter()
        .map(|likely_| likely(likely_.token, likely_.logprob))
        .collect();
    entry
}

/// A log probability as finite JSON: negative infinity as `-9999.0`.
fn finite(logprob: f32) -> f64 {
    if logprob.is_finite() {
        f64::from(logprob)
    } else {
        -9999.0
    }
}

/// A choice's whole message, the sum of its deltas.
#[derive(Default)]
pub struct Whole {
    content: Option<String>,
    reasoning: Option<String>,
    calls: Vec<Value>,
    entries: Vec<Value>,
    finish: Option<&'static str>,
}

impl Whole {
    /// Adds `delta`.
    pub fn add(&mut self, delta: Delta) {
        let text = |key: &str, into: &mut Option<String>| {
            if let Some(more) = delta.object.get(key).and_then(Value::as_str) {
                into.get_or_insert_with(String::new).push_str(more);
            }
        };
        text("content", &mut self.content);
        text("reasoning_content", &mut self.reasoning);
        if let Some(Value::Array(calls)) = delta.object.get("tool_calls") {
            self.calls.extend(calls.iter().map(|call| {
                let mut call = call.clone();
                call.as_object_mut().map(|call| call.remove("index"));
                call
            }));
        }
        self.entries.extend(delta.entries);
        self.finish = delta.finish.or(self.finish);
    }

    /// The choice at `index`, with its log probabilities if they were asked for.
    fn choice(self, index: usize, logprobs: bool) -> Value {
        let mut message = json!({
            "role": "assistant",
            "content": self.content,
            "refusal": null,
            "reasoning_content": self.reasoning,
        });
        if !self.calls.is_empty() {
            message["tool_calls"] = Value::Array(self.calls);
        }
        json!({
            "index": index,
            "message": message,
            "logprobs": logprobs_of(logprobs, &self.entries),
            "finish_reason": self.finish,
        })
    }
}

/// A choice's `logprobs`: its entries if they were asked for, else null.
fn logprobs_of(asked: bool, entries: &[Value]) -> Value {
    if asked {
        json!({"content": entries, "refusal": null})
    } else {
        Value::Null
    }
}

/// What every reply and chunk of a request says of it.
pub struct Head<'a> {
    /// The completion's id.
    pub id: &'a str,
    /// When it was made, in Unix seconds.
    pub created: u64,
    /// The model's id.
    pub model: &'a str,
    /// Whether log probabilities were asked for.
    pub logprobs: bool,
}

/// What usage and telemetry keep of a choice once it ended.
pub struct Counts {
    /// The prompt's ids.
    pub prompt: usize,
    /// Of those, the ones taken from a saved point.
    pub reused: usize,
    /// The reply's ids.
    pub reply: usize,
    /// Of those, the ones read as reasoning.
    pub reasoning: usize,
    /// Why it ended.
    pub finish: Finish,
}

impl Counts {
    /// What `report` counts.
    pub const fn of(report: &Report) -> Self {
        Self {
            prompt: report.prompt.len(),
            reused: report.reused,
            reply: report.reply.len(),
            reasoning: report.reasoning,
            finish: report.finish,
        }
    }
}

/// The whole reply: each choice's message and the request's usage.
pub fn whole(head: &Head<'_>, choices: Vec<Whole>, counts: &[Counts]) -> Value {
    let choices: Vec<Value> = choices
        .into_iter()
        .enumerate()
        .map(|(index, whole)| whole.choice(index, head.logprobs))
        .collect();
    json!({
        "id": head.id,
        "object": "chat.completion",
        "created": head.created,
        "model": head.model,
        "choices": choices,
        "usage": usage(counts),
    })
}

/// A chunk of a streamed reply: choice `index`'s `delta`; with `usage: null` if the stream ends with usage.
pub fn chunk(head: &Head<'_>, index: u32, delta: &Delta, include_usage: bool) -> Value {
    let mut chunk = json!({
        "id": head.id,
        "object": "chat.completion.chunk",
        "created": head.created,
        "model": head.model,
        "choices": [{
            "index": index,
            "delta": delta.object,
            "logprobs": logprobs_of(head.logprobs, &delta.entries),
            "finish_reason": delta.finish,
        }],
    });
    if include_usage {
        chunk["usage"] = Value::Null;
    }
    chunk
}

/// A choice's first chunk: its role.
pub fn role() -> Delta {
    Delta {
        object: json!({"role": "assistant"}),
        entries: Vec::new(),
        finish: None,
    }
}

/// The last chunk of a stream that ends with usage.
pub fn usage_chunk(head: &Head<'_>, counts: &[Counts]) -> Value {
    json!({
        "id": head.id,
        "object": "chat.completion.chunk",
        "created": head.created,
        "model": head.model,
        "choices": [],
        "usage": usage(counts),
    })
}

/// The request's usage: the prompt once, every generated id of every choice, what the first choice's read reused, and the ids
/// read as reasoning.
fn usage(counts: &[Counts]) -> Value {
    let prompt = counts.first().map_or(0, |counts| counts.prompt);
    let cached = counts.first().map_or(0, |counts| counts.reused);
    let completion: usize = counts.iter().map(|counts| counts.reply).sum();
    let reasoning: usize = counts.iter().map(|counts| counts.reasoning).sum();
    json!({
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
        "prompt_tokens_details": {"cached_tokens": cached},
        "completion_tokens_details": {"reasoning_tokens": reasoning},
    })
}
