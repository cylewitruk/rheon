//! Text completions: a raw prompt to the runner's request, and its choices to the legacy reply.

use std::fmt::Write as _;

use rheon_chat::{Choosing, Raw, Request};
use rheon_tokens::Utf8;
use serde_json::{Map, Value, json};

use crate::{
    ApiError, Config,
    chat::{self, Counts, Delta, Head},
    fields::{self, Fields, not},
};

/// Published fields that don't change the reply: accepted and ignored.
const IGNORED: &[&str] = &["user"];

/// Fields this module reads.
const READ: &[&str] = &[
    "model",
    "prompt",
    "max_tokens",
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "seed",
    "presence_penalty",
    "frequency_penalty",
    "stop",
    "n",
    "stream",
    "stream_options",
    "logprobs",
    "echo",
    "best_of",
    "suffix",
    "logit_bias",
];

/// A reply's limit when the request gives none, as the reference says.
const DEFAULT_MAX_TOKENS: usize = 16;

/// The most candidates a request may ask for, as the reference says.
const MOST_BEST_OF: u64 = 20;

/// The most alternatives a log probability may list, as the reference says.
const MOST_LOGPROBS: u8 = 5;

/// A request read: the prompt, the runner's request, the number of choices and how the reply is sent.
#[derive(Debug)]
pub struct Parsed {
    /// The prompt, read as it is.
    pub prompt: Raw,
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
    fields::unknown(body, &[READ, IGNORED])
}

/// Reads a completions request body for `config`'s model.
pub fn parse(body: &Value, config: &Config) -> Result<Parsed, ApiError> {
    let object = body
        .as_object()
        .ok_or_else(|| ApiError::invalid(None, "the body must be a JSON object"))?;
    let fields = Fields(object);
    let model = fields
        .str("model")?
        .ok_or_else(|| ApiError::invalid(Some("model"), "`model` is required"))?;
    if !config.serves(model) {
        return Err(ApiError::model_not_found(model));
    }
    let n = chat::choices(&fields)?;
    refuse(&fields, n)?;
    let prompt = prompt(fields.get("prompt"))?;
    let stream = fields.bool("stream")?.unwrap_or(false);
    let include_usage = chat::stream_options(&fields, stream)?;
    let logprobs = fields
        .uint("logprobs")?
        .map(|n| {
            u8::try_from(n)
                .ok()
                .filter(|&n| n <= MOST_LOGPROBS)
                .ok_or_else(|| not("logprobs", &format!("from 0 to {MOST_LOGPROBS}")))
        })
        .transpose()?;
    let max_tokens = fields
        .uint("max_tokens")?
        .map(|limit| usize::try_from(limit).map_err(|_| not("max_tokens", "smaller")))
        .transpose()?
        .unwrap_or(DEFAULT_MAX_TOKENS);
    let request = Request {
        choosing: Choosing {
            logprobs,
            ..chat::choosing(&fields)?
        },
        stop: chat::stop(fields.get("stop"))?,
        max_tokens: Some(max_tokens),
        context: config.context,
        ..Request::default()
    };
    Ok(Parsed {
        prompt,
        request,
        n,
        stream,
        include_usage,
    })
}

/// Refuses the published fields rheon doesn't support, by name: an echoed prompt, a suffix, more candidates than choices and a
/// logit bias.
fn refuse(fields: &Fields<'_>, n: u32) -> Result<(), ApiError> {
    if fields.bool("echo")? == Some(true) {
        return Err(ApiError::unsupported_value(
            "echo",
            "the prompt isn't echoed",
        ));
    }
    if fields.get("suffix").is_some() {
        return Err(ApiError::unsupported("suffix"));
    }
    match fields.uint("best_of")? {
        Some(best_of) if best_of > MOST_BEST_OF => {
            Err(not("best_of", &format!("at most {MOST_BEST_OF}")))
        }
        Some(best_of) if best_of < u64::from(n) => Err(not("best_of", "at least `n`")),
        Some(best_of) if best_of > u64::from(n) => Err(ApiError::unsupported_value(
            "best_of",
            "only as many candidates as choices",
        )),
        _ => chat::logit_bias(fields),
    }
}

/// The prompt: a string, or a list of ids; a list of prompts is refused.
fn prompt(given: Option<&Value>) -> Result<Raw, ApiError> {
    let what = "a string or a list of ids";
    let id = |item: &Value| item.as_u64().and_then(|id| u32::try_from(id).ok());
    match given {
        None => Err(ApiError::invalid(Some("prompt"), "`prompt` is required")),
        Some(Value::String(text)) => Ok(Raw::Text(text.clone())),
        Some(Value::Array(items)) => {
            if let Some(ids) = items.iter().map(id).collect::<Option<_>>() {
                return Ok(Raw::Ids(ids));
            }
            let ids = |item: &Value| {
                item.as_array()
                    .is_some_and(|ids| ids.iter().all(|i| id(i).is_some()))
            };
            if items.iter().all(Value::is_string) || items.iter().all(ids) {
                return Err(ApiError::unsupported_value(
                    "prompt",
                    "one prompt per request: a string or a list of ids, not a list of prompts",
                ));
            }
            Err(not("prompt", what))
        }
        Some(_) => Err(not("prompt", what)),
    }
}

/// `error` with the field it names spelled as completions spell it: a refusal of the prompt names `prompt`.
pub fn respelled(mut error: ApiError) -> ApiError {
    if error.status.is_client_error() {
        error.param = Some("prompt".to_owned());
    }
    error
}

/// A choice's text and log probabilities as they are sent: each delta becomes a piece of the choice, and the whole choice is the
/// pieces joined.
#[derive(Default)]
pub struct Choice {
    /// The ids' text so far, as characters, and the bytes of one not yet whole.
    offsets: Offsets,
    /// The pieces joined, for a whole reply.
    joined: Joined,
}

/// Where each id's bytes start in the ids' text, in characters, decoded as a reader decodes them.
#[derive(Default)]
struct Offsets {
    utf8: Utf8,
    chars: usize,
}

impl Offsets {
    /// Where bytes `bytes` start, then taking them: inside a character, they start where it does; after a character they break
    /// off, after its replacement.
    fn take(&mut self, bytes: &[u8]) -> usize {
        let at = self.chars + usize::from(self.utf8.breaks(bytes));
        self.chars += self.utf8.push(bytes).chars().count();
        at
    }
}

/// What a choice's pieces add up to.
#[derive(Default)]
struct Joined {
    text: String,
    tokens: Vec<Value>,
    token_logprobs: Vec<Value>,
    top_logprobs: Vec<Value>,
    text_offset: Vec<Value>,
    finish: Option<&'static str>,
}

impl Choice {
    /// Choice `index`'s piece of `delta`, with its log probabilities if they were asked for.
    pub fn piece(&mut self, index: u32, delta: &Delta, logprobs: bool) -> Value {
        let logprobs = logprobs.then(|| self.legacy(&delta.entries));
        json!({"text": text(delta), "index": index, "logprobs": logprobs, "finish_reason": delta.finish})
    }

    /// Adds `delta`, as [`piece`](Self::piece) sends it.
    pub fn add(&mut self, delta: &Delta) {
        self.joined.text.push_str(text(delta));
        self.joined.finish = delta.finish.or(self.joined.finish);
        if delta.entries.is_empty() {
            return;
        }
        let legacy = self.legacy(&delta.entries);
        let joined = &mut self.joined;
        for (key, into) in [
            ("tokens", &mut joined.tokens),
            ("token_logprobs", &mut joined.token_logprobs),
            ("top_logprobs", &mut joined.top_logprobs),
            ("text_offset", &mut joined.text_offset),
        ] {
            if let Some(Value::Array(more)) = legacy.get(key) {
                into.extend(more.iter().cloned());
            }
        }
    }

    /// The whole choice at `index`.
    fn whole(self, index: usize, logprobs: bool) -> Value {
        let joined = self.joined;
        let logprobs = logprobs.then(|| {
            json!({"tokens": joined.tokens, "token_logprobs": joined.token_logprobs, "top_logprobs": joined.top_logprobs,
                "text_offset": joined.text_offset})
        });
        json!({"text": joined.text, "index": index, "logprobs": logprobs, "finish_reason": joined.finish})
    }

    /// The legacy log probabilities of Chat Completions' `entries`: each id's text, log probability, alternatives by text (the
    /// more likely kept where two spell the same), and where its bytes start in the ids' text, in characters.
    fn legacy(&mut self, entries: &[Value]) -> Value {
        let mut legacy =
            json!({"tokens": [], "token_logprobs": [], "top_logprobs": [], "text_offset": []});
        for entry in entries {
            let offset = self.offsets.take(&bytes(entry));
            let mut top = Map::new();
            for likely in entry["top_logprobs"].as_array().into_iter().flatten() {
                (top.entry(spelled(likely))).or_insert_with(|| likely["logprob"].clone());
            }
            for (key, value) in [
                ("tokens", json!(spelled(entry))),
                ("token_logprobs", entry["logprob"].clone()),
                ("top_logprobs", Value::Object(top)),
                ("text_offset", json!(offset)),
            ] {
                if let Some(list) = legacy[key].as_array_mut() {
                    list.push(value);
                }
            }
        }
        legacy
    }
}

/// A delta's text.
fn text(delta: &Delta) -> &str {
    (delta.object.get("content").and_then(Value::as_str)).unwrap_or_default()
}

/// A log probability entry's bytes.
fn bytes(entry: &Value) -> Vec<u8> {
    (entry["bytes"].as_array().into_iter().flatten())
        .filter_map(|byte| byte.as_u64().and_then(|byte| u8::try_from(byte).ok()))
        .collect()
}

/// A log probability entry's token as text: its bytes if they are UTF-8, else each byte escaped after `bytes:`.
fn spelled(entry: &Value) -> String {
    String::from_utf8(bytes(entry)).unwrap_or_else(|error| {
        let escaped = error
            .as_bytes()
            .iter()
            .fold(String::new(), |mut text, byte| {
                let _ = write!(text, "\\x{byte:02x}");
                text
            });
        format!("bytes:{escaped}")
    })
}

/// A piece of a streamed reply: one choice's `piece`; with `usage: null` if the stream ends with usage.
pub fn chunk(head: &Head<'_>, piece: Value, include_usage: bool) -> Value {
    let mut chunk = envelope(head, &[piece]);
    if include_usage {
        chunk["usage"] = Value::Null;
    }
    chunk
}

/// The whole reply: each choice and the request's usage.
pub fn whole(head: &Head<'_>, choices: Vec<Choice>, counts: &[Counts]) -> Value {
    let choices: Vec<Value> = (choices.into_iter().enumerate())
        .map(|(index, choice)| choice.whole(index, head.logprobs))
        .collect();
    let mut reply = envelope(head, &choices);
    reply["usage"] = chat::usage(counts);
    reply
}

/// The last chunk of a stream that ends with usage.
pub fn usage_chunk(head: &Head<'_>, counts: &[Counts]) -> Value {
    let mut chunk = envelope(head, &[]);
    chunk["usage"] = chat::usage(counts);
    chunk
}

fn envelope(head: &Head<'_>, choices: &[Value]) -> Value {
    json!({
        "id": head.id,
        "object": "text_completion",
        "created": head.created,
        "model": head.model,
        "choices": choices,
    })
}
