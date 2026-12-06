//! Reading a reply as it comes: structure by the family's reader, arguments raw first, then validation (plan 29).
//!
//! [`Tagged`] reads families whose parts are bounded by tokens of their own (`<think>`, `</think>`, `<tool_call>`, `</tool_call>`),
//! recognised by id, never by spelling: text the model spells in ordinary tokens is content. A family gives it the grammar inside a
//! call ([`Grammar`]) and its whitespace rule ([`Trim`]).

use rheon_tokens::{Decoder, Tokens};
use serde_json::{Map, Value};

use crate::{Tool, json::dumps};

/// Something a reader releases.
#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    /// Reasoning text.
    Reasoning(String),
    /// Visible text.
    Content(String),
    /// A closed, well-formed call.
    Call(Call),
    /// A closed call whose markup the grammar couldn't read: its raw text, and why.
    Malformed {
        /// The call's text, as the model wrote it.
        raw: String,
        /// What was wrong.
        reason: String,
    },
    /// A call the reply ended inside: its raw text, given once.
    Unfinished(String),
    /// The reply ended inside its reasoning.
    ReasoningCut,
}

/// A read call.
#[derive(Clone, Debug, PartialEq)]
pub struct Call {
    /// The function's name.
    pub name: String,
    /// Its arguments, converted by the family's rule, keys in the model's order.
    pub arguments: Map<String, Value>,
    /// Each argument's raw text.
    pub raw: Vec<(String, String)>,
    /// What validation found, against the offered tools: an unknown name, a missing argument, a value against its schema, a value
    /// that didn't convert. The call is kept as read.
    pub problems: Vec<String>,
}

impl Call {
    /// The arguments as a JSON string.
    pub fn arguments_json(&self) -> String {
        dumps(&Value::Object(self.arguments.clone()), false, None)
    }
}

/// Why a reply ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cause {
    /// An end token, given to the reader, which decides what it closes.
    End(u32),
    /// A stop string.
    Stop,
    /// The reply's limit, or the context's end.
    Limit,
}

/// A reader of one reply, fed ids as they come.
pub trait Reader {
    /// Takes a generated id that isn't the reply's end, and returns what it releases.
    fn push(&mut self, id: u32) -> Vec<Event>;

    /// Ends the reply, and returns what was held.
    fn end(&mut self, cause: Cause) -> Vec<Event>;

    /// Whether the last id pushed was reasoning's, its closing token included: what usage counts as reasoning tokens.
    fn reasoning(&self) -> bool;
}

/// A reply read whole: its parts in order.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Reply {
    /// The parts.
    pub parts: Vec<Event>,
}

impl Reply {
    /// The events, with adjacent text of one kind joined.
    pub fn from_events(events: impl IntoIterator<Item = Event>) -> Self {
        let mut parts: Vec<Event> = Vec::new();
        for event in events {
            match (parts.last_mut(), event) {
                (Some(Event::Reasoning(text)), Event::Reasoning(more))
                | (Some(Event::Content(text)), Event::Content(more)) => {
                    text.push_str(&more);
                }
                (_, Event::Reasoning(text) | Event::Content(text)) if text.is_empty() => {}
                (_, event) => parts.push(event),
            }
        }
        Self { parts }
    }

    /// All reasoning, joined; `None` if there was none.
    pub fn reasoning(&self) -> Option<String> {
        self.joined(|event| match event {
            Event::Reasoning(text) => Some(text),
            _ => None,
        })
    }

    /// All visible text, joined: content in several regions (before and after a call) is their concatenation.
    pub fn content(&self) -> Option<String> {
        self.joined(|event| match event {
            Event::Content(text) => Some(text),
            _ => None,
        })
    }

    /// The closed, well-formed calls.
    pub fn calls(&self) -> impl Iterator<Item = &Call> {
        self.parts.iter().filter_map(|event| match event {
            Event::Call(call) => Some(call),
            _ => None,
        })
    }

    fn joined<'a>(&'a self, pick: impl Fn(&'a Event) -> Option<&'a String>) -> Option<String> {
        let mut texts = self.parts.iter().filter_map(pick).peekable();
        texts.peek()?;
        Some(texts.map(String::as_str).collect())
    }
}

/// The ids that bound a tagged family's reply.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tags {
    /// Reasoning's opening and closing tokens, if the family has them.
    pub think: Option<(u32, u32)>,
    /// A call's opening and closing tokens.
    pub call: (u32, u32),
}

/// A family's grammar inside a call, and its rule for the types of arguments.
pub trait Grammar {
    /// The call's name and its arguments' raw text, from the ids between the call's opening and closing tokens.
    fn parse(
        &self,
        tokens: &Tokens,
        ids: &[u32],
    ) -> Result<(String, Vec<(String, String)>), String>;

    /// An argument's value from its raw text, by the family's rule, given its schema if the tool offers one; `Err` keeps the raw
    /// text, saying why.
    fn convert(&self, raw: &str, schema: Option<&Value>) -> Result<Value, String>;
}

/// How a family treats whitespace at the edges of a part when reading it back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Trim {
    /// Reasoning's edges are stripped.
    pub reasoning: bool,
    /// Each region of visible text has its edges stripped.
    pub content: bool,
}

/// A reader for a tagged family.
pub struct Tagged<'t, G> {
    tokens: &'t Tokens,
    tags: Tags,
    grammar: G,
    trim: Trim,
    tools: &'t [Tool],
    state: State,
    decoder: Decoder<'t>,
    /// Whitespace held at a trimmed part's edge: released if more text follows in the part, dropped at its end.
    held: String,
    /// Whether the current trimmed part has released text yet (its leading whitespace is dropped until then).
    started: bool,
    /// Whether the last id pushed was reasoning's.
    last_reasoning: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum State {
    Reasoning,
    Content,
    Call(Vec<u32>),
    Done,
}

impl<'t, G: Grammar> Tagged<'t, G> {
    /// A reader for a reply after `prompt`, whose last reasoning tag decides where the reply starts: inside reasoning if it opened
    /// it, else in content.
    pub fn new(
        tokens: &'t Tokens,
        tags: Tags,
        grammar: G,
        trim: Trim,
        tools: &'t [Tool],
        prompt: &[u32],
    ) -> Self {
        let inside = crate::tool::opens_reasoning(tags.think, prompt);
        Self {
            tokens,
            tags,
            grammar,
            trim,
            tools,
            state: if inside {
                State::Reasoning
            } else {
                State::Content
            },
            decoder: tokens.decoder(),
            held: String::new(),
            started: false,
            last_reasoning: false,
        }
    }

    fn trims(&self) -> bool {
        match self.state {
            State::Reasoning => self.trim.reasoning,
            State::Content => self.trim.content,
            _ => false,
        }
    }

    /// Text of the current part, released through its whitespace rule.
    fn text(&mut self, text: String, out: &mut Vec<Event>) {
        if text.is_empty() {
            return;
        }
        let text = if self.trims() {
            let mut text = std::mem::take(&mut self.held) + &text;
            if !self.started {
                text = text.trim_start().to_owned();
            }
            let kept = text.trim_end().len();
            self.held = text.split_off(kept);
            if !text.is_empty() {
                self.started = true;
            }
            text
        } else {
            text
        };
        if text.is_empty() {
            return;
        }
        out.push(match self.state {
            State::Reasoning => Event::Reasoning(text),
            _ => Event::Content(text),
        });
    }

    /// Ends the current text part: what the decoder holds is released, trailing whitespace of a trimmed part dropped.
    fn close_part(&mut self, out: &mut Vec<Event>) {
        let rest = self.decoder.finish();
        self.text(rest, out);
        self.held.clear();
        self.started = false;
    }

    fn call(&self, ids: &[u32]) -> Event {
        let raw_text = || {
            let (open, close) = self.tags.call;
            let mut all = vec![open];
            all.extend_from_slice(ids);
            all.push(close);
            self.tokens.decode(&all)
        };
        match self.grammar.parse(self.tokens, ids) {
            Err(reason) => Event::Malformed {
                raw: raw_text(),
                reason,
            },
            Ok((name, raw)) => {
                let tool = self.tools.iter().find(|tool| tool.name == name);
                let mut problems = Vec::new();
                if tool.is_none() {
                    problems.push(format!("no tool named {name:?} was offered"));
                }
                let properties = tool
                    .and_then(|tool| tool.function.get("parameters"))
                    .and_then(|p| p.get("properties"));
                let mut arguments = Map::new();
                for (key, text) in &raw {
                    let schema = properties.and_then(|p| p.get(key));
                    let value = self.grammar.convert(text, schema).unwrap_or_else(|reason| {
                        problems.push(format!("argument {key:?}: {reason}"));
                        Value::String(text.clone())
                    });
                    if let Some(problem) = schema.and_then(|schema| against(schema, &value)) {
                        problems.push(format!("argument {key:?}: {problem}"));
                    }
                    arguments.insert(key.clone(), value);
                }
                let required = tool
                    .and_then(|tool| tool.function.get("parameters"))
                    .and_then(|p| p.get("required"));
                for key in required
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                    .filter_map(Value::as_str)
                {
                    if !arguments.contains_key(key) {
                        problems.push(format!("missing required argument {key:?}"));
                    }
                }
                Event::Call(Call {
                    name,
                    arguments,
                    raw,
                    problems,
                })
            }
        }
    }
}

/// Whether `value` fits its schema's declared type; a problem if it doesn't.
fn against(schema: &Value, value: &Value) -> Option<String> {
    let types: Vec<&str> = match schema.get("type") {
        Some(Value::String(name)) => vec![name.as_str()],
        Some(Value::Array(names)) => names.iter().filter_map(Value::as_str).collect(),
        _ => return None,
    };
    let fits = |name: &str| match name {
        "string" => value.is_string(),
        "integer" => value.is_i64() || value.is_u64(),
        "number" => value.is_number(),
        "boolean" => value.is_boolean(),
        "object" => value.is_object(),
        "array" => value.is_array(),
        "null" => value.is_null(),
        _ => true,
    };
    (!types.iter().any(|name| fits(name)))
        .then(|| format!("{value} isn't of type {}", types.join(" or ")))
}

impl<G: Grammar> Reader for Tagged<'_, G> {
    fn push(&mut self, id: u32) -> Vec<Event> {
        self.last_reasoning = self.state == State::Reasoning;
        let mut out = Vec::new();
        let (call_open, call_close) = self.tags.call;
        match &mut self.state {
            State::Done => {}
            State::Call(ids) if id == call_close => {
                let ids = std::mem::take(ids);
                out.push(self.call(&ids));
                self.state = State::Content;
            }
            State::Call(ids) => ids.push(id),
            _ if id == call_open => {
                self.close_part(&mut out);
                self.state = State::Call(Vec::new());
            }
            State::Reasoning if self.tags.think.is_some_and(|(_, close)| id == close) => {
                self.close_part(&mut out);
                self.state = State::Content;
            }
            State::Content if self.tags.think.is_some_and(|(open, _)| id == open) => {
                self.close_part(&mut out);
                self.state = State::Reasoning;
            }
            State::Reasoning | State::Content => {
                let text = self.decoder.push(id);
                self.text(text, &mut out);
            }
        }
        out
    }

    fn reasoning(&self) -> bool {
        self.last_reasoning
    }

    fn end(&mut self, _cause: Cause) -> Vec<Event> {
        let mut out = Vec::new();
        match std::mem::replace(&mut self.state, State::Done) {
            State::Call(ids) => {
                let mut all = vec![self.tags.call.0];
                all.extend(ids);
                out.push(Event::Unfinished(self.tokens.decode(&all)));
            }
            State::Reasoning => {
                self.state = State::Reasoning;
                self.close_part(&mut out);
                self.state = State::Done;
                out.push(Event::ReasoningCut);
            }
            State::Content => {
                self.state = State::Content;
                self.close_part(&mut out);
                self.state = State::Done;
            }
            State::Done => {}
        }
        out
    }
}
