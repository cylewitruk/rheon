//! Reading a reply as it comes: structure by the family's reader, arguments raw first, then validation.
//!
//! [`Tagged`] reads families whose parts are bounded by tokens of their own (`<think>`, `</think>`, `<tool_call>`, `</tool_call>`),
//! recognised by id, never by spelling: text the model spells in ordinary tokens is content. A family gives it the grammar inside a
//! call ([`Grammar`]) and its whitespace rule ([`Trim`]).

use std::{cmp::Ordering, fmt};

use rheon_tokens::{Decoder, Tokens};
use serde_json::{Map, Value};

use crate::{
    Arguments, Assistant, Phase, Piece, Tool, ToolCall,
    json::{dumps, py_lstrip, py_rstrip},
};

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
    /// The visible text after it, until a call or the next of these, is this phase, where the family's reader tells.
    Phase(Phase),
}

/// A diagnostic on a completed tool call. The reader keeps the call and its raw arguments.
#[derive(Clone, Debug, PartialEq)]
pub enum Problem {
    /// The model named a tool that was not offered.
    UnknownTool(String),
    /// The grammar could not convert an argument, so its raw text was kept.
    Argument {
        /// Argument name.
        key: String,
        /// Diagnostic supplied by the family's converter.
        reason: String,
    },
    /// The arguments did not conform to the tool's schema.
    Schema {
        /// Property or array path, empty for the whole object.
        path: String,
        /// Failed constraint.
        violation: Violation,
    },
}

impl fmt::Display for Problem {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownTool(name) => write!(f, "no tool named {name:?} was offered"),
            Self::Argument { key, reason } => write!(f, "argument {key:?}: {reason}"),
            Self::Schema { path, violation } => {
                if !path.is_empty() {
                    write!(f, "{path}: ")?;
                }
                violation.fmt(f)
            }
        }
    }
}

/// A failed constraint in a tool parameter schema.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum Violation {
    /// None of the allowed types matched.
    #[error("{value} isn't of type {expected}")]
    Type {
        /// Supplied value.
        value: Value,
        /// Allowed type names.
        expected: String,
    },
    /// The value was not listed.
    #[error("{value} isn't one of {choices}")]
    Enum {
        /// Supplied value.
        value: Value,
        /// Allowed choices.
        choices: Value,
    },
    /// The constant differed.
    #[error("{value} isn't {expected}")]
    Constant {
        /// Supplied value.
        value: Value,
        /// Required constant.
        expected: Value,
    },
    /// No alternative matched.
    #[error("{0} fits none of its `anyOf`")]
    AnyOf(Value),
    /// The number of matching alternatives differed from one.
    #[error("{value} fits {count} of its `oneOf`, not exactly one")]
    OneOf {
        /// Supplied value.
        value: Value,
        /// Matching alternatives.
        count: usize,
    },
    /// The number or string violated a bound.
    #[error("{value} is outside its `{keyword}`")]
    Bound {
        /// Supplied value.
        value: Value,
        /// Schema keyword.
        keyword: &'static str,
    },
    /// A property was missing.
    #[error("missing required {0:?}")]
    Required(String),
    /// An undeclared property was supplied.
    #[error("not a declared property")]
    Extra,
}

/// A read call.
#[derive(Clone, Debug, PartialEq)]
pub struct Call {
    /// Its id, where the family's format writes one; else the caller gives one.
    pub id: Option<String>,
    /// The function's name.
    pub name: String,
    /// Its arguments, converted by the family's rule, keys in the model's order.
    pub arguments: Map<String, Value>,
    /// Each argument's raw text.
    pub raw: Vec<(String, String)>,
    /// What validation found, against the offered tools: an unknown name, a missing argument, a value against its schema, a value
    /// that didn't convert. The call is kept as read.
    pub problems: Vec<Problem>,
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

    /// What the ids pushed since it was last asked turned out to be, oldest first, for those it now knows: each id is settled once,
    /// by [`end`](Self::end) at the latest.
    fn settle(&mut self) -> Vec<Region>;
}

/// What a generated id turned out to be.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Region {
    /// Reasoning, its closing delimiter included: what usage counts as reasoning tokens.
    Reasoning,
    /// Visible text.
    Text,
    /// Anything else: a call's ids, read or not, and the tags around parts.
    Markup,
}

/// A reply read whole: its parts in order.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Reply {
    /// The parts.
    pub parts: Vec<Event>,
}

impl Reply {
    /// The reply as an assistant turn for the conversation's history: its parts in order, visible text with its phase, each call
    /// with its own id or, without one, `id` of its index.
    pub fn assistant(&self, mut id: impl FnMut(usize) -> String) -> Assistant {
        let mut phase = None;
        let mut calls = 0;
        let parts = (self.parts.iter())
            .filter_map(|event| match event {
                Event::Reasoning(text) => Some(Piece::Reasoning(text.clone())),
                Event::Phase(next) => {
                    phase = Some(*next);
                    None
                }
                Event::Content(text) => Some(Piece::Text {
                    text: text.clone(),
                    phase,
                }),
                // A call that didn't close, or didn't read, stays in the history as the text the model wrote.
                Event::Unfinished(raw) | Event::Malformed { raw, .. } => Some(Piece::Text {
                    text: raw.clone(),
                    phase,
                }),
                Event::Call(call) => {
                    phase = None;
                    let n = calls;
                    calls += 1;
                    Some(Piece::Call(ToolCall {
                        id: Some(call.id.clone().unwrap_or_else(|| id(n))),
                        name: call.name.clone(),
                        arguments: Arguments::Json(Value::Object(call.arguments.clone())),
                    }))
                }
                Event::ReasoningCut => None,
            })
            .collect();
        Assistant { parts }
    }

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

/// Tool name and argument pairs in the original order, before conversion.
pub type RawCall = (String, Vec<(String, String)>);

/// A family's grammar inside a call, and its rule for the types of arguments.
pub trait Grammar {
    /// The family's syntax error for a malformed tool call.
    type ParseError: std::error::Error;

    /// The family's error for an unrepresentable argument.
    type ValueError: std::error::Error;

    /// The call's name and its arguments' raw text, from the ids between the call's opening and closing tokens.
    fn parse(&self, tokens: &Tokens, ids: &[u32]) -> Result<RawCall, Self::ParseError>;

    /// An argument's value from its raw text, by the family's rule, given its schema if the tool offers one; `Err` keeps the raw
    /// text, saying why.
    fn convert(&self, raw: &str, schema: Option<&Value>) -> Result<Value, Self::ValueError>;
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
    /// What the ids pushed were, not yet asked for.
    settled: Vec<Region>,
    /// Whether the current part released any text.
    released: bool,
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
            settled: Vec::new(),
            released: false,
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
                text = py_lstrip(&text).to_owned();
            }
            let kept = py_rstrip(&text).len();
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
        self.released = true;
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

    /// Ends the current part, and says whether it had released any text.
    fn end_part(&mut self, out: &mut Vec<Event>) -> bool {
        self.close_part(out);
        std::mem::take(&mut self.released)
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
                reason: reason.to_string(),
            },
            Ok((name, raw)) => {
                let tool = self.tools.iter().find(|tool| tool.name == name);
                let mut problems = Vec::new();
                if tool.is_none() {
                    problems.push(Problem::UnknownTool(name.clone()));
                }
                let parameters = tool.and_then(|tool| tool.function.get("parameters"));
                let properties = parameters.and_then(|p| p.get("properties"));
                let mut arguments = Map::new();
                for (key, text) in &raw {
                    let schema = properties.and_then(|p| p.get(key));
                    let value = self.grammar.convert(text, schema).unwrap_or_else(|reason| {
                        problems.push(Problem::Argument {
                            key: key.clone(),
                            reason: reason.to_string(),
                        });
                        Value::String(text.clone())
                    });
                    arguments.insert(key.clone(), value);
                }
                // The arguments as one object, against the tool's parameters.
                if let Some(parameters) = parameters {
                    problems.extend(against(parameters, &Value::Object(arguments.clone())));
                }
                Event::Call(Call {
                    id: None,
                    name,
                    arguments,
                    raw,
                    problems,
                })
            }
        }
    }
}

/// What doesn't fit `schema` in `value`, by the JSON Schema keywords tools commonly use: `type`, `enum`, `const`, `anyOf` and
/// `oneOf`, an object's `properties`, `required` and `additionalProperties: false`, an array's `items`, number bounds and string
/// lengths. Others aren't checked.
fn against(schema: &Value, value: &Value) -> Vec<Problem> {
    let mut problems = Vec::new();
    check(schema, value, "", &mut problems);
    problems
}

fn check(schema: &Value, value: &Value, at: &str, problems: &mut Vec<Problem>) {
    let mut fail = |violation| {
        problems.push(Problem::Schema {
            path: at.to_owned(),
            violation,
        });
    };
    let types: Vec<&str> = match schema.get("type") {
        Some(Value::String(name)) => vec![name.as_str()],
        Some(Value::Array(names)) => names.iter().filter_map(Value::as_str).collect(),
        _ => Vec::new(),
    };
    if !types.is_empty() && !types.iter().any(|name| fits(name, value)) {
        fail(Violation::Type {
            value: value.clone(),
            expected: types.join(" or "),
        });
        return;
    }
    if let Some(choices) = schema.get("enum").and_then(Value::as_array)
        && !choices.iter().any(|choice| same(choice, value))
    {
        fail(Violation::Enum {
            value: value.clone(),
            choices: Value::Array(choices.clone()),
        });
    }
    if let Some(constant) = schema.get("const")
        && !same(constant, value)
    {
        fail(Violation::Constant {
            value: value.clone(),
            expected: constant.clone(),
        });
    }
    let matching = |key: &str| {
        schema.get(key).and_then(Value::as_array).map(|choices| {
            choices
                .iter()
                .filter(|choice| against(choice, value).is_empty())
                .count()
        })
    };
    if matching("anyOf") == Some(0) {
        fail(Violation::AnyOf(value.clone()));
    }
    if let Some(count) = matching("oneOf")
        && count != 1
    {
        fail(Violation::OneOf {
            value: value.clone(),
            count,
        });
    }
    for broken in bounds(schema, value) {
        fail(Violation::Bound {
            value: value.clone(),
            keyword: broken,
        });
    }
    check_inside(schema, value, at, problems);
}

/// Whether `value` is of the JSON Schema type `name`.
fn fits(name: &str, value: &Value) -> bool {
    match name {
        "string" => value.is_string(),
        "integer" => {
            value.is_i64() || value.is_u64() || value.as_f64().is_some_and(|x| x.fract() == 0.0)
        }
        "number" => value.is_number(),
        "boolean" => value.is_boolean(),
        "object" => value.is_object(),
        "array" => value.is_array(),
        "null" => value.is_null(),
        _ => true,
    }
}

/// The number bounds and string lengths `value` breaks.
fn bounds(schema: &Value, value: &Value) -> Vec<&'static str> {
    let limit = |key: &str| schema.get(key).and_then(Value::as_f64);
    let mut broken = Vec::new();
    if value.is_number() {
        type Test = fn(Ordering) -> bool;
        let tests: [(&str, Test); 4] = [
            ("minimum", Ordering::is_lt),
            ("maximum", Ordering::is_gt),
            ("exclusiveMinimum", Ordering::is_le),
            ("exclusiveMaximum", Ordering::is_ge),
        ];
        broken.extend(
            tests
                .iter()
                .filter(|(key, test)| {
                    schema
                        .get(*key)
                        .and_then(|bound| compare(value, bound))
                        .is_some_and(test)
                })
                .map(|(key, _)| *key),
        );
    }
    if let Some(text) = value.as_str() {
        let length = u32::try_from(text.chars().count()).map_or(f64::INFINITY, f64::from);
        if limit("minLength").is_some_and(|m| length < m) {
            broken.push("minLength");
        }
        if limit("maxLength").is_some_and(|m| length > m) {
            broken.push("maxLength");
        }
    }
    broken
}

/// How two JSON numbers compare: exactly when both are integers, else as floats.
fn compare(value: &Value, bound: &Value) -> Option<Ordering> {
    let integer = |v: &Value| {
        v.as_i64()
            .map(i128::from)
            .or_else(|| v.as_u64().map(i128::from))
    };
    match (integer(value), integer(bound)) {
        (Some(a), Some(b)) => Some(a.cmp(&b)),
        (Some(a), None) => integer_against_float(a, bound.as_f64()?),
        (None, Some(b)) => integer_against_float(b, value.as_f64()?).map(Ordering::reverse),
        (None, None) => value.as_f64()?.partial_cmp(&bound.as_f64()?),
    }
}

/// An integer against a float, exactly: against the float's floor, and below it if the float has a fraction.
#[expect(
    clippy::cast_possible_truncation,
    reason = "the floor is checked to be in i128's range"
)]
fn integer_against_float(a: i128, b: f64) -> Option<Ordering> {
    if b.is_nan() {
        return None;
    }
    // Floats past i128's range are past every i64 and u64.
    if b >= 1.7e38 {
        return Some(Ordering::Less);
    }
    if b <= -1.7e38 {
        return Some(Ordering::Greater);
    }
    let floor = b.floor();
    Some(a.cmp(&(floor as i128)).then(if b > floor {
        Ordering::Less
    } else {
        Ordering::Equal
    }))
}

/// JSON equality with numbers compared by value, as JSON Schema's `enum` and `const` compare them (`1` equals `1.0`).
fn same(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(_), Value::Number(_)) => compare(a, b) == Some(Ordering::Equal),
        (Value::Array(a), Value::Array(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(a, b)| same(a, b))
        }
        (Value::Object(a), Value::Object(b)) => {
            a.len() == b.len() && a.iter().all(|(k, v)| b.get(k).is_some_and(|w| same(v, w)))
        }
        _ => a == b,
    }
}

/// What doesn't fit inside an object (its required and declared properties) or an array (its items).
fn check_inside(schema: &Value, value: &Value, at: &str, problems: &mut Vec<Problem>) {
    let path = |key: &str| {
        if at.is_empty() {
            key.to_owned()
        } else {
            format!("{at}.{key}")
        }
    };
    if let Some(map) = value.as_object() {
        let properties = schema.get("properties").and_then(Value::as_object);
        for key in schema
            .get("required")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
        {
            if !map.contains_key(key) {
                problems.push(Problem::Schema {
                    path: at.to_owned(),
                    violation: Violation::Required(key.to_owned()),
                });
            }
        }
        for (key, item) in map {
            match properties.and_then(|p| p.get(key)) {
                Some(schema) => check(schema, item, &path(key), problems),
                None if schema.get("additionalProperties") == Some(&Value::Bool(false)) => {
                    problems.push(Problem::Schema {
                        path: path(key),
                        violation: Violation::Extra,
                    });
                }
                None => {}
            }
        }
    }
    if let (Some(items), Some(list)) = (schema.get("items"), value.as_array()) {
        for (n, item) in list.iter().enumerate() {
            check(items, item, &format!("{at}[{n}]"), problems);
        }
    }
}

impl<G: Grammar> Reader for Tagged<'_, G> {
    fn push(&mut self, id: u32) -> Vec<Event> {
        let mut region = match self.state {
            State::Reasoning => Region::Reasoning,
            _ => Region::Markup,
        };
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
            // A call opens only in content, and only with tools offered; elsewhere its token is text, as the authors' readers keep it.
            State::Content if id == call_open && !self.tools.is_empty() => {
                self.end_part(&mut out);
                self.state = State::Call(Vec::new());
            }
            State::Reasoning if self.tags.think.is_some_and(|(_, close)| id == close) => {
                self.end_part(&mut out);
                self.state = State::Content;
            }
            State::Content if self.tags.think.is_some_and(|(open, _)| id == open) => {
                self.end_part(&mut out);
                self.state = State::Reasoning;
            }
            State::Reasoning | State::Content => {
                if self.state == State::Content {
                    region = Region::Text;
                }
                let text = self.decoder.push(id);
                self.text(text, &mut out);
            }
        }
        self.settled.push(region);
        out
    }

    fn settle(&mut self) -> Vec<Region> {
        std::mem::take(&mut self.settled)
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
                // Reasoning that was being released is marked cut.
                self.state = State::Reasoning;
                let released = self.end_part(&mut out);
                self.state = State::Done;
                if released {
                    out.push(Event::ReasoningCut);
                }
            }
            State::Content => {
                self.state = State::Content;
                self.end_part(&mut out);
                self.state = State::Done;
            }
            State::Done => {}
        }
        out
    }
}

/// A reader of raw text: every id is visible text, spelled by its bytes, control tokens included.
pub struct Plain<'t> {
    decoder: Decoder<'t>,
    pushed: usize,
}

impl<'t> Plain<'t> {
    /// A reader spelling ids with `tokens`.
    pub fn new(tokens: &'t Tokens) -> Self {
        Self {
            decoder: tokens.decoder(),
            pushed: 0,
        }
    }
}

impl Reader for Plain<'_> {
    fn push(&mut self, id: u32) -> Vec<Event> {
        self.pushed += 1;
        let text = self.decoder.push(id);
        if text.is_empty() {
            Vec::new()
        } else {
            vec![Event::Content(text)]
        }
    }

    fn end(&mut self, _cause: Cause) -> Vec<Event> {
        let text = self.decoder.finish();
        if text.is_empty() {
            Vec::new()
        } else {
            vec![Event::Content(text)]
        }
    }

    fn settle(&mut self) -> Vec<Region> {
        vec![Region::Text; std::mem::take(&mut self.pushed)]
    }
}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use serde_json::json;

    use super::*;

    #[test]
    fn arguments_are_checked_as_one_object_against_the_schema() {
        let schema = json!({"type": "object", "properties": {"n": {"type": "integer", "maximum": 9_007_199_254_740_993_u64},
            "u": {"enum": ["c", "f"]}, "x": {"oneOf": [{"type": "integer"}, {"type": "number"}]}},
            "required": ["n"], "additionalProperties": false});
        assert_eq!(against(&schema, &json!({"n": 1})), Vec::<Problem>::new());
        let problems = against(
            &schema,
            &json!({"n": 9_007_199_254_740_994_u64, "u": "kelvin", "x": 1, "extra": true}),
        );
        let has = |check: fn(&Violation) -> bool| {
            problems
                .iter()
                .any(|p| matches!(p, Problem::Schema { violation, .. } if check(violation)))
        };
        assert!(has(|v| matches!(
            v,
            Violation::Bound {
                keyword: "maximum",
                ..
            }
        )));
        assert!(has(|v| matches!(v, Violation::Enum { .. })));
        assert!(has(|v| matches!(v, Violation::OneOf { count: 2, .. })));
        assert!(has(|v| matches!(v, Violation::Extra)));
        assert_matches!(
            against(&schema, &json!({})).as_slice(),
            [Problem::Schema { violation: Violation::Required(key), .. }] if key == "n"
        );

        // Numbers by value, exactly, across integer and float forms.
        let at_2_53 = json!({"maximum": 9_007_199_254_740_992.0_f64});
        assert_eq!(
            against(&at_2_53, &json!(9_007_199_254_740_993_u64)).len(),
            1
        );
        assert_eq!(
            against(
                &json!({"maximum": 9_007_199_254_740_992_u64}),
                &json!(9_007_199_254_740_993_u64)
            )
            .len(),
            1
        );
        assert_eq!(
            against(&at_2_53, &json!(9_007_199_254_740_992_u64)),
            Vec::<Problem>::new()
        );
        assert_eq!(
            against(&json!({"const": 1}), &json!(1.0)),
            Vec::<Problem>::new()
        );
        assert_eq!(
            against(&json!({"enum": [1.0, "a"]}), &json!(1)),
            Vec::<Problem>::new()
        );
        assert_eq!(
            against(&json!({"exclusiveMinimum": 2.5}), &json!(2)).len(),
            1
        );
    }

    #[test]
    fn a_reply_s_unread_calls_stay_in_its_history_as_text() {
        let call = Call {
            id: None,
            name: "f".into(),
            arguments: Map::new(),
            raw: Vec::new(),
            problems: Vec::new(),
        };
        let reply = Reply::from_events([Event::Call(call), Event::Unfinished("<call>f q=".into())]);
        let turn = reply.assistant(|n| format!("call_{n}"));
        assert_matches!(&turn.parts[..], [Piece::Call(_), Piece::Text { text, .. }] if text == "<call>f q="
        );
    }
}
