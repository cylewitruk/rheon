//! Qwen4's chat format: a port of its authors' encoder (`encoding_qwen4.py`) and tokenizer (`tokenization_qwen4.py`).
//!
//! The encoder writes segments, each tokenized alone: control tokens may appear only in the scaffolding, never in data, so a segment
//! boundary is a BPE boundary and text that looks like a control token stays text.

use std::{collections::HashSet, fmt::Write as _, fs, path::Path};

use regex::Regex;
use rheon_chat::{
    Arguments, Assistant, Content, Conversation, Defaults, Encoded, Error, Format, Grammar,
    HeaderLimits, Headers, Message, Part, Piece, Result, Settings, Tagged, Tags, Tool, ToolChoice,
    ToolResult, Trim, header_limits,
    json::{dumps, py_lstrip, py_rstrip, py_strip},
    tag,
};
use rheon_tokens::{Specials, Tokens};
use serde_json::{Value, json};

const IM_START: &str = "<|im_start|>";
const IM_END: &str = "<|im_end|>";
const THINK_O: &str = "<think>";
const THINK_C: &str = "</think>";
const TOOL_CALL_O: &str = "<tool_call>";
const TOOL_CALL_C: &str = "</tool_call>";

/// The ordinary vocabulary's size; 276 special or reserved slots follow it.
const BASE: u32 = 248_044;
const RESERVED: u32 = 276;

/// One chunk of the rendered conversation, tokenized alone.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Segment {
    /// Its text.
    pub text: String,
    /// Whether control tokens may appear in it: the scaffolding's, never data.
    pub special: bool,
    /// Whether it is the generation prompt's.
    pub generation: bool,
}

/// Qwen4's format: its tokenizer and its encoder.
#[derive(Debug)]
pub struct Qwen4 {
    tokens: Tokens,
    tags: Tags,
    calls: Calls,
    defaults: Defaults,
    whitespace: Vec<u32>,
}

/// The tokenizer of the checkpoint in `folder`: its ranks (`tiktoken.model`), split pattern and the special or reserved slots after
/// them, named from `tokenizer_config.json` or `<|reserved_token_{id}|>`, as the authors' tokenizer names them.
pub fn tokens(folder: &Path) -> Result<Tokens> {
    let read = |name: &str| {
        fs::read_to_string(folder.join(name))
            .map_err(|error| Error::Request(format!("{name}: {error}")))
    };
    let config: Value = serde_json::from_str(&read("tokenizer_config.json")?)
        .map_err(|error| Error::Request(format!("tokenizer_config.json: {error}")))?;
    let pattern = config["pretokenize_regex"]
        .as_str()
        .ok_or_else(|| Error::Request("tokenizer_config.json has no pretokenize_regex".into()))?;
    let known = &config["added_tokens_decoder"];
    let specials = (BASE..BASE + RESERVED).map(|id| {
        let name = known[id.to_string()]["content"]
            .as_str()
            .map_or_else(|| format!("<|reserved_token_{id}|>"), str::to_owned);
        (name, id)
    });
    Tokens::from_ranks(folder.join("tiktoken.model"), pattern, specials).map_err(Error::Tokens)
}

impl Qwen4 {
    /// The format of the checkpoint in `folder`: its [`tokens`], and its choosing defaults and end tokens.
    pub fn from_folder(folder: &Path) -> Result<Self> {
        let tokens = tokens(folder)?;
        let tags = Tags {
            think: Some((tag(&tokens, THINK_O)?, tag(&tokens, THINK_C)?)),
            call: (tag(&tokens, TOOL_CALL_O)?, tag(&tokens, TOOL_CALL_C)?),
        };
        Ok(Self {
            whitespace: Headers::whitespace_ids(&tokens),
            tokens,
            tags,
            calls: Calls::new(),
            defaults: Defaults::from_folder(folder)?,
        })
    }

    /// The tokenizer.
    pub const fn tokens(&self) -> &Tokens {
        &self.tokens
    }

    /// The segments of `conversation`, with a generation prompt, as the authors' `Qwen4ChatEncoder.encode` writes them.
    pub fn segments(conversation: &Conversation, settings: &Settings) -> Result<Vec<Segment>> {
        let effort = effort(settings.thinking, settings.reasoning_effort.as_deref())?;
        let messages = normalize(
            &conversation.messages,
            settings.keep_reasoning.unwrap_or(true),
        );
        let mut out = Segments::default();
        // The effort's instruction is a system turn first, so the tools always go in that turn.
        out.system(
            &Content::Text(format!("Reasoning effort is set to {effort}.")),
            &conversation.tools,
        )?;
        for message in &messages {
            match message {
                Message::System(content) | Message::Developer(content) => {
                    out.system(content, &[])?;
                }
                Message::User(content) => out.turn("user", content)?,
                Message::Tool(ToolResult { content, .. }) => out.turn("tool", content)?,
                Message::Assistant(turn) => out.assistant(turn)?,
            }
        }
        out.generation = true;
        out.sp(&format!("{IM_START}assistant\n"));
        out.sp(THINK_O);
        if effort == "off" {
            out.sp(THINK_C);
        }
        Ok(out.list)
    }
}

impl Format for Qwen4 {
    type Reader<'a> = Tagged<'a, Calls>;
    type Limits = HeaderLimits;

    fn holds(&self, _choice: &ToolChoice, _parallel: bool) -> bool {
        true
    }

    /// A name's header: the opener's newline, then `<function=NAME>\n` as the call's data segment begins.
    fn limits(
        &self,
        encoded: &Encoded,
        choice: &ToolChoice,
        tools: &[Tool],
        parallel: bool,
    ) -> Result<Option<HeaderLimits>> {
        let encode =
            |text: &str, specials| self.tokens.encode(text, specials).map_err(Error::Tokens);
        header_limits(
            &self.tags,
            &self.defaults.ends,
            &self.whitespace,
            &encoded.ids,
            (choice, tools, parallel),
            |name| {
                let mut ids = encode("\n", Specials::Allowed)?;
                ids.extend(encode(&format!("<function={name}>\n"), Specials::Plain)?);
                Ok(vec![ids])
            },
        )
    }

    fn defaults(&self) -> &Defaults {
        &self.defaults
    }

    fn bytes(&self, id: u32) -> &[u8] {
        self.tokens.bytes(id)
    }

    fn reply<'a>(&'a self, encoded: &Encoded, tools: &'a [Tool]) -> Result<Self::Reader<'a>> {
        // The authors' parser keeps text as it is.
        let trim = Trim {
            reasoning: false,
            content: false,
        };
        Ok(Tagged::new(
            &self.tokens,
            self.tags.clone(),
            self.calls.clone(),
            trim,
            tools,
            &encoded.ids,
        ))
    }

    fn encode(&self, conversation: &Conversation, settings: &Settings) -> Result<Encoded> {
        let mut ids = Vec::new();
        let mut prefix = None;
        for segment in Self::segments(conversation, settings)? {
            if segment.generation && prefix.is_none() {
                prefix = Some(ids.len());
            }
            let specials = if segment.special {
                Specials::Allowed
            } else {
                Specials::Plain
            };
            ids.extend(
                self.tokens
                    .encode(&segment.text, specials)
                    .map_err(Error::Tokens)?,
            );
        }
        Ok(Encoded {
            prefix: prefix.unwrap_or(ids.len()),
            ids,
        })
    }
}

/// Qwen4's calls, read as its authors' `parse_assistant_response_ids` reads them: the ids between the call's tokens decoded, then
/// `<function=NAME>` and `<parameter=KEY>` blocks by their regular expressions; each value JSON if it reads as JSON, else text, with
/// no schema.
#[derive(Clone, Debug)]
pub struct Calls {
    call: Regex,
    parameter: Regex,
}

impl Calls {
    fn new() -> Self {
        Self {
            call: Regex::new(r"(?s)\A\r?\n<function=(.*?)>\r?\n(.*?)</function>\r?\n\z")
                .unwrap_or_else(|_| unreachable!()),
            parameter: Regex::new(r"(?s)(?:\A|\r?\n)<parameter=(.*?)>\r?\n(.*?)\r?\n</parameter>")
                .unwrap_or_else(|_| unreachable!()),
        }
    }
}

impl Grammar for Calls {
    fn parse(
        &self,
        tokens: &Tokens,
        ids: &[u32],
    ) -> std::result::Result<(String, Vec<(String, String)>), String> {
        let text = tokens.decode(ids);
        let call = self
            .call
            .captures(&text)
            .ok_or("invalid tool-call function/parameter markup")?;
        let mut arguments: Vec<(String, String)> = Vec::new();
        for parameter in self.parameter.captures_iter(&call[2]) {
            // A repeated key keeps its first place and its last value, as a Python dict does.
            match arguments.iter_mut().find(|(key, _)| *key == parameter[1]) {
                Some((_, value)) => parameter[2].clone_into(value),
                None => arguments.push((parameter[1].to_owned(), parameter[2].to_owned())),
            }
        }
        Ok((call[1].to_owned(), arguments))
    }

    fn convert(&self, raw: &str, _schema: Option<&Value>) -> std::result::Result<Value, String> {
        Ok(serde_json::from_str(raw).unwrap_or_else(|_| Value::String(raw.to_owned())))
    }
}

/// The effort a request's thinking settings resolve to, by the authors' table; a conflict is refused. `OpenAI`'s `none` is the
/// authors' `off`.
fn effort(thinking: Option<bool>, effort: Option<&str>) -> Result<&'static str> {
    let effort = match effort {
        None => None,
        Some("none") => Some("off"),
        Some(name @ ("xhigh" | "high" | "low" | "off")) => Some(name),
        Some(other) => {
            return Err(Error::Unsupported {
                field: "reasoning_effort",
                why: format!("a reasoning effort Qwen4 doesn't have: {other:?}"),
            });
        }
    };
    let resolved = match (thinking, effort) {
        (None | Some(true), None | Some("high")) => "high",
        (None, Some("off")) | (Some(false), None | Some("off")) => "off",
        (None | Some(true), Some("low")) => "low",
        (None | Some(true), Some("xhigh")) => "xhigh",
        _ => {
            return Err(Error::Unsupported {
                field: "reasoning_effort",
                why: format!("thinking {thinking:?} conflicts with reasoning effort {effort:?}"),
            });
        }
    };
    Ok(resolved)
}

/// The authors' `normalize_messages`: without kept reasoning, assistant turns before the last user turn lose theirs; then each
/// run of tool results is put in the order of the calls before it, if every result names one of them.
fn normalize(messages: &[Message], keep_reasoning: bool) -> Vec<Message> {
    let mut out = messages.to_vec();
    if !keep_reasoning {
        let last_user = out.iter().rposition(|m| matches!(m, Message::User(_)));
        if let Some(last_user) = last_user {
            for message in &mut out[..last_user] {
                if let Message::Assistant(turn) = message {
                    turn.parts
                        .retain(|piece| !matches!(piece, Piece::Reasoning(_)));
                }
            }
        }
    }
    reorder_results(out)
}

fn reorder_results(messages: Vec<Message>) -> Vec<Message> {
    let mut out = Vec::with_capacity(messages.len());
    let mut calls: Vec<String> = Vec::new();
    let mut run: Vec<Message> = Vec::new();
    let flush = |run: &mut Vec<Message>, calls: &[String], out: &mut Vec<Message>| {
        let position = |message: &Message| match message {
            Message::Tool(ToolResult {
                call_id: Some(id), ..
            }) => calls.iter().position(|call| call == id),
            _ => None,
        };
        if run.iter().all(|m| position(m).is_some()) {
            // A stable sort: results naming the same call keep their order.
            run.sort_by_key(|m| position(m));
        }
        out.append(run);
    };
    for message in messages {
        if matches!(message, Message::Tool(_)) {
            run.push(message);
            continue;
        }
        flush(&mut run, &calls, &mut out);
        if let Message::Assistant(turn) = &message {
            // Each call advances the position; calls without an id can't be named, and a repeated id keeps its first place.
            calls = turn
                .calls()
                .map(|call| call.id.clone().unwrap_or_default())
                .collect();
            let mut seen = HashSet::new();
            for id in &mut calls {
                if id.is_empty() || !seen.insert(id.clone()) {
                    id.clear();
                    id.push('\0');
                }
            }
        }
        out.push(message);
    }
    flush(&mut run, &calls, &mut out);
    out
}

/// The segment list being written.
#[derive(Default)]
struct Segments {
    list: Vec<Segment>,
    generation: bool,
}

impl Segments {
    /// Scaffolding: control tokens recognized.
    fn sp(&mut self, text: &str) {
        self.push(text, true);
    }

    /// Data: control tokens not recognized.
    fn dt(&mut self, text: &str) {
        self.push(text, false);
    }

    fn push(&mut self, text: &str, special: bool) {
        if !text.is_empty() {
            self.list.push(Segment {
                text: text.to_owned(),
                special,
                generation: self.generation,
            });
        }
    }

    fn content(&mut self, content: &Content) -> Result<()> {
        match content {
            Content::None => {}
            Content::Text(text) => self.dt(text),
            Content::Parts(parts) => {
                for part in parts {
                    match part {
                        Part::Text(text) => self.dt(text),
                        _ => return Err(Error::Request("a content part other than text".into())),
                    }
                }
            }
        }
        Ok(())
    }

    fn system(&mut self, content: &Content, tools: &[Tool]) -> Result<()> {
        self.sp(&format!("{IM_START}system\n"));
        let before = self.list.len();
        self.content(content)?;
        if !tools.is_empty() {
            if self.list.len() > before {
                self.sp("\n\n");
            }
            self.tools(tools);
        }
        self.sp(&format!("{IM_END}\n"));
        Ok(())
    }

    /// A user's turn, or a tool's, which ends with a newline before its end.
    fn turn(&mut self, role: &str, content: &Content) -> Result<()> {
        self.sp(&format!("{IM_START}{role}\n"));
        self.content(content)?;
        let newline = if role == "tool" { "\n" } else { "" };
        self.sp(&format!("{newline}{IM_END}\n"));
        Ok(())
    }

    fn assistant(&mut self, turn: &Assistant) -> Result<()> {
        self.sp(&format!("{IM_START}assistant\n"));
        // Reasoning is trimmed whole; the content's parts are each a segment, the outer whitespace of the first and last that have
        // text trimmed.
        let reasoning = turn.reasoning().unwrap_or_default();
        let mut texts: Vec<String> = (turn.parts.iter())
            .filter_map(|piece| match piece {
                Piece::Text { text, .. } => Some(text.clone()),
                _ => None,
            })
            .collect();
        for text in texts.iter_mut().filter(|text| !text.is_empty()) {
            *text = py_lstrip(text).to_owned();
            if !text.is_empty() {
                break;
            }
        }
        for text in texts.iter_mut().rev().filter(|text| !text.is_empty()) {
            *text = py_rstrip(text).to_owned();
            if !text.is_empty() {
                break;
            }
        }
        self.sp(THINK_O);
        self.dt(py_strip(&reasoning));
        self.sp(THINK_C);
        for text in &texts {
            self.dt(text);
        }
        for call in turn.calls() {
            self.sp(&format!("{TOOL_CALL_O}\n"));
            let mut body = format!("<function={}>\n", call.name);
            for (key, value) in arguments(&call.arguments)? {
                let _ = write!(
                    body,
                    "<parameter={key}>
{}
</parameter>
",
                    as_text(&value)
                );
            }
            body.push_str("</function>\n");
            self.dt(&body);
            self.sp(TOOL_CALL_C);
        }
        self.sp(IM_END);
        self.sp("\n");
        Ok(())
    }

    fn tools(&mut self, tools: &[Tool]) {
        self.sp(
            "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures \
             within <tools></tools> XML tags:\n<tools>\n",
        );
        for tool in tools {
            self.dt(&dumps(
                &json!({"type": "function", "function": tool.function}),
                false,
                None,
            ));
            self.sp("\n");
        }
        self.sp("</tools>\n\nIf you choose to call a function, use exactly this format:\n");
        self.sp(&format!("{TOOL_CALL_O}\n"));
        self.dt("<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n");
        self.sp(TOOL_CALL_C);
    }
}

/// A call's arguments as ordered pairs, as the authors' `_normalize_arguments` reads them: a mapping's items, or a list of mappings'
/// items in turn; nothing for empty text. Anything else is refused, as their strict mode refuses it.
fn arguments(arguments: &Arguments) -> Result<Vec<(String, Value)>> {
    match arguments {
        Arguments::Raw(text) if py_strip(text).is_empty() => Ok(Vec::new()),
        Arguments::Raw(text) => Err(Error::Encode(format!(
            "tool arguments not valid JSON: {text:?}"
        ))),
        Arguments::Json(Value::Object(map)) => {
            Ok(map.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
        }
        Arguments::Json(Value::Array(items)) => items
            .iter()
            .map(|item| {
                item.as_object()
                    .map(|map| {
                        map.iter()
                            .map(|(k, v)| (k.clone(), v.clone()))
                            .collect::<Vec<_>>()
                    })
                    .ok_or_else(|| {
                        Error::Encode(format!("list argument element must be dict, got {item}"))
                    })
            })
            .collect::<Result<Vec<_>>>()
            .map(|lists| lists.into_iter().flatten().collect()),
        Arguments::Json(Value::Null) => Ok(Vec::new()),
        Arguments::Json(other) => Err(Error::Encode(format!(
            "unsupported arguments type: {other}"
        ))),
    }
}

/// A value as the authors write it in a call: text as it is, anything else as JSON.
fn as_text(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        other => dumps(other, false, None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thinking_settings_resolve_as_the_authors_table() {
        assert_eq!(effort(None, None).unwrap(), "high");
        assert_eq!(effort(Some(false), None).unwrap(), "off");
        assert_eq!(effort(None, Some("low")).unwrap(), "low");
        assert_eq!(effort(Some(true), Some("xhigh")).unwrap(), "xhigh");
        assert!(effort(Some(false), Some("low")).is_err());
        assert!(effort(Some(true), Some("off")).is_err());
        assert!(effort(None, Some("max")).is_err());
    }

    #[test]
    fn arguments_read_as_the_authors_read_them() {
        assert_eq!(arguments(&Arguments::Raw("  ".into())).unwrap(), []);
        assert!(arguments(&Arguments::Raw("{".into())).is_err());
        let list = arguments(&Arguments::Json(json!([{"a": 1}, {"b": 2}]))).unwrap();
        assert_eq!(
            list.iter().map(|(k, _)| k.as_str()).collect::<Vec<_>>(),
            ["a", "b"]
        );
        assert!(arguments(&Arguments::Json(json!("x"))).is_err());
        assert_eq!(as_text(&json!(1e-5)), "1e-05");
        assert_eq!(as_text(&json!("x")), "x");
    }
}
