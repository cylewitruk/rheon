//! A conversation, the same for every family: messages, tools and encoding settings.

use serde_json::{Map, Value};

use crate::{Error, Result};

/// A conversation to encode: its messages and the tools offered.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Conversation {
    /// The messages, in order.
    pub messages: Vec<Message>,
    /// The tools offered; none offered if empty.
    pub tools: Vec<Tool>,
}

/// One message.
#[derive(Clone, Debug, PartialEq)]
pub enum Message {
    /// Instructions.
    System(Content),
    /// Instructions from the developer, which each family's encoding maps as it does.
    Developer(Content),
    /// A user's turn.
    User(Content),
    /// An assistant's turn.
    Assistant(Assistant),
    /// A tool's result.
    Tool(ToolResult),
}

/// A message's content: text, or text parts. `None` is a message without content, which some encodings render differently from
/// empty text.
#[derive(Clone, Debug, PartialEq)]
pub enum Content {
    /// No content.
    None,
    /// Text.
    Text(String),
    /// Parts, in order. Only text parts exist today; the set is open, for images and audio later.
    Parts(Vec<Part>),
}

impl Content {
    /// The text: the parts' text joined.
    pub fn text(&self) -> Option<String> {
        match self {
            Self::None => None,
            Self::Text(text) => Some(text.clone()),
            Self::Parts(parts) => {
                Some(parts.iter().map(|Part::Text(text)| text.as_str()).collect())
            }
        }
    }
}

/// A part of a message's content.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Part {
    /// Text.
    Text(String),
}

/// An assistant's turn: its parts in order, as a reply wrote them, or reasoning, content then calls where a client sends them by
/// kind.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Assistant {
    /// The parts.
    pub parts: Vec<Piece>,
}

/// A part of an assistant's turn.
#[derive(Clone, Debug, PartialEq)]
pub enum Piece {
    /// Reasoning.
    Reasoning(String),
    /// Visible text.
    Text {
        /// The text.
        text: String,
        /// Whether it is commentary (such as a preamble before a call) or the final answer, where the family's reader tells them
        /// apart.
        phase: Option<Phase>,
    },
    /// A tool call.
    Call(ToolCall),
}

/// What visible text is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    /// Commentary, such as a preamble before a call.
    Commentary,
    /// The final answer.
    Final,
}

impl Assistant {
    /// The reasoning, joined in order; `None` if the turn has none.
    pub fn reasoning(&self) -> Option<String> {
        let mut parts = self.parts.iter().filter_map(|piece| match piece {
            Piece::Reasoning(text) => Some(text.as_str()),
            _ => None,
        });
        let first = parts.next()?;
        Some(std::iter::once(first).chain(parts).collect())
    }

    /// The visible text, joined in order; `None` if the turn has none.
    pub fn content(&self) -> Option<String> {
        let mut parts = self.parts.iter().filter_map(|piece| match piece {
            Piece::Text { text, .. } => Some(text.as_str()),
            _ => None,
        });
        let first = parts.next()?;
        Some(std::iter::once(first).chain(parts).collect())
    }

    /// The calls, in order.
    pub fn calls(&self) -> impl Iterator<Item = &ToolCall> {
        self.parts.iter().filter_map(|piece| match piece {
            Piece::Call(call) => Some(call),
            _ => None,
        })
    }
}

/// A tool call.
#[derive(Clone, Debug, PartialEq)]
pub struct ToolCall {
    /// Its id, which a result names.
    pub id: Option<String>,
    /// The function's name.
    pub name: String,
    /// Its arguments.
    pub arguments: Arguments,
}

/// A call's arguments: a JSON value (a mapping, its keys in order), or text that isn't JSON, kept as it came.
#[derive(Clone, Debug, PartialEq)]
pub enum Arguments {
    /// Decoded.
    Json(Value),
    /// Not JSON.
    Raw(String),
}

impl Arguments {
    /// Arguments that arrived as a JSON string: decoded if they are JSON, else kept raw.
    pub fn from_text(text: &str) -> Self {
        serde_json::from_str(text).map_or_else(|_| Self::Raw(text.to_owned()), Self::Json)
    }
}

/// A tool's result.
#[derive(Clone, Debug, PartialEq)]
pub struct ToolResult {
    /// The id of the call it answers.
    pub call_id: Option<String>,
    /// What the tool returned.
    pub content: Content,
}

/// A function the model may call: its definition as the request gave it (`name`, `description`, `parameters` as JSON Schema, and
/// anything else), keys in their order, which the authors' encodings write out as they are.
#[derive(Clone, Debug, PartialEq)]
pub struct Tool {
    /// Its name.
    pub name: String,
    /// The definition.
    pub function: Map<String, Value>,
}

/// How to encode: reasoning, and any checkpoint-specific template argument.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Settings {
    /// Thinking on or off; the family's default if `None`.
    pub thinking: Option<bool>,
    /// A reasoning effort, by the family's own names.
    pub reasoning_effort: Option<String>,
    /// Whether earlier turns' reasoning is kept.
    pub keep_reasoning: Option<bool>,
    /// Any other template argument, passed through.
    pub template_args: Map<String, Value>,
}

impl Conversation {
    /// A conversation from OpenAI-shaped messages and tools, as transformers takes them: `role`, `content` (text, text parts or
    /// null), `reasoning_content` (or `thinking`, or `reasoning`, in transformers' order), `tool_calls` (`id`, `function.name`, `function.arguments` as a
    /// mapping or a JSON string) and `tool_call_id` (or `id`). Null fields are as if missing.
    pub fn from_openai(messages: &[Value], tools: &[Value]) -> Result<Self> {
        let messages = messages.iter().map(message).collect::<Result<_>>()?;
        let tools = tools.iter().map(tool).collect::<Result<_>>()?;
        Ok(Self { messages, tools })
    }
}

fn field<'a>(value: &'a Value, key: &str) -> Option<&'a Value> {
    value.get(key).filter(|v| !v.is_null())
}

fn text(value: &Value, what: &str) -> Result<String> {
    value
        .as_str()
        .map(str::to_owned)
        .ok_or_else(|| Error::Request(format!("{what} isn't text")))
}

fn content(value: Option<&Value>) -> Result<Content> {
    match value {
        None => Ok(Content::None),
        Some(Value::String(text)) => Ok(Content::Text(text.clone())),
        Some(Value::Array(parts)) => parts
            .iter()
            .map(
                |part| match (part.get("type").and_then(Value::as_str), part.get("text")) {
                    (Some("text"), Some(Value::String(text))) => Ok(Part::Text(text.clone())),
                    _ => Err(Error::Request(format!(
                        "a content part rheon doesn't take: {part}"
                    ))),
                },
            )
            .collect::<Result<_>>()
            .map(Content::Parts),
        Some(other) => Err(Error::Request(format!(
            "content that isn't text or parts: {other}"
        ))),
    }
}

fn message(value: &Value) -> Result<Message> {
    let role = field(value, "role")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let body = || content(field(value, "content"));
    Ok(match role {
        "system" => Message::System(body()?),
        "developer" => Message::Developer(body()?),
        "user" => Message::User(body()?),
        "tool" => Message::Tool(ToolResult {
            call_id: field(value, "tool_call_id")
                .or_else(|| field(value, "id"))
                .map(|id| text(id, "a tool_call_id"))
                .transpose()?,
            content: body()?,
        }),
        "assistant" => {
            let mut parts = Vec::new();
            let reasoning = ["reasoning_content", "thinking", "reasoning"]
                .iter()
                .find_map(|key| field(value, key));
            if let Some(reasoning) = reasoning {
                parts.push(Piece::Reasoning(text(reasoning, "reasoning")?));
            }
            // Text parts stay apart: an encoding may write each as its own segment.
            match body()? {
                Content::None => {}
                Content::Text(text) => parts.push(Piece::Text { text, phase: None }),
                Content::Parts(texts) => {
                    parts.extend(
                        texts
                            .into_iter()
                            .map(|Part::Text(text)| Piece::Text { text, phase: None }),
                    );
                }
            }
            for call in field(value, "tool_calls")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
            {
                parts.push(Piece::Call(tool_call(call)?));
            }
            Message::Assistant(Assistant { parts })
        }
        other => {
            return Err(Error::Request(format!(
                "a role rheon doesn't take: {other:?}"
            )));
        }
    })
}

fn tool_call(value: &Value) -> Result<ToolCall> {
    let function = field(value, "function").unwrap_or(value);
    let name = text(
        field(function, "name").unwrap_or(&Value::Null),
        "a tool call's name",
    )?;
    let arguments = match field(function, "arguments") {
        None => Arguments::Json(Value::Object(Map::new())),
        Some(Value::String(text)) => Arguments::from_text(text),
        Some(other) => Arguments::Json(other.clone()),
    };
    Ok(ToolCall {
        id: field(value, "id")
            .map(|id| text(id, "a tool call's id"))
            .transpose()?,
        name,
        arguments,
    })
}

fn tool(value: &Value) -> Result<Tool> {
    let function = field(value, "function").unwrap_or(value);
    Ok(Tool {
        name: text(
            field(function, "name").unwrap_or(&Value::Null),
            "a tool's name",
        )?,
        function: function
            .as_object()
            .cloned()
            .ok_or_else(|| Error::Request(format!("a tool that isn't a mapping: {value}")))?,
    })
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn openai_messages_become_parts_in_order() {
        let conversation = Conversation::from_openai(
            &[json!({"role": "assistant", "reasoning": "r", "content": null, "tool_calls": [
                {"id": "c", "type": "function", "function": {"name": "f", "arguments": "{\"b\": 1, \"a\": 2}"}},
                {"id": "d", "type": "function", "function": {"name": "g", "arguments": "not json"}}
            ]})],
            &[],
        )
        .unwrap();
        let Message::Assistant(turn) = &conversation.messages[0] else {
            panic!()
        };
        assert_eq!(turn.reasoning().as_deref(), Some("r"));
        assert_eq!(turn.content(), None);
        let calls: Vec<_> = turn.calls().collect();
        let Arguments::Json(arguments) = &calls[0].arguments else {
            panic!()
        };
        assert_eq!(
            arguments.as_object().unwrap().keys().collect::<Vec<_>>(),
            ["b", "a"]
        );
        assert_eq!(calls[1].arguments, Arguments::Raw("not json".into()));
    }

    #[test]
    fn content_none_and_empty_differ() {
        assert_eq!(content(None).unwrap(), Content::None);
        assert_eq!(
            content(Some(&json!(""))).unwrap().text().as_deref(),
            Some("")
        );
        assert!(content(Some(&json!([{"type": "image_url"}]))).is_err());
    }
}
