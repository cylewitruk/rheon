//! A checkpoint's Jinja chat template, rendered as transformers renders it, then tokenized as transformers tokenizes it.
//!
//! transformers' environment is an immutable sandbox with `trim_blocks`, `lstrip_blocks` and loop controls; its own `tojson`
//! (Python's `json.dumps`, no HTML escaping), `raise_exception`, `strftime_now`, `dict` and a restricted `namespace`; Python's
//! string and mapping methods and `str()` of values. A template that uses a feature this environment doesn't match fails to load,
//! rather than render differently.

use minijinja::{
    Environment, Error as JinjaError, ErrorKind, State, UndefinedBehavior, Value,
    syntax::SyntaxConfig, value::Kwargs,
};
use rheon_tokens::{Specials, Tokens};
use serde_json::{Map, Value as Json, json};

use crate::{
    Arguments, Content, Conversation, Encoded, Error, Message, Result, Settings,
    json::{dumps, py_str},
};

/// How a family's [`Settings`] become its template's arguments.
pub type Args = fn(&Settings) -> Map<String, Json>;

/// A chat template, ready to render.
pub struct Template {
    env: Environment<'static>,
    special: Map<String, Json>,
    args: Args,
    developer: DeveloperAs,
}

impl std::fmt::Debug for Template {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Template")
            .field("developer", &self.developer)
            .finish_non_exhaustive()
    }
}

/// How a template sees a developer message.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeveloperAs {
    /// As `developer`, for a template that renders that role.
    Developer,
    /// As `system`, for a template that has no such role.
    System,
}

/// Features of transformers' environment this one doesn't have; a template using one fails to load.
const MISSING: [(&str, &str); 2] = [
    ("strftime_now", "the current date"),
    ("{% generation", "the generation tag"),
];

impl Template {
    /// Loads `source`, with the special tokens transformers passes to it (its tokenizer's `special_tokens_map`), how settings
    /// become its arguments, and how it sees a developer message.
    pub fn new(
        source: &str,
        special: Map<String, Json>,
        args: Args,
        developer: DeveloperAs,
    ) -> Result<Self> {
        if let Some((_, what)) = MISSING
            .iter()
            .find(|(spelling, _)| source.contains(spelling))
        {
            return Err(Error::Template(format!(
                "the template uses {what}, which rheon's environment doesn't render"
            )));
        }
        let mut env = Environment::new();
        env.set_syntax(
            SyntaxConfig::builder()
                .trim_blocks(true)
                .lstrip_blocks(true)
                .build()
                .map_err(jinja)?,
        );
        env.set_undefined_behavior(UndefinedBehavior::Lenient);
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.set_formatter(|out, _state, value| {
            // `{{ value }}` writes Python's `str(value)`; undefined writes nothing.
            if !value.is_undefined() {
                out.write_str(&python_str(value))?;
            }
            Ok(())
        });
        env.add_filter("tojson", tojson);
        env.add_filter("string", |value: Value| Value::from(python_str(&value)));
        env.add_function(
            "raise_exception",
            |message: String| -> std::result::Result<Value, JinjaError> {
                Err(JinjaError::new(ErrorKind::InvalidOperation, message))
            },
        );
        env.add_template_owned("chat", source.to_owned())
            .map_err(jinja)?;
        Ok(Self {
            env,
            special,
            args,
            developer,
        })
    }

    /// The text of `conversation`, ending with the generation prompt if `generation`.
    pub fn render(
        &self,
        conversation: &Conversation,
        settings: &Settings,
        generation: bool,
    ) -> Result<String> {
        let messages: Vec<Json> = conversation
            .messages
            .iter()
            .map(|m| self.message(m))
            .collect();
        let tools: Option<Vec<Json>> =
            (!conversation.tools.is_empty()).then(|| conversation.tools.iter().map(tool).collect());
        let mut context = self.special.clone();
        context.extend((self.args)(settings));
        context.extend(settings.template_args.clone());
        context.insert("messages".into(), Json::Array(messages));
        context.insert("tools".into(), tools.map_or(Json::Null, Json::Array));
        context.insert("documents".into(), Json::Null);
        context.insert("add_generation_prompt".into(), Json::Bool(generation));
        let template = self.env.get_template("chat").map_err(jinja)?;
        template
            .render(Value::from(minijinja::value::Serde(&context)))
            .map_err(jinja)
    }

    /// The message as transformers hands it to a template: as `OpenAI` shapes it, missing fields left out, reasoning also under
    /// `thinking`, and calls' arguments as mappings.
    fn message(&self, message: &Message) -> Json {
        let mut out = Map::new();
        let role = |out: &mut Map<String, Json>, role: &str| out.insert("role".into(), role.into());
        match message {
            Message::System(content) => {
                role(&mut out, "system");
                put_content(&mut out, content);
            }
            Message::Developer(content) => {
                role(
                    &mut out,
                    if self.developer == DeveloperAs::Developer {
                        "developer"
                    } else {
                        "system"
                    },
                );
                put_content(&mut out, content);
            }
            Message::User(content) => {
                role(&mut out, "user");
                put_content(&mut out, content);
            }
            Message::Tool(result) => {
                role(&mut out, "tool");
                put_content(&mut out, &result.content);
                if let Some(id) = &result.call_id {
                    out.insert("tool_call_id".into(), id.clone().into());
                }
            }
            Message::Assistant(turn) => {
                let reasoning = turn.reasoning();
                if let Some(reasoning) = &reasoning {
                    out.insert("thinking".into(), reasoning.clone().into());
                }
                role(&mut out, "assistant");
                if let Some(content) = turn.content() {
                    out.insert("content".into(), content.into());
                }
                let calls: Vec<Json> = turn
                    .calls()
                    .map(|call| {
                        let arguments = match &call.arguments {
                            Arguments::Json(value) => value.clone(),
                            Arguments::Raw(text) => text.clone().into(),
                        };
                        let mut out = Map::new();
                        if let Some(id) = &call.id {
                            out.insert("id".into(), id.clone().into());
                        }
                        out.insert("type".into(), "function".into());
                        out.insert(
                            "function".into(),
                            json!({"name": call.name, "arguments": arguments}),
                        );
                        Json::Object(out)
                    })
                    .collect();
                if !calls.is_empty() {
                    out.insert("tool_calls".into(), calls.into());
                }
                if let Some(reasoning) = reasoning {
                    out.insert("reasoning_content".into(), reasoning.into());
                }
            }
        }
        Json::Object(out)
    }

    /// Encodes a conversation: renders it with and without the generation prompt, and tokenizes it with control tokens allowed and
    /// nothing added, as transformers does. The generation prefix starts where the render without it ends.
    pub fn encode(
        &self,
        tokens: &Tokens,
        conversation: &Conversation,
        settings: &Settings,
    ) -> Result<Encoded> {
        let full = self.render(conversation, settings, true)?;
        let head = self.render(conversation, settings, false)?;
        let ids = tokens
            .encode(&full, Specials::Allowed)
            .map_err(Error::Tokens)?;
        let prefix = match full.strip_prefix(&head) {
            Some(_) => {
                let head_ids = tokens
                    .encode(&head, Specials::Allowed)
                    .map_err(Error::Tokens)?;
                if ids.starts_with(&head_ids) {
                    head_ids.len()
                } else {
                    ids.len()
                }
            }
            None => ids.len(),
        };
        Ok(Encoded { ids, prefix })
    }
}

fn put_content(out: &mut Map<String, Json>, content: &Content) {
    match content {
        Content::None => {}
        Content::Text(text) => {
            out.insert("content".into(), text.clone().into());
        }
        Content::Parts(parts) => {
            let parts = parts
                .iter()
                .map(|crate::Part::Text(text)| json!({"type": "text", "text": text}))
                .collect();
            out.insert("content".into(), Json::Array(parts));
        }
    }
}

fn tool(tool: &crate::Tool) -> Json {
    json!({"type": "function", "function": tool.function})
}

#[expect(clippy::needless_pass_by_value, reason = "used as `map_err(jinja)`")]
fn jinja(error: JinjaError) -> Error {
    Error::Template(error.to_string())
}

/// A template value as JSON, keys in order.
fn to_json(value: &Value) -> Json {
    serde_json::to_value(value).unwrap_or(Json::Null)
}

/// Python's `str()` of a template value.
fn python_str(value: &Value) -> String {
    if let Some(text) = value.as_str() {
        return text.to_owned();
    }
    if value.is_none() {
        return "None".into();
    }
    py_str(&to_json(value))
}

/// transformers' `tojson`: `json.dumps(x, ensure_ascii=False, indent=None)`, marked safe.
#[expect(
    clippy::needless_pass_by_value,
    reason = "a filter's arguments are taken by value"
)]
fn tojson(_state: &State, value: Value, kwargs: Kwargs) -> std::result::Result<Value, JinjaError> {
    let ensure_ascii: Option<bool> = kwargs.get("ensure_ascii")?;
    let indent: Option<usize> = kwargs.get("indent")?;
    for unsupported in ["separators", "sort_keys"] {
        if kwargs.has(unsupported) {
            return Err(JinjaError::new(
                ErrorKind::InvalidOperation,
                format!("tojson's `{unsupported}` isn't rendered"),
            ));
        }
    }
    kwargs.assert_all_used()?;
    Ok(Value::from_safe_string(dumps(
        &to_json(&value),
        ensure_ascii.unwrap_or(false),
        indent,
    )))
}
