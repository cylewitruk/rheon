//! A checkpoint's Jinja chat template, rendered as transformers renders it, then tokenized as transformers tokenizes it.
//!
//! transformers' environment is an immutable sandbox with `trim_blocks`, `lstrip_blocks` and loop controls; its own `tojson`
//! (Python's `json.dumps`, no HTML escaping), `raise_exception`, `strftime_now`, `dict` and a restricted `namespace`; Python's
//! string and mapping methods and `str()` of values; the `generation` tag renders its body unchanged, as at inference.

use jiff::{
    Zoned,
    fmt::strtime::{BrokenDownTime, Config},
};
use minijinja::{
    Environment, Error as JinjaError, ErrorKind, State, UndefinedBehavior, Value,
    syntax::SyntaxConfig, value::Kwargs,
};
use rheon_tokens::{Specials, Tokens};
use serde_json::{Map, Value as Json, json};

use crate::{
    Arguments, Content, Conversation, Encoded, Error, Message, Result, Settings,
    json::{Dumps, dumps_with, py_str},
};

/// The template could not be compiled or rendered.
#[derive(Debug, thiserror::Error)]
pub enum TemplateError {
    /// A generation tag never closes.
    #[error("a tag that does not end")]
    Unclosed,
    /// Jinja rejected the syntax or source.
    #[error("loading: {0}")]
    Load(#[source] JinjaError),
    /// Evaluation failed, possibly with a template-supplied diagnostic.
    #[error("rendering: {0}")]
    Render(#[source] JinjaError),
}

/// How a family's [`Settings`] become its template's arguments.
pub type Args = fn(&Settings) -> Result<Map<String, Json>>;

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

impl Template {
    /// Loads `source`, with the special tokens transformers passes to it (its tokenizer's `special_tokens_map`), how settings
    /// become its arguments, and how it sees a developer message.
    pub fn new(
        source: &str,
        special: Map<String, Json>,
        args: Args,
        developer: DeveloperAs,
    ) -> Result<Self> {
        let mut env = Environment::new();
        env.set_syntax(
            SyntaxConfig::builder()
                .trim_blocks(true)
                .lstrip_blocks(true)
                .build()
                .map_err(TemplateError::Load)?,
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
        env.add_function("strftime_now", |format: String| strftime_now(&format));
        env.add_template_owned("chat", generation_tags(source)?)
            .map_err(TemplateError::Load)?;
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
        context.extend((self.args)(settings)?);
        context.extend(settings.template_args.clone());
        context.insert("messages".into(), Json::Array(messages));
        context.insert("tools".into(), tools.map_or(Json::Null, Json::Array));
        context.insert("documents".into(), Json::Null);
        context.insert("add_generation_prompt".into(), Json::Bool(generation));
        let template = self.env.get_template("chat").map_err(TemplateError::Load)?;
        template
            .render(Value::from(minijinja::value::Serde(&context)))
            .map_err(|source| TemplateError::Render(source).into())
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

/// transformers' `tojson`: `json.dumps(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False)` by default, marked safe.
#[expect(
    clippy::needless_pass_by_value,
    reason = "a filter's arguments are taken by value"
)]
fn tojson(_state: &State, value: Value, kwargs: Kwargs) -> std::result::Result<Value, JinjaError> {
    let separators: Option<Vec<String>> = kwargs.get("separators")?;
    let separators = match separators.as_deref() {
        None => None,
        Some([item, key]) => Some((item.clone(), key.clone())),
        Some(_) => {
            return Err(JinjaError::new(
                ErrorKind::InvalidOperation,
                "tojson's `separators` are a pair",
            ));
        }
    };
    let options = Dumps {
        ensure_ascii: kwargs.get::<Option<bool>>("ensure_ascii")?.unwrap_or(false),
        indent: kwargs.get("indent")?,
        separators,
        sort_keys: kwargs.get::<Option<bool>>("sort_keys")?.unwrap_or(false),
    };
    kwargs.assert_all_used()?;
    Ok(Value::from_safe_string(dumps_with(
        &to_json(&value),
        &options,
    )))
}

/// transformers' `generation` tag, which renders its body unchanged at inference in a scope of its own: each `{% generation %}` and
/// `{% endgeneration %}` statement written as `with` and `endwith`, its whitespace control kept. Only statements are rewritten:
/// comments, `raw` blocks, and strings inside tags, are left as they are. A tag that doesn't end is an error.
fn generation_tags(source: &str) -> Result<String> {
    let bytes = source.as_bytes();
    let mut out = String::with_capacity(source.len());
    let mut copied = 0;
    let mut at = 0;
    while at + 1 < bytes.len() {
        let close: &[u8] = match &bytes[at..at + 2] {
            b"{#" => b"#}",
            b"{%" => b"%}",
            b"{{" => b"}}",
            _ => {
                at += 1;
                continue;
            }
        };
        let end = tag_end(bytes, at + 2, close).ok_or(TemplateError::Unclosed)?;
        // Delimiters are ASCII, so these are character boundaries.
        let tag = &source[at..end];
        let mut next = end;
        if close == b"%}" {
            // At most one control character an edge: `{%++` stays as written, for minijinja to refuse as Jinja does.
            let body = &tag[2..tag.len() - 2];
            let body = body.strip_prefix(['-', '+']).unwrap_or(body);
            let inner = body.strip_suffix(['-', '+']).unwrap_or(body).trim();
            let edge = |c: Option<u8>| match c {
                Some(c @ (b'-' | b'+')) => char::from(c).to_string(),
                _ => String::new(),
            };
            let (left, right) = (
                edge(tag.as_bytes().get(2).copied()),
                edge(tag.as_bytes().get(tag.len() - 3).copied()),
            );
            let control = |name: &str| format!("{{%{left} {name} {right}%}}");
            let replaced = match inner {
                "generation" => Some(control("with")),
                "endgeneration" => Some(control("endwith")),
                // A raw block runs, unread, to its `endraw` statement.
                "raw" => {
                    next = raw_end(source, end).ok_or(TemplateError::Unclosed)?;
                    None
                }
                _ => None,
            };
            if let Some(replaced) = replaced {
                out.push_str(&source[copied..at]);
                out.push_str(&replaced);
                copied = end;
            }
        }
        at = next;
    }
    out.push_str(&source[copied..]);
    Ok(out)
}

/// Where a tag whose body starts at `start` ends, just past `close`, with strings inside expressions and statements skipped.
fn tag_end(bytes: &[u8], start: usize, close: &[u8]) -> Option<usize> {
    let code = close != b"#}";
    let (mut at, mut quote, mut depth) = (start, None, 0_usize);
    while at < bytes.len() {
        match (quote, bytes[at]) {
            (Some(_), b'\\') => at += 1,
            (Some(q), c) if c == q => quote = None,
            (None, q @ (b'"' | b'\'')) if code => quote = Some(q),
            // A closer inside brackets (a mapping's `}}`) doesn't end the tag.
            (None, _) if depth == 0 && bytes[at..].starts_with(close) => {
                return Some(at + close.len());
            }
            (None, b'(' | b'[' | b'{') if code => depth += 1,
            (None, b')' | b']' | b'}') if code => depth = depth.saturating_sub(1),
            _ => {}
        }
        at += 1;
    }
    None
}

/// Where the `endraw` statement that closes a raw block starting at `from` ends, searching the raw text directly.
fn raw_end(source: &str, from: usize) -> Option<usize> {
    let mut at = from;
    while let Some(found) = source[at..].find("{%") {
        let start = at + found;
        let inner = &source[start + 2..];
        let inner = inner.strip_prefix(['-', '+']).unwrap_or(inner);
        if let Some(after) = inner.trim_start().strip_prefix("endraw") {
            let after = after.trim_start();
            let after = after.strip_prefix(['-', '+']).unwrap_or(after);
            if after.starts_with("%}") {
                return Some(source.len() - after.len() + 2);
            }
        }
        at = start + 2;
    }
    None
}

/// transformers' `strftime_now`: `datetime.now().strftime(format)`, a local time without a zone, so `%z`, `%:z` and `%Z` give
/// nothing and `%s` the seconds since the epoch. A directive it can't print is written as it is (jiff's lenient formatting; what
/// Python writes depends on its C library); a failure to print is an error of the template.
fn strftime_now(format: &str) -> std::result::Result<String, JinjaError> {
    let now = Zoned::now();
    let mut naive = String::new();
    let mut chars = format.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '%' {
            match chars.next() {
                Some('z' | 'Z') => {}
                Some(':') if chars.peek() == Some(&'z') => {
                    chars.next();
                }
                // Seconds since the epoch, which a time without a zone can't give.
                Some('s') => naive.push_str(&now.timestamp().as_second().to_string()),
                Some(next) => {
                    naive.push('%');
                    naive.push(next);
                }
                None => naive.push('%'),
            }
        } else {
            naive.push(c);
        }
    }
    let lenient = Config::new().lenient(true);
    BrokenDownTime::from(now.datetime())
        .to_string_with_config(&lenient, &naive)
        .map_err(|e| {
            JinjaError::new(
                ErrorKind::InvalidOperation,
                format!("strftime_now({format:?})"),
            )
            .with_source(e)
        })
}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use super::*;

    fn render(source: &str) -> String {
        let template =
            Template::new(source, Map::new(), |_| Ok(Map::new()), DeveloperAs::System).unwrap();
        template
            .render(&Conversation::default(), &Settings::default(), false)
            .unwrap()
    }

    #[test]
    fn directives_that_cant_be_printed_are_written_as_they_are_and_the_template_renders_on() {
        let source = "{{ strftime_now(format) }}";
        let template =
            Template::new(source, Map::new(), |_| Ok(Map::new()), DeveloperAs::System).unwrap();
        let rendering = |format: &str| {
            let mut settings = Settings::default();
            settings
                .template_args
                .insert("format".into(), json!(format));
            template.render(&Conversation::default(), &settings, false)
        };

        // Unknown directives, one cut short, and one that needs a zone the time hasn't.
        for (format, written) in [("%J", "%J"), ("[%Q]", "[%Q]"), ("%", "%")] {
            assert_eq!(rendering(format).unwrap(), written, "{format}");
        }
        let cut = rendering("%Y-%").unwrap();
        assert!(cut.len() == 6 && cut.ends_with("-%"), "{cut}");
        assert_eq!(rendering("%Y").unwrap().len(), 4);
        let before = Zoned::now().timestamp().as_second();
        let seconds: i64 = rendering("%s").unwrap().parse().unwrap();
        let after = Zoned::now().timestamp().as_second();
        assert!((before..=after).contains(&seconds), "{seconds}");
    }

    #[test]
    fn transformers_filters_and_tags_render_as_python() {
        assert_eq!(
            render(r#"{{ {"b": 1, "a": "<é>"} | tojson }}"#),
            r#"{"b": 1, "a": "<é>"}"#
        );
        assert_eq!(
            render(r#"{{ {"b": 1, "a": 2} | tojson(sort_keys=true, separators=(",", ":")) }}"#),
            r#"{"a":2,"b":1}"#
        );
        assert_eq!(
            render(r#"{{ {"a": [1, 2]} | tojson(indent=2) }}"#),
            "{\n  \"a\": [\n    1,\n    2\n  ]\n}"
        );
        assert_eq!(
            render(r#"{{ [true, none, 1.0, "it's"] }}"#),
            r#"[True, None, 1.0, "it's"]"#
        );
        assert_eq!(
            render("{{ true | string }} {{ 1e-05 | string }}"),
            "True 1e-05"
        );
        assert_eq!(render("a{%- generation -%} b {%- endgeneration %}c"), "abc");
        assert_eq!(render("{% generation %}x{% endgeneration %}"), "x");
        assert_eq!(render("{{ undefined_name }}|{{ none }}"), "|None");
        assert_eq!(
            render("{% if strftime_now('%Y') | length == 4 %}year{% endif %}"),
            "year"
        );
        // A comment naming a function is no use of it.
        assert_eq!(render("{# strftime_now #}ok"), "ok");
        assert_eq!(strftime_now("[%z%:z%Z]").unwrap(), "[]");
        assert_eq!(strftime_now("%%z %%:z").unwrap(), "%z %:z");
        assert_eq!(strftime_now("100%%").unwrap(), "100%");
        assert_eq!(
            render("{% raw %}{% generation %}{% endraw %}"),
            "{% generation %}"
        );
        // Only statements are rewritten: not a quoted string, a comment, or raw text holding an opener.
        assert_eq!(render(r#"{{ "{% generation %}" }}"#), "{% generation %}");
        assert_eq!(render("{# café {% generation %} #}x"), "x");
        assert_eq!(
            render("{% raw %}{%{% endraw %}{% generation %}x{% endgeneration %}"),
            "{%x"
        );
        assert_eq!(
            render("{{ [{'a': {'b': 1}}, '{% generation %}'][-1] }}"),
            "{% generation %}"
        );
        assert_eq!(
            render("{% raw %}x{% endraw +%} {%+ generation +%}y{% endgeneration %}"),
            "x y"
        );
        let doubled = Template::new(
            "{%++ generation %}x{% endgeneration %}",
            Map::new(),
            |_| Ok(Map::new()),
            DeveloperAs::System,
        );
        assert_matches!(doubled, Err(Error::Template(_)));
        // A generation block is a scope of its own, as transformers' call block is.
        assert_eq!(
            render("{% set v = 1 %}{% generation %}{% set v = 2 %}{% endgeneration %}{{ v }}"),
            "1"
        );
        // A tag that doesn't end is an error, not a panic.
        let unended = Template::new(
            "text {%",
            Map::new(),
            |_| Ok(Map::new()),
            DeveloperAs::System,
        );
        assert_matches!(unended, Err(Error::Template(TemplateError::Unclosed)));
    }
}
