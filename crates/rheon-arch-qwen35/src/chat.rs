//! Qwen3.5's chat format: its checkpoint's template, rendered as transformers renders it, and its replies read as transformers'
//! serving fallback for `qwen3_5` reads them (plan 29).

use std::path::Path;

use regex::Regex;
use rheon_chat::{
    Conversation, Defaults, DeveloperAs, Encoded, Error, Format, Grammar, HeaderLimits, Headers,
    Result, Settings, Tagged, Tags, Templated, Tool, ToolChoice, Trim, header_limits, tag,
};
use rheon_tokens::{Specials, Tokens};
use serde_json::{Map, Value};

/// Qwen3.5's format.
#[derive(Debug)]
pub struct Qwen35 {
    templated: Templated,
    tags: Tags,
    defaults: Defaults,
    whitespace: Vec<u32>,
}

/// The format of the checkpoint in `folder`. Its template has no developer role, so a developer message is rendered as a system
/// one; thinking on or off is its `enable_thinking`.
pub fn format(folder: &Path) -> Result<Qwen35> {
    Qwen35::new(
        Templated::from_folder(folder, args, DeveloperAs::System)?,
        Defaults::from_folder(folder)?,
    )
}

impl Qwen35 {
    /// The format of a template and tokenizer, with the checkpoint's choosing defaults and end tokens.
    pub fn new(templated: Templated, defaults: Defaults) -> Result<Self> {
        let tokens = &templated.tokens;
        let tags = Tags {
            think: Some((tag(tokens, "<think>")?, tag(tokens, "</think>")?)),
            call: (tag(tokens, "<tool_call>")?, tag(tokens, "</tool_call>")?),
        };
        let whitespace = Headers::whitespace_ids(tokens);
        Ok(Self {
            templated,
            tags,
            defaults,
            whitespace,
        })
    }

    /// The tokenizer.
    pub const fn tokens(&self) -> &Tokens {
        &self.templated.tokens
    }
}

/// Qwen3.5's template arguments for `settings`.
pub fn args(settings: &Settings) -> Map<String, Value> {
    let mut out = Map::new();
    if let Some(thinking) = settings.thinking {
        out.insert("enable_thinking".into(), thinking.into());
    }
    out
}

impl Format for Qwen35 {
    type Reader<'a> = Tagged<'a, Calls>;
    type Limits = HeaderLimits;

    fn holds(&self, _choice: &ToolChoice, _parallel: bool) -> bool {
        true
    }

    /// A name's header: `\\n<function=NAME>\\n` after the opener, as the template's text is tokenized whole.
    fn limits(
        &self,
        encoded: &Encoded,
        choice: &ToolChoice,
        tools: &[Tool],
        parallel: bool,
    ) -> Result<Option<HeaderLimits>> {
        let encode = |text: &str| {
            self.tokens()
                .encode(text, Specials::Allowed)
                .map_err(Error::Tokens)
        };
        header_limits(
            &self.tags,
            &self.defaults.ends,
            &self.whitespace,
            &encoded.ids,
            (choice, tools, parallel),
            |name| Ok(vec![encode(&format!("\\n<function={name}>\\n"))?]),
        )
    }

    fn defaults(&self) -> &Defaults {
        &self.defaults
    }

    fn encode(&self, conversation: &Conversation, settings: &Settings) -> Result<Encoded> {
        self.templated.encode(conversation, settings)
    }

    fn reply<'a>(&'a self, encoded: &Encoded, tools: &'a [Tool]) -> Result<Self::Reader<'a>> {
        // transformers' fallback strips each region's edges.
        let trim = Trim {
            reasoning: true,
            content: true,
        };
        Ok(Tagged::new(
            self.tokens(),
            self.tags.clone(),
            Calls::new(),
            trim,
            tools,
            &encoded.ids,
        ))
    }
}

/// Qwen3.5's calls, read as transformers' fallback reads them: `<function=NAME>` then `<parameter=KEY>` blocks, each value's
/// surrounding whitespace dropped, converted by the tool's schema where it has one.
#[derive(Debug)]
pub struct Calls {
    head: Regex,
    parameter: Regex,
}

impl Calls {
    fn new() -> Self {
        Self {
            head: Regex::new(r"(?s)\A\s*<function=([^>\n]+)>(.*?)</function>\s*\z")
                .unwrap_or_else(|_| unreachable!()),
            parameter: Regex::new(r"(?s)<parameter=([^>\n]+)>\s*(.*?)\s*</parameter>")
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
        let head = self
            .head
            .captures(&text)
            .ok_or("not `<function=NAME>…</function>`")?;
        let parameters = self
            .parameter
            .captures_iter(&head[2])
            .map(|p| (p[1].to_owned(), p[2].to_owned()))
            .collect();
        Ok((head[1].to_owned(), parameters))
    }

    fn convert(&self, raw: &str, schema: Option<&Value>) -> std::result::Result<Value, String> {
        Ok(schema.map_or_else(
            || Value::String(raw.to_owned()),
            |schema| coerce(raw, &types(schema)),
        ))
    }
}

/// The types a schema declares: `type`, its list, and `anyOf` and `oneOf` choices; `nullable` adds `null`.
fn types(schema: &Value) -> Vec<String> {
    let mut out: Vec<String> = match schema.get("type") {
        Some(Value::String(name)) => vec![name.clone()],
        Some(Value::Array(names)) => names
            .iter()
            .filter_map(Value::as_str)
            .map(str::to_owned)
            .collect(),
        _ => Vec::new(),
    };
    for union in ["anyOf", "oneOf"] {
        for choice in schema
            .get(union)
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            out.extend(types(choice));
        }
    }
    if schema.get("nullable") == Some(&Value::Bool(true)) && !out.iter().any(|t| t == "null") {
        out.push("null".into());
    }
    out
}

/// transformers' `_coerce`: the first declared type the text reads as; else the text.
fn coerce(raw: &str, types: &[String]) -> Value {
    for name in types {
        match name.as_str() {
            "integer" => {
                if let Ok(i) = raw.trim().parse::<i64>() {
                    return i.into();
                }
                if let Ok(x) = python_float(raw)
                    && x.fract() == 0.0
                    && x.is_finite()
                {
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "a whole number in range, as Python's int(float)"
                    )]
                    return Value::from(x as i64);
                }
            }
            "number" => {
                if let Ok(x) = python_float(raw)
                    && x.is_finite()
                {
                    if x.fract() == 0.0 && !raw.contains('.') {
                        #[expect(
                            clippy::cast_possible_truncation,
                            reason = "a whole number, as Python's int(float)"
                        )]
                        return Value::from(x as i64);
                    }
                    if let Some(number) = serde_json::Number::from_f64(x) {
                        return Value::Number(number);
                    }
                }
            }
            "boolean" => match raw.trim().to_lowercase().as_str() {
                "true" | "1" => return true.into(),
                "false" | "0" => return false.into(),
                _ => {}
            },
            "null" if matches!(raw.trim(), "null" | "None") => return Value::Null,
            "object" | "array" => {
                if let Ok(value) = serde_json::from_str::<Value>(raw)
                    && ((name == "object" && value.is_object())
                        || (name == "array" && value.is_array()))
                {
                    return value;
                }
            }
            _ => {}
        }
    }
    Value::String(raw.to_owned())
}

/// Python's `float(text)`: surrounding whitespace allowed, as are `inf` and `nan`.
fn python_float(raw: &str) -> std::result::Result<f64, std::num::ParseFloatError> {
    raw.trim().parse::<f64>()
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn values_coerce_as_transformers_coerces_them() {
        let names = |names: &[&str]| names.iter().map(|&n| n.to_owned()).collect::<Vec<_>>();
        assert_eq!(coerce("3", &names(&["integer"])), json!(3));
        assert_eq!(coerce("3.0", &names(&["integer"])), json!(3));
        assert_eq!(coerce("3.5", &names(&["integer"])), json!("3.5"));
        assert_eq!(coerce("2", &names(&["number"])), json!(2));
        assert_eq!(coerce("2.0", &names(&["number"])), json!(2.0));
        assert_eq!(coerce("True", &names(&["boolean"])), json!(true));
        assert_eq!(coerce("0", &names(&["boolean"])), json!(false));
        assert_eq!(coerce("None", &names(&["null"])), json!(null));
        assert_eq!(coerce("[1]", &names(&["object", "array"])), json!([1]));
        assert_eq!(coerce("x", &names(&["string"])), json!("x"));
        assert_eq!(
            types(&json!({"anyOf": [{"type": "integer"}], "nullable": true})),
            ["integer", "null"]
        );
    }
}
