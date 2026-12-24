//! GLM-5.3-Flash's chat format: its checkpoint's template, rendered as transformers renders it, and its replies read back as the
//! template writes them, since neither the checkpoint nor transformers has a parser.

use std::path::Path;

use rheon_chat::{
    ArgumentError, Conversation, Defaults, DeveloperAs, Encoded, Error, Fallback, Format, Grammar,
    HeaderLimits, Headers, JsonOrText, RawCall, Result, Settings, Tagged, Tags, Templated, Tool,
    ToolChoice, Trim, Typing as _, Unsupported, header_limits, tag,
};
use rheon_tokens::{Specials, Tokens};
use serde_json::{Map, Value};

/// GLM-5.3-Flash's format.
#[derive(Debug)]
pub struct Glm5 {
    templated: Templated,
    tags: Tags,
    calls: Calls,
    defaults: Defaults,
    whitespace: Vec<u32>,
}

/// The format of the checkpoint in `folder`, its end tokens `ends` after `generation_config.json`'s. Its template's arguments are `reasoning_effort` and `clear_thinking` (earlier turns'
/// reasoning dropped); it renders no developer message, so one is rendered as a system message.
pub fn format(folder: &Path, ends: Fallback<'_>) -> Result<Glm5> {
    Glm5::new(
        Templated::from_folder(folder, args, DeveloperAs::System)?,
        Defaults::from_folder(folder, ends)?,
    )
}

impl Glm5 {
    /// The format of a template and tokenizer, with the checkpoint's choosing defaults and end tokens.
    pub fn new(templated: Templated, defaults: Defaults) -> Result<Self> {
        let tokens = &templated.tokens;
        let tags = Tags {
            think: Some((tag(tokens, "<think>")?, tag(tokens, "</think>")?)),
            call: (tag(tokens, "<tool_call>")?, tag(tokens, "</tool_call>")?),
        };
        let calls = Calls {
            key: (tag(tokens, "<arg_key>")?, tag(tokens, "</arg_key>")?),
            value: (tag(tokens, "<arg_value>")?, tag(tokens, "</arg_value>")?),
        };
        let whitespace = Headers::whitespace_ids(tokens);
        Ok(Self {
            templated,
            tags,
            calls,
            defaults,
            whitespace,
        })
    }
}

/// GLM-5.3-Flash's template arguments for `settings`. It always thinks, at an effort of `low`, `high` or `max`: thinking turned off
/// or another effort is refused, where its template would think at `max`.
pub fn args(settings: &Settings) -> rheon_chat::Result<Map<String, Value>> {
    if settings.thinking == Some(false) {
        return Err(Unsupported::Thinking.into());
    }
    if let Some(effort) =
        (settings.reasoning_effort.as_deref()).filter(|e| !["low", "high", "max"].contains(e))
    {
        return Err(Unsupported::Level(effort.to_owned()).into());
    }
    let mut out = Map::new();
    if let Some(effort) = &settings.reasoning_effort {
        out.insert("reasoning_effort".into(), effort.clone().into());
    }
    if let Some(keep) = settings.keep_reasoning {
        out.insert("clear_thinking".into(), (!keep).into());
    }
    Ok(out)
}

impl Format for Glm5 {
    type Reader<'a> = Tagged<'a, Calls>;
    type Limits = HeaderLimits;

    fn holds(&self, _choice: &ToolChoice, _parallel: bool) -> bool {
        true
    }

    /// A name's header: its ids right after the opener, then `<arg_key>` or `</tool_call>`.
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
            self.defaults.end_ids(),
            &self.whitespace,
            &encoded.ids,
            (choice, tools, parallel),
            |name| {
                let ids = encode(name)?;
                let mut key = ids.clone();
                key.push(self.calls.key.0);
                let mut closed = ids;
                closed.push(self.tags.call.1);
                Ok(vec![key, closed])
            },
        )
    }

    fn defaults(&self) -> &Defaults {
        &self.defaults
    }

    fn tokens(&self) -> &Tokens {
        &self.templated.tokens
    }

    fn encode(&self, conversation: &Conversation, settings: &Settings) -> Result<Encoded> {
        self.templated.encode(conversation, settings)
    }

    fn reply<'a>(&'a self, encoded: &Encoded, tools: &'a [Tool]) -> Result<Self::Reader<'a>> {
        // The template writes reasoning as it is and content stripped.
        let trim = Trim {
            reasoning: false,
            content: true,
        };
        Ok(Tagged::new(
            self.tokens(),
            self.tags.clone(),
            self.calls.clone(),
            trim,
            tools,
            &encoded.ids,
        ))
    }
}

/// GLM's calls as its template writes them: `NAME<arg_key>K</arg_key><arg_value>V</arg_value>…`, the tags recognised by id.
#[derive(Clone, Debug)]
pub struct Calls {
    key: (u32, u32),
    value: (u32, u32),
}

/// A malformed tool call in the tagged argument grammar.
#[derive(Debug, thiserror::Error)]
pub enum CallError {
    /// A call without a name.
    #[error("a call without a name")]
    NoName,
    /// Text outside `<arg_key>`/`<arg_value>` pairs.
    #[error("text outside `<arg_key>`/`<arg_value>` pairs")]
    Outside,
    /// An `<arg_key>` without its end.
    #[error("an `<arg_key>` without its end")]
    KeyEnd,
    /// A key without a value.
    #[error("a key without a value")]
    NoValue,
    /// Text between a key and its value.
    #[error("text between a key and its value")]
    Separator,
    /// An `<arg_value>` without its end.
    #[error("an `<arg_value>` without its end")]
    ValueEnd,
}

impl Grammar for Calls {
    type ParseError = CallError;
    type ValueError = ArgumentError;

    fn parse(
        &self,
        tokens: &Tokens,
        ids: &[u32],
    ) -> std::result::Result<RawCall, Self::ParseError> {
        let (key_open, key_close) = self.key;
        let (value_open, value_close) = self.value;
        let first = ids
            .iter()
            .position(|&id| id == key_open)
            .unwrap_or(ids.len());
        let name = tokens.decode(&ids[..first]).trim().to_owned();
        if name.is_empty() {
            return Err(CallError::NoName);
        }
        let mut arguments = Vec::new();
        let mut rest = &ids[first..];
        while !rest.is_empty() {
            // Between pairs, only whitespace.
            let open = rest
                .iter()
                .position(|&id| id == key_open)
                .unwrap_or(rest.len());
            if !tokens.decode(&rest[..open]).trim().is_empty() || open == rest.len() {
                return Err(CallError::Outside);
            }
            let after = &rest[open + 1..];
            let close = after
                .iter()
                .position(|&id| id == key_close)
                .ok_or(CallError::KeyEnd)?;
            let key = tokens.decode(&after[..close]);
            let after = &after[close + 1..];
            let value_at = after
                .iter()
                .position(|&id| id == value_open)
                .ok_or(CallError::NoValue)?;
            if !tokens.decode(&after[..value_at]).trim().is_empty() {
                return Err(CallError::Separator);
            }
            let after = &after[value_at + 1..];
            let end = after
                .iter()
                .position(|&id| id == value_close)
                .ok_or(CallError::ValueEnd)?;
            arguments.push((key, tokens.decode(&after[..end])));
            rest = &after[end + 1..];
            if tokens.decode(rest).trim().is_empty() {
                break;
            }
        }
        Ok((name, arguments))
    }

    /// With a schema type of string, the raw text; otherwise JSON if the text is JSON, else the raw text: the template writes text
    /// as it is and anything else as JSON.
    fn convert(
        &self,
        raw: &str,
        schema: Option<&Value>,
    ) -> std::result::Result<Value, Self::ValueError> {
        let typing = JsonOrText {
            text_if_string: true,
        };
        typing.value(raw, schema)
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn a_whole_number_too_large_to_hold_is_text_or_refused() {
        let calls = Calls {
            key: (0, 1),
            value: (2, 3),
        };
        let (number, string) = ("99999999999999999999", json!({"type": "string"}));
        assert_eq!(calls.convert(number, Some(&string)).unwrap(), json!(number));
        for schema in [None, Some(&json!({"type": "integer"}))] {
            assert!(calls.convert(number, schema).is_err());
        }
    }
}
