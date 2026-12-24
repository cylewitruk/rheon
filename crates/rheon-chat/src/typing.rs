//! Reading an argument's text as a typed value: the rules a [`Grammar`](crate::Grammar) converts by.

use std::{num::ParseFloatError, sync::LazyLock};

use regex::Regex;
use serde::de::IgnoredAny;
use serde_json::{Number, Value};

/// A JSON value that cannot be represented without changing it.
#[derive(Debug, thiserror::Error)]
pub enum ArgumentError {
    /// Whole number outside the integer range supported by JSON values.
    #[error("{0} is a whole number past what JSON numbers here hold")]
    Integer(String),
    /// The input is JSON but cannot be read into a value.
    #[error("unrepresentable JSON value: {0}")]
    Json(#[source] serde_json::Error),
}

/// A rule that reads an argument's raw text as a value, given its schema if the tool offers one; `Err` keeps the raw text, saying
/// why.
pub trait Typing {
    /// The rule's failure when an argument cannot be represented.
    type Error: std::error::Error;

    /// `raw` as a value.
    fn value(&self, raw: &str, schema: Option<&Value>) -> Result<Value, Self::Error>;
}

/// By the schema, as transformers' `_coerce` reads a value: the first type the schema declares that the text reads as, else the
/// text; the text without a schema. A whole number past what JSON numbers here hold is refused.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BySchema;

impl Typing for BySchema {
    type Error = ArgumentError;

    fn value(&self, raw: &str, schema: Option<&Value>) -> Result<Value, Self::Error> {
        schema.map_or_else(
            || Ok(Value::String(raw.to_owned())),
            |schema| coerce(raw, &types(schema)),
        )
    }
}

/// JSON if the text reads as JSON, else the text, as a template that writes text as it is and anything else as JSON is read back.
/// JSON with a number past what JSON numbers here hold is refused.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct JsonOrText {
    /// Whether a schema whose `type` is `"string"` keeps the text as it is.
    pub text_if_string: bool,
}

impl Typing for JsonOrText {
    type Error = ArgumentError;

    fn value(&self, raw: &str, schema: Option<&Value>) -> Result<Value, Self::Error> {
        let string =
            || schema.and_then(|s| s.get("type")).and_then(Value::as_str) == Some("string");
        if self.text_if_string && string() {
            return Ok(Value::String(raw.to_owned()));
        }
        json(raw).unwrap_or_else(|| Ok(Value::String(raw.to_owned())))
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

/// Why a whole number written as `digits` is refused.
fn too_large(digits: &str) -> ArgumentError {
    ArgumentError::Integer(digits.to_owned())
}

/// `raw` as JSON, if it is JSON; `Err` if it holds what a value here can't, such as a number past a float's range or a whole one
/// that would be rounded to a float. Every number written counts, also one that a later duplicate key replaces.
fn json(raw: &str) -> Option<Result<Value, ArgumentError>> {
    /// A string, or a number, in JSON.
    static TOKEN: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r#""(?:[^"\\]|\\.)*"|-?[0-9][0-9.eE+-]*"#).unwrap_or_else(|_| unreachable!())
    });
    let read = serde_json::from_str(raw);
    // Some JSON, such as a number past a float's range, fails only as a value.
    if read.is_err() && serde_json::from_str::<IgnoredAny>(raw).is_err() {
        return None;
    }
    let rounded = (TOKEN.find_iter(raw).map(|token| token.as_str())).find(|token| {
        is_whole(token) && token.parse::<i64>().is_err() && token.parse::<u64>().is_err()
    });
    Some(match rounded {
        Some(digits) => Err(too_large(digits)),
        None => read.map_err(ArgumentError::Json),
    })
}

/// Whether `text` is digits alone, after a sign or none.
fn is_whole(text: &str) -> bool {
    let digits = text.strip_prefix(['-', '+']).unwrap_or(text);
    !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit())
}

/// transformers' `_coerce`: the first declared type the text reads as; else the text.
fn coerce(raw: &str, types: &[String]) -> Result<Value, ArgumentError> {
    for name in types {
        match name.as_str() {
            "integer" => {
                let text = raw.trim();
                if let Ok(i) = text.parse::<i64>() {
                    return Ok(i.into());
                }
                if let Ok(u) = text.parse::<u64>() {
                    return Ok(u.into());
                }
                if is_whole(text) {
                    return Err(too_large(text));
                }
                if let Ok(x) = python_float(raw)
                    && x.fract() == 0.0
                    && x.is_finite()
                {
                    return whole(x).ok_or_else(|| too_large(raw));
                }
            }
            "number" => {
                if let Ok(x) = python_float(raw)
                    && x.is_finite()
                {
                    // Python's `int(float(raw))` for a whole number written without a point, so precision past 2^53 is lost as
                    // there.
                    if x.fract() == 0.0 && !raw.contains('.') {
                        return whole(x).ok_or_else(|| too_large(raw));
                    }
                    if let Some(number) = Number::from_f64(x) {
                        return Ok(Value::Number(number));
                    }
                }
            }
            "boolean" => match raw.trim().to_lowercase().as_str() {
                "true" | "1" => return Ok(true.into()),
                "false" | "0" => return Ok(false.into()),
                _ => {}
            },
            "null" if matches!(raw.trim(), "null" | "None") => return Ok(Value::Null),
            "object" | "array" => {
                let opener = if name == "object" { '{' } else { '[' };
                if raw.trim_start().starts_with(opener)
                    && let Some(read) = json(raw)
                {
                    return read;
                }
            }
            _ => {}
        }
    }
    Ok(Value::String(raw.to_owned()))
}

/// A whole `f64` as an integer, if one of JSON's here holds it.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "checked to be in range"
)]
fn whole(x: f64) -> Option<Value> {
    if x >= i64::MIN as f64 && x < i64::MAX as f64 {
        Some(Value::from(x as i64))
    } else if x >= 0.0 && x < u64::MAX as f64 {
        Some(Value::from(x as u64))
    } else {
        None
    }
}

/// Python's `float(text)`: surrounding whitespace allowed, as are `inf` and `nan`.
fn python_float(raw: &str) -> Result<f64, ParseFloatError> {
    raw.trim().parse::<f64>()
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn a_schemas_types_are_its_own_then_its_choices_then_null() {
        let schema = json!({
            "type": "string",
            "anyOf": [{"type": "integer"}],
            "oneOf": [{"type": ["boolean", "number"]}],
            "nullable": true
        });
        assert_eq!(
            types(&schema),
            ["string", "integer", "boolean", "number", "null"]
        );
        assert_eq!(
            types(&json!({"anyOf": [{"type": "integer"}], "nullable": true})),
            ["integer", "null"]
        );
    }
}
