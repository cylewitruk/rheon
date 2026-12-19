//! Reading an argument's text as a typed value: the rules a [`Grammar`](crate::Grammar) converts by.

use std::num::ParseFloatError;

use serde_json::{Number, Value};

/// A rule that reads an argument's raw text as a value, given its schema if the tool offers one; `Err` keeps the raw text, saying
/// why.
pub trait Typing {
    /// `raw` as a value.
    fn value(&self, raw: &str, schema: Option<&Value>) -> Result<Value, String>;
}

/// By the schema, as transformers' `_coerce` reads a value: the first type the schema declares that the text reads as, else the
/// text; the text without a schema. A whole number past what JSON numbers here hold is refused.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BySchema;

impl Typing for BySchema {
    fn value(&self, raw: &str, schema: Option<&Value>) -> Result<Value, String> {
        schema.map_or_else(
            || Ok(Value::String(raw.to_owned())),
            |schema| coerce(raw, &types(schema)),
        )
    }
}

/// JSON if the text reads as JSON, else the text, as a template that writes text as it is and anything else as JSON is read back.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct JsonOrText {
    /// Whether a schema whose `type` is `"string"` keeps the text as it is.
    pub text_if_string: bool,
}

impl Typing for JsonOrText {
    fn value(&self, raw: &str, schema: Option<&Value>) -> Result<Value, String> {
        let string =
            || schema.and_then(|s| s.get("type")).and_then(Value::as_str) == Some("string");
        if self.text_if_string && string() {
            return Ok(Value::String(raw.to_owned()));
        }
        Ok(serde_json::from_str(raw).unwrap_or_else(|_| Value::String(raw.to_owned())))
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
fn coerce(raw: &str, types: &[String]) -> Result<Value, String> {
    let too_large = || format!("{raw} is a whole number past what JSON numbers here hold");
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
                if text
                    .bytes()
                    .all(|b| b.is_ascii_digit() || b == b'-' || b == b'+')
                    && !text.is_empty()
                {
                    return Err(too_large());
                }
                if let Ok(x) = python_float(raw)
                    && x.fract() == 0.0
                    && x.is_finite()
                {
                    return whole(x).ok_or_else(too_large);
                }
            }
            "number" => {
                if let Ok(x) = python_float(raw)
                    && x.is_finite()
                {
                    // Python's `int(float(raw))` for a whole number written without a point, so precision past 2^53 is lost as
                    // there.
                    if x.fract() == 0.0 && !raw.contains('.') {
                        return whole(x).ok_or_else(too_large);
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
                if let Ok(value) = serde_json::from_str::<Value>(raw)
                    && ((name == "object" && value.is_object())
                        || (name == "array" && value.is_array()))
                {
                    return Ok(value);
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
