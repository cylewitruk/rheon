//! Reading a request body's fields, each refusal naming its field.

use rheon_chat::Choosing;
use serde_json::{Map, Value};

use crate::ApiError;

/// A request body's fields: null is as if absent.
pub struct Fields<'a>(pub &'a Map<String, Value>);

impl<'a> Fields<'a> {
    pub fn get(&self, key: &str) -> Option<&'a Value> {
        self.0.get(key).filter(|value| !value.is_null())
    }

    pub fn bool(&self, key: &str) -> Result<Option<bool>, ApiError> {
        self.get(key)
            .map(|value| value.as_bool().ok_or_else(|| not(key, "a boolean")))
            .transpose()
    }

    pub fn str(&self, key: &str) -> Result<Option<&'a str>, ApiError> {
        self.get(key)
            .map(|value| value.as_str().ok_or_else(|| not(key, "a string")))
            .transpose()
    }

    pub fn uint(&self, key: &str) -> Result<Option<u64>, ApiError> {
        self.get(key)
            .map(|value| {
                value
                    .as_u64()
                    .ok_or_else(|| not(key, "a non-negative integer"))
            })
            .transpose()
    }

    /// A number within `low..=high`, checked before it is rounded to `f32`.
    pub fn number(&self, key: &str, low: f64, high: f64) -> Result<Option<f32>, ApiError> {
        self.get(key)
            .map(|value| {
                let number = value.as_f64().filter(|x| (low..=high).contains(x));
                #[expect(clippy::cast_possible_truncation, reason = "sampling settings in f32")]
                number
                    .map(|x| x as f32)
                    .ok_or_else(|| not(key, &format!("a number from {low} to {high}")))
            })
            .transpose()
    }
}

/// A refusal of `key`, which must be `what`.
pub fn not(key: &str, what: &str) -> ApiError {
    ApiError::invalid(Some(key), format!("`{key}` must be {what}"))
}

/// How a request samples: temperature, top-p, top-k and min-p; the rest of the choosing as `rest`.
pub fn sampling(fields: &Fields<'_>, rest: &Choosing) -> Result<Choosing, ApiError> {
    Ok(Choosing {
        temperature: fields.number("temperature", 0.0, 2.0)?,
        top_p: fields.number("top_p", 0.0, 1.0)?,
        top_k: fields
            .uint("top_k")?
            .map(|k| u32::try_from(k).map_err(|_| not("top_k", "a 32-bit integer")))
            .transpose()?,
        min_p: fields.number("min_p", 0.0, 1.0)?,
        ..rest.clone()
    })
}

/// The names of `body`'s fields in none of the `known` lists.
pub fn unknown(body: &Value, known: &[&[&str]]) -> Vec<String> {
    body.as_object()
        .into_iter()
        .flat_map(|object| object.keys())
        .filter(|key| known.iter().all(|known| !known.contains(&key.as_str())))
        .cloned()
        .collect()
}
