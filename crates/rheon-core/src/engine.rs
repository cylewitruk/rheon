//! Outward engine API.

use serde::{Deserialize, Deserializer};

use crate::Result;

/// Token id.
pub type TokenId = u32;

/// Deserializes token ids written as one id or a list of them, such as a model's `eos_token_id`; none if it is null.
///
/// # Errors
///
/// If the value is none of these.
pub fn token_ids<'de, D: Deserializer<'de>>(
    value: D,
) -> std::result::Result<Vec<TokenId>, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Ids {
        One(TokenId),
        Many(Vec<TokenId>),
    }
    Ok(match Option::<Ids>::deserialize(value)? {
        None => Vec::new(),
        Some(Ids::One(id)) => vec![id],
        Some(Ids::Many(ids)) => ids,
    })
}

/// The outward engine API.
///
/// Object-safe: no generic methods or associated types, so a `rheon-dyn` adapter can box any engine.
pub trait EngineApi: Send {
    /// Feeds prompt tokens.
    fn prefill(&mut self, tokens: &[TokenId]) -> Result<()>;
    /// Generates the next token.
    fn decode(&mut self) -> Result<TokenId>;
    /// Clears the sequence state.
    fn reset(&mut self);
}

// Fails to compile if `EngineApi` stops being object-safe.
const _: Option<&dyn EngineApi> = None;
