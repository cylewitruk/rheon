//! Outward engine API.

use crate::Result;

/// Token id.
pub type TokenId = u32;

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
