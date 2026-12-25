//! Trainable parameters, as plans name them, and where they are in a model.

use std::fmt;

use crate::{Error, Result};

/// An invalid address for a trainable product.
#[derive(Debug, thiserror::Error)]
pub enum ProductKeyError {
    /// The product has no address.
    #[error("a product's address of no segments")]
    Empty,
    /// A segment is empty or contains a dot.
    #[error("a product's address with a segment {bad:?}")]
    Segment {
        /// Invalid segment.
        bad: String,
    },
}

/// Trainable parameters a stage reads and adds gradients to. A plan names sets, as an expert's are known only once its route has landed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ParamUse {
    /// Those of part `0`: its products' terms, and its base tensors that train.
    Part(u16),
    /// Those of declaration `0`, which the model runs more than once: its products' terms, which every part that runs it reads and
    /// adds gradients to.
    Declared(u32),
    /// Those of layer `0`'s routed experts: their terms, and their base matrices that train.
    Experts(u16),
    /// Rows of table `0` that the step's tokens name.
    Rows(u16),
    /// Those of the model's ends: its head's term.
    Ends,
}

/// What a step's backward lends its stages: its trained records' gradients in progress `G`, by key; the places of the gradient of
/// what each sequence's step wrote of a state, `W` each, for the stages that add there or take them; and each sequence's gradient of
/// what a state keeps, `K`, for the stages that add to it. A stage that fails may not give back what it took: a step that fails to
/// encode drops its lender.
pub trait Lent<G, W, K> {
    /// Takes `key`'s, if it trains; a stage gives it back once it is encoded.
    fn take(&self, key: &ParamKey) -> Option<G>;

    /// Gives back `key`'s.
    fn give(&self, key: &ParamKey, grads: G);

    /// Takes state `state`'s places, one for each of the step's `sequences`, empty where nothing came yet; a stage gives them back.
    fn places(&self, state: u16, sequences: usize) -> Vec<Option<W>>;

    /// Gives back state `state`'s places.
    fn give_places(&self, state: u16, places: Vec<Option<W>>);

    /// Takes state `state`'s gradients of what is kept, one for each of the step's `sequences`, none where a sequence has none; a
    /// stage gives them back.
    fn kept(&self, state: u16, sequences: usize) -> Vec<Option<K>>;

    /// Gives back state `state`'s gradients of what is kept.
    fn give_kept(&self, state: u16, kept: Vec<Option<K>>);
}

/// A trainable parameter record of a model.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ParamKey {
    /// A product's term.
    Term(ProductKey),
}

impl fmt::Display for ParamKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Term(product) => product.fmt(f),
        }
    }
}

/// A product's address in its model: a path of segments, the model's own first (the decoder's `parts.4`, or `declared.0` for a
/// declaration's that several parts run), its part kind's after (`keys.queries`), rendered with dots. A segment is not empty and holds
/// no dot.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ProductKey(Vec<String>);

impl ProductKey {
    /// The address of `segments`, one at least. Fails on none, an empty segment or one with a dot.
    pub fn new<S: AsRef<str>>(segments: impl IntoIterator<Item = S>) -> Result<Self> {
        let segments: Vec<String> = segments
            .into_iter()
            .map(|s| s.as_ref().to_owned())
            .collect();
        if segments.is_empty() {
            return Err(Error::request(ProductKeyError::Empty));
        }
        if let Some(bad) = segments.iter().find(|s| s.is_empty() || s.contains('.')) {
            return Err(Error::request(ProductKeyError::Segment {
                bad: bad.clone(),
            }));
        }
        Ok(Self(segments))
    }

    /// The address of a product of the dotted path `rendered`, as [`Display`](fmt::Display) writes it.
    pub fn parse(rendered: &str) -> Result<Self> {
        Self::new(rendered.split('.'))
    }

    /// Its segments.
    pub fn segments(&self) -> &[String] {
        &self.0
    }
}

impl fmt::Display for ProductKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0.join("."))
    }
}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use super::{Error, ProductKey};

    #[test]
    fn an_address_renders_with_dots_and_parses_back() {
        let key = ProductKey::new(["parts", "4", "keys", "queries"]).unwrap();
        assert_eq!(key.to_string(), "parts.4.keys.queries");
        assert_eq!(ProductKey::parse("parts.4.keys.queries").unwrap(), key);
        for bad in [["parts", "4.1"], ["parts", ""]] {
            assert_matches!(ProductKey::new(bad), Err(Error::Request(_)));
        }
        assert_matches!(ProductKey::parse("parts..4"), Err(Error::Request(_)));
        assert_matches!(ProductKey::new([] as [&str; 0]), Err(Error::Request(_)));
    }
}
