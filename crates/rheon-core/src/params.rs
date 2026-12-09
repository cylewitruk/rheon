//! Trainable parameters, as plans name them, and where they are in a model.

use std::fmt;

use crate::{Error, Result};

/// Trainable parameters a stage reads and adds gradients to. A plan names sets, as an expert's are known only once its route has landed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ParamUse {
    /// Those of part `0`: its products' terms, and its base tensors that train.
    Part(u16),
    /// Those of layer `0`'s routed experts: their terms, and their base matrices that train.
    Experts(u16),
    /// Rows of table `0` that the step's tokens name.
    Rows(u16),
}

/// A product's address in its model: a path of segments, the model's own first (the decoder's `parts.4`, GLM-5's `layers.2`), its
/// part kind's after (`keys.queries`), rendered with dots. A segment is not empty and holds no dot.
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
            return Err(Error::InvalidConfig(
                "a product's address of no segments".into(),
            ));
        }
        if let Some(bad) = segments.iter().find(|s| s.is_empty() || s.contains('.')) {
            return Err(Error::InvalidConfig(format!(
                "a product's address with a segment {bad:?}"
            )));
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
            assert_matches!(ProductKey::new(bad), Err(Error::InvalidConfig(_)));
        }
        assert_matches!(ProductKey::parse("parts..4"), Err(Error::InvalidConfig(_)));
        assert_matches!(
            ProductKey::new([] as [&str; 0]),
            Err(Error::InvalidConfig(_))
        );
    }
}
