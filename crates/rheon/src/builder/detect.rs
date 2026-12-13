//! Which built-in family a model's folder is: by the tags of its `config.json`, or by the name a caller gives, the family's parser
//! checking the folder either way.

use std::{fmt, fs, path::Path};

use rheon_core::{Error, Result};
use serde_json::Value;

use super::family::Family;

/// Calls `$each!(Variant, Type)` for each family built in, under its features.
macro_rules! families {
    ($each:ident) => {
        #[cfg(all(feature = "glm5", feature = "quant-mlx"))]
        $each!(Glm5, super::glm5::Glm5);
        #[cfg(all(feature = "qwen4", feature = "quant-mlx"))]
        $each!(Qwen4, super::qwen4::Qwen4);
        #[cfg(all(feature = "qwen4", feature = "quant-mlx"))]
        $each!(Qwen4Dense, super::qwen4::Qwen4Dense);
        #[cfg(feature = "llama")]
        $each!(Llama, super::llama::Llama);
    };
}

/// A family built in, by its adapter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Detected {
    /// GLM-5.
    #[cfg(all(feature = "glm5", feature = "quant-mlx"))]
    Glm5,
    /// Qwen4 with routed experts.
    #[cfg(all(feature = "qwen4", feature = "quant-mlx"))]
    Qwen4,
    /// Qwen4 without.
    #[cfg(all(feature = "qwen4", feature = "quant-mlx"))]
    Qwen4Dense,
    /// Llama.
    #[cfg(feature = "llama")]
    Llama,
}

impl Detected {
    /// Every family built in.
    pub fn all() -> Vec<Self> {
        let mut all = Vec::new();
        macro_rules! push {
            ($variant:ident, $family:ty) => {
                all.push(Self::$variant);
            };
        }
        families!(push);
        all
    }

    /// Its name, as `--family` takes it.
    pub fn name(self) -> &'static str {
        self.each(&Name)
    }

    /// Whether `document` carries its tags.
    fn tagged(self, document: &Value) -> bool {
        self.each(&Tagged(document))
    }

    /// Whether its parser reads `document` as a config it loads: `Ok(false)` for one of another adapter of its family.
    fn fits(self, document: &Value) -> Result<bool> {
        self.each(&Fits(document))
    }

    /// What `ask` gives for its family.
    fn each<A: Ask>(self, ask: &A) -> A::Answer {
        macro_rules! arm {
            ($variant:ident, $family:ty) => {
                if self == Self::$variant {
                    return ask.of::<$family>();
                }
            };
        }
        families!(arm);
        unreachable!("every family built in has an arm")
    }
}

impl fmt::Display for Detected {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// A question asked of a family's type.
trait Ask {
    type Answer;

    fn of<F: Family>(&self) -> Self::Answer;
}

struct Name;

impl Ask for Name {
    type Answer = &'static str;

    fn of<F: Family>(&self) -> &'static str {
        F::NAME
    }
}

struct Tagged<'a>(&'a Value);

impl Ask for Tagged<'_> {
    type Answer = bool;

    fn of<F: Family>(&self) -> bool {
        F::tagged(self.0)
    }
}

struct Fits<'a>(&'a Value);

impl Ask for Fits<'_> {
    type Answer = Result<bool>;

    fn of<F: Family>(&self) -> Result<bool> {
        F::config(self.0).map(|config| F::fits(&config))
    }
}

/// The family of the model in `dir`: the one built in whose tags its `config.json` carries, or the one named `family`; either way,
/// one whose parser reads that config as one it loads. None, or more than one, is refused, naming what was found.
pub fn detect(dir: &Path, family: Option<&str>) -> Result<Detected> {
    let path = dir.join("config.json");
    let failed = |what: String| Error::InvalidConfig(format!("{}: {what}", path.display()));
    let text = fs::read_to_string(&path).map_err(|error| failed(error.to_string()))?;
    let document: Value = serde_json::from_str(&text).map_err(|error| failed(error.to_string()))?;
    let built_in = || {
        let mut all: Vec<_> = Detected::all().into_iter().map(Detected::name).collect();
        all.dedup();
        all.join(", ")
    };
    let candidates: Vec<Detected> = if let Some(name) = family {
        let named: Vec<_> = (Detected::all().into_iter())
            .filter(|detected| detected.name() == name)
            .collect();
        if named.is_empty() {
            return Err(Error::InvalidConfig(format!(
                "a family {name:?} isn't built in: {}",
                built_in()
            )));
        }
        named
    } else {
        let tagged: Vec<_> = (Detected::all().into_iter())
            .filter(|detected| detected.tagged(&document))
            .collect();
        if tagged.is_empty() {
            let tag = |document: &Value| document["model_type"].clone();
            return Err(failed(format!(
                "tagged {} (`text_config`: {}), which no family built in is ({}); `--family` names one",
                tag(&document),
                tag(&document["text_config"]),
                built_in()
            )));
        }
        tagged
    };
    // Of those, the ones whose parser loads the config; a parser's error is kept if none does.
    let mut fitting = Vec::new();
    let mut refused = Vec::new();
    for detected in candidates {
        match detected.fits(&document) {
            Ok(true) => fitting.push(detected),
            Ok(false) => {}
            Err(error) => refused.push(error),
        }
    }
    match fitting.as_slice() {
        [one] => Ok(*one),
        [] => Err(refused
            .into_iter()
            .next()
            .unwrap_or_else(|| failed("no adapter of the family loads this config".into()))),
        many => Err(failed(format!("more than one family: {many:?}"))),
    }
}
