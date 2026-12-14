//! Which adapter of a list a model's folder is: by the tags of its `config.json`, or by the name a caller gives, the adapter's
//! parser checking the folder either way. A list is a tuple of adapters, and what is done with the one found is a [`Visit`] of it.
//!
//! A visitor visits every adapter of its list:
//!
//! ```compile_fail,E0277
//! # use std::path::Path;
//! # use rheon::{builder::detect::{Visit, detect}, testing::{MadeUp, MadeUpRouted}};
//! struct Dense;
//!
//! impl Visit<MadeUp> for Dense {
//!     type Output = &'static str;
//!
//!     fn visit(self) -> &'static str {
//!         "dense"
//!     }
//! }
//!
//! let found = detect::<(MadeUp, MadeUpRouted), _>(Path::new("a/model"), None, Dense);
//! ```

use std::{any, fs, path::Path};

use rheon_core::{Error, Result};
use serde_json::Value;

use super::family::Family;

/// What is done with the adapter `F`, once a folder is found to be its.
#[diagnostic::on_unimplemented(
    message = "`{Self}` doesn't visit the adapter `{F}`",
    label = "a list's visitor visits each of its adapters",
    note = "implement `Visit<{F}>` for `{Self}`, with the `Output` it has for the list's other adapters, or leave `{F}` out of the list"
)]
pub trait Visit<F: Family> {
    /// What it gives: the same for every adapter of a list.
    type Output;

    /// Visits `F`.
    fn visit(self) -> Self::Output;
}

/// A list of adapters, a tuple of them, each of which `V` visits.
pub trait Adapters<V> {
    /// What `V` gives.
    type Output;

    /// What detection asks of each, in the list's order.
    fn asked() -> Vec<Asked>;

    /// What `visit` gives for the adapter at `at`.
    fn visit(at: usize, visit: V) -> Self::Output;
}

/// What detection asks of an adapter.
#[derive(Clone, Copy, Debug)]
pub struct Asked {
    /// Its family's name, as a caller gives it.
    pub name: &'static str,
    /// Its type's name, which tells it from another adapter of its family.
    pub adapter: &'static str,
    tagged: fn(&Value) -> bool,
    fits: fn(&Value) -> Result<bool>,
}

impl Asked {
    /// Of the adapter `F`.
    pub fn of<F: Family>() -> Self {
        Self {
            name: F::NAME,
            adapter: any::type_name::<F>(),
            tagged: F::tagged,
            fits: |document| F::config(document).map(|config| F::fits(&config)),
        }
    }

    /// Whether `document` carries its tags.
    pub fn tagged(&self, document: &Value) -> bool {
        (self.tagged)(document)
    }

    /// Whether its parser reads `document` as a config it loads: `Ok(false)` for one of another adapter of its family.
    pub fn fits(&self, document: &Value) -> Result<bool> {
        (self.fits)(document)
    }
}

/// A list of each number of adapters.
macro_rules! impl_adapters_tuple {
    ($first:ident $(, $rest:ident)*) => {
        impl<V, $first: Family $(, $rest: Family)*> Adapters<V> for ($first, $($rest,)*)
        where
            V: Visit<$first> $(+ Visit<$rest, Output = <V as Visit<$first>>::Output>)*,
        {
            type Output = <V as Visit<$first>>::Output;

            fn asked() -> Vec<Asked> {
                vec![Asked::of::<$first>() $(, Asked::of::<$rest>())*]
            }

            fn visit(at: usize, visit: V) -> Self::Output {
                let mut places = 0..;
                if places.next() == Some(at) {
                    return Visit::<$first>::visit(visit);
                }
                $(
                    if places.next() == Some(at) {
                        return Visit::<$rest>::visit(visit);
                    }
                )*
                unreachable!("adapter {at} of a list of fewer")
            }
        }
    };
}

impl_adapters_tuple!(A);
impl_adapters_tuple!(A, B);
impl_adapters_tuple!(A, B, C);
impl_adapters_tuple!(A, B, C, D);
impl_adapters_tuple!(A, B, C, D, E);
impl_adapters_tuple!(A, B, C, D, E, F);
impl_adapters_tuple!(A, B, C, D, E, F, G);
impl_adapters_tuple!(A, B, C, D, E, F, G, H);

/// What `visit` gives for the adapter of the list `L` that the model in `dir` is: the one whose tags its `config.json` carries, or
/// the one named `family`; either way, one whose parser reads that config as one it loads. None, or more than one, is refused,
/// naming what was found, before `visit` visits any.
pub fn detect<L: Adapters<V>, V>(dir: &Path, family: Option<&str>, visit: V) -> Result<L::Output> {
    let path = dir.join("config.json");
    let failed = |what: String| Error::InvalidConfig(format!("{}: {what}", path.display()));
    let text = fs::read_to_string(&path).map_err(|error| failed(error.to_string()))?;
    let document: Value = serde_json::from_str(&text).map_err(|error| failed(error.to_string()))?;
    let all = L::asked();
    let built_in = || {
        let mut names = Vec::new();
        for asked in &all {
            if !names.contains(&asked.name) {
                names.push(asked.name);
            }
        }
        names.join(", ")
    };
    let candidates: Vec<(usize, &Asked)> = if let Some(name) = family {
        let named: Vec<_> = (all.iter().enumerate())
            .filter(|(_, asked)| asked.name == name)
            .collect();
        if named.is_empty() {
            return Err(Error::InvalidConfig(format!(
                "a family {name:?} isn't built in: {}",
                built_in()
            )));
        }
        named
    } else {
        let tagged: Vec<_> = (all.iter().enumerate())
            .filter(|(_, asked)| asked.tagged(&document))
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
    for (at, asked) in candidates {
        match asked.fits(&document) {
            Ok(true) => fitting.push((at, asked.adapter)),
            Ok(false) => {}
            Err(error) => refused.push(error),
        }
    }
    match fitting.as_slice() {
        [(one, _)] => Ok(L::visit(*one, visit)),
        [] => Err(refused
            .into_iter()
            .next()
            .unwrap_or_else(|| failed("no adapter of the family loads this config".into()))),
        many => {
            let adapters: Vec<_> = many.iter().map(|(_, adapter)| *adapter).collect();
            Err(failed(format!(
                "more than one family: [{}]",
                adapters.join(", ")
            )))
        }
    }
}
