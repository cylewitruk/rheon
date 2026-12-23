//! Which model of a list a folder is: by the tags of its `config.json`, or by the family's name that a caller gives, the family's
//! parser checking the folder either way. A list is a tuple of models, and what is done with the one found is a [`Visit`] of it.
//!
//! A visitor visits every model of its list:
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

use super::ModelError;
use rheon_core::{Result, error::Cause};
use serde_json::Value;

use super::family::{Family as _, Model};

/// What is done with the model `M`, once a folder is found to be its.
#[diagnostic::on_unimplemented(
    message = "`{Self}` doesn't visit the model `{M}`",
    label = "a list's visitor visits each of its models",
    note = "implement `Visit<{M}>` for `{Self}`, with the `Output` it has for the list's other models, or leave `{M}` out of the list"
)]
pub trait Visit<M: Model> {
    /// What it gives: the same for every model of a list.
    type Output;

    /// Visits `M`.
    fn visit(self) -> Self::Output;
}

/// A list of models, a tuple of them, each of which `V` visits.
pub trait Models<V> {
    /// What `V` gives.
    type Output;

    /// What detection asks of each, in the list's order.
    fn asked() -> Vec<Asked>;

    /// What `visit` gives for the model at `at`.
    fn visit(at: usize, visit: V) -> Self::Output;
}

/// What detection asks of a model.
#[derive(Clone, Copy, Debug)]
pub struct Asked {
    /// Its family's name, as a caller gives it.
    pub name: &'static str,
    /// Its type's name, which tells it from another model of its family.
    pub model: &'static str,
    tagged: fn(&Value) -> bool,
    fits: fn(&Value) -> Result<bool, Cause>,
}

impl Asked {
    /// Of the model `M`.
    pub fn of<M: Model>() -> Self {
        Self {
            name: M::Family::NAME,
            model: any::type_name::<M>(),
            tagged: M::tagged,
            fits: |document| M::Family::config(document).map(|config| M::fits(&config)),
        }
    }

    /// Whether `document` carries its tags.
    pub fn tagged(&self, document: &Value) -> bool {
        (self.tagged)(document)
    }

    /// Whether its parser reads `document` as its config: `Ok(false)` for one of another model of its family.
    pub fn fits(&self, document: &Value) -> Result<bool, Cause> {
        (self.fits)(document)
    }
}

/// A list of each number of models.
macro_rules! impl_models_tuple {
    ($first:ident $(, $rest:ident)*) => {
        impl<V, $first: Model $(, $rest: Model)*> Models<V> for ($first, $($rest,)*)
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
                unreachable!("model {at} of a list of fewer")
            }
        }
    };
}

impl_models_tuple!(A);
impl_models_tuple!(A, B);
impl_models_tuple!(A, B, C);
impl_models_tuple!(A, B, C, D);
impl_models_tuple!(A, B, C, D, E);
impl_models_tuple!(A, B, C, D, E, F);
impl_models_tuple!(A, B, C, D, E, F, G);
impl_models_tuple!(A, B, C, D, E, F, G, H);

/// What `visit` gives for the model of the list `L` that the folder `dir` is: the one whose tags its `config.json` carries, or
/// those of the family named `family`; either way, one whose family reads that config and that it fits. None, or more than one, is refused,
/// naming what was found, before `visit` visits any.
pub fn detect<L: Models<V>, V>(
    dir: &Path,
    family: Option<&str>,
    visit: V,
) -> Result<L::Output, ModelError> {
    let path = dir.join("config.json");
    let bytes = fs::read(&path).map_err(|source| ModelError::Read {
        path: path.clone(),
        source,
    })?;
    let document: Value = serde_json::from_slice(&bytes).map_err(|source| ModelError::Json {
        path: path.clone(),
        source,
    })?;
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
            return Err(ModelError::Unknown {
                name: name.into(),
                available: built_in(),
            });
        }
        named
    } else {
        let tagged: Vec<_> = (all.iter().enumerate())
            .filter(|(_, asked)| asked.tagged(&document))
            .collect();
        if tagged.is_empty() {
            let tag = |document: &Value| Box::new(document["model_type"].clone());
            return Err(ModelError::Tags {
                path,
                tag: tag(&document),
                text: tag(&document["text_config"]),
                available: built_in(),
            });
        }
        tagged
    };
    // Of those, the ones that the config fits; a parser's error is kept if none does.
    let mut fitting = Vec::new();
    let mut refused = None;
    for (at, asked) in candidates {
        match asked.fits(&document) {
            Ok(true) => fitting.push((at, asked.model)),
            Err(source) if refused.is_none() => refused = Some((asked.name, source)),
            Err(_) | Ok(false) => {}
        }
    }
    match fitting.as_slice() {
        [(one, _)] => Ok(L::visit(*one, visit)),
        [] => Err(match refused {
            Some((family, source)) => ModelError::Family {
                path,
                family,
                source,
            },
            None => ModelError::Unsupported(path),
        }),
        many => Err(ModelError::Ambiguous {
            path,
            models: many.iter().map(|(_, model)| *model).collect(),
        }),
    }
}
