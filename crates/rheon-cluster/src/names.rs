//! Names, found.

use std::collections::{BTreeMap, BTreeSet};

use crate::{NameError, Result};

/// Where each of `names` is, which are all different.
pub fn places<'a>(
    of: &'static str,
    names: impl Iterator<Item = &'a String>,
) -> Result<BTreeMap<&'a str, usize>, NameError> {
    once(of, names.enumerate().map(|(place, name)| (name, place)))
}

/// What is `named`, by name. Fails if two of them have one.
pub fn once<'a, T>(
    of: &'static str,
    named: impl Iterator<Item = (&'a String, T)>,
) -> Result<BTreeMap<&'a str, T>, NameError> {
    let mut once = BTreeMap::new();
    for (name, one) in named {
        if once.insert(name.as_str(), one).is_some() {
            return Err(NameError::Shared {
                of,
                name: name.clone(),
            });
        }
    }
    Ok(once)
}

/// What `find` finds for each of `names`, which are all different.
pub fn found<T>(
    of: &'static str,
    names: &[String],
    find: impl Fn(&str) -> Option<T>,
) -> Result<Vec<T>, NameError> {
    let mut seen = BTreeSet::new();
    let each = |name: &String| {
        if !seen.insert(name.clone()) {
            return Err(NameError::Repeated(name.clone()));
        }
        find(name).ok_or_else(|| NameError::Unknown {
            of,
            name: name.clone(),
        })
    };
    names.iter().map(each).collect()
}
