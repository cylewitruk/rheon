//! Names, found.

use std::collections::{BTreeMap, BTreeSet};

use rheon_settings::{Error, Result};

/// Where each of `names` is, which are all different.
pub fn places<'a>(
    of: &str,
    names: impl Iterator<Item = &'a String>,
) -> Result<BTreeMap<&'a str, usize>> {
    once(of, names.enumerate().map(|(place, name)| (name, place)))
}

/// What is `named`, by name. Fails if two of them have one.
pub fn once<'a, T>(
    of: &str,
    named: impl Iterator<Item = (&'a String, T)>,
) -> Result<BTreeMap<&'a str, T>> {
    let mut once = BTreeMap::new();
    for (name, one) in named {
        if once.insert(name.as_str(), one).is_some() {
            return Err(Error::new(format!("two {of} named {name:?}")));
        }
    }
    Ok(once)
}

/// What `find` finds for each of `names`, which are all different.
pub fn found<T>(of: &str, names: &[String], find: impl Fn(&str) -> Option<T>) -> Result<Vec<T>> {
    let mut seen = BTreeSet::new();
    let each = |name: &String| {
        if !seen.insert(name.clone()) {
            return Err(Error::new(format!("{name:?} is there twice")));
        }
        find(name).ok_or_else(|| Error::new(format!("no {of} {name:?}")))
    };
    names.iter().map(each).collect()
}
