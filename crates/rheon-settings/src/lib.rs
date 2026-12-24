//! Settings in layers, read strictly.
//!
//! A later layer wins. Tables are merged, other values replaced. No value is converted, so 2.7 isn't a count, and what no struct
//! read is listed. A date in TOML is text.
//!
//! [`Layers`] are read whole into one struct, or merged into [`Settings`], which each part reads its own [`Section`] of.

#![forbid(unsafe_code)]

use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
    result,
};

use config::{Config, ConfigError, File, FileFormat, Map, Source, ValueKind};
use serde::{Serialize, de::DeserializeOwned};
use serde_json::Value;
use serde_path_to_error::Segment;

/// A settings layer could not be read, merged or validated.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// A file failed to load.
    #[error("{}: {source}", path.display())]
    File {
        /// Settings file.
        path: PathBuf,
        /// Failure in this layer.
        source: Box<Error>,
    },
    /// A built-in TOML layer was invalid.
    #[error("settings built in: {0}")]
    BuiltIn(#[source] Box<Error>),
    /// The configuration parser or merge failed.
    #[error("{0}")]
    Parse(#[from] ConfigError),
    /// An override had no value.
    #[error("{0:?} isn't path=value")]
    Change(String),
    /// An override named an invalid setting.
    #[error("setting {path}: {source}")]
    Path {
        /// Override path.
        path: String,
        /// Parser failure.
        source: Box<ConfigError>,
    },
    /// The root must be a table.
    #[error("settings that are {0}, not a table")]
    Table(Value),
    /// A requested section was absent.
    #[error("no section {0}")]
    Missing(&'static str),
    /// The resolved section could not be serialized.
    #[error("{section}: {source}")]
    Serialize {
        /// Section name.
        section: &'static str,
        /// Serialization failure.
        source: serde_json::Error,
    },
    /// A setting failed to deserialize.
    #[error("setting {path}: {source}")]
    Setting {
        /// Full path through the layer.
        path: String,
        /// Original validation error.
        source: serde_json::Error,
    },
    /// A table by name has another than there are.
    #[error("{path} names {name}, which isn't one of {}", names.join(", "))]
    Named {
        /// Setting path.
        path: String,
        /// The name.
        name: String,
        /// Those there are.
        names: Vec<String>,
    },
    /// JSON cannot represent this number.
    #[error("setting {path} is {value}")]
    NonFinite {
        /// Setting path.
        path: String,
        /// Nonfinite input.
        value: f64,
    },
    /// The input exceeds the configuration number range.
    #[error("{0} is too large")]
    TooLarge(serde_json::Number),
    /// The named setting has been retired.
    #[error("{path} is gone: {reason}")]
    Removed {
        /// Former setting.
        path: &'static str,
        /// Where to specify this option now.
        reason: &'static str,
    },
}

/// A result of this crate.
pub type Result<T, E = Error> = result::Result<T, E>;

/// Settings that were read.
#[derive(Clone, Debug, PartialEq)]
pub struct Read<T> {
    /// The settings.
    pub settings: T,
    /// Paths of those that nobody read.
    pub unread: Vec<String>,
}

/// Layers of settings, the first one first.
#[derive(Clone, Debug, Default)]
pub struct Layers(Vec<Layer>);

impl Layers {
    /// No layers.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a file, JSON or TOML by its extension.
    #[must_use]
    pub fn file(self, file: &Path) -> Self {
        self.with(Layer::File(file.into()))
    }

    /// Adds settings written in TOML, as a file of them would be: for settings built into a program.
    #[must_use]
    pub fn toml(self, text: &'static str) -> Self {
        self.with(Layer::Toml(text))
    }

    /// Adds one setting, by its path: `run.blocks`, `case[0].name`.
    pub fn set(self, path: &str, value: Value) -> Result<Self> {
        let value = plain(value)?;
        // Added as a layer, a path that isn't one would become a name.
        drop(
            Config::builder()
                .set_override(path, value.clone())
                .map_err(|source| Error::Path {
                    path: path.into(),
                    source: Box::new(source),
                })?,
        );
        Ok(self.with(Layer::One(One(path.into(), value))))
    }

    /// Adds one setting, as `path=value`, where a value is JSON, or else text.
    pub fn change(self, change: &str) -> Result<Self> {
        let (path, value) = change
            .split_once('=')
            .ok_or_else(|| Error::Change(change.into()))?;
        self.set(path, json_or_text(value))
    }

    /// Adds every setting among `variables` whose name starts with `prefix`, as [`Self::change`] would. The rest of a name is
    /// its path in lower case, with `__` between its steps.
    pub fn environment<V>(self, prefix: &str, variables: V) -> Result<Self>
    where
        V: IntoIterator<Item = (String, String)>,
    {
        variables
            .into_iter()
            .try_fold(self, |layers, (name, value)| {
                match name.strip_prefix(prefix) {
                    Some(rest) => layers.set(
                        &rest.to_lowercase().replace("__", "."),
                        json_or_text(&value),
                    ),
                    None => Ok(layers),
                }
            })
    }

    /// Reads all layers.
    pub fn read<T: DeserializeOwned>(self) -> Result<Read<T>> {
        strictly(&self.merged()?)
    }

    /// Merges all layers, reading their files, to be read section by section.
    pub fn settings(self) -> Result<Settings> {
        match self.merged()? {
            Value::Object(given) => Ok(Settings {
                given,
                ..Settings::default()
            }),
            other => Err(Error::Table(other)),
        }
    }

    /// All layers, one over the other.
    fn merged(self) -> Result<Value> {
        let mut all = config::Value::from(Map::<String, config::Value>::new());
        for layer in self.0 {
            match layer {
                Layer::File(file) => {
                    merge(
                        &mut all,
                        read(&File::from(file.as_path())).map_err(|source| Error::File {
                            path: file,
                            source: Box::new(source),
                        })?,
                    );
                }
                Layer::Toml(text) => {
                    merge(
                        &mut all,
                        read(&File::from_str(text, FileFormat::Toml))
                            .map_err(|error| Error::BuiltIn(Box::new(error)))?,
                    );
                }
                Layer::One(one) => one.collect_to(&mut all)?,
            }
        }
        Ok(all.try_deserialize()?)
    }

    fn with(mut self, layer: Layer) -> Self {
        self.0.push(layer);
        self
    }
}

/// A table of the settings that a part reads, by its name at their top. One that isn't given is read as an empty table.
pub trait Section: DeserializeOwned + Serialize {
    /// Its name.
    const NAME: &'static str;
}

/// What a part reads of the settings: a section, several or none.
pub trait Sections: Sized {
    /// Reads it.
    fn read(settings: &mut Settings) -> Result<Self>;
}

impl<S: Section> Sections for S {
    fn read(settings: &mut Settings) -> Result<Self> {
        settings.section()
    }
}

/// Nothing.
impl Sections for () {
    fn read(_: &mut Settings) -> Result<Self> {
        Ok(())
    }
}

macro_rules! sections_of {
    ($($part:ident),+) => {
        /// Each part's, in order.
        impl<$($part: Sections),+> Sections for ($($part,)+) {
            fn read(settings: &mut Settings) -> Result<Self> {
                Ok(($($part::read(settings)?,)+))
            }
        }
    };
}

sections_of!(A, B);
sections_of!(A, B, C);
sections_of!(A, B, C, D);

/// Merged layers, read section by section ([`Layers::settings`]); none given, if made by [`Default`].
#[derive(Clone, Debug, Default)]
pub struct Settings {
    given: serde_json::Map<String, Value>,
    /// The sections read so far, by name.
    read: BTreeMap<&'static str, Found>,
    /// What was read for each thing that has settings over these, by its table and its name.
    own: BTreeMap<(&'static str, String), Found>,
    /// Where reading failed last.
    failed: Option<Steps>,
}

/// The way to a setting, a name or an index a step.
type Steps = Vec<String>;

/// What was read of a section.
#[derive(Clone, Debug)]
struct Found {
    /// The settings, with their defaults; nothing if they were read only for something that has others over them.
    settings: Value,
    /// Those given that no part has read.
    unread: Vec<Steps>,
    /// Those that no part has looked at, as each read what was over them.
    under: Vec<Steps>,
}

impl Settings {
    /// Reads the section `S`, strictly. Parts may share one: then what none of them reads is unread.
    pub fn section<S: Section>(&mut self) -> Result<S> {
        let given = self.given.get(S::NAME).cloned();
        let given = given.unwrap_or_else(|| serde_json::Map::new().into());
        // Under its name, so that paths are whole.
        let document = Value::Object([(S::NAME.to_owned(), given)].into_iter().collect());
        let (mut settings, unread) = match tracked::<BTreeMap<String, S>>(&document) {
            Ok(read) => read,
            Err(failed) => {
                let (error, at) = *failed;
                self.failed = Some(at);
                return Err(error);
            }
        };
        let section = (settings.remove(S::NAME)).ok_or(Error::Missing(S::NAME))?;
        let settings = serde_json::to_value(&section).map_err(|source| Error::Serialize {
            section: S::NAME,
            source,
        })?;
        let found = Found {
            settings,
            unread,
            under: Vec::new(),
        };
        found.beside(&mut self.read, S::NAME);
        Ok(section)
    }

    /// What `read` reads for `one` of the things that the table `of` has settings for: these, with those at `{of}.{one}` over them, a
    /// table of sections as these are. Without such, it reads these. What is over them is told apart, in [`as_read`](Self::as_read),
    /// in [`unread`](Self::unread) and by a failure.
    pub fn over<T>(
        &mut self,
        of: &'static str,
        one: &str,
        read: impl FnOnce(&mut Self) -> Result<T>,
    ) -> Result<T> {
        let over = match self.given.get(of) {
            None => None,
            Some(Value::Object(things)) => things.get(one),
            Some(other) => return Err(Error::Table(other.clone())),
        };
        let over = match over {
            None => return read(self),
            Some(Value::Object(over)) => over.clone(),
            Some(other) => return Err(Error::Table(other.clone())),
        };

        let mut both = Self {
            given: self.given.clone(),
            ..Self::default()
        };
        for (name, section) in &over {
            let given = both.given.entry(name).or_insert(Value::Null);
            join(given, section.clone());
        }
        let part = read(&mut both);
        let at = both.failed.take();
        let of_own = at.is_some_and(|steps| gives(&over, &steps));
        let part = part.map_err(|error| match error {
            Error::Setting { path, source } if of_own => Error::Setting {
                path: format!("{of}.{one}.{path}"),
                source,
            },
            error => error,
        })?;

        // What is given for all has been read as well, but for what these are over; what it came to is told as the thing's own.
        let sections = over
            .keys()
            .filter(|name| !both.read.contains_key(name.as_str()));
        let mut unread: Vec<Steps> = sections.map(|name| vec![name.clone()]).collect();
        let mut read = serde_json::Map::new();
        for (name, found) in both.read {
            unread.extend(
                found
                    .unread
                    .iter()
                    .filter(|steps| gives(&over, steps))
                    .cloned(),
            );
            let here = |steps: &Steps| gives(&self.given, steps) && !hides(&over, steps);
            let mut under = Vec::new();
            if let (Some(given), Some(over)) = (self.given.get(name), over.get(name)) {
                replaced(given, over, &mut vec![name.to_owned()], &mut under);
            }
            let here = Found {
                settings: Value::Null,
                unread: found.unread.into_iter().filter(here).collect(),
                under,
            };
            here.beside(&mut self.read, name);
            read.insert(name.to_owned(), found.settings);
        }
        let found = Found {
            settings: read.into(),
            unread,
            under: Vec::new(),
        };
        found.beside(&mut self.own, (of, one.to_owned()));
        Ok(part)
    }

    /// What `read` reads, where each of the settings `lists` of the section `section` may be a table by `names`, in place of a list in their
    /// order: one that isn't in the table is 0 in the list, and one without a name can't be. Without such, it reads these as they are. Fails for a name that isn't one of
    /// `names`.
    pub fn by_name<T>(
        &mut self,
        section: &'static str,
        lists: &[&str],
        names: &[String],
        read: impl FnOnce(&mut Self) -> Result<T>,
    ) -> Result<T> {
        // Each table is held to the names before any is made a list.
        let given = self.given.get(section);
        let table = |name: &str| given?.get(name)?.as_object().cloned();
        let tables = lists.iter().filter_map(|name| Some((*name, table(name)?)));
        let tables: Vec<_> = tables.collect();
        for (list, table) in &tables {
            if let Some(unknown) = table
                .keys()
                .find(|name| name.is_empty() || !names.contains(name))
            {
                return Err(Error::Named {
                    path: format!("{section}.{list}"),
                    name: unknown.clone(),
                    names: names
                        .iter()
                        .filter(|name| !name.is_empty())
                        .cloned()
                        .collect(),
                });
            }
        }
        for (list, table) in &tables {
            let listed = names.iter().map(|name| table.get(name).cloned());
            let listed = listed
                .map(|value| value.unwrap_or_else(|| 0.into()))
                .collect();
            if let Some(value) = self
                .given
                .get_mut(section)
                .and_then(|given| given.get_mut(list))
            {
                *value = listed;
            }
        }

        let part = read(self);

        // As they were given, also where it is told what was read.
        let found = self.read.get_mut(section).map(|found| &mut found.settings);
        let given = self.given.get_mut(section);
        for section in [found, given].into_iter().flatten() {
            for (name, table) in &tables {
                if let Some(value) = section.get_mut(name) {
                    *value = table.clone().into();
                }
            }
        }
        part
    }

    /// Every section read so far, with the defaults of what wasn't given; and by its name, what was read for a thing that has settings
    /// [over](Self::over) them.
    pub fn as_read(&self) -> Value {
        let read = (self.read.iter()).filter(|(_, found)| !found.settings.is_null());
        let mut all: serde_json::Map<_, _> = read
            .map(|(&name, found)| (name.to_owned(), found.settings.clone()))
            .collect();
        for ((of, one), found) in &self.own {
            let of = all
                .entry(*of)
                .or_insert_with(|| serde_json::Map::new().into());
            of[one] = found.settings.clone();
        }
        all.into()
    }

    /// Paths of the settings given that nobody has read so far, sorted: a section that nobody asked for by its name alone.
    pub fn unread(&self) -> Vec<String> {
        let unread =
            (self.given.iter()).flat_map(|(name, given)| match self.read.get(name.as_str()) {
                Some(found) => found.unread.clone(),
                None => self.unread_of(name, given),
            });
        let mut unread: Vec<_> = unread.map(|steps| steps.join(".")).collect();
        unread.sort();
        unread
    }

    /// What nobody has read of `given`, a table called `name` that is no section read: all of it, unless some was read as settings
    /// [over](Self::over) these.
    fn unread_of(&self, name: &str, given: &Value) -> Vec<Steps> {
        let own =
            |one: &str| (self.own.iter()).find(|((of, of_one), _)| *of == name && of_one == one);
        match given {
            Value::Object(things) if things.keys().any(|one| own(one).is_some()) => (things.keys())
                .flat_map(|one| match own(one) {
                    Some((_, found)) => {
                        let within = [name, one].map(str::to_owned);
                        let unread = found.unread.iter();
                        unread.map(|steps| [&within, &steps[..]].concat()).collect()
                    }
                    None => vec![vec![name.to_owned(), one.clone()]],
                })
                .collect(),
            _ => vec![vec![name.to_owned()]],
        }
    }

    /// Whether the setting at `path` is given.
    pub fn has(&self, path: &str) -> bool {
        let mut names = path.split('.');
        let first = names.next().and_then(|name| self.given.get(name));
        names.fold(first, |at, name| at?.get(name)).is_some()
    }
}

impl Found {
    /// Puts it among `read`, together with what another part read of the same.
    fn beside<K: Ord>(self, read: &mut BTreeMap<K, Self>, of: K) {
        let found = match read.remove(&of) {
            Some(before) => before.and(self),
            None => self,
        };
        read.insert(of, found);
    }

    /// What two parts read of a section, together.
    fn and(self, other: Self) -> Self {
        let mut settings = self.settings;
        if !other.settings.is_null() {
            beside(&mut settings, other.settings);
        }

        // Unread by both: by one, and by the other as well, or not looked at.
        let unread = (shared(&self.unread, &other.unread))
            .chain(shared(&self.unread, &other.under))
            .chain(shared(&self.under, &other.unread));
        let unread: BTreeSet<_> = unread.cloned().collect();
        let under = shared(&self.under, &other.under).cloned().collect();
        Self {
            settings,
            unread: unread.into_iter().collect(),
            under,
        }
    }
}

/// What both `one` and `two` name: of a table and something in it, the latter.
fn shared<'a>(one: &'a [Steps], two: &'a [Steps]) -> impl Iterator<Item = &'a Steps> {
    one.iter().flat_map(move |one| {
        two.iter().filter_map(move |two| {
            if one.starts_with(two) {
                Some(one)
            } else {
                two.starts_with(one).then_some(two)
            }
        })
    })
}

/// Adds what another part read, `two`, to what one read of the same, `one`: table by table, and lists by their places.
fn beside(one: &mut Value, two: Value) {
    match (one, two) {
        (Value::Object(one), Value::Object(two)) => {
            for (name, value) in two {
                beside(one.entry(name).or_insert(Value::Null), value);
            }
        }
        (Value::Array(one), Value::Array(two)) if one.len() == two.len() => {
            for (one, two) in one.iter_mut().zip(two) {
                beside(one, two);
            }
        }
        (one, two) => *one = two,
    }
}

/// Whether `given` has a value at `steps`, or on the way there one that is no table.
fn gives(given: &serde_json::Map<String, Value>, steps: &[String]) -> bool {
    match steps {
        [] => true,
        [first, rest @ ..] => match given.get(first) {
            None => false,
            Some(Value::Object(table)) => gives(table, rest),
            Some(_) => true,
        },
    }
}

/// Whether `over` has a value that is no table on the way to `steps`, in place of whatever is under it.
fn hides(over: &serde_json::Map<String, Value>, steps: &[String]) -> bool {
    match steps {
        [] | [_] => false,
        [first, rest @ ..] => match over.get(first) {
            None => false,
            Some(Value::Object(table)) => hides(table, rest),
            Some(_) => true,
        },
    }
}

/// Adds to `all` where, from `at` on, `over` has something in place of what `given` has.
fn replaced(given: &Value, over: &Value, at: &mut Steps, all: &mut Vec<Steps>) {
    let (Value::Object(given), Value::Object(over)) = (given, over) else {
        all.push(at.clone());
        return;
    };
    for (name, over) in over {
        if let Some(given) = given.get(name) {
            at.push(name.clone());
            replaced(given, over, at, all);
            at.pop();
        }
    }
}

/// Adds what `two` has to `one`, table by table; what both have is as in `two`.
fn join(one: &mut Value, two: Value) {
    match (one, two) {
        (Value::Object(one), Value::Object(two)) => {
            for (name, value) in two {
                join(one.entry(name).or_insert(Value::Null), value);
            }
        }
        (one, two) => *one = two,
    }
}

/// Reads `value` without converting anything.
pub fn strictly<T: DeserializeOwned>(value: &Value) -> Result<Read<T>> {
    let (settings, unread) = tracked(value).map_err(|failed| failed.0)?;
    let unread = unread.iter().map(|steps| steps.join(".")).collect();
    Ok(Read { settings, unread })
}

/// Why a value isn't read, and the way to it.
type Failed = Box<(Error, Steps)>;

/// The same, with the way to each value that nobody read, or to the one that failed.
fn tracked<T: DeserializeOwned>(value: &Value) -> Result<(T, Vec<Steps>), Failed> {
    let mut unread = Vec::new();
    let mut note = |path: serde_ignored::Path<'_>| unread.push(steps_to(&path));
    let mut track = serde_path_to_error::Track::new();
    let layered = serde_path_to_error::Deserializer::new(value, &mut track);
    let settings: result::Result<T, _> = serde_ignored::deserialize(layered, &mut note);
    match settings {
        Ok(settings) => Ok((settings, unread)),
        Err(source) => {
            let path = track.path();
            let steps = path.iter().map(|segment| match segment {
                Segment::Seq { index } => index.to_string(),
                Segment::Map { key } => key.clone(),
                Segment::Enum { variant } => variant.clone(),
                Segment::Unknown => String::new(),
            });
            let at = steps.collect();
            let path = path.to_string();
            Err(Box::new((Error::Setting { path, source }, at)))
        }
    }
}

/// The steps to what `path` leads to.
fn steps_to(path: &serde_ignored::Path<'_>) -> Steps {
    use serde_ignored::Path;

    let (parent, step) = match path {
        Path::Root => return Vec::new(),
        Path::Seq { parent, index } => (parent, index.to_string()),
        Path::Map { parent, key } => (parent, key.clone()),
        Path::Some { parent }
        | Path::NewtypeStruct { parent }
        | Path::NewtypeVariant { parent } => return steps_to(parent),
    };
    let mut steps = steps_to(parent);
    steps.push(step);
    steps
}

#[derive(Clone, Debug)]
enum Layer {
    /// A file. Its names are names, also where they look like paths.
    File(PathBuf),
    /// The same, as text.
    Toml(&'static str),
    One(One),
}

fn read(source: &impl Source) -> Result<config::Value> {
    let table = config::Value::from(source.collect()?);
    check_numbers(&table, &mut Vec::new())?;
    Ok(table)
}

fn merge(under: &mut config::Value, over: config::Value) {
    match (&mut under.kind, over.kind) {
        (ValueKind::Table(under), ValueKind::Table(over)) => {
            for (name, over) in over {
                match under.get_mut(&name) {
                    Some(under) => merge(under, over),
                    None => drop(under.insert(name, over)),
                }
            }
        }
        (under, over) => *under = over,
    }
}

/// Fails on a number that JSON doesn't have, which would become nothing.
fn check_numbers<'a>(value: &'a config::Value, path: &mut Vec<&'a str>) -> Result<()> {
    match &value.kind {
        ValueKind::Float(v) if !v.is_finite() => Err(Error::NonFinite {
            path: path.join("."),
            value: *v,
        }),
        ValueKind::Table(table) => table.iter().try_for_each(|(name, value)| {
            path.push(name);
            check_numbers(value, path)?;
            path.pop();
            Ok(())
        }),
        ValueKind::Array(values) => values.iter().try_for_each(|v| check_numbers(v, path)),
        _ => Ok(()),
    }
}

/// A setting, by its path.
#[derive(Clone, Debug)]
struct One(String, config::Value);

impl Source for One {
    fn clone_into_box(&self) -> Box<dyn Source + Send + Sync> {
        Box::new(self.clone())
    }

    fn collect(&self) -> Result<Map<String, config::Value>, ConfigError> {
        Ok(Map::from_iter([(self.0.clone(), self.1.clone())]))
    }
}

fn json_or_text(value: &str) -> Value {
    serde_json::from_str(value).unwrap_or_else(|_| Value::from(value))
}

/// `value` as `config` has it.
fn plain(value: Value) -> Result<config::Value> {
    let kind = match value {
        Value::Null => ValueKind::Nil,
        Value::Bool(v) => v.into(),
        Value::Number(n) => match (n.as_i64(), n.as_u64(), n.as_f64()) {
            (Some(v), ..) => v.into(),
            (_, Some(v), _) => v.into(),
            (.., Some(v)) => v.into(),
            _ => return Err(Error::TooLarge(n)),
        },
        Value::String(v) => v.into(),
        Value::Array(v) => ValueKind::Array(v.into_iter().map(plain).collect::<Result<_>>()?),
        Value::Object(v) => ValueKind::Table(
            v.into_iter()
                .map(|(k, v)| Ok((k, plain(v)?)))
                .collect::<Result<_>>()?,
        ),
    };
    Ok(kind.into())
}

#[cfg(test)]
mod tests {
    use std::{assert_matches, collections::BTreeMap, fs};

    use serde::Deserialize;
    use serde_json::json;

    use super::*;

    #[derive(Debug, PartialEq, Deserialize)]
    struct Settings {
        count: usize,
        #[serde(default)]
        share: f64,
        #[serde(default)]
        large: u64,
        #[serde(default)]
        inner: BTreeMap<String, Option<u32>>,
        #[serde(default)]
        list: Vec<Item>,
    }

    #[derive(Debug, PartialEq, Deserialize)]
    struct Item {
        name: String,
    }

    const TOML: &str = r#"
        count = 3
        [inner]
        a = 1
        b = 2
        [[list]]
        name = "first"
        [[list]]
        name = "second"
    "#;

    /// Layers with a TOML file and then a JSON file.
    #[expect(
        clippy::unwrap_in_result,
        reason = "what can fail here is the test itself"
    )]
    fn files(toml: &str, json: &Value) -> Result<Read<Settings>> {
        let folder = tempfile::tempdir().unwrap();
        let [first, second] = ["a.toml", "b.json"].map(|name| folder.path().join(name));
        fs::write(&first, toml).unwrap();
        fs::write(&second, json.to_string()).unwrap();
        Layers::new().file(&first).file(&second).read()
    }

    fn toml() -> Layers {
        let folder = tempfile::tempdir().unwrap();
        let file = folder.path().join("a.toml");
        fs::write(&file, TOML).unwrap();
        // Read here, as the folder goes.
        let read: Value = Layers::new().file(&file).read().unwrap().settings;
        read.as_object()
            .unwrap()
            .iter()
            .fold(Layers::new(), |layers, (name, value)| {
                layers.set(name, value.clone()).unwrap()
            })
    }

    #[test]
    fn a_later_layer_wins_and_tables_are_merged() {
        let read = files(
            TOML,
            &json!({"count": 4, "inner": {"b": null, "c": 7}, "list": []}),
        );
        let Read { settings, unread } = read.unwrap();
        assert_eq!(unread, [""; 0]);
        assert_eq!(settings.count, 4);
        let inner = [("a", Some(1)), ("b", None), ("c", Some(7))].map(|(k, v)| (k.into(), v));
        assert_eq!(settings.inner, BTreeMap::from(inner));
        assert_eq!(settings.list, []);
        // In the order they were added, whatever kind they are.
        let read: Read<Settings> = toml()
            .change("count=5")
            .and_then(|l| l.set("count", json!(6)))
            .and_then(Layers::read)
            .unwrap();
        assert_eq!(read.settings.count, 6);
        let read: Read<Settings> = Layers::new()
            .change("count=6")
            .and_then(|l| l.set("count", json!(5)))
            .and_then(Layers::read)
            .unwrap();
        assert_eq!(read.settings.count, 5);
    }

    #[test]
    fn a_file_after_a_change_wins_over_it() {
        let folder = tempfile::tempdir().unwrap();
        let file = folder.path().join("a.json");
        fs::write(&file, json!({"count": 8}).to_string()).unwrap();
        let layers = Layers::new().change("count=1").unwrap().file(&file);
        assert_eq!(layers.read::<Settings>().unwrap().settings.count, 8);
    }

    #[test]
    fn a_change_is_json_or_text_and_may_point_into_a_list() {
        let read: Read<Settings> = toml()
            .change("list[1].name=other")
            .and_then(|l| l.change("inner.a=9"))
            .and_then(|l| l.change("share=0.25"))
            .and_then(Layers::read)
            .unwrap();
        let names: Vec<_> = read.settings.list.iter().map(|i| &*i.name).collect();
        assert_eq!(names, ["first", "other"]);
        assert_eq!(read.settings.inner["a"], Some(9));
        assert_eq!(read.settings.inner["b"], Some(2));
        assert!((read.settings.share - 0.25).abs() < 1e-12);
        assert!(toml().change("count").is_err());
    }

    #[test]
    fn the_environment_is_read_under_a_prefix() {
        let variables = [
            ("RHEON_COUNT", "7"),
            ("RHEON_INNER__A", "8"),
            ("OTHER_COUNT", "9"),
            ("RHEON_TYPO", "x"),
        ];
        let variables = variables.map(|(k, v)| (k.into(), v.into()));
        let read: Read<Settings> = toml()
            .environment("RHEON_", variables)
            .and_then(Layers::read)
            .unwrap();
        assert_eq!(
            (read.settings.count, read.settings.inner["a"]),
            (7, Some(8))
        );
        assert_eq!(read.unread, ["typo"]);
    }

    #[test]
    fn nothing_is_converted() {
        for value in [json!(2.7), json!("3"), json!(true), json!(-1), json!(null)] {
            let error = files(TOML, &json!({ "count": value })).unwrap_err();
            assert_matches!(error, Error::Setting { path, .. } if path == "count");
        }
        let error = files(TOML, &json!({"list": [{"name": "a"}, {"name": 1}]})).unwrap_err();
        assert_matches!(error, Error::Setting { path, .. } if path == "list[1].name");
        let large = toml()
            .set("large", json!(u64::MAX))
            .unwrap()
            .read::<Settings>();
        assert_eq!(large.unwrap().settings.large, u64::MAX);
    }

    #[test]
    fn what_nobody_read_is_listed() {
        let more = json!({"colour": 1, "list": [{"name": "a", "size": 2}], "Count": 3});
        let mut unread = files(TOML, &more).unwrap().unread;
        unread.sort();
        assert_eq!(unread, ["Count", "colour", "list.0.size"]);
        let none = strictly::<Settings>(&json!({"count": 1})).unwrap();
        assert_eq!(none.unread, [""; 0]);
    }

    #[test]
    fn a_files_names_arent_paths() {
        let mut unread = files(TOML, &json!({"inner.a": 5, "list[0].name": "x"}));
        unread.as_mut().unwrap().unread.sort();
        let Read { settings, unread } = unread.unwrap();
        assert_eq!(settings.inner["a"], Some(1));
        assert_eq!(settings.list[0].name, "first");
        assert_eq!(unread, ["inner.a", "list[0].name"]);
    }

    #[test]
    fn a_parse_failure_is_distinct_from_an_invalid_setting() {
        assert_matches!(
            Layers::new().toml("[").read::<Settings>(),
            Err(Error::BuiltIn(source)) if matches!(*source,Error::Parse(_))
        );
        assert_matches!(toml().set("count", json!(false)).unwrap().read::<Settings>(), Err(Error::Setting { path, .. }) if path == "count");
    }

    #[test]
    fn a_change_of_no_path_is_an_error() {
        for path in ["list[0.name", "a..b", ""] {
            assert_matches!(toml().set(path, json!(1)), Err(Error::Path { path: p, .. }) if p == path);
        }
        let variables = [("RHEON_A[", "1")].map(|(k, v)| (k.into(), v.into()));
        assert!(Layers::new().environment("RHEON_", variables).is_err());
    }

    #[derive(Debug, PartialEq, Deserialize, Serialize)]
    struct Room {
        gib: usize,
        #[serde(default)]
        slots: Option<u32>,
    }

    impl Section for Room {
        const NAME: &'static str = "store";
    }

    /// Another part's settings of the same section.
    #[derive(Debug, PartialEq, Deserialize, Serialize)]
    #[serde(default)]
    struct Kept {
        freed: usize,
        tuning: Tuning,
    }

    impl Default for Kept {
        fn default() -> Self {
            Self {
                freed: 7,
                tuning: Tuning::default(),
            }
        }
    }

    impl Section for Kept {
        const NAME: &'static str = "store";
    }

    #[derive(Debug, Default, PartialEq, Deserialize, Serialize)]
    #[serde(default)]
    struct Tuning {
        fast: bool,
    }

    #[test]
    fn a_section_is_read_alone_with_its_defaults() {
        let mut settings = (Layers::new().toml("[store]\ngib = 3\n[other]\na = 1"))
            .change("store.typo=1")
            .and_then(Layers::settings)
            .unwrap();
        assert_eq!(settings.unread(), ["other", "store"]);
        let room: Room = settings.section().unwrap();
        assert_eq!(
            room,
            Room {
                gib: 3,
                slots: None
            }
        );
        assert_eq!(settings.unread(), ["other", "store.typo"]);
        assert_eq!(
            settings.as_read(),
            json!({"store": {"gib": 3, "slots": null}})
        );
        assert!(settings.has("store.typo") && settings.has("other"));
        assert!(!settings.has("store.slots") && !settings.has("none.at.all"));
        // Not given, it has its defaults, or names what has none.
        let mut none = Layers::new().settings().unwrap();
        assert_eq!(none.section::<Kept>().unwrap(), Kept::default());
        let error = none.section::<Room>().unwrap_err();
        assert_matches!(error, Error::Setting { path, .. } if path == "store");
        assert_eq!(none.unread(), [""; 0]);
        // Nothing is converted, and the whole path is named.
        let wrong = Layers::new().change("store.gib=2.5").unwrap();
        let error = wrong.settings().unwrap().section::<Room>().unwrap_err();
        assert_matches!(error, Error::Setting { path, .. } if path == "store.gib");
    }

    #[test]
    fn parts_that_share_a_section_read_it_together() {
        let given = "[store]\ngib = 3\nfreed = 5\ntypo = 1\ntuning = { fast = true, slow = true }";
        let given = || Layers::new().toml(given).settings().unwrap();
        // In either order: one reads what the other doesn't.
        let (mut one, mut two) = (given(), given());
        one.section::<Room>().unwrap();
        assert_eq!(one.unread(), ["store.freed", "store.tuning", "store.typo"]);
        let kept: Kept = one.section().unwrap();
        assert!(kept.freed == 5 && kept.tuning.fast);
        two.section::<Kept>().unwrap();
        two.section::<Room>().unwrap();
        for settings in [one, two] {
            assert_eq!(settings.unread(), ["store.tuning.slow", "store.typo"]);
            assert_eq!(
                settings.as_read(),
                json!({"store": {"gib": 3, "slots": null, "freed": 5, "tuning": {"fast": true}}})
            );
        }
    }

    /// A third part's settings of the same section, some in a table that [`Kept`] reads too.
    #[derive(Debug, Default, PartialEq, Deserialize, Serialize)]
    #[serde(default)]
    struct Tuned {
        tuning: Slow,
    }

    impl Section for Tuned {
        const NAME: &'static str = "store";
    }

    #[derive(Debug, Default, PartialEq, Deserialize, Serialize)]
    #[serde(default)]
    struct Slow {
        slow: bool,
    }

    #[test]
    fn parts_that_share_a_table_of_a_section_are_both_reported() {
        let given = "[store]\ntuning = { fast = true, slow = true, odd = 1 }";
        let given = || Layers::new().toml(given).settings().unwrap();
        let (mut one, mut two) = (given(), given());
        one.section::<Kept>().unwrap();
        one.section::<Tuned>().unwrap();
        two.section::<Tuned>().unwrap();
        two.section::<Kept>().unwrap();
        for settings in [one, two] {
            assert_eq!(settings.unread(), ["store.tuning.odd"]);
            assert_eq!(
                settings.as_read(),
                json!({"store": {"freed": 7, "tuning": {"fast": true, "slow": true}}})
            );
        }
    }

    #[test]
    fn a_number_that_json_has_not_is_an_error() {
        for (line, what) in [
            ("share = nan", "share"),
            ("inner = { a = [1, inf] }", "inner.a"),
        ] {
            let error = files(&format!("count = 1\n{line}"), &json!({})).unwrap_err();
            let Error::File { source, .. } = error else {
                panic!("expected a file error, got {error}");
            };
            assert_matches!(*source, Error::NonFinite { path, value } if path == what && !value.is_finite());
        }
    }

    #[test]
    fn a_missing_file_is_an_error() {
        let error = Layers::new()
            .file(Path::new("no/such.json"))
            .read::<Settings>()
            .unwrap_err();
        assert_matches!(error, Error::File { path, source } if path == Path::new("no/such.json") && matches!(*source, Error::Parse(_)));
    }

    /// Two sections of a host, as parts read them.
    #[derive(Debug, PartialEq, Deserialize, serde::Serialize)]
    #[serde(default)]
    struct Waking {
        awake: bool,
        launch: u32,
    }

    impl Default for Waking {
        fn default() -> Self {
            Self {
                awake: false,
                launch: 50,
            }
        }
    }

    impl Section for Waking {
        const NAME: &'static str = "host";
    }

    #[derive(Debug, Default, PartialEq, Deserialize, serde::Serialize)]
    #[serde(default)]
    struct Freed {
        keep: u32,
    }

    impl Section for Freed {
        const NAME: &'static str = "store";
    }

    fn sections(toml: &'static str) -> super::Settings {
        Layers::new().toml(toml).settings().unwrap()
    }

    #[test]
    fn a_things_own_settings_are_over_those_of_all() {
        let mut settings = sections(
            "[host]\nawake = true\nlaunch = 7\ntypo = 1\n[store]\nkeep = 3\n\
             [devices.gpu.host]\nlaunch = 9\nwrong = 2\n[devices.gpu.other]\nx = 1\n[devices.arc.host]\nlaunch = 1",
        );

        // One with settings of its own, and one without.
        let gpu = settings
            .over("devices", "gpu", <(Waking, Freed)>::read)
            .unwrap();
        let (awake, launch) = (true, 9);
        assert_eq!(gpu, (Waking { awake, launch }, Freed { keep: 3 }));
        assert_eq!(
            settings.as_read(),
            json!({"devices": {"gpu": {
                "host": {"awake": true, "launch": 9}, "store": {"keep": 3},
            }}})
        );
        let cores = settings.over("devices", "cores", Waking::read).unwrap();
        assert_eq!(cores, Waking { awake, launch: 7 });
        assert_eq!(
            settings.as_read()["host"],
            json!({"awake": true, "launch": 7})
        );

        // What nobody read is told where it was given: also all that is for a thing that isn't there.
        let unread = [
            "devices.arc",
            "devices.gpu.host.wrong",
            "devices.gpu.other",
            "host.typo",
        ];
        assert_eq!(settings.unread(), unread);
    }

    #[test]
    fn two_parts_read_a_things_own_settings_each() {
        let mut settings =
            sections("[devices.gpu.host]\nlaunch = 9\n[devices.gpu.store]\nkeep = 4");
        let host = settings.over("devices", "gpu", Waking::read).unwrap();
        assert_eq!(host.launch, 9);
        assert_eq!(settings.unread(), ["devices.gpu.store"]);
        let kept = settings.over("devices", "gpu", Freed::read).unwrap();
        assert_eq!(kept.keep, 4);
        assert_eq!(settings.unread(), [""; 0]);
        assert_eq!(settings.as_read()["devices"]["gpu"]["host"]["launch"], 9);
    }

    #[test]
    fn settings_for_things_that_nobody_reads_are_unread_whole() {
        let mut settings = sections("[devices.gpu.host]\nlaunch = 9");
        let read = Waking::read(&mut settings).unwrap();
        assert_eq!(read, Waking::default());
        assert_eq!(settings.unread(), ["devices"]);
        let gpu = sections("devices.gpu = 3").over("devices", "gpu", Waking::read);
        assert_matches!(gpu, Err(Error::Table(_)));
    }

    /// A section whose list has tables, read by two parts: each reads a name of its own in them.
    #[derive(Debug, PartialEq, Deserialize, serde::Serialize)]
    struct First {
        list: Vec<BTreeMap<String, u32>>,
    }

    impl Section for First {
        const NAME: &'static str = "store";
    }

    #[derive(Debug, PartialEq, Deserialize, serde::Serialize)]
    struct Named {
        list: Vec<Of>,
    }

    #[derive(Debug, PartialEq, Deserialize, serde::Serialize)]
    struct Of {
        a: u32,
    }

    impl Section for Named {
        const NAME: &'static str = "store";
    }

    /// What is unread in a list is told of who gave the list; one that is under another's stays unread if whoever read it left it so,
    /// whichever comes first.
    #[test]
    fn what_a_list_has_unread_is_told_where_it_was_given() {
        let given = "[[store.list]]\na = 1\ntypo = 2\n[[devices.gpu.store.list]]\na = 3\nwrong = 4";
        let own = ["devices.gpu.store.list.0.wrong"];
        let all = ["devices.gpu.store.list.0.wrong", "store.list.0.typo"];

        let mut settings = sections(given);
        let gpu = settings.over("devices", "gpu", Named::read).unwrap();
        assert_eq!(gpu.list, [Of { a: 3 }]);
        assert_eq!(settings.unread(), own);
        Named::read(&mut settings).unwrap();
        assert_eq!(settings.unread(), all);

        let mut settings = sections(given);
        Named::read(&mut settings).unwrap();
        settings.over("devices", "gpu", Named::read).unwrap();
        assert_eq!(settings.unread(), all);

        // Given for all alone, it is all's, whoever reads it.
        let mut settings =
            sections("[[store.list]]\na = 1\ntypo = 2\n[devices.gpu.host]\nawake = true");
        settings.over("devices", "gpu", Named::read).unwrap();
        assert_eq!(settings.unread(), ["devices.gpu.host", "store.list.0.typo"]);
        settings.over("devices", "gpu", First::read).unwrap();
        assert_eq!(settings.unread(), ["devices.gpu.host"]);
    }

    /// A name with a dot in it is one name.
    #[test]
    fn a_name_may_have_a_dot() {
        let mut settings = sections("[devices.gpu.host]\n\"a.b\" = 1\n[host]\n\"c.d\" = 1");
        settings.over("devices", "gpu", Waking::read).unwrap();
        assert_eq!(settings.unread(), ["devices.gpu.host.a.b", "host.c.d"]);
    }

    #[test]
    fn a_wrong_setting_is_named_where_it_was_given() {
        let wrong = |given| {
            let read = sections(given).over("devices", "gpu", <(Waking, Named)>::read);
            match read.unwrap_err() {
                Error::Setting { path, .. } => path,
                other => panic!("{other}"),
            }
        };
        let own = "[host]\nlaunch = 1\n[devices.gpu.host]\nlaunch = \"x\"";
        assert_eq!(wrong(own), "devices.gpu.host.launch");
        let all = "[host]\nlaunch = \"x\"\n[devices.gpu.host]\nawake = true";
        assert_eq!(wrong(all), "host.launch");
        let list = "[[store.list]]\na = 1\n[[devices.gpu.store.list]]\na = \"x\"";
        assert_eq!(wrong(list), "devices.gpu.store.list[0].a");

        // Nor is a value read as a table of things.
        let none = sections("devices = 3").over("devices", "gpu", Waking::read);
        assert_matches!(none, Err(Error::Table(_)));
    }

    /// What is left unread is the same in whatever order parts read.
    #[test]
    fn readers_may_come_in_any_order() {
        /// Leaves all of the table unread.
        #[derive(Deserialize, serde::Serialize)]
        struct Room {
            gib: u32,
        }

        /// Reads one of its two names.
        #[derive(Deserialize, serde::Serialize)]
        struct Tuned<T> {
            tuning: T,
        }
        #[derive(Deserialize, serde::Serialize)]
        struct Fast {
            fast: u32,
        }
        #[derive(Deserialize, serde::Serialize)]
        struct Slow {
            slow: u32,
        }

        impl Section for Room {
            const NAME: &'static str = "store";
        }
        impl Section for Tuned<Fast> {
            const NAME: &'static str = "store";
        }
        impl Section for Tuned<Slow> {
            const NAME: &'static str = "store";
        }

        let room = |settings: &mut super::Settings| {
            Room::read(settings).unwrap();
        };
        let fast = |settings: &mut super::Settings| {
            let own = settings.over("devices", "gpu", Tuned::<Fast>::read);
            own.unwrap();
        };
        let slow = |settings: &mut super::Settings| {
            Tuned::<Slow>::read(settings).unwrap();
        };
        let parts: [&dyn Fn(&mut super::Settings); 3] = [&room, &fast, &slow];
        for order in [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ] {
            let mut settings = sections(
                "[store]\ngib = 1\ntuning = { fast = 2, slow = 3 }\n[devices.gpu.store.tuning]\nfast = 4",
            );
            for part in order {
                parts[part](&mut settings);
            }
            // The device had its own, and nobody else asked for it.
            assert_eq!(settings.unread(), ["store.tuning.fast"], "{order:?}");
        }
    }

    /// Two parts that read a list's tables each are both told, whichever comes first.
    #[test]
    fn what_parts_read_of_a_list_is_told_together() {
        let read = json!([{"a": 1, "b": 2}]);
        for named_first in [false, true] {
            let mut settings = sections("[[devices.gpu.store.list]]\na = 1\nb = 2");
            let named = |settings: &mut super::Settings| {
                settings.over("devices", "gpu", Named::read).unwrap();
            };
            if named_first {
                named(&mut settings);
            }
            settings.over("devices", "gpu", First::read).unwrap();
            if !named_first {
                named(&mut settings);
            }
            assert_eq!(settings.as_read()["devices"]["gpu"]["store"]["list"], read);
        }
    }

    /// A wrong setting whose name has a dot is told where it was given as well.
    #[test]
    fn a_wrong_setting_may_have_a_dot_in_its_name() {
        #[derive(Debug, Deserialize, serde::Serialize)]
        struct Counts(BTreeMap<String, u32>);

        impl Section for Counts {
            const NAME: &'static str = "host";
        }

        let given = "[host]\n\"a.b\" = 1\n[devices.gpu.host]\n\"a.b\" = \"x\"";
        let read = sections(given).over("devices", "gpu", Counts::read);
        assert_matches!(read, Err(Error::Setting { path, .. }) if path == "devices.gpu.host.a.b");
    }

    /// Weights by name are read as a list in the names' order, and told as they were given.
    #[test]
    fn a_list_may_be_given_by_name() {
        #[derive(Debug, PartialEq, Deserialize, serde::Serialize)]
        #[serde(default)]
        #[derive(Default)]
        struct Placed {
            weights: Vec<f64>,
            rooms: Vec<usize>,
        }

        impl Section for Placed {
            const NAME: &'static str = "placement";
        }

        let names = ["desk.gpu", "desk.cores"].map(str::to_owned);
        let read = |given| {
            let mut settings = sections(given);
            let read = settings.by_name("placement", &["weights", "rooms"], &names, Placed::read);
            (read, settings)
        };
        let (placed, settings) =
            read("[placement]\nweights = { \"desk.cores\" = 0.5 }\nrooms = [3, 4]\ntypo = 1");
        let (weights, rooms) = (vec![0.0, 0.5], vec![3, 4]);
        assert_eq!(placed.unwrap(), Placed { weights, rooms });
        assert_eq!(
            settings.as_read()["placement"]["weights"],
            json!({"desk.cores": 0.5})
        );
        assert_eq!(settings.unread(), ["placement.typo"]);

        let (none, _) = read("");
        assert_eq!(none.unwrap(), Placed::default());
        let (wrong, _) = read("[placement]\nrooms = { \"desk.arc\" = 1 }");
        assert_matches!(wrong, Err(Error::Named { path, name, .. }) if path == "placement.rooms" && name == "desk.arc");
        // What is in a table is held to what a list holds.
        let (wrong, _) = read("[placement]\nrooms = { \"desk.gpu\" = 1.5 }");
        assert_matches!(wrong, Err(Error::Setting { .. }));
    }
}
