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

    /// Adds settings that are read already, as a file of them would be.
    pub fn table(self, table: serde_json::Map<String, Value>) -> Result<Self> {
        let table = plain(Value::Object(table))?;
        Ok(self.with(Layer::Table(table)))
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
                Layer::Table(table) => merge(&mut all, table),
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

/// Merged layers, read section by section ([`Layers::settings`]); none given, if made by [`Default`].
#[derive(Clone, Debug, Default)]
pub struct Settings {
    given: serde_json::Map<String, Value>,
    /// The sections read so far, by name.
    read: BTreeMap<&'static str, Found>,
}

/// The way to a setting, a name or an index a step.
pub type Steps = Vec<String>;

/// What was read of a section.
#[derive(Clone, Debug)]
struct Found {
    /// The settings, with their defaults.
    settings: Value,
    /// Those given that no part has read.
    unread: Vec<Steps>,
}

impl Settings {
    /// Reads the section `S`, strictly. Parts may share one: then what none of them reads is unread.
    pub fn section<S: Section>(&mut self) -> Result<S> {
        let given = self.given.get(S::NAME).cloned();
        let given = given.unwrap_or_else(|| serde_json::Map::new().into());
        // Under its name, so that paths are whole.
        let document = Value::Object([(S::NAME.to_owned(), given)].into_iter().collect());
        let (mut settings, unread) = tracked::<BTreeMap<String, S>>(&document)?;
        let section = (settings.remove(S::NAME)).ok_or(Error::Missing(S::NAME))?;
        let settings = serde_json::to_value(&section).map_err(|source| Error::Serialize {
            section: S::NAME,
            source,
        })?;
        let found = Found { settings, unread };
        let found = match self.read.remove(S::NAME) {
            Some(before) => before.and(found),
            None => found,
        };
        self.read.insert(S::NAME, found);
        Ok(section)
    }

    /// Every section read so far, including the default values. Sections without any settings are left out.
    pub fn as_read(&self) -> Value {
        (self.read.iter())
            .filter(|(_, found)| !found.settings.is_null())
            .map(|(&name, found)| (name.to_owned(), found.settings.clone()))
            .collect()
    }

    /// Paths of the settings given that nobody has read so far, sorted: a section that nobody asked for by its name alone.
    pub fn unread(&self) -> Vec<String> {
        let unread = self.steps_unread();
        let mut unread: Vec<_> = unread.iter().map(|steps| steps.join(".")).collect();
        unread.sort();
        unread
    }

    fn steps_unread(&self) -> Vec<Steps> {
        let unread = (self.given.keys()).flat_map(|name| match self.read.get(name.as_str()) {
            Some(found) => found.unread.clone(),
            None => vec![vec![name.clone()]],
        });
        unread.collect()
    }
}

/// The ways to what is in each of `settings` and that none of them has read so far, sorted: of a section that one didn't ask for and something in
/// it that another left, the latter.
pub fn unread_by_all<'a>(settings: impl IntoIterator<Item = &'a Settings>) -> Vec<Steps> {
    let unread = settings.into_iter().map(Settings::steps_unread);
    let unread = unread.reduce(|one, two| shared(&one, &two).cloned().collect());
    let unread: BTreeSet<_> = unread.into_iter().flatten().collect();
    unread.into_iter().collect()
}

impl Found {
    /// What two parts read of a section, together.
    fn and(mut self, other: Self) -> Self {
        if !other.settings.is_null() {
            beside(&mut self.settings, other.settings);
        }

        // Unread by both.
        let unread: BTreeSet<_> = shared(&self.unread, &other.unread).cloned().collect();
        Self {
            settings: self.settings,
            unread: unread.into_iter().collect(),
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

/// Reads `value` without converting anything.
pub fn strictly<T: DeserializeOwned>(value: &Value) -> Result<Read<T>> {
    let (settings, unread) = tracked(value)?;
    let unread = unread.iter().map(|steps| steps.join(".")).collect();
    Ok(Read { settings, unread })
}

/// The same, with the way to each value that nobody read.
fn tracked<T: DeserializeOwned>(value: &Value) -> Result<(T, Vec<Steps>)> {
    let mut unread = Vec::new();
    let mut note = |path: serde_ignored::Path<'_>| unread.push(steps_to(&path));
    let mut track = serde_path_to_error::Track::new();
    let layered = serde_path_to_error::Deserializer::new(value, &mut track);
    let settings: result::Result<T, _> = serde_ignored::deserialize(layered, &mut note);
    match settings {
        Ok(settings) => Ok((settings, unread)),
        Err(source) => Err(Error::Setting {
            path: track.path().to_string(),
            source,
        }),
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
    /// The same, read already.
    Table(config::Value),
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

    /// Of settings that several read, each its own sections of them, a mistake is what none of them read.
    #[test]
    fn what_none_of_several_read_is_told() {
        #[derive(Deserialize, Serialize)]
        struct Room {
            gib: u32,
        }
        impl Section for Room {
            const NAME: &'static str = "store";
        }
        #[derive(Deserialize, Serialize)]
        struct Link {
            d: u32,
        }
        impl Section for Link {
            const NAME: &'static str = "link";
        }

        let layers =
            Layers::new().toml("[store]\ngib = 1\ntypo = 1\n[\"a.b\"]\nc = 1\n[link]\nd = 1");
        let given = layers.settings().unwrap();
        let (mut one, mut two) = (given.clone(), given);
        one.section::<Room>().unwrap();
        two.section::<Link>().unwrap();

        let unread = unread_by_all([&one, &two]);
        assert_eq!(unread, [vec!["a.b"], vec!["store", "typo"]]);
        assert_eq!(unread_by_all([&two]), [vec!["a.b"], vec!["store"]]);
        assert_eq!(unread_by_all([]), [[""; 0]; 0]);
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

    /// Two parts that read a list's tables each, a name of its own in them, are both told, whichever comes first.
    #[test]
    fn what_parts_read_of_a_list_is_told_together() {
        /// Reads every name.
        #[derive(Debug, PartialEq, Deserialize, Serialize)]
        struct Every {
            list: Vec<BTreeMap<String, u32>>,
        }

        /// Reads one, and leaves the others unread.
        #[derive(Debug, PartialEq, Deserialize, Serialize)]
        struct One {
            list: Vec<Of>,
        }

        #[derive(Debug, PartialEq, Deserialize, Serialize)]
        struct Of {
            a: u32,
        }

        impl Section for Every {
            const NAME: &'static str = "store";
        }

        impl Section for One {
            const NAME: &'static str = "store";
        }

        for one_first in [false, true] {
            let given = Layers::new().toml("[[store.list]]\na = 1\nb = 2");
            let mut settings = given.settings().unwrap();
            if one_first {
                settings.section::<One>().unwrap();
                assert_eq!(settings.unread(), ["store.list.0.b"]);
            }
            settings.section::<Every>().unwrap();
            settings.section::<One>().unwrap();
            assert_eq!(
                settings.as_read()["store"]["list"],
                json!([{"a": 1, "b": 2}])
            );
            assert_eq!(settings.unread(), [""; 0]);
        }
    }

    /// A type that serializes to null adds nothing to the report, and doesn't remove what another type read from the same section.
    #[test]
    fn a_section_that_serializes_to_null_is_left_out() {
        /// Accepts any section and keeps none of it.
        #[derive(Clone, Deserialize, Serialize)]
        #[serde(from = "Value", into = "()")]
        struct Ignored;

        impl From<Value> for Ignored {
            fn from(_: Value) -> Self {
                Self
            }
        }

        impl From<Ignored> for () {
            fn from(_: Ignored) {}
        }

        impl Section for Ignored {
            const NAME: &'static str = "store";
        }

        let mut settings = Layers::new().toml("[store]\ngib = 3").settings().unwrap();
        settings.section::<Ignored>().unwrap();
        assert_eq!(settings.as_read(), json!({}));

        settings.section::<Room>().unwrap();
        settings.section::<Ignored>().unwrap();
        let expected = json!({"store": {"gib": 3, "slots": null}});
        assert_eq!(settings.as_read(), expected);
    }

    /// A name with a dot in it is one name.
    #[test]
    fn a_name_may_have_a_dot() {
        let given = Layers::new().toml("[store]\ngib = 3\n\"a.b\" = 1");
        let mut settings = given.settings().unwrap();
        settings.section::<Room>().unwrap();
        assert_eq!(settings.unread(), ["store.a.b"]);
    }
}
