//! Settings in layers, read strictly.
//!
//! A later layer wins. Tables are merged, other values replaced. No value is converted, so 2.7 isn't a count, and what no struct
//! read is listed. A date in TOML is text.

#![forbid(unsafe_code)]

use std::{
    error, fmt,
    path::{Path, PathBuf},
    result,
};

use config::{Config, ConfigError, File, FileFormat, Map, Source, ValueKind};
use serde::de::DeserializeOwned;
use serde_json::Value;

/// What went wrong, for a reader.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Error(String);

/// A result of this crate.
pub type Result<T, E = Error> = result::Result<T, E>;

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl error::Error for Error {}

impl From<ConfigError> for Error {
    fn from(error: ConfigError) -> Self {
        Self(error.to_string())
    }
}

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
        drop(Config::builder().set_override(path, value.clone())?);
        Ok(self.with(Layer::One(One(path.into(), value))))
    }

    /// Adds one setting, as `path=value`, where a value is JSON, or else text.
    pub fn change(self, change: &str) -> Result<Self> {
        let (path, value) = change
            .split_once('=')
            .ok_or_else(|| Error(format!("{change:?} isn't path=value")))?;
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
        let mut all = config::Value::from(Map::<String, config::Value>::new());
        for layer in self.0 {
            match layer {
                Layer::File(file) => {
                    merge(
                        &mut all,
                        read(&File::from(file.as_path()), &file.display())?,
                    );
                }
                Layer::Toml(text) => merge(
                    &mut all,
                    read(
                        &File::from_str(text, FileFormat::Toml),
                        &"settings built in",
                    )?,
                ),
                Layer::One(one) => one.collect_to(&mut all)?,
            }
        }
        strictly(&all.try_deserialize()?)
    }

    fn with(mut self, layer: Layer) -> Self {
        self.0.push(layer);
        self
    }
}

/// Reads `value` without converting anything.
pub fn strictly<T: DeserializeOwned>(value: &Value) -> Result<Read<T>> {
    let mut unread = Vec::new();
    let mut note = |path: serde_ignored::Path<'_>| unread.push(path.to_string());
    let mut track = serde_path_to_error::Track::new();
    let layered = serde_path_to_error::Deserializer::new(value, &mut track);
    let settings: result::Result<T, _> = serde_ignored::deserialize(layered, &mut note);
    match settings {
        Ok(settings) => Ok(Read { settings, unread }),
        Err(error) => Err(Error(format!("setting {}: {error}", track.path()))),
    }
}

#[derive(Clone, Debug)]
enum Layer {
    /// A file. Its names are names, also where they look like paths.
    File(PathBuf),
    /// The same, as text.
    Toml(&'static str),
    One(One),
}

fn read(source: &impl Source, name: &dyn fmt::Display) -> Result<config::Value> {
    let table = config::Value::from(source.collect()?);
    check_numbers(&table, &mut Vec::new()).map_err(|e| Error(format!("{name}: {e}")))?;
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
        ValueKind::Float(v) if !v.is_finite() => {
            Err(Error(format!("setting {} is {v}", path.join("."))))
        }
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
            _ => return Err(Error(format!("{n} is too large"))),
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
    use std::{collections::BTreeMap, fs};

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
            let error = files(TOML, &json!({ "count": value }))
                .unwrap_err()
                .to_string();
            assert!(error.starts_with("setting count: "), "{error}");
        }
        let error = files(TOML, &json!({"list": [{"name": "a"}, {"name": 1}]})).unwrap_err();
        assert!(error.to_string().contains("list[1].name"), "{error}");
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
    fn a_change_of_no_path_is_an_error() {
        for path in ["list[0.name", "a..b", ""] {
            assert!(toml().set(path, json!(1)).is_err(), "{path}");
        }
        let variables = [("RHEON_A[", "1")].map(|(k, v)| (k.into(), v.into()));
        assert!(Layers::new().environment("RHEON_", variables).is_err());
    }

    #[test]
    fn a_number_that_json_has_not_is_an_error() {
        for (line, what) in [
            ("share = nan", "share is NaN"),
            ("inner = { a = [1, inf] }", "inner.a is inf"),
        ] {
            let error = files(&format!("count = 1\n{line}"), &json!({})).unwrap_err();
            assert!(error.to_string().contains(what), "{error}");
        }
    }

    #[test]
    fn a_missing_file_is_an_error() {
        let error = Layers::new()
            .file(Path::new("no/such.json"))
            .read::<Settings>()
            .unwrap_err();
        assert!(error.to_string().contains("no/such.json"), "{error}");
    }
}
