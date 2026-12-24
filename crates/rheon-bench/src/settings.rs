//! What to run: files in layers, then strictly into these.

use std::{collections::BTreeMap, path::PathBuf};

use rheon_settings::{Layers, Read};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::{ConfigError, Result, protocol::Samples};

/// Everything that a run needs.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Settings {
    /// Engines, by name.
    #[serde(rename = "engine")]
    pub engines: BTreeMap<String, EngineSettings>,
    /// Kinds of cases, by name. A kind that isn't here has no inputs of its own, and isn't checked.
    #[serde(default, rename = "kind")]
    pub kinds: BTreeMap<String, KindSettings>,
    /// What is timed.
    #[serde(rename = "case")]
    pub cases: Vec<CaseSettings>,
    /// Pairs of engines that are compared: what the second's time is, as a share of the first's. An engine may be compared with
    /// itself.
    pub compare: Vec<[String; 2]>,
    /// How.
    #[serde(default)]
    pub run: RunSettings,
    /// On what.
    #[serde(default)]
    pub host: HostSettings,
}

/// An engine's program.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EngineSettings {
    /// The program, and its arguments.
    pub command: Vec<String>,
    /// Its environment, beside the driver's.
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    /// Whether it measures more than elapsed time, which costs time. Then it's compared with nobody.
    #[serde(default)]
    pub diagnostic: bool,
}

/// The programs of a kind of cases.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct KindSettings {
    /// Makes the inputs. Called with a file that holds the case, and the folder to fill.
    #[serde(default)]
    pub generate: Option<Vec<String>>,
    /// Checks outputs. Called with a file that holds the case, and one that holds the list of an engine's
    /// [`Output`](crate::protocol::Output)s. Answers a
    /// [`Verdict`](crate::protocol::Verdict).
    #[serde(default)]
    pub check: Option<Vec<String>>,
    /// Ids of the samples whose outputs are checked. The first, the one in the middle and the last, if none are given.
    #[serde(default)]
    pub keep: Vec<usize>,
}

/// A case, or several.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CaseSettings {
    /// Its name in the report.
    pub name: String,
    /// What an engine has to do.
    pub kind: String,
    /// Sizes and settings of the kind.
    #[serde(default)]
    pub with: Value,
    /// Samples of a block.
    pub samples: Samples,
    /// Settings that have several values, by their path in the case (`samples.gap_us`, `with.sizes.rows`). Each combination is a
    /// case.
    #[serde(default)]
    pub sweep: BTreeMap<String, Vec<Value>>,
}

/// How a comparison is run.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RunSettings {
    /// Blocks per pair and case.
    pub blocks: usize,
    /// Decides the order of blocks.
    pub seed: u64,
    /// The share of the time that is worth it.
    pub worth: f64,
    /// How long a program may take to answer, in seconds.
    pub timeout_s: u64,
    /// How long to wait before each half of a block, so that all start alike, in milliseconds.
    pub settle_ms: u64,
    /// Where inputs are kept, so that they are made once.
    pub inputs: PathBuf,
}

impl Default for RunSettings {
    fn default() -> Self {
        Self {
            blocks: 10,
            seed: 1,
            worth: 0.05,
            timeout_s: 600,
            settle_ms: 0,
            inputs: "bench-inputs".into(),
        }
    }
}

/// What is recorded about the host, and when it is too busy.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct HostSettings {
    /// A command that is run beside the whole run. Its output is kept.
    #[serde(default)]
    pub sampler: Option<Vec<String>>,
    /// The highest load (of the last minute) that a run may start with.
    #[serde(default)]
    pub max_load: Option<f64>,
}

impl Settings {
    /// Reads `files`, then `changes` (`path=value`, where a value is JSON, or else text). A later one wins. Returns what nobody
    /// read, too.
    pub fn read(files: &[PathBuf], changes: &[String]) -> Result<(Self, Vec<String>)> {
        let layers = files.iter().fold(Layers::new(), |l, file| l.file(file));
        let layers = changes
            .iter()
            .try_fold(layers, |l, change| l.change(change))?;
        let Read { settings, unread } = layers.read::<Self>()?;
        settings.all_cases()?;
        Ok((settings, unread))
    }

    fn validate(&self) -> Result<()> {
        let mut named = self.compare.iter().flatten();
        if let Some(name) = named.find(|name| !self.engines.contains_key(*name)) {
            return Err(ConfigError::Engine(name.clone()).into());
        }
        let worth = self.run.worth;
        if !(0.0..1.0).contains(&worth) {
            return Err(ConfigError::Worth(worth).into());
        }
        Ok(())
    }

    /// Ids of the samples of `case` whose outputs are checked.
    pub fn keep(&self, case: &CaseSettings) -> Vec<usize> {
        let kept = self.kinds.get(&case.kind).map_or(&[][..], |k| &k.keep);
        if !kept.is_empty() {
            return kept.into();
        }
        let total = case.samples.total();
        let mut ids = vec![0, total / 2, total.saturating_sub(1)];
        ids.dedup();
        ids
    }

    /// Every case, one per combination of swept settings. Fails if any of the settings makes no sense.
    pub fn all_cases(&self) -> Result<Vec<CaseSettings>> {
        self.validate()?;
        let mut all = Vec::new();
        for case in &self.cases {
            all.extend(swept(case)?);
        }
        for case in &all {
            let samples = case.samples;
            let total = samples.warm_up.checked_add(samples.timed);
            let total =
                total
                    .filter(|_| samples.timed > 0)
                    .ok_or_else(|| ConfigError::Samples {
                        case: case.name.clone(),
                        samples,
                    })?;
            let mut ids = self.keep(case);
            ids.sort_unstable();
            let twice = ids.windows(2).any(|w| w[0] == w[1]);
            if twice || ids.last().is_some_and(|id| *id >= total) {
                return Err(ConfigError::Keep {
                    case: case.name.clone(),
                    ids,
                    total,
                }
                .into());
            }
        }
        let mut names: Vec<_> = all.iter().map(|c| &c.name).collect();
        names.sort();
        match names.windows(2).find(|w| w[0] == w[1]) {
            Some(twice) => Err(ConfigError::Duplicate(twice[0].clone()).into()),
            None => Ok(all),
        }
    }
}

fn swept(case: &CaseSettings) -> Result<Vec<CaseSettings>> {
    let mut plain = case.clone();
    plain.sweep.clear();
    let mut all = vec![plain];
    for (path, values) in &case.sweep {
        let mut next = Vec::new();
        for (case, value) in all
            .iter()
            .flat_map(|case| values.iter().map(move |value| (case, value)))
        {
            next.push(changed(case, path, value)?);
        }
        all = next;
    }
    Ok(all)
}

/// `case` with the setting at `path`, which it must have, changed to `value`.
fn changed(case: &CaseSettings, path: &str, value: &Value) -> Result<CaseSettings> {
    let mut document = serde_json::to_value(case)?;
    let mut at = &mut document;
    for step in path.split('.') {
        at = at
            .as_object_mut()
            .and_then(|table: &mut Map<_, _>| table.get_mut(step))
            .ok_or_else(|| ConfigError::Missing {
                case: case.name.clone(),
                path: path.into(),
            })?;
    }
    *at = value.clone();
    let mut changed: CaseSettings =
        serde_json::from_value(document).map_err(|source| ConfigError::Override {
            path: path.into(),
            value: Box::new(value.clone()),
            source,
        })?;
    changed.name = format!("{} {path}={value}", case.name);
    Ok(changed)
}

#[cfg(test)]
mod tests {
    use crate::Error;
    use rheon_settings::Error as SettingsError;
    use std::assert_matches;
    use std::fs;

    use super::*;

    const DOCUMENT: &str = r#"
        compare = [["a", "b"], ["a", "a"]]

        [engine.a]
        command = ["engine", "a"]

        [engine.b]
        command = ["engine", "b"]
        env = { FAST = "1" }

        [[case]]
        name = "first"
        kind = "work"
        samples = { warm_up = 2, timed = 5, gap_us = 0 }

        [case.with.sizes]
        rows = 1
        shape = [1, 2]

        [case.sweep]
        "samples.gap_us" = [0, 3000]
        "with.sizes.rows" = [1, 8]
    "#;

    fn read(document: &str, changes: &[&str]) -> Result<(Settings, Vec<String>)> {
        let folder = tempfile::tempdir()?;
        let file = folder.path().join("bench.toml");
        fs::write(&file, document)?;
        let changes: Vec<String> = changes.iter().map(|c| (*c).into()).collect();
        Settings::read(&[file], &changes)
    }

    #[test]
    fn every_combination_of_swept_settings_is_a_case() {
        let (settings, unread) = read(DOCUMENT, &[]).unwrap();
        assert_eq!(unread, [""; 0]);
        let cases = settings.all_cases().unwrap();
        let of = |c: &CaseSettings| (c.samples.gap_us, c.with["sizes"]["rows"].as_u64().unwrap());
        assert_eq!(
            cases.iter().map(of).collect::<Vec<_>>(),
            [(0, 1), (0, 8), (3000, 1), (3000, 8)]
        );
        assert_eq!(cases[1].name, "first samples.gap_us=0 with.sizes.rows=8");
        // A list that isn't swept is a setting.
        assert_eq!(cases[3].with["sizes"]["shape"], serde_json::json!([1, 2]));
    }

    #[test]
    fn a_later_layer_wins() {
        let changes = ["run.blocks=4", "run.worth=0.1", "run.inputs=somewhere"];
        let (settings, _) = read(DOCUMENT, &changes).unwrap();
        assert_eq!((settings.run.blocks, settings.run.seed), (4, 1));
        assert!((settings.run.worth - 0.1).abs() < 1e-12);
        assert_eq!(settings.run.inputs, PathBuf::from("somewhere"));
    }

    #[test]
    fn a_wrong_setting_is_named_and_an_unread_one_listed() {
        let wrong = DOCUMENT.replace("timed = 5", "timed = 5.7");
        assert_matches!(read(&wrong, &[]), Err(Error::Settings(SettingsError::Setting { path, .. })) if path == "case[0].samples.timed");
        let more = DOCUMENT.replace("compare =", "colour = 1\ncompare =");
        assert_eq!(read(&more, &[]).unwrap().1, ["colour"]);
        assert_eq!(read(DOCUMENT, &["run.bloks=3"]).unwrap().1, ["run.bloks"]);
    }

    #[test]
    fn settings_that_mean_nothing_are_refused() {
        for (old, new) in [
            ("[\"a\", \"a\"]", "[\"a\", \"c\"]"),
            ("timed = 5", "timed = 0"),
        ] {
            assert!(read(&DOCUMENT.replace(old, new), &[]).is_err(), "{new}");
        }
        assert!(read(DOCUMENT, &["run.worth=1.5"]).is_err());
        assert!(read(DOCUMENT, &["run.worth"]).is_err());
        assert!(read(&DOCUMENT.replace("with.sizes.rows", "with.rows"), &[]).is_err());
        // Also where a sweep makes it so.
        let none = DOCUMENT.replace(
            "\"samples.gap_us\" = [0, 3000]",
            "\"samples.timed\" = [5, 0]",
        );
        assert!(read(&none, &[]).is_err());
        for keep in ["[6]", "[0, 6]", "[]"] {
            let kind = format!("[kind.work]\nkeep = {keep}\n[[case]]");
            read(&DOCUMENT.replace("[[case]]", &kind), &[]).unwrap();
        }
        for keep in ["[7]", "[2, 2]"] {
            let kind = format!("[kind.work]\nkeep = {keep}\n[[case]]");
            assert!(
                read(&DOCUMENT.replace("[[case]]", &kind), &[]).is_err(),
                "{keep}"
            );
        }
        let (mut settings, _) = read(DOCUMENT, &[]).unwrap();
        settings.cases[0].samples.warm_up = usize::MAX;
        assert!(settings.all_cases().is_err());
        let (mut settings, _) = read(DOCUMENT, &[]).unwrap();
        settings.cases.push(settings.cases[0].clone());
        assert!(settings.all_cases().is_err());
    }
}
