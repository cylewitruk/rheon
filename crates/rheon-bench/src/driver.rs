//! Runs what the settings say.

use std::{
    collections::{BTreeMap, btree_map::Entry},
    fs::{self, File},
    io::{BufWriter, ErrorKind, Read as _, Write as _},
    path::{Path, PathBuf},
    thread,
    time::Duration,
};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest as _, Sha256};

use crate::{
    CaseSettings, Error, ProtocolError, Result, RunError, Settings, VERSION, error, host,
    process::{self, Running},
    protocol::{Case, Hello, Prepared, Ran, Reply, Request, Verdict},
    report,
    stats::{Draws, orders},
};

/// How a run is started.
#[derive(Clone, Debug, Default)]
pub struct Options {
    /// The folder for the results, which mustn't exist.
    pub to: PathBuf,
    /// Whether to run on a busy host.
    pub busy: bool,
}

/// How an engine did on a case.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "is", rename_all = "snake_case")]
pub enum Standing {
    /// Its results are within the limits.
    Right {
        /// What the checker said.
        verdict: Verdict,
    },
    /// Its results aren't. Its times count for nothing.
    Wrong {
        /// What the checker said.
        verdict: Verdict,
    },
    /// Nobody checks this kind.
    Unchecked,
    /// It can't run the case.
    NotRun {
        /// Why.
        why: String,
    },
    /// It didn't work.
    Failed {
        /// Why.
        why: String,
    },
}

impl Standing {
    /// Whether there are times that count.
    pub const fn counts(&self) -> bool {
        matches!(self, Self::Right { .. } | Self::Unchecked)
    }

    /// Whether it makes sense to time it. Wrong results are timed too, and shown in no comparison.
    const fn runs(&self) -> bool {
        self.counts() || matches!(self, Self::Wrong { .. })
    }
}

/// What is known about an engine on a case.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Entered {
    /// Who it is.
    pub hello: Option<Hello>,
    /// What it runs.
    pub prepared: Option<Prepared>,
    /// How it did.
    pub standing: Standing,
}

/// A case, its inputs, and who runs it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct InCase {
    /// The case.
    pub case: CaseSettings,
    /// SHA-256 of each input file.
    pub inputs: BTreeMap<String, String>,
    /// Its engines, by name.
    pub engines: BTreeMap<String, Entered>,
}

/// `run.json`: everything but the times.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Run {
    /// Version of the files.
    pub version: u32,
    /// What was asked for.
    pub settings: Settings,
    /// Settings that nobody read.
    pub unread: Vec<String>,
    /// The commit of the code.
    pub code: Option<String>,
    /// SHA-256 of each program that the settings run and name by a path, by that name; programs named alone, found on `PATH`, are left out.
    #[serde(default)]
    pub programs: BTreeMap<String, String>,
    /// The host, at the start and at the end.
    pub host: Vec<BTreeMap<String, String>>,
    /// The cases.
    pub cases: Vec<InCase>,
    /// Whether every block was tried.
    pub finished: bool,
}

/// A line of `blocks.jsonl`: one engine's half of a block.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Half {
    /// Index of the case.
    pub case: usize,
    /// Index of the pair.
    pub pair: usize,
    /// Which block of the pair.
    pub block: usize,
    /// Which of the pair: 0 or 1.
    pub side: usize,
    /// Whether it went first.
    pub first: bool,
    /// Who it was.
    pub hello: Option<Hello>,
    /// What it ran.
    pub prepared: Option<Prepared>,
    /// What it did, unless it failed.
    pub ran: Option<Ran>,
    /// Why it failed.
    pub failed: Option<String>,
    /// The host, before.
    pub host: BTreeMap<String, String>,
}

struct Driver<'a> {
    settings: &'a Settings,
    to: &'a Path,
}

impl Driver<'_> {
    const fn timeout(&self) -> Duration {
        Duration::from_secs(self.settings.run.timeout_s)
    }

    fn start(&self, engine: &str) -> Result<Running> {
        let engine = &self.settings.engines[engine];
        Running::start(&engine.command, &engine.env, self.timeout())
    }

    /// Starts `engine` and gets it ready for `case`.
    fn ready(&self, engine: &str, case: &Case) -> Result<(Running, Hello, Prepared)> {
        let mut running = self.start(engine)?;
        let hello = match running.ask(&Request::Hello)? {
            Reply::Hello(hello) => hello,
            other => return Err(unexpected(other)),
        };
        let case = case.clone();
        match running.ask(&Request::Prepare { case })? {
            Reply::Prepared(prepared) => Ok((running, hello, prepared)),
            Reply::NotRun(not_run) => Err(ProtocolError::NotRun(not_run.why).into()),
            other => Err(unexpected(other)),
        }
    }

    /// Checks `engine` on `case`, in a process of its own.
    fn enter(&self, engine: &str, at: usize, settings: &CaseSettings, case: &Case) -> Entered {
        let (mut running, hello, prepared) = match self.ready(engine, case) {
            Ok(ready) => ready,
            Err(error) => {
                let standing = match error {
                    Error::Protocol(ProtocolError::NotRun(why)) => Standing::NotRun { why },
                    other => Standing::Failed {
                        why: other.to_string(),
                    },
                };
                return Entered {
                    hello: None,
                    prepared: None,
                    standing,
                };
            }
        };
        let standing = self
            .checked(&mut running, engine, at, settings, case)
            .and_then(|standing| running.end().map(|()| standing))
            .unwrap_or_else(|error| Standing::Failed {
                why: error.to_string(),
            });
        Entered {
            hello: Some(hello),
            prepared: Some(prepared),
            standing,
        }
    }

    fn checked(
        &self,
        running: &mut Running,
        engine: &str,
        at: usize,
        settings: &CaseSettings,
        case: &Case,
    ) -> Result<Standing> {
        let kind = self.settings.kinds.get(&case.kind);
        let Some(check) = kind.and_then(|k| k.check.as_ref()) else {
            return Ok(Standing::Unchecked);
        };
        let keep = self.settings.keep(settings);
        // A name may have anything in it, so folders have numbers. What the engine writes is apart from what it's checked with.
        let number = self.settings.engines.keys().position(|name| name == engine);
        let folder = format!("{at}-{}", number.unwrap_or_default());
        let folder = self.to.join("outputs").join(folder);
        let kept = folder.join("kept");
        fs::create_dir_all(&kept).map_err(error::file(&kept))?;
        let request = Request::Check {
            samples: settings.samples,
            keep: keep.clone(),
            to: fs::canonicalize(&kept).map_err(error::file(&kept))?,
        };
        let outputs = match running.ask(&request)? {
            Reply::Checked { outputs } => outputs,
            other => return Err(unexpected(other)),
        };
        let mut ids: Vec<usize> = outputs.iter().map(|o| o.id).collect();
        ids.sort_unstable();
        let mut asked = keep;
        asked.sort_unstable();
        if ids != asked {
            return Err(RunError::Outputs {
                actual: ids,
                expected: asked,
            }
            .into());
        }
        if let Some(lost) = outputs.iter().find(|o| !o.file.is_file()) {
            return Err(RunError::Missing(lost.file.clone()).into());
        }
        let file = folder.join("case.json");
        write_json(&file, case)?;
        let list = folder.join("outputs.json");
        write_json(&list, &outputs)?;
        let said = process::output(check, &[&file, &list], self.timeout())?;
        let verdict: Verdict = serde_json::from_slice(&said).map_err(ProtocolError::Verdict)?;
        Ok(if verdict.right {
            Standing::Right { verdict }
        } else {
            Standing::Wrong { verdict }
        })
    }

    /// One engine's samples, in a process of its own, which `half` is told about.
    fn run_half(
        &self,
        engine: &str,
        entered: &InCase,
        case: &Case,
        half: &mut Half,
    ) -> Result<Ran> {
        let (mut running, hello, prepared) = self.ready(engine, case)?;
        half.hello = Some(hello);
        half.prepared = Some(prepared);
        let checked = &entered.engines[engine];
        if (&half.hello, &half.prepared) != (&checked.hello, &checked.prepared) {
            return Err(RunError::Changed.into());
        }
        let samples = entered.case.samples;
        let ran = match running.ask(&Request::Run { samples })? {
            Reply::Ran(ran) => ran,
            other => return Err(unexpected(other)),
        };
        if !ran.samples.iter().map(|s| s.id).eq(0..samples.total()) {
            return Err(RunError::Samples {
                actual: ran.samples.len(),
                expected: samples.total(),
            }
            .into());
        }
        running.end()?;
        Ok(ran)
    }
}

/// Preserve the out-of-sequence response for inspection.
fn unexpected(reply: Reply) -> Error {
    ProtocolError::Unexpected(Box::new(reply)).into()
}

/// SHA-256 of each program that `settings` run and name by a path (with a folder in it), by that name.
fn programs(settings: &Settings) -> Result<BTreeMap<String, String>> {
    let engines = settings.engines.values().map(|engine| &engine.command);
    let kinds = (settings.kinds.values())
        .flat_map(|kind| [&kind.generate, &kind.check].into_iter().flatten());
    let named = engines.chain(kinds).filter_map(|command| command.first());

    let mut programs = BTreeMap::new();
    for name in named {
        // A name without a folder is looked for on `PATH`, not here.
        let file = Path::new(name);
        let has_folder = file
            .parent()
            .is_some_and(|folder| !folder.as_os_str().is_empty());
        if has_folder && file.is_file() && !programs.contains_key(name) {
            programs.insert(name.clone(), hash(file)?);
        }
    }
    Ok(programs)
}

/// SHA-256 of `file`'s bytes.
fn hash(file: &Path) -> Result<String> {
    let mut input = File::open(file).map_err(error::file(file))?;
    let (mut hash, mut bytes) = (Sha256::new(), vec![0; 1 << 20]);
    loop {
        match input.read(&mut bytes).map_err(error::file(file))? {
            0 => break,
            read => hash.update(&bytes[..read]),
        }
    }
    Ok(hex(&hash.finalize()))
}

/// `value` with every object's keys in order, so that it is written the same however its maps were built: settings' tables come in
/// no fixed order, and `serde_json` keeps the order it is given when its `preserve_order` feature is on.
fn sorted(value: &Value) -> Value {
    match value {
        Value::Object(object) => {
            let mut entries: Vec<_> = object.iter().collect();
            entries.sort_unstable_by_key(|(key, _)| *key);
            Value::Object(
                entries
                    .into_iter()
                    .map(|(key, value)| (key.clone(), sorted(value)))
                    .collect(),
            )
        }
        Value::Array(items) => Value::Array(items.iter().map(sorted).collect()),
        other => other.clone(),
    }
}

fn hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let digits = bytes.iter().flat_map(|b| [b >> 4, b & 15]);
    digits.map(|d| char::from(DIGITS[usize::from(d)])).collect()
}

/// Hashes of the files in `folder`, and in those in it, by their path. Not of its manifest.
fn hashes(folder: &Path) -> Result<BTreeMap<String, String>> {
    let mut found = BTreeMap::new();
    let mut folders = vec![folder.to_owned()];
    while let Some(at) = folders.pop() {
        for file in fs::read_dir(&at).map_err(error::file(&at))? {
            let file = file.map_err(error::file(&at))?.path();
            if file.is_dir() {
                folders.push(file);
                continue;
            }
            let path = file.strip_prefix(folder).unwrap_or(&file);
            if path != Path::new(MANIFEST) {
                found.insert(path.to_string_lossy().into_owned(), hash(&file)?);
            }
        }
    }
    Ok(found)
}

/// The file with the hashes of the others.
const MANIFEST: &str = "manifest.json";

/// The hashes of the inputs in `folder`, which have to be what they were.
fn unchanged(folder: &Path) -> Result<BTreeMap<String, String>> {
    let path = folder.join(MANIFEST);
    let bytes = fs::read(&path).map_err(error::file(&path))?;
    let known: BTreeMap<String, String> =
        serde_json::from_slice(&bytes).map_err(error::document(&path))?;
    if hashes(folder)? == known {
        Ok(known)
    } else {
        Err(RunError::Inputs(folder.to_owned()).into())
    }
}

/// The inputs of `case`, made unless they are there, and each file's hash.
fn inputs(
    settings: &Settings,
    case: &CaseSettings,
) -> Result<(Option<PathBuf>, BTreeMap<String, String>)> {
    let kind = settings.kinds.get(&case.kind);
    let Some(generate) = kind.and_then(|k| k.generate.as_ref()) else {
        return Ok((None, BTreeMap::new()));
    };
    // Whatever decides the inputs is in their folder's name. The case's own name doesn't.
    let with = sorted(&case.with);
    let decides = serde_json::to_vec(&(&case.kind, &with, case.samples.total(), generate))?;
    let name = hex(&Sha256::digest(decides));
    let folder = settings.run.inputs.join(&name);
    if !folder.exists() {
        // Made apart, and put in place whole. If another run was faster, its are used.
        fs::create_dir_all(&settings.run.inputs).map_err(error::file(&settings.run.inputs))?;
        let own = private(&settings.run.inputs, &name)?;
        let made = make(settings, case, generate, &own);
        let placed = made.and_then(|()| fs::rename(&own, &folder).map_err(error::file(&folder)));
        if let Err(error) = placed {
            // Only here is the folder still this call's.
            fs::remove_dir_all(&own).map_err(error::file(&own))?;
            if !folder.exists() {
                return Err(error);
            }
        }
    }
    let known = unchanged(&folder)?;
    Ok((
        Some(fs::canonicalize(&folder).map_err(error::file(&folder))?),
        known,
    ))
}

/// A new folder in `parent`, for this call alone, called after `name`.
fn private(parent: &Path, name: &str) -> Result<PathBuf> {
    for count in 0_u64.. {
        let folder = parent.join(format!("{name}.{count}.making"));
        match fs::create_dir(&folder) {
            Ok(()) => return Ok(folder),
            Err(error) if error.kind() == ErrorKind::AlreadyExists => {}
            Err(source) => return Err(error::file(&folder)(source)),
        }
    }
    Err(RunError::Folder.into())
}

/// Makes the inputs of `case` in `folder`.
fn make(
    settings: &Settings,
    case: &CaseSettings,
    generate: &[String],
    folder: &Path,
) -> Result<()> {
    let file = folder.join("case.json");
    let case = Case {
        name: String::new(),
        kind: case.kind.clone(),
        with: serde_json::json!({ "with": case.with, "samples": case.samples.total() }),
        inputs: None,
    };
    write_json(&file, &case)?;
    let time = Duration::from_secs(settings.run.timeout_s);
    process::output(generate, &[&file, folder], time)?;
    write_json(&folder.join(MANIFEST), &hashes(folder)?)
}

fn write_json(file: &Path, value: &impl Serialize) -> Result<()> {
    let bytes = serde_json::to_vec_pretty(value).map_err(error::document(file))?;
    fs::write(file, bytes).map_err(error::file(file))
}

/// Runs everything in `settings`, and writes the results. Settings that nobody read are noted with them.
pub fn drive(settings: &Settings, unread: &[String], options: &Options) -> Result<()> {
    let before = host::state();
    if !options.busy {
        host::check(&settings.host, &before)?;
    }
    let all = settings.all_cases()?;
    fs::create_dir(&options.to).map_err(error::file(&options.to))?;
    let driver = Driver {
        settings,
        to: &options.to,
    };
    let sampler = settings.host.sampler.as_ref();
    let _sampler = sampler
        .map(|command| host::Sampler::start(command, &options.to.join("sampler.log")))
        .transpose()?;
    let mut run = Run {
        version: VERSION,
        settings: settings.clone(),
        unread: unread.into(),
        code: host::code(),
        programs: programs(settings)?,
        host: vec![before],
        cases: Vec::new(),
        finished: false,
    };
    let mut cases = Vec::new();
    for (at, case) in all.into_iter().enumerate() {
        let (folder, hashes) = inputs(settings, &case)?;
        let told = Case {
            name: case.name.clone(),
            kind: case.kind.clone(),
            with: case.with.clone(),
            inputs: folder,
        };
        let mut engines = BTreeMap::new();
        for name in settings.compare.iter().flatten() {
            if let Entry::Vacant(entry) = engines.entry(name.clone()) {
                entry.insert(driver.enter(name, at, &case, &told));
            }
        }
        cases.push(told);
        run.cases.push(InCase {
            case,
            inputs: hashes,
            engines,
        });
    }
    write_json(&options.to.join("run.json"), &run)?;
    let blocks = options.to.join("blocks.jsonl");
    let mut lines = BufWriter::new(File::create(&blocks).map_err(error::file(&blocks))?);
    for (case, entered) in run.cases.iter().enumerate() {
        for (pair, names) in settings.compare.iter().enumerate() {
            let runs = |name: &String| entered.engines[name].standing.runs();
            if !names.iter().all(runs) {
                continue;
            }
            let seed = settings.run.seed ^ ((case as u64) << 32) ^ (pair as u64);
            let swapped = orders(settings.run.blocks, &mut Draws::new(seed));
            for (block, swapped) in swapped.into_iter().enumerate() {
                let sides = if swapped { [1, 0] } else { [0, 1] };
                for (place, side) in sides.into_iter().enumerate() {
                    thread::sleep(Duration::from_millis(settings.run.settle_ms));
                    let mut half = Half {
                        case,
                        pair,
                        block,
                        side,
                        first: place == 0,
                        hello: None,
                        prepared: None,
                        ran: None,
                        failed: None,
                        host: host::state(),
                    };
                    match driver.run_half(&names[side], entered, &cases[case], &mut half) {
                        Ok(ran) => half.ran = Some(ran),
                        Err(error) => half.failed = Some(error.to_string()),
                    }
                    writeln!(
                        lines,
                        "{}",
                        serde_json::to_string(&half).map_err(error::document(&blocks))?
                    )
                    .map_err(error::file(&blocks))?;
                    lines.flush().map_err(error::file(&blocks))?;
                }
            }
        }
    }
    run.host.push(host::state());
    run.finished = true;
    write_json(&options.to.join("run.json"), &run)?;
    let path = options.to.join("report.md");
    fs::write(&path, report(&options.to)?).map_err(error::file(&path))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use serde_json::{Map, json};

    use super::*;

    #[test]
    fn sorted_values_are_written_the_same_whatever_order_their_maps_were_built_in() {
        let built = |keys: &[&str]| {
            let inner: Map<String, Value> =
                keys.iter().map(|&key| (key.to_owned(), json!(1))).collect();
            let outer: Map<String, Value> = keys
                .iter()
                .map(|&key| (key.to_owned(), json!([Value::Object(inner.clone())])))
                .collect();
            Value::Object(outer)
        };
        let (one, other) = (built(&["b", "a", "c"]), built(&["c", "b", "a"]));
        let written = |value: &Value| serde_json::to_string(&sorted(value)).unwrap();
        assert_eq!(written(&one), written(&other));
        assert_eq!(
            written(&json!({"b": 1, "a": {"d": 2, "c": 3}})),
            r#"{"a":{"c":3,"d":2},"b":1}"#
        );
    }
}
