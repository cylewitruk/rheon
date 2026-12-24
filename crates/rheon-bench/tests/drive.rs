//! Whole runs with invented engines, in another language than the driver's.

use std::{
    assert_matches,
    collections::BTreeMap,
    fs,
    io::{self, Cursor},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    thread,
    time::{Duration, Instant},
};

use rheon_bench::{
    Engine, Error, Options, ProcessError, ProtocolError, Result, RunError, Settings, Times, drive,
    protocol::{Case, Device, Hello, Output, Prepared, Ran, Reply, Request, Samples},
    ratios, report, serve,
};
use serde_json::{Value, json};
use tempfile::TempDir;

struct Bench {
    folder: TempDir,
}

impl Bench {
    fn new() -> Self {
        Self {
            folder: tempfile::tempdir().unwrap(),
        }
    }

    fn path(&self, name: &str) -> PathBuf {
        self.folder.path().join(name)
    }

    /// Settings for `engines` (name, how, share of the time), which are compared as `compare` says.
    fn settings(&self, engines: &[(&str, &str, f64)], compare: &[[&str; 2]]) -> Settings {
        let tests = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests");
        let python = |file: &str, arguments: &[String]| {
            let mut command = vec!["python3".to_owned(), "-I".to_owned()];
            command.push(tests.join(file).to_str().unwrap().into());
            command.extend_from_slice(arguments);
            command
        };
        let engines: BTreeMap<_, _> = engines
            .iter()
            .map(|(name, how, share)| {
                let command = python("engine.py", &[(*how).into(), share.to_string()]);
                (*name, json!({ "command": command }))
            })
            .collect();
        let document = json!({
            "engine": engines,
            "kind": { "doubling": {
                "generate": python("kind.py", &["generate".into()]),
                "check": python("kind.py", &["check".into()]),
            }},
            "case": [{
                "name": "first",
                "kind": "doubling",
                "with": { "by": 2, "seed": 5 },
                "samples": { "warm_up": 3, "timed": 11, "gap_us": 0 },
            }],
            "compare": compare,
            "run": { "blocks": 6, "timeout_s": 20, "inputs": self.path("inputs") },
        });
        let file = self.path("settings.json");
        fs::write(&file, document.to_string()).unwrap();
        let (settings, unread) = Settings::read(&[file], &[]).unwrap();
        assert!(unread.is_empty(), "{unread:?}");
        settings
    }

    fn drive(&self, settings: &Settings) -> String {
        let to = self.path("run");
        let options = Options {
            to: to.clone(),
            busy: false,
        };
        drive(settings, &[], &options).unwrap();
        fs::read_to_string(to.join("report.md")).unwrap()
    }

    /// Each half's failure.
    fn failures(&self) -> Vec<String> {
        let halves = self.halves();
        let failed = halves.iter().filter_map(|h| h["failed"].as_str());
        failed.map(String::from).collect()
    }

    fn halves(&self) -> Vec<Value> {
        let lines = fs::read_to_string(self.path("run/blocks.jsonl")).unwrap();
        lines
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect()
    }
}

/// The line of `report` that has `text`.
fn line<'a>(report: &'a str, text: &str) -> &'a str {
    report
        .lines()
        .find(|l| l.contains(text))
        .unwrap_or_else(|| panic!("no {text:?} in {report}"))
}

#[test]
fn a_gain_is_found_and_an_engine_equals_itself() {
    let bench = Bench::new();
    let engines = [("old", "good", 1.0), ("new", "good", 0.8)];
    let compare = [["old", "new"], ["new", "old"], ["old", "old"]];
    let report = bench.drive(&bench.settings(&engines, &compare));
    assert!(
        line(&report, "| new against old").ends_with("| 6 | Faster, by enough to be worth it |")
    );
    assert!(line(&report, "| old against new").ends_with("| Slower, by enough to matter |"));
    assert!(
        line(&report, "| old against old").ends_with("| No difference that is worth anything |")
    );
    assert!(line(&report, "| old | none, python 3").contains("Right"));

    // The same comparisons, unrounded.
    let ratios = ratios(&bench.path("run")).unwrap();
    let pairs: Vec<_> = (ratios.iter())
        .map(|r| {
            (
                r.first.as_str(),
                r.second.as_str(),
                r.blocks,
                r.barred.is_none(),
            )
        })
        .collect();
    assert_eq!(
        pairs,
        [
            ("old", "new", 6, true),
            ("new", "old", 6, true),
            ("old", "old", 6, true)
        ]
    );
    let gain = ratios[0].ratio.unwrap();
    assert!(gain.low <= gain.estimate && gain.estimate <= gain.high && gain.high < 1.0);
    let shown = format!(
        "**{:.3}** ({:.3} to {:.3})",
        gain.estimate, gain.low, gain.high
    );
    assert!(line(&report, "| new against old").contains(&shown));

    // Every block has both halves, one after the other, and both orders are equally frequent.
    let halves = bench.halves();
    assert_eq!(halves.len(), 3 * 6 * 2);
    for pair in halves.chunks(2) {
        assert_eq!(pair[0]["block"], pair[1]["block"]);
        assert_eq!(
            (&pair[0]["first"], &pair[1]["first"]),
            (&json!(true), &json!(false))
        );
        assert_ne!(pair[0]["side"], pair[1]["side"]);
    }
    let first = halves
        .iter()
        .filter(|h| h["first"] == true && h["side"] == 0);
    assert_eq!(first.count(), 9);
    let samples = halves[0]["ran"]["samples"].as_array().unwrap();
    assert_eq!(samples.len(), 14);
}

#[test]
fn a_report_is_the_same_again_and_other_versions_are_refused() {
    let bench = Bench::new();
    let engines = [("old", "good", 1.0), ("new", "good", 0.9)];
    let made = bench.drive(&bench.settings(&engines, &[["old", "new"]]));
    let folder = bench.path("run");
    assert_eq!(report(&folder).unwrap(), made);
    let file = folder.join("run.json");
    let run = fs::read_to_string(&file).unwrap();
    fs::write(&file, run.replacen("\"version\": 1", "\"version\": 2", 1)).unwrap();
    assert_matches!(report(&folder),Err(Error::Run(RunError::Version{expected:1,actual})) if actual == 2);

    fs::write(&file, "{").unwrap();
    assert_matches!(report(&folder), Err(Error::Document {path,source}) if path==file && source.is_eof());

    fs::remove_file(&file).unwrap();
    assert_matches!(report(&folder), Err(Error::File {path,source}) if path==file && source.kind()==io::ErrorKind::NotFound);
}

#[test]
fn one_engine_that_misbehaves_stops_no_other() {
    let bench = Bench::new();
    let hows = [
        "good",
        "wrong",
        "stale",
        "not-run",
        "floods",
        "dies",
        "raises",
        "short",
        "nonsense",
        "loses",
        "twice",
        "changes",
        "endless",
        "ends-badly-run",
        "ends-badly-check",
    ];
    let engines: Vec<_> = hows.iter().map(|how| (*how, *how, 1.0)).collect();
    let compare: Vec<_> = hows.iter().map(|how| ["good", *how]).collect();
    let mut settings = bench.settings(&engines, &compare);
    settings.run.blocks = 2;
    let report = bench.drive(&settings);
    let engine = |how: &str| line(&report, &format!("\n| {how} |").replace('\n', ""));
    // Wrong in a single sample, or with an old result in some.
    assert!(engine("wrong").contains("**Wrong** wrong: [7]"), "{report}");
    assert!(
        engine("stale").contains("**Wrong** wrong: [7, 13]"),
        "{report}"
    );
    for how in [
        "wrong",
        "stale",
        "not-run",
        "dies",
        "raises",
        "loses",
        "twice",
        "ends-badly-check",
    ] {
        let compared = line(&report, &format!("| {how} against good"));
        assert!(
            compared.ends_with("| – | – | No comparison |"),
            "{compared}"
        );
    }
    assert!(
        engine("not-run").contains("Not run: no such \\| work"),
        "{report}"
    );
    assert!(
        engine("dies").contains("**Failed**: the engine has ended. It said: out of luck"),
        "{report}"
    );
    assert!(
        engine("raises").contains("**Failed**: can't do sample 5"),
        "{report}"
    );
    assert!(
        engine("ends-badly-check").contains("**Failed**: the GPU fell asleep"),
        "{report}"
    );
    for how in ["floods", "good"] {
        let compared = line(&report, &format!("| {how} against good"));
        assert!(
            !compared.contains("No comparison") && !compared.contains("lost"),
            "{compared}"
        );
    }
    assert!(
        engine("loses").contains("**Failed**: no output in "),
        "{report}"
    );
    assert!(
        engine("twice").contains("**Failed**: outputs of samples [7, 7, 13], not [0, 7, 13]"),
        "{report}"
    );
    // Good while checked, and then not.
    for (how, why) in [
        ("short", "13 samples that aren't the 14 asked for"),
        ("nonsense", "an answer that can't be read"),
        ("changes", "it isn't, or doesn't run, what was checked"),
        ("ends-badly-run", "the GPU fell asleep"),
    ] {
        let compared = line(&report, &format!("| {how} against good"));
        let says = format!("| 0 | No verdict: 2 lost. {why}");
        assert!(compared.contains(&says), "{compared}");
    }
    // Noticed before the next request, or instead of its answer.
    let compared = line(&report, "| endless against good");
    assert!(compared.contains("| 0 | No verdict: 2 lost."), "{compared}");
    let noticed = ["it answered what nobody asked", "an unexpected answer"];
    assert!(noticed.iter().any(|n| compared.contains(n)), "{compared}");
    // What is wrong was timed all the same.
    let halves = bench.halves();
    let pair = compare.iter().position(|p| p[1] == "wrong").unwrap();
    let wrong = halves.iter().filter(|h| h["pair"] == pair);
    assert!(wrong.clone().count() == 4 && wrong.clone().all(|h| h["ran"].is_object()));
}

#[test]
fn an_engine_that_hangs_is_given_up() {
    let bench = Bench::new();
    let mut settings = bench.settings(&[("slow", "hangs", 1.0)], &[["slow", "slow"]]);
    settings.run.timeout_s = 1;
    let start = Instant::now();
    let report = bench.drive(&settings);
    assert!(start.elapsed() < Duration::from_secs(30));
    assert!(line(&report, "| slow |").contains("**Failed**: no answer in time"));
}

#[test]
fn inputs_are_made_once_from_their_seed() {
    let bench = Bench::new();
    let engines = [("a", "good", 1.0)];
    let mut settings = bench.settings(&engines, &[["a", "a"]]);
    settings.run.blocks = 2;
    bench.drive(&settings);
    let hashes = || {
        let run: Value =
            serde_json::from_slice(&fs::read(bench.path("run/run.json")).unwrap()).unwrap();
        run["cases"][0]["inputs"].clone()
    };
    let first = hashes();
    let names: Vec<_> = first.as_object().unwrap().keys().cloned().collect();
    assert_eq!(names, ["case.json", "more/seed.json", "trace.json"]);
    let folders = || fs::read_dir(bench.path("inputs")).unwrap().count();
    fs::remove_dir_all(bench.path("run")).unwrap();
    // Another name and another gap need no other inputs.
    settings.cases[0].name = "again".into();
    settings.cases[0].samples.gap_us = 1;
    bench.drive(&settings);
    assert_eq!((hashes(), folders()), (first.clone(), 1));
    fs::remove_dir_all(bench.path("run")).unwrap();
    // Another seed does.
    settings.cases[0].with["seed"] = json!(6);
    bench.drive(&settings);
    assert_ne!(hashes()["trace.json"], first["trace.json"]);
    assert_eq!(folders(), 2);
    // Inputs that somebody changed are refused.
    for folder in fs::read_dir(bench.path("inputs")).unwrap() {
        fs::write(folder.unwrap().path().join("trace.json"), "[]").unwrap();
    }
    fs::remove_dir_all(bench.path("run")).unwrap();
    let options = Options {
        to: bench.path("run"),
        busy: false,
    };
    assert_matches!(
        drive(&settings, &[], &options),
        Err(Error::Run(RunError::Inputs(_)))
    );
}

#[test]
fn programs_named_by_a_path_are_recorded_by_their_hash() {
    let bench = Bench::new();
    let engines = [("a", "good", 1.0), ("b", "good", 1.0)];
    let mut settings = bench.settings(&engines, &[["a", "b"]]);
    settings.run.blocks = 2;

    // Engine `a` names Python by its path; `b` and the kind find it on the path.
    let python = Command::new("python3")
        .args(["-I", "-c", "import sys; print(sys.executable)"])
        .output()
        .unwrap();
    let python = String::from_utf8(python.stdout).unwrap().trim().to_owned();
    settings.engines.get_mut("a").unwrap().command[0].clone_from(&python);
    bench.drive(&settings);

    let run: Value =
        serde_json::from_slice(&fs::read(bench.path("run/run.json")).unwrap()).unwrap();
    let programs = run["programs"].as_object().unwrap();
    assert_eq!(programs.keys().collect::<Vec<_>>(), [&python]);
    assert_eq!(programs[&python].as_str().unwrap().len(), 64);
}

/// Slow samples that warm up count for nothing, and each engine's gaps are its own.
#[test]
fn warm_up_is_left_out_and_gaps_are_each_engines_own() {
    let bench = Bench::new();
    let engines = [("cold", "cold", 1.0), ("waits", "waits", 1.0)];
    let mut settings = bench.settings(&engines, &[["cold", "waits"]]);
    settings.run.blocks = 4;
    let report = bench.drive(&settings);
    let compared = line(&report, "| waits against cold");
    assert!(!compared.contains("50.000"), "{compared}");
    let [waits, cold] = ["<br>waits ", "<br>cold "].map(|name| {
        let (_, rest) = compared.split_once(name).unwrap();
        rest.split(['<', '|']).next().unwrap().trim()
    });
    assert!(waits.ends_with("gap 5.000"), "{waits}");
    assert!(cold.ends_with("gap 0.000"), "{cold}");
}

/// The run's folder and its settings, so that a run can be tried again.
fn again(bench: &Bench, settings: &Settings) -> Result<()> {
    let to = bench.path("run");
    if to.exists() {
        fs::remove_dir_all(&to)?;
    }
    drive(settings, &[], &Options { to, busy: false })
}

#[test]
fn half_made_inputs_are_never_used() {
    let bench = Bench::new();
    let mut settings = bench.settings(&[("a", "good", 1.0)], &[["a", "a"]]);
    settings.run.blocks = 2;
    settings.cases[0].with["breaks"] = json!(true);
    for _ in 0..2 {
        let error = again(&bench, &settings).unwrap_err();
        let Error::Process(ProcessError::Exit {
            command,
            status,
            stderr,
        }) = &error
        else {
            panic!("{error:?}");
        };
        assert!(!status.success());
        assert_eq!(command.program, "python3");
        assert_eq!(command.arguments[2], "generate");
        assert!(stderr.contains("half made"));
        assert!(error.to_string().contains("kind.py generate"));
        assert_eq!(fs::read_dir(bench.path("inputs")).unwrap().count(), 0);
    }
    // Nor those of a generator that doesn't end.
    settings.cases[0].with = json!({ "by": 2, "seed": 5, "takes": 600 });
    settings.run.timeout_s = 1;
    let start = Instant::now();
    assert_matches!(
        again(&bench, &settings),
        Err(Error::Process(ProcessError::Timeout { .. }))
    );
    assert!(start.elapsed() < Duration::from_secs(20));
    assert_eq!(fs::read_dir(bench.path("inputs")).unwrap().count(), 0);
}

/// In one process, too, and beside a folder that a run which was stopped has left.
#[test]
fn two_calls_may_make_the_same_inputs_at_once() {
    let bench = Bench::new();
    let mut settings = bench.settings(&[("a", "good", 1.0)], &[["a", "a"]]);
    settings.run.blocks = 2;
    settings.cases[0].with["takes"] = json!(0.5);
    thread::scope(|scope| {
        for to in ["one", "two"] {
            let options = Options {
                to: bench.path(to),
                busy: false,
            };
            let settings = &settings;
            scope.spawn(move || drive(settings, &[], &options).unwrap());
        }
    });
    let folders = || {
        fs::read_dir(bench.path("inputs"))
            .unwrap()
            .map(|f| f.unwrap().path())
    };
    let made: Vec<_> = folders().collect();
    assert_eq!(made.len(), 1);
    let left = format!("{}.0.making", made[0].display());
    fs::rename(&made[0], &left).unwrap();
    again(&bench, &settings).unwrap();
    assert_eq!(folders().count(), 2);
}

#[test]
fn two_runs_may_make_the_same_inputs_at_once() {
    let bench = Bench::new();
    let mut settings = bench.settings(&[("a", "good", 1.0)], &[["a", "a"]]);
    settings.run.blocks = 2;
    settings.cases[0].with["takes"] = json!(0.5);
    let program = env!("CARGO_BIN_EXE_rheon-bench");
    let file = bench.path("both.json");
    fs::write(&file, serde_json::to_vec(&settings).unwrap()).unwrap();
    let runs = ["one", "two"].map(|to| {
        Command::new(program)
            .arg("run")
            .arg(&file)
            .arg("--to")
            .arg(bench.path(to))
            .stdout(Stdio::null())
            .spawn()
            .unwrap()
    });
    for mut run in runs {
        assert!(run.wait().unwrap().success());
    }
    let inputs: Vec<_> = fs::read_dir(bench.path("inputs"))
        .unwrap()
        .map(|entry| entry.unwrap().file_name())
        .collect();
    assert_eq!(inputs.len(), 1, "{inputs:?}");
}

/// The processes of `pids` that are there.
fn there(pids: &str) -> usize {
    let alive = |pid: &&str| {
        let mut ask = Command::new("kill");
        let asked = ask.args(["-0", pid]).stderr(Stdio::null()).status();
        asked.unwrap().success()
    };
    pids.lines().filter(alive).count()
}

#[test]
fn nothing_of_an_engine_outlives_it() {
    let bench = Bench::new();
    let mut settings = bench.settings(&[("a", "leaves", 1.0)], &[["a", "a"]]);
    settings.run.blocks = 2;
    bench.drive(&settings);
    let workers = fs::read_to_string(bench.path("inputs/workers")).unwrap();
    assert_eq!(workers.lines().count(), 5);
    // Their end may take a moment to be seen.
    let start = Instant::now();
    while there(&workers) > 0 && start.elapsed() < Duration::from_secs(5) {
        thread::sleep(Duration::from_millis(20));
    }
    assert_eq!(there(&workers), 0);
}

/// A sampler that starts something itself, and names that have folders in them.
#[test]
fn a_sampler_ends_with_the_run_and_a_name_is_only_a_label() {
    let bench = Bench::new();
    let mut settings = bench.settings(&[("a/../b", "good", 1.0)], &[["a/../b", "a/../b"]]);
    settings.run.blocks = 2;
    let pids = bench.path("pids");
    let script = format!(
        "sleep 600 & echo $! > {}; echo sampled; wait",
        pids.display()
    );
    settings.host.sampler = Some(vec!["sh".into(), "-c".into(), script]);
    let report = bench.drive(&settings);
    assert!(line(&report, "| a/../b |").contains("Right"));
    let log = fs::read_to_string(bench.path("run/sampler.log")).unwrap();
    assert_eq!(log, "sampled\n");
    let pids = fs::read_to_string(pids).unwrap();
    let start = Instant::now();
    while there(&pids) > 0 && start.elapsed() < Duration::from_secs(5) {
        thread::sleep(Duration::from_millis(20));
    }
    assert_eq!(there(&pids), 0);
    let kept = fs::read_dir(bench.path("run/outputs/0-0/kept"))
        .unwrap()
        .count();
    assert_eq!(kept, 3);
}

#[test]
fn a_driver_that_is_stopped_leaves_nothing() {
    let bench = Bench::new();
    let mut settings = bench.settings(&[("a", "leaves", 1.0)], &[["a", "a"]]);
    settings.run.settle_ms = 60_000;
    let pids = bench.path("inputs/workers");
    let sampled = bench.path("sampled");
    let script = format!("echo $$ > {}; sleep 600", sampled.display());
    settings.host.sampler = Some(vec!["sh".into(), "-c".into(), script]);
    let file = bench.path("settings.json");
    fs::write(&file, serde_json::to_vec(&settings).unwrap()).unwrap();
    let mut run = Command::new(env!("CARGO_BIN_EXE_rheon-bench"))
        .arg("run")
        .arg(&file)
        .arg("--to")
        .arg(bench.path("run"))
        .spawn()
        .unwrap();
    let start = Instant::now();
    while !(bench.path("run/run.json").exists() && sampled.exists()) {
        assert!(start.elapsed() < Duration::from_secs(30));
        thread::sleep(Duration::from_millis(20));
    }
    let mut stop = Command::new("kill");
    let stopped = stop.args(["-INT", &run.id().to_string()]).status();
    assert!(stopped.unwrap().success());
    assert_eq!(run.wait().unwrap().code(), Some(130));
    let pids = fs::read_to_string(pids).unwrap() + &fs::read_to_string(sampled).unwrap();
    let start = Instant::now();
    while there(&pids) > 0 && start.elapsed() < Duration::from_secs(5) {
        thread::sleep(Duration::from_millis(20));
    }
    assert_eq!(there(&pids), 0);
}

#[test]
fn an_engine_that_doesnt_end_has_failed() {
    let bench = Bench::new();
    let mut settings = bench.settings(&[("a", "stays", 1.0)], &[["a", "a"]]);
    settings.run.timeout_s = 1;
    let report = bench.drive(&settings);
    assert!(line(&report, "| a |").contains("**Failed**: it didn't end in time"));
}

#[test]
fn there_is_no_verdict_without_every_block() {
    let bench = Bench::new();
    let engines = [("old", "good", 1.0), ("new", "good", 0.5)];
    let mut settings = bench.settings(&engines, &[["old", "new"]]);
    settings.engines.get_mut("new").unwrap().diagnostic = true;
    let made = bench.drive(&settings);
    assert!(
        line(&made, "| new against old")
            .ends_with("| No comparison: one measures more than time |")
    );
    let share = |report: &str| line(report, "| new against old").contains("| –<br>new ");
    assert!(share(&made));
    assert_eq!(bench.failures(), [""; 0]);
    let folder = bench.path("run");
    let file = folder.join("run.json");
    let run = fs::read_to_string(&file).unwrap();
    let fair = run.replace("\"diagnostic\": true", "\"diagnostic\": false");
    fs::write(&file, &fair).unwrap();
    assert!(line(&report(&folder).unwrap(), "| new against old").contains("| 6 | Faster"));
    // A run that was cut off, and one with a block lost.
    fs::write(
        &file,
        fair.replace("\"finished\": true", "\"finished\": false"),
    )
    .unwrap();
    let cut = report(&folder).unwrap();
    assert!(line(&cut, "| new against old").ends_with("| No verdict: the run isn't finished |"));
    fs::write(&file, &fair).unwrap();
    let blocks = folder.join("blocks.jsonl");
    let lines = fs::read_to_string(&blocks).unwrap();
    let kept: Vec<_> = lines.lines().skip(1).collect();
    fs::write(&blocks, kept.join("\n")).unwrap();
    let lost = report(&folder).unwrap();
    assert!(share(&cut) && share(&lost));
    assert!(line(&lost, "| new against old").contains("| 5 | No verdict: 1 lost"));

    // A half that failed: why is said even of a pair that gets no comparison.
    let mut failed: Value = serde_json::from_str(lines.lines().next().unwrap()).unwrap();
    failed["ran"] = Value::Null;
    failed["failed"] = json!("the GPU fell asleep");
    let mut halves = vec![failed.to_string()];
    halves.extend(kept.iter().map(|line| (*line).to_owned()));
    fs::write(&blocks, halves.join("\n")).unwrap();
    fs::write(&file, &run).unwrap();
    let barred = report(&folder).unwrap();
    assert!(line(&barred, "| new against old").ends_with(
        "| 5 | No comparison: one measures more than time. 1 lost. the GPU fell asleep |"
    ));
}

#[test]
fn a_kind_that_nobody_checks_and_a_busy_host() {
    let bench = Bench::new();
    let mut settings = bench.settings(&[("a", "good", 1.0)], &[["a", "a"]]);
    settings.kinds.get_mut("doubling").unwrap().check = None;
    settings.run.blocks = 2;
    settings.host.max_load = Some(-1.0);
    let to = bench.path("run");
    let options = |busy| Options {
        to: to.clone(),
        busy,
    };
    let error = drive(&settings, &[], &options(false)).unwrap_err();
    assert_matches!(error, Error::Run(RunError::Busy { .. }));
    assert!(!to.exists());
    drive(&settings, &["colour".into()], &options(true)).unwrap();
    let report = report(&to).unwrap();
    assert!(line(&report, "| a |").contains("Not checked"));
    assert!(line(&report, "Settings that nobody read").contains("colour"));
    // Results aren't written over.
    assert!(drive(&settings, &[], &options(true)).is_err());
}

/// An engine in Rust, as another crate would write it.
#[derive(Default)]
struct Adds {
    made: usize,
    samples: usize,
    /// Whether what it ran beside the samples failed.
    ends_badly: bool,
}

/// Failures injected by the test engine.
#[derive(Debug, thiserror::Error)]
enum AddsError {
    /// An unsupported case.
    #[error("no {0}")]
    Kind(String),
    /// Invalid sample.
    #[error("nine is too many")]
    Nine,
    /// Shutdown failed.
    #[error("it fell asleep")]
    Asleep,
    /// Writing the sample failed.
    #[error("{0}")]
    Io(#[from] io::Error),
}

impl Engine for Adds {
    type Error = AddsError;

    fn hello(&self) -> Hello {
        Hello {
            name: "adds".into(),
            ..Hello::default()
        }
    }

    fn prepare(&mut self, case: &Case) -> Result<Prepared, AddsError> {
        if case.kind == "adding" {
            Ok(Prepared::default())
        } else {
            Err(AddsError::Kind(case.kind.clone()))
        }
    }

    fn clear(&mut self) {
        self.made = 0;
        thread::sleep(Duration::from_millis(8));
    }

    fn sample(&mut self, id: usize, times: &mut Times) -> Result<(), AddsError> {
        assert_eq!(self.made, 0, "cleared");
        self.made = times.part("add", || id + 1);
        times.part("add", || thread::sleep(Duration::from_millis(1)));
        times.part("add", || thread::sleep(Duration::from_millis(1)));
        times.device(Device::Timed {
            sum_ns: 3,
            span_ns: 4,
        });
        self.samples += 1;
        if id == 9 {
            return Err(AddsError::Nine);
        }
        Ok(())
    }

    fn output(&mut self, id: usize, to: &Path) -> Result<(), AddsError> {
        assert_eq!(self.made, id + 1, "the last sample's");
        Ok(fs::write(to, self.made.to_string())?)
    }

    fn counters(&self) -> BTreeMap<String, f64> {
        BTreeMap::from([(
            "samples".into(),
            f64::from(u32::try_from(self.samples).unwrap()),
        )])
    }

    fn end(&mut self) -> Result<(), AddsError> {
        if self.ends_badly {
            return Err(AddsError::Asleep);
        }
        Ok(())
    }
}

fn ask(engine: &mut Adds, requests: &[Request]) -> Vec<Reply> {
    let lines: Vec<String> = requests
        .iter()
        .map(|r| serde_json::to_string(r).unwrap())
        .collect();
    let mut output = Vec::new();
    serve(engine, Cursor::new(lines.join("\n")), &mut output).unwrap();
    String::from_utf8(output)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

#[test]
fn an_engine_in_rust_answers_each_request_once() {
    let folder = tempfile::tempdir().unwrap();
    let samples = |timed| Samples {
        warm_up: 2,
        timed,
        gap_us: 3000,
    };
    let case = |kind: &str| Case {
        name: "a".into(),
        kind: kind.into(),
        with: Value::Null,
        inputs: None,
    };
    let replies = ask(
        &mut Adds::default(),
        &[
            Request::Hello,
            Request::Prepare {
                case: case("drawing"),
            },
            Request::Prepare {
                case: case("adding"),
            },
            Request::Run {
                samples: samples(3),
            },
            Request::Check {
                samples: samples(3),
                keep: vec![1, 4],
                to: folder.path().into(),
            },
            Request::Run {
                samples: samples(20),
            },
            Request::Bye,
            Request::Hello,
        ],
    );
    let [hello, not_run, prepared, ran, checked, failed, bye] = &replies[..] else {
        panic!("{replies:?}");
    };
    assert_matches!(hello, Reply::Hello(h) if h.name == "adds");
    assert_matches!(not_run, Reply::NotRun(n) if n.why == "no drawing");
    assert_eq!(*prepared, Reply::Prepared(Prepared::default()));
    let Reply::Ran(Ran { samples, counters }) = ran else {
        panic!("{ran:?}");
    };
    assert_eq!(
        samples.iter().map(|s| s.id).collect::<Vec<_>>(),
        [0, 1, 2, 3, 4]
    );
    assert_eq!(counters["samples"].to_bits(), 5.0_f64.to_bits());
    for sample in samples {
        // Pieces of one name are added up, and are part of the sample.
        assert!(sample.parts["add"] >= 2_000_000 && sample.parts["add"] <= sample.elapsed_ns);
        // The gap isn't.
        assert!(sample.gap_ns.is_none_or(|gap| gap >= 3_000_000));
        assert_eq!(
            sample.device,
            Device::Timed {
                sum_ns: 3,
                span_ns: 4
            }
        );
    }
    // Nothing else is, such as the gap. However slow the host is, that is seen in the pieces, too, and in one sample at least, hardly
    // any time goes between them.
    let beside = samples.iter().map(|s| s.elapsed_ns - s.parts["add"]);
    let least = beside.min().unwrap();
    assert!(least < 2_500_000, "{least}");
    assert_eq!(samples[0].gap_ns, None);
    let Reply::Checked { outputs } = checked else {
        panic!("{checked:?}");
    };
    for Output { id, file } in outputs {
        assert_eq!(fs::read_to_string(file).unwrap(), (id + 1).to_string());
    }
    assert_eq!(outputs.iter().map(|o| o.id).collect::<Vec<_>>(), [1, 4]);
    assert_matches!(failed, Reply::Failed { why } if why == "nine is too many");
    assert_eq!(*bye, Reply::Bye);
}

#[test]
fn an_engine_whose_work_beside_the_samples_failed_fails_its_goodbye() {
    let mut engine = Adds {
        ends_badly: true,
        ..Adds::default()
    };

    let replies = ask(&mut engine, &[Request::Hello, Request::Bye, Request::Hello]);

    // It ends all the same: nothing answers after the goodbye.
    let [hello, failed] = &replies[..] else {
        panic!("{replies:?}");
    };
    assert_matches!(hello, Reply::Hello(_));
    assert_matches!(failed, Reply::Failed { why } if why == "it fell asleep");
}

/// An invalid request never produces a partial protocol answer.
#[test]
fn malformed_request() {
    let mut output = Vec::new();
    let result = serve(&mut Adds::default(), Cursor::new(b"{\n"), &mut output);
    assert_matches!(result,Err(Error::Protocol(ProtocolError::Request(source))) if source.is_eof());
    assert_eq!(output, b"");
}

/// A failed report command keeps the JSON-lines channel clean.
#[test]
fn failed_ratios() {
    let dir = TempDir::new().unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_rheon-bench"))
        .arg("ratios")
        .arg(dir.path())
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1));
    assert_eq!(output.stdout, b"");
    assert_eq!(
        String::from_utf8(output.stderr)
            .unwrap()
            .matches("run.json")
            .count(),
        1
    );
}
