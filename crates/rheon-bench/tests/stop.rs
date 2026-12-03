//! Stopping everything. In a program of its own, as nothing starts afterwards.

use std::fs;

use rheon_bench::{Options, Settings, drive, stop};
use serde_json::json;

#[test]
fn nothing_starts_after_everything_was_stopped() {
    let folder = tempfile::tempdir().unwrap();
    let file = folder.path().join("settings.json");
    let mark = folder.path().join("started");
    let touch = ["touch".into(), mark.display().to_string()];
    let document = json!({
        "engine": { "a": { "command": touch } },
        "case": [{
            "name": "first",
            "kind": "work",
            "samples": { "warm_up": 0, "timed": 1, "gap_us": 0 },
        }],
        "compare": [["a", "a"]],
    });
    fs::write(&file, document.to_string()).unwrap();
    let (settings, _) = Settings::read(&[file], &[]).unwrap();
    stop();
    let to = folder.path().join("run");
    drive(
        &settings,
        &[],
        &Options {
            to: to.clone(),
            busy: false,
        },
    )
    .unwrap();
    let report = fs::read_to_string(to.join("report.md")).unwrap();
    assert!(
        report.contains("**Failed**: everything was stopped"),
        "{report}"
    );
    assert!(!mark.exists());
}
