//! Process-level CLI contracts, exercised without a device.

use std::process::Command;

/// The binaries share a package but must identify themselves by their own names.
#[test]
fn version_and_usage_are_separate_from_protocol_output() {
    for (program, name) in [
        (env!("CARGO_BIN_EXE_engine"), "engine"),
        (env!("CARGO_BIN_EXE_experts"), "experts"),
        (env!("CARGO_BIN_EXE_parts"), "parts"),
        (env!("CARGO_BIN_EXE_reads"), "reads"),
        (env!("CARGO_BIN_EXE_paletted"), "paletted"),
        (env!("CARGO_BIN_EXE_pool"), "pool"),
    ] {
        let version = Command::new(program).arg("--version").output().unwrap();
        assert!(version.status.success());
        assert_eq!(
            String::from_utf8(version.stdout).unwrap().trim(),
            format!("{name} {}", env!("CARGO_PKG_VERSION"))
        );

        let bad = Command::new(program).arg("--unknown").output().unwrap();
        assert_eq!(bad.status.code(), Some(2));
        assert!(bad.stdout.is_empty());
        assert!(String::from_utf8(bad.stderr).unwrap().contains("--unknown"));
    }
}
