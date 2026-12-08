//! Runs GLM-5.3-Flash with rheon's ready-made engine, alone or as the lead or the helper of two hosts: token ids in, token ids and
//! times out, one JSON object per line.
//!
//! ```text
//! glm5-flash --role alone|lead --model DIR --tokens IDS.json --new 128 [--settings HOST.toml] [--set path=value]...
//! glm5-flash --role helper --model DIR [--settings HOST.toml] [--set path=value]...
//! glm5-flash --role migrate|verify --model DIR --to DEST [--checksums true] [--threads N] [--set migrate.KEY=VALUE]... [--settings HOST.toml]
//! ```
//!
//! The reference's tuning is built in; `--settings` adds a host's (its `store.gib`, its `store.sources`), and each `--set` changes one
//! setting. Two hosts meet as JACCL's environment says (`JACCL_RANK`, `JACCL_IBV_DEVICES`, `JACCL_COORDINATOR`). Metal, so macOS.

#[cfg(target_os = "macos")]
mod program;

#[cfg(target_os = "macos")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    program::main()
}

#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("glm5-flash runs on Metal: macOS only");
}
