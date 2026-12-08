//! Runs Qwen4 with experts with rheon's ready-made engine, alone or as the lead or the helper of two hosts: token ids in, token ids
//! and times out, one JSON object per line.
//!
//! ```text
//! qwen4 --role alone|lead --model DIR [--experts DIR] --tokens IDS.json --new 128 [--settings HOST.toml] [--set path=value]...
//! qwen4 --role helper --model DIR [--experts DIR] [--settings HOST.toml] [--set path=value]...
//! qwen4 --role migrate|verify --model DIR [--experts DIR] --to DEST [--checksums true] [--threads N] [--set migrate.KEY=VALUE]... [--settings HOST.toml]
//! ```
//!
//! `--experts` reads the routed experts quantized from a folder that `qwen4-quantize` wrote; `--warm true` reads the prompt's first
//! token before the timed run.
//!
//! The tuning is built in; `--settings` adds a host's (its `store.gib`, its `store.sources`), and each `--set` changes one setting.
//! Two hosts meet as JACCL's environment says (`JACCL_RANK`, `JACCL_IBV_DEVICES`, `JACCL_COORDINATOR`). Metal, so macOS.

#[cfg(target_os = "macos")]
mod program;

#[cfg(target_os = "macos")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    program::main()
}

#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("qwen4 runs on Metal: macOS only");
}
