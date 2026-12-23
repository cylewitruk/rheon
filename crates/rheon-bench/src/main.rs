//! `rheon-bench`: runs benchmarks, and makes their reports again.

#![forbid(unsafe_code)]

use std::{
    path::PathBuf,
    process::{ExitCode, exit},
};

use clap::{Parser, Subcommand};
use rheon_bench::{Error, Options, Result, Settings, drive, ratios, report, stop};

#[derive(Parser)]
#[command(
    version,
    propagate_version = true,
    about = "Times parts of models on any engine that takes part, and compares them."
)]
struct Arguments {
    #[command(subcommand)]
    what: What,
}

#[derive(Subcommand)]
enum What {
    /// Runs what the settings say.
    Run {
        /// Files with settings. A later one wins.
        #[arg(required = true)]
        settings: Vec<PathBuf>,
        /// A setting, as path=value. It wins over all files.
        #[arg(long = "set")]
        changes: Vec<String>,
        /// The folder for the results, which mustn't exist.
        #[arg(long)]
        to: PathBuf,
        /// Runs on a busy host, too.
        #[arg(long)]
        busy: bool,
    },
    /// Writes the report of a run again.
    Report {
        /// The folder with its results.
        run: PathBuf,
    },
    /// Writes each comparison of a run, unrounded, as a JSON document a line.
    Ratios {
        /// The folder with its results.
        run: PathBuf,
    },
}

fn run() -> Result<()> {
    match Arguments::parse().what {
        What::Run {
            settings,
            changes,
            to,
            busy,
        } => {
            let ended = ctrlc::set_handler(|| {
                stop();
                exit(130);
            });
            ended.map_err(|e| Error::new(e.to_string()))?;
            let (settings, unread) = Settings::read(&settings, &changes)?;
            for setting in &unread {
                eprintln!("nobody read {setting}");
            }
            drive(
                &settings,
                &unread,
                &Options {
                    to: to.clone(),
                    busy,
                },
            )?;
            print!("{}", report(&to)?);
        }
        What::Report { run } => print!("{}", report(&run)?),
        What::Ratios { run } => {
            for ratio in ratios(&run)? {
                println!("{}", serde_json::to_string(&ratio)?);
            }
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}
