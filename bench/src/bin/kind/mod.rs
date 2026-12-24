//! The common command line and JSON exchange of benchmark case generators and checkers.

use std::{
    fs,
    path::{Path, PathBuf},
    process::ExitCode,
};

use bench_experts::{CaseError, Error, Result};
use clap::Parser;
use rheon_bench::{Error as BenchError, protocol};
use serde::de::DeserializeOwned;
use serde_json::{from_slice, from_value};

/// Generate benchmark inputs or check an engine's outputs.
#[derive(Parser)]
#[command(name = env!("CARGO_BIN_NAME"), version, propagate_version = true)]
enum Command {
    /// Write inputs for the given case.
    Generate {
        /// Case description (JSON).
        case: PathBuf,
        /// Destination for input files.
        folder: PathBuf,
    },
    /// Print a JSON verdict for the supplied outputs.
    Check {
        /// Error tolerance.
        #[arg(allow_negative_numbers = true)]
        limit: f64,
        /// Case description (JSON).
        case: PathBuf,
        /// List of sample outputs (JSON).
        outputs: PathBuf,
    },
}

/// Read the generation parameters and sample count from a case.
pub fn generated<C: DeserializeOwned>(case: &protocol::Case) -> Result<(C, usize)> {
    let said = from_value(case.with["with"].clone())?;
    let samples = case.with["samples"]
        .as_u64()
        .and_then(|s| usize::try_from(s).ok());
    Ok((
        said,
        samples.ok_or_else(|| Error::Case(CaseError::Samples))?,
    ))
}

/// Read one of the protocol files with path and source intact.
fn document<T: DeserializeOwned>(path: &Path) -> Result<T> {
    let bytes = fs::read(path).map_err(|source| BenchError::File {
        path: path.to_owned(),
        source,
    })?;
    Ok(from_slice(&bytes).map_err(|source| BenchError::Document {
        path: path.to_owned(),
        source,
    })?)
}

/// Dispatch the two operations, leaving standard output to the protocol.
pub fn run(
    generate: impl FnOnce(&protocol::Case, &Path) -> Result<()>,
    check: impl FnOnce(protocol::Case, f64, &[protocol::Output]) -> Result<protocol::Verdict>,
) -> ExitCode {
    let execute = || -> Result<()> {
        match Command::parse() {
            Command::Generate { case, folder } => generate(&document(&case)?, &folder),
            Command::Check {
                limit,
                case,
                outputs,
            } => {
                let case = document(&case)?;
                let list: Vec<protocol::Output> = document(&outputs)?;
                let verdict = check(case, limit, &list)?;
                println!("{}", serde_json::to_string(&verdict)?);
                Ok(())
            }
        }
    };
    match execute() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}
