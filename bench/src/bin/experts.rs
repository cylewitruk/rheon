//! The programs of the kind: `experts generate <case> <folder>`, and `experts check <limit> <case> <outputs>`.

use std::{fs, path::Path, process::ExitCode};

use bench_experts::{Case, check, generate};
use rheon_bench::{Error, Result, protocol};
use serde_json::{Value, from_slice, from_value};

fn run(arguments: &[&str]) -> Result<()> {
    match arguments {
        ["generate", case, folder] => {
            let case: protocol::Case = from_slice(&fs::read(case)?)?;
            let said: Case = from_value(case.with["with"].clone())?;
            let samples = case.with["samples"]
                .as_u64()
                .and_then(|s| usize::try_from(s).ok());
            let samples = samples.ok_or_else(|| Error::new("no number of samples"))?;
            generate(&said, samples, Path::new(folder))
        }
        ["check", limit, case, outputs] => {
            let limit = limit
                .parse()
                .map_err(|_| Error::new(format!("{limit} is no limit")))?;
            let case: protocol::Case = from_slice(&fs::read(case)?)?;
            let said: Case = from_value(case.with)?;
            let inputs = case.inputs.ok_or_else(|| Error::new("no inputs"))?;
            let outputs = from_slice(&fs::read(outputs)?)?;
            let verdict = check(&said, &inputs, &outputs_of(outputs)?, limit)?;
            println!("{}", serde_json::to_string(&verdict)?);
            Ok(())
        }
        _ => Err(Error::new(
            "generate <case> <folder>, or check <limit> <case> <outputs>",
        )),
    }
}

fn outputs_of(list: Value) -> Result<Vec<protocol::Output>> {
    Ok(from_value(list)?)
}

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let arguments: Vec<&str> = arguments.iter().map(String::as_str).collect();
    match run(&arguments) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}
