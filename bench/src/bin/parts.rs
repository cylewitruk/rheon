//! The programs of the kinds of single parts: `parts generate <case> <folder>`, and `parts check <limit> <case> <outputs>`. The case
//! says its kind: `fp-product`, `gated-mix`, `index-scan`, `latent-layer`, `picked-read`, `row-copies`, `table-rows` or
//! `weighted-index`.

use std::{fs, path::Path, process::ExitCode};

use bench_experts::{copies, fp, latent, mix, outputs, read, scan, table, weighted};
use rheon_bench::{Error, Result, protocol};
use serde::de::DeserializeOwned;
use serde_json::{from_slice, from_value};

fn generated<C: DeserializeOwned>(case: &protocol::Case) -> Result<(C, usize)> {
    let said = from_value(case.with["with"].clone())?;
    let samples = case.with["samples"]
        .as_u64()
        .and_then(|s| usize::try_from(s).ok());
    Ok((
        said,
        samples.ok_or_else(|| Error::new("no number of samples"))?,
    ))
}

fn generate(case: &protocol::Case, folder: &Path) -> Result<()> {
    match case.kind.as_str() {
        copies::KIND => copies::generate(&generated(case)?.0, folder),
        fp::KIND => fp::generate(&generated(case)?.0, folder),
        latent::KIND => latent::generate(&generated(case)?.0, folder),
        mix::KIND => mix::generate(&generated(case)?.0, folder),
        read::KIND => read::generate(&generated(case)?.0, folder),
        scan::KIND => scan::generate(&generated(case)?.0, folder),
        weighted::KIND => weighted::generate(&generated(case)?.0, folder),
        table::KIND => {
            let (said, samples) = generated(case)?;
            table::generate(&said, samples, folder)
        }
        other => Err(Error::new(format!("no kind {other}"))),
    }
}

fn check(
    case: &protocol::Case,
    limit: f64,
    list: &[protocol::Output],
) -> Result<protocol::Verdict> {
    let folder = case
        .inputs
        .as_deref()
        .ok_or_else(|| Error::new("no inputs"))?;
    match case.kind.as_str() {
        copies::KIND => copies::check(&from_value(case.with.clone())?, folder, list),
        fp::KIND => fp::check(&from_value(case.with.clone())?, folder, list),
        latent::KIND => latent::check(list),
        mix::KIND => mix::check(&from_value(case.with.clone())?, folder, list, limit),
        read::KIND => read::check(&from_value(case.with.clone())?, folder, list, limit),
        scan::KIND => scan::check(&from_value(case.with.clone())?, folder, list, limit),
        table::KIND => table::check(&from_value(case.with.clone())?, folder, list),
        weighted::KIND => weighted::check(&from_value(case.with.clone())?, folder, list, limit),
        other => Err(Error::new(format!("no kind {other}"))),
    }
}

fn run(arguments: &[&str]) -> Result<()> {
    match arguments {
        ["generate", case, folder] => generate(&from_slice(&fs::read(case)?)?, Path::new(folder)),
        ["check", limit, case, list] => {
            let limit = limit
                .parse()
                .map_err(|_| Error::new(format!("{limit} is no limit")))?;
            let case: protocol::Case = from_slice(&fs::read(case)?)?;
            let list = outputs(from_slice(&fs::read(list)?)?)?;
            println!("{}", serde_json::to_string(&check(&case, limit, &list)?)?);
            Ok(())
        }
        _ => Err(Error::new(
            "generate <case> <folder>, or check <limit> <case> <outputs>",
        )),
    }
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
