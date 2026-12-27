//! The programs of the kinds of single parts: `parts generate <case> <folder>`, and `parts check <limit> <case> <outputs>`. The case
//! says its kind: `dense-projection`, `fp-product`, `gated-mix`, `index-scan`, `latent-layer`, `picked-read`, `row-copies`, `table-rows` or
//! `weighted-index`.

use std::{path::Path, process::ExitCode};

use bench_experts::{
    CaseError, Error, Result, copies, fp, latent, mix, projection, read, scan, table, weighted,
};
use rheon_bench::protocol;
use serde_json::from_value;

mod kind;

use kind::generated;

/// Generate the inputs for the requested kind.
fn generate(case: &protocol::Case, folder: &Path) -> Result<()> {
    match case.kind.as_str() {
        copies::KIND => copies::generate(&generated(case)?.0, folder),
        projection::KIND => projection::generate(&generated(case)?.0, folder),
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
        other => Err(Error::Case(CaseError::Kind(other.into()))),
    }
}

/// Check the engine outputs with this kind's reference.
fn check(case: protocol::Case, limit: f64, list: &[protocol::Output]) -> Result<protocol::Verdict> {
    let folder = case
        .inputs
        .as_deref()
        .ok_or(Error::Case(CaseError::Inputs))?;
    match case.kind.as_str() {
        copies::KIND => copies::check(&from_value(case.with)?, folder, list),
        projection::KIND => projection::check(&from_value(case.with)?, folder, list),
        fp::KIND => fp::check(&from_value(case.with)?, folder, list),
        latent::KIND => latent::check(list),
        mix::KIND => mix::check(&from_value(case.with)?, folder, list, limit),
        read::KIND => read::check(&from_value(case.with)?, folder, list, limit),
        scan::KIND => scan::check(&from_value(case.with)?, folder, list, limit),
        table::KIND => table::check(&from_value(case.with)?, folder, list),
        weighted::KIND => weighted::check(&from_value(case.with)?, folder, list, limit),
        other => Err(Error::Case(CaseError::Kind(other.into()))),
    }
}

fn main() -> ExitCode {
    kind::run(generate, check)
}
