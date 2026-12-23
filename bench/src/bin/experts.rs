//! The programs of the kind: `experts generate <case> <folder>`, and `experts check <limit> <case> <outputs>`.

use std::process::ExitCode;

use bench_experts::{check, generate};
use rheon_bench::Error;
use serde_json::from_value;

mod kind;

fn main() -> ExitCode {
    kind::run(
        |case, folder| {
            let (parameters, samples) = kind::generated(case)?;
            generate(&parameters, samples, folder)
        },
        |case, limit, outputs| {
            let inputs = case.inputs.ok_or_else(|| Error::new("no inputs"))?;
            check(&from_value(case.with)?, &inputs, outputs, limit)
        },
    )
}
