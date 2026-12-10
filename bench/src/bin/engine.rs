//! rheon's engines. Of experts: `engine cpu`, `engine cpu-steps` (experts step by step), or `engine metal`. `cpu-times` and
//! `metal-times` take named pieces, and the device's own times, too. `engine metal 1000000000` keeps as many bytes of freed memory, to
//! use it again.
//!
//! Of single parts: `engine mix` and `engine scan`, each with any of `times` for the device's times, `apart` for each launch's,
//! `awake` to keep the GPU awake and `kept` to use freed memory again; `engine fp <form>`, a product with a matrix of small floats
//! in form `packed` or `mlx`, with the same flags, and
//! for groups that take turns `grouped` (one call, the default) or `copied` (each group's rows copied out and back); `engine reads <bytes> <threads>`.

use std::{
    env,
    io::{stdin, stdout},
    process::ExitCode,
};

#[cfg(target_os = "macos")]
use bench_experts::{Flags, Grouping, RheonFp, RheonMix, RheonScan};
use bench_experts::{RheonExperts, RheonRows};
use rheon_bench::{Error, Result, serve};
use rheon_core::Set;
use rheon_layers_moe::{ByParts, Own, Swiglu};
use rheon_quant_mlx::Affine;

type Kernels = Set<Swiglu, Affine, Own>;
type Steps = Set<Swiglu, Affine, ByParts>;

fn run(which: Option<&str>, keeps: Option<&str>, more: Option<&str>, flags: &[&str]) -> Result<()> {
    let (input, output) = (stdin().lock(), stdout().lock());
    let cpu = rheon_backend_cpu::Backend::new;
    match which {
        Some("cpu") => {
            let mut engine = RheonExperts::<_, Kernels>::new("rheon", "CPU", cpu());
            serve(&mut engine, input, output)
        }
        Some("cpu-times") => {
            let mut engine = RheonExperts::<_, Kernels>::new("rheon", "CPU", cpu()).timed();
            serve(&mut engine, input, output)
        }
        Some("cpu-steps") => {
            let mut engine = RheonExperts::<_, Steps>::new("rheon-parts", "CPU", cpu());
            serve(&mut engine, input, output)
        }
        #[cfg(target_os = "macos")]
        Some(which @ ("metal" | "metal-times")) => {
            let backend = rheon_backend_metal::Backend::new();
            let backend = backend.map_err(|e| Error::new(e.to_string()))?;
            if let Some(keeps) = keeps {
                let bytes = keeps.parse();
                backend.keep_freed(bytes.map_err(|e| Error::new(format!("{keeps}: {e}")))?);
            }
            let mut engine = RheonExperts::<_, Kernels>::new("rheon", "Metal", backend);
            if which == "metal-times" {
                engine = engine.timed();
            }
            serve(&mut engine, input, output)
        }
        #[cfg(target_os = "macos")]
        Some(which @ ("mix" | "scan")) => {
            let words: Vec<&str> = keeps.into_iter().chain(flags.iter().copied()).collect();
            let flags = Flags::new(&words)?;
            if which == "mix" {
                serve(&mut RheonMix::new("rheon-mix", flags)?, input, output)
            } else {
                serve(&mut RheonScan::new("rheon-scan", flags)?, input, output)
            }
        }
        #[cfg(target_os = "macos")]
        Some("fp") => {
            let form = match keeps {
                Some("packed") => rheon_backend_metal::Form::Packed,
                Some("mlx") => rheon_backend_metal::Form::Mlx,
                other => {
                    return Err(Error::new(format!("no form {other:?}: packed or mlx")));
                }
            };
            let grouping = if flags.contains(&"copied") {
                Grouping::Copied
            } else {
                Grouping::Grouped
            };
            let flags: Vec<&str> = (flags.iter().copied())
                .filter(|word| !matches!(*word, "grouped" | "copied"))
                .collect();
            let flags = Flags::new(&flags)?;
            serve(
                &mut RheonFp::new("rheon-fp", form, grouping, flags)?,
                input,
                output,
            )
        }
        Some("reads") => {
            let number = |arg: Option<&str>| {
                arg.and_then(|a| a.parse().ok())
                    .ok_or_else(|| Error::new(format!("{arg:?} is no number")))
            };
            serve(
                &mut RheonRows::new(number(keeps)?, number(more)?),
                input,
                output,
            )
        }
        other => Err(Error::new(format!("no engine {other:?}"))),
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let arg = |at: usize| args.get(at).map(String::as_str);
    let flags: Vec<&str> = args.iter().skip(2).map(String::as_str).collect();
    match run(arg(0), arg(1), arg(2), &flags) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}
