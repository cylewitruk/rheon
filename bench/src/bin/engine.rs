//! rheon's engines. Of experts: `engine cpu`, `engine cpu-steps` (experts step by step), or `engine metal`. `cpu-times` and
//! `metal-times` take named pieces, and the device's own times, too. `engine metal 1000000000` keeps as many bytes of freed memory, to
//! use it again.
//!
//! Of single parts: `engine mix` and `engine scan`, each with any of `times` for the device's times, `apart` for each launch's,
//! `awake` to keep the GPU awake (`awake=<µs>` with launches of that length) and `kept` to use freed memory again;
//! `engine fp <form>`, a product with a matrix of small floats in form `packed` or `mlx`, with the same flags, and
//! for groups that take turns `grouped` (one call, the default) or `copied` (each group's rows copied out and back); `engine read <form>`,
//! rows reading by picks in the form chosen for each sequence (`chosen`), or in form `tree`, `head<splits>` (by head), `heads<splits>` (8 heads together) or
//! `once<splits>` (their scores once), with the same flags; `engine index <form>`, a piece of an index of weighted heads in the form
//! chosen (`chosen`), or picks by `counting` or a `threshold`,
//! with the same flags; `engine reads <bytes> <threads>`; `engine latent parts`, a step of a latent-attention layer by shared parts,
//! with `awake`, `kept` and `times`; `engine copies`, rows copied as `CopyRows` copies them, with `awake`, `kept` and `times`.

use std::{
    env,
    io::{stdin, stdout},
    process::ExitCode,
};

use bench_experts::{BenchProducts, RheonExperts, RheonRows};
#[cfg(target_os = "macos")]
use bench_experts::{
    Flags, Grouping, IndexArm, RheonFp, RheonIndex, RheonMix, RheonRead, RheonScan,
    copies::RheonCopies, latent::RheonLatent,
};
use rheon_backend_cuda::{Backend as Cuda, WarpExperts};
use rheon_bench::{Error, Result, serve};
use rheon_core::Set;
use rheon_layers::moe::{ByParts, Own, RunsExperts, Swiglu};
use rheon_quant_mlx::Affine;

type Kernels = Set<Swiglu, Affine, Own>;
type Steps = Set<Swiglu, Affine, ByParts>;

/// Serve one statically selected CUDA runner with the same memory reuse and arithmetic settings.
fn cuda<R: BenchProducts + RunsExperts<Cuda, Set<Swiglu, Affine, R>>>(backend: Cuda) -> Result<()> {
    let mut engine =
        RheonExperts::<_, Set<Swiglu, Affine, R>>::new("rheon", "CUDA", backend).fused();
    serve(&mut engine, stdin().lock(), stdout().lock())
}

fn run(which: Option<&str>, keeps: Option<&str>, flags: &[&str]) -> Result<()> {
    let more = flags.first().copied();
    if which == Some("cuda") {
        let backend = Cuda::new().map_err(|e| Error::new(e.to_string()))?;
        if let Some(bytes) = more {
            backend.keep_freed(
                bytes
                    .parse()
                    .map_err(|e| Error::new(format!("{bytes}: {e}")))?,
            );
        }
        return match keeps {
            Some("serial") => cuda::<Own>(backend),
            Some("warp") => cuda::<WarpExperts<false, false>>(backend),
            Some("grouped") => cuda::<WarpExperts<true, false>>(backend),
            Some("fused") => cuda::<WarpExperts<false, true>>(backend),
            Some("grouped-fused") => cuda::<WarpExperts<true, true>>(backend),
            _ => Err(Error::new(format!("no CUDA expert arm {keeps:?}"))),
        };
    }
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
        #[cfg(target_os = "macos")]
        Some("read") => {
            let splits = |word: &str, prefix: &str| word[prefix.len()..].parse().unwrap_or(1);
            let form = match keeps {
                Some("chosen") => None,
                Some("tree") => Some(rheon_backend_metal::ReadForm::Tree),
                Some(word) if word.starts_with("heads") => {
                    Some(rheon_backend_metal::ReadForm::Heads {
                        splits: splits(word, "heads"),
                    })
                }
                Some(word) if word.starts_with("head") => {
                    Some(rheon_backend_metal::ReadForm::ByHead {
                        splits: splits(word, "head"),
                    })
                }
                Some(word) if word.starts_with("once") => {
                    Some(rheon_backend_metal::ReadForm::ScoresOnce {
                        splits: splits(word, "once"),
                    })
                }
                other => {
                    return Err(Error::new(format!(
                        "no form {other:?}: chosen, tree, head<splits>, heads<splits> or once<splits>"
                    )));
                }
            };
            let flags = Flags::new(flags)?;
            serve(
                &mut RheonRead::new("rheon-read", form, flags)?,
                input,
                output,
            )
        }
        #[cfg(target_os = "macos")]
        Some("index") => {
            use rheon_backend_metal::PickForm;
            let arm = match keeps {
                Some("chosen") => IndexArm::Chosen,
                Some("counting") => IndexArm::Pick(PickForm::Counting),
                Some("threshold") => IndexArm::Pick(PickForm::Threshold),
                other => {
                    return Err(Error::new(format!(
                        "no form {other:?}: chosen, counting or threshold"
                    )));
                }
            };
            let flags = Flags::new(flags)?;
            serve(
                &mut RheonIndex::new("rheon-index", arm, flags)?,
                input,
                output,
            )
        }
        #[cfg(target_os = "macos")]
        Some("copies") => {
            // Its flags start at once.
            let flags: Vec<&str> = keeps.into_iter().chain(flags.iter().copied()).collect();
            serve(&mut RheonCopies::new(Flags::new(&flags)?)?, input, output)
        }
        #[cfg(target_os = "macos")]
        Some("latent") => {
            // The arm's word, as builds of earlier revisions take it, so that one configuration runs both.
            if keeps != Some("parts") {
                return Err(Error::new(format!("no arm {keeps:?}: parts")));
            }
            let engine = RheonLatent::new(Flags::new(flags)?);
            serve(&mut engine?, input, output)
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
    match run(arg(0), arg(1), &flags) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}
