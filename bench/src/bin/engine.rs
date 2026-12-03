//! rheon's engine: `engine cpu`, `engine cpu-steps` (experts step by step), or `engine metal`. `cpu-times` and `metal-times` take
//! named pieces, and the device's own times, too. `engine metal 1000000000` keeps as many bytes of freed memory, to use it again.

use std::{
    env,
    io::{stdin, stdout},
    process::ExitCode,
};

use bench_experts::RheonExperts;
use rheon_bench::{Error, Result, serve};
use rheon_core::Set;
use rheon_layers_moe::{ByParts, Own, Swiglu};
use rheon_quant_mlx::Affine;

type Kernels = Set<Swiglu, Affine, Own>;
type Steps = Set<Swiglu, Affine, ByParts>;

fn run(which: Option<&str>, keeps: Option<&str>) -> Result<()> {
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
        other => Err(Error::new(format!("no engine {other:?}"))),
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let arg = |at: usize| args.get(at).map(String::as_str);
    match run(arg(0), arg(1)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}
