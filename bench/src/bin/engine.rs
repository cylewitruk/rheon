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
    io::{stdin, stdout},
    process::ExitCode,
};

#[cfg(target_os = "linux")]
use bench_experts::projection::Runner;
use bench_experts::{BenchProducts, Result, RheonExperts, RheonRows};
use clap::{Parser, ValueEnum};
use rheon_backend_cuda::{Backend as Cuda, WarpExperts};
#[cfg(target_os = "linux")]
use rheon_backend_vulkan::{Backend, Projection};
use rheon_bench::Engine as Benchmark;
use rheon_core::Set;
use rheon_layers::moe::{ByParts, Own, RunsExperts, Swiglu};
use rheon_quant_mlx::Affine;

#[cfg(target_os = "macos")]
#[path = "engine/metal.rs"]
mod metal;

type Kernels = Set<Swiglu, Affine, Own>;
type Steps = Set<Swiglu, Affine, ByParts>;

/// Serve the selected benchmark on standard I/O.
fn serve(engine: &mut impl Benchmark) -> Result<()> {
    rheon_bench::serve(engine, stdin().lock(), stdout().lock()).map_err(Into::into)
}

/// Serve one statically selected CUDA runner with the same memory reuse and arithmetic settings.
fn cuda<R: BenchProducts + RunsExperts<Cuda, Set<Swiglu, Affine, R>>>(backend: Cuda) -> Result<()> {
    let mut engine =
        RheonExperts::<_, Set<Swiglu, Affine, R>>::new("rheon", "CUDA", backend).fused();
    serve(&mut engine)
}

/// Serve benchmark requests on standard input and write replies on standard output.
#[derive(Parser)]
#[command(name = env!("CARGO_BIN_NAME"), version, propagate_version = true)]
enum Engine {
    /// Run experts on the CPU.
    Cpu,
    /// Include CPU timings.
    CpuTimes,
    /// Run experts step by step on the CPU.
    CpuSteps,
    /// Run experts on CUDA.
    Cuda {
        /// Expert implementation.
        #[arg(value_enum)]
        arm: Arm,
        /// Freed bytes to retain for reuse.
        bytes: Option<usize>,
    },
    /// Read table rows with the given size and thread count.
    Reads {
        /// Bytes per read.
        bytes: usize,
        /// Reader threads.
        threads: usize,
    },
    /// Reuse one BF16 projection across samples.
    #[cfg(any(target_os = "linux", test))]
    Vulkan {
        /// Dense product schedule.
        form: Schedule,
        /// Index among hardware GPUs.
        #[arg(default_value_t = 0)]
        device: usize,
    },
    /// Metal engines available on macOS.
    #[cfg(target_os = "macos")]
    #[command(flatten)]
    Metal(metal::Engine),
}

/// Schedules for the same Vulkan projection.
#[cfg(any(target_os = "linux", test))]
#[derive(Clone, Copy, ValueEnum)]
enum Schedule {
    Scalar,
    PairRows,
    PairColumns,
}

/// CUDA expert implementations.
#[derive(Clone, Copy, ValueEnum)]
enum Arm {
    /// Serial execution.
    Serial,
    /// Warp parallel execution.
    Warp,
    /// Grouped warp execution.
    Grouped,
    /// Fused warp execution.
    Fused,
    /// Grouped and fused warp execution.
    GroupedFused,
}

/// Dispatch only after parsing the full command, before starting any device.
fn run(engine: Engine) -> Result<()> {
    let cpu = rheon_backend_cpu::Backend::new;
    match engine {
        Engine::Cpu | Engine::CpuTimes => {
            let mut runner = RheonExperts::<_, Kernels>::new("rheon", "CPU", cpu());
            if matches!(engine, Engine::CpuTimes) {
                runner = runner.timed();
            }
            serve(&mut runner)
        }
        Engine::CpuSteps => {
            let mut runner = RheonExperts::<_, Steps>::new("rheon-parts", "CPU", cpu());
            serve(&mut runner)
        }
        Engine::Cuda { arm, bytes } => {
            let backend = Cuda::new()?;
            if let Some(bytes) = bytes {
                backend.keep_freed(bytes);
            }
            match arm {
                Arm::Serial => cuda::<Own>(backend),
                Arm::Warp => cuda::<WarpExperts<false, false>>(backend),
                Arm::Grouped => cuda::<WarpExperts<true, false>>(backend),
                Arm::Fused => cuda::<WarpExperts<false, true>>(backend),
                Arm::GroupedFused => cuda::<WarpExperts<true, true>>(backend),
            }
        }
        #[cfg(target_os = "linux")]
        Engine::Vulkan { form, device } => {
            let schedule = match form {
                Schedule::Scalar => Projection::Scalar,
                Schedule::PairRows => Projection::PairRows,
                Schedule::PairColumns => Projection::PairColumns,
            };
            let backend = Backend::inference(device)?.with_projection(schedule);
            serve(&mut Runner::new(
                backend,
                format!("Vulkan {device} {schedule:?}"),
            ))
        }
        // Configuration tests parse every checked-in command on macOS.
        #[cfg(all(test, not(target_os = "linux")))]
        Engine::Vulkan { .. } => unreachable!("Vulkan benchmarks run on Linux"),
        Engine::Reads { bytes, threads } => serve(&mut RheonRows::new(bytes, threads)),
        #[cfg(target_os = "macos")]
        Engine::Metal(command) => command.run(),
    }
}

fn main() -> ExitCode {
    match run(Engine::parse()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use clap::{CommandFactory as _, Parser as _};

    use super::Engine;

    #[test]
    fn parse_before_device_setup() {
        Engine::command().debug_assert();
        #[cfg(target_os = "linux")]
        {
            assert!(Engine::try_parse_from(["engine", "vulkan", "scalar"]).is_ok());
            assert!(Engine::try_parse_from(["engine", "vulkan", "pair-rows", "1"]).is_ok());
            assert!(Engine::try_parse_from(["engine", "vulkan", "pair-columns"]).is_ok());
            assert!(Engine::try_parse_from(["engine", "vulkan", "unknown"]).is_err());
        }
        assert!(Engine::try_parse_from(["engine", "cpu", "extra"]).is_err());
        assert!(Engine::try_parse_from(["engine", "cuda", "grouped-fused", "1024"]).is_ok());
        assert!(Engine::try_parse_from(["engine", "cuda", "unknown"]).is_err());
        assert!(Engine::try_parse_from(["engine", "reads", "32"]).is_err());
    }
}
