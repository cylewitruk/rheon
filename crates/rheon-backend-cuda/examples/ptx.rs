//! Emit the exact source used by the backend or compile it with NVRTC, without opening a device.

use std::{
    error::Error,
    io::{self, Write as _},
};

use clap::{CommandFactory as _, Parser, error::ErrorKind};

#[path = "../src/ptx.rs"]
mod ptx;

/// Emit CUDA source, NVRTC flags or compiled PTX without opening a device.
#[derive(Parser)]
#[command(version, name = "ptx")]
struct Args {
    /// 'source' to print CUDA, 'flags' to print compiler options, or `compute_NN` to compile.
    #[arg(value_name = "source|flags|compute_NN", value_parser = target)]
    target: Target,
    /// Virtual architecture for 'flags', e.g. `compute_89`.
    #[arg(value_name = "compute_NN", required_if_eq("target", "flags"), value_parser = architecture)]
    arch: Option<String>,
}

/// Operation named by the first positional argument.
#[derive(Clone)]
enum Target {
    /// Print compiler options.
    Flags,
    /// Print the translation unit.
    Source,
    /// Compile for a virtual architecture.
    Compile(String),
}

/// Keep the bare architecture syntax used by the compiler tools.
fn target(value: &str) -> Result<Target, &'static str> {
    match value {
        "flags" => Ok(Target::Flags),
        "source" => Ok(Target::Source),
        arch => architecture(arch).map(Target::Compile),
    }
}

/// Check the virtual architecture spelling before invoking NVRTC.
fn architecture(value: &str) -> Result<String, &'static str> {
    if value
        .strip_prefix("compute_")
        .is_some_and(|suffix| !suffix.is_empty())
    {
        Ok(value.to_owned())
    } else {
        Err("expected a CUDA virtual architecture such as compute_89")
    }
}

/// Write the translation unit, options or resulting PTX to standard output.
fn main() -> Result<(), Box<dyn Error>> {
    let args = Args::parse();
    let text = match (args.target, args.arch) {
        (Target::Flags, Some(arch)) => ptx::flags(&arch).join("\n"),
        (Target::Source, None) => ptx::SOURCES.join("\n"),
        (Target::Compile(arch), None) => ptx::compile(&arch)?.to_src(),
        _ => Args::command()
            .error(
                ErrorKind::ArgumentConflict,
                "only flags takes a second argument",
            )
            .exit(),
    };
    io::stdout().write_all(text.as_bytes())?;
    Ok(())
}
