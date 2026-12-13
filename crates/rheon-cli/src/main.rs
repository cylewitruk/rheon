//! `rheon`: see the library's commands. macOS runs every command on Metal; elsewhere, `run` runs a dense family alone on the CPU.

use std::{env, io, process};

#[cfg(not(target_os = "macos"))]
use rheon::builder::detect::Detected;
use rheon_cli::{Io, args, main_on};

fn main() {
    let mut stdin = io::stdin();
    let (mut stdout, mut stderr) = (io::stdout(), io::stderr());
    let mut io = Io {
        stdin: &mut stdin,
        stdout: &mut stdout,
        stderr: &mut stderr,
        stop: None,
        listening: None,
    };
    let ran = args::read(env::args().skip(1)).and_then(|command| on_platform(&command, &mut io));
    if let Err(error) = ran {
        eprintln!("rheon: {error}");
        process::exit(1);
    }
}

#[cfg(target_os = "macos")]
fn on_platform(command: &args::Command, io: &mut Io<'_>) -> Result<(), rheon_cli::Failure> {
    main_on::<rheon::metal::Backend>(command, io)
}

/// Off macOS, what is qualified: `run`, alone, of a dense family.
#[cfg(not(target_os = "macos"))]
fn on_platform(command: &args::Command, io: &mut Io<'_>) -> Result<(), rheon_cli::Failure> {
    let dense = matches!(
        rheon_cli::family_of(command)?,
        Detected::Qwen4Dense | Detected::Llama
    );
    let alone = matches!(command, args::Command::Run(run) if run.role == args::Role::Alone);
    if !(dense && alone) {
        return Err("off macOS, rheon runs a dense family alone (`run`, on the CPU)".into());
    }
    main_on::<rheon::cpu::Backend>(command, io)
}
