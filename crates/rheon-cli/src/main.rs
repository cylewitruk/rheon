//! `rheon`: see the library's commands. macOS runs every command on Metal; other Unix, `run` of a dense family alone on the CPU.

use std::process;
#[cfg(unix)]
use std::{env, io};

#[cfg(all(unix, not(target_os = "macos")))]
use rheon_cli::Loads;
#[cfg(unix)]
use rheon_cli::{Io, args, main_on};

#[cfg(unix)]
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
#[cfg(all(unix, not(target_os = "macos")))]
fn on_platform(command: &args::Command, io: &mut Io<'_>) -> Result<(), rheon_cli::Failure> {
    let dense = rheon_cli::family_of(command)?.loads == Loads::Dense;
    let alone = matches!(command, args::Command::Run(run) if run.role == args::Role::Alone);
    if !(dense && alone) {
        return Err("off macOS, rheon runs a dense family alone (`run`, on the CPU)".into());
    }
    main_on::<rheon::cpu::Backend>(command, io)
}

/// The program is built on the builder, which is Unix-only.
#[cfg(not(unix))]
fn main() {
    eprintln!("rheon: the program runs on Unix only");
    process::exit(1);
}
