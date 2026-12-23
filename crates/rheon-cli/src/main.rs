//! `rheon`: see the library's commands. macOS runs every command on Metal; other Unix, `run` of a dense family alone on the CPU, and
//! any rank over a routed set (`JACCL_RS_ROUTED`) on the CPU. Linux also offers explicit CUDA inference.
//! `relay` reads no model, anywhere.

#[cfg(all(unix, not(target_os = "macos")))]
use std::env;
#[cfg(unix)]
use std::io;
use std::process;

#[cfg(unix)]
use clap::Parser as _;

#[cfg(all(unix, not(target_os = "macos")))]
use rheon_cli::Loads;
#[cfg(unix)]
use rheon_cli::{FromEnv, Io, args, main_on, relay};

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
    let command = args::Command::parse();
    let ran = match &command {
        args::Command::Relay(given) => relay::<FromEnv>(given, &mut io),
        _ if command.backend() == Some(args::Chosen::Cuda) => {
            #[cfg(all(target_os = "linux", feature = "backend-cuda"))]
            {
                main_on::<rheon::cuda::Backend, FromEnv>(&command, &mut io)
            }
            #[cfg(not(all(target_os = "linux", feature = "backend-cuda")))]
            Err("CUDA requires a Linux build with --features backend-cuda".into())
        }
        _ => on_platform(&command, &mut io),
    };
    if let Err(error) = ran {
        eprintln!("rheon: {error}");
        process::exit(1);
    }
}

#[cfg(target_os = "macos")]
fn on_platform(command: &args::Command, io: &mut Io<'_>) -> Result<(), rheon_cli::Failure> {
    main_on::<rheon::metal::Backend, FromEnv>(command, io)
}

/// Off macOS, what is qualified: `run`, alone, of a dense family; and any rank over a routed set, on the CPU.
#[cfg(all(unix, not(target_os = "macos")))]
fn on_platform(command: &args::Command, io: &mut Io<'_>) -> Result<(), rheon_cli::Failure> {
    let dense = rheon_cli::family_of(command)?.loads == Loads::Dense;
    let alone = matches!(command, args::Command::Run(run) if run.role == args::Role::Alone);
    // A rank of a routed set: a lead or a helper of `run`, or a lead of `serve`.
    let linked = match command {
        args::Command::Run(run) => run.role != args::Role::Alone,
        args::Command::Serve(serve) => serve.role == args::Role::Lead,
        args::Command::Migrate(_) | args::Command::Verify(_) | args::Command::Relay(_) => false,
    };
    let routed = linked && env::var_os("JACCL_RS_ROUTED").is_some();
    if !(dense && alone || routed) {
        return Err(
            "off macOS, rheon runs a dense family alone (`run`, on the CPU), or a rank over a routed set (JACCL_RS_ROUTED)".into(),
        );
    }
    main_on::<rheon::cpu::Backend, FromEnv>(command, io)
}

/// The program is built on the builder, which is Unix-only.
#[cfg(not(unix))]
fn main() {
    eprintln!("rheon: the program runs on Unix only");
    process::exit(1);
}
