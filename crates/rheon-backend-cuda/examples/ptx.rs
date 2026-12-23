//! Emit the exact source used by the backend or compile it with NVRTC, without opening a device.

use std::{
    env,
    error::Error,
    io::{self, Write as _},
};

#[path = "../src/ptx.rs"]
mod ptx;

/// Write the translation unit or the resulting PTX to standard output.
fn main() -> Result<(), Box<dyn Error>> {
    let mut args = env::args().skip(1);
    let text = match (args.next().as_deref(), args.next()) {
        (Some("flags"), Some(arch)) if arch.starts_with("compute_") => ptx::flags(&arch).join("\n"),
        (Some("source"), None) => ptx::SOURCES.join("\n"),
        (Some(arch), None) if arch.starts_with("compute_") => ptx::compile(arch)?.to_src(),
        _ => return Err("expected source or a CUDA virtual architecture (e.g. compute_89)".into()),
    };
    io::stdout().write_all(text.as_bytes())?;
    Ok(())
}
