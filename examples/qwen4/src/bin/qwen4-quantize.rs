//! Quantizes a Qwen4 checkpoint's routed experts, the layer that guesses' too, to MLX's affine format: one file a feed of stacked
//! experts, named as MLX names them (`mlp.switch_mlp.{gate,up,down}_proj.{weight,scales,biases}`), beside nothing else. The folder is
//! written whole beside its place, then moved there; an existing folder isn't replaced.
//!
//! ```text
//! qwen4-quantize --model DIR --out DIR [--bits 4] [--group 64]
//! ```

use std::{error::Error, fs, path::PathBuf, process};

use clap::Parser;
use qwen4::{feeds, metadata, quantized_feed, views};
use rheon::{
    quant_mlx::AffineParams,
    safetensors::{Checkpoint, write},
};
use rheon_arch_qwen4::Config;

/// Quantize the routed experts of a Qwen4 checkpoint in MLX affine format.
#[derive(Parser)]
#[command(name = env!("CARGO_BIN_NAME"), version)]
struct Args {
    /// Source checkpoint directory.
    #[arg(long, value_name = "DIR")]
    model: PathBuf,
    /// Destination directory, which must not exist.
    #[arg(long, value_name = "DIR")]
    out: PathBuf,
    /// Bits per weight.
    #[arg(long, default_value_t = 4)]
    bits: u8,
    /// Weights per quantization group.
    #[arg(long, default_value_t = 64)]
    group: usize,
}

fn main() -> Result<(), Box<dyn Error>> {
    let Args {
        model,
        out,
        bits,
        group,
    } = Args::parse();
    if out.exists() {
        return Err(format!("{} exists", out.display()).into());
    }
    let params = AffineParams::new(bits, group)?;
    let config: Config = serde_json::from_slice(&fs::read(model.join("config.json"))?)?;
    // SAFETY: nothing changes the model's files while this runs.
    let checkpoint = unsafe { Checkpoint::map(&model) }?;
    let name = out
        .file_name()
        .ok_or("--out names no folder")?
        .to_string_lossy();
    let partial = out.with_file_name(format!(".{name}.partial-{}", process::id()));
    if let Some(parent) = out.parent() {
        fs::create_dir_all(parent)?;
    }
    // A folder of its own: one that a failed run left isn't reused.
    fs::create_dir(&partial)?;
    for (at, feed) in feeds(&config, &checkpoint)?.iter().enumerate() {
        let tensors = quantized_feed(&checkpoint, &config, feed, params)?;
        let file = format!("experts-{at:02}.safetensors");
        fs::write(
            partial.join(&file),
            write(views(&tensors)?, &metadata(params))?,
        )?;
        println!("{feed} -> {file}");
    }
    fs::rename(&partial, &out)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use clap::Parser as _;

    use super::Args;

    #[test]
    fn paths_and_defaults() {
        let args =
            Args::try_parse_from(["qwen4-quantize", "--model", "src", "--out", "dst"]).unwrap();
        assert_eq!((args.bits, args.group), (4, 64));
        assert!(Args::try_parse_from(["qwen4-quantize", "--model", "src"]).is_err());
    }
}
