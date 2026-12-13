//! Quantizes a Qwen4 checkpoint's routed experts, the layer that guesses' too, to MLX's affine format: one file a feed of stacked
//! experts, named as MLX names them (`mlp.switch_mlp.{gate,up,down}_proj.{weight,scales,biases}`), beside nothing else. The folder is
//! written whole beside its place, then moved there; an existing folder isn't replaced.
//!
//! ```text
//! qwen4-quantize --model DIR --out DIR [--bits 4] [--group 64]
//! ```

use std::{env, error::Error, fs, path::PathBuf, process};

use qwen4::{feeds, metadata, quantized_feed, views};
use rheon::{
    quant_mlx::AffineParams,
    safetensors::{Checkpoint, write},
};
use rheon_arch_qwen4::Config;

fn main() -> Result<(), Box<dyn Error>> {
    let (mut model, mut out, mut bits, mut group) = (None, None, 4, 64);
    let mut args = env::args().skip(1);
    while let Some(name) = args.next() {
        let value = args
            .next()
            .ok_or_else(|| format!("{name} without a value"))?;
        match name.as_str() {
            "--model" => model = Some(PathBuf::from(value)),
            "--out" => out = Some(PathBuf::from(value)),
            "--bits" => bits = value.parse()?,
            "--group" => group = value.parse()?,
            _ => return Err(format!("an argument {name}").into()),
        }
    }
    let (model, out) = (model.ok_or("--model")?, out.ok_or("--out")?);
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
