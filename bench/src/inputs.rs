//! Made-up inputs.

use std::{
    fs::File,
    io::{BufWriter, Write},
    path::Path,
};

use half::bf16;
use rheon_bench::{Error, Result, stats::Draws};
use rheon_core::DType;
use serde_json::{Map, Value, json};

use crate::{Case, Float, PARTS, Picks, Sizes};

/// Rows that samples share, one after the other.
const BATCHES: usize = 8;

impl Float {
    /// The same for rheon.
    pub const fn dtype(self) -> DType {
        match self {
            Self::Bf16 => DType::BF16,
            Self::F32 => DType::F32,
        }
    }

    /// Its name in a safetensors file.
    const fn name(self) -> &'static str {
        match self {
            Self::Bf16 => "BF16",
            Self::F32 => "F32",
        }
    }

    fn write(self, to: &mut impl Write, value: f32) -> Result<()> {
        match self {
            Self::Bf16 => to.write_all(&bf16::from_f32(value).to_le_bytes())?,
            Self::F32 => to.write_all(&value.to_le_bytes())?,
        }
        Ok(())
    }
}

/// A safetensors file whose tensors are written one after the other, so that they needn't fit in memory.
struct Tensors {
    file: BufWriter<File>,
}

impl Tensors {
    /// A file of `tensors`: name, type, and shape of each, in the order they will be written.
    fn create(path: &Path, tensors: &[(String, &str, Vec<usize>)]) -> Result<Self> {
        let mut header = Map::new();
        let mut end = 0;
        for (name, dtype, shape) in tensors {
            let start = end;
            let width = if *dtype == "BF16" { 2 } else { 4 };
            end += shape.iter().product::<usize>() * width;
            let about = json!({ "dtype": dtype, "shape": shape, "data_offsets": [start, end] });
            header.insert(name.clone(), about);
        }
        let mut header = Value::Object(header).to_string().into_bytes();
        header.resize(header.len().next_multiple_of(8), b' ');
        let mut file = BufWriter::with_capacity(1 << 20, File::create(path)?);
        file.write_all(&(header.len() as u64).to_le_bytes())?;
        file.write_all(&header)?;
        Ok(Self { file })
    }

    fn finish(mut self) -> Result<()> {
        Ok(self.file.flush()?)
    }
}

/// A number from 0 up to 1.
fn even(draws: &mut Draws) -> f32 {
    (draws.next() >> 40) as f32 / (1_u32 << 24) as f32
}

/// A nearly normal number, of deviation 1.
fn bell(draws: &mut Draws) -> f32 {
    (0..12).map(|_| even(draws)).sum::<f32>() - 6.0
}

/// Weights whose rows have a length near one, so that nothing grows or shrinks much from step to step.
fn weights(case: &Case, path: &Path) -> Result<()> {
    let Case { sizes, weights, .. } = case;
    let (bits, scales) = (usize::from(weights.bits), weights.scales);
    let shapes = |part: usize| {
        let [rows, cols] = sizes.shape(part);
        let words = vec![sizes.experts, rows, cols * bits / 32];
        (words, vec![sizes.experts, rows, cols / weights.group])
    };
    let mut tensors = Vec::new();
    for (part, name) in PARTS.iter().enumerate() {
        tensors.push((format!("{name}.weight"), "U32", shapes(part).0));
    }
    for (part, name) in PARTS.iter().enumerate() {
        for of in ["scales", "biases"] {
            tensors.push((format!("{name}.{of}"), scales.name(), shapes(part).1));
        }
    }
    let mut to = Tensors::create(path, &tensors)?;
    let mut draws = Draws::new(case.seed);
    for part in 0..PARTS.len() {
        let words: usize = shapes(part).0.iter().product();
        for _ in 0..words / 2 {
            to.file.write_all(&draws.next().to_le_bytes())?;
        }
        if words % 2 == 1 {
            to.file.write_all(&(draws.next() as u32).to_le_bytes())?;
        }
    }
    let highest = f32::from((1_u16 << weights.bits) - 1);
    for part in 0..PARTS.len() {
        let [_, cols] = sizes.shape(part);
        let groups: usize = shapes(part).1.iter().product();
        // Values are even between ±highest/2 scales, whose deviation is highest/√12 scales.
        let scale = 12.0_f32.sqrt() / highest / (cols as f32).sqrt();
        let made: Vec<f32> = (0..groups)
            .map(|_| scale * (0.8 + 0.4 * even(&mut draws)))
            .collect();
        for &scale in &made {
            scales.write(&mut to.file, scale)?;
        }
        for &scale in &made {
            // Not quite in the middle.
            let bias = -scale * highest * (0.48 + 0.04 * even(&mut draws));
            scales.write(&mut to.file, bias)?;
        }
    }
    to.finish()
}

/// The picks of one row: different experts, in no order.
fn picks(sizes: &Sizes, how: Picks, hot: &[u32], draws: &mut Draws) -> Vec<u32> {
    let mut picked = Vec::with_capacity(sizes.top);
    while picked.len() < sizes.top {
        let expert = if how == Picks::Few && draws.below(10) < 9 {
            hot[draws.below(hot.len())]
        } else {
            draws.below(sizes.experts) as u32
        };
        if !picked.contains(&expert) {
            picked.push(expert);
        }
    }
    picked
}

fn trace(case: &Case, samples: usize, path: &Path) -> Result<()> {
    let sizes = &case.sizes;
    let batches = BATCHES.min(samples);
    let each = vec![samples, sizes.rows, sizes.top];
    let tensors = [
        ("picks".into(), "U32", each.clone()),
        ("weights".into(), "F32", each),
        (
            "x".into(),
            case.activations.name(),
            vec![batches, sizes.rows, sizes.hidden],
        ),
    ];
    let mut to = Tensors::create(path, &tensors)?;
    let mut draws = Draws::new(case.seed ^ 0x7472_6163_6500);
    let mut all: Vec<u32> = (0..sizes.experts as u32).collect();
    draws.shuffle(&mut all);
    let hot = &all[..(2 * sizes.top).min(sizes.experts)];
    for _ in 0..samples * sizes.rows {
        for pick in picks(sizes, case.picks, hot, &mut draws) {
            to.file.write_all(&pick.to_le_bytes())?;
        }
    }
    for _ in 0..samples * sizes.rows {
        let weights: Vec<f32> = (0..sizes.top).map(|_| 0.1 + even(&mut draws)).collect();
        let sum: f32 = weights.iter().sum();
        for weight in weights {
            to.file.write_all(&(weight / sum).to_le_bytes())?;
        }
    }
    for _ in 0..batches * sizes.rows * sizes.hidden {
        case.activations.write(&mut to.file, bell(&mut draws))?;
    }
    to.finish()
}

/// Makes the inputs of `case` for `samples` samples in `folder`.
pub fn generate(case: &Case, samples: usize, folder: &Path) -> Result<()> {
    let Case {
        sizes, weights: w, ..
    } = case;
    if case
        .clamp
        .is_some_and(|limit| limit.is_nan() || limit < 0.0)
    {
        return Err(Error::new(format!("no limit of {:?}", case.clamp)));
    }
    let whole = |width: usize| width > 0 && width.is_multiple_of(w.group.max(1));
    if w.group == 0
        || !whole(sizes.hidden)
        || !whole(sizes.inner)
        || ![4, 8].contains(&w.bits)
        || w.group % 8 != 0
    {
        return Err(Error::new(format!("{sizes:?} can't be stored as {w:?}")));
    }
    if sizes.top == 0 || sizes.top > sizes.experts || sizes.rows == 0 || sizes.experts > 1 << 16 {
        return Err(Error::new(format!("no picks of {sizes:?}")));
    }
    weights(case, &folder.join("weights.safetensors"))?;
    trace(case, samples, &folder.join("trace.safetensors"))
}
