//! The kind `fp-product`: products with a matrix of small floats, a scale per 32 values of a row, whose input rounds in blocks of 32
//! (E4M3 values, E8M0 scales, as products' inputs do in a checkpoint of FP8 weights with `dynamic` inputs); or with several such
//! matrices, one a group of each row, groups that take turns.
//!
//! Inputs: `product.safetensors`: the matrices' codes, `codes` (`U8`, `[groups · outputs, inputs]` for E4M3, `[groups · outputs,
//! inputs / 2]` for E2M1), their rows' scales, `scales` (`U8` E8M0, `[groups · outputs, inputs / 32]`), and [`BATCHES`] sets of rows,
//! `x`, `[rows, groups · inputs]`. Sample `i` multiplies set `i % BATCHES`. Its output is `y`, `[rows, groups · outputs]`: group `g` of
//! a row, the product of the row's group `g` with matrix `g`, rows `g · outputs` to `(g + 1) · outputs` of the codes.

use std::path::Path;

use rheon_bench::{Error, Result, protocol::Verdict, stats::Draws};
use rheon_core::{BlockEncoding, DType, Minifloat, ScaleRule};
use serde::Deserialize;

use crate::{
    Float,
    parts::{BATCHES, Named, bytes, evens, floats, open, save},
};

/// The name of this kind.
pub const KIND: &str = "fp-product";

/// Values that share a scale.
pub const RUN: usize = 32;

/// What a case says.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Case {
    /// Matrices, one a group of each row; 1 if left out.
    #[serde(default = "one")]
    pub groups: usize,
    /// Rows of a matrix.
    pub outputs: usize,
    /// Its columns.
    pub inputs: usize,
    /// Its elements' type.
    pub weights: Weights,
    /// Rows of the input.
    pub rows: usize,
    /// The input's type.
    pub activations: Float,
    /// Decides all values.
    pub seed: u64,
}

const fn one() -> usize {
    1
}

/// A matrix's element type.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Weights {
    E4m3,
    E2m1,
}

impl Weights {
    /// The element type.
    pub const fn minifloat(self) -> Minifloat {
        match self {
            Self::E4m3 => Minifloat::E4M3,
            Self::E2m1 => Minifloat::E2M1,
        }
    }

    /// Bytes of a row of `inputs` codes.
    pub const fn row_bytes(self, inputs: usize) -> usize {
        match self {
            Self::E4m3 => inputs,
            Self::E2m1 => inputs / 2,
        }
    }
}

/// How products' inputs round.
pub fn inputs() -> BlockEncoding {
    BlockEncoding::new(
        Minifloat::E4M3,
        RUN,
        Minifloat::E8M0,
        1e-4,
        ScaleRule::PowerUp,
    )
    .expect("a valid encoding")
}

/// Makes the inputs of `case` in `folder`: codes of numbers, scales from `2^-10` to `2^-4`, rows from -2 to 2.
pub fn generate(case: &Case, folder: &Path) -> Result<()> {
    let mut draws = Draws::new(case.seed);
    let code = |draws: &mut Draws| -> u8 {
        loop {
            let code = u8::try_from(draws.below(256)).unwrap_or(0);
            // E4M3's codes that aren't numbers; E2M1's are all numbers.
            if case.weights == Weights::E2m1 || code & 0x7f != 0x7f {
                return code;
            }
        }
    };
    let outputs = case.groups * case.outputs;
    let codes: Vec<u8> = (0..outputs * case.weights.row_bytes(case.inputs))
        .map(|_| code(&mut draws))
        .collect();
    let scales: Vec<u8> = (0..outputs * case.inputs / RUN)
        .map(|_| u8::try_from(117 + draws.below(7)).unwrap_or(127))
        .collect();
    let width = case.groups * case.inputs;
    let x = evens(&mut draws, BATCHES * case.rows * width, 2.0);
    save(
        &folder.join("product.safetensors"),
        &[
            Named::new(
                "codes",
                DType::U8,
                &[outputs, case.weights.row_bytes(case.inputs)],
                codes,
            ),
            Named::new("scales", DType::U8, &[outputs, case.inputs / RUN], scales),
            Named::new(
                "x",
                case.activations.dtype(),
                &[BATCHES * case.rows, width],
                bytes(case.activations, &x),
            ),
        ],
    )
}

/// A row of the matrix's values, each code times its run's scale, exactly.
fn row(case: &Case, codes: &[u8], scales: &[u8], at: usize) -> Vec<f64> {
    let element = case.weights.minifloat();
    let bytes =
        &codes[at * case.weights.row_bytes(case.inputs)..][..case.weights.row_bytes(case.inputs)];
    let scales = &scales[at * case.inputs / RUN..][..case.inputs / RUN];
    element
        .codes(bytes)
        .enumerate()
        .map(|(i, code)| {
            f64::from(element.decode(code)) * f64::from(Minifloat::E8M0.decode(scales[i / RUN]))
        })
        .collect()
}

/// The values of `dtype` that an `f32` sum of `terms`, added in any order and rounded once, may give.
fn interval(dtype: DType, terms: impl Iterator<Item = f64>) -> (f64, f64) {
    let (mut exact, mut size, mut count) = (0.0, 0.0, 0.0);
    for term in terms {
        exact += term;
        size += term.abs();
        count += 1.0;
    }
    let error = (count + 1.0) * 2_f64.powi(-24) * size;
    let end = |v: f64| match dtype {
        DType::BF16 => f64::from(half::bf16::from_f64(v).to_f32()),
        _ => f64::from(v as f32),
    };
    (end(exact - error), end(exact + error))
}

/// Terms a check adds, about: of large cases, every row's outputs at a stride.
const CHECKED: usize = 50_000_000;

/// Checks the kept outputs: each must be `[rows, groups · outputs]` of the activations' type, each value checked within the interval of
/// adding its exact products, the input as its encoding stores it, in any order: every output of small cases, and of large ones those
/// at a stride. The distance is the most values of a sample outside it.
pub fn check(
    case: &Case,
    folder: &Path,
    outputs: &[rheon_bench::protocol::Output],
) -> Result<Verdict> {
    let file = open(&folder.join("product.safetensors"))?;
    let get = |name: &str| {
        file.get(name)
            .ok_or_else(|| Error::new(format!("no {name}")))
    };
    let (codes, scales, x) = (get("codes")?, get("scales")?, get("x")?);
    let dtype = case.activations.dtype();
    let x = floats(dtype, x.bytes())?;
    let encoding = inputs();
    let (groups, all) = (case.groups, case.groups * case.outputs);
    let stride = (case.rows * all * case.inputs / CHECKED).max(1);
    // Rows of the matrices, `g · outputs + o` for output `o` of group `g`.
    let checked: Vec<usize> = (0..all).step_by(stride).collect();
    let weights: Vec<Vec<f64>> = (checked.iter())
        .map(|&o| row(case, codes.bytes(), scales.bytes(), o))
        .collect();
    let mut worst = 0;
    for output in outputs {
        let file = open(&output.file)?;
        let view = file.get("y").ok_or_else(|| Error::new("no y"))?;
        if view.desc().dtype != dtype || view.desc().shape != [case.rows, all] {
            return Ok(Verdict {
                right: false,
                distance: None,
                notes: format!(
                    "sample {}: y of {:?} {:?}",
                    output.id,
                    view.desc().dtype,
                    view.desc().shape
                ),
            });
        }
        let got = floats(dtype, view.bytes())?;
        let set = &x[output.id % BATCHES * case.rows * groups * case.inputs..]
            [..case.rows * groups * case.inputs];
        let mut outside = 0;
        // Row `r`'s group `g`.
        for (at, row) in set.chunks_exact(case.inputs).enumerate() {
            let (r, g) = (at / groups, at % groups);
            let row: Vec<f32> = row.iter().map(|&v| v as f32).collect();
            let (mut elements, mut run_scales) =
                (vec![0.0; case.inputs], vec![0.0; case.inputs / RUN]);
            encoding
                .split(&row, &mut elements, &mut run_scales)
                .map_err(|e| Error::new(e.to_string()))?;
            let own = g * case.outputs..(g + 1) * case.outputs;
            for (&o, w) in checked
                .iter()
                .zip(&weights)
                .filter(|(o, _)| own.contains(o))
            {
                let terms = (elements.iter().zip(w).enumerate())
                    .map(|(i, (e, w))| f64::from(*e) * w * f64::from(run_scales[i / RUN]));
                let (lo, hi) = interval(dtype, terms);
                let v = got[r * all + o];
                outside += usize::from(!(lo <= v && v <= hi));
            }
        }
        worst = worst.max(outside);
    }
    #[expect(clippy::cast_precision_loss, reason = "few")]
    let distance = worst as f64;
    Ok(Verdict {
        right: worst == 0,
        distance: Some(distance),
        notes: format!("most values of a sample outside their interval: {worst}"),
    })
}
