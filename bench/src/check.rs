//! The exact answer, in `f64` and without rounding, from the definition. It shares no code with any engine.

use std::path::Path;

use half::bf16;
use rheon_bench::{
    Error, Result,
    protocol::{Output, Verdict},
};
use rheon_core::{DType, TensorDesc};
use rheon_weights_safetensors::Safetensors;

use crate::{
    Case, Float, PARTS, Trace,
    files::{Stacked, told},
};

/// One projection of an expert, as exact numbers.
struct Matrix {
    rows: usize,
    cols: usize,
    values: Vec<f64>,
}

impl Matrix {
    /// `x · Mᵀ`.
    fn product(&self, x: &[f64]) -> Vec<f64> {
        let rows = self.values.chunks(self.cols);
        rows.map(|row| row.iter().zip(x).map(|(m, x)| m * x).sum())
            .collect()
    }
}

fn floats(dtype: DType, bytes: &[u8]) -> Result<Vec<f64>> {
    Ok(match dtype {
        DType::BF16 => {
            let values = bytes.as_chunks().0.iter();
            values
                .map(|&b| f64::from(bf16::from_le_bytes(b).to_f32()))
                .collect()
        }
        DType::F32 => {
            let values = bytes.as_chunks().0.iter();
            values.map(|&b| f64::from(f32::from_le_bytes(b))).collect()
        }
        other => return Err(Error::new(format!("values of type {other:?}"))),
    })
}

fn matrix<S: AsRef<[u8]>>(
    case: &Case,
    source: &Stacked<S>,
    expert: u32,
    part: usize,
) -> Result<Matrix> {
    use rheon_core::TensorSource as _;
    let [rows, cols] = case.sizes.shape(part);
    let find = |of: &str| {
        let name = format!("{expert}.{}.{of}", PARTS[part]);
        source.require(&name).map_err(told)
    };
    let (weight, scales, biases) = (find("weight")?, find("scales")?, find("biases")?);
    let scales = floats(scales.desc().dtype, scales.bytes())?;
    let biases = floats(biases.desc().dtype, biases.bytes())?;
    let (bits, group) = (usize::from(case.weights.bits), case.weights.group);
    let whole = scales.len() == rows * (cols / group) && biases.len() == scales.len();
    if !whole || weight.bytes().len() != rows * cols * bits / 8 {
        return Err(Error::new(format!(
            "expert {expert} isn't as the case says"
        )));
    }
    let each = 8 / bits;
    let packed = weight.bytes();
    let values = (0..rows * cols).map(|at| {
        // Values are packed from the low bits up.
        let value = (packed[at / each] >> (at % each * bits)) & (0xFF >> (8 - bits));
        let place = at / cols * (cols / group) + at % cols / group;
        scales[place] * f64::from(value) + biases[place]
    });
    Ok(Matrix {
        rows,
        cols,
        values: values.collect(),
    })
}

/// What expert `expert` makes of `x`.
fn expert<S: AsRef<[u8]>>(
    case: &Case,
    source: &Stacked<S>,
    expert: u32,
    x: &[f64],
) -> Result<Vec<f64>> {
    let of = |part| matrix(case, source, expert, part);
    let (gate, up) = (of(0)?.product(x), of(1)?.product(x));
    let limit = case.clamp.map(|limit| match case.activations {
        Float::Bf16 => f64::from(bf16::from_f32(limit).to_f32()),
        Float::F32 => f64::from(limit),
    });
    let limit = limit.unwrap_or(f64::INFINITY);
    let act: Vec<f64> = gate
        .into_iter()
        .zip(up)
        .map(|(gate, up)| {
            let gate = gate.min(limit);
            gate / (1.0 + (-gate).exp()) * up.min(limit).max(-limit)
        })
        .collect();
    let down = of(2)?;
    debug_assert_eq!(down.rows, case.sizes.hidden);
    Ok(down.product(&act))
}

/// The exact rows of sample `id`.
fn exact<S: AsRef<[u8]>>(
    case: &Case,
    source: &Stacked<S>,
    trace: &Trace,
    id: usize,
) -> Result<Vec<Vec<f64>>> {
    let (picks, weights) = (trace.picks(id)?, trace.weights(id)?);
    let batches = trace.batches()?;
    let x = &batches[trace.batch(id)];
    let x = floats(x.desc().dtype, x.bytes())?;
    (0..trace.rows)
        .map(|row| {
            let own = row * trace.top..(row + 1) * trace.top;
            let mut sum = vec![0.0; case.sizes.hidden];
            for (&pick, &weight) in picks[own.clone()].iter().zip(&weights[own]) {
                let x = &x[row * case.sizes.hidden..][..case.sizes.hidden];
                let made = expert(case, source, pick, x)?;
                sum.iter_mut()
                    .zip(made)
                    .for_each(|(s, m)| *s += f64::from(weight) * m);
            }
            Ok(sum)
        })
        .collect()
}

/// Checks `outputs` of a case, whose inputs are in `folder`: each row within `limit` of the exact one, relative to its largest
/// value.
pub fn check(case: &Case, folder: &Path, outputs: &[Output], limit: f64) -> Result<Verdict> {
    if !limit.is_finite() || limit < 0.0 {
        return Err(Error::new(format!("{limit} is no limit")));
    }
    let path = folder.join("weights.safetensors");
    // SAFETY: the inputs are put in place whole, and nobody changes them.
    let source = Stacked(unsafe { Safetensors::map(&path) }.map_err(told)?);
    let trace = Trace::read(folder)?;
    let (mut worst, mut notes) = (0.0_f64, Vec::new());
    for Output { id, file } in outputs {
        let made = Safetensors::read(file).map_err(told)?;
        let want = exact(case, &source, &trace, *id)?;
        if want.iter().flatten().any(|v| !v.is_finite()) {
            return Err(Error::new(format!("sample {id} has no finite answer")));
        }
        let shape = TensorDesc::new(case.activations.dtype(), [trace.rows, case.sizes.hidden]);
        let got = made.get("out").filter(|out| *out.desc() == shape);
        let Some(got) = got else {
            notes.push(format!("sample {id} isn't {shape:?}"));
            continue;
        };
        let got = floats(got.desc().dtype, got.bytes())?;
        if got.iter().any(|v| !v.is_finite()) {
            worst = f64::INFINITY;
            notes.push(format!("sample {id} isn't finite"));
            continue;
        }
        for (row, (got, want)) in got.chunks(case.sizes.hidden).zip(&want).enumerate() {
            let largest = want.iter().fold(1e-6_f64, |most, v| most.max(v.abs()));
            let apart = got.iter().zip(want).map(|(g, w)| (g - w).abs() / largest);
            let apart = apart.fold(0.0_f64, f64::max);
            worst = worst.max(apart);
            if apart > limit {
                notes.push(format!("sample {id}, row {row}: {apart:.2e}"));
            }
        }
    }
    notes.truncate(4);
    Ok(Verdict {
        right: notes.is_empty() && !outputs.is_empty(),
        distance: worst.is_finite().then_some(worst),
        notes: notes.join("; "),
    })
}

#[cfg(test)]
mod tests {
    use std::{collections::BTreeMap, fs};

    use rheon_core::{TensorDesc, TensorView};
    use rheon_weights_safetensors::write;
    use serde_json::{from_value, json};

    use super::*;

    fn bytes(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    /// Two experts whose answers are known by hand. Every weight of expert `e`'s gate is `e + 1`, of its up `(e + 1) / 2`, and of its
    /// down `1 / 4`: all packed values are 1, and biases 0. Only the first value of a row isn't 0.
    #[test]
    fn it_is_what_the_definition_gives_by_hand() {
        let folder = tempfile::tempdir().unwrap();
        let case: Case = from_value(json!({
            "sizes": { "hidden": 8, "inner": 8, "experts": 2, "top": 2, "rows": 2 },
            "formula": "swiglu-1", "clamp": 3.0, "activations": "f32",
            "weights": { "bits": 4, "group": 8, "scales": "f32" },
            "weight_rounding": "stored", "combine": "by-id-1", "picks": "any", "seed": 1,
        }))
        .unwrap();
        let ones = vec![0x11; 2 * 8 * 4];
        let word = TensorDesc::new(DType::U32, [2, 8, 1]);
        let scale = TensorDesc::new(DType::F32, [2, 8, 1]);
        let of = |expert: [f32; 2]| bytes(&expert.map(|e| [e; 8]).concat());
        let scales = [of([1.0, 2.0]), of([0.5, 1.0]), of([0.25, 0.25])];
        let zeros = bytes(&[0.0; 16]);
        let names: Vec<[String; 3]> = PARTS
            .iter()
            .map(|p| ["weight", "scales", "biases"].map(|n| format!("{p}.{n}")))
            .collect();
        let mut tensors = Vec::new();
        for ([weight, own, biases], scales) in names.iter().zip(&scales) {
            tensors.push((
                weight.as_str(),
                TensorView::new(word.clone(), &ones).unwrap(),
            ));
            tensors.push((
                own.as_str(),
                TensorView::new(scale.clone(), scales).unwrap(),
            ));
            tensors.push((
                biases.as_str(),
                TensorView::new(scale.clone(), &zeros).unwrap(),
            ));
        }
        let file = write(tensors, &BTreeMap::new()).unwrap();
        fs::write(folder.path().join("weights.safetensors"), file).unwrap();
        // Sample 0 picks expert 1, then 0, in both rows; sample 1 the other way around, with its own rows.
        let picks: Vec<u8> = [1_u32, 0, 1, 0, 0, 1, 0, 1]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        let weights = bytes(&[0.25, 0.75, 0.5, 0.5, 1.0, 0.0, 0.0, 1.0]);
        let mut x = [0.0; 32];
        for (row, first) in [0.5, -2.0, 1.0, 4.0].into_iter().enumerate() {
            x[8 * row] = first;
        }
        let x = bytes(&x);
        let view = |desc, bytes| TensorView::new(desc, bytes).unwrap();
        let each = |dtype| TensorDesc::new(dtype, [2, 2, 2]);
        let tensors = [
            ("picks", view(each(DType::U32), &picks)),
            ("weights", view(each(DType::F32), &weights)),
            ("x", view(TensorDesc::new(DType::F32, [2, 2, 8]), &x)),
        ];
        let file = write(tensors, &BTreeMap::new()).unwrap();
        fs::write(folder.path().join("trace.safetensors"), file).unwrap();

        // Eight equal values between the projections, times 1/4.
        let expert = |e: f64, x: f64| {
            let gate = ((e + 1.0) * x).min(3.0);
            let up = ((e + 1.0) / 2.0 * x).clamp(-3.0, 3.0);
            2.0 * gate / (1.0 + (-gate).exp()) * up
        };
        let want = [
            0.25 * expert(1.0, 0.5) + 0.75 * expert(0.0, 0.5),
            0.5 * expert(1.0, -2.0) + 0.5 * expert(0.0, -2.0),
            expert(0.0, 1.0),
            expert(1.0, 4.0),
        ];
        // The limit matters in the last.
        assert!((want[3] - 2.0 * 3.0 / (1.0 + (-3.0_f64).exp()) * 3.0).abs() < 1e-12);
        let verdict = |id: usize, rows: [f64; 2], limit: f64| {
            let made: Vec<f32> = rows.iter().flat_map(|v| [*v as f32; 8]).collect();
            let made = bytes(&made);
            let out = TensorView::new(TensorDesc::new(DType::F32, [2, 8]), &made).unwrap();
            let file = folder.path().join("out.safetensors");
            fs::write(&file, write([("out", out)], &BTreeMap::new()).unwrap()).unwrap();
            check(&case, folder.path(), &[Output { id, file }], limit)
        };
        for (id, rows) in [(0, [want[0], want[1]]), (1, [want[2], want[3]])] {
            let got = verdict(id, rows, 1e-6).unwrap();
            assert!(got.right, "{id}: {}", got.notes);
        }
        assert!(!verdict(0, [want[1], want[0]], 1e-6).unwrap().right);
        assert!(!verdict(1, [want[2], want[3] * 1.01], 1e-3).unwrap().right);
        for value in [f64::NAN, f64::INFINITY] {
            assert!(!verdict(0, [want[0], value], 1e6).unwrap().right);
            assert!(verdict(0, [want[0], want[1]], value).is_err());
        }
        assert!(verdict(0, [want[0], want[1]], -1.0).is_err());
        // Inputs without a finite answer can't be checked.
        let mut bad = weights.clone();
        bad[..4].copy_from_slice(&f32::NAN.to_le_bytes());
        let tensors = [
            ("picks", view(each(DType::U32), &picks)),
            ("weights", view(each(DType::F32), &bad)),
            ("x", view(TensorDesc::new(DType::F32, [2, 2, 8]), &x)),
        ];
        let file = write(tensors, &BTreeMap::new()).unwrap();
        fs::write(folder.path().join("trace.safetensors"), file).unwrap();
        let refused = verdict(0, [want[0], want[1]], 1e-6)
            .unwrap_err()
            .to_string();
        assert!(refused.contains("no finite answer"), "{refused}");
        assert!(verdict(1, [want[2], want[3]], 1e-6).unwrap().right);
    }
}
