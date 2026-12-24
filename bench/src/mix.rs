//! The kind `gated-mix`: the mixer of a sublayer of gated streams, for the rows of one call.
//!
//! Inputs: `weights.safetensors`, each mixer's `{m}.norm` (`f32`, as applied), `{m}.down`, `{m}.up` and `{m}.inject`; `rows.safetensors`,
//! [`BATCHES`] sets of rows of streams, `streams`. Sample `i` mixes set `i % BATCHES` with mixer `i % mixers`: one mixer stays hot,
//! many are read from memory each time. Its output is the sublayer's input, `input`, and how much each stream gets, `inject`.

use std::path::Path;

use rheon_bench::{protocol::Verdict, stats::Draws};
use rheon_core::DType;
use serde::Deserialize;

use crate::{
    CaseError, Error, Float, Result, RunError,
    parts::{BATCHES, Named, apart, evens, floats, open, save},
};

/// The name of this kind.
pub const KIND: &str = "gated-mix";

/// What a case says.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Case {
    /// Sizes.
    pub sizes: Sizes,
    /// The type of the streams.
    pub activations: Float,
    /// The type the matrices are stored in.
    pub weights: Float,
    /// Different mixers, one per sample in turn.
    pub mixers: usize,
    /// Epsilon of the streams' norms.
    pub eps: f32,
    /// Decides all values.
    pub seed: u64,
}

/// Sizes of a mixer, and of a call.
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Sizes {
    /// Width of a stream.
    pub hidden: usize,
    /// Streams.
    pub streams: usize,
    /// Rank of the mixer.
    pub rank: usize,
    /// Rows of a call.
    pub rows: usize,
}

impl Sizes {
    /// Width of all streams.
    pub const fn width(&self) -> usize {
        self.hidden * self.streams
    }
}

/// Makes the inputs of `case` in `folder`.
#[expect(clippy::cast_precision_loss, reason = "sizes")]
pub fn generate(case: &Case, folder: &Path) -> Result<()> {
    let (s, mut draws) = (case.sizes, Draws::new(case.seed));
    let width = s.width();
    let mut weights = Vec::new();
    for m in 0..case.mixers.max(1) {
        let norm: Vec<f32> = evens(&mut draws, width, 0.5)
            .iter()
            .map(|w| 1.0 + w)
            .collect();
        let scale = |n: usize| 2.0 / (n as f32).sqrt();
        let matrix = |draws: &mut Draws, name: &str, shape: [usize; 2], scale: f32| {
            let values = evens(draws, shape[0] * shape[1], scale);
            Named::new(
                format!("{m}.{name}"),
                case.weights.dtype(),
                &shape,
                crate::parts::bytes(case.weights, &values),
            )
        };
        weights.push(Named::new(
            format!("{m}.norm"),
            DType::F32,
            &[width],
            crate::parts::bytes(Float::F32, &norm),
        ));
        weights.push(matrix(&mut draws, "down", [s.rank, width], scale(width)));
        weights.push(matrix(
            &mut draws,
            "up",
            [width, s.rank],
            2.0 * scale(s.rank),
        ));
        weights.push(matrix(
            &mut draws,
            "inject",
            [s.streams, width],
            scale(width),
        ));
    }
    save(&folder.join("weights.safetensors"), &weights)?;
    let rows = evens(&mut draws, BATCHES * s.rows * width, 2.0);
    let streams = Named::new(
        "streams",
        case.activations.dtype(),
        &[BATCHES * s.rows, width],
        crate::parts::bytes(case.activations, &rows),
    );
    save(&folder.join("rows.safetensors"), &[streams])
}

/// The exact answer of sample `id`, in `f64` and without rounding: each row's input and injection.
fn exact(case: &Case, folder: &Path, id: usize) -> Result<(Vec<f64>, Vec<f64>)> {
    let s = case.sizes;
    let width = s.width();
    let (weights, rows) = (
        open(&folder.join("weights.safetensors"))?,
        open(&folder.join("rows.safetensors"))?,
    );
    let m = id % case.mixers.max(1);
    let get = |file: &rheon_weights_safetensors::Safetensors<Vec<u8>>, name: &str| {
        let view = file
            .get(name)
            .ok_or_else(|| Error::Case(CaseError::Tensor(name.into())))?;
        floats(view.desc().dtype, view.bytes())
    };
    let (norm, down, up, inject) = (
        get(&weights, &format!("{m}.norm"))?,
        get(&weights, &format!("{m}.down"))?,
        get(&weights, &format!("{m}.up"))?,
        get(&weights, &format!("{m}.inject"))?,
    );
    let all = get(&rows, "streams")?;
    let set = id % BATCHES;
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
    let sigmoid = |v: f64| 1.0 / (1.0 + (-v).exp());
    let count = s.streams as f64;
    let (mut input, mut injected) = (Vec::new(), Vec::new());
    for row in all[set * s.rows * width..][..s.rows * width].chunks_exact(width) {
        let normed: Vec<f64> = (row.chunks_exact(s.hidden).zip(norm.chunks_exact(s.hidden)))
            .flat_map(|(x, w)| {
                let inverse = 1.0 / (dot(x, x) / s.hidden as f64 + f64::from(case.eps)).sqrt();
                x.iter().zip(w).map(move |(x, w)| x * inverse * w)
            })
            .collect();
        let low: Vec<f64> = (down.chunks_exact(width))
            .map(|d| {
                let v = dot(d, &normed) / count;
                v * sigmoid(v)
            })
            .collect();
        let gated: Vec<f64> = (up.chunks_exact(s.rank).zip(&normed))
            .map(|(u, n)| sigmoid(dot(u, &low)) * n)
            .collect();
        input.extend(
            (0..s.hidden)
                .map(|c| (0..s.streams).map(|k| gated[k * s.hidden + c]).sum::<f64>() / count),
        );
        injected.extend(
            inject
                .chunks_exact(width)
                .map(|k| 2.0 * sigmoid(dot(k, &normed) / count)),
        );
    }
    Ok((input, injected))
}

/// Checks the kept outputs: each within `limit` of the exact answer, relative to its largest value.
pub fn check(
    case: &Case,
    folder: &Path,
    outputs: &[rheon_bench::protocol::Output],
    limit: f64,
) -> Result<Verdict> {
    let mut far = 0.0_f64;
    for output in outputs {
        let (input, inject) = exact(case, folder, output.id)?;
        let got = open(&output.file)?;
        for (name, want) in [("input", &input), ("inject", &inject)] {
            let view = got
                .get(name)
                .ok_or_else(|| Error::Run(RunError::Missing(output.id, name.into())))?;
            far = far.max(apart(&floats(view.desc().dtype, view.bytes())?, want)?);
        }
    }
    Ok(Verdict {
        right: far <= limit,
        distance: Some(far),
        notes: format!("largest difference, relative to the largest value: {far:.3e}"),
    })
}
