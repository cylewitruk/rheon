//! The kind `weighted-index`: the pieces of an index of weighted heads, each alone, as `piece` says.
//!
//! - `scores`: each row's scores of its sequence's keys, `Σ_h w_h · max(q_h · k, 0)`, `w = weights · scale`, `scale = (heads ·
//!   dim)^-1/2`, in `profile`. Inputs `queries`, `[BATCHES · rows, heads · dim]`, `weights`, `[BATCHES · rows, heads]`, and `keys`,
//!   `[sequences · entries, dim]`. Output `scores`, `[rows, entries]` `f32`.
//! - `pick`: each row's best `keep` of its `entries` places, all of them visible, of those a mask allows if `eligible` is given (that
//!   many places a row, in blocks of 8). Inputs `scores`, `[BATCHES · rows, entries]` `f32`, and `mask`, `[BATCHES · rows, entries]`
//!   `U8`. Output `picks`, `[rows, keep]` `U32`.
//! - `candidates`: the model's candidate blocks of each row: maxima of blocks of `block` entries, the newest visible one pinned, the
//!   best `keep` blocks of those holding a visible entry, a mask of their entries. A sequence's last row sees its `entries`, each row
//!   before it one fewer. Input `scores`, as for `pick`. Output `mask`, `[rows, entries]` `U8`.
//! - `pool`: each sequence's `held` rows of an unfinished group and the step's own, of the groups of `block` rows they complete,
//!   gathered and pooled, a softmax over each group's rows of gates, each channel on its own, from `+0`; a step completing none
//!   launches nothing. Inputs `values` and `gates`, `[BATCHES · sequences · (held + own rows), width]` `f32`, each sequence's held rows
//!   first. Output `pooled`, `[sequences · groups, width]` of the activations' type, each sequence's groups in turn.
//!
//! Sample `i` takes set `i % BATCHES`.

use std::path::Path;

use half::bf16;
use rheon_bench::{protocol::Verdict, stats::Draws};
use rheon_core::DType;
use serde::Deserialize;

use crate::{
    CaseError, Error, Float, Result,
    parts::{BATCHES, Named, bytes, evens, floats, open, save, step},
};

/// The name of this kind.
pub const KIND: &str = "weighted-index";

/// Keys of a segment of a grown cache.
pub const SEGMENT: usize = 4096;

/// Places of a block of a mask of eligible places.
const ELIGIBLE: usize = 8;

/// Which piece a case runs.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Piece {
    Scores,
    Pick,
    Candidates,
    Pool,
}

/// How keys are held: in one buffer a sequence, or in segments of [`SEGMENT`] keys, a buffer each.
#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Layout {
    #[default]
    Contiguous,
    Grown,
}

/// How scores round: as the reference does, in the activations' type, or in `f32`.
#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Rounds {
    #[default]
    Replay,
    Native,
}

/// What a case says.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Case {
    pub piece: Piece,
    /// Rows of the call, the sequences' in equal parts.
    pub rows: usize,
    /// Sequences of the call.
    #[serde(default = "one")]
    pub sequences: usize,
    /// Keys of each sequence, or places of a row.
    #[serde(default)]
    pub entries: usize,
    /// Places a row keeps, or candidate blocks.
    #[serde(default)]
    pub keep: usize,
    /// Places of a row that a mask allows, if any.
    #[serde(default)]
    pub eligible: Option<usize>,
    /// Heads of a query, and the width of a head and a key.
    #[serde(default)]
    pub heads: usize,
    #[serde(default)]
    pub dim: usize,
    /// Entries of a candidate block, or rows of a pooled group.
    #[serde(default)]
    pub block: usize,
    /// Channels of a pooled row.
    #[serde(default)]
    pub width: usize,
    /// Rows of an unfinished group that each sequence held before the step.
    #[serde(default)]
    pub held: usize,
    #[serde(default)]
    pub profile: Rounds,
    #[serde(default)]
    pub layout: Layout,
    pub activations: Float,
    pub seed: u64,
}

const fn one() -> usize {
    1
}

impl Case {
    /// Rows of a sequence.
    pub const fn own_rows(&self) -> usize {
        self.rows / self.sequences
    }

    /// Rows of a sequence's inputs: those it held, then its own.
    pub const fn pooled_rows(&self) -> usize {
        self.held + self.own_rows()
    }

    /// Groups each sequence's step completes.
    pub const fn groups(&self) -> usize {
        self.pooled_rows() / self.block
    }

    /// Entries that each row sees: a sequence's last row its `entries`, each before it one fewer.
    pub fn seen(&self) -> Vec<usize> {
        (0..self.rows)
            .map(|row| self.entries + 1 + row % self.own_rows() - self.own_rows())
            .collect()
    }

    fn check(&self) -> Result<()> {
        let rows = self.sequences > 0 && self.rows > 0 && self.rows.is_multiple_of(self.sequences);
        let fits = rows
            && match self.piece {
                Piece::Scores => self.heads > 0 && self.dim > 0 && self.entries > 0,
                Piece::Pick => self.entries > 0 && self.keep > 0,
                Piece::Candidates => {
                    self.block > 0 && self.keep > 0 && self.entries >= self.own_rows()
                }
                Piece::Pool => self.block > 0 && self.width > 0 && self.held < self.block,
            };
        fits.then_some(())
            .ok_or_else(|| Error::Case(CaseError::Weighted(Box::new(self.clone()))))
    }
}

/// Scores of `count`: values of `bf16` from -1 to 1, as many places, each row's own, tie as values of `f32` scores do.
fn scores(draws: &mut Draws, count: usize) -> Vec<f32> {
    evens(draws, count, 1.0)
        .into_iter()
        .map(|v| bf16::from_f32(v).to_f32())
        .collect()
}

/// Makes the inputs of `case` in `folder`.
pub fn generate(case: &Case, folder: &Path) -> Result<()> {
    case.check()?;
    let mut draws = Draws::new(case.seed);
    let (float, rows) = (case.activations, case.rows);
    let f32s = |v: &[f32]| v.iter().flat_map(|v| v.to_le_bytes()).collect();
    let tensors = match case.piece {
        Piece::Scores => {
            let width = case.heads * case.dim;
            vec![
                Named::new(
                    "queries",
                    float.dtype(),
                    &[BATCHES * rows, width],
                    bytes(float, &evens(&mut draws, BATCHES * rows * width, 4.0)),
                ),
                Named::new(
                    "weights",
                    float.dtype(),
                    &[BATCHES * rows, case.heads],
                    bytes(float, &evens(&mut draws, BATCHES * rows * case.heads, 2.0)),
                ),
                Named::new(
                    "keys",
                    float.dtype(),
                    &[case.sequences * case.entries.max(1), case.dim],
                    bytes(
                        float,
                        &evens(
                            &mut draws,
                            case.sequences * case.entries.max(1) * case.dim,
                            1.0,
                        ),
                    ),
                ),
            ]
        }
        Piece::Pick | Piece::Candidates => {
            let places = case.entries;
            let mut tensors = vec![Named::new(
                "scores",
                DType::F32,
                &[BATCHES * rows, places],
                f32s(&scores(&mut draws, BATCHES * rows * places)),
            )];
            if let Some(eligible) = case.eligible.filter(|_| case.piece == Piece::Pick) {
                let blocks = places.div_ceil(ELIGIBLE);
                let mut mask = vec![0_u8; BATCHES * rows * places];
                for row in mask.chunks_mut(places) {
                    let mut taken = vec![false; blocks];
                    let wanted = eligible.div_ceil(ELIGIBLE).min(blocks);
                    let mut marked = 0;
                    while marked < wanted {
                        let block = draws.below(blocks);
                        if !taken[block] {
                            taken[block] = true;
                            marked += 1;
                            let first = block * ELIGIBLE;
                            row[first..(first + ELIGIBLE).min(places)].fill(1);
                        }
                    }
                }
                tensors.push(Named::new(
                    "mask",
                    DType::U8,
                    &[BATCHES * rows, places],
                    mask,
                ));
            }
            tensors
        }
        Piece::Pool => {
            let rows = BATCHES * case.sequences * case.pooled_rows();
            let (all, shape) = (rows * case.width, [rows, case.width]);
            vec![
                Named::new(
                    "values",
                    DType::F32,
                    &shape,
                    f32s(&evens(&mut draws, all, 2.0)),
                ),
                Named::new(
                    "gates",
                    DType::F32,
                    &shape,
                    f32s(&evens(&mut draws, all, 4.0)),
                ),
            ]
        }
    };
    save(&folder.join("index.safetensors"), &tensors)
}

/// Values of tensor `name` of the inputs, as numbers, or bytes.
struct Inputs(rheon_weights_safetensors::Safetensors<Vec<u8>>);

impl Inputs {
    fn floats(&self, name: &str, dtype: DType) -> Result<Vec<f64>> {
        floats(dtype, self.bytes(name)?)
    }

    fn bytes(&self, name: &str) -> Result<&[u8]> {
        Ok(self
            .0
            .get(name)
            .ok_or_else(|| Error::Case(CaseError::Tensor(name.into())))?
            .bytes())
    }
}

/// The best `keep` of `scores` at `places`, as `rank` orders them (higher first, the earlier of equal; no NaN here), ascending, then
/// unpicked.
fn best(scores: &[f64], places: impl Iterator<Item = usize>, keep: usize) -> Vec<u32> {
    let mut ranked: Vec<usize> = places.collect();
    ranked.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    ranked.truncate(keep);
    ranked.sort_unstable();
    let mut out: Vec<u32> = ranked
        .iter()
        .map(|&p| u32::try_from(p).unwrap_or(u32::MAX))
        .collect();
    out.resize(keep, u32::MAX);
    out
}

/// A score under `Replay`, as its definition rounds: each head's products of `q` (its heads, `dim` each) and `k` added in `f32` in order
/// from `-0`, rounded to `dtype`, `max` with 0; the weight times `scale` rounded; their product rounded; the terms added in `f32` in head
/// order from `+0`, and the sum rounded.
#[expect(
    clippy::cast_possible_truncation,
    reason = "values of the activations' type"
)]
fn replay_score(
    dtype: DType,
    (q, w): (&[f64], &[f64]),
    k: &[f64],
    (heads, scale): (usize, f32),
) -> f64 {
    let round = |v: f32| match dtype {
        DType::BF16 => bf16::from_f32(v).to_f32(),
        _ => v,
    };
    let dim = k.len();
    let mut sum = 0.0_f32;
    for h in 0..heads {
        let products = q[h * dim..][..dim]
            .iter()
            .zip(k)
            .map(|(a, b)| *a as f32 * *b as f32);
        let dot = products.fold(-0.0_f32, |s, p| s + p);
        let relu = if round(dot) > 0.0 { round(dot) } else { 0.0 };
        sum += round(round(w[h] as f32 * scale) * relu);
    }
    f64::from(round(sum))
}

/// The least positive value of `dtype`, its step at zero.
fn least(dtype: DType) -> f64 {
    match dtype {
        DType::BF16 => 2_f64.powi(-133),
        _ => 2_f64.powi(-149),
    }
}

/// The verdict on an output of the wrong type or shape.
fn shaped(id: usize, name: &str, desc: &rheon_core::TensorDesc) -> Verdict {
    Verdict {
        right: false,
        distance: None,
        notes: format!("sample {id}: {name} of {:?} {:?}", desc.dtype, desc.shape),
    }
}

/// Terms a check computes, about: of large cases, rows and keys at a stride.
const CHECKED: usize = 100_000_000;

/// Checks the kept outputs against definitions of their own: picks, candidates and masks exactly; scores, every one finite (and under
/// `Replay` of the activations' type): under `Replay` against its definition's arithmetic ([`replay_score`]) within a step of the score,
/// under `Native` against the definition in `f64` within what adding in `f32` moves (`2^-24` of each product's and term's magnitude,
/// times their count); pooled rows within `limit` steps
/// of their type, beside `2^-16` of the row's largest. The distance is the most allowances of a value, or of a pick or byte 1 if any
/// differs.
pub fn check(
    case: &Case,
    folder: &Path,
    outputs: &[rheon_bench::protocol::Output],
    limit: f64,
) -> Result<Verdict> {
    let x = Inputs(open(&folder.join("index.safetensors"))?);
    let (mut worst, mut values, mut unnumbered) = (0.0_f64, 0_usize, 0_usize);
    for output in outputs {
        let file = open(&output.file)?;
        let set = output.id % BATCHES;
        let get = |name: &str| {
            file.get(name)
                .ok_or_else(|| Error::Case(CaseError::Tensor(name.into())))
        };
        match case.piece {
            Piece::Scores => {
                let dtype = case.activations.dtype();
                let (queries, weights, keys) = (
                    x.floats("queries", dtype)?,
                    x.floats("weights", dtype)?,
                    x.floats("keys", dtype)?,
                );
                let view = get("scores")?;
                let (heads, dim, entries) = (case.heads, case.dim, case.entries);
                if view.desc().dtype != DType::F32 || view.desc().shape != [case.rows, entries] {
                    return Ok(shaped(output.id, "scores", view.desc()));
                }
                let got = floats(DType::F32, view.bytes())?;
                let replay = case.profile == Rounds::Replay;
                // `Replay` rounds each product, weight, term and the sum to the activations' type, so every score is one of it.
                #[expect(clippy::cast_possible_truncation, reason = "rounded to f32")]
                let round = |v: f64| match (replay, dtype) {
                    (false, _) => v,
                    (true, DType::BF16) => f64::from(bf16::from_f64(v).to_f32()),
                    (true, _) => f64::from(v as f32),
                };
                unnumbered += got.iter().filter(|g| !g.is_finite()).count();
                if replay {
                    unnumbered += got.iter().filter(|&&g| round(g) != g).count();
                }
                // As the engine scales.
                let scale = ((heads * dim) as f32).sqrt().recip();
                let stride = (case.rows * entries * heads * dim / CHECKED).max(1);
                for at in (0..case.rows * entries).step_by(stride) {
                    let (row, key) = (at / entries, at % entries);
                    let sequence = row / case.own_rows();
                    let q = &queries[(set * case.rows + row) * heads * dim..][..heads * dim];
                    let w = &weights[(set * case.rows + row) * heads..][..heads];
                    let k = &keys[(sequence * entries + key) * dim..][..dim];
                    let (want, allowed) = if replay {
                        // As the definition rounds, a step of the score beside it.
                        let want = replay_score(dtype, (q, w), k, (heads, scale));
                        (want, step(dtype, want).max(least(dtype)))
                    } else {
                        let (mut sum, mut size, mut added) = (0.0, 0.0, 0.0);
                        for h in 0..heads {
                            let q = &q[h * dim..][..dim];
                            let dot: f64 = q.iter().zip(k).map(|(a, b)| a * b).sum();
                            let weight = w[h] * f64::from(scale);
                            let term = weight * dot.max(0.0);
                            sum += term;
                            size += term.abs();
                            // What adding the products in `f32` may move the product by, through its weight.
                            let magnitude: f64 = q.iter().zip(k).map(|(a, b)| (a * b).abs()).sum();
                            added += weight.abs() * magnitude;
                        }
                        // Adding in `f32`: `dim` roundings of each product and `heads` of the sum.
                        let single = 2_f64.powi(-24);
                        (
                            sum,
                            ((dim as f64) * single * added + (heads as f64) * single * size)
                                .max(least(DType::F32)),
                        )
                    };
                    let g = got[row * entries + key];
                    worst = worst.max((g - want).abs() / allowed);
                    values += 1;
                }
            }
            Piece::Pick | Piece::Candidates => {
                let places = case.entries;
                let scores = x.floats("scores", DType::F32)?;
                let own = |row: usize| &scores[(set * case.rows + row) * places..][..places];
                if case.piece == Piece::Pick {
                    let mask = case.eligible.map(|_| x.bytes("mask")).transpose()?;
                    let view = get("picks")?;
                    if view.desc().dtype != DType::U32
                        || view.desc().shape != [case.rows, case.keep]
                    {
                        return Ok(shaped(output.id, "picks", view.desc()));
                    }
                    let got: Vec<u32> = (view.bytes().as_chunks().0.iter())
                        .map(|w| u32::from_le_bytes(*w))
                        .collect();
                    for row in 0..case.rows {
                        let allowed = |p: &usize| {
                            mask.is_none_or(|m| m[(set * case.rows + row) * places + p] != 0)
                        };
                        let want = best(own(row), (0..places).filter(allowed), case.keep);
                        let wrong = got[row * case.keep..][..case.keep] != want[..];
                        worst = worst.max(f64::from(u8::from(wrong)));
                        values += 1;
                    }
                } else {
                    let view = get("mask")?;
                    if view.desc().dtype != DType::U8 || view.desc().shape != [case.rows, places] {
                        return Ok(shaped(output.id, "mask", view.desc()));
                    }
                    let got = view.bytes();
                    let blocks = places.div_ceil(case.block);
                    for (row, seen) in case.seen().into_iter().enumerate() {
                        let scores = own(row);
                        let mut maxima: Vec<f64> = (0..blocks)
                            .map(|b| {
                                scores[b * case.block..((b + 1) * case.block).min(places)]
                                    .iter()
                                    .copied()
                                    .fold(f64::NEG_INFINITY, f64::max)
                            })
                            .collect();
                        let newest = (seen - 1) / case.block;
                        maxima[newest] = f64::INFINITY;
                        let kept = best(&maxima, 0..seen.div_ceil(case.block), case.keep);
                        let mut want = vec![0_u8; places];
                        for b in kept.into_iter().filter(|&b| b != u32::MAX) {
                            let first = b as usize * case.block;
                            want[first..(first + case.block).min(places)].fill(1);
                        }
                        let wrong = got[row * places..][..places] != want[..];
                        worst = worst.max(f64::from(u8::from(wrong)));
                        values += 1;
                    }
                }
            }
            Piece::Pool => {
                let dtype = case.activations.dtype();
                let (v, g) = (
                    x.floats("values", DType::F32)?,
                    x.floats("gates", DType::F32)?,
                );
                let view = get("pooled")?;
                let (w, block, groups) = (case.width, case.block, case.groups());
                if view.desc().dtype != dtype || view.desc().shape != [case.sequences * groups, w] {
                    return Ok(shaped(output.id, "pooled", view.desc()));
                }
                let got = floats(dtype, view.bytes())?;
                unnumbered += got.iter().filter(|g| !g.is_finite()).count();
                for (sequence, group) in
                    (0..case.sequences).flat_map(|s| (0..groups).map(move |g| (s, g)))
                {
                    let first =
                        (set * case.sequences + sequence) * case.pooled_rows() + group * block;
                    let row = |j: usize| first + j;
                    let want: Vec<f64> = (0..w)
                        .map(|c| {
                            let top = (0..block)
                                .map(|j| g[row(j) * w + c])
                                .fold(f64::NEG_INFINITY, f64::max);
                            let e: Vec<f64> = (0..block)
                                .map(|j| (g[row(j) * w + c] - top).exp())
                                .collect();
                            let total: f64 = e.iter().sum();
                            (0..block).map(|j| e[j] / total * v[row(j) * w + c]).sum()
                        })
                        .collect();
                    let most = want.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
                    let own = &got[(sequence * groups + group) * w..][..w];
                    for (got, want) in own.iter().zip(&want) {
                        worst = worst.max(
                            (got - want).abs() / (step(dtype, *want) + most * 2_f64.powi(-16)),
                        );
                        values += 1;
                    }
                }
            }
        }
    }
    let bound = match case.piece {
        Piece::Pool => limit,
        _ => 1.0,
    };
    // Picks and masks are exact: a distance of 1 is one that differs.
    let exact = matches!(case.piece, Piece::Pick | Piece::Candidates);
    // Only a pool completing no group has nothing to check.
    let checked =
        !outputs.is_empty() && (values > 0 || (case.piece == Piece::Pool && case.groups() == 0));
    let right = checked && unnumbered == 0 && if exact { worst == 0.0 } else { worst <= bound };
    Ok(Verdict {
        right,
        distance: Some(worst),
        notes: format!(
            "values checked: {values}; most allowances from the definition: {worst:.3}; not numbers, or under `Replay` not of \
             the activations' type: {unnumbered}"
        ),
    })
}

#[cfg(test)]
mod tests {
    use rheon_core::DType;

    use super::replay_score;

    /// Two products whose sums in `f32` cross opposite midpoints of `bf16`: their exact sums give 0, the definition's `-2^-8`.
    #[test]
    fn replay_scores_round_as_their_definition() {
        let tiny = 2_f64.powi(-23);
        let q = [
            [4.0, tiny, -4.0, 1.0, 1.0 / 256.0, 0.0, 0.0, 0.0],
            [4.0, -tiny, -4.0, 1.0, 3.0 / 256.0, 0.0, 0.0, 0.0],
        ]
        .concat();
        let got = replay_score(DType::BF16, (&q, &[1.0, -1.0]), &[1.0; 8], (2, 0.25));
        assert_eq!(got, -0.003_906_25);
    }
}
