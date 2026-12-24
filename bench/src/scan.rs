//! The kind `index-scan`: the places that rows read, from an index of pooled keys, past a context.
//!
//! Inputs: `index.safetensors`, [`BATCHES`] sets of rows' index queries, `queries`, and every block's pooled key, `pooled`. Sample `i`
//! picks for set `i % BATCHES`, whose rows are at places `context..context + rows` of one sequence, then, if there is one beside it,
//! those of another that reads the same keys. Its output is the picks, `picks`.

use std::path::Path;

use rheon_bench::{protocol::Verdict, stats::Draws};
use serde::Deserialize;

use crate::{
    CaseError, Error, Float, Result,
    parts::{BATCHES, Named, bytes, evens, floats, open, save},
};

/// The name of this kind.
pub const KIND: &str = "index-scan";

/// What `place` is when a row reads no more.
pub const UNPICKED: u32 = u32::MAX;

/// What a case says.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Case {
    /// The index.
    pub index: Index,
    /// The place of the first row.
    pub context: usize,
    /// Rows of a call.
    pub rows: usize,
    /// Another sequence of the call, if any: the place of its first row, and its rows.
    #[serde(default)]
    pub beside: Option<[usize; 2]>,
    /// How the pooled keys are kept: `one` buffer, or `grown` as decoding grows them.
    pub layout: Layout,
    /// The type of queries and keys.
    pub activations: Float,
    /// Decides all values.
    pub seed: u64,
}

/// Sizes of an index.
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Index {
    pub heads: usize,
    pub dim: usize,
    pub topk: usize,
    pub block: usize,
    pub tail: bool,
}

/// How pooled keys are kept.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Layout {
    /// In one buffer.
    One,
    /// In buffers of 64 blocks, then each twice the one before.
    Grown,
}

impl Case {
    /// Each sequence's first place and rows, in order.
    pub fn sequences(&self) -> Vec<[usize; 2]> {
        [[self.context, self.rows]]
            .into_iter()
            .chain(self.beside)
            .collect()
    }

    /// Rows of a call, of all its sequences.
    pub fn all_rows(&self) -> usize {
        self.sequences().iter().map(|[_, rows]| rows).sum()
    }

    /// The place of each row of a call, in order.
    pub fn places(&self) -> Vec<usize> {
        (self.sequences().into_iter())
            .flat_map(|[start, rows]| start..start + rows)
            .collect()
    }

    /// Blocks of pooled keys there are: as many as the sequence that sees most sees.
    pub fn blocks(&self) -> usize {
        (self.sequences().iter())
            .map(|[start, rows]| (start + rows) / self.index.block)
            .max()
            .unwrap_or(0)
    }

    /// Places a row reads at most.
    pub const fn picks(&self) -> usize {
        self.index.topk
            + if self.index.tail {
                self.index.block - 1
            } else {
                0
            }
    }
}

/// The blocks that buffers of `layout` hold, in order, for `blocks` in all.
pub fn segments(layout: Layout, blocks: usize) -> Vec<usize> {
    match layout {
        Layout::One => vec![blocks],
        Layout::Grown => {
            let (mut held, mut next, mut out) = (0, 64, Vec::new());
            while held < blocks {
                let count = next.min(blocks - held);
                out.push(count);
                held += count;
                next *= 2;
            }
            out
        }
    }
}

/// Makes the inputs of `case` in `folder`.
pub fn generate(case: &Case, folder: &Path) -> Result<()> {
    let (i, mut draws) = (case.index, Draws::new(case.seed));
    let width = i.heads * i.dim;
    let queries = evens(&mut draws, BATCHES * case.all_rows() * width, 1.0);
    let pooled = evens(&mut draws, case.blocks() * i.dim, 1.0);
    let dtype = case.activations.dtype();
    save(
        &folder.join("index.safetensors"),
        &[
            Named::new(
                "queries",
                dtype,
                &[BATCHES * case.all_rows(), width],
                bytes(case.activations, &queries),
            ),
            Named::new(
                "pooled",
                dtype,
                &[case.blocks().max(1), i.dim],
                bytes(case.activations, &pooled),
            ),
        ],
    )
}

/// Exact scores of every block for each row of sample `id`.
#[expect(clippy::cast_precision_loss, reason = "sizes")]
fn scores(case: &Case, folder: &Path, id: usize) -> Result<Vec<Vec<f64>>> {
    let i = case.index;
    let file = open(&folder.join("index.safetensors"))?;
    let get = |name: &str| {
        let view = file
            .get(name)
            .ok_or_else(|| Error::Case(CaseError::Tensor(name.into())))?;
        floats(view.desc().dtype, view.bytes())
    };
    let (queries, pooled) = (get("queries")?, get("pooled")?);
    let width = i.heads * i.dim;
    let root = (i.dim as f64).sqrt();
    let rows = case.all_rows();
    let set = &queries[id % BATCHES * rows * width..][..rows * width];
    Ok(set
        .chunks_exact(width)
        .map(|row| {
            pooled
                .chunks_exact(i.dim)
                .take(case.blocks())
                .map(|k| {
                    let heads = row.chunks_exact(i.dim);
                    heads
                        .map(|q| q.iter().zip(k).map(|(q, k)| q * k).sum::<f64>().max(0.0))
                        .sum::<f64>()
                        / root
                })
                .collect()
        })
        .collect())
}

/// The picks of a row at `place` that keeps `kept` blocks: by place, each block's places, the tail, then [`UNPICKED`].
fn words(case: &Case, place: usize, kept: &[usize]) -> Vec<u32> {
    let i = case.index;
    let mut kept = kept.to_vec();
    kept.sort_unstable();
    let mut out: Vec<usize> = kept
        .iter()
        .flat_map(|b| b * i.block..(b + 1) * i.block)
        .collect();
    if i.tail {
        out.extend((place + 1) / i.block * i.block..=place);
    }
    let mut out: Vec<u32> = out
        .into_iter()
        .map(|w| u32::try_from(w).unwrap_or(UNPICKED))
        .collect();
    out.resize(case.picks(), UNPICKED);
    out
}

/// The blocks that a row at `place` keeps, from its picks: `kept` of them, each a block's places, distinct, ascending and seen by the
/// row, then the tail and [`UNPICKED`] exactly. `None` if the picks aren't that.
fn blocks_of(case: &Case, place: usize, got: &[u32], kept: usize) -> Option<Vec<usize>> {
    let i = case.index;
    let seen = (place + 1) / i.block;
    let blocks: Vec<usize> = got
        .get(..kept * i.block)?
        .chunks_exact(i.block)
        .map(|b| b[0] as usize / i.block)
        .collect();
    let ascending = blocks.windows(2).all(|pair| pair[0] < pair[1]);
    let visible = blocks.last().is_none_or(|b| *b < seen);
    (ascending && visible && words(case, place, &blocks) == got).then_some(blocks)
}

/// A verdict that the output isn't right, and why.
fn wrong(notes: String) -> Verdict {
    Verdict {
        right: false,
        distance: None,
        notes,
    }
}

/// Checks the kept outputs. Each must be `[rows, picks]` of `u32`; a row's picks are distinct blocks by place, as many as it keeps,
/// each seen by it, then the tail and [`UNPICKED`] exactly. Its blocks are those that the exact scores choose, except that a block
/// whose exact score is within `limit` of the last kept one's, relative to the largest it sees, may be kept in place of another such.
/// The distance is the most such swaps a row has.
pub fn check(
    case: &Case,
    folder: &Path,
    outputs: &[rheon_bench::protocol::Output],
    limit: f64,
) -> Result<Verdict> {
    let i = case.index;
    let keep = i.topk / i.block;
    let mut swaps = 0;
    for output in outputs {
        let file = open(&output.file)?;
        let view = file
            .get("picks")
            .ok_or_else(|| Error::Case(CaseError::Tensor("picks".into())))?;
        let desc = view.desc();
        if desc.dtype != rheon_core::DType::U32 || desc.shape != [case.all_rows(), case.picks()] {
            return Ok(wrong(format!(
                "sample {}: picks of {:?} {:?}",
                output.id, desc.dtype, desc.shape
            )));
        }
        let got: Vec<u32> = view
            .bytes()
            .as_chunks()
            .0
            .iter()
            .map(|w| u32::from_le_bytes(*w))
            .collect();
        let rows = got.chunks_exact(case.picks()).zip(case.places());
        for ((r, (got, place)), scores) in rows.enumerate().zip(scores(case, folder, output.id)?) {
            let seen = (place + 1) / i.block;
            let Some(kept) = blocks_of(case, place, got, keep.min(seen)) else {
                return Ok(wrong(format!(
                    "sample {}, row {r}: picks aren't distinct blocks by place, then the tail",
                    output.id
                )));
            };
            let visible = &scores[..seen];
            let mut order: Vec<usize> = (0..seen).collect();
            order.sort_by(|a, b| visible[*b].total_cmp(&visible[*a]).then(a.cmp(b)));
            let best = &order[..kept.len()];
            let most = visible
                .iter()
                .fold(0.0_f64, |m, s| m.max(s.abs()))
                .max(f64::MIN_POSITIVE);
            let cut = best.last().map_or(0.0, |b| visible[*b]);
            let near = |b: &usize| (visible[*b] - cut).abs() <= limit * most;
            let other: Vec<&usize> = kept.iter().filter(|b| !best.contains(b)).collect();
            if !(other.iter().all(|b| near(b))
                && best.iter().filter(|b| !kept.contains(b)).all(near))
            {
                return Ok(wrong(format!(
                    "sample {}, row {r}: a block far from the cut was swapped",
                    output.id
                )));
            }
            swaps = swaps.max(other.len());
        }
    }
    #[expect(clippy::cast_precision_loss, reason = "few")]
    let distance = swaps as f64;
    Ok(Verdict {
        right: true,
        distance: Some(distance),
        notes: format!("most blocks of a row swapped at the cut: {swaps}"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn case() -> Case {
        Case {
            index: Index {
                heads: 1,
                dim: 4,
                topk: 8,
                block: 4,
                tail: true,
            },
            context: 13,
            rows: 1,
            beside: None,
            layout: Layout::One,
            activations: Float::F32,
            seed: 1,
        }
    }

    #[test]
    fn picks_are_distinct_blocks_by_place_then_the_tail() {
        let case = case();
        // Place 13 sees 3 blocks and keeps 2, then reads 12 and 13.
        let good = words(&case, 13, &[0, 2]);
        assert_eq!(blocks_of(&case, 13, &good, 2), Some(vec![0, 2]));
        let twice = words(&case, 13, &[2, 2]);
        assert_eq!(blocks_of(&case, 13, &twice, 2), None);
        let unseen = words(&case, 13, &[0, 3]);
        assert_eq!(blocks_of(&case, 13, &unseen, 2), None);
        let mut short = good.clone();
        short.pop();
        assert_eq!(blocks_of(&case, 13, &short, 2), None);
        let mut tail = good;
        tail[9] = UNPICKED;
        assert_eq!(blocks_of(&case, 13, &tail, 2), None);
    }
}
