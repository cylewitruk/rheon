//! An index's steps: the mean keys of blocks, scores of keys, and the places of the blocks each row reads.

use std::slice;

use rheon_core::{DType, Profile, Result};
use rheon_layers::attn::{
    BlockOrder, CacheRows, ExpandBlocks, HeadSum, IndexScores, PoolKeys, PooledIndex,
    RectifiedParams, RectifiedScores, ScoreParams, ScoredRows, Span, UNPICKED, check_expand_blocks,
    check_index_scores, check_pool_keys, check_rectified_scores,
};

use crate::{
    Backend, Batch, Buffer, Command, Uses,
    attn::{self, Segment},
    element::Element,
    math::{dots, maximum},
};

pub enum Op {
    Pool {
        t: Element,
        index: PooledIndex,
        sequences: Vec<(Vec<Segment>, usize)>,
        out: Buffer,
    },
    Rectified {
        t: Element,
        params: RectifiedParams,
        queries: Vec<Segment>,
        /// Each sequence's rows and keys.
        sequences: Vec<(usize, Vec<Segment>)>,
        counts: Vec<usize>,
        out: Buffer,
    },
    Expand {
        index: PooledIndex,
        order: BlockOrder,
        spans: Vec<Span>,
        ids: Option<Buffer>,
        out: Buffer,
    },
    Scores {
        t: Element,
        params: ScoreParams,
        queries: Vec<Segment>,
        weights: Vec<Segment>,
        /// Each sequence's rows and keys.
        sequences: Vec<(usize, Vec<Segment>)>,
        counts: Vec<usize>,
        out: Buffer,
    },
}

impl Op {
    pub fn run(self) -> Result<()> {
        match self {
            Self::Pool {
                t,
                index,
                sequences,
                out,
            } => {
                let mut means = Vec::new();
                #[expect(clippy::cast_precision_loss, reason = "a block is small")]
                let size = index.block as f32;
                for (rows, blocks) in sequences {
                    if blocks == 0 {
                        continue;
                    }
                    let keys = attn::read_first(t, &rows, index.dim, blocks * index.block);
                    for block in keys.chunks_exact(index.block * index.dim) {
                        let mut sum = block[..index.dim].to_vec();
                        for row in block.chunks_exact(index.dim).skip(1) {
                            sum.iter_mut().zip(row).for_each(|(s, v)| *s += v);
                        }
                        means.extend(sum.into_iter().map(|s| s / size));
                    }
                }
                t.write(&out, &means)
            }
            Self::Scores {
                t,
                params,
                queries,
                weights,
                sequences,
                counts,
                out,
            } => {
                let width = params.heads * params.dim;
                let queries = attn::read(t, &queries, width);
                let weights = attn::read(t, &weights, params.heads);
                let mut rows = (queries.chunks_exact(width))
                    .zip(weights.chunks_exact(params.heads))
                    .zip(&counts);
                let mut scored = Vec::new();
                let mut first = 0;
                for (count, keys) in sequences {
                    // As many keys as its rows score.
                    let most = counts[first..first + count].iter().max().copied();
                    first += count;
                    let keys = attn::read_first(t, &keys, params.dim, most.unwrap_or(0));
                    for ((queries, weights), &count) in rows.by_ref().take(count) {
                        let at = scored.len();
                        let row = RowScores::new(t, params, queries, weights);
                        let keys = keys.chunks_exact(params.dim).take(count);
                        scored.extend(keys.map(|key| row.score(key)));
                        scored.resize(at + params.places, f32::NEG_INFINITY);
                    }
                }
                Element::new(DType::F32)?.write(&out, &scored)
            }
            Self::Rectified {
                t,
                params,
                queries,
                sequences,
                counts,
                out,
            } => {
                let width = params.heads * params.dim;
                let queries = attn::read(t, &queries, width);
                let mut rows = queries.chunks_exact(width).zip(&counts);
                let mut scored = Vec::new();
                let mut first = 0;
                for (count, keys) in sequences {
                    // As many keys as its rows score.
                    let most = counts[first..first + count].iter().max().copied();
                    first += count;
                    let keys = attn::read_first(t, &keys, params.dim, most.unwrap_or(0));
                    for (row, &count) in rows.by_ref().take(count) {
                        let at = scored.len();
                        let keys = keys.chunks_exact(params.dim).take(count);
                        scored.extend(keys.map(|k| rectified(&params, row, k)));
                        scored.resize(at + params.places, f32::NEG_INFINITY);
                    }
                }
                Element::new(DType::F32)?.write(&out, &scored)
            }
            Self::Expand {
                index,
                order,
                spans,
                ids,
                out,
            } => {
                let ids = ids.map(|ids| ids.bytes());
                out.overwrite(&expanded(&index, order, &spans, ids))
            }
        }
    }
}

/// The places of the blocks each row of `spans` reads, as [`ExpandBlocks`] says, in bytes; `ids`' too.
fn expanded(
    index: &PooledIndex,
    order: BlockOrder,
    spans: &[Span],
    ids: Option<Vec<u8>>,
) -> Vec<u8> {
    let keep = index.topk / index.block;
    let ids: Option<Vec<u32>> = ids.map(|ids| {
        ids.as_chunks()
            .0
            .iter()
            .map(|&w| u32::from_le_bytes(w))
            .collect()
    });
    let mut words = Vec::new();
    let mut ranked = 0;
    for place in spans.iter().flat_map(|s| s.start..s.start + s.rows) {
        let at = words.len();
        let ranks = index.ranks(place, order);
        let listed = (ids.as_ref().filter(|_| ranks)).map(|ids| {
            let row = ids[ranked * keep..(ranked + 1) * keep].iter();
            row.map(|&id| usize::try_from(id).unwrap_or(usize::MAX))
        });
        ranked += usize::from(ranks);
        words.extend(row_places(index, place, listed));
        words.resize(at + index.picks(), UNPICKED as usize);
    }
    (words.into_iter())
        .flat_map(|w| u32::try_from(w).unwrap_or(UNPICKED).to_le_bytes())
        .collect()
}

/// The places that the row at `place` reads, as [`ExpandBlocks`] says, but for the [`UNPICKED`] after them: the blocks of `listed`, in
/// order, up to the first it doesn't see, if it ranks; else its first `min((place + 1) / block, keep)`. Then its unfinished block's,
/// if `index.tail`.
pub fn row_places(
    index: &PooledIndex,
    place: usize,
    listed: Option<impl Iterator<Item = usize>>,
) -> Vec<usize> {
    let seen = (place + 1) / index.block;
    let blocks: Vec<usize> = match listed {
        Some(listed) => listed.take_while(|&id| id < seen).collect(),
        None => (0..seen.min(index.topk / index.block)).collect(),
    };
    let block = |b: &usize| b * index.block..(b + 1) * index.block;
    let mut places: Vec<usize> = blocks.iter().flat_map(block).collect();
    if index.tail {
        places.extend(seen * index.block..=place);
    }
    places
}

/// A row's score of key `k`, as [`RectifiedScores`] says.
fn rectified(params: &RectifiedParams, row: &[f32], k: &[f32]) -> f32 {
    let heads = dots(row.chunks_exact(params.dim), k);
    heads.into_iter().map(|v| maximum(v, 0.0)).sum::<f32>() / params.divisor
}

impl PoolKeys for Backend {
    fn pool_keys(
        &self,
        batch: &mut Batch,
        dtype: DType,
        index: &PooledIndex,
        sequences: &[&[CacheRows<'_, Self>]],
        out: &mut Buffer,
    ) -> Result<()> {
        let mut uses = Uses::default();
        let t = Element::new(dtype)?;
        let blocks = check_pool_keys::<Self>(dtype, index, sequences, out)?;
        batch.run(
            Command::Index(Op::Pool {
                t,
                index: *index,
                sequences: sequences
                    .iter()
                    .map(|rows| attn::alias(rows, &mut uses))
                    .zip(blocks)
                    .collect(),
                out: out.written_by(&mut uses),
            }),
            uses,
        );
        Ok(())
    }
}

/// A row's scores of keys, as [`IndexScores`] says: every product is added in order.
pub struct RowScores<'a> {
    t: Element,
    params: ScoreParams,
    queries: &'a [f32],
    /// Scaled head weights.
    weights: Vec<f32>,
}

impl<'a> RowScores<'a> {
    /// The scores of a row of `queries`, `[heads, dim]`, and `weights`, `[heads]`.
    pub fn new(t: Element, params: ScoreParams, queries: &'a [f32], weights: &[f32]) -> Self {
        let mut row = Self {
            t,
            params,
            queries,
            weights: Vec::new(),
        };
        row.weights = weights
            .iter()
            .map(|w| row.round(w * params.scale))
            .collect();
        row
    }

    /// `v` rounded to `T` if the profile rounds.
    fn round(&self, v: f32) -> f32 {
        match self.params.profile {
            Profile::Native => v,
            Profile::Replay => self.t.round(v),
        }
    }

    /// The row's score of `key`.
    pub fn score(&self, key: &[f32]) -> f32 {
        let products = dots(self.queries.chunks_exact(self.params.dim), key);
        let terms = products.into_iter().zip(&self.weights).map(|(product, w)| {
            let product = self.round(product);
            let product = (self.params.inner).map_or(product, |s| self.round(product * s));
            self.round(w * maximum(product, 0.0))
        });
        match self.params.head_sum {
            HeadSum::InOrder => self.round(terms.fold(0.0, |sum, term| sum + term)),
            HeadSum::Interleaved => {
                let terms: Vec<f32> = terms.collect();
                interleaved(|v| self.round(v), &terms)
            }
        }
    }
}

/// The heads' `terms` added in lanes, as [`HeadSum::Interleaved`] says, rounded by `round`.
fn interleaved(round: impl Fn(f32) -> f32, terms: &[f32]) -> f32 {
    let lanes = if terms.len() < 32 { 8 } else { 32 };
    let sum = |terms: &mut dyn Iterator<Item = f32>| terms.fold(0.0, |all, v| round(v + all));
    let lanes: Vec<f32> = (0..lanes.min(terms.len()))
        .map(|lane| sum(&mut terms.iter().skip(lane).step_by(lanes).copied()))
        .collect();
    if lanes.len() < 32 {
        return sum(&mut lanes.into_iter());
    }
    // Neighbours first.
    let mut lanes = lanes;
    while lanes.len() > 1 {
        lanes = lanes.chunks(2).map(|pair| pair[0] + pair[1]).collect();
    }
    round(lanes[0])
}

impl IndexScores for Backend {
    fn index_scores(
        &self,
        batch: &mut Batch,
        params: &ScoreParams,
        queries: &CacheRows<'_, Self>,
        weights: &CacheRows<'_, Self>,
        sequences: &[ScoredRows<'_, Self>],
        counts: &[usize],
        out: &mut Buffer,
    ) -> Result<()> {
        let mut uses = Uses::default();
        let t = Element::new(params.dtype)?;
        check_index_scores::<Self>(params, queries, weights, sequences, counts, out)?;
        batch.run(
            Command::Index(Op::Scores {
                t,
                params: *params,
                queries: attn::alias(slice::from_ref(queries), &mut uses),
                weights: attn::alias(slice::from_ref(weights), &mut uses),
                sequences: (sequences.iter())
                    .map(|s| (s.rows, attn::alias(&s.keys, &mut uses)))
                    .collect(),
                counts: counts.to_vec(),
                out: out.written_by(&mut uses),
            }),
            uses,
        );
        Ok(())
    }
}

impl RectifiedScores for Backend {
    fn rectified_scores(
        &self,
        batch: &mut Batch,
        params: &RectifiedParams,
        queries: &CacheRows<'_, Self>,
        sequences: &[ScoredRows<'_, Self>],
        counts: &[usize],
        out: &mut Buffer,
    ) -> Result<()> {
        let mut uses = Uses::default();
        let t = Element::new(params.dtype)?;
        check_rectified_scores::<Self>(params, queries, sequences, counts, out)?;
        batch.run(
            Command::Index(Op::Rectified {
                t,
                params: *params,
                queries: attn::alias(slice::from_ref(queries), &mut uses),
                sequences: (sequences.iter())
                    .map(|s| (s.rows, attn::alias(&s.keys, &mut uses)))
                    .collect(),
                counts: counts.to_vec(),
                out: out.written_by(&mut uses),
            }),
            uses,
        );
        Ok(())
    }
}

impl ExpandBlocks for Backend {
    fn expand_blocks(
        &self,
        batch: &mut Batch,
        index: &PooledIndex,
        order: BlockOrder,
        spans: &[Span],
        ids: Option<&Buffer>,
        out: &mut Buffer,
    ) -> Result<()> {
        let mut uses = Uses::default();
        check_expand_blocks::<Self>(index, order, spans, ids, out)?;
        batch.run(
            Command::Index(Op::Expand {
                index: *index,
                order,
                spans: spans.to_vec(),
                ids: ids.map(|b| b.read_by(&mut uses)),
                out: out.written_by(&mut uses),
            }),
            uses,
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use rheon_core::{DType, Profile};
    use rheon_layers::attn::PooledIndex;

    use super::{Element, RowScores, interleaved};

    /// What the GPU gives for the same lanes.
    #[test]
    fn lanes_are_added_neighbours_first() {
        let sum = |t: Element, terms: &[f32]| interleaved(|v| t.round(v), terms).to_bits();
        let mut terms = vec![0.0; 32];
        terms[..4].copy_from_slice(&[1e8, 1.0, -1e8, 1.0]);
        assert_eq!(sum(Element::F32, &terms), 0.0_f32.to_bits());

        // Further apart, they don't cancel.
        terms[..4].copy_from_slice(&[1e8, -1e8, 1.0, 1.0]);
        assert_eq!(sum(Element::F32, &terms), 2.0_f32.to_bits());

        // Under 32 heads, every eighth first, one after another.
        let mut terms = vec![0.0; 9];
        (terms[0], terms[1], terms[8]) = (256.0, 1.0, -256.0);
        assert_eq!(sum(Element::Bf16, &terms), 1.0_f32.to_bits());
    }

    /// Without roundings, and with each of the two scales where the public code has it.
    #[test]
    fn native_scores_and_weights_are_not_rounded() {
        let index = PooledIndex {
            heads: 3,
            dim: 5,
            topk: 4,
            block: 2,
            tail: true,
        };
        let params = index.score_params(DType::BF16, Profile::Native, 1);
        let queries = [
            [1.25, 0.5, 1.0, 0.0, 0.001_953_125],
            [0.0, 1.0, 0.0, 0.0, 1.0],
            // Below zero, so it counts for nothing.
            [-1.0, 0.0, 0.0, 0.0, 0.0],
        ]
        .concat();
        let row = RowScores::new(Element::Bf16, params, &queries, &[143.0 / 128.0, -0.5, 2.0]);
        let scale = 3.0_f32.sqrt().recip();
        let weights = [143.0 / 128.0 * scale, -0.5 * scale, 2.0 * scale];
        assert_eq!(row.weights, weights);

        let key = [1.0, 0.25, -0.5, 0.125, 3.0];
        let scale = 5.0_f32.sqrt().recip();
        let want = weights[0] * (0.880_859_4 * scale) + weights[1] * (3.25 * scale);
        assert_eq!(row.score(&key).to_bits(), want.to_bits());
    }

    #[test]
    fn replayed_head_weights_use_a_rounded_scale() {
        let index = PooledIndex {
            heads: 2,
            dim: 3,
            topk: 4,
            block: 2,
            tail: true,
        };
        let params = index.score_params(DType::BF16, Profile::Replay, 1);
        let row = RowScores::new(Element::Bf16, params, &[0.0; 6], &[143.0 / 128.0]);
        // Rounding only the product would give 117/256.
        assert_eq!(row.weights, [233.0 / 512.0]);
    }
}
